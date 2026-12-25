# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Token-parallel MLA for GLM-5.3 eager-SP prefill on XPU.

Enabled with `--enable-eager-sp-token-parallel-attn` and used for eager-SP
steps with prefills where every rank owns at least one row and the decode rows
all fall in rank 0's chunk (other steps keep head-parallel attention). The
head-parallel eager-SP MLA all-gathers the hidden state, runs `fused_qkv_a`
and the whole sparse indexer for every token, 1/TP of the heads, and
reduce-scatters `o_proj`. Here every rank instead runs *all* heads for its
own SP token chunk `[start, end)`, the same scheme as the DeepSeek V4.1
token-parallel attention:

* `q_b_proj`, `kv_b_proj` and `o_proj` are loaded replicated, the rule
  eager SP uses for the shared experts: the head-parallel steps run the MLA
  wrapper on this rank's TP views of them (`TPHeadView`), so no rank holds a
  second copy, and every GEMM runs through its linear layer's kernel.
* `fused_qkv_a`, q / kv norm, the indexer K / head weights / kpool gate and
  the indexer Q, MQA logits and top-k run on the rank's own rows only.
* Only the per-token cache inputs (KV latent, index K, kpool gate) are
  all-gathered, so every rank still writes the KV, index-K and tail caches for
  all tokens and the cache layout is unchanged.
* `o_proj` directly yields this rank's output chunk, so the attention
  reduce-scatter disappears.
* On mixed steps the decode rows, batched first, are rank 0's own rows: it
  scores them in the indexer and runs them with all heads like the prefill
  rows (the sparse MLA backend splits decode and prefill rows itself).

The decoder layer enters through `token_parallel_forward`.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
from torch import nn
from transformers import Glm5NextTextConfig as Glm5NextConfig

from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from vllm.forward_context import get_forward_context
from vllm.models.common.ops import fused_q_kv_rmsnorm
from vllm.models.common.xpu.tp_sharded_mlp import (
    DIM_IN,
    DIM_OUT,
    make_tp_shard_proj,
)

if TYPE_CHECKING:
    from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata
    from vllm.v1.attention.backends.mla.xpu_mla_sparse import XPUMLASparseMetadata

_SHARD_ATTRS = frozenset(
    {
        "weight",
        "weight_scale",
        "weight_scale_inv",
        "input_size_per_partition",
        "output_size_per_partition",
    }
)


@dataclass(frozen=True)
class _AbsorbWeights:
    """Full-head W_UK / W_UV of `kv_b_proj` for the token-parallel MQA."""

    w_uk_t: torch.Tensor  # (n_heads, qk_nope_head_dim, kv_lora_rank)
    w_uv: torch.Tensor  # (n_heads, kv_lora_rank, v_head_dim)


class TPHeadView:
    """This rank's TP head slice of a replicated (`disable_tp`) projection.

    Stands in for the TP-sharded linear layer in the head-parallel MLA path
    (steps that skip token-parallel attention): it is called like one and
    exposes the sliced parameters, but runs the replicated layer's own kernel
    on views of its weights (`make_tp_shard_proj`), so no rank holds a second
    copy. Until `freeze` (after the quant finalize) the views are rebuilt on
    every use, so they follow the layout the kernel settles on.
    """

    def __init__(self, proj: nn.Module, dim: int, start: int, size: int) -> None:
        self.__dict__.update(_proj=proj, _dim=dim, _start=start, _size=size)
        self.__dict__["_shard"] = None

    def _view(self):
        if self._shard is not None:
            return self._shard
        shard = make_tp_shard_proj(self._proj, self._dim, self._start, self._size)
        if shard is None:
            raise NotImplementedError(
                f"{self._proj.prefix}: {type(self._proj.quant_method).__name__} "
                "weights cannot be sliced into views; token-parallel MLA needs them."
            )
        return shard

    def freeze(self) -> None:
        self.__dict__["_shard"] = None
        self.__dict__["_shard"] = self._view()

    def __getattr__(self, name: str):
        if name in _SHARD_ATTRS:
            return getattr(self._view(), name)
        return getattr(self._proj, name)

    def __setattr__(self, name: str, value) -> None:
        setattr(self._proj, name, value)

    def __call__(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return self._view()(x), None


def supports_token_parallel(config: Glm5NextConfig, q_lora_rank: int | None) -> bool:
    """Whether an MLA layer of this config fits the token-parallel path."""
    return (
        get_tensor_model_parallel_world_size() > 1
        and q_lora_rank is not None
        and config.qk_rope_head_dim == 0
        and config.index_topk is not None
    )


def head_views(attn) -> tuple[TPHeadView, TPHeadView, TPHeadView]:
    """TP views of the replicated q_b / kv_b / o_proj for the MLA wrapper."""
    rank = get_tensor_model_parallel_rank()
    heads = attn.num_local_heads
    q_size = heads * attn.qk_head_dim
    kv_size = heads * (attn.qk_nope_head_dim + attn.v_head_dim)
    o_size = heads * attn.v_head_dim
    return (
        TPHeadView(attn.q_b_proj, DIM_OUT, rank * q_size, q_size),
        TPHeadView(attn.kv_b_proj, DIM_OUT, rank * kv_size, kv_size),
        TPHeadView(attn.o_proj, DIM_IN, rank * o_size, o_size),
    )


def build_weight_views(attn) -> None:
    """Freeze the head-parallel TP views and build the full-head W_UK / W_UV.

    Call once at load time, after the per-layer quant finalize (the views follow
    the layout the kernels settled on) and before memory profiling.
    """
    for view in attn.tp_head_views:
        view.freeze()
    n, p, v = attn.num_heads, attn.qk_nope_head_dim, attn.v_head_dim
    kv_b = attn.kv_b_proj.weight.data.view(n, p + v, attn.kv_lora_rank)
    attn._tpa_absorb = _AbsorbWeights(
        w_uk_t=kv_b[:, :p].contiguous(),
        w_uv=kv_b[:, p:].transpose(1, 2).contiguous(),
    )


def _absorb_weights(attn) -> _AbsorbWeights:
    weights = attn._tpa_absorb
    assert weights is not None, "build_weight_views was not called"
    return weights


def has_prefills(attn, shard_rows: int) -> bool:
    """Token-parallel attention runs on steps with prefills.

    The decode rows, batched first, must all fall in rank 0's `shard_rows`
    rows: the indexer scores them in one pass there.
    """
    if attn._tpa_absorb is None:
        return False
    layer = attn.mla_attn.mla_attn
    if getattr(layer, "hisparse_cache", None) is not None or not hasattr(
        layer.impl, "forward_mqa_rows"
    ):
        return False
    fwd_ctx = get_forward_context()
    md = fwd_ctx.attn_metadata
    if not isinstance(md, dict) or not isinstance(fwd_ctx.slot_mapping, dict):
        return False
    idx_md = cast(
        "DeepseekV32IndexerMetadata | None", md.get(attn.indexer.k_cache.prefix)
    )
    return (
        idx_md is not None
        and idx_md.num_prefills > 0
        and idx_md.num_decode_tokens <= shard_rows
    )


def all_ranks_own_rows(attn, num_tokens: int, shard_rows: int) -> bool:
    """Whether every rank owns at least one scheduled row of the step."""
    layer = attn.mla_attn.mla_attn
    md = get_forward_context().attn_metadata
    assert isinstance(md, dict)
    # positions may carry padding rows past the scheduled tokens.
    attn_md = cast("XPUMLASparseMetadata", md[layer.layer_name])
    num_actual = attn_md.num_actual_tokens
    tp_size = get_tensor_model_parallel_world_size()
    return min(num_tokens, num_actual) > (tp_size - 1) * shard_rows


def token_parallel_forward(
    attn, positions: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    """MLA with all heads for this rank's eager-SP token shard.

    `x` is the local SP shard (`rows` rows); returns the shard's output, so
    no reduce-scatter follows.
    """
    weights = _absorb_weights(attn)
    indexer = attn.indexer
    layer = attn.mla_attn.mla_attn
    fwd_ctx = get_forward_context()
    assert isinstance(fwd_ctx.attn_metadata, dict)
    assert isinstance(fwd_ctx.slot_mapping, dict)
    attn_md = cast("XPUMLASparseMetadata", fwd_ctx.attn_metadata[layer.layer_name])
    num_tokens = positions.shape[0]
    rows = x.shape[0]
    start = get_tensor_model_parallel_rank() * rows
    end = min(start + rows, num_tokens, attn_md.num_actual_tokens)
    n = end - start
    x_own = x[:n]

    qkv = attn.fused_qkv_a_proj(x_own)[0]
    q_c, kv_c = qkv.split([attn.q_lora_rank, attn.kv_lora_rank], dim=-1)
    q_c, kv_c_normed = fused_q_kv_rmsnorm(
        q_c,
        kv_c,
        attn.q_a_layernorm.weight.data,
        attn.kv_a_layernorm.weight.data,
        attn.q_a_layernorm.variance_epsilon,
    )
    idx_k, idx_weights, gate = indexer.project_k(x_own)

    lat, hd = attn.kv_lora_rank, indexer.head_dim
    payload = kv_c_normed.new_empty((rows, lat + 2 * hd))
    payload[:n, :lat] = kv_c_normed
    payload[:n, lat : lat + hd] = idx_k
    payload[:n, lat + hd :] = gate
    gathered = get_tp_group().all_gather(payload, dim=0)[:num_tokens]
    kv_full = gathered[:, :lat].contiguous()
    k_full = gathered[:, lat : lat + hd].contiguous()
    gate_full = gathered[:, lat + hd :].contiguous()

    layer.prepare_kv_cache_update(attn_md)
    layer.update_kv_cache(
        kv_full,
        kv_full.new_empty((num_tokens, 1, 0)),
        layer.kv_cache,
        fwd_ctx.slot_mapping.get(layer.layer_name),
        attn_md,
        layer.kv_cache_dtype,
        layer._k_scale,
    )

    indexer.forward_rows(q_c, idx_weights, k_full, gate_full, positions, (start, end))

    heads = attn.num_heads
    q_nope = attn.q_b_proj(q_c)[0].view(n, heads, attn.qk_nope_head_dim)
    mqa_q = q_nope.new_empty((n, heads, lat))
    torch.bmm(q_nope.transpose(0, 1), weights.w_uk_t, out=mqa_q.transpose(0, 1))
    attn_out = layer.impl.forward_mqa_rows(mqa_q, layer.kv_cache, attn_md, start)

    v = attn_out.new_empty((n, heads * attn.v_head_dim))
    torch.bmm(
        attn_out.reshape(n, heads, lat).transpose(0, 1),
        weights.w_uv,
        out=v.view(n, heads, attn.v_head_dim).transpose(0, 1),
    )
    out = attn.o_proj(v)[0]
    if n < rows:
        out = torch.nn.functional.pad(out, (0, 0, 0, rows - n))
    return out
