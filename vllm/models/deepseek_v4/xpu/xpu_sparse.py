# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""XPU DeepSeek-V4 attention subclass.

Subclasses the shared `DeepseekV4Attention` ABC and provides XPU-native
Triton kernels for decode (FP8 dequant + BF16 attention) and prefill
(BF16 gathered KV + sparse attention).
"""

from typing import TYPE_CHECKING, ClassVar, cast

import numpy as np
import torch

from vllm.config import VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size, get_tp_group
from vllm.forward_context import get_forward_context
from vllm.model_executor.models.utils import extract_layer_index
from vllm.models.deepseek_v4.attention import DeepseekV4Attention
from vllm.models.deepseek_v4.common.ops import (
    combine_topk_swa_indices,
    compute_global_topk_indices_and_lens,
    dequantize_and_gather_k_cache,
)
from vllm.models.deepseek_v4.sparse_mla import (
    DeepseekV4FlashMLAMetadata,
    DeepseekV4SparseMLABackend,
    DeepseekV4SparseMLAMetadataBuilder,
)
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backend import AttentionCGSupport, CommonAttentionMetadata
from vllm.v1.attention.backends.mla.sparse_swa import (
    DeepseekSparseSWAMetadata,
    DeepseekSparseSWAMetadataBuilder,
)
from vllm.v1.attention.ops.shardq import (
    ShardQMetadata,
    allocate_shardq_buffers,
    build_shardq_split,
    gather_full_sinks_,
    shard_q,
    unshard_out,
)
from vllm.v1.kv_cache_interface import KVCacheSpec
from vllm.v1.worker.workspace import current_workspace_manager

if TYPE_CHECKING:
    from vllm.v1.attention.backends.mla.indexer import (
        DeepseekV32IndexerMetadata,
        DeepseekV32IndexerPrefillMetadata,
    )


def _xpu_ops():
    from vllm._xpu_ops import xpu_ops

    return xpu_ops


def _use_shardq(vllm_config: VllmConfig, prefix: str) -> bool:
    attention_config = vllm_config.attention_config
    parallel_config = vllm_config.parallel_config
    config = vllm_config.model_config.hf_config
    return (
        attention_config.sparse_mla_shard_q
        and get_tensor_model_parallel_world_size() > 1
        and parallel_config.decode_context_parallel_size == 1
        and parallel_config.prefill_context_parallel_size == 1
        and attention_config.hisparse_config is None
        and extract_layer_index(prefix) < config.num_hidden_layers
    )


def _gather_shardq_topk(
    topk_buffer: torch.Tensor,
    prefill_metadata: "DeepseekV32IndexerPrefillMetadata",
) -> None:
    """All-gather ShardQ-split indexer topk rows into full-batch order."""
    split = prefill_metadata.shardq_split
    assert split is not None
    group = get_tp_group()
    sizes = split.num_tokens_per_rank.tolist()
    start = split.num_decode_tokens
    width = topk_buffer.shape[1]
    local = topk_buffer[start : start + sizes[group.rank_in_group], :width]
    gathered = group.all_gatherv(local.contiguous(), dim=0, sizes=sizes)
    if (rows := prefill_metadata.shardq_rows) is None:
        rows = async_tensor_h2d(split.token_ids + start, device=topk_buffer.device)
        prefill_metadata.shardq_rows = rows
    topk_buffer[:, :width].index_copy_(0, rows, gathered)


class DeepseekV4XPUSparseMLAMetadataBuilder(DeepseekV4SparseMLAMetadataBuilder):
    @classmethod
    def get_cudagraph_support(
        cls, vllm_config: VllmConfig, kv_cache_spec: KVCacheSpec
    ) -> AttentionCGSupport:
        spec_config = vllm_config.speculative_config
        if spec_config is not None and spec_config.enable_adaptive_verification:
            return AttentionCGSupport.ALWAYS
        return super().get_cudagraph_support(vllm_config, kv_cache_spec)


class DeepseekV4XPUSparseSWAMetadataBuilder(DeepseekSparseSWAMetadataBuilder):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_shardq = any(
            getattr(layer, "use_shardq", False)
            for layer in (
                self.vllm_config.compilation_config.static_forward_context.values()
            )
        )

    @classmethod
    def get_cudagraph_support(
        cls, vllm_config: VllmConfig, kv_cache_spec: KVCacheSpec
    ) -> AttentionCGSupport:
        spec_config = vllm_config.speculative_config
        if spec_config is not None and spec_config.enable_adaptive_verification:
            return AttentionCGSupport.ALWAYS
        return super().get_cudagraph_support(vllm_config, kv_cache_spec)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
        replay_start: torch.Tensor | None = None,
    ) -> DeepseekSparseSWAMetadata:
        metadata = super().build(
            common_prefix_len,
            common_attn_metadata,
            fast_build=fast_build,
            replay_start=replay_start,
        )
        shardq_meta: ShardQMetadata | None = None
        if self.use_shardq and metadata.num_prefills > 0:
            split = build_shardq_split(common_attn_metadata, self.vllm_config)
            if split is not None:
                shardq_meta = ShardQMetadata(
                    num_decode_tokens=split.num_decode_tokens,
                    num_tokens_per_rank=split.num_tokens_per_rank.tolist(),
                    sequence_parallel=split.sequence_parallel,
                    token_ids=async_tensor_h2d(split.token_ids, device=self.device),
                    local_token_ids_cpu=split.local_token_ids,
                    rank_offsets=async_tensor_h2d(
                        np.r_[0, np.cumsum(split.num_tokens_per_rank)],
                        device=self.device,
                    ),
                )
        metadata.__dict__["shardq"] = shardq_meta
        return metadata


def _dequantize_and_gather_k_cache_xpu(
    out: torch.Tensor,
    k_cache: torch.Tensor,
    seq_lens: torch.Tensor,
    gather_lens: torch.Tensor | None,
    block_table: torch.Tensor,
    block_size: int,
    offset: int,
) -> None:
    """Prefer the SYCL dequant-gather kernel, else the shared Triton one."""
    op = getattr(
        getattr(torch.ops, "_C_cache_ops", None),
        "dequantize_and_gather_k_cache",
        None,
    )
    if op is None:
        dequantize_and_gather_k_cache(
            out, k_cache, seq_lens, gather_lens, block_table, block_size, offset
        )
        return

    op(
        out,
        k_cache.reshape(k_cache.shape[0], -1),
        seq_lens,
        gather_lens,
        block_table,
        block_size,
        offset,
    )


def _cap_chunk_plan(
    chunk_plan: list[tuple[int, int, int, int]], min_reqs: int, area: int
) -> list[tuple[int, int, int, int]]:
    """Re-split prefill chunk plan entries to bound the gathered workspace."""
    capped = []
    for start, end, n, m in chunk_plan:
        step = max(min_reqs, area // max(m, 1))
        for s in range(start, end, step):
            capped.append((s, min(s + step, end), n, m))
    return capped


class DeepseekV4XPUSparseBackend(DeepseekV4SparseMLABackend):
    @staticmethod
    def get_name() -> str:
        return "XPU_V4_MLA_SPARSE"

    @staticmethod
    def get_builder_cls() -> type[DeepseekV4XPUSparseMLAMetadataBuilder]:
        return DeepseekV4XPUSparseMLAMetadataBuilder


class DeepseekV4XPUAttention(DeepseekV4Attention):
    """XPU sparse MLA attention layer for DeepSeek V4."""

    backend_cls = DeepseekV4XPUSparseBackend
    PREFILL_CHUNK_AREA: ClassVar[int] = 16384

    def __init__(self, vllm_config: VllmConfig, prefix: str, *args, **kwargs) -> None:
        super().__init__(vllm_config, prefix, *args, **kwargs)
        self.use_shardq = _use_shardq(vllm_config, prefix)
        self._sinks_full: torch.Tensor | None = None
        self.swa_cache_layer.__dict__["use_shardq"] = self.use_shardq
        if self.use_shardq:
            allocate_shardq_buffers(
                vllm_config,
                self.n_local_heads,
                self.head_dim,
                self.head_dim,
                vllm_config.model_config.dtype,
                vllm_config.model_config.dtype,
            )
            if self.indexer is not None:
                self.indexer.k_cache.use_shardq = True
                self.indexer.k_cache.use_sp_shardq = False

    def process_weights_after_loading(self) -> None:
        if self.use_shardq:
            self._sinks_full = gather_full_sinks_(self.attn_sink, self._sinks_full)

    def _fused_qnorm_rope_kv_insert(self, q, kv, positions, attn_metadata):
        if not isinstance(attn_metadata, dict):
            # Profile run: no-op, just return q (no padding needed on XPU).
            return q

        swa_metadata = cast(
            DeepseekSparseSWAMetadata | None,
            attn_metadata.get(self.swa_cache_layer.prefix),
        )
        assert swa_metadata is not None

        _xpu_ops().deepseek_qnorm_rope_kv_insert(
            q,
            kv,
            self.swa_cache_layer.kv_cache,
            swa_metadata.slot_mapping,
            positions,
            self.rotary_emb.cos_sin_cache,
            self.eps,
            swa_metadata.block_size,
            "fp8_ds_mla",
        )
        return q

    @classmethod
    def get_padded_num_q_heads(cls, num_heads: int) -> int:
        return num_heads

    def _o_proj(self, o: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        # Precomputed [G, K, N] weight view and [G, K/bs, N/bs] scale.
        wo_a_weight = self.wo_a.bmm_weight
        wo_a_scale = self.wo_a.bmm_scale

        o_fp8, o_scale = _xpu_ops().deepseek_inv_rope_fp8_quant(
            o,
            positions,
            self.rotary_emb.cos_sin_cache,
            n_groups=self.n_local_groups,
            heads_per_group=self.n_local_heads // self.n_local_groups,
            nope_dim=self.nope_head_dim,
            rope_dim=self.rope_head_dim,
            use_mxfp8=wo_a_scale.dtype == torch.float8_e8m0fnu,
        )

        z = torch.ops.vllm.xpu_fp8_bmm(
            o_fp8,
            wo_a_weight,
            torch.bfloat16,
            o_scale,
            wo_a_scale,
            None,
        )

        z = z.transpose(0, 1).flatten(1)
        return self.wo_b(z)

    def forward_mqa(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        positions: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        assert output.dtype == q.dtype, (
            f"output buffer dtype {output.dtype} must match q dtype {q.dtype}"
        )

        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata

        if attn_metadata is None:
            # Warmup dummy run: reserve workspace, skip actual kernels.
            swa_only = self.compress_ratio <= 1
            N = (
                0
                if swa_only
                else (self.max_model_len + self.compress_ratio - 1)
                // self.compress_ratio
            )
            M = N + self.window_size + self.max_num_batched_tokens
            current_workspace_manager().get_simultaneous(
                ((self.PREFILL_CHUNK_SIZE, M, q.shape[-1]), torch.bfloat16),
            )
            output.zero_()
            return

        assert isinstance(attn_metadata, dict)
        assert output.shape == q.shape, (
            f"output buffer shape {output.shape} must match q shape {q.shape}"
        )
        flashmla_metadata = cast(
            DeepseekV4FlashMLAMetadata | None, attn_metadata.get(self.prefix)
        )
        swa_metadata = cast(
            DeepseekSparseSWAMetadata | None,
            attn_metadata.get(self.swa_cache_layer.prefix),
        )
        assert swa_metadata is not None

        swa_only = self.compress_ratio <= 1
        self_kv_cache = self.kv_cache if not swa_only else None
        swa_kv_cache = self.swa_cache_layer.kv_cache

        # Split prefill and decode
        num_decodes = swa_metadata.num_decodes
        num_prefills = swa_metadata.num_prefills
        num_decode_tokens = swa_metadata.num_decode_tokens
        num_actual_tokens = num_decode_tokens + swa_metadata.num_prefill_tokens

        if num_prefills > 0:
            shardq = (
                cast(ShardQMetadata | None, swa_metadata.__dict__.get("shardq"))
                if self.use_shardq
                else None
            )
            indexer_split_topk = False
            if self.indexer is not None:
                indexer_meta = cast(
                    "DeepseekV32IndexerMetadata | None",
                    attn_metadata.get(self.indexer.k_cache.prefix),
                )
                if (
                    indexer_meta is not None
                    and indexer_meta.prefill is not None
                    and indexer_meta.prefill.shardq_split is not None
                ):
                    if shardq is not None:
                        indexer_split_topk = True
                    else:
                        assert self.topk_indices_buffer is not None
                        _gather_shardq_topk(
                            self.topk_indices_buffer, indexer_meta.prefill
                        )

            if shardq is not None:
                _, prefill_q = shard_q(q[:num_actual_tokens], shardq)
                prefill_out = torch.empty_like(prefill_q)
                self._forward_prefill(
                    q=prefill_q,
                    positions=positions[num_decode_tokens:num_actual_tokens],
                    compressed_k_cache=self_kv_cache,
                    swa_k_cache=swa_kv_cache,
                    output=prefill_out,
                    attn_metadata=flashmla_metadata,
                    swa_metadata=swa_metadata,
                    shardq=shardq,
                    indexer_split_topk=indexer_split_topk,
                )
                restored = unshard_out(prefill_out, shardq, None)
                output[num_decode_tokens:num_actual_tokens].copy_(
                    restored[num_decode_tokens:]
                )
            else:
                self._forward_prefill(
                    q=q[num_decode_tokens:num_actual_tokens],
                    positions=positions[num_decode_tokens:num_actual_tokens],
                    compressed_k_cache=self_kv_cache,
                    swa_k_cache=swa_kv_cache,
                    output=output[num_decode_tokens:num_actual_tokens],
                    attn_metadata=flashmla_metadata,
                    swa_metadata=swa_metadata,
                )
        if num_decodes > 0:
            self._forward_decode(
                q=q[:num_decode_tokens],
                kv_cache=self_kv_cache,
                swa_metadata=swa_metadata,
                attn_metadata=flashmla_metadata,
                swa_only=swa_only,
                output=output[:num_decode_tokens],
            )

    def _forward_decode(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor | None,
        swa_metadata: "DeepseekSparseSWAMetadata",
        attn_metadata: DeepseekV4FlashMLAMetadata | None,
        swa_only: bool,
        output: torch.Tensor,
    ) -> None:
        num_decodes = swa_metadata.num_decodes
        num_decode_tokens = swa_metadata.num_decode_tokens

        topk_indices = None
        topk_lens = None
        if not swa_only:
            assert attn_metadata is not None
            assert swa_metadata.is_valid_token is not None
            block_size = attn_metadata.block_size // self.compress_ratio
            is_valid = swa_metadata.is_valid_token[:num_decode_tokens]
            if self.compress_ratio == 4:
                # C4A: local indices differ per layer (filled by Indexer).
                assert self.topk_indices_buffer is not None
                global_indices, topk_lens = compute_global_topk_indices_and_lens(
                    self.topk_indices_buffer[:num_decode_tokens],
                    swa_metadata.token_to_req_indices,
                    attn_metadata.block_table[:num_decodes],
                    block_size,
                    is_valid,
                )
                topk_indices = global_indices.view(num_decode_tokens, 1, -1)
            else:
                # C128A: pre-computed during metadata build.
                topk_indices = attn_metadata.c128a_global_decode_topk_indices
                topk_lens = attn_metadata.c128a_decode_topk_lens

        swa_indices = swa_metadata.decode_swa_indices
        swa_lens = swa_metadata.decode_swa_lens

        assert swa_indices is not None and swa_lens is not None
        _xpu_ops().sparse_mla_decode(
            q=q,
            kv_cache=self.swa_cache_layer.kv_cache,
            extra_kv_cache=kv_cache,
            swa_only=swa_only,
            indices=swa_indices,
            topk_length=swa_lens,
            extra_indices=topk_indices,
            extra_topk_length=topk_lens,
            head_dim=self.head_dim,
            nope_head_dim=self.nope_head_dim,
            rope_head_dim=self.rope_head_dim,
            attn_sink=self.attn_sink,
            softmax_scale=self.scale,
            output=output,
        )

    def _forward_prefill(
        self,
        q: torch.Tensor,
        positions: torch.Tensor,
        compressed_k_cache: torch.Tensor | None,
        swa_k_cache: torch.Tensor,
        output: torch.Tensor,
        attn_metadata: DeepseekV4FlashMLAMetadata | None,
        swa_metadata: DeepseekSparseSWAMetadata,
        shardq: ShardQMetadata | None = None,
        indexer_split_topk: bool = False,
    ) -> None:
        swa_only = attn_metadata is None

        num_prefill_tokens = swa_metadata.num_prefill_tokens
        num_decodes = swa_metadata.num_decodes
        num_decode_tokens = swa_metadata.num_decode_tokens

        if shardq is not None:
            if self._sinks_full is None:
                self._sinks_full = gather_full_sinks_(self.attn_sink, self._sinks_full)
            attn_sink = self._sinks_full
            local_token_ids_cpu = shardq.local_token_ids_cpu
            local_token_ids = shardq.local_token_ids
        else:
            attn_sink = self.attn_sink
            local_token_ids_cpu = None
            local_token_ids = None

        # Use pre-computed prefill metadata.
        seq_lens = swa_metadata.prefill_seq_lens
        gather_lens = swa_metadata.prefill_gather_lens
        assert seq_lens is not None
        assert gather_lens is not None

        # Derive prefill-local token offsets from the full query_start_loc_cpu.
        query_start_loc_cpu = swa_metadata.query_start_loc_cpu
        query_start_loc = swa_metadata.query_start_loc
        assert query_start_loc_cpu is not None
        assert query_start_loc is not None
        prefill_token_base = query_start_loc_cpu[num_decodes]

        if not swa_only:
            if self.compress_ratio == 4:
                assert self.topk_indices_buffer is not None
                n_topk_rows = q.shape[0] if indexer_split_topk else num_prefill_tokens
                topk_indices = self.topk_indices_buffer[
                    num_decode_tokens : num_decode_tokens + n_topk_rows
                ]
            else:
                # C128A: pre-computed during metadata build.
                assert attn_metadata is not None
                assert attn_metadata.c128a_prefill_topk_indices is not None
                topk_indices = attn_metadata.c128a_prefill_topk_indices
            top_k = topk_indices.shape[-1]
        else:
            assert self.topk_indices_buffer is not None
            topk_indices = self.topk_indices_buffer[num_decode_tokens:]
            top_k = 0

        chunk_plan = _cap_chunk_plan(
            swa_metadata.get_prefill_chunk_plan(
                compress_ratio=self.compress_ratio,
                prefill_chunk_size=self.PREFILL_CHUNK_SIZE,
            ),
            self.PREFILL_CHUNK_SIZE,
            self.PREFILL_CHUNK_AREA,
        )

        workspace_manager = current_workspace_manager()
        for chunk_start, chunk_end, chunk_N, chunk_M in chunk_plan:
            query_start = int(
                query_start_loc_cpu[num_decodes + chunk_start] - prefill_token_base
            )
            query_end = int(
                query_start_loc_cpu[num_decodes + chunk_end] - prefill_token_base
            )
            if shardq is not None:
                assert local_token_ids_cpu is not None and local_token_ids is not None
                local_lo = int(
                    np.searchsorted(local_token_ids_cpu, query_start, side="left")
                )
                local_hi = int(
                    np.searchsorted(local_token_ids_cpu, query_end, side="left")
                )
                if local_lo == local_hi:
                    continue
                chunk_local_rel = local_token_ids[local_lo:local_hi] - query_start
            else:
                local_lo = 0
                local_hi = 0
                chunk_local_rel = None

            chunk_size = chunk_end - chunk_start
            kv = workspace_manager.get_simultaneous(
                ((chunk_size, chunk_M, q.shape[-1]), torch.bfloat16),
            )[0]
            if not swa_only:
                # Gather compressed KV
                assert attn_metadata is not None
                block_table = attn_metadata.block_table[num_decodes:]
                _dequantize_and_gather_k_cache_xpu(
                    kv[:chunk_size],
                    compressed_k_cache,
                    seq_lens=seq_lens[chunk_start:chunk_end] // self.compress_ratio,
                    gather_lens=None,
                    block_table=block_table[chunk_start:chunk_end],
                    block_size=attn_metadata.block_size // self.compress_ratio,
                    offset=0,
                )

            # Gather SWA KV
            swa_block_table = swa_metadata.block_table[num_decodes:]
            _dequantize_and_gather_k_cache_xpu(
                kv[:chunk_size],
                swa_k_cache,
                seq_lens=seq_lens[chunk_start:chunk_end],
                gather_lens=gather_lens[chunk_start:chunk_end],
                block_table=swa_block_table[chunk_start:chunk_end],
                block_size=swa_metadata.block_size,
                offset=chunk_N,
            )

            # Combine the topk indices and SWA indices for gathered KV cache
            if indexer_split_topk:
                assert chunk_local_rel is not None
                chunk_topk = topk_indices.new_empty((query_end - query_start, top_k))
                chunk_topk[chunk_local_rel] = topk_indices[local_lo:local_hi]
            else:
                chunk_topk = topk_indices[query_start:query_end]

            combined_indices, combined_lens = combine_topk_swa_indices(
                chunk_topk,
                query_start_loc[
                    num_decodes + chunk_start : num_decodes + chunk_end + 1
                ],
                seq_lens[chunk_start:chunk_end],
                gather_lens[chunk_start:chunk_end],
                self.window_size,
                self.compress_ratio,
                top_k,
                chunk_M,
                chunk_N,
            )

            if shardq is not None:
                assert chunk_local_rel is not None
                local_indices = combined_indices[chunk_local_rel]
                local_lens = combined_lens[chunk_local_rel]
                chunk_q = q[local_lo:local_hi]
                chunk_out = output[local_lo:local_hi]
            else:
                local_indices = combined_indices
                local_lens = combined_lens
                chunk_q = q[query_start:query_end]
                chunk_out = output[query_start:query_end]

            kv_ws = kv[:chunk_size].reshape(-1, 1, q.shape[-1])
            _xpu_ops().sparse_mla_prefill(
                q=chunk_q,
                kv=kv_ws,
                indices=local_indices.unsqueeze(1),
                sm_scale=self.scale,
                d_v=q.shape[-1],
                attn_sink=attn_sink,
                topk_length=local_lens,
                output=chunk_out,
            )
