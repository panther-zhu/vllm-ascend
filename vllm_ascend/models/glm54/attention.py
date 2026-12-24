# SPDX-License-Identifier: Apache-2.0

import torch
import torch.nn.functional as F
from vllm.forward_context import get_forward_context

from vllm_ascend.attention.mla_v1 import AscendMLAAttention
from vllm_ascend.attention.sfa_v1 import AscendSFAMetadata
from vllm_ascend.attention.utils import SFA_QSFA_TILE_SIZE, merge_prefill_chunks
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.hisparse.c8 import compact_c8_indices


def _bank_state(
    result: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    active: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    output, maximum, mass = result
    # SFA reports [KV heads, tokens, query groups]. A fully masked bank
    # can leave its output undefined, even though its softmax mass is zero.
    valid = (mass > 0).transpose(0, 1).flatten(1) & active
    lse = (maximum.float() + mass.float().log()).transpose(0, 1).flatten(1)
    return output.masked_fill(~valid.unsqueeze(-1), 0), lse.masked_fill(~valid, -torch.inf)


def _merge_banks(first, window, query_ends: torch.Tensor) -> torch.Tensor:
    # Graph replay can leave both the output and the statistics of padded rows unwritten.
    rows = torch.arange(first[0].shape[0], device=first[0].device, dtype=query_ends.dtype)
    active = rows[:, None] < query_ends[-1]
    main, main_lse = _bank_state(first, active)
    local, local_lse = _bank_state(window, active)
    # At least one LSE must be finite for attention_update, including padding.
    both_empty = (main_lse == -torch.inf) & (local_lse == -torch.inf)
    main_lse = main_lse.masked_fill(both_empty, 0)
    merged, _, _ = merge_prefill_chunks(
        [main.flatten(0, 1).float(), local.flatten(0, 1).float()],
        [main_lse.flatten(), local_lse.flatten()],
        None,
        return_lse=False,
    )
    return merged.view_as(main).to(main.dtype)


def _sfa_indices(indices: torch.Tensor) -> torch.Tensor:
    padding = -indices.shape[-1] % SFA_QSFA_TILE_SIZE
    if padding:
        indices = F.pad(indices, (0, padding), value=-1)
    return indices.unsqueeze(1)


class LoopAttentionImpl:
    """Read the physical layer's history and write only this cycle's window."""

    def __init__(self, source: AscendMLAAttention, window: int):
        self.source = source
        self.window = window
        source.impl.has_kv_reuse_cache = True
        source.impl.use_index_cache = True

    def _attend(
        self,
        q_latent: torch.Tensor,
        q_rope: torch.Tensor,
        window_cache: tuple[torch.Tensor, ...],
        window_metadata: AscendSFAMetadata,
        main_metadata: AscendSFAMetadata,
    ) -> torch.Tensor:
        impl = self.source.impl
        num_tokens = q_latent.shape[0]
        assert window_metadata.positions is not None
        positions = window_metadata.positions[:num_tokens].to(torch.int32)
        selected = impl._get_indexcache_topk_indices(num_tokens).squeeze(1)
        selected = selected.masked_fill((selected < 0) | (selected > positions[:, None]), -1)
        # SFA stops at the first -1. Only saved Top-K can contain holes.
        selected = compact_c8_indices(selected.to(torch.int32))
        start = (positions + 1 - self.window).clamp_min(0)
        local = start[:, None] + torch.arange(self.window, device=positions.device, dtype=torch.int32)
        local = local.masked_fill(local > positions[:, None], -1)
        packed_query = torch.cat((q_latent, q_rope), dim=-1) if impl.uses_packed_sfa_main_cache else None

        def attend_bank(cache, indices, metadata):
            return DeviceOperator.execute_sparse_flash_attention_process(
                impl,
                q_latent,
                q_rope,
                cache,
                indices,
                metadata,
                metadata.cum_query_lens,
                metadata.seq_lens,
                sparse_mode=0,
                return_lse=True,
                packed_query=packed_query,
            )

        first = attend_bank(self.source.kv_cache, _sfa_indices(selected), main_metadata)
        window = attend_bank(window_cache, _sfa_indices(local), window_metadata)
        return _merge_banks(first, window, window_metadata.cum_query_lens)

    def forward(
        self,
        layer_name: str,
        hidden_states: torch.Tensor,
        kv_cache: tuple[torch.Tensor, ...],
        attn_metadata: AscendSFAMetadata | None,
        output: torch.Tensor,
    ) -> torch.Tensor:
        if attn_metadata is None or attn_metadata.num_actual_tokens == 0 or attn_metadata.cum_query_lens.numel() == 0:
            return output.zero_()
        metadata = get_forward_context().attn_metadata
        assert isinstance(metadata, dict)
        main_metadata = metadata[self.source.layer_name]
        impl = self.source.impl
        count = attn_metadata.num_actual_tokens
        cos, sin = impl.position_rope if impl.position_rope is not None else (attn_metadata.cos, attn_metadata.sin)
        assert cos is not None and sin is not None
        q_latent, q_rope = impl.preprocess_kv_reuse(
            hidden_states[:count],
            cos[:count],
            sin[:count],
            target_cache=kv_cache,
            slot_mapping=attn_metadata.slot_mapping[:count],
            attn_metadata=attn_metadata,
        )
        impl._prefetch_o_proj_in_preprocess()
        latent = self._attend(q_latent, q_rope, kv_cache, attn_metadata, main_metadata)
        impl._finalize_o_proj(impl._v_up_proj(latent), output[:count])
        output[count:].zero_()
        return output
