from __future__ import annotations

import math
import types
from typing import Dict, Optional

import torch
import torch.nn.functional as F
from torch import nn

EPS = 1e-6


def _split_heads(x: torch.Tensor, num_heads: int, head_dim: int) -> torch.Tensor:
    b, l, _ = x.shape
    return x.view(b, l, num_heads, head_dim).transpose(1, 2)


def _merge_heads(x: torch.Tensor) -> torch.Tensor:
    b, h, l, d = x.shape
    return x.transpose(1, 2).contiguous().view(b, l, h * d)


def _valid_mask(
    key_padding_mask: Optional[torch.Tensor], b: int, l: int, device: torch.device
) -> torch.Tensor:
    """[B,1,1,L] bool, True = valid memory token."""
    if key_padding_mask is None:
        return torch.ones(b, 1, 1, l, dtype=torch.bool, device=device)
    return (~key_padding_mask).view(b, 1, 1, l)


def _masked_logits(
    logits: torch.Tensor,
    valid: torch.Tensor,
    attn_mask: Optional[torch.Tensor],
    is_causal: bool,
) -> torch.Tensor:
    """Add additive/boolean attention mask and padding mask to logits."""
    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            logits = logits.masked_fill(attn_mask, float("-inf"))
        else:
            # Supports [Lq,Lm], [B*H,Lq,Lm] and [B,H,Lq,Lm].  For [B*H,...]
            # reshape to [B,H,...] when the leading size matches.
            if (
                attn_mask.dim() == 3
                and attn_mask.shape[0] == logits.shape[0] * logits.shape[1]
            ):
                attn_mask = attn_mask.view(
                    logits.shape[0],
                    logits.shape[1],
                    attn_mask.shape[1],
                    attn_mask.shape[2],
                )
            logits = logits + attn_mask
    if is_causal:
        lq, lm = logits.shape[-2], logits.shape[-1]
        causal = torch.ones(lq, lm, dtype=torch.bool, device=logits.device).triu(1)
        logits = logits.masked_fill(causal, float("-inf"))
    return logits.masked_fill(~valid, float("-inf"))


def _qkv(
    self: nn.MultiheadAttention,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
):
    d = self.embed_dim
    w, b = self.in_proj_weight, self.in_proj_bias
    q = F.linear(query, w[:d], None if b is None else b[:d])
    k = F.linear(key, w[d : 2 * d], None if b is None else b[d : 2 * d])
    v = F.linear(value, w[2 * d :], None if b is None else b[2 * d :])
    q = _split_heads(q, self.num_heads, self.head_dim)
    k = _split_heads(k, self.num_heads, self.head_dim)
    v = _split_heads(v, self.num_heads, self.head_dim)
    return q, k, v


def _logits_fp32(q: torch.Tensor, k: torch.Tensor, head_dim: int) -> torch.Tensor:
    # FP32 logits avoid sigmoid / norm overflow under bf16 autocast.
    return torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(head_dim)
