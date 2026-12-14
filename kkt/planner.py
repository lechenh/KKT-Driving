"""Planner for frozen Drive-JEPA image tokens and eight status features."""

from pathlib import Path
from types import MethodType
import math
import torch
from torch import nn
from .attention import (
    _qkv,
    _valid_mask,
    _masked_logits,
    _logits_fp32,
    _merge_heads,
    EPS,
)
from .covariance import SecondOrder


def attention(
    self,
    query,
    key,
    value,
    key_padding_mask=None,
    need_weights=True,
    attn_mask=None,
    average_attn_weights=True,
    is_causal=False,
    **kwargs
):
    q, k, v = _qkv(self, query, key, value)
    valid = _valid_mask(key_padding_mask, q.size(0), k.size(-2), q.device)
    logits = _masked_logits(
        _logits_fp32(q, k, self.head_dim), valid, attn_mask, is_causal
    )
    r = logits.sigmoid()
    a = (r / (r.sum(-1, keepdim=True) + EPS)).to(v.dtype)
    result = a @ v
    if hasattr(self, "covariance"):
        result = result + self.covariance(a, v)
    output = self.out_proj(_merge_heads(result))
    return output, (a.mean(1) if average_attn_weights else a) if need_weights else None


def explicit_forward(module, inputs):
    # Keep encoder fast paths from bypassing the custom attention.
    return None


class Planner(nn.Module):
    def __init__(self):
        super().__init__()
        self._status_encoding = nn.Linear(8, 256)
        self._keyval_embedding = nn.Embedding(129, 256)
        self._query_embedding = nn.Embedding(8, 256)
        self._transformer = nn.Transformer(
            256, 8, 3, 3, 1024, dropout=0.0, batch_first=True
        )
        self._trajectory_head = nn.Module()
        self._trajectory_head._mlp = nn.Sequential(
            nn.Linear(256, 1024), nn.ReLU(), nn.Linear(1024, 3)
        )
        for layer in self._transformer.encoder.layers:
            layer.self_attn.forward = MethodType(attention, layer.self_attn)
            layer.self_attn.register_forward_pre_hook(explicit_forward)
        for layer in self._transformer.decoder.layers:
            layer.multihead_attn.forward = MethodType(attention, layer.multihead_attn)

    def forward(self, img_feat, status_feature):
        status = self._status_encoding(status_feature)
        src = (
            torch.cat([img_feat, status[:, None]], 1)
            + self._keyval_embedding.weight[None]
        )
        q = self._query_embedding.weight[None].repeat(len(src), 1, 1)
        y = self._trajectory_head._mlp(self._transformer(src, q))
        return torch.cat([y[..., :2], y[..., 2:].tanh() * math.pi], -1)


def load_planner(weights="weights", checkpoint="full.pt", device="cpu"):
    def read(name):
        return torch.load(Path(weights) / name, map_location="cpu", weights_only=True)

    model = Planner()
    model.load_state_dict(read(checkpoint), strict=True)
    cov = SecondOrder()
    cov.load_state_dict(read("covariance.pt"), strict=True)
    model._transformer.decoder.layers[2].multihead_attn.covariance = cov.requires_grad_(
        False
    )
    return model.to(device).eval()
