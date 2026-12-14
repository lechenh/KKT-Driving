"""Frozen A3 L3: attention-weighted covariance residual, per head."""

import torch
from torch import nn


class SecondOrder(nn.Module):
    def __init__(self, diagonal=False):
        super().__init__()
        self.diagonal = diagonal
        n = 32 if diagonal else 528
        self.weight = nn.Parameter(torch.zeros(8, n, 32))
        self.bias = nn.Parameter(torch.zeros(8, 32))
        self.register_buffer("upper", torch.triu_indices(32, 32), persistent=False)

    def covariance(self, a, v):
        # FP32 even when the caller uses autocast; normalization changes statistics only.
        with torch.autocast(device_type=a.device.type, enabled=False):
            a, v = a.float(), v.float()
            p = a / (a.sum(-1, keepdim=True) + 1e-12)
            mu = p @ v
            second = torch.einsum("bhqi,bhid,bhie->bhqde", p, v, v)
            cov = second - mu.unsqueeze(-1) * mu.unsqueeze(-2)
            return (cov + cov.transpose(-1, -2)) * 0.5

    def forward(self, a, v):
        cov = self.covariance(a, v)
        s = (
            cov.diagonal(dim1=-2, dim2=-1)
            if self.diagonal
            else cov[..., self.upper[0], self.upper[1]]
        )
        with torch.autocast(device_type=a.device.type, enabled=False):
            return (
                torch.einsum("bhqi,hio->bhqo", s, self.weight.float())
                + self.bias.float()[None, :, None, :]
            )
