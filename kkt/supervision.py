"""Selection uses raw L1. Training normalizes length weights across the batch."""

import torch
import numpy as np
from .fused_ttc import costs

STAGE1 = (0.2752087805815178, 0.16261316675350793, 0.0009333052486181259)
STAGE2 = (0.82562634, 0.60, 0.0025)


def select(reference, candidates, scores, original, human):
    """One scene, PDMS in [0,1]. original indexes the nominal best."""
    if len(candidates) == 0:
        return human
    s = np.asarray(scores, dtype=np.float64) * 100
    if s.shape != (len(candidates),) or not np.all((0 <= s) & (s <= 100)):
        raise ValueError("Expected one finite fractional score per trajectory")
    if s.max() < 99 - 1e-6:
        return human
    if s[original] != s.max():
        raise ValueError("Nominal expert must maximize score")
    valid = s >= max(99 - 1e-6, s[original] - 0.25 - 1e-6)
    distance = np.abs(candidates - reference).mean((-2, -1))
    k = int(np.where(valid, distance, np.inf).argmin())
    return candidates[original if distance[original] <= distance[k] else k]


def objective(pred, gt, geometry, coefficients=STAGE2):
    length = torch.linalg.vector_norm(torch.diff(gt[..., :2], dim=1), dim=-1).sum(-1)
    weights = 1 / (5 + length)
    il = ((pred - gt).abs().mean((1, 2)) * weights).sum() / weights.sum()
    safety = costs(pred, geometry)[0].mean(0)
    total = il + (pred.new_tensor(coefficients) * safety).sum()
    return total, il, safety
