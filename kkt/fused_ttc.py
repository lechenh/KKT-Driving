"""Gate each braking term with the same actor's short-horizon footprint risk."""

import torch
import torch.nn.functional as F
from .costs import costs as braking_costs, worst
from .projected_ttc import projected_gaps, MARGIN, SIGMA


def fuse_targets(near, gaps):
    # Minimize over projection offsets only, preserving time and actor identity.
    nearest = gaps.amin(dim=2)
    count = nearest.shape[1]
    braking = near[:, :count]
    weighted = braking * torch.sigmoid((MARGIN - nearest) / SIGMA)
    active = ((nearest < MARGIN) & (braking > 0)).flatten(1).any(-1)
    # Omit unsupported end times, while preserving the original aggregation axes.
    padded = F.pad(weighted, (0, 0, 0, near.shape[1] - count))
    return worst(padded.flatten(1), -1), active


def costs(poses, data, mode="fusion"):
    if mode == "braking-distance":
        return braking_costs(poses, data)
    if mode != "fusion":
        raise ValueError(f"Unsupported TTC mode: {mode}")
    original, active, near = braking_costs(poses, data, return_ttc_terms=True)
    ttc, trigger = fuse_targets(near, projected_gaps(poses, data))
    return torch.cat((original[:, :2], ttc[:, None]), 1), torch.cat(
        (active[:, :2], trigger[:, None]), 1
    )


def smoke_test():
    # A risky actor with no braking cost must not open another actor's gate.
    risk = torch.tensor([[[[-0.1, 3.0], [-0.1, 3.0]]]], requires_grad=True)
    misplaced = torch.tensor([[[0.0, 2.0], [10.0, 10.0]]])
    matching = torch.tensor([[[2.0, 0.0], [10.0, 10.0]]])
    quiet, quiet_on = fuse_targets(misplaced, risk)
    active, on = fuse_targets(matching, risk)
    assert not quiet_on.item() and on.item()
    assert quiet.item() < 1e-5 and active.item() > 1
    active.sum().backward()
    assert risk.grad[..., :1].abs().sum() > 0 and torch.isfinite(risk.grad).all()
    print(
        "Fusion actor pairing, horizon mask, and gate gradient checks passed.",
        flush=True,
    )


if __name__ == "__main__":
    smoke_test()
