"""Cached-feature training. Use the official evaluator separately."""

import argparse
import math
from pathlib import Path
import numpy as np
import torch
from kkt.cache import Scenes, collate
from kkt.planner import load_planner
from kkt.supervision import objective, STAGE1, STAGE2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, choices=[1, 2], required=True)
    for key in ["visual", "physical", "out"]:
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--experts", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if bool(args.experts) != (args.stage == 2):
        parser.error("Supply --experts only for stage 2")
    ds = Scenes(args.visual, args.physical, args.experts)
    if len(ds) != 100928 or (args.stage == 2 and len(ds.targets) != 98795):
        raise ValueError("Expected full paper split and replacement coverage")
    args.out.mkdir(parents=True, exist_ok=False)
    seed = 20261202
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt, coef, horizon = {1: ("anchor.pt", STAGE1, 3), 2: ("stage1.pt", STAGE2, 5)}[
        args.stage
    ]
    net = load_planner(checkpoint=ckpt, device=device)
    # Preserve the original eval-mode forward with gradients enabled.
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-5, weight_decay=1e-4)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, horizon * math.ceil(len(ds) / 32), eta_min=1e-6
    )
    ids = np.arange(len(ds))
    for epoch in range(1, 4):
        order = np.concatenate(
            [
                rng.permutation(ids[i * 512 : (i + 1) * 512])
                for i in rng.permutation(math.ceil(len(ds) / 512))
            ]
        )
        batches = torch.utils.data.DataLoader(
            ds,
            batch_size=32,
            sampler=order,
            num_workers=args.workers,
            collate_fn=collate,
            pin_memory=device == "cuda",
        )
        totals = np.zeros(5)
        for _, x, h, y, geo in batches:
            pred = net(x.float().to(device), h.float().to(device))
            loss, il, raw = objective(
                pred, y.to(device), {k: v.to(device) for k, v in geo.items()}, coef
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            lr.step()
            totals += np.array([loss.item(), il.item(), *raw.detach().tolist()]) * len(
                y
            )
        print(epoch, "total IL DAC NC TTC", totals / len(ds), flush=True)
        torch.save(
            {k: v for k, v in net.state_dict().items() if ".covariance." not in k},
            args.out / f"epoch_{epoch}.pt",
        )


if __name__ == "__main__":
    main()
