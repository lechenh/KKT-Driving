# KKT-Drive

**KKT-Inspired Learning for Balancing Safety and Progress in Driving Planners**

[![arXiv](https://img.shields.io/badge/arXiv-2612.22782-b31b1b.svg)](https://arxiv.org/abs/2612.22782)
[![Paper](https://img.shields.io/badge/Paper-PDF-blue.svg)](https://arxiv.org/pdf/2612.22782)

![Overview](assets/overview.png)

This is the feature-level research implementation for a Drive-JEPA planner on NAVSIM v1. Training combines continuous safety costs with static near-optimal trajectory targets. Inference takes frozen visual features and ego status and returns one trajectory. No expert bank or safety cache is used at inference.

## Quick start

Tested with Python 3.10 and PyTorch 2.7.0. Install the appropriate PyTorch build for your device, then run from this directory.

~~~bash
python -m pip install -r requirements.txt
python smoke.py
~~~

~~~python
import torch
from kkt.planner import load_planner

model = load_planner("weights", "full.pt", device="cpu")
batch = torch.load("features.pt", map_location="cpu", weights_only=True)
with torch.no_grad():
    poses = model(batch["img_feat"].float(), batch["status_feature"].float())
~~~

Supply your own feature file. Inputs are Drive-JEPA visual tokens [B,128,256] after the frozen visual branch and status [B,8] in the original feature order. Output [B,8,3] contains ego-relative rear-axle x, y in meters and heading in radians at 0.5 s intervals through 4 s. Raw camera images require a separate compatible Drive-JEPA visual pipeline. Synthetic smoke inputs only check interfaces.

## Checkpoints

|File|Role|NavTest PDMS|
|---|---|---:|
|anchor.pt|Initial attention planner|90.4278|
|stage1.pt|Human targets with safety supervision, epoch 2|91.3940|
|full.pt|Static near-optimal targets with safety supervision, epoch 3|92.2628|
|covariance.pt|Frozen covariance correction required by all three|—|

Place all four in weights/. SHA256SUMS covers the released files. The full checkpoint is the Turing reproduction. Its historical NAVSIM v1 evaluation over 12,146 scenes gave NC 98.4275, DAC 98.6168, TTC 94.7225, EP 89.1174, Comfort 99.9259 and 347 zero scores. See results/navtest.json. Historical model development included exploratory NavTest comparisons. These are archived scores, not a new held-out evaluation.

## Training from prepared caches

Install the original NAVSIM v1 environment including nuplan-devkit and Shapely 2. See [cache contract](CACHE.md). Data, visual encoder, candidate bank, feature generation and official evaluation are external. Use the official NAVSIM evaluator on the output poses with their corresponding scene tokens.

~~~bash
python train.py --stage 1 --visual data/visual/train --physical data/physical --out runs/human
python train.py --stage 2 --visual data/visual/train --physical data/physical --experts data/experts.npz --out runs/structured
~~~

Each command starts independently from the supplied checkpoint. Stage II uses weights/stage1.pt. To reproduce the static targets, run that model once on each training scene, then call kkt.supervision.select with pre-scored candidates for that token. Use fractional PDMS. Select minimum raw mean L1 within 0.25 percentage points of the top score and at least 99/100. Preserve the nominal best on distance ties. Fall back to human targets when none qualify.

|Stage|DAC|NC|Fusion TTC|Epochs run / cosine horizon|
|---|---:|---:|---:|---:|
|I|0.27520878|0.16261317|0.000933305|3 / 3|
|II|0.82562634|0.60|0.0025|3 / 5|

The IL coefficient is one. The training loss normalizes inverse trajectory-length weights across the batch. Both stages use FP32, seed 20261202, batch 32, AdamW, weight decay 1e-4, gradient clipping at 1.0 and cosine learning rate from 1e-5 toward 1e-6. The visual branch and covariance mapping remain frozen. No independent progress loss or KKT solver is used.

## Figures

[Empirical gradient analysis](assets/empirical_gradient_analysis.pdf) · [Expert selection](assets/expert_selection_statistics.pdf) · [Method overview](assets/main_fig.pdf)

## Scope and dependencies

The planner follows Drive-JEPA. Evaluation uses NAVSIM v1 and nuPlan map conventions. Training uses pre-scored DriveSTA trajectories. Obtain external assets from their respective providers under their applicable terms. This package contains no raw training scenes. It is a research artifact for offline use. No deployment safety guarantee is implied.

## Citation

If you find our work useful, please consider citing:

```bibtex
@article{hu2026kkt,
  title={KKT-Inspired Learning for Balancing Safety and Progress in Driving Planners},
  author={Hu, Lechen and Chen, Zhengxian and Wang, Maolin and Liang, Zhirong and Zhang, Mingxuan and Li, Jun},
  journal={arXiv preprint arXiv:2612.22782},
  year={2026}
}
```
