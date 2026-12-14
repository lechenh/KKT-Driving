import torch
from kkt.planner import load_planner
from kkt.fused_ttc import smoke_test

torch.manual_seed(0)
with torch.no_grad():
    for name in ["anchor.pt", "stage1.pt", "full.pt"]:
        y = load_planner(checkpoint=name)(torch.randn(2, 128, 256), torch.randn(2, 8))
        assert y.shape == (2, 8, 3) and torch.isfinite(y).all()
        print(name, tuple(y.shape))
smoke_test()

import numpy as np
from kkt.supervision import select

p = np.zeros((8, 3))
bank = np.stack([p + 1, p + 0.1, p])
assert np.array_equal(select(p, bank, [1, 0.998, 0.995], 0, p), bank[1])
assert np.array_equal(select(p, bank, [0.98, 0.98, 0.98], 0, p), p)
print("Selection and fallback passed")
