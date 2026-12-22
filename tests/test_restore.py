# Copyright 2026 Edgar Uribe
# SPDX-License-Identifier: Apache-2.0
"""A small test without any download. Run: python tests/test_restore.py   (under a minute)

Made-up weights get a made-up low-rank change, are rounded like a merge into bf16 or fp16, and the change is computed back from the rounded file."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from restore import cells, expected_error, fit, grid_step


def merged(rows, columns, rank, steps, dtype, digits, seed):
    """original g, rounded sum x, true change L with a typical size of `steps` steps of the format"""
    coins = torch.Generator().manual_seed(seed)
    g = (torch.randn(rows, columns, generator=coins) * 0.05).to(dtype).float()
    L = torch.randn(rows, rank, generator=coins) @ torch.randn(rank, columns, generator=coins)
    L *= steps * float(((grid_step(g, digits)**2).mean() / (L**2).mean())**0.5)
    return g, (g + L).to(dtype).float(), L


def test_limits():
    """The true change always lies between the two limits."""
    for dtype, digits in ((torch.bfloat16, 8), (torch.float16, 11)):
        g, x, L = merged(500, 500, 3, 0.3, dtype, digits, 0)
        _, low, high, step = cells(x, g, digits)
        slack = step * 1e-3
        assert bool(((L >= low - slack) & (L <= high + slack)).all())
    print("limits: hold for 250,000 numbers in both formats")


def test_restore():
    for dtype, digits, name in ((torch.bfloat16, 8, "bf16"), (torch.float16, 11, "fp16")):
        for steps in (0.02, 0.1, 0.4):
            g, x, L = merged(700, 900, 4, steps, dtype, digits, 1)
            B, A, info = fit(x, g, digits)
            size = float(L.norm())
            file = float(((x - g) - L).norm()) / size
            back = float((B @ A.T - L).norm()) / size
            c = info["moved_per_unknown"]
            print(f"{name}, change of {steps:4} steps: the file is wrong by {file:6.1%}, after restoring {back:5.1%} (own check {info['error']:5.1%}, law {expected_error(c):5.1%}, c = {c:.1f})")
            assert back < 3 * expected_error(c) and abs(info["error"] - back) < 0.05


def test_nothing_to_find():
    """If too few weights moved, the program says so instead of making something up."""
    g, x, _ = merged(400, 400, 20, 0.002, torch.bfloat16, 8, 2)
    B, _, info = fit(x, g, 8)
    assert B is None or info["error"] > 0.5
    print("too few clues: noticed")


if __name__ == "__main__":
    test_limits()
    test_restore()
    test_nothing_to_find()
