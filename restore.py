# Copyright 2026 Edgar Uribe
# SPDX-License-Identifier: Apache-2.0
"""Bring back a fine-tune that was rounded away when it was merged into a 16-bit file.

A merged file stores x = round(g + L): the original weights g plus a small change L, rounded to the 16-bit grid. Gentle training makes such small
changes that most of them vanish in the rounding. But every stored number still says between which two limits its change must have been, and a LoRA
has far fewer unknowns than the matrix has numbers. So the whole change can often be computed back, including the part that vanished.

  python restore.py ORIGINAL MERGED OUT          writes the change as an ordinary LoRA adapter (PEFT format) into the new folder OUT
  python restore.py compare ADAPTER_1 ADAPTER_2  how far is the second adapter from the first one? (for tests where you know the truth)
  python restore.py law                          what to expect: moved weights per unknown -> error

ORIGINAL, MERGED, ADAPTER: folders with safetensors files, or names on the Hugging Face Hub.
Options: --workers N (matrices at the same time, default 2), --only TEXT (only matrices whose name matches this pattern)

The program hides 5% of the stored numbers from itself and checks its answer on them. Matrices that fail this check are left out and listed in
OUT/restore.json. Needs numpy, scipy, torch, safetensors. Runs on the processor."""
import argparse
import glob
import json
import math
import os
import re
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, svds
from scipy.special import erf

warnings.filterwarnings("ignore", message="Sparse invariant")
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
DIGITS = {"BF16": 8, "F16": 11}     # significant bits of the two formats


# ---------------------------------------------------------------- what the stored numbers say

def grid_step(v, digits):
    """Distance between neighboring numbers of the format, at the size of v."""
    smallest = 2.0**-14 if digits == 11 else 2.0**-60
    power = (v.view(torch.int32) & 0x7F800000).view(torch.float32)      # the power of two at or below |v|
    return power.clamp_min(smallest) * 2.0**(1 - digits)


def cells(x, g, digits):
    """The visible change x - g, and the limits between which the true change must lie."""
    change = x - g
    step = grid_step(x, digits)
    size = x.abs()
    toward_zero = torch.where(size == step * 2.0**(digits - 1), step / 2, step)     # below a power of two the steps are half as wide
    positive = x >= 0
    low = change - torch.where(positive, toward_zero, step) / 2
    high = change + torch.where(positive, step, toward_zero) / 2
    return change, low, high, step


def typical_size(change, step):
    """Typical size of the true change: the one that explains best which weights moved and which didn't, step size by step size."""
    e = torch.log2(step).round().int().ravel()
    first = int(e.min())
    count = torch.bincount(e - first).double().numpy()
    moved = torch.bincount(e - first, (change.ravel() != 0).double()).numpy()
    steps = 2.0**(np.arange(len(count)) + first)
    sizes = 2.0**np.arange(first - 2, first + len(count) + 2, 0.05)
    stay = np.clip(erf(steps[None] / (2 * 2**0.5 * sizes[:, None])), 1e-12, 1 - 1e-12)
    return float(sizes[np.argmax((moved * np.log1p(-stay) + (count - moved) * np.log(stay)).sum(1))])


# ---------------------------------------------------------------- the first directions

def top_singular(M, k, vectors=False):
    """The largest singular values of a matrix, and the vectors if wanted. Matrices with many zeros go through a sparse product."""
    k = min(k, min(M.shape) - 2)
    if float((M != 0).float().mean()) < 0.1:
        nz = torch.nonzero(M, as_tuple=True)
        op = csr_matrix((M[nz].double().numpy(), (nz[0].numpy(), nz[1].numpy())), shape=tuple(M.shape))
    else:
        M = M.to(torch.float32)
        Mt = M.T.contiguous()

        def times(A):
            def product(v):
                y = A @ torch.from_numpy(np.ascontiguousarray(v, np.float32)).view(A.shape[1], -1)
                return y.numpy().astype(np.float64).reshape((A.shape[0],) if v.ndim == 1 else (A.shape[0], -1))
            return product
        op = LinearOperator(tuple(M.shape), matvec=times(M), rmatvec=times(Mt), matmat=times(M), rmatmat=times(Mt), dtype=np.float64)
    start = np.random.default_rng(0).normal(size=min(M.shape))
    r = svds(op, k=k, return_singular_vectors=vectors, v0=start, tol=1e-4 if vectors else 2e-3)
    if not vectors:
        return np.sort(r)[::-1]
    order = np.argsort(r[1])[::-1]
    return r[1][order], r[2][order].T


def visible_directions(V, step, size, rng, k=48):
    """Directions in V that are louder than chance. Chance is measured by giving every entry a random sign.
    Rare huge jumps of coarse numbers drown everything else, so several limits for the step are tried out."""
    best = None
    coins = torch.Generator().manual_seed(int(rng.integers(2**31)))
    for limit in (1.5, 3, 6, 12, 24, 1e9):
        Z = torch.where(step <= limit * size, V, 0.0)
        used = int((Z != 0).sum())
        if used < 50 or (best and used == best[3]):
            continue
        signal = top_singular(Z, 1)[0]
        chance = max(top_singular(Z * torch.randint(0, 2, Z.shape, generator=coins).mul_(2).sub_(1), 1)[0] for _ in range(2))
        if best is None or signal / chance > best[0]:
            best = (signal / chance, limit, chance, used)
    if best is None:
        return 0, None
    _, limit, chance, _ = best
    values, A = top_singular(torch.where(step <= limit * size, V, 0.0), k, True)
    n = int((values > 1.05 * chance).sum())
    n = min(len(values), 2 * n + 2) if n else 0      # a few more than visible: the fit switches off those it doesn't need
    return n, A[:, :n]


# ---------------------------------------------------------------- the fit

def svd(M):
    try:
        return torch.linalg.svd(M)
    except Exception:       # the fast routine gives up on rare matrices, the slow one doesn't
        import scipy.linalg
        return [torch.from_numpy(np.ascontiguousarray(q)) for q in scipy.linalg.svd(M.numpy(), lapack_driver="gesvd")]


def pull(L, low, high, tau):
    """How strongly do the limits pull on the present answer L? First derivative (S) and minus the second one (W) of
    log P(low < L + tau * noise < high). Limits that are far away don't pull."""
    S, W = torch.zeros_like(L), torch.zeros_like(L)
    block = max(1, 8_000_000 // L.shape[1])
    log_cdf = torch.special.log_ndtr

    def log_pdf(t):
        return -0.5 * t * t - 0.9189385332046727
    for z in range(0, len(L), block):
        a = (low[z:z + block] - L[z:z + block]) / tau
        b = (high[z:z + block] - L[z:z + block]) / tau
        near = torch.nonzero(((a > -5) | (b < 5)).ravel()).ravel()
        a = a.ravel()[near].double().clamp(-38, 38)
        b = b.ravel()[near].double().clamp(-38, 38)
        flip = a + b > 0        # use the tail where the numbers are exact
        a, b = torch.where(flip, -b, a), torch.where(flip, -a, b)
        top = log_cdf(b)
        P = (-torch.expm1((log_cdf(a) - top).clamp_max(-1e-12))).clamp_min(1e-12)
        ra = torch.exp(log_pdf(a) - top) / P
        rb = torch.exp(log_pdf(b) - top) / P
        s = ra - rb
        h = (s * s + b * rb - a * ra).clamp(1e-6, 1)
        s = torch.where(flip, -s, s)
        S[z:z + block].view(-1)[near] = (s / tau).to(torch.float32)
        W[z:z + block].view(-1)[near] = (h / tau**2).to(torch.float32)
    return S, W


def solve_rows(W, Y, A, ridge):
    """One ridge regression per row, all at once: weights W, weights times target Y, directions A. Also returns the average uncertainty that is left."""
    k, m = A.shape[1], len(W)
    p, q = torch.triu_indices(k, k)
    A = A.to(torch.float32)
    right = (Y @ A).double()
    place = torch.empty(k, k, dtype=torch.int64)
    place[p, q] = place[q, p] = torch.arange(len(p))
    pairs = torch.cat([W @ (A[:, p[c:c + 3000]] * A[:, q[c:c + 3000]]) for c in range(0, len(p), 3000)], 1)
    C = torch.empty(m, k, dtype=torch.float64)
    left = 0.0
    for a in range(0, m, 1024):
        M = pairs[a:a + 1024].double()[:, place.ravel()].view(-1, k, k)
        M.diagonal(dim1=1, dim2=2).add_(ridge)
        inverse = torch.linalg.inv(M)
        C[a:a + 1024] = (inverse @ right[a:a + 1024, :, None])[:, :, 0]
        left += float(inverse.diagonal(dim1=1, dim2=2).sum())
    return C, left / m / len(A)


def fit(x, g, digits, most=144, rounds=60, seed=0, hide=0.05):
    """The low-rank change that agrees with all limits. x: merged, g: original (float32 tensors that lie on the grid).
    Returns B, A (change = B @ A.T, or None) and a dictionary with the program's own check."""
    change, low, high, step = cells(x, g, digits)
    m, n = change.shape
    rng = np.random.default_rng(seed)
    size = typical_size(change, step)
    info = {"moved": float((change != 0).double().mean())}

    # hide some of the numbers. Where the step is small, the merged file shows the true change nearly exactly, so they can serve as a check
    hidden = torch.from_numpy(rng.random((m, n))) < hide
    seen = torch.where(hidden, 0, change)
    low = torch.where(hidden, -torch.inf, low)
    high = torch.where(hidden, torch.inf, high)
    where = torch.nonzero(hidden & (step <= 0.6 * size), as_tuple=True)
    truth = change[where].double()
    rounding = float((step[where].double()**2).mean()) / 12 if len(truth) > 20 else float("nan")
    energy = float((truth**2).mean() - rounding) if len(truth) > 20 else float("nan")
    info["hidden"] = len(truth)

    def check(L):
        return float(((L[where].double() - truth)**2).mean() - rounding) / energy if len(truth) > 20 else float("nan")

    k, A = visible_directions(seen, step, size, rng)
    if k == 0:
        return None, None, info | {"directions": 0}
    A = torch.from_numpy(np.ascontiguousarray(A.copy()))
    strength = torch.full((k,), size**2 * n / k, dtype=torch.float64)
    L = torch.zeros(m, n)
    tau, added, old = 1.1 * size, 0, None
    for t in range(rounds):
        S, W = pull(L, low, high, tau)
        Y = S.add_(W * L)
        B, e1 = solve_rows(W, Y, A, 1 / strength)
        Q, R = torch.linalg.qr(B)
        U, s, Vt = svd(R)
        Q, A = Q @ U, A @ Vt.T
        C, e2 = solve_rows(W.T, Y.T, Q, n / (s**2).clamp_min(1e-30))
        A, R = torch.linalg.qr(C)
        U, s, Vt = svd(R)
        A, B = A @ U, Q @ Vt.T * s
        on = s > 3e-3 * s[0]
        A, B, s = A[:, on], B[:, on], s[on]
        strength = s**2 / m
        L = B.to(torch.float32) @ A.to(torch.float32).T
        tau = max((e1 + e2)**0.5, tau * 0.7, 1e-4 * size)
        moved = 1.0 if old is None else float((L - old).norm() / L.norm())
        old = L
        if t - added >= 5 and (moved < 0.02 or t - added >= 9) and len(s) < most and t < rounds - 8:    # is there more that the fit can't explain yet?
            wide = max(tau, 0.15 * size)
            V, W = pull(L, low, high, wide)
            V = (V / W.clamp_min(1e-9)).clamp_(-4 * size, 4 * size).mul_(W.mul_(wide**2))
            z, N = visible_directions(V, step, size, rng)
            if z:
                z = min(z, most - len(s))
                N = torch.from_numpy(np.ascontiguousarray(N[:, :z].copy()))
                N, _ = torch.linalg.qr(N - A @ (A.T @ N))
                A = torch.cat([A, N], 1)
                strength = torch.cat([strength, torch.full((z,), float(strength[-1]), dtype=torch.float64)])
                added = t
                continue
            if moved < 2e-3:
                break
            added = t
        elif t >= rounds - 8 and moved < 2e-3:
            break
    unknowns = len(s) * (m + n - len(s))
    return B, A, info | {"directions": len(s), "rounds": t + 1, "error": max(check(L), 0)**0.5, "moved_per_unknown": info["moved"] * m * n / unknowns}


# ---------------------------------------------------------------- the law

def expected_error(c):
    """The best possible relative error with c moved weights per unknown: e * (ln(1/e) + 1.594) = 0.883 / c. For ordinary changes and floating-point grids."""
    if 0.883 / c >= 1.594:
        return 1.0
    low, high = 1e-12, 1.0
    for _ in range(200):
        e = (low * high)**0.5
        low, high = (e, high) if e * (math.log(1 / e) + 1.594) < 0.883 / c else (low, e)
    return high


# ---------------------------------------------------------------- whole models

def folder(name):
    if os.path.isdir(name):
        return name
    from huggingface_hub import snapshot_download
    return snapshot_download(name, allow_patterns=["*.json", "*.safetensors"])


def tensors(path):
    """name -> file, type, shape"""
    out = {}
    for f in sorted(glob.glob(f"{path}/*.safetensors")):
        with safe_open(f, "pt") as h:
            for k in h.keys():
                s = h.get_slice(k)
                out[k] = (f, s.get_dtype(), tuple(s.get_shape()))
    return out


def one_matrix(job):
    name, original, merged = job
    with safe_open(original[0], "pt") as h:
        g = h.get_tensor(name).float()
    with safe_open(merged[0], "pt") as h:
        x = h.get_tensor(name).float()
    t0 = time.time()
    v = {"shape": list(x.shape), "moved": float((x != g).double().mean())}
    if v["moved"] == 0:
        return name, v | {"state": "unchanged"}, None
    digits = DIGITS[merged[1]]
    s = grid_step(g, digits)
    if (g != (g / s).round() * s).double().mean() > 0.001:
        return name, v | {"state": "the original has more digits than the merged file"}, None
    B, A, info = fit(x, g, digits)
    v |= {"directions": info["directions"], "self_check": info.get("error", 1.0), "hidden": info["hidden"], "seconds": round(time.time() - t0, 1)}
    if B is None or not v["self_check"] < 0.5:
        return name, v | {"state": "too few clues"}, None
    L, d = B @ A.T, (x - g).double()
    v |= {"state": "restored", "moved_per_unknown": info["moved_per_unknown"], "merged_file_kept": float((d * L).sum() / (L**2).sum())}
    balance = (A.norm(dim=0) / B.norm(dim=0).clamp_min(1e-300))**0.5       # both factors equally large
    return name, v, ((B * balance).float().contiguous(), (A / balance).T.float().contiguous())


def restore(original, merged, out, workers=2, only=""):
    t0 = time.time()
    G, X = tensors(folder(original)), tensors(folder(merged))
    os.makedirs(out, exist_ok=False)
    same = [k for k in X if k in G and X[k][2] == G[k][2]]
    jobs = [(k, G[k], X[k]) for k in same if len(X[k][2]) == 2 and X[k][1] in DIGITS and re.search(only, k)]
    print(f"{len(jobs)} matrices to look at", flush=True)
    report, weights = {}, {}
    with ProcessPoolExecutor(workers) as pool:
        for i, f in enumerate(as_completed([pool.submit(one_matrix, j) for j in jobs])):
            name, v, patch = f.result()
            report[name] = v
            if patch:
                module = "base_model.model." + name.removesuffix(".weight")
                weights[f"{module}.lora_B.weight"], weights[f"{module}.lora_A.weight"] = patch
                print(f"{i + 1}/{len(jobs)} {name}: {v['directions']} directions, own check says wrong by {v['self_check']:.1%}, the merged file kept {v['merged_file_kept']:.0%}, {v['seconds']:.0f}s", flush=True)
            elif v["state"] != "unchanged":
                print(f"{i + 1}/{len(jobs)} {name}: {v['state']}", flush=True)
    rank = {n.removesuffix(".weight"): v["directions"] for n, v in report.items() if v["state"] == "restored"}
    bad = [n for n, v in report.items() if v["state"] not in ("restored", "unchanged")]
    json.dump({"original": original, "merged": merged, "not_restored": bad, "not_looked_at": [k for k in X if k not in {j[0] for j in jobs}], "matrices": report}, open(f"{out}/restore.json", "w"), indent=1)
    if not rank:
        print(f"Nothing could be restored. {len(bad)} matrices changed but gave too few clues.")
        return
    r = max(rank.values())
    other = {a: b for a, b in rank.items() if b != r}
    config = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": original, "r": r, "lora_alpha": r, "rank_pattern": other, "alpha_pattern": other,
              "target_modules": sorted({a.split(".")[-1] for a in rank}), "bias": "none", "lora_dropout": 0.0, "fan_in_fan_out": False, "inference_mode": True, "use_rslora": False, "use_dora": False, "modules_to_save": None}
    json.dump(config, open(f"{out}/adapter_config.json", "w"), indent=1)
    save_file(weights, f"{out}/adapter_model.safetensors")
    c = sorted(v["self_check"] for v in report.values() if v["state"] == "restored")
    print(f"Done in {time.time() - t0:.0f}s: {len(c)} matrices restored (own check, middle: wrong by {c[len(c) // 2]:.1%}, worst: {c[-1]:.1%}), {len(bad)} left out, {sum(v['state'] == 'unchanged' for v in report.values())} unchanged.")


def changes(path):
    """module -> factors of its change, for an ordinary LoRA adapter"""
    path = folder(path)
    c = json.load(open(f"{path}/adapter_config.json"))
    f = safe_open(f"{path}/adapter_model.safetensors", "pt")

    def special(pattern, module, usual):
        return next((v for k, v in (c.get(pattern) or {}).items() if module == k or module.endswith("." + k)), usual)
    out = {}
    for k in f.keys():
        if "lora_A" not in k:
            continue
        module = k.split(".lora_A")[0].removeprefix("base_model.model.")
        r, alpha = special("rank_pattern", module, c["r"]), special("alpha_pattern", module, c["lora_alpha"])
        out[module] = (f.get_tensor(k.replace("lora_A", "lora_B")).double(), f.get_tensor(k).double() * alpha / (r**0.5 if c.get("use_rslora") else r))
    return out


def compare(first, second):
    P, Q = changes(first), changes(second)
    wrong = []
    for m, (B, A) in P.items():
        L = B @ A
        energy = float((L**2).sum())
        if energy > 0:
            wrong.append((float(((Q[m][0] @ Q[m][1] if m in Q else 0 * L) - L).pow(2).sum() / energy)**0.5, m))
    wrong.sort()
    print(f"{len(wrong)} changed matrices, {sum(m in Q for _, m in wrong)} of them in both. Wrong by: middle {wrong[len(wrong) // 2][0]:.1%}, nine of ten below {wrong[int(len(wrong) * 0.9)][0]:.1%}, worst {wrong[-1][0]:.1%}")
    return wrong


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("what", nargs="+")
    a.add_argument("--workers", type=int, default=2)
    a.add_argument("--only", default="")
    a = a.parse_args()
    if a.what[0] == "law":
        print("moved weights per unknown   best possible error\n" + "\n".join(f"{c:>25}   {expected_error(c):.1%}" for c in (0.6, 0.8, 1, 1.5, 2, 3, 5, 10, 20, 50)))
    elif a.what[0] == "compare":
        compare(*a.what[1:3])
    else:
        restore(*a.what[:3], workers=a.workers, only=a.only)
