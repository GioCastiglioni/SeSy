"""Label-scarce subsets of a split: tools/label_subset.py writes them, `subset.<split>=<file>` trains on them.

A subset keeps round(fraction * N) samples and the class distribution of the split (pixel counts, ignore_index
left out). Random subsets are drawn; those in which a class of the split appears in fewer than `min_samples`
samples are dropped; the kept one has the smallest worst-class deviation max_c |log(q_c / p_c)| (q: subset
shares, p: split shares), ties broken by the Jensen-Shannon divergence JS(q, p). Every subset is still a random
draw, and each seed gives another one.
"""

from __future__ import annotations

import json

import numpy as np
from torch.utils.data import Dataset

N_CHECK = 3  # samples whose class counts a subset file stores, to recognise the dataset order it was drawn from


def class_counts(target, num_classes: int, ignore_index: int | None = None) -> np.ndarray:
    t = np.asarray(target).ravel().astype(np.int64)
    t = t[(t >= 0) & (t < num_classes)]
    counts = np.bincount(t, minlength=num_classes)[:num_classes]
    if ignore_index is not None and 0 <= ignore_index < num_classes:
        counts[ignore_index] = 0
    return counts


def target_signature(target, num_classes: int, ignore_index: int | None = None) -> list:
    """What a subset file stores to recognise a sample: class counts, or the rounded sum of a float target."""
    t = np.asarray(target)
    if np.issubdtype(t.dtype, np.floating):
        return [round(float(np.nansum(t, dtype=np.float64)), 1)]
    return class_counts(t, num_classes, ignore_index).tolist()


def random_subset(n: int, fraction: float, seed: int = 0) -> np.ndarray:
    """round(fraction * n) samples drawn uniformly (regression targets have no classes to balance)."""
    k = max(1, int(round(fraction * n)))
    return np.sort(np.random.default_rng(seed).choice(n, k, replace=False))


def _kl(a: np.ndarray, m: np.ndarray) -> np.ndarray:
    pos = a > 0
    return np.where(pos, a * np.log(np.where(pos, a, 1.0) / np.where(pos, m, 1.0)), 0.0).sum(-1)


def js_divergence(q: np.ndarray, p: np.ndarray) -> np.ndarray:
    m = 0.5 * (q + p)
    return 0.5 * _kl(q, m) + 0.5 * _kl(np.broadcast_to(p, q.shape), m)


def select_subset(counts: np.ndarray, fraction: float, seed: int = 0, draws: int = 5000, min_samples: int = 1,
                  chunk: int = 250) -> tuple[np.ndarray, dict]:
    """counts: [N, C] pixel counts per sample. Returns the sorted indices and the selection statistics."""
    counts = np.asarray(counts, dtype=np.float64)
    N = len(counts)
    n = int(round(fraction * N))
    if not 0 < n <= N:
        raise ValueError(f"fraction {fraction} of {N} samples gives {n}")
    if min_samples < 1:
        raise ValueError("min_samples must be >= 1")
    classes = np.flatnonzero(counts.sum(0) > 0)
    c = counts[:, classes]
    p = c.sum(0) / c.sum()
    present = c > 0
    rng = np.random.default_rng(seed)
    best, all_worst, all_js, covered = None, [], [], 0
    for start in range(0, draws, chunk):
        S = np.stack([rng.choice(N, n, replace=False) for _ in range(min(chunk, draws - start))])
        sub = c[S].sum(1)
        q = sub / sub.sum(1, keepdims=True)
        js = js_divergence(q, p)
        worst = np.abs(np.log(np.maximum(q, 1e-12) / p)).max(1)
        ok = present[S].sum(1).min(1) >= min_samples
        all_worst.append(worst[ok])
        all_js.append(js)
        covered += int(ok.sum())
        if not ok.any():
            continue
        k = np.flatnonzero(ok)[np.lexsort((js[ok], worst[ok]))[0]]
        if best is None or (worst[k], js[k]) < (best[0], best[1]):
            best = (worst[k], js[k], np.sort(S[k]))
    if best is None:
        raise RuntimeError(f"none of {draws} draws of {n} samples has every class in {min_samples} samples; "
                           "draw more or lower min_samples")
    idx = best[2]
    q = c[idx].sum(0) / c[idx].sum()
    all_worst, all_js = np.concatenate(all_worst), np.concatenate(all_js)
    stats = {
        "n": n, "N": N, "worst_ratio": float(np.exp(best[0])), "js": float(best[1]),
        "random_median_worst_ratio": float(np.exp(np.median(all_worst))),  # draws with every class
        "random_median_js": float(np.median(all_js)), "draws_covering": covered / draws,
        "classes": classes.tolist(), "share_split": p.tolist(), "share_subset": q.tolist(),
        "samples_per_class": present[idx].sum(0).tolist(),
    }
    return idx, stats


def subset_spec(counts: np.ndarray, indices: np.ndarray, stats: dict, **info) -> dict:
    check = {str(int(i)): np.asarray(counts[i]).astype(int).tolist() for i in indices[:N_CHECK]}
    return {**info, "indices": [int(i) for i in indices], "check": check, "stats": stats}


def load_subset(path: str, raw, num_classes: int, ignore_index: int | None) -> list[int]:
    """The indices of a subset file, after checking that `raw` (the split before preprocessing) has the size and,
    at the stored samples, the class counts the file was drawn from."""
    with open(path) as f:
        spec = json.load(f)
    if spec["stats"]["N"] != len(raw):
        raise ValueError(f"{path} was drawn from {spec['stats']['N']} samples, the split has {len(raw)}")
    for i, ref in spec["check"].items():
        got = target_signature(raw[int(i)]["target"], num_classes, ignore_index)
        if got != ref:
            raise ValueError(f"{path}: sample {i} has other targets than when the subset was drawn "
                             "(another dataset order or labels)")
    return spec["indices"]


class LabelSubset(Dataset):
    def __init__(self, dataset, indices):
        self.dataset, self.indices = dataset, list(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> dict:
        return self.dataset[self.indices[i]]

    def __getattr__(self, name):
        if name in ("dataset", "indices"):
            raise AttributeError(name)
        return getattr(self.dataset, name)
