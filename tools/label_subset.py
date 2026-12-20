"""Write a label-scarce subset of a split (the selection is described in sesy/data/datasets/subset.py).

    python tools/label_subset.py --dataset mtlcc --fraction 0.1 --seed 0 [--split train]
    python tools/label_subset.py --dataset gb2_biomassters --fraction 0.1 --seed 0 --random   # regression

Class counts come from <cache_root>/<split>_target.npy of the dataset's composite cache (dataset.cache_root,
dataset.composites.cache_root or the <dataset>_cached config), which lists the split in the order of the raw
reader, so a file serves the series and the composite configs alike. Default output:
subsets/<dataset_name>_<split>_<pct>pct_s<seed>.json; train on it with subset.<split>=<that file>.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from hydra import compose, initialize_config_dir  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from sesy.data.datasets.subset import (N_CHECK, class_counts, random_subset, select_subset,  # noqa: E402
                                      subset_spec, target_signature)

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CONFIGS = os.path.join(REPO, "configs")


def dataset_cfg(name: str):
    with initialize_config_dir(CONFIGS, version_base=None):
        return OmegaConf.to_container(compose("train", [f"dataset={name}"]).dataset, resolve=True)


def data_root() -> str:
    with initialize_config_dir(CONFIGS, version_base=None):
        return compose("train").paths.data_root


def cache_root(name: str, ds: dict) -> str:
    root = ds.get("cache_root") or (ds.get("composites") or {}).get("cache_root")
    if root is None and os.path.exists(os.path.join(CONFIGS, "dataset", f"{name}_cached.yaml")):
        root = dataset_cfg(f"{name}_cached").get("cache_root")
    if root is None:
        raise ValueError(f"dataset={name} has no composite cache to read the targets from")
    return root


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="dataset config, e.g. mtlcc or gb2_pastis")
    ap.add_argument("--fraction", type=float, required=True, help="e.g. 0.1 for 10%% of the samples")
    ap.add_argument("--split", default="train", choices=["train", "val"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--draws", type=int, default=5000)
    ap.add_argument("--min-samples", type=int, default=1, help="samples in which every class must appear")
    ap.add_argument("--out", default=None)
    ap.add_argument("--random", action="store_true", help="uniform draw from the raw reader (regression targets)")
    args = ap.parse_args()

    ds = dataset_cfg(args.dataset)
    if args.random:
        return write_random(args, ds)
    num_classes, ignore = int(ds["num_classes"]), ds.get("ignore_index")
    path = os.path.join(cache_root(args.dataset, ds), f"{args.split}_target.npy")
    targets = np.load(path, mmap_mode="r")
    counts = np.stack([class_counts(t, num_classes, ignore) for t in targets])
    idx, stats = select_subset(counts, args.fraction, args.seed, args.draws, args.min_samples)

    name = str(ds.get("dataset_name") or args.dataset).lower()
    out = args.out or os.path.join(REPO, "subsets", f"{name}_{args.split}_{args.fraction * 100:g}pct_s{args.seed}.json")
    spec = subset_spec(counts, idx, stats, dataset=name, split=args.split, fraction=args.fraction, seed=args.seed,
                       draws=args.draws, min_samples=args.min_samples, num_classes=num_classes,
                       ignore_index=ignore, targets=os.path.relpath(path, data_root()))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(spec, f)
    print(f"{out}: {stats['n']} of {stats['N']} samples; {100 * stats['draws_covering']:.1f}% of the draws had every "
          f"class; worst class x{stats['worst_ratio']:.2f} "
          f"(median of those draws x{stats['random_median_worst_ratio']:.2f}), JS {stats['js']:.5f} "
          f"(median of all draws {stats['random_median_js']:.5f}); fewest samples of a class: "
          f"{min(stats['samples_per_class'])}")


def write_random(args, ds: dict) -> None:
    from hydra.utils import instantiate

    raw = instantiate(ds, split=args.split, _convert_="all")
    n = len(raw)
    idx = random_subset(n, args.fraction, args.seed)
    check = {str(int(i)): target_signature(raw[int(i)]["target"], int(ds["num_classes"]), ds.get("ignore_index"))
             for i in np.linspace(0, n - 1, N_CHECK).astype(int)}
    name = str(ds.get("dataset_name") or args.dataset).lower()
    out = args.out or os.path.join(REPO, "subsets", f"{name}_{args.split}_{args.fraction * 100:g}pct_s{args.seed}.json")
    spec = {"dataset": name, "split": args.split, "fraction": args.fraction, "seed": args.seed, "random": True,
            "indices": [int(i) for i in idx], "check": check, "stats": {"n": len(idx), "N": n}}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(spec, f)
    print(f"{out}: {len(idx)} of {n} samples, drawn uniformly")


if __name__ == "__main__":
    main()
