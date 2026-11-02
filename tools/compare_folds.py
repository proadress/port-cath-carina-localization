"""Compare fold-level rates using the manuscript's historical analysis."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats


def compare(k1, k2, permutations=10000, seed=42):
    x, y = np.asarray(k1, dtype=float), np.asarray(k2, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or len(x) < 2 or len(y) < 2:
        raise ValueError("Each group must contain at least two fold values")
    if not np.isfinite(x).all() or not np.isfinite(y).all() or permutations < 1:
        raise ValueError("Fold values must be finite and permutations must be positive")
    difference = float(np.std(x, ddof=1) - np.std(y, ddof=1))
    all_values = np.concatenate([x, y])
    rng = np.random.default_rng(seed)
    extreme = 0
    for _ in range(permutations):
        shuffled = rng.permutation(all_values)
        delta = np.std(shuffled[:len(x)], ddof=1) - np.std(shuffled[len(x):], ddof=1)
        extreme += abs(delta) >= abs(difference)
    mw = stats.mannwhitneyu(x, y, alternative="two-sided")
    return {"k1_mean": float(x.mean()), "k2_mean": float(y.mean()),
            "k1_std": float(x.std(ddof=1)), "k2_std": float(y.std(ddof=1)),
            "mann_whitney_u": float(mw.statistic), "mann_whitney_p": float(mw.pvalue),
            "std_difference": difference, "permutation_p": float(extreme / permutations),
            "permutations": permutations, "seed": seed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fold_rates", type=Path, help="JSON with k1 and k2 arrays")
    parser.add_argument("--permutations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    values = json.loads(args.fold_rates.read_text(encoding="utf-8"))
    print(json.dumps(compare(values["k1"], values["k2"], args.permutations, args.seed), indent=2))


if __name__ == "__main__":
    main()
