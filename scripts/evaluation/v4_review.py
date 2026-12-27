"""Verify the archived interval comparisons and reproduce the K4 diagnostic."""
import argparse
import os
from pathlib import Path
import runpy
import sys

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE))
from run import verify_archive


def match(actual, expected):
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False, rtol=1e-10, atol=1e-12)


def dispersion(runs, seed):
    """Original 1,000-draw procedure from experiments/03_conditional_coverage.py."""
    from common import CATS, cat_from_pred

    rng = np.random.default_rng(seed)
    rows = []
    for split, run in runs.items():
        y = run["y_te"]
        groups = {"predicted": cat_from_pred(run["g_te"]), "observed": run["cat_te"]}
        covered = {}
        for method in ("SC", "MSCN"):
            lo, hi = run["lo"][method, .9], run["hi"][method, .9]
            covered[method] = (lo <= y) & (y <= hi)
        indices = rng.integers(0, len(y), (1000, len(y)))
        for grouping, labels in groups.items():
            stats = {}
            for method, hit in covered.items():
                rates = np.array([np.sum(hit[indices] & (labels[indices] == c), axis=1)
                                  / np.sum(labels[indices] == c, axis=1) for c in CATS])
                stats[method] = {"spread": np.ptp(rates, axis=0),
                                 "mad": np.abs(rates - .9).mean(axis=0), "worst": rates.min(axis=0)}
            for metric in stats["SC"]:
                diff = stats["MSCN"][metric] - stats["SC"][metric]
                lo, hi = np.quantile(diff, [.025, .975])
                rows.append(dict(seed=split, comparison="MSCN - SC", grouping=grouping,
                                 metric=metric, mean_diff=diff.mean(), ci_lo=lo, ci_hi=hi,
                                 share_same_sign=max((diff <= 0).mean(), (diff >= 0).mean()),
                                 ci_excludes_zero=lo > 0 or hi < 0))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--historical", type=Path)
    args = parser.parse_args()
    archive, out = args.archive.resolve(strict=True), args.out.resolve()
    if out.is_relative_to(archive) or archive.is_relative_to(out) or out.is_relative_to(CODE / "results"):
        parser.error("Use a separate replay directory.")
    config = CODE / "config.toml"
    verify_archive(archive, config, True)
    os.environ.update(THESIS_ARCHIVE=str(archive), THESIS_RESULTS=str(out), THESIS_CONFIG=str(config))
    sys.path.insert(0, str(CODE / "scripts"))
    from evaluation.revision_checks import bootstrap_leading_methods
    from common import load_primary

    runpy.run_path(str(CODE / "scripts/conformal/reference.py"))
    runs = load_primary()
    bootstrap_leading_methods(runs)
    verify_outputs(runs, args.historical)


def verify_outputs(runs, historical=None):
    from common import BOOT_SEED, DATA_DIR, save_csv

    prior = CODE / "results"
    for name in ("bootstrap_primary_by_seed", "bootstrap_mscn_nsc_by_seed",
                 "cp_primary_90_by_seed", "point_metrics_by_seed"):
        file = name + ".csv"
        match(pd.read_csv(DATA_DIR / file), pd.read_csv(prior / file))
        print("Verified", file)
    metrics = pd.read_csv(DATA_DIR / "interval_metrics_all_levels.csv")
    if historical:
        match(metrics, pd.read_csv(historical / "interval_metrics_all_levels.csv"))
    widths = metrics.loc[metrics.level.eq(.9) & metrics.method.ne("Oracle"),
                         ["seed", "method", "n", "width", "median_width", "width_q90"]]
    save_csv(widths, "v4_widths.csv")
    result = dispersion(runs, BOOT_SEED)
    if historical:
        match(result, pd.read_csv(historical / "rq3_dispersion_bootstrap_by_seed.csv"))
    save_csv(result, "v4_dispersion.csv")
    for name in ("v4_widths.csv", "v4_dispersion.csv"):
        if (prior / name).exists():
            match(pd.read_csv(DATA_DIR / name), pd.read_csv(prior / name))
    print("Verified width and K4 results.")


if __name__ == "__main__":
    main()
