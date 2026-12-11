"""Score the existing RQ2 arrays using the original run_experiment.py procedure."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from common import (
    ARCHIVE, LEVELS, METHOD_LABELS, MODEL_LABELS, SEEDS, load_primary,
    point_metrics, save_csv, wilson_ci, wis_doc,
)


def replay():
    primary = load_primary()
    point_rows, interval_rows, alignment_rows = [], [], []
    test_keys = {}
    interval_methods = ("SC", "NSC", "MSC", "MSCN", "CQR", "Gauss",
                        "MSC-true", "Oracle", "MAE-band")
    for seed in SEEDS:
        with (
            np.load(ARCHIVE["model_panel"] / f"intervals_seed{seed}.npz",
                    allow_pickle=True) as panel,
            np.load(ARCHIVE["outer_labels"] / f"seed{seed}" / "labels.npz",
                    allow_pickle=True) as outer,
        ):
            y = panel["y_te"].astype(float)
            doc_ids = outer["doc_id_te"].astype(str)
            np.testing.assert_array_equal(doc_ids, primary[seed]["doc_id"])
            np.testing.assert_allclose(y, primary[seed]["y_te"], rtol=0, atol=1e-12)
            np.testing.assert_allclose(y, outer["y_te"], rtol=0, atol=1e-12)
            np.testing.assert_array_equal(panel["cat_te"].astype(str), primary[seed]["cat_te"])
            np.testing.assert_array_equal(panel["confs"], LEVELS)
            master = set(doc_ids)
            if len(master) != len(y):
                raise ValueError(f"Duplicate test ID in seed {seed}.")
            test_keys[seed] = master
            alignment_rows.append({"seed": seed, "n_test": len(y),
                                   "n_fit": len(panel["idx_fit"]), "n_cp": len(panel["idx_cp"])})
            for model in panel["models"].astype(str):
                g = panel[f"g_te__{model}"].astype(float)
                point_rows.append({"split": seed, "model": model,
                                   "model_label": MODEL_LABELS[model], **point_metrics(y, g)})
                for method in interval_methods:
                    lo, hi = (panel[f"{side}__{model}__{method}"].astype(float)
                              for side in ("lo", "hi"))
                    intervals = {level: (lo[i], hi[i]) for i, level in enumerate(LEVELS)}
                    wis = float(wis_doc(y, g, intervals).mean())
                    for level, (lower, upper) in intervals.items():
                        covered = (y >= lower) & (y <= upper)
                        ci = wilson_ci(int(covered.sum()), len(y))
                        widths = upper - lower
                        interval_rows.append({
                            "split": seed, "model": model, "model_label": MODEL_LABELS[model],
                            "method": method, "method_label": METHOD_LABELS.get(method, f"CP-{method}"),
                            "conf": level, "coverage": covered.mean(),
                            "coverage_lo": ci[0], "coverage_hi": ci[1], "width": widths.mean(),
                            "median_width": np.median(widths), "wis": wis,
                        })
    save_csv(pd.DataFrame(alignment_rows), "test_alignment.csv")
    save_csv(pd.DataFrame([
        {"seed_a": a, "seed_b": b, "shared_decisions": len(test_keys[a] & test_keys[b])}
        for a, b in itertools.combinations(SEEDS, 2)
    ]), "test_overlap.csv")
    points = pd.DataFrame(point_rows)
    save_csv(points, "rq2_point_by_seed.csv")
    summary = points.groupby("model")[["mae", "rmse", "r2"]].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    save_csv(summary.reset_index(), "rq2_point_summary.csv")
    save_csv(pd.DataFrame(interval_rows), "rq2_replayed_panel.csv")


if __name__ == "__main__":
    replay()
