"""Adapt the group and error-tail protocols of experiments/01 and experiments/03."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from common import (
    CATS, METHODS, cat_from_pred, load_primary, naive_gauss, naive_mae_band,
    save_csv, wilson_ci,
)

LEVEL = .90


def observed_group_interval(d, level=LEVEL):
    """Apply the existing Mondrian split baseline to recorded K4 on both sides."""
    residual = np.abs(d["y_cp"] - d["g_cp"])
    g = d["g_te"]

    def cutoff(scores):
        n = len(scores)
        rank = min(n, int(np.ceil((n + 1) * level)))
        return np.partition(scores, rank - 1)[rank - 1]

    pooled = cutoff(residual)
    radius = np.full(len(g), pooled)
    for label in CATS:
        scores = residual[d["cat_cp"] == label]
        if len(scores) >= 2:
            radius[d["cat_te"] == label] = cutoff(scores)
    return np.maximum(0, g - radius), g + radius


def bounds_for_seed(d):
    intervals = {m: (d["lo"][m, LEVEL], d["hi"][m, LEVEL]) for m in METHODS}
    intervals["Gauss"] = naive_gauss(d["g_cp"], d["y_cp"], d["g_te"], LEVEL)
    intervals["MAE-band"] = naive_mae_band(d["g_cp"], d["y_cp"], d["g_te"])
    intervals["MSC-true"] = observed_group_interval(d)
    return intervals


def group_metrics(y, lo, hi, chosen):
    n = int(chosen.sum())
    a, b, target = lo[chosen], hi[chosen], y[chosen]
    below, above = target < a, target > b
    k = int((~below & ~above).sum())
    lower, upper = wilson_ci(k, n)
    return {"n": n, "covered": k, "coverage": k / n,
            "wilson_lo": lower, "wilson_hi": upper,
            "width": float((b - a).mean()), "below": below.mean(),
            "above": above.mean(), "lower_at_zero": (a == 0).mean()}


def run():
    groups, tails, deciles, utility, sizes, shape = [], [], [], [], [], []
    for seed, d in load_primary().items():
        y, g = d["y_te"], d["g_te"]
        ae = np.abs(y - g)
        pred_cat = cat_from_pred(g)
        err_deciles = pd.qcut(ae, 10, labels=False, duplicates="drop")
        meta = {"seed": seed, "n_test": len(y), "zero_outcomes": int((y == 0).sum()),
                "median_years": float(np.median(y)), "mean_years": float(y.mean()),
                "p95_years": float(np.quantile(y, .95))}
        shape.append(meta)
        for method, (lo, hi) in bounds_for_seed(d).items():
            hit = (y >= lo) & (y <= hi)
            base = {"seed": seed, "method": method}
            narrow = hi - lo <= 3
            utility.append({**base, "n": len(y), "n_narrow": int(narrow.sum()),
                            "n_narrow_covered": int((hit & narrow).sum()),
                            "share_width_le_3": narrow.mean(),
                            "coverage_given_width_le_3": hit[narrow].mean() if narrow.any() else np.nan,
                            "usable_rate_le_3": (hit & narrow).mean()})
            for grouping, labels in (("recorded", d["cat_te"]), ("predicted", pred_cat)):
                for cat in CATS:
                    chosen = labels == cat
                    if chosen.any():
                        groups.append({**base, "grouping": grouping, "group": cat,
                                       "mae_years": ae[chosen].mean(),
                                       **group_metrics(y, lo, hi, chosen)})
            groups.append({**base, "grouping": "all", "group": "all",
                           "mae_years": ae.mean(),
                           **group_metrics(y, lo, hi, np.ones(len(y), dtype=bool))})
            for quantile in (.90, .95):
                cutoff = float(np.quantile(ae, quantile))
                tail = ae >= cutoff
                n, k = int(tail.sum()), int((hit & tail).sum())
                tails.append({**base, "error_quantile": quantile, "cutoff_years": cutoff,
                              "n": n, "covered": k, "coverage": k / n,
                              "p_below_90": binomtest(k, n, LEVEL, alternative="less").pvalue})
            for decile in np.unique(err_deciles):
                chosen = err_deciles == decile
                deciles.append({**base, "error_decile": int(decile) + 1,
                                **group_metrics(y, lo, hi, chosen)})
        for cat in CATS:
            sizes.append({"seed": seed, "group": cat,
                          "n_predicted_cal": int((cat_from_pred(d["g_cp"]) == cat).sum()),
                          "n_recorded_cal": int((d["cat_cp"] == cat).sum())})
    for name, rows in (
        ("reference_groups", groups), ("reference_tail", tails),
        ("reference_deciles", deciles), ("reference_utility", utility),
        ("reference_calibration_sizes", sizes), ("reference_target_shape", shape),
    ):
        save_csv(pd.DataFrame(rows), f"{name}.csv")


if __name__ == "__main__":
    run()
