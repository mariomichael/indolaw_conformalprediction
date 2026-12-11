"""Re-evaluate the frozen reference intervals. Adapted from experiments/01_point_vs_cp.py."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from common import (
    DATA_DIR,
    LEVELS,
    METHODS,
    METHOD_LABELS,
    N_BOOT,
    SEEDS,
    bootstrap_diff,
    cat_from_pred,
    coverage,
    load_primary,
    naive_gauss,
    naive_mae_band,
    oracle_band,
    point_metrics,
    save_csv,
    wis_doc,
)

primary = load_primary()

# --------------------------------------------------------------------------- #
# 1. Point-model error distribution
# --------------------------------------------------------------------------- #
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).resolve().parents[1] / "point" / "reference.py"))
point_by_seed = pd.read_csv(DATA_DIR / "point_metrics_by_seed.csv")
point_summary = pd.read_csv(DATA_DIR / "point_metrics_summary.csv")

# --------------------------------------------------------------------------- #
# 2. Interval metrics at every level, including naive baselines
# --------------------------------------------------------------------------- #
metric_rows = []
for seed, d in primary.items():
    y = d["y_te"]
    g = d["g_te"]
    intervals_by_method = {}
    for method in METHODS:
        intervals_by_method[method] = {
            level: (d["lo"][(method, level)], d["hi"][(method, level)])
            for level in LEVELS
        }
    for level in LEVELS:
        intervals_by_method.setdefault("Gauss", {})[level] = naive_gauss(
            d["g_cp"], d["y_cp"], g, level
        )
        intervals_by_method.setdefault("Oracle", {})[level] = oracle_band(y, g, level)
    mae_lo, mae_hi = naive_mae_band(d["g_cp"], d["y_cp"], g)
    intervals_by_method["MAE-band"] = {level: (mae_lo, mae_hi) for level in LEVELS}

    for method, by_level in intervals_by_method.items():
        wis = wis_doc(y, g, by_level)
        for level, (lo, hi) in by_level.items():
            k = int(np.sum((y >= lo) & (y <= hi)))
            metric_rows.append(
                {
                    "seed": seed,
                    "method": method,
                    "level": level,
                    "coverage": coverage(y, lo, hi),
                    "coverage_n": k,
                    "n": len(y),
                    "width": float(np.mean(hi - lo)),
                    "median_width": float(np.median(hi - lo)),
                    "width_q90": float(np.quantile(hi - lo, 0.90)),
                    "interval_score": float(np.mean(
                        (hi - lo)
                        + (2.0 / (1.0 - level)) * np.maximum(lo - y, 0.0)
                        + (2.0 / (1.0 - level)) * np.maximum(y - hi, 0.0)
                    )),
                    "wis": float(np.mean(wis)),
                    "lower_clipped_share": float(np.mean(lo <= 0.0)),
                }
            )
all_levels = pd.DataFrame(metric_rows)
save_csv(all_levels, "interval_metrics_all_levels.csv")

# Calibration summary across the six nominal levels.
cal_rows = []
for (seed, method), part in all_levels.groupby(["seed", "method"], sort=False):
    part = part.sort_values("level")
    err = part["coverage"].to_numpy() - part["level"].to_numpy()
    cal_rows.append(
        {
            "seed": seed,
            "method": method,
            "mean_abs_coverage_error": float(np.mean(np.abs(err))),
            "max_abs_coverage_error": float(np.max(np.abs(err))),
            "coverage_rmse": float(np.sqrt(np.mean(err ** 2))),
            "mean_coverage": float(part["coverage"].mean()),
            "mean_width": float(part["width"].mean()),
            "wis": float(part["wis"].mean()),
        }
    )
cal_by_seed = pd.DataFrame(cal_rows)
cal_summary = (
    cal_by_seed.groupby("method", sort=False)
    .agg(
        mean_abs_coverage_error=("mean_abs_coverage_error", "mean"),
        max_abs_coverage_error=("max_abs_coverage_error", "mean"),
        coverage_rmse=("coverage_rmse", "mean"),
        mean_coverage=("mean_coverage", "mean"),
        mean_width=("mean_width", "mean"),
        wis=("wis", "mean"),
    )
    .reset_index()
)
cal_summary["method_label"] = cal_summary["method"].map(METHOD_LABELS).fillna(cal_summary["method"])
save_csv(cal_by_seed, "calibration_by_seed.csv")
save_csv(cal_summary, "calibration_summary.csv")

# --------------------------------------------------------------------------- #
# 3. Headline 90% table with tail capture and practical-width utility
# --------------------------------------------------------------------------- #
head_rows = []
for seed, d in primary.items():
    y = d["y_te"]
    g = d["g_te"]
    ae = np.abs(y - g)
    top10 = ae >= np.quantile(ae, 0.90)
    top5 = ae >= np.quantile(ae, 0.95)
    pred_cat = cat_from_pred(g)
    true_cat = d["cat_te"]

    intervals = {
        method: {level: (d["lo"][(method, level)], d["hi"][(method, level)]) for level in LEVELS}
        for method in METHODS
    }
    intervals["Gauss"] = {level: naive_gauss(d["g_cp"], d["y_cp"], g, level) for level in LEVELS}
    intervals["Oracle"] = {level: oracle_band(y, g, level) for level in LEVELS}
    mae_lo, mae_hi = naive_mae_band(d["g_cp"], d["y_cp"], g)
    intervals["MAE-band"] = {level: (mae_lo, mae_hi) for level in LEVELS}

    for method, by_level in intervals.items():
        lo, hi = by_level[0.90]
        width = hi - lo
        covered = (y >= lo) & (y <= hi)
        wis = wis_doc(y, g, by_level)
        # coverage error across all six levels (MAE-band is level-invalid but
        # still evaluated for completeness).
        cov_err = np.mean([
            abs(coverage(y, *by_level[level]) - level) for level in LEVELS
        ])
        head_rows.append(
            {
                "seed": seed,
                "method": method,
                "method_label": METHOD_LABELS.get(method, method),
                "coverage_90": float(covered.mean()),
                "width_90": float(width.mean()),
                "median_width_90": float(np.median(width)),
                "width_q90_90": float(np.quantile(width, 0.90)),
                "wis": float(np.mean(wis)),
                "mean_abs_coverage_error": float(cov_err),
                "cov_top10_error": float(covered[top10].mean()),
                "n_top10_error": int(top10.sum()),
                "k_top10_covered": int((covered & top10).sum()),
                "cov_top5_error": float(covered[top5].mean()),
                "cov_pred_heavy": float(covered[pred_cat == "berat"].mean()),
                "cov_pred_very_light": float(covered[pred_cat == "sangat_ringan"].mean()),
                "cov_true_heavy": float(covered[true_cat == "berat"].mean()),
                "cov_true_very_light": float(covered[true_cat == "sangat_ringan"].mean()),
                "share_width_le_2": float((width <= 2.0).mean()),
                "share_width_le_3": float((width <= 3.0).mean()),
                "share_width_le_4": float((width <= 4.0).mean()),
                "share_width_ge_5": float((width >= 5.0).mean()),
                "coverage_given_width_le_3": float(covered[width <= 3.0].mean())
                if np.any(width <= 3.0) else float("nan"),
                "usable_rate_le_3": float(np.mean(covered & (width <= 3.0))),
                "lower_clipped_share": float(np.mean(lo <= 0.0)),
            }
        )
head_by_seed = pd.DataFrame(head_rows)
head_summary = (
    head_by_seed.groupby(["method", "method_label"], sort=False)
    .agg(
        coverage_90=("coverage_90", "mean"),
        coverage_90_sd=("coverage_90", "std"),
        width_90=("width_90", "mean"),
        width_90_sd=("width_90", "std"),
        median_width_90=("median_width_90", "mean"),
        width_q90_90=("width_q90_90", "mean"),
        wis=("wis", "mean"),
        wis_sd=("wis", "std"),
        mean_abs_coverage_error=("mean_abs_coverage_error", "mean"),
        cov_top10_error=("cov_top10_error", "mean"),
        cov_top5_error=("cov_top5_error", "mean"),
        cov_pred_heavy=("cov_pred_heavy", "mean"),
        cov_pred_very_light=("cov_pred_very_light", "mean"),
        cov_true_heavy=("cov_true_heavy", "mean"),
        cov_true_very_light=("cov_true_very_light", "mean"),
        share_width_le_2=("share_width_le_2", "mean"),
        share_width_le_3=("share_width_le_3", "mean"),
        share_width_le_4=("share_width_le_4", "mean"),
        share_width_ge_5=("share_width_ge_5", "mean"),
        coverage_given_width_le_3=("coverage_given_width_le_3", "mean"),
        usable_rate_le_3=("usable_rate_le_3", "mean"),
        lower_clipped_share=("lower_clipped_share", "mean"),
    )
    .reset_index()
)
save_csv(head_by_seed, "cp_primary_90_by_seed.csv")
save_csv(head_summary, "cp_primary_90_summary.csv")

# Exact binomial tests: is coverage on the top-decile error cases below 90%?
tail_tests = []
for row in head_by_seed.itertuples():
    p = binomtest(row.k_top10_covered, row.n_top10_error, p=0.90, alternative="less").pvalue
    tail_tests.append(
        {
            "seed": row.seed,
            "method": row.method,
            "n_top10": row.n_top10_error,
            "k_covered": row.k_top10_covered,
            "coverage_top10": row.cov_top10_error,
            "p_value_below_90": float(p),
        }
    )
tail_tests = pd.DataFrame(tail_tests)
save_csv(tail_tests, "tail_error_binomial_tests.csv")

# --------------------------------------------------------------------------- #
# 4. Paired bootstrap: MSCN vs the simple and non-CP alternatives
# --------------------------------------------------------------------------- #
boot_rows = []
comparisons = [
    ("MSCN", "SC"),
    ("MSCN", "NSC"),
    ("MSCN", "MSC"),
    ("MSCN", "CQR"),
    ("NSC", "SC"),
    ("MSC", "SC"),
    ("CQR", "SC"),
    ("MSCN", "Gauss"),
]
for seed, d in primary.items():
    y = d["y_te"]
    g = d["g_te"]
    per_doc = {}
    for method in METHODS:
        per_doc[method] = wis_doc(
            y, g, {level: (d["lo"][(method, level)], d["hi"][(method, level)]) for level in LEVELS}
        )
    per_doc["Gauss"] = wis_doc(
        y, g, {level: naive_gauss(d["g_cp"], d["y_cp"], g, level) for level in LEVELS}
    )
    for a, b in comparisons:
        res = bootstrap_diff(per_doc[a], per_doc[b], n_boot=N_BOOT)
        boot_rows.append({"seed": seed, "comparison": f"{a} - {b}", "metric": "WIS", **res})

    # Coverage and width differences at 90%, document-level bootstrap.
    for a, b in [("MSCN", "SC"), ("MSCN", "Gauss")]:
        if a == "Gauss":
            lo_a, hi_a = naive_gauss(d["g_cp"], d["y_cp"], g, 0.90)
        else:
            lo_a, hi_a = d["lo"][(a, 0.90)], d["hi"][(a, 0.90)]
        if b == "Gauss":
            lo_b, hi_b = naive_gauss(d["g_cp"], d["y_cp"], g, 0.90)
        else:
            lo_b, hi_b = d["lo"][(b, 0.90)], d["hi"][(b, 0.90)]
        cov_a = ((y >= lo_a) & (y <= hi_a)).astype(float)
        cov_b = ((y >= lo_b) & (y <= hi_b)).astype(float)
        wid_a = hi_a - lo_a
        wid_b = hi_b - lo_b
        for metric, va, vb in [
            ("coverage_90", cov_a, cov_b),
            ("width_90", wid_a, wid_b),
        ]:
            res = bootstrap_diff(va, vb, n_boot=N_BOOT)
            boot_rows.append({"seed": seed, "comparison": f"{a} - {b}", "metric": metric, **res})
boot = pd.DataFrame(boot_rows)
boot_summary = (
    boot.groupby(["comparison", "metric"], sort=False)
    .agg(
        mean_diff=("mean_diff", "mean"),
        min_diff=("mean_diff", "min"),
        max_diff=("mean_diff", "max"),
        seeds_p_below_05=("p_value", lambda s: int((s < 0.05).sum())),
        max_p=("p_value", "max"),
    )
    .reset_index()
)
save_csv(boot, "bootstrap_primary_by_seed.csv")
save_csv(boot_summary, "bootstrap_primary_summary.csv")

# --------------------------------------------------------------------------- #
# 5. Thesis number sheet (single source of truth for the LaTeX text)
# --------------------------------------------------------------------------- #
mscn = head_summary.set_index("method").loc["MSCN"]
sc = head_summary.set_index("method").loc["SC"]
gauss = head_summary.set_index("method").loc["Gauss"]
mae_band = head_summary.set_index("method").loc["MAE-band"]
oracle = head_summary.set_index("method").loc["Oracle"]
point_mean = point_summary.set_index("metric")["mean"]
point_sd = point_summary.set_index("metric")["sd"]
cal = cal_summary.set_index("method")

headline = {
    "point_model": "blend_ridge_logreg_w050",
    "n_test_per_seed": int(point_by_seed["n"].iloc[0]),
    "n_cal_cp": int(len(primary[42]["y_cp"])),
    "seeds": list(SEEDS),
    "point_mae": float(point_mean["mae"]),
    "point_mae_sd": float(point_sd["mae"]),
    "point_rmse": float(point_mean["rmse"]),
    "point_rmse_sd": float(point_sd["rmse"]),
    "point_r2": float(point_mean["r2"]),
    "point_r2_sd": float(point_sd["r2"]),
    "point_bias": float(point_mean["bias_pred_minus_true"]),
    "point_ae_p50": float(point_mean["ae_p50"]),
    "point_ae_p75": float(point_mean["ae_p75"]),
    "point_ae_p90": float(point_mean["ae_p90"]),
    "point_ae_p95": float(point_mean["ae_p95"]),
    "point_ae_p99": float(point_mean["ae_p99"]),
    "share_ae_gt_2mae": float(point_mean["share_ae_gt_2mae"]),
    "share_ae_gt_3mae": float(point_mean["share_ae_gt_3mae"]),
    "mscn_coverage90": float(mscn["coverage_90"]),
    "mscn_coverage90_sd": float(mscn["coverage_90_sd"]),
    "mscn_width90": float(mscn["width_90"]),
    "mscn_width90_sd": float(mscn["width_90_sd"]),
    "mscn_median_width90": float(mscn["median_width_90"]),
    "mscn_wis": float(mscn["wis"]),
    "mscn_wis_sd": float(mscn["wis_sd"]),
    "mscn_ece": float(mscn["mean_abs_coverage_error"]),
    "sc_coverage90": float(sc["coverage_90"]),
    "sc_width90": float(sc["width_90"]),
    "sc_wis": float(sc["wis"]),
    "sc_ece": float(cal.loc["SC", "mean_abs_coverage_error"]),
    "gauss_coverage90": float(gauss["coverage_90"]),
    "gauss_width90": float(gauss["width_90"]),
    "gauss_wis": float(gauss["wis"]),
    "gauss_ece": float(cal.loc["Gauss", "mean_abs_coverage_error"]),
    "mae_band_coverage90": float(mae_band["coverage_90"]),
    "mae_band_width90": float(mae_band["width_90"]),
    "oracle_coverage90": float(oracle["coverage_90"]),
    "oracle_width90": float(oracle["width_90"]),
    "oracle_wis": float(oracle["wis"]),
    "mscn_cov_top10": float(mscn["cov_top10_error"]),
    "sc_cov_top10": float(sc["cov_top10_error"]),
    "mscn_cov_pred_heavy": float(mscn["cov_pred_heavy"]),
    "sc_cov_pred_heavy": float(sc["cov_pred_heavy"]),
    "mscn_share_width_le_3": float(mscn["share_width_le_3"]),
    "mscn_coverage_given_width_le_3": float(mscn["coverage_given_width_le_3"]),
    "mscn_usable_rate_le_3": float(mscn["usable_rate_le_3"]),
    "sc_usable_rate_le_3": float(sc["usable_rate_le_3"]),
    "mscn_wis_bootstrap_mean_diff_vs_sc": float(
        boot_summary.query("comparison == 'MSCN - SC' and metric == 'WIS'")["mean_diff"].iloc[0]
    ),
    "mscn_wis_bootstrap_seeds_p": int(
        boot_summary.query("comparison == 'MSCN - SC' and metric == 'WIS'")["seeds_p_below_05"].iloc[0]
    ),
    "mscn_coverage_bootstrap_mean_diff_vs_sc": float(
        boot_summary.query("comparison == 'MSCN - SC' and metric == 'coverage_90'")["mean_diff"].iloc[0]
    ),
    "mscn_width_bootstrap_mean_diff_vs_sc": float(
        boot_summary.query("comparison == 'MSCN - SC' and metric == 'width_90'")["mean_diff"].iloc[0]
    ),
    "mscn_width_vs_mae_ratio": float(mscn["width_90"] / 2.0 / point_mean["mae"]),
    "mscn_cov_top10_min_p": float(
        tail_tests.query("method == 'MSCN'")["p_value_below_90"].min()
    ),
    "mscn_cov_top10_max_p": float(
        tail_tests.query("method == 'MSCN'")["p_value_below_90"].max()
    ),
}
with open(DATA_DIR / "thesis_numbers.json", "w", encoding="utf-8") as f:
    json.dump(headline, f, indent=2)

print("Wrote point/CP experiment outputs to", DATA_DIR)
print(json.dumps(headline, indent=2))
