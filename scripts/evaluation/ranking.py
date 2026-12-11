"""Rank stability and archived budget contrasts from experiments/02_variant_ranking.py."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from common import CONSOLIDATED, DATA_DIR, MATRIX_METRICS, METHOD_LABELS, save_csv

LEVEL = 0.90
DEPLOYABLE = ("SC", "NSC", "MSC", "MSCN", "CQR")
REFERENCE = ("Gauss", "MAE-band", "MSC-true", "Oracle")

matrix = pd.read_csv(MATRIX_METRICS)
matrix = matrix[(matrix["conf"] == LEVEL) & matrix["method"].isin(DEPLOYABLE)].copy()
# WIS in this file is computed over all nominal levels reported by the source
# pipeline; it is identical across the six conf rows of one (model, method, split).
matrix = matrix.drop_duplicates(subset=["split", "model", "method"])

# --------------------------------------------------------------------------- #
# 1. Per-cell validity-sharpness table and WIS ranks
# --------------------------------------------------------------------------- #
matrix["coverage_error"] = (matrix["coverage"] - LEVEL).abs()
matrix["wis"] = matrix["wis"].astype(float)
matrix["rank_wis"] = matrix.groupby(["split", "model"])["wis"].rank(method="min")
matrix["rank_width"] = matrix.groupby(["split", "model"])["width"].rank(method="min")
matrix["rank_abs_cov_err"] = matrix.groupby(["split", "model"])["coverage_error"].rank(method="min")
save_csv(
    matrix[
        [
            "split",
            "model",
            "model_label",
            "method",
            "method_label",
            "coverage",
            "coverage_lo",
            "coverage_hi",
            "coverage_error",
            "width",
            "median_width",
            "wis",
            "rank_wis",
            "rank_width",
            "rank_abs_cov_err",
        ]
    ].sort_values(["split", "model", "rank_wis"]),
    "rq2_cells_90.csv",
)

rank_summary = (
    matrix.groupby("method", sort=False)
    .agg(
        mean_wis=("wis", "mean"),
        sd_wis=("wis", "std"),
        mean_rank_wis=("rank_wis", "mean"),
        best_rank_wis=("rank_wis", "min"),
        worst_rank_wis=("rank_wis", "max"),
        n_cells=("wis", "size"),
        wins=("rank_wis", lambda s: int((s == 1).sum())),
        top_two=("rank_wis", lambda s: int((s <= 2).sum())),
        mean_coverage=("coverage", "mean"),
        mean_abs_cov_error=("coverage_error", "mean"),
        max_abs_cov_error=("coverage_error", "max"),
        mean_width=("width", "mean"),
        sd_width=("width", "std"),
        mean_rank_width=("rank_width", "mean"),
    )
    .reset_index()
)
rank_summary["method_label"] = rank_summary["method"].map(METHOD_LABELS)
rank_summary = rank_summary.sort_values("mean_wis")
save_csv(rank_summary, "rq2_rank_summary.csv")

# Per-model mean rank (6 point models, each over its 3 splits).
per_model = (
    matrix.groupby(["model", "model_label", "method"], sort=False)
    .agg(
        mean_wis=("wis", "mean"),
        mean_rank_wis=("rank_wis", "mean"),
        mean_coverage=("coverage", "mean"),
        mean_width=("width", "mean"),
    )
    .reset_index()
)
save_csv(per_model, "rq2_per_model.csv")

# --------------------------------------------------------------------------- #
# 2. Rank stability across point models, splits and seed-to-seed variation
# --------------------------------------------------------------------------- #
order_by_cell = (
    matrix.sort_values(["split", "model", "rank_wis"])
    .groupby(["split", "model"])["method"]
    .apply(list)
)
# Kendall tau between every pair of (split, model) rankings.
cells = list(order_by_cell.index)
taus = []
for i in range(len(cells)):
    for j in range(i + 1, len(cells)):
        a = order_by_cell.loc[cells[i]]
        b = order_by_cell.loc[cells[j]]
        # Compare the positions of the same fixed method list in both rankings.
        tau = kendalltau([a.index(m) for m in DEPLOYABLE], [b.index(m) for m in DEPLOYABLE]).statistic
        taus.append({"cell_a": str(cells[i]), "cell_b": str(cells[j]), "kendall_tau": float(tau)})
tau_df = pd.DataFrame(taus)
save_csv(tau_df, "rq2_rank_kendall_pairs.csv")

# Per-model, does the same method win on all three splits?
win_table = (
    matrix[matrix["rank_wis"] == 1]
    .groupby(["model", "model_label", "method"])
    .size()
    .reset_index(name="n_wins")
)
save_csv(win_table, "rq2_wins_by_model.csv")

stability = {
    "n_cells": int(len(order_by_cell)),
    "n_distinct_winners": int(matrix.loc[matrix["rank_wis"] == 1, "method"].nunique()),
    "winner_counts": matrix.loc[matrix["rank_wis"] == 1, "method"].value_counts().to_dict(),
    "kendall_tau_mean": float(tau_df["kendall_tau"].mean()),
    "kendall_tau_min": float(tau_df["kendall_tau"].min()),
    "kendall_tau_max": float(tau_df["kendall_tau"].max()),
    "share_pairs_tau_ge_0_8": float((tau_df["kendall_tau"] >= 0.8 - 1e-12).mean()),
    "mscn_top2_cells": int((matrix.loc[matrix["method"] == "MSCN", "rank_wis"] <= 2).sum()),
    "mscn_last_cells": int((matrix.loc[matrix["method"] == "MSCN", "rank_wis"] == 5).sum()),
    "sc_last_or_second_last_cells": int(
        (matrix.loc[matrix["method"] == "SC", "rank_wis"] >= 4).sum()
    ),
}

# --------------------------------------------------------------------------- #
# 3. Reference / non-deployable and no-CP rows at 90% (context only)
# --------------------------------------------------------------------------- #
ref = pd.read_csv(MATRIX_METRICS)
ref = ref[(ref["conf"] == LEVEL) & ref["method"].isin(REFERENCE)].copy()
ref = ref.drop_duplicates(subset=["split", "model", "method"])
ref_summary = (
    ref.groupby(["method", "method_label"], sort=False)
    .agg(
        mean_coverage=("coverage", "mean"),
        mean_abs_cov_error=("coverage", lambda s: float(np.mean(np.abs(s - LEVEL)))),
        mean_width=("width", "mean"),
        mean_wis=("wis", "mean"),
        n_cells=("wis", "size"),
    )
    .reset_index()
)
save_csv(ref_summary, "rq2_reference_90.csv")

# --------------------------------------------------------------------------- #
# 4. Calibration-budget sensitivity
# --------------------------------------------------------------------------- #
cons = pd.read_csv(CONSOLIDATED)
budget_rows = []

# (a) calibration size halved vs full, four models, fixed method set.
size = cons[cons["protocol"].astype(str).str.startswith("cal_size_")].copy()
size["budget"] = np.where(size["protocol"].str.contains("half"), "half_1117", "full_2234")
size["source"] = "cal_size"
size = size[size["conformal_method"].isin(("SC", "MSC", "Gauss"))]
for row in size.itertuples():
    budget_rows.append(
        {
            "source": "cal_size",
            "protocol": row.protocol,
            "budget": "half_1117" if "half" in row.protocol else "full_2234",
            "model": row.point_model,
            "method": row.conformal_method,
            "level": float(row.confidence_level),
            "coverage": float(row.coverage),
            "width": float(row.width),
        }
    )

# (b) nested calibration fraction 30% vs 70%, one model family.
nested = cons[cons["protocol"].astype(str).str.startswith("nested_frac_")].copy()
for row in nested.itertuples():
    budget_rows.append(
        {
            "source": "nested_frac",
            "protocol": row.protocol,
            "budget": row.protocol.replace("nested_frac_", "frac_"),
            "model": row.point_model,
            "method": row.conformal_method,
            "level": float(row.confidence_level),
            "coverage": float(row.coverage),
            "width": float(row.width),
        }
    )
budget = pd.DataFrame(budget_rows)
budget["abs_cov_error"] = (budget["coverage"] - budget["level"]).abs()
save_csv(budget.sort_values(["source", "model", "method", "level", "budget"]),
         "rq2_budget_rows.csv")

# Pairwise budget changes, computed within source/model/method/level.
pairs = []
for keys, part in budget.groupby(["source", "model", "method", "level"]):
    if part["budget"].nunique() != 2:
        continue
    part = part.set_index("budget")
    first, second = sorted(part.index)
    # Sorted labels give half minus full, and 70% minus 30% fitting share.
    pairs.append(
        {
            "source": keys[0],
            "model": keys[1],
            "method": keys[2],
            "level": keys[3],
            "small_budget": first,
            "large_budget": second,
            "coverage_small": float(part.loc[first, "coverage"]),
            "coverage_large": float(part.loc[second, "coverage"]),
            "delta_coverage": float(part.loc[second, "coverage"] - part.loc[first, "coverage"]),
            "width_small": float(part.loc[first, "width"]),
            "width_large": float(part.loc[second, "width"]),
            "delta_width": float(part.loc[second, "width"] - part.loc[first, "width"]),
            "delta_abs_cov_error": float(
                part.loc[second, "abs_cov_error"] - part.loc[first, "abs_cov_error"]
            ),
        }
    )
budget_pairs = pd.DataFrame(pairs)
save_csv(budget_pairs, "rq2_budget_pairs.csv")

budget_summary = (
    budget_pairs.groupby(["source", "level"], sort=False)
    .agg(
        n_pairs=("delta_width", "size"),
        mean_delta_coverage=("delta_coverage", "mean"),
        max_abs_delta_coverage=("delta_coverage", lambda s: float(s.abs().max())),
        mean_delta_width=("delta_width", "mean"),
        max_abs_delta_width=("delta_width", lambda s: float(s.abs().max())),
        mean_delta_abs_cov_error=("delta_abs_cov_error", "mean"),
    )
    .reset_index()
)
save_csv(budget_summary, "rq2_budget_summary.csv")

# --------------------------------------------------------------------------- #
# 5. Machine-readable headline numbers
# --------------------------------------------------------------------------- #
rs = rank_summary.set_index("method")
best = rank_summary.iloc[0]
out = {
    "level": LEVEL,
    "n_cells": int(len(order_by_cell)),
    "n_models": int(matrix["model"].nunique()),
    "n_splits": int(matrix["split"].nunique()),
    "best_mean_wis_method": str(best["method"]),
    "best_mean_wis": float(best["mean_wis"]),
    "best_method_wins": int(best["wins"]),
    "best_method_mean_rank": float(best["mean_rank_wis"]),
    "sc_mean_wis": float(rs.loc["SC", "mean_wis"]),
    "sc_wins": int(rs.loc["SC", "wins"]),
    "mscn_mean_wis": float(rs.loc["MSCN", "mean_wis"]),
    "mscn_wins": int(rs.loc["MSCN", "wins"]),
    "mscn_mean_rank": float(rs.loc["MSCN", "mean_rank_wis"]),
    "mscn_mean_coverage": float(rs.loc["MSCN", "mean_coverage"]),
    "mscn_max_abs_cov_error": float(rs.loc["MSCN", "max_abs_cov_error"]),
    "nsc_mean_wis": float(rs.loc["NSC", "mean_wis"]),
    "msc_mean_wis": float(rs.loc["MSC", "mean_wis"]),
    "cqr_mean_wis": float(rs.loc["CQR", "mean_wis"]),
    **stability,
    "gauss_mean_wis": float(ref_summary.set_index("method").loc["Gauss", "mean_wis"]),
    "mae_band_mean_wis": float(ref_summary.set_index("method").loc["MAE-band", "mean_wis"]),
    "budget_pairs_n": int(len(budget_pairs)),
    "budget_max_abs_delta_coverage": float(budget_pairs["delta_coverage"].abs().max()),
    "budget_max_abs_delta_width": float(budget_pairs["delta_width"].abs().max()),
    "budget_max_abs_delta_width_share": float(
        (budget_pairs["delta_width"].abs() / budget_pairs["width_large"]).max()
    ),
}
with open(DATA_DIR / "rq2_numbers.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)

print("Wrote RQ2 outputs to", DATA_DIR)
print(json.dumps(out, indent=2))
print(rank_summary.to_string(index=False))
