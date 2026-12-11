"""Compare reproduced metrics with the original arrays-to-report chain.

This check extends experiments/05_verify_numbers.py to use the per-case RQ2
panel and preserve documented differences from legacy reporting.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common import ARCHIVE, DATA_DIR, save_csv


def compare(name, actual, former, keys, columns):
    if actual.duplicated(keys).any() or former.duplicated(keys).any():
        raise ValueError(f"{name}: expected unique keys {keys}")
    joined = actual[keys + columns].merge(
        former[keys + columns], on=keys, how="left", validate="one_to_one",
        suffixes=("_new", "_old"), indicator=True,
    )
    if not joined["_merge"].eq("both").all():
        raise ValueError(f"{name}: an archived comparison row is missing")
    records = []
    for item in joined.to_dict("records"):
        key = ", ".join(f"{k}={item[k]}" for k in keys)
        for col in columns:
            new, old = item[f"{col}_new"], item[f"{col}_old"]
            if pd.isna(new) and pd.isna(old):
                continue
            status, reason = "pass", ""
            if not np.isclose(new, old, rtol=0, atol=1e-9):
                status = "fail"
                if (name == "staged intervals"
                        and item["mode"] in ("A_union_SC", "B_union_SC", "C_union_AC")
                        and not np.isclose(item["level"], .90)
                        and col in ("joint_coverage", "l1_coverage", "l2_coverage")):
                    status = "corrected"
                    reason = "Score the envelope with the label sets from the same nominal level."
                elif (name == "staged intervals"
                      and item["mode"] in ("A_top1_MSCN", "B_top1_MSCN", "C_top1_AC")
                      and col in ("l1_coverage", "l2_coverage")):
                    status = "corrected"
                    reason = "Report top-label accuracy for single-label rows."
            records.append({"source": name, "key": key, "metric": col,
                            "reproduced": new, "archived": old, "difference": new - old,
                            "status": status, "reason": reason})
    return records


def read_out(filename):
    return pd.read_csv(DATA_DIR / filename)


def read_archive(filename):
    return pd.read_csv(ARCHIVE["cascade"] / filename)


def main():
    records = []
    reference = read_out("interval_metrics_all_levels.csv")
    recorded_intervals = pd.read_csv(ARCHIVE["reference_metrics"])
    records.extend(compare(
        "reference CP interval source", reference[reference.method.isin(recorded_intervals.method)],
        recorded_intervals, ["seed", "method", "level"],
        ["coverage", "width", "median_width", "interval_score"],
    ))
    full = pd.read_csv(ARCHIVE["model_panel"] / "all_metrics.csv")
    replay = read_out("rq2_replayed_panel.csv")
    records.extend(compare(
        "six-model interval source", replay, full, ["split", "model", "method", "conf"],
        ["coverage", "width", "median_width", "wis"],
    ))
    panel = pd.read_csv(ARCHIVE["model_panel"] / "point_metrics.csv").query("eval == 'test'")
    records.extend(compare(
        "six-model point source", read_out("rq2_point_by_seed.csv"), panel,
        ["split", "model"], ["r2", "mae", "rmse"],
    ))
    comparisons = (
        ("reference point", "point_metrics_by_seed.csv", ["seed"],
         ["r2", "mae", "rmse", "bias_pred_minus_true", "spearman", "ae_p90",
          "ae_p95", "ae_p99", "share_ae_gt_2mae", "share_ae_gt_3mae"]),
        ("reference intervals", "interval_metrics_all_levels.csv", ["seed", "method", "level"],
         ["coverage", "width", "wis", "coverage_n", "n"]),
        ("reference bootstrap", "bootstrap_primary_by_seed.csv", ["seed", "comparison", "metric"],
         ["mean_diff", "ci_lo", "ci_hi", "p_value"]),
        ("ranks", "rq2_cells_90.csv", ["split", "model", "method"],
         ["wis", "rank_wis", "coverage", "width"]),
        ("ranking summary", "rq2_rank_summary.csv", ["method"],
         ["mean_wis", "mean_rank_wis", "wins", "mean_coverage", "mean_width"]),
        ("budget contrasts", "rq2_budget_pairs.csv", ["source", "model", "method", "level"],
         ["delta_coverage", "delta_width", "delta_abs_cov_error"]),
        ("budget summary", "rq2_budget_summary.csv", ["source", "level"],
         ["mean_delta_coverage", "mean_delta_width", "max_abs_delta_coverage", "max_abs_delta_width"]),
        ("staged point", "cascade_compare_point_by_seed.csv", ["seed", "variant"],
         ["r2", "mae", "rmse", "bias_pred_minus_true", "spearman"]),
        ("staged intervals", "cascade_compare_by_seed.csv", ["seed", "mode", "level"],
         ["coverage", "width", "wis", "joint_coverage", "l1_coverage", "l2_coverage"]),
        ("staged diagnostics", "cascade_compare_stage.csv", ["seed"],
         ["l1_top1_acc", "article_top1_acc", "k4_top1_acc", "l1_size_90",
          "article_size_90", "k4_size_90", "article_cells", "k4_cells", "c_fallback_share",
          "article_share_docs_in_cells_lt_20", "k4_share_docs_in_cells_lt_20"]),
        ("staged bootstrap", "cascade_compare_bootstrap_by_seed.csv", ["seed", "comparison", "metric"],
         ["mean_diff", "ci_lo", "ci_hi", "p_value"]),
        ("staged groups", "round2_group_diagnostics.csv", ["seed", "stratum", "group", "mode"],
         ["n", "coverage", "width", "below", "above"]),
    )
    for kind, file, keys, columns in comparisons:
        records.extend(compare(kind, read_out(file), read_archive(file), keys, columns))
    key = "share_pairs_tau_ge_0_8"
    values = [json.loads((directory / "rq2_numbers.json").read_text(encoding="utf-8"))[key]
              for directory in (DATA_DIR, ARCHIVE["cascade"])]
    new, old = values
    records.append({"source": "Kendall threshold", "key": "all 153 pairs", "metric": key,
                    "reproduced": new, "archived": old, "difference": new - old,
                    "status": "pass" if abs(new - old) <= 1e-12 else "corrected",
                    "reason": "Include floating-point values mathematically equal to 0.8."})
    audit = pd.DataFrame(records)
    save_csv(audit, "audit_all_checks.csv")
    save_csv(audit[audit.status != "pass"], "audit_differences.csv")
    print(audit.status.value_counts().to_string())
    fails = audit[audit.status == "fail"]
    if not fails.empty:
        print(fails.head(14).to_string(index=False))
        raise ValueError(f"Found {len(fails)} unexplained differences. See audit_differences.csv.")


if __name__ == "__main__":
    main()
