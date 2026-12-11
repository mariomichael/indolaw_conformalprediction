"""Descriptive paired diagnostics from the archived 90% intervals."""

import numpy as np
import pandas as pd

from common import ARCHIVE, SEEDS, save_csv, wilson_ci


CALIBRATION_LEVEL = 0.9
MODES = {
    "CF-FLAT": "flat_MSCN", "CF-A": "A_top1_MSCN", "CF-B": "B_top1_MSCN",
    "CF-C": "C_top1_AC", "CF-A-UNION": "A_union_SC",
    "CF-B-UNION": "B_union_SC", "CF-C-UNION": "C_union_AC",
}


def split_records(seed):
    """Decode class IDs using the vocabulary that produced the saved predictions."""
    with (
        np.load(ARCHIVE["cascade"] / f"cascade_compare_predictions_seed{seed}.npz") as compare,
        np.load(ARCHIVE["cascade"] / f"cascade_sets_predictions_seed{seed}.npz") as sets,
        np.load(ARCHIVE["cascade"] / f"cascade_blend_predictions_seed{seed}.npz", allow_pickle=True) as blend,
        np.load(ARCHIVE["stage_probabilities"] / f"stage_probs_seed{seed}.npz", allow_pickle=True) as stage,
        np.load(ARCHIVE["article_probabilities"] / f"s2_lr_s{seed}.npz", allow_pickle=True) as article,
    ):
        y = compare[f"y_te__{seed}"]
        np.testing.assert_array_equal(y, sets[f"y_te__{seed}"])
        np.testing.assert_array_equal(y, blend[f"y_te__{seed}"])
        np.testing.assert_array_equal(blend[f"doc_id_te__{seed}"].astype(str),
                                      stage["doc_te"].astype(str))
        for label in ("true1", "true2"):
            np.testing.assert_array_equal(compare[f"{label}__{seed}"], sets[f"{label}__{seed}"])
        base = compare[f"g_te_flat__{seed}"]
        abs_flat = np.abs(y - base)
        raw = {
            "CF-FLAT": (blend, "flat__MSCN__90"), "CP-SC": (blend, "flat__SC__90"),
            "CF-A": (blend, "V3_charge_article__MSCN__90"),
            "CF-B": (blend, "V2_charge_K4__MSCN__90"),
            "CF-C": (compare, "C__90"), "CF-A-UNION": (sets, "union__90"),
            "CF-B-UNION": (compare, "Bunion__90"), "CF-C-UNION": (compare, "Cunion__90"),
        }
        frame = pd.DataFrame({
            "seed": seed,
            "charge": stage["cls1"].astype(str)[compare[f"true1__{seed}"]],
            "article": article["classes"].astype(str)[compare[f"true2__{seed}"]],
            "severity": blend[f"cat_te__{seed}"].astype(str),
        })
        for mode, (archive, key) in raw.items():
            separator = "__" if archive is blend else "_"
            lo, hi = (archive[f"{side}{separator}{key}__{seed}"] for side in ("lo", "hi"))
            assert np.isfinite(lo).all() and np.isfinite(hi).all() and (lo <= hi).all(), (seed, mode)
            frame[f"{mode}:below"] = y < lo
            frame[f"{mode}:above"] = y > hi
            frame[f"{mode}:covered"] = (y >= lo) & (y <= hi)
            frame[f"{mode}:width"] = hi - lo
        charge_ok = compare[f"pred1__{seed}"] == compare[f"true1__{seed}"]
        for mode, label, short in (("CF-A", "2", "A"), ("CF-B", "k", "B")):
            label_ok = compare[f"pred{label}__{seed}"] == compare[f"true{label}__{seed}"]
            frame[f"{mode}:path"] = np.select(
                [~charge_ok, ~label_ok], ["charge missed", "intermediate label missed"], default="both correct"
            )
            frame[f"{mode}:delta_ae"] = np.abs(y - compare[f"g_te_{short}__{seed}"]) - abs_flat
    return frame


def group_summary(cases):
    # Aggregate only the paired comparisons for the same group of cases.
    rows = []
    for stratum in ("severity", "charge", "article"):
        for (seed, group), group_cases in cases.groupby(["seed", stratum]):
            flat = group_cases["CF-FLAT:covered"].mean()
            for mode in (*MODES, "CP-SC"):
                metrics = group_cases[[f"{mode}:{k}" for k in ("below", "above", "covered", "width")]].mean()
                rows.append({
                    "seed": seed, "stratum": stratum, "group": group, "mode": mode,
                    "n": len(group_cases), "below": metrics.iloc[0], "above": metrics.iloc[1],
                    "coverage": metrics.iloc[2], "width": metrics.iloc[3],
                    "coverage_delta_vs_flat": metrics.iloc[2] - flat,
                })
    return pd.DataFrame(rows)


def path_summary(cases):
    rows = []
    for mode in ("CF-A", "CF-B"):
        for (seed, path), group in cases.groupby(["seed", f"{mode}:path"]):
            rows.append({
                "seed": seed, "mode": mode, "path": path, "n": len(group),
                "coverage": group[f"{mode}:covered"].mean(),
                "flat_coverage": group["CF-FLAT:covered"].mean(),
                "delta_mae_years": group[f"{mode}:delta_ae"].mean(),
            })
    return pd.DataFrame(rows)


def screen_summary(groups):
    counts = groups.groupby(["stratum", "group", "mode"]).agg(
        min_n=("n", "min"), splits=("seed", "size")
    ).reset_index()
    rows = []
    for stratum in ("severity", "charge", "article"):
        for threshold in ([0] if stratum == "severity" else (20, 30, 40)):
            common = counts[
                (counts.stratum == stratum) & (counts["mode"] == "CF-FLAT") &
                (counts.min_n >= threshold) & (counts.splits == len(SEEDS))
            ]
            for mode, mode_groups in groups[
                (groups.stratum == stratum) & (groups.group.isin(common.group))
            ].groupby("mode"):
                scores = mode_groups.groupby("group").coverage.mean()
                rows.append({
                    "stratum": stratum, "screen": threshold, "mode": mode,
                    "n_groups": len(scores), "worst_coverage": scores.min(),
                    "best_coverage": scores.max(),
                    "mean_abs_gap": (scores - CALIBRATION_LEVEL).abs().mean(),
                    "mean_width": mode_groups.groupby("group").width.mean().mean(),
                })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    cases = pd.concat([split_records(seed) for seed in SEEDS], ignore_index=True)
    groups = group_summary(cases)
    rates = [wilson_ci(round(row.coverage * row.n), row.n) for row in groups.itertuples()]
    groups[["wilson_lo", "wilson_hi"]] = rates
    save_csv(groups, "round2_group_diagnostics.csv")
    save_csv(path_summary(cases), "round2_path_diagnostics.csv")
    save_csv(screen_summary(groups), "cascade_group_screens.csv")
