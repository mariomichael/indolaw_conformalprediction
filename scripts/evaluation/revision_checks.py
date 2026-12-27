"""Required revision checks using frozen point predictions and judgment metadata."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from cascades.group_diagnostics import group_summary, split_records
from common import (
    ARCHIVE, CATS, EDGES, LEVELS, METHODS, SEEDS, bootstrap_diff, load_primary, naive_gauss,
    naive_mae_band, save_csv, wis_doc,
)
from evaluation.reference_diagnostics import observed_group_interval


def reference_bounds(run):
    result = {method: {level: (run["lo"][method, level], run["hi"][method, level])
                       for level in LEVELS} for method in METHODS}
    y_cal, p_cal, point = run["y_cp"], run["g_cp"], run["g_te"]
    mae_band = naive_mae_band(p_cal, y_cal, point)
    result["MAE-band"] = dict.fromkeys(LEVELS, mae_band)
    result["Gauss"] = {level: naive_gauss(p_cal, y_cal, point, level) for level in LEVELS}
    return result


def score(y, point, bounds):
    low, high = bounds[.90]
    return {
        "n_test": len(y),
        "coverage": ((low <= y) & (y <= high)).mean(),
        "width": (high - low).mean(),
        "wis": wis_doc(y, point, bounds).mean(),
        "mae": np.abs(point - y).mean(),
    }


def select_bounds(bounds, chosen):
    return {level: (lo[chosen], hi[chosen]) for level, (lo, hi) in bounds.items()}


def zero_and_tail(runs):
    overall, groups, misses = [], [], []
    for seed, run in runs.items():
        y, point = run["y_te"], run["g_te"]
        positive = y > 0
        ae = np.abs(y - point)
        top = ae >= np.quantile(ae, .90)
        methods = reference_bounds(run)
        methods["MSC-true"] = {.90: observed_group_interval(run)}
        for method, bounds in methods.items():
            lo, hi = bounds[.90]
            below, above = y < lo, y > hi
            by_level = [((y[positive] >= a[positive]) & (y[positive] <= b[positive])).mean()
                        for a, b in bounds.values()]
            gaps = np.abs(np.asarray(by_level) - np.asarray(tuple(bounds)))
            base = {"seed": seed, "method": method}
            if method != "MSC-true":
                overall.append({**base, **score(y[positive], point[positive], select_bounds(bounds, positive)),
                                "mean_gap": gaps.mean(), "max_gap": gaps.max(),
                                "n_zeros": int((~positive).sum())})
            misses.append({**base, "all_misses": int((below | above).sum()),
                           "tail_misses": int(((below | above) & top).sum()),
                           "cutoff": np.quantile(ae, .90),
                           "mae_band_radius": np.abs(run["y_cp"] - run["g_cp"]).mean(),
                           "crosses_length_boundary": ((lo[:, None] < EDGES) & (hi[:, None] >= EDGES)).any(axis=1).mean()})
            for group in CATS:
                here = run["cat_te"] == group
                kept = here & positive
                groups.append({**base, "group": group, "n": int(kept.sum()),
                               "coverage": (~(below | above))[kept].mean(),
                               "below": below[kept].mean(), "above": above[kept].mean(),
                               "width": (hi - lo)[kept].mean(),
                               "below_full_n": int((below & here).sum()),
                               "below_zero_n": int((below & here & ~positive).sum())})
    for name, rows in (("positive_test_intervals", overall),
                       ("positive_test_groups", groups), ("tail_miss_counts", misses)):
        save_csv(pd.DataFrame(rows), f"{name}.csv")


def weakest_charge():
    records = group_summary(pd.concat([split_records(seed) for seed in SEEDS]))
    direct = records[records.stratum.eq("charge") & records["mode"].eq("CF-FLAT")]
    eligible = direct.groupby("group").filter(
        lambda group: len(group) == len(SEEDS) and group.n.min() >= 30
    )
    family = eligible.groupby("group").coverage.mean().idxmin()
    rows = eligible[eligible.group.eq(family)].copy()
    rows["covered"] = (rows.n * rows.coverage).round().astype(int)
    save_csv(rows[["seed", "group", "n", "covered", "coverage"]], "weakest_direct_charge.csv")


def bootstrap_leading_methods(runs):
    rows = []
    for seed, run in runs.items():
        y, point = run["y_te"], run["g_te"]
        bounds = reference_bounds(run)
        doc = {}
        for method in ("MSCN", "NSC"):
            lo, hi = bounds[method][.90]
            doc[method] = {
                "WIS": wis_doc(y, point, bounds[method]),
                "width_90": hi - lo,
                "coverage_90": ((y >= lo) & (y <= hi)).astype(float),
            }
        for measure, left in doc["MSCN"].items():
            rows.append({"seed": seed, "comparison": "MSCN - NSC", "metric": measure,
                         **bootstrap_diff(left, doc["NSC"][measure])})
    save_csv(pd.DataFrame(rows), "bootstrap_mscn_nsc_by_seed.csv")


def aligned_cases(seed, run):
    with np.load(ARCHIVE["outer_labels"] / f"seed{seed}" / "labels.npz", allow_pickle=True) as z:
        fit, cp = train_test_split(np.arange(len(z["y_ca"])), test_size=.5,
                                   random_state=seed, stratify=z["cat_ca"])
        fit, cp = np.sort(fit), np.sort(cp)
        np.testing.assert_array_equal(z["y_ca"][fit], run["y_fit"])
        np.testing.assert_array_equal(z["y_ca"][cp], run["y_cp"])
        np.testing.assert_array_equal(z["cat_ca"][cp].astype(str), run["cat_cp"])
        np.testing.assert_array_equal(z["doc_id_te"].astype(str), run["doc_id"])
        np.testing.assert_array_equal(z["y_te"], run["y_te"])
        return z["doc_id_ca"][fit].astype(str), z["doc_id_ca"][cp].astype(str)


def lookup(labels, train_ids, test_ids):
    train = labels.loc[train_ids]
    fitted = {group: part.target_days.to_numpy() / 360
              for group, part in train.groupby("charge") if group and len(part) >= 30}
    test_groups = labels.loc[test_ids, "charge"]
    pooled = train.target_days.to_numpy() / 360
    probs = [.5, *[(1 - level) / 2 for level in LEVELS], *[(1 + level) / 2 for level in LEVELS]]
    quantiles = {group: np.quantile(values, probs) for group, values in fitted.items()}
    pooled_quantiles = np.quantile(pooled, probs)
    values = np.stack([quantiles.get(group, pooled_quantiles) for group in test_groups]).T
    intervals = {level: (values[1+i], values[1+i+len(LEVELS)]) for i, level in enumerate(LEVELS)}
    return values[0], intervals, int((~test_groups.isin(fitted)).sum())


def source_checks(runs, corpus):
    from data.duration_audit import SECTIONS, scan

    manifests = {seed: pd.read_csv(ARCHIVE["outer_splits"] / f"split_seed{seed}.csv",
                                  dtype=str).set_index("doc_id") for seed in SEEDS}
    ids = set(manifests[SEEDS[0]].index)
    if any(set(frame.index) != ids or not frame.index.is_unique for frame in manifests.values()):
        raise ValueError("Unexpected difference between the archived cleaned manifests.")
    labels = scan(corpus, ids)
    audit = []
    for name, rows in (("All cleaned", labels), ("Positive recorded term", labels[labels.target_days > 0]),
                       ("Zero recorded term", labels[labels.target_days == 0])):
        scopes = {tag: rows[tag] for tag in SECTIONS}
        scopes["Any of four"] = rows[list(SECTIONS)].any(axis=1)
        scopes["Exact integer followed by days"] = rows.literal_days
        for scope, match in scopes.items():
            audit.append({"set": name, "scope": scope, "n": len(rows), "match": int(match.sum())})
    save_csv(pd.DataFrame(audit), "duration_text_audit.csv")
    codes = labels[labels.target_days.eq(0)].verdict_code.value_counts().rename_axis("verdict_code")
    save_csv(codes.rename("count").reset_index(), "zero_verdict_metadata.csv")
    baselines = []
    for seed, run in runs.items():
        fit, cp = aligned_cases(seed, run)
        test = run["doc_id"]
        for ids, y in ((fit, run["y_fit"]), (cp, run["y_cp"]), (test, run["y_te"])):
            np.testing.assert_allclose(labels.loc[ids, "target_days"].to_numpy() / 360, y,
                                       atol=1e-7, rtol=1e-7)
        if not all(manifests[seed].loc[group, "part"].eq(part).all()
                   for group, part in ((fit, "cal"), (cp, "cal"), (test, "test"))):
            raise ValueError(f"Seed {seed} has a document outside its stated partition.")
        train = manifests[seed].index[manifests[seed].part.eq("train")]
        y = run["y_te"]
        lp, lb, fallback = lookup(labels, train, test)
        baselines.append({"seed": seed, "method": "Charge-family quantiles",
                          "pooled_fallback": fallback, **score(y, lp, lb)})
        ref = reference_bounds(run)["MSCN"]
        baselines.append({"seed": seed, "method": "Reference conformal, all",
                          **score(y, run["g_te"], ref)})
        a, b, c = (labels.loc[ids, "demand_days"].to_numpy() / 360 for ids in (fit, cp, test))
        af, bc, ct = np.isfinite(a), np.isfinite(b), np.isfinite(c)
        coefficient = float(a[af] @ run["y_fit"][af] / (a[af] @ a[af]))
        p = coefficient * c[ct]
        scores = np.sort(np.abs(run["y_cp"][bc] - coefficient * b[bc]))
        intervals = {}
        for level in LEVELS:
            rank = int(np.ceil((len(scores) + 1) * level))
            if rank > len(scores):
                raise ValueError(f"Insufficient calibration demands for level {level}")
            cutoff = scores[rank - 1]
            intervals[level] = (np.maximum(0, p - cutoff), p + cutoff)
        baselines.append({"seed": seed, "method": "Prosecution demand", "coefficient": coefficient,
                          "n_fit": int(af.sum()), "n_cal": int(bc.sum()), **score(y[ct], p, intervals)})
        baselines.append({"seed": seed, "method": "Reference conformal, matched",
                          **score(y[ct], run["g_te"][ct], select_bounds(ref, ct))})
    save_csv(pd.DataFrame(baselines), "revision_baselines.csv")
    return labels


def width_deciles(runs):
    rows = []
    for method in ("MSCN", "NSC"):
        splits = []
        for seed, run in runs.items():
            y = run["y_te"]
            lo, hi = run["lo"][method, .90], run["hi"][method, .90]
            splits.append(pd.DataFrame({"seed": seed, "width": hi - lo,
                                         "covered": (y >= lo) & (y <= hi)}))
        pooled = pd.concat(splits, ignore_index=True)
        cuts = np.quantile(pooled.width, np.linspace(0, 1, 11))
        bins, upper_indices = np.unique(cuts[::-1], return_index=True)
        groups = pd.cut(pooled.width, bins, labels=10 - upper_indices[1:], include_lowest=True)
        for group, bucket in pooled.groupby(groups, observed=True):
            rows.append({"method": method, "percentile_through": int(group) * 10,
                         "n": len(bucket), "max_width": bucket.width.max(),
                         "mean_width": bucket.width.mean(), "coverage": bucket.covered.mean()})
    save_csv(pd.DataFrame(rows), "coverage_by_width_decile.csv")


def main():
    runs = load_primary()
    zero_and_tail(runs)
    weakest_charge()
    bootstrap_leading_methods(runs)
    width_deciles(runs)
    if source := os.environ.get("THESIS_CORPUS"):
        return source_checks(runs, Path(source))


if __name__ == "__main__":
    main()
