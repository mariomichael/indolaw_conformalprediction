"""Matched baselines, positive-duration recalibration and earlier-year calibration."""
import numpy as np
import pandas as pd

from common import (ARCHIVE, CATS, LEVELS, cat_from_pred, load_primary,
                    naive_gauss, naive_mae_band, save_csv)
from cascades import staging
from evaluation.recalibrate import bounds, metric, verify
from evaluation.revision_checks import aligned_cases, lookup, reference_bounds, select_bounds


def calendar(seed, run, cal_ids, years):
    cal_year = np.array([years.get(k, 0) for k in cal_ids])
    test_year = np.array([years.get(k, 0) for k in run["doc_id"]])
    early = (cal_year > 0) & (cal_year <= 2015)
    later = (test_year >= 2016) & (test_year <= 2019)
    for method in ("SC", "NSC", "MSC", "MSCN"):
        intervals, _ = bounds(run["g_fit"], run["y_fit"], run["g_cp"][early],
                              run["y_cp"][early], run["g_te"][later], method)
        yield metric(seed, method, run["y_te"][later], run["g_te"][later], intervals,
                     n_cal=early.sum(), missing_cal=(cal_year == 0).sum(),
                     missing_test=(test_year == 0).sum())


def baselines(seed, run, data, fit_ids, cal_ids):
    from data.duration_audit import SECTIONS

    ids = run["doc_id"]
    y, point = run["y_te"], run["g_te"]
    reference = reference_bounds(run)["MSCN"]
    test = data.loc[ids]
    match = test[list(SECTIONS)].any(axis=1).to_numpy()
    for name, keep in (("Match", match), ("No match", ~match),
                       ("No demand", test.demand_days.isna().to_numpy())):
        yield metric(seed, name, y[keep], point[keep], select_bounds(reference, keep))
    split = staging.load_split(seed).set_index("doc_id")
    train = split.index[split.part == "train"]
    for key, name in (("primary", "Article"), ("charge", "Charge")):
        estimate, intervals, count = lookup(data.assign(charge=data[key]), train, ids)
        yield metric(seed, name, y, estimate, intervals, fallback=count)

    a, b, d = [data.loc[ix, "demand_days"].to_numpy() / 360 for ix in (fit_ids, cal_ids, ids)]
    fit, cal, eligible = map(np.isfinite, (a, b, d))
    fit_y, cal_y = run["y_fit"][fit], run["y_cp"][cal]
    coefficient = a[fit] @ fit_y / (a[fit] @ a[fit])
    for name, g, h, t in (("Demand", coefficient * a[fit], coefficient * b[cal], coefficient * d[eligible]),
                          ("Blend", run["g_fit"][fit], run["g_cp"][cal], point[eligible])):
        intervals, _ = bounds(g, fit_y, h, cal_y, t)
        if name == "Demand":
            _, info = bounds(g, fit_y, h, cal_y, t, "SC")
            scores = abs(cal_y - h)
            cutoff = info["q"]
            errors = abs(y[eligible] - t)
            yield dict(seed=seed, method="Pooled", cutoff=cutoff, ties=(scores == cutoff).sum(),
                       rank=np.ceil((len(scores) + 1) * .9), cal_n=len(scores),
                       cal_covered=(scores <= cutoff).sum(), test_n=len(errors),
                       test_covered=(errors <= cutoff).sum(), test_ties=(errors == cutoff).sum())
        yield metric(seed, name, y[eligible], t, intervals, n_fit=fit.sum(), n_cal=cal.sum(),
                     coefficient=coefficient if name == "Demand" else None)


def positive(seed, run):
    fit, cal, test = [run["y_" + part] > 0 for part in ("fit", "cp", "te")]
    g, y = run["g_fit"][fit], run["y_fit"][fit]
    h, z = run["g_cp"][cal], run["y_cp"][cal]
    t, v = run["g_te"][test], run["y_te"][test]
    for method in ("SC", "NSC", "MSC", "MSCN", "Gauss", "MAE-band", "CQR", "CQR-M"):
        if method == "Gauss":
            intervals = {level: naive_gauss(h, z, t, level) for level in LEVELS}
        elif method == "MAE-band":
            intervals = dict.fromkeys(LEVELS, naive_mae_band(h, z, t))
        else:
            intervals, _ = bounds(g, y, h, z, t, method, seed)
        overall = metric(seed, method, v, t, intervals, n_fit=fit.sum(), n_cal=cal.sum())
        groups = []
        for group in CATS:
            keep = run["cat_te"][test] == group
            groups.append(metric(seed, method, v[keep], t[keep], select_bounds(intervals, keep), group=group))
        levels = [dict(seed=seed, method=method, level=level, coverage=np.mean((lo <= v) & (v <= hi)),
                       width=(hi - lo).mean()) for level, (lo, hi) in intervals.items()]
        yield overall, groups, levels


def scale_diagnostics(seed, run):
    reference = reference_bounds(run)
    _, detail = bounds(*[run[key] for key in ("g_fit", "y_fit", "g_cp", "y_cp", "g_te")])
    lo, hi = reference["MSCN"][.9]
    for group, (intercept, slope) in detail["sigma"].items():
        keep = cat_from_pred(run["g_te"]) == group
        widths, counts = np.unique((hi - lo)[keep], return_counts=True)
        yield dict(seed=seed, group=group, intercept=intercept, slope=slope, n=keep.sum(),
                   largest_tie=counts.max(), width=widths[counts.argmax()], clipped=(lo[keep] == 0).sum(),
                   msc_delta=np.max(abs(np.array(reference["MSC"][.9])[:, keep] - np.array([lo, hi])[:, keep])))


def replay(labels, years):
    article = pd.read_csv(ARCHIVE["article_labels"], dtype=str).set_index("doc_id").primary_pasal
    data = labels.join(article.rename("primary")).fillna({"primary": ""})
    data["primary"] = data.primary.str.replace(r"\.0$", "", regex=True)
    metrics, groups, temporal, scales, ties, corruption, levels = [], [], [], [], [], [], []
    for seed, run in load_primary().items():
        fit, cal = aligned_cases(seed, run)
        charge = data.loc[run["doc_id"], "charge"]
        for group in charge.unique():
            if "korup" in group:
                keep = charge.to_numpy() == group
                y, point = run["y_te"][keep], run["g_te"][keep]
                intervals = select_bounds(reference_bounds(run)["MSCN"], keep)
                corruption.append(metric(seed, group, y, point, intervals,
                                         median=np.median(y), bias=np.mean(point - y), heavy=(y >= 5).sum()))
        for row in baselines(seed, run, data, fit, cal):
            if row["method"] == "Pooled":
                ties.append({k: v for k, v in row.items() if k != "method"})
            else:
                metrics.append(row)
        temporal.extend(calendar(seed, run, cal, years))
        scales.extend(scale_diagnostics(seed, run))
        for overall, by_group, by_level in positive(seed, run):
            metrics.append(overall)
            groups.extend(by_group)
            levels.extend(by_level)
    for name, rows, keys in (("checks", metrics, ["seed", "method"]),
                             ("positive_groups", groups, ["seed", "method", "group"]),
                             ("temporal", temporal, ["seed", "method"])):
        result = pd.DataFrame(rows)
        verify(name, result, keys)
        save_csv(result, name + ".csv")
    for name, rows, keys in (("slopes", scales, ["seed", "group"]), ("ties", ties, ["seed"]),
                             ("corruption", corruption, ["seed", "method"]),
                             ("levels", levels, ["seed", "method", "level"])):
        result = pd.DataFrame(rows)
        verify(name, result, keys)
        save_csv(result, name + ".csv")
