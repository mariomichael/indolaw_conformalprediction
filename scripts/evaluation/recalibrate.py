"""Recompute the calibration sensitivity experiments using frozen predictions."""
import argparse
import os
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE))
from run import verify_archive


def metric(seed, method, y, point, intervals, **extra):
    from evaluation.revision_checks import score

    low, high = intervals[.9]
    covered = (low <= y) & (y <= high)
    return dict(seed=seed, method=method, **score(y, point, intervals),
                below=(y < low).sum(), above=(y > high).sum(),
                narrow=(covered & (high - low <= 3)).mean(), **extra)


def bounds(g, y, h, z, t, method="MSCN", seed=None):
    from common import LEVELS, cat_from_pred
    from evaluation import interval_heads as cp

    if method == "SC":
        calculate = lambda level: cp.split_conformal(h, z, t, level)
    elif method == "NSC":
        calculate = lambda level: cp.normalized_conformal(g, y, h, z, t, level)
    elif method == "MSC":
        calculate = lambda level: cp.mondrian_conformal(
            h, z, t, level, cat_from_pred(h), cat_from_pred(t))
    else:
        args = (g, y, cat_from_pred(g), h, z, cat_from_pred(h), t, cat_from_pred(t))
        if method == "MSCN":
            calculate = lambda level: cp.mondrian_normalized_conformal(*args, level)
        elif method in ("CQR", "CQR-M"):
            fit = cp.cqr_intervals if method == "CQR" else cp.cqr_mondrian
            calculate = lambda level: fit(*args, level, seed=seed)
        else:
            raise ValueError(method)
    result = {}
    for level in LEVELS:
        lo, hi, detail = calculate(level)
        result[level] = lo, hi
        if level == .9:
            diagnostic = detail
    return result, diagnostic


def check_reference(seed, run):
    from common import LEVELS
    from evaluation.revision_checks import reference_bounds

    saved = reference_bounds(run)
    args = [run[k] for k in ("g_fit", "y_fit", "g_cp", "y_cp", "g_te")]
    for method in ("SC", "NSC", "MSC", "MSCN", "CQR", "CQR-M"):
        intervals, _ = bounds(*args, method, seed)
        for level in LEVELS:
            np.testing.assert_allclose(intervals[level], saved[method][level], atol=1e-8, rtol=1e-7,
                                       err_msg=f"Reference mismatch for {seed} {method} {level}")


def blend(seed, fit, cal, base):
    from evaluation import blend_heads as heads

    d = heads.prepare(seed, base["doc_id_ca"][fit])
    X = d["X_ca"].to_numpy(np.float32)
    test = d["X_te"].to_numpy(np.float32)
    y, cat, p = [d[k][fit] for k in ("y_ca", "cat_ca", "p_ca")]
    x = X[fit]
    first = heads.oof_ridge(x, y, seed)
    second = heads.oof_bucket(x, y, cat, p, seed)[0]
    ridge = heads.fit_ridge(x, y, seed)
    bucket = heads.fit_bucket_model(x, y, cat, p, seed=seed)

    def predict(features, mean):
        return (heads.predict_ridge(ridge, features) +
                heads.predict_bucket_model(bucket, features, mean)[0]) / 2

    return (first + second) / 2, predict(X[cal], d["p_ca"][cal]), predict(test, d["p_te"])


def redraw(seed, run):
    from cascades import staging
    from evaluation import blend_heads as heads

    base = heads.load_cached(seed)
    y, cat = base["y_ca"], base["cat_ca"]
    np.testing.assert_array_equal(base["doc_id_te"], run["doc_id"])
    rows = []
    for draw in range(101):
        random_state = seed if draw == 0 else 20261226 + 1000 * seed + draw
        fit, cal = staging.split_cal(random_state, cat, base["doc_id_ca"])
        g, h, t = blend(seed, fit, cal, base)
        if not draw:
            for value, key in zip((g, h, t), ("g_fit", "g_cp", "g_te")):
                np.testing.assert_allclose(value, run[key], atol=1e-5, err_msg=key)
            continue
        for method in ("SC", "NSC", "MSC", "MSCN", "CQR"):
            intervals, _ = bounds(g, y[fit], h, y[cal], t, method, seed)
            rows.append(metric(seed, method, run["y_te"], t, intervals, draw=draw))
        if draw % 10 == 0:
            print(f"Seed {seed}: {draw}/100 calibration redraws", flush=True)
    result = pd.DataFrame(rows)
    result["win"] = result.wis == result.groupby(["seed", "draw"]).wis.transform("min")
    return result


def ridge(seed, run):
    from cascades import staging
    from evaluation.blend_heads import load_cached

    base = load_cached(seed)
    fit, cal = staging.split_cal(seed, base["cat_ca"], base["doc_id_ca"])
    X, test = [np.column_stack([base[k + "_" + part] for k in ("cnn_bag", "cnn_small", "lgbm")])
               for part in ("ca", "te")]
    y = base["y_ca"]
    model = Ridge(alpha=1).fit(X[fit], y[fit])
    p, t = model.predict(X), model.predict(test)
    stage = staging.load_stage(seed)
    art = staging.load_article_probs(seed)
    np.testing.assert_array_equal(stage["doc_ca"], base["doc_id_ca"])
    np.testing.assert_array_equal(stage["doc_te"], run["doc_id"])
    a, b = [stage["P1_" + part].argmax(1) for part in ("ca", "te")]
    compat = staging.build_article_compat(seed, stage["cls1"], art["classes"])
    rows = []
    for name in ("Flat", "A", "B"):
        q, u = p, t
        if name != "Flat":
            if name == "A":
                x, z = [staging.filtered_article_top1(art["P_" + part], pred, stage["cls1"],
                                                       art["classes"], compat)
                        for part, pred in (("ca", a), ("te", b))]
                count = len(art["classes"])
            else:
                x, z = [stage["P2_" + part].argmax(1) for part in ("ca", "te")]
                count = len(stage["cls2"])
            offsets = staging.estimate_offsets(y[fit], p[fit], a[fit], x[fit],
                                               len(stage["cls1"]), count)["d12"]
            q, u = [point + np.array([offsets[i, j] for i, j in zip(one, two)])
                    for point, one, two in ((p, a, x), (t, b, z))]
        intervals, _ = bounds(q[fit], y[fit], q[cal], y[cal], u)
        rows.append(metric(seed, name, run["y_te"], u, intervals,
                           rmse=np.sqrt(np.mean((u - run["y_te"]) ** 2))))
    return pd.DataFrame(rows)


def verify(name, actual, keys, seed=None):
    from evaluation.v4_review import match

    expected = pd.read_csv(CODE / "results" / (name + ".csv"))
    if seed is not None:
        expected = expected[expected.seed == seed]

    def ordered(frame):
        return frame.set_index(keys, verify_integrity=True).sort_index().sort_index(axis=1)

    match(ordered(actual), ordered(expected))
    print(f"Verified {name}: {len(actual)} rows", flush=True)


def replay_seed(seed):
    if str(CODE / "scripts") not in sys.path:
        sys.path.insert(0, str(CODE / "scripts"))
    from common import DATA_DIR, load_primary

    run = load_primary()[seed]
    with threadpool_limits(1), warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="X does not have valid feature names")
        check_reference(seed, run)
        print(f"Verified archived endpoints for seed {seed}", flush=True)
        estimates = ridge(seed, run)
        verify("ridge", estimates, ["seed", "method"], seed=seed)
        estimates.to_csv(DATA_DIR / f"ridge_{seed}.csv", index=False)
        redraw(seed, run).to_csv(DATA_DIR / f"redraw_{seed}.csv", index=False)


def combine():
    from common import DATA_DIR, SEEDS, save_csv

    for name, output, keys in [("ridge", "ridge", ["seed", "method"]),
                               ("redraw", "redraw_five", ["seed", "draw", "method"])]:
        frames = [pd.read_csv(DATA_DIR / f"{name}_{seed}.csv") for seed in SEEDS]
        result = pd.concat(frames, ignore_index=True)
        verify(output, result, keys)
        save_csv(result, output + ".csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=[42, 43, 44])
    args = parser.parse_args()
    config = CODE / "config.toml"
    archive, out = args.archive.resolve(strict=True), args.out.resolve()
    if archive.is_relative_to(out) or out.is_relative_to(archive) or out.is_relative_to(CODE / "results"):
        parser.error("Choose a separate output folder.")
    verify_archive(archive, config, False)
    os.environ.update(THESIS_ARCHIVE=str(archive), THESIS_RESULTS=str(out), THESIS_CONFIG=str(config))
    sys.path.insert(0, str(CODE / "scripts"))
    from common import SEEDS
    for seed in ([args.seed] if args.seed else SEEDS):
        replay_seed(seed)
    if not args.seed:
        combine()
