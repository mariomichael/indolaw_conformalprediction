"""Calibration methods from the archived 13 November interval experiment."""
from typing import Iterable
import numpy as np
from common import CATS

MIN_BUCKET = 10


def conformal_quantile(scores: Iterable[float], level: float) -> float:
    """Finite-sample split-conformal quantile.

    q = k-th smallest score with k = ceil((n + 1) * level), clipped to [1, n].
    """
    s = np.asarray(scores, dtype=float)
    n = len(s)
    if n == 0:
        raise ValueError("empty calibration scores")
    if not (0.0 < level < 1.0):
        raise ValueError("level must be in (0, 1)")
    k = int(np.ceil((n + 1) * level))
    k = min(max(k, 1), n)
    return float(np.sort(s)[k - 1])


def onehot_bucket(b) -> np.ndarray:
    b = np.asarray(b)
    return np.column_stack([(b == c).astype(float) for c in CATS])


def split_conformal(g_cp, y_cp, g_eval, level: float):
    scores = np.abs(np.asarray(y_cp, float) - np.asarray(g_cp, float))
    q = conformal_quantile(scores, level)
    g_eval = np.asarray(g_eval, float)
    return np.clip(g_eval - q, 0.0, None), g_eval + q, {"q": q, "n_cal": len(scores)}


def normalized_conformal(g_fit, y_fit, g_cp, y_cp, g_eval, level: float,
                         min_sigma: float = 0.05):
    """Locally adaptive split conformal with sigma(g) = c0 + c1*|g|."""
    g_fit = np.asarray(g_fit, float)
    y_fit = np.asarray(y_fit, float)
    resid_fit = np.abs(y_fit - g_fit)
    A = np.column_stack([np.ones_like(g_fit), np.abs(g_fit)])
    coef, *_ = np.linalg.lstsq(A, resid_fit, rcond=None)
    c0, c1 = float(coef[0]), float(max(coef[1], 0.0))

    def sigma(g):
        return np.maximum(c0 + c1 * np.abs(np.asarray(g, float)), min_sigma)

    scores = np.abs(np.asarray(y_cp, float) - np.asarray(g_cp, float)) / sigma(g_cp)
    q = conformal_quantile(scores, level)
    g_eval = np.asarray(g_eval, float)
    lo = np.clip(g_eval - q * sigma(g_eval), 0.0, None)
    hi = g_eval + q * sigma(g_eval)
    return lo, hi, {"q_norm": q, "c0": c0, "c1": c1,
                    "mean_sigma_eval": float(np.mean(sigma(g_eval)))}


def mondrian_conformal(g_cp, y_cp, g_eval, level: float, groups_cp, groups_eval):
    """Group-conditional split conformal, one q per group."""
    y_cp = np.asarray(y_cp, float)
    g_cp = np.asarray(g_cp, float)
    groups_cp = np.asarray(groups_cp)
    groups_eval = np.asarray(groups_eval)
    scores = np.abs(y_cp - g_cp)
    q_global = conformal_quantile(scores, level)
    q_by = {}
    for c in np.unique(groups_cp):
        s = scores[groups_cp == c]
        if len(s) >= 2:
            q_by[str(c)] = conformal_quantile(s, level)
    g_eval = np.asarray(g_eval, float)
    lo = np.empty_like(g_eval)
    hi = np.empty_like(g_eval)
    for c in np.unique(groups_eval):
        m = groups_eval == c
        q = q_by.get(str(c), q_global)
        lo[m] = g_eval[m] - q
        hi[m] = g_eval[m] + q
    lo = np.clip(lo, 0.0, None)
    return lo, hi, {"q_per_group": q_by, "q_global": q_global}


def mondrian_normalized_conformal(g_fit, y_fit, b_fit, g_cp, y_cp, b_cp,
                                  g_eval, b_eval, level: float,
                                  min_sigma: float = 0.05,
                                  min_bucket: int = MIN_BUCKET):
    """Per-group normalised split conformal."""
    g_fit = np.asarray(g_fit, float)
    y_fit = np.asarray(y_fit, float)
    b_fit = np.asarray(b_fit)
    g_cp = np.asarray(g_cp, float)
    y_cp = np.asarray(y_cp, float)
    b_cp = np.asarray(b_cp)
    g_eval = np.asarray(g_eval, float)
    b_eval = np.asarray(b_eval)

    A = np.column_stack([np.ones_like(g_fit), np.abs(g_fit)])
    coef, *_ = np.linalg.lstsq(A, np.abs(y_fit - g_fit), rcond=None)
    gc0, gc1 = float(coef[0]), float(max(coef[1], 0.0))
    sig_fit = {}
    for c in CATS:
        m = b_fit == c
        if m.sum() < min_bucket:
            continue
        A = np.column_stack([np.ones(int(m.sum())), np.abs(g_fit[m])])
        coef, *_ = np.linalg.lstsq(A, np.abs(y_fit[m] - g_fit[m]), rcond=None)
        sig_fit[c] = (float(coef[0]), float(max(coef[1], 0.0)))

    def sigma(g, b):
        out = np.empty_like(g)
        for c in np.unique(b):
            m = b == c
            a, s = sig_fit.get(c, (gc0, gc1))
            out[m] = np.maximum(a + s * np.abs(g[m]), min_sigma)
        return out

    scores = np.abs(y_cp - g_cp) / sigma(g_cp, b_cp)
    q_global = conformal_quantile(scores, level)
    q_by = {}
    for c in np.unique(b_cp):
        m = b_cp == c
        if m.sum() >= 2:
            q_by[str(c)] = conformal_quantile(scores[m], level)

    lo = np.empty_like(g_eval)
    hi = np.empty_like(g_eval)
    for c in np.unique(b_eval):
        m = b_eval == c
        q = q_by.get(str(c), q_global)
        s = sigma(g_eval[m], b_eval[m])
        lo[m] = g_eval[m] - q * s
        hi[m] = g_eval[m] + q * s
    return np.clip(lo, 0.0, None), hi, {"q_per_group": q_by,
                                        "q_global": q_global,
                                        "sigma": sig_fit}


def cqr_intervals(g_fit, y_fit, b_fit, g_cp, y_cp, b_cp, g_eval, b_eval,
                  level: float, seed: int = 42, n_estimators: int = 200):
    """Conformalized Quantile Regression with LightGBM quantile heads."""
    import lightgbm as lgb

    alpha_lo = (1.0 - level) / 2.0
    alpha_hi = (1.0 + level) / 2.0

    X_fit = np.column_stack([np.asarray(g_fit, float), onehot_bucket(b_fit)])
    X_cp = np.column_stack([np.asarray(g_cp, float), onehot_bucket(b_cp)])
    X_ev = np.column_stack([np.asarray(g_eval, float), onehot_bucket(b_eval)])
    y_fit = np.asarray(y_fit, float)

    params = dict(
        objective="quantile",
        n_estimators=n_estimators,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=20,
        subsample=0.9,
        subsample_freq=1,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        random_state=seed,
        n_jobs=4,
        deterministic=True,
        force_col_wise=True,
        verbose=-1,
    )
    m_lo = lgb.LGBMRegressor(alpha=alpha_lo, **params).fit(X_fit, y_fit)
    m_hi = lgb.LGBMRegressor(alpha=alpha_hi, **params).fit(X_fit, y_fit)

    q_lo_cp = m_lo.predict(X_cp)
    q_hi_cp = m_hi.predict(X_cp)
    q_lo_ev = m_lo.predict(X_ev)
    q_hi_ev = m_hi.predict(X_ev)
    q_lo_cp, q_hi_cp = np.minimum(q_lo_cp, q_hi_cp), np.maximum(q_lo_cp, q_hi_cp)
    q_lo_ev, q_hi_ev = np.minimum(q_lo_ev, q_hi_ev), np.maximum(q_lo_ev, q_hi_ev)

    E = np.maximum(q_lo_cp - np.asarray(y_cp, float),
                   np.asarray(y_cp, float) - q_hi_cp)
    Q = conformal_quantile(E, level)
    lo = np.clip(q_lo_ev - Q, 0.0, None)
    hi = q_hi_ev + Q
    return lo, hi, {"Q": Q, "alpha_lo": alpha_lo, "alpha_hi": alpha_hi,
                    "q_lo_mean": float(np.mean(q_lo_ev)),
                    "q_hi_mean": float(np.mean(q_hi_ev))}


def cqr_mondrian(g_fit, y_fit, b_fit, g_cp, y_cp, b_cp, g_eval, b_eval,
                 level: float, seed: int = 42, n_estimators: int = 200,
                 min_bucket: int = 10):
    """Mondrian (bucket-conditional) conformalized quantile regression.

    The quantile heads are the same as ``cqr_intervals``; only the conformal
    correction ``Q`` is computed per predicted K4 bucket on cal_cp.
    """
    import lightgbm as lgb

    alpha_lo = (1.0 - level) / 2.0
    alpha_hi = (1.0 + level) / 2.0
    X_fit = np.column_stack([np.asarray(g_fit, float), onehot_bucket(b_fit)])
    X_cp = np.column_stack([np.asarray(g_cp, float), onehot_bucket(b_cp)])
    X_ev = np.column_stack([np.asarray(g_eval, float), onehot_bucket(b_eval)])
    y_fit = np.asarray(y_fit, float)

    params = dict(
        objective="quantile", n_estimators=n_estimators, learning_rate=0.05,
        num_leaves=15, min_child_samples=20, subsample=0.9, subsample_freq=1,
        colsample_bytree=0.9, reg_lambda=1.0, random_state=seed, n_jobs=4,
        deterministic=True, force_col_wise=True, verbose=-1)
    m_lo = lgb.LGBMRegressor(alpha=alpha_lo, **params).fit(X_fit, y_fit)
    m_hi = lgb.LGBMRegressor(alpha=alpha_hi, **params).fit(X_fit, y_fit)
    q_lo_cp = np.minimum(m_lo.predict(X_cp), m_hi.predict(X_cp))
    q_hi_cp = np.maximum(m_lo.predict(X_cp), m_hi.predict(X_cp))
    q_lo_ev = np.minimum(m_lo.predict(X_ev), m_hi.predict(X_ev))
    q_hi_ev = np.maximum(m_lo.predict(X_ev), m_hi.predict(X_ev))

    E = np.maximum(q_lo_cp - np.asarray(y_cp, float),
                   np.asarray(y_cp, float) - q_hi_cp)
    q_global = conformal_quantile(E, level)
    q_by = {}
    for c in np.unique(b_cp):
        m = b_cp == c
        if int(m.sum()) >= min_bucket:
            q_by[str(c)] = conformal_quantile(E[m], level)

    lo = np.empty_like(np.asarray(g_eval, float))
    hi = np.empty_like(lo)
    for c in np.unique(b_eval):
        m = b_eval == c
        q = q_by.get(str(c), q_global)
        lo[m] = q_lo_ev[m] - q
        hi[m] = q_hi_ev[m] + q
    return np.clip(lo, 0.0, None), hi, {
        "q_per_group": q_by, "q_global": q_global,
        "alpha_lo": alpha_lo, "alpha_hi": alpha_hi}
