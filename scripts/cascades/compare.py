"""Replay staged scoring from experiments/09_cascade_compare.py.

The reference estimates and early-stage probabilities stay frozen. The
stricter rows score joint success using their corresponding label sets.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from common import ARCHIVE, DATA_DIR, LEVELS, N_BOOT, SEEDS, bootstrap_diff, point_metrics, wis_doc
from cascades import staging as c19

LEVEL = 0.90
ALPHA = 1.0 - LEVEL
BONF_LEVEL = 1.0 - ALPHA / 3.0
MIN_GROUP = 30
BOOT_SEED = 20261130


def log(*args):
    print(f"[{time.strftime('%H:%M:%S')}]", *args, flush=True)


def q_conformal(scores, level: float) -> float:
    scores = np.sort(np.asarray(scores, float))
    n = len(scores)
    k = min(max(int(np.ceil((n + 1) * level)), 1), n)
    return float(scores[k - 1])


def apply_lac(P: np.ndarray, allowed: np.ndarray, q: float) -> np.ndarray:
    P = np.asarray(P, float)
    allowed = np.asarray(allowed, bool)
    sets = allowed & ((1.0 - P) <= q + 1e-12)
    empty = ~sets.any(axis=1)
    if empty.any():
        sets[empty, P[empty].argmax(axis=1)] = True
    return sets


def lac_sets(P: np.ndarray, true: np.ndarray, allowed: np.ndarray,
             level: float) -> tuple[np.ndarray, float]:
    P = np.asarray(P, float)
    true = np.asarray(true, int)
    allowed = np.asarray(allowed, bool)
    row = np.arange(len(true))
    scores = np.where(allowed[row, true], 1.0 - P[row, true], 1.0)
    q = q_conformal(scores, level)
    return apply_lac(P, allowed, q), q


def allowed_matrix(P: np.ndarray, pred_charge: np.ndarray, cls1: np.ndarray,
                   art_classes: np.ndarray, compat: dict) -> np.ndarray:
    P = np.asarray(P, float)
    allowed = np.zeros_like(P, dtype=bool)
    for i, ci in enumerate(np.asarray(pred_charge, int)):
        names = compat.get(str(cls1[ci]), set())
        idx = [j for j, a in enumerate(art_classes) if str(a) in names]
        if idx:
            allowed[i, idx] = True
        else:
            allowed[i, :] = True
    return allowed


def union_intervals(sets: np.ndarray, G: np.ndarray, q: float
                    ) -> tuple[np.ndarray, np.ndarray]:
    sets = np.asarray(sets, bool)
    G = np.asarray(G, float)
    lo = np.where(sets, G - q, np.inf).min(axis=1)
    hi = np.where(sets, G + q, -np.inf).max(axis=1)
    return np.clip(lo, 0.0, None), hi


def interval_metrics(y, lo, hi, level: float) -> dict:
    width = hi - lo
    covered = (y >= lo) & (y <= hi)
    return {
        "coverage": float(covered.mean()),
        "width": float(width.mean()),
        "median_width": float(np.median(width)),
        "level": float(level),
    }


def fit_scale(g_fit: np.ndarray, y_fit: np.ndarray) -> tuple[float, float]:
    """Non-negative linear scale c0 + c1 * |g|, as in experiment 7."""
    A = np.column_stack([np.ones_like(g_fit), np.abs(g_fit)])
    coef, *_ = np.linalg.lstsq(A, np.abs(np.asarray(y_fit, float) - g_fit),
                               rcond=None)
    return float(max(coef[0], 0.05)), float(max(coef[1], 0.0))


def scale(g: np.ndarray, c0: float, c1: float) -> np.ndarray:
    return np.maximum(c0 + c1 * np.abs(np.asarray(g, float)), 0.05)


def article_conditional_intervals(g_fit, y_fit, g_cp, y_cp, g_te,
                                  art_cp, art_te, level: float):
    """Mondrian L3 calibration by predicted article with a sparse-group fallback."""
    c0, c1 = fit_scale(g_fit, y_fit)
    s_cp = scale(g_cp, c0, c1)
    s_te = scale(g_te, c0, c1)
    scores = np.abs(np.asarray(y_cp, float) - g_cp) / s_cp
    q_global = q_conformal(scores, level)
    q_by = {}
    n_by = {}
    for a in np.unique(art_cp):
        m = art_cp == a
        n_by[int(a)] = int(m.sum())
        if m.sum() >= MIN_GROUP:
            q_by[int(a)] = q_conformal(scores[m], level)
    q_te = np.array([q_by.get(int(a), q_global) for a in art_te], float)
    lo = np.clip(g_te - q_te * s_te, 0.0, None)
    hi = g_te + q_te * s_te
    return lo, hi, q_global, q_by, n_by


def fastpath_intervals(sets1_cp, sets2_cp, sets1_te, sets2_te,
                       g_cp, y_cp, g_te, G_cp, G_te, sigma_cp, sigma_te,
                       level: float):
    """Old fastpath routing, reimplemented on the current nested split.

    The layer-1 and layer-2 sets are calibrated on ``cal_fit`` and applied to
    ``cal_cp``/``test``.  The layer-3 fastpath quantile is calibrated on
    ``cal_cp``.  The cell offsets are fitted on ``cal_fit``.  Scores are
    normalized by the same linear scale used elsewhere, so the fastpath is
    compared with the union on a common interval scale.
    """
    cells_cp = [[(int(a), int(b)) for a in np.where(sets1_cp[i])[0]
                 for b in np.where(sets2_cp[i])[0]]
                for i in range(len(y_cp))]
    cells_te = [[(int(a), int(b)) for a in np.where(sets1_te[i])[0]
                 for b in np.where(sets2_te[i])[0]]
                for i in range(len(g_te))]

    def dvals(cells, G, i, base_g):
        return np.array([G[i, b] - base_g[i] for _, b in cells], float)

    scores = np.empty(len(y_cp), float)
    for i, cells in enumerate(cells_cp):
        if not cells:
            scores[i] = abs(y_cp[i] - g_cp[i]) / sigma_cp[i]
            continue
        ds = dvals(cells, G_cp, i, g_cp)
        if len(cells) == 1:
            scores[i] = abs(y_cp[i] - (g_cp[i] + ds[0])) / sigma_cp[i]
        else:
            centre = 0.5 * (ds.min() + ds.max())
            spread = 0.5 * (ds.max() - ds.min())
            scores[i] = max(abs(y_cp[i] - (g_cp[i] + centre)) / sigma_cp[i]
                            - spread / sigma_cp[i], 0.0)

    strata_cp = np.array([min(len(c), 4) for c in cells_cp], int)
    q_by_stratum = {}
    for st in (1, 2, 3, 4):
        m = strata_cp == st
        if m.sum() >= MIN_GROUP:
            q_by_stratum[st] = q_conformal(scores[m], level)
    q_global = q_conformal(np.abs(y_cp - g_cp) / sigma_cp, level)

    lo = np.empty(len(g_te), float)
    hi = np.empty(len(g_te), float)
    for i, cells in enumerate(cells_te):
        if not cells:
            q = q_global
            lo[i] = max(g_te[i] - q * sigma_te[i], 0.0)
            hi[i] = g_te[i] + q * sigma_te[i]
            continue
        ds = dvals(cells, G_te, i, g_te)
        q = q_by_stratum.get(min(len(cells), 4), q_global)
        if len(cells) == 1:
            lo[i] = max(g_te[i] + ds[0] - q * sigma_te[i], 0.0)
            hi[i] = g_te[i] + ds[0] + q * sigma_te[i]
        else:
            centre = 0.5 * (ds.min() + ds.max())
            spread = 0.5 * (ds.max() - ds.min())
            lo[i] = max(g_te[i] + centre - spread - q * sigma_te[i], 0.0)
            hi[i] = g_te[i] + centre + spread + q * sigma_te[i]
    strata_te = np.array([min(len(c), 4) for c in cells_te], int)
    return lo, hi, strata_cp, strata_te, q_by_stratum, q_global


def build_seed(seed: int) -> dict:
    base = c19.load_base(seed)
    stage = c19.load_stage(seed)
    art = c19.load_article_probs(seed)
    cpw = c19.load_cp_w050(seed)
    z = np.load(ARCHIVE["cascade"] / f"cascade_blend_predictions_seed{seed}.npz",
                allow_pickle=True)
    zs = np.load(ARCHIVE["cascade"] / f"cascade_sets_predictions_seed{seed}.npz",
                 allow_pickle=True)

    fit_idx, cp_idx = c19.split_cal(seed, base["cat_ca"], base["doc_id_ca"])
    y_fit = base["y_ca"][fit_idx].astype(float)
    y_cp = base["y_ca"][cp_idx].astype(float)
    y_te = base["y_te"].astype(float)

    np.testing.assert_array_equal(stage["doc_ca"], base["doc_id_ca"])
    np.testing.assert_array_equal(stage["doc_te"], base["doc_id_te"])
    np.testing.assert_array_equal(cpw["doc_id_te"], base["doc_id_te"])
    np.testing.assert_allclose(cpw["y_cp"], y_cp, atol=1e-12, rtol=0)
    np.testing.assert_allclose(cpw["y_fit"], y_fit, atol=1e-12, rtol=0)
    g_fit = cpw["g_fit"].astype(float)
    g_cp = cpw["g_cp"].astype(float)
    g_te = cpw["g_te"].astype(float)
    g_fit_a = z[f"g_fit__V3_charge_article__{seed}"].astype(float)
    g_cp_a = z[f"g_cp__V3_charge_article__{seed}"].astype(float)
    g_te_a = z[f"g_te__V3_charge_article__{seed}"].astype(float)
    g_fit_b = z[f"g_fit__V2_charge_K4__{seed}"].astype(float)
    g_cp_b = z[f"g_cp__V2_charge_K4__{seed}"].astype(float)
    g_te_b = z[f"g_te__V2_charge_K4__{seed}"].astype(float)

    cls1 = stage["cls1"]
    cls2 = stage["cls2"]
    art_classes = art["classes"]
    compat = c19.build_article_compat(seed, cls1, art_classes)
    lab = c19.load_labels()
    art_lab = c19.load_article_labels()

    true1_ca = c19.map_to_classes(
        np.array([str(lab.get(d, "tidak-diketahui")) for d in base["doc_id_ca"]]),
        cls1, "lain-lain")
    true1_te = c19.map_to_classes(
        np.array([str(lab.get(d, "tidak-diketahui")) for d in base["doc_id_te"]]),
        cls1, "lain-lain")
    true2_ca = c19.map_to_classes(
        np.array([str(art_lab.get(d, "lain-lain")) for d in base["doc_id_ca"]]),
        art_classes, "lain-lain")
    true2_te = c19.map_to_classes(
        np.array([str(art_lab.get(d, "lain-lain")) for d in base["doc_id_te"]]),
        art_classes, "lain-lain")
    # The stage-2 classifier uses its own class order, not K4_ORDER.
    cls2_list = list(stage["cls2"])
    truek_ca = np.array([cls2_list.index(c) for c in base["cat_ca"]], int)
    truek_te = np.array([cls2_list.index(c) for c in base["cat_te"]], int)

    pred1_ca = stage["P1_ca"].argmax(1)
    pred1_te = stage["P1_te"].argmax(1)
    pred2_ca = c19.filtered_article_top1(
        art["P_ca"], pred1_ca, cls1, art_classes, compat)
    pred2_te = c19.filtered_article_top1(
        art["P_te"], pred1_te, cls1, art_classes, compat)
    predk_ca = stage["P2_ca"].argmax(1)
    predk_te = stage["P2_te"].argmax(1)

    # C: article-conditional L3 calibration on the A point path.
    c_intervals = {}
    c_q = {}
    for level in LEVELS:
        lo, hi, qg, qby, nby = article_conditional_intervals(
            g_fit_a, y_fit, g_cp_a, y_cp, g_te_a,
            pred2_ca[cp_idx], pred2_te, level)
        c_intervals[level] = (lo, hi)
        c_q[level] = {"global": qg, "by_article": qby, "n_by_article": nby}

    qby_90 = c_q[LEVEL]["by_article"]
    c_groups_used = int(len(qby_90))
    c_fallback_share = float(np.mean([int(a) not in qby_90 for a in pred2_te]))

    # A/B intervals come from the verified 07 archive.
    a_intervals = {}
    b_intervals = {}
    for level in LEVELS:
        tag = int(level * 100)
        a_intervals[level] = (
            z[f"lo__V3_charge_article__MSCN__{tag}__{seed}"].astype(float),
            z[f"hi__V3_charge_article__MSCN__{tag}__{seed}"].astype(float),
        )
        b_intervals[level] = (
            z[f"lo__V2_charge_K4__MSCN__{tag}__{seed}"].astype(float),
            z[f"hi__V2_charge_K4__MSCN__{tag}__{seed}"].astype(float),
        )
    flat_intervals = {}
    for level in LEVELS:
        tag = int(level * 100)
        flat_intervals[level] = (
            z[f"lo__flat__MSCN__{tag}__{seed}"].astype(float),
            z[f"hi__flat__MSCN__{tag}__{seed}"].astype(float),
        )

    # Set path for A from the verified 08 archive.
    a_union = {}
    for level in LEVELS:
        tag = int(level * 100)
        a_union[level] = (
            zs[f"lo_union__{tag}__{seed}"].astype(float),
            zs[f"hi_union__{tag}__{seed}"].astype(float),
        )
    a_union[BONF_LEVEL] = (
        zs[f"lo_union_bonf__{seed}"].astype(float),
        zs[f"hi_union_bonf__{seed}"].astype(float),
    )
    l1_90 = zs[f"l1_set__{seed}"].astype(bool)
    l2a_90 = zs[f"l2_set__{seed}"].astype(bool)
    l1_bonf = zs[f"l1_set_bonf__{seed}"].astype(bool)
    l2a_bonf = zs[f"l2_set_bonf__{seed}"].astype(bool)

    # Offsets and cell statistics.
    offs_a = c19.estimate_offsets(
        y_fit, g_fit, pred1_ca[fit_idx], pred2_ca[fit_idx],
        len(cls1), len(art_classes))
    offs_b = c19.estimate_offsets(
        y_fit, g_fit, pred1_ca[fit_idx], predk_ca[fit_idx],
        len(cls1), len(cls2))
    c0a, c1a = fit_scale(g_fit_a, y_fit)
    c0b, c1b = fit_scale(g_fit_b, y_fit)

    def cell_stats(pred1, pred2):
        cells = list(zip(pred1[fit_idx].tolist(), pred2[fit_idx].tolist()))
        sizes = pd.Series(cells).value_counts()
        return {
            "n_cells": int(len(sizes)),
            "mean_cell_size": float(sizes.mean()),
            "median_cell_size": float(sizes.median()),
            "share_cells_lt_20": float((sizes < 20).mean()),
            "share_docs_in_cells_lt_20": float(
                (sizes[sizes < 20].sum()) / len(fit_idx)),
        }

    cell_a = cell_stats(pred1_ca, pred2_ca)
    cell_b = cell_stats(pred1_ca, predk_ca)

    # B set path: K4 L2 sets and union.
    allowed1 = np.ones((len(y_te), len(cls1)), bool)
    allowed1_ca = np.ones((len(base["doc_id_ca"]), len(cls1)), bool)
    allowed_a_ca = allowed_matrix(art["P_ca"], pred1_ca, cls1, art_classes, compat)
    allowed_a_te = allowed_matrix(art["P_te"], pred1_te, cls1, art_classes, compat)

    b_union = {}
    c_union = {}
    b_l2_90 = None
    for level in tuple(LEVELS) + (BONF_LEVEL,):
        s1_cp, q1 = lac_sets(stage["P1_ca"][cp_idx], true1_ca[cp_idx],
                             allowed1_ca[cp_idx], level)
        s1_te = apply_lac(stage["P1_te"], allowed1, q1)

        # B: K4 sets.
        s2b_cp, q2b = lac_sets(stage["P2_ca"][cp_idx], truek_ca[cp_idx],
                               np.ones((len(cp_idx), len(cls2)), bool), level)
        s2b_te = apply_lac(stage["P2_te"],
                           np.ones((len(y_te), len(cls2)), bool), q2b)
        G_cp_b = np.column_stack([
            g_cp + np.array([offs_b["d12"].get((int(a), int(b)), 0.0)
                             for a in pred1_ca[cp_idx]])
            for b in range(len(cls2))
        ])
        G_te_b = np.column_stack([
            g_te + np.array([offs_b["d12"].get((int(a), int(b)), 0.0)
                             for a in pred1_te])
            for b in range(len(cls2))
        ])
        g_cp_b = G_cp_b[np.arange(len(y_cp)), predk_ca[cp_idx]]
        q3b = q_conformal(np.abs(y_cp - g_cp_b), level)
        lo_cp, hi_cp = union_intervals(s2b_cp, G_cp_b, q3b)
        d_cp = np.maximum(np.maximum(lo_cp - y_cp, y_cp - hi_cp), 0.0)
        qadd_b = q_conformal(d_cp, level)
        lo_te, hi_te = union_intervals(s2b_te, G_te_b, q3b)
        b_union[level] = (np.clip(lo_te - qadd_b, 0.0, None), hi_te + qadd_b,
                          q3b, qadd_b, s1_te, s2b_te)
        if np.isclose(level, LEVEL):
            b_l2_90 = s2b_te

        # C: article sets, article-specific L3 quantiles.
        s2a_cp, q2a = lac_sets(art["P_ca"][cp_idx], true2_ca[cp_idx],
                               allowed_a_ca[cp_idx], level)
        s2a_te = apply_lac(art["P_te"], allowed_a_te, q2a)
        if np.isclose(level, LEVEL):
            np.testing.assert_array_equal(s1_te, l1_90)
            np.testing.assert_array_equal(s2a_te, l2a_90)
        if np.isclose(level, BONF_LEVEL):
            np.testing.assert_array_equal(s1_te, l1_bonf)
            np.testing.assert_array_equal(s2a_te, l2a_bonf)
        G_cp_a = np.column_stack([
            g_cp + np.array([offs_a["d12"].get((int(a), int(b)), 0.0)
                             for a in pred1_ca[cp_idx]])
            for b in range(len(art_classes))
        ])
        G_te_a = np.column_stack([
            g_te + np.array([offs_a["d12"].get((int(a), int(b)), 0.0)
                             for a in pred1_te])
            for b in range(len(art_classes))
        ])
        g_cp_a = G_cp_a[np.arange(len(y_cp)), pred2_ca[cp_idx]]
        c0, c1 = fit_scale(g_fit_a, y_fit)
        s_cp = scale(g_cp_a, c0, c1)
        s_te = scale(g_te_a, c0, c1)
        scores = np.abs(y_cp - g_cp_a) / s_cp
        qg = q_conformal(scores, level)
        qby = {}
        for a in np.unique(pred2_ca[cp_idx]):
            m = pred2_ca[cp_idx] == a
            if m.sum() >= MIN_GROUP:
                qby[int(a)] = q_conformal(scores[m], level)
        qvec = np.array([qby.get(a, qg) for a in range(len(art_classes))], float)
        S_cp_a = scale(G_cp_a, c0, c1)
        S_te_a = scale(G_te_a, c0, c1)
        lo_cp = np.empty(len(y_cp), float)
        hi_cp = np.empty(len(y_cp), float)
        for i in range(len(y_cp)):
            arts = np.where(s2a_cp[i])[0]
            if len(arts) == 0:
                arts = np.array([pred2_ca[cp_idx][i]])
            vals_lo = [G_cp_a[i, a] - qvec[a] * S_cp_a[i, a] for a in arts]
            vals_hi = [G_cp_a[i, a] + qvec[a] * S_cp_a[i, a] for a in arts]
            lo_cp[i] = max(min(vals_lo), 0.0)
            hi_cp[i] = max(vals_hi)
        d_cp = np.maximum(np.maximum(lo_cp - y_cp, y_cp - hi_cp), 0.0)
        qadd_c = q_conformal(d_cp, level)
        lo_te = np.empty(len(y_te), float)
        hi_te = np.empty(len(y_te), float)
        for i in range(len(y_te)):
            arts = np.where(s2a_te[i])[0]
            if len(arts) == 0:
                arts = np.array([pred2_te[i]])
            vals_lo = [G_te_a[i, a] - qvec[a] * S_te_a[i, a] for a in arts]
            vals_hi = [G_te_a[i, a] + qvec[a] * S_te_a[i, a] for a in arts]
            lo_te[i] = max(min(vals_lo) - qadd_c, 0.0)
            hi_te[i] = max(vals_hi) + qadd_c
        c_union[level] = (lo_te, hi_te, qg, qadd_c, s1_te, s2a_te)

    # Fastpath on cal_fit L1/L2 sets, L3 calibration on cal_cp.
    fp_a = {}
    fp_b = {}
    for level in LEVELS:
        s1f_cp, q1f = lac_sets(stage["P1_ca"][fit_idx], true1_ca[fit_idx],
                               allowed1_ca[fit_idx], level)
        s1f_te = apply_lac(stage["P1_te"], allowed1, q1f)
        # Reuse the cal_fit sets directly for cal_cp by applying q1f.
        s1c_cp = apply_lac(stage["P1_ca"][cp_idx], allowed1_ca[cp_idx], q1f)

        s2af_cp, q2af = lac_sets(art["P_ca"][fit_idx], true2_ca[fit_idx],
                                 allowed_a_ca[fit_idx], level)
        s2ac_cp = apply_lac(art["P_ca"][cp_idx], allowed_a_ca[cp_idx], q2af)
        s2af_te = apply_lac(art["P_te"], allowed_a_te, q2af)
        G_cp_a = np.column_stack([
            g_cp + np.array([offs_a["d12"].get((int(a), int(b)), 0.0)
                             for a in pred1_ca[cp_idx]])
            for b in range(len(art_classes))
        ])
        G_te_a = np.column_stack([
            g_te + np.array([offs_a["d12"].get((int(a), int(b)), 0.0)
                             for a in pred1_te])
            for b in range(len(art_classes))
        ])
        lo, hi, strata_cp, strata_te, qs, qg = fastpath_intervals(
            s1c_cp, s2ac_cp, s1f_te, s2af_te,
            g_cp_a, y_cp, g_te_a, G_cp_a, G_te_a,
            scale(g_cp_a, c0a, c1a), scale(g_te_a, c0a, c1a), level)
        fp_a[level] = (lo, hi, strata_cp, strata_te, qs, qg,
                       s1f_te, s2af_te)

        s2bf_cp, q2bf = lac_sets(stage["P2_ca"][fit_idx], truek_ca[fit_idx],
                                 np.ones((len(fit_idx), len(cls2)), bool), level)
        s2bc_cp = apply_lac(stage["P2_ca"][cp_idx],
                            np.ones((len(cp_idx), len(cls2)), bool), q2bf)
        s2bf_te = apply_lac(stage["P2_te"],
                            np.ones((len(y_te), len(cls2)), bool), q2bf)
        G_cp_b = np.column_stack([
            g_cp + np.array([offs_b["d12"].get((int(a), int(b)), 0.0)
                             for a in pred1_ca[cp_idx]])
            for b in range(len(cls2))
        ])
        G_te_b = np.column_stack([
            g_te + np.array([offs_b["d12"].get((int(a), int(b)), 0.0)
                             for a in pred1_te])
            for b in range(len(cls2))
        ])
        lo, hi, strata_cp, strata_te, qs, qg = fastpath_intervals(
            s1c_cp, s2bc_cp, s1f_te, s2bf_te,
            g_cp_b, y_cp, g_te_b, G_cp_b, G_te_b,
            scale(g_cp_b, c0b, c1b), scale(g_te_b, c0b, c1b), level)
        fp_b[level] = (lo, hi, strata_cp, strata_te, qs, qg,
                       s1f_te, s2bf_te)

    return {
        "seed": seed,
        "base": base, "stage": stage, "art": art, "cpw": cpw,
        "fit_idx": fit_idx, "cp_idx": cp_idx,
        "y_fit": y_fit, "y_cp": y_cp, "y_te": y_te,
        "g_fit": g_fit, "g_cp": g_cp, "g_te": g_te,
        "g_fit_a": g_fit_a, "g_cp_a": g_cp_a, "g_te_a": g_te_a,
        "g_fit_b": g_fit_b, "g_cp_b": g_cp_b, "g_te_b": g_te_b,
        "true1_ca": true1_ca, "true1_te": true1_te,
        "true2_ca": true2_ca, "true2_te": true2_te,
        "truek_ca": truek_ca, "truek_te": truek_te,
        "pred1_ca": pred1_ca, "pred1_te": pred1_te,
        "pred2_ca": pred2_ca, "pred2_te": pred2_te,
        "predk_ca": predk_ca, "predk_te": predk_te,
        "c_intervals": c_intervals, "c_q": c_q,
        "c_groups_used": c_groups_used, "c_fallback_share": c_fallback_share,
        "a_intervals": a_intervals, "b_intervals": b_intervals,
        "flat_intervals": flat_intervals,
        "a_union": a_union, "b_union": b_union, "c_union": c_union,
        "fp_a": fp_a, "fp_b": fp_b,
        "l1_90": l1_90, "l2a_90": l2a_90, "l2b_90": b_l2_90,
        "l1_bonf": l1_bonf, "l2a_bonf": l2a_bonf,
        "cell_a": cell_a, "cell_b": cell_b, "allowed_a_te": allowed_a_te,
    }


def verify_interval_archive(seed, modes):
    """Verify every ordinary endpoint recomputed in this stage."""
    names = {"C_top1_AC": "C", "B_union_SC": "Bunion", "C_union_AC": "Cunion",
             "A_fastpath": "Afast", "B_fastpath": "Bfast"}
    with np.load(ARCHIVE["cascade"] / f"cascade_compare_predictions_seed{seed}.npz") as archived:
        for mode, key in names.items():
            for level in LEVELS:
                tag = int(level * 100)
                expected = [archived[f"{side}_{key}__{tag}__{seed}"] for side in ("lo", "hi")]
                np.testing.assert_allclose(modes[mode][0][level], expected, rtol=0, atol=1e-9,
                                           err_msg=f"Seed {seed}, {mode}, level {level}.")


def main():
    started = time.time()
    rows = []
    point_rows = []
    stage_rows = []
    boot_rows = []
    example_rows, disagreement_rows, mask_rows = [], [], []

    for seed in SEEDS:
        log("building seed", seed)
        d = build_seed(seed)
        y = d["y_te"]
        n = len(y)

        raw_prediction = d["art"]["P_te"].argmax(axis=1)
        raw_right = raw_prediction == d["true2_te"]
        article_right = d["pred2_te"] == d["true2_te"]
        k4_right = d["predk_te"] == d["truek_te"]
        mask_rows.append({
            "seed": seed, "n": n,
            "changed_top_article": int((raw_prediction != d["pred2_te"]).sum()),
            "recorded_article_excluded": int((~d["allowed_a_te"][np.arange(n), d["true2_te"]]).sum()),
            "rescued_top_article": int((~raw_right & article_right).sum()),
            "lost_top_article": int((raw_right & ~article_right).sum()),
            "unmasked_article_accuracy": raw_right.mean(),
            "masked_article_accuracy": article_right.mean(),
        })
        disagreement_rows.append({"seed": seed, "n": n,
                                  "A_wrong_B_right": int((~article_right & k4_right).sum()),
                                  "A_right_B_wrong": int((article_right & ~k4_right).sum())})

        # Point metrics.
        for name, g in (("flat", d["g_te"]),
                        ("A_article", d["g_te_a"]),
                        ("B_punishment", d["g_te_b"]),
                        ("C_article_conditional", d["g_te_a"])):
            pm = point_metrics(y, g)
            point_rows.append({"seed": seed, "variant": name, **pm})

        # Stage metrics and set sizes at 90.
        l1_hit = d["l1_90"][np.arange(n), d["true1_te"]]
        l2a_hit = d["l2a_90"][np.arange(n), d["true2_te"]]
        l2b_hit = d["l2b_90"][np.arange(n), d["truek_te"]]
        stage_rows.append({
            "seed": seed,
            "l1_top1_acc": float((d["pred1_te"] == d["true1_te"]).mean()),
            "article_top1_acc": float((d["pred2_te"] == d["true2_te"]).mean()),
            "k4_top1_acc": float((d["predk_te"] == d["truek_te"]).mean()),
            "k4_point_acc": float((c19.cat_from_pred(d["g_te_b"]) ==
                                   d["base"]["cat_te"]).mean()),
            "l1_cov_90": float(l1_hit.mean()),
            "article_cov_90": float(l2a_hit.mean()),
            "k4_cov_90": float(l2b_hit.mean()),
            "l1_size_90": float(d["l1_90"].sum(1).mean()),
            "article_size_90": float(d["l2a_90"].sum(1).mean()),
            "k4_size_90": float(d["l2b_90"].sum(1).mean()),
            "article_cells": d["cell_a"]["n_cells"],
            "article_mean_cell_size": d["cell_a"]["mean_cell_size"],
            "article_share_cells_lt_20": d["cell_a"]["share_cells_lt_20"],
            "article_share_docs_in_cells_lt_20": d["cell_a"]["share_docs_in_cells_lt_20"],
            "k4_cells": d["cell_b"]["n_cells"],
            "k4_mean_cell_size": d["cell_b"]["mean_cell_size"],
            "k4_share_cells_lt_20": d["cell_b"]["share_cells_lt_20"],
            "k4_share_docs_in_cells_lt_20": d["cell_b"]["share_docs_in_cells_lt_20"],
            "c_groups_used": d["c_groups_used"],
            "c_fallback_share": d["c_fallback_share"],
        })

        # Interval modes.
        modes = {
            "flat_MSCN": (d["flat_intervals"], d["g_te"], "flat"),
            "A_top1_MSCN": (d["a_intervals"], d["g_te_a"], "article"),
            "B_top1_MSCN": (d["b_intervals"], d["g_te_b"], "k4"),
            "C_top1_AC": (d["c_intervals"], d["g_te_a"], "article"),
            "A_union_SC": ({lv: d["a_union"][lv][:2] for lv in d["a_union"]},
                           d["g_te_a"], "article_union"),
            "B_union_SC": ({lv: d["b_union"][lv][:2] for lv in d["b_union"]},
                           d["g_te_b"], "k4_union"),
            "C_union_AC": ({lv: d["c_union"][lv][:2] for lv in d["c_union"]},
                           d["g_te_a"], "article_union"),
            "A_fastpath": ({lv: d["fp_a"][lv][:2] for lv in d["fp_a"]},
                           d["g_te_a"], "fast_article"),
            "B_fastpath": ({lv: d["fp_b"][lv][:2] for lv in d["fp_b"]},
                           d["g_te_b"], "fast_k4"),
        }
        verify_interval_archive(seed, modes)
        for mode, (intervals, median, kind) in modes.items():
            wis_levels = {lv: intervals[lv] for lv in LEVELS if lv in intervals}
            wis = float(np.mean(wis_doc(y, median, wis_levels)))
            for level, (lo, hi) in intervals.items():
                im = interval_metrics(y, lo, hi, level)
                hit = (y >= lo) & (y <= hi)
                if kind == "flat":
                    joint = hit
                    l1_cov = l2_cov = np.nan
                else:
                    l2_true = d["truek_te"] if "k4" in kind else d["true2_te"]
                    if kind in ("article", "k4"):
                        l1_ok = d["pred1_te"] == d["true1_te"]
                        l2_ok = d["predk_te" if kind == "k4" else "pred2_te"] == l2_true
                    else:
                        # A and C use the same masked article sets. Their length endpoints differ.
                        sets = {"article_union": ("c_union", 4), "k4_union": ("b_union", 4),
                                "fast_article": ("fp_a", 6), "fast_k4": ("fp_b", 6)}
                        series, i = sets[kind]
                        s1, s2 = d[series][level][i:i+2]
                        l1_ok = s1[np.arange(n), d["true1_te"]]
                        l2_ok = s2[np.arange(n), l2_true]
                    joint = hit & l1_ok & l2_ok
                    l1_cov, l2_cov = l1_ok.mean(), l2_ok.mean()
                rows.append({
                    "seed": seed, "mode": mode, "level": level, **im,
                    "wis": wis,
                    "l1_coverage": l1_cov,
                    "l2_coverage": l2_cov,
                    "joint_coverage": float(joint.mean()),
                })

        # Per-document bootstrap inputs at 90.
        def per_doc(mode, level=LEVEL):
            intervals = modes[mode][0]
            lo, hi = intervals[level]
            hit = ((y >= lo) & (y <= hi)).astype(float)
            width = (hi - lo).astype(float)
            median = modes[mode][1]
            wis_levels = {lv: intervals[lv] for lv in LEVELS if lv in intervals}
            wis = wis_doc(y, median, wis_levels).astype(float)
            return hit, width, wis

        cache = {m: per_doc(m) for m in modes}
        comparisons = [
            ("A - B", "A_top1_MSCN", "B_top1_MSCN"),
            ("C - A", "C_top1_AC", "A_top1_MSCN"),
            ("C - B", "C_top1_AC", "B_top1_MSCN"),
            ("A - flat", "A_top1_MSCN", "flat_MSCN"),
            ("B - flat", "B_top1_MSCN", "flat_MSCN"),
            ("C - flat", "C_top1_AC", "flat_MSCN"),
            ("B_union - A_union", "B_union_SC", "A_union_SC"),
            ("C_union - A_union", "C_union_AC", "A_union_SC"),
            ("A_fastpath - A_top1", "A_fastpath", "A_top1_MSCN"),
            ("A_fastpath - A_union", "A_fastpath", "A_union_SC"),
            ("B_fastpath - B_top1", "B_fastpath", "B_top1_MSCN"),
            ("B_fastpath - B_union", "B_fastpath", "B_union_SC"),
        ]
        for label, ma, mb in comparisons:
            ah, aw, awis = cache[ma]
            bh, bw, bwis = cache[mb]
            # Point error is only meaningful for point-path comparisons.
            if label in ("A - B", "C - A", "C - B", "A - flat", "B - flat", "C - flat"):
                aerr = np.abs(y - (d["g_te_a"] if ma.startswith(("A", "C")) else d["g_te_b"] if ma.startswith("B") else d["g_te"]))
                berr = np.abs(y - (d["g_te_b"] if mb.startswith("B") else d["g_te_a"] if mb.startswith(("A", "C")) else d["g_te"]))
                boot_rows.append({"seed": seed, "comparison": label, "metric": "MAE",
                                  **bootstrap_diff(aerr, berr, N_BOOT, BOOT_SEED + seed)})
            for metric, a, b in (("coverage_90", ah, bh),
                                 ("width_90", aw, bw),
                                 ("WIS", awis, bwis)):
                boot_rows.append({"seed": seed, "comparison": label, "metric": metric,
                                  **bootstrap_diff(a, b, N_BOOT, BOOT_SEED + seed)})

        # Concrete examples from seed 42.
        if seed == 42:
            wrong_a_right_b = np.where((d["pred2_te"] != d["true2_te"]) &
                                       (d["predk_te"] == d["truek_te"]))[0]
            wrong_b_right_a = np.where((d["pred2_te"] == d["true2_te"]) &
                                       (d["predk_te"] != d["truek_te"]))[0]
            for tag, idx in (("A wrong / B right", wrong_a_right_b[:6]),
                             ("A right / B wrong", wrong_b_right_a[:6])):
                for i in idx:
                    example_rows.append({
                        "seed": seed,
                        "case": tag,
                        "case_number": len(example_rows) + 1,
                        "true_article": str(d["art"]["classes"][d["true2_te"][i]]),
                        "pred_article": str(d["art"]["classes"][d["pred2_te"][i]]),
                        "true_k4": str(d["base"]["cat_te"][i]),
                        "pred_k4": str(d["stage"]["cls2"][d["predk_te"][i]]),
                        "y": float(y[i]),
                        "flat_pred": float(d["g_te"][i]),
                        "A_pred": float(d["g_te_a"][i]),
                        "B_pred": float(d["g_te_b"][i]),
                        "A_width_90": float(d["a_intervals"][LEVEL][1][i] -
                                            d["a_intervals"][LEVEL][0][i]),
                        "B_width_90": float(d["b_intervals"][LEVEL][1][i] -
                                            d["b_intervals"][LEVEL][0][i]),
                        "C_width_90": float(d["c_intervals"][LEVEL][1][i] -
                                            d["c_intervals"][LEVEL][0][i]),
                    })

    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR / "cascade_compare_by_seed.csv", index=False)
    summary = (df.groupby(["mode", "level"], sort=False)
               .agg(coverage=("coverage", "mean"),
                    coverage_sd=("coverage", "std"),
                    width=("width", "mean"),
                    width_sd=("width", "std"),
                    median_width=("median_width", "mean"),
                    wis=("wis", "mean"),
                    wis_sd=("wis", "std"),
                    l1_coverage=("l1_coverage", "mean"),
                    l2_coverage=("l2_coverage", "mean"),
                    joint_coverage=("joint_coverage", "mean"),
                    joint_coverage_sd=("joint_coverage", "std"))
               .reset_index())
    summary.to_csv(DATA_DIR / "cascade_compare_summary.csv", index=False)

    point = pd.DataFrame(point_rows)
    point.to_csv(DATA_DIR / "cascade_compare_point_by_seed.csv", index=False)
    point_summary = (point.groupby("variant", sort=False)
                     .agg(mae=("mae", "mean"), mae_sd=("mae", "std"),
                          rmse=("rmse", "mean"), r2=("r2", "mean"))
                     .reset_index())
    point_summary.to_csv(DATA_DIR / "cascade_compare_point_summary.csv", index=False)

    stage = pd.DataFrame(stage_rows)
    stage.to_csv(DATA_DIR / "cascade_compare_stage.csv", index=False)
    stage_summary = stage.drop(columns=["seed"]).mean().to_frame("mean").T
    stage_summary.to_csv(DATA_DIR / "cascade_compare_stage_summary.csv", index=False)

    boot = pd.DataFrame(boot_rows)
    boot.to_csv(DATA_DIR / "cascade_compare_bootstrap_by_seed.csv", index=False)
    boot_summary = (boot.groupby(["comparison", "metric"], sort=False)
                    .agg(mean_diff=("mean_diff", "mean"),
                         ci_lo=("ci_lo", "mean"),
                         ci_hi=("ci_hi", "mean"),
                         seeds_p_below_05=("p_value", lambda s: float((s < 0.05).mean())),
                         min_p=("p_value", "min"),
                         max_p=("p_value", "max"))
                    .reset_index())
    boot_summary.to_csv(DATA_DIR / "cascade_compare_bootstrap_summary.csv", index=False)

    ex = pd.DataFrame(example_rows)
    ex.to_csv(DATA_DIR / "cascade_compare_examples.csv", index=False)
    pd.DataFrame(mask_rows).to_csv(DATA_DIR / "article_mask_diagnostic.csv", index=False)
    pd.DataFrame(disagreement_rows).to_csv(DATA_DIR / "cascade_disagreements.csv", index=False)
    log(f"Scored frozen cascade outputs in {time.time() - started:.2f} seconds.")


if __name__ == "__main__":
    main()
