"""Shared configuration and metrics adapted from experiments/common.py."""
from __future__ import annotations

from pathlib import Path
from statistics import NormalDist
import os
import tomllib

import numpy as np
import pandas as pd


ROOT = Path(os.environ["THESIS_ARCHIVE"])
OUT = Path(os.environ["THESIS_RESULTS"])
with open(os.environ["THESIS_CONFIG"], "rb") as stream:
    CONFIG = tomllib.load(stream)
ARCHIVE = {name: ROOT / value for name, value in CONFIG["archive"].items()}
DATA_DIR = OUT / "data"
FIG_DIR = OUT / "visualization"
TABLE_DIR = OUT / "thesis" / "tables"
for directory in (DATA_DIR, FIG_DIR, TABLE_DIR):
    directory.mkdir(parents=True, exist_ok=True)

PRIMARY_CP = ARCHIVE["reference_intervals"]
PRIMARY_METRICS = ARCHIVE["reference_metrics"]
MATRIX_METRICS = DATA_DIR / "rq2_replayed_panel.csv"
CONSOLIDATED = ARCHIVE["budget_summary"]
SEEDS = tuple(CONFIG["analysis"]["seeds"])
LEVELS = tuple(CONFIG["analysis"]["levels"])
MODEL_LABELS = {
    "cnn_bag": "PM-CNNBAG", "cnn_small": "PM-CNNSMALL", "lgbm": "PM-LGBM",
    "ens_3way": "PM-ENS3", "ridge_stack": "PM-RIDGE", "ens_bucket": "PM-ENSBUCKET",
}
LEVEL_LABELS = {0.50: "50", 0.80: "80", 0.85: "85", 0.90: "90", 0.95: "95", 0.99: "99"}
METHODS = ("SC", "NSC", "MSC", "MSCN", "CQR", "CQR-M")
METHOD_LABELS = {
    "SC": "CP-SC",
    "NSC": "CP-NSC",
    "MSC": "CP-MSC",
    "MSCN": "CP-MSCN",
    "CQR": "CP-CQR",
    "CQR-M": "CP-CQRM",
    "Gauss": "BL-GAUSS",
    "MAE-band": "BL-MAE",
    "Oracle": "BL-ORACLE",
    "MSC-true": "BL-MSC-TRUE",
}
CATS = np.array(["sangat_ringan", "ringan", "sedang", "berat"])
GROUP_LABELS = {
    "sangat_ringan": "very light",
    "ringan": "light",
    "sedang": "moderate",
    "berat": "heavy",
}
# Recorded-length K4 thresholds in years, 1 year = 360 days.
EDGES = np.array([480.0, 1080.0, 1800.0]) / 360.0
N_BOOT = CONFIG["analysis"]["bootstrap_replicates"]
BOOT_SEED = CONFIG["analysis"]["bootstrap_seed"]


def cat_from_pred(p) -> np.ndarray:
    """K4 group implied by a point prediction (label-free, deployable)."""
    return CATS[np.digitize(np.asarray(p, dtype=float), EDGES)]


def load_primary() -> dict[int, dict]:
    """Load the selected point model and its six CP variants."""
    z = np.load(PRIMARY_CP, allow_pickle=True)
    out: dict[int, dict] = {}
    for seed in SEEDS:
        item = {
            "seed": seed,
            "g_fit": z[f"g_fit__{seed}"].astype(float),
            "y_fit": z[f"y_fit__{seed}"].astype(float),
            "g_cp": z[f"g_cp__{seed}"].astype(float),
            "y_cp": z[f"y_cp__{seed}"].astype(float),
            "cat_cp": z[f"cat_cp__{seed}"].astype(str),
            "g_te": z[f"g_te__{seed}"].astype(float),
            "y_te": z[f"y_te__{seed}"].astype(float),
            "cat_te": z[f"cat_te__{seed}"].astype(str),
            "doc_id": z[f"doc_id_te__{seed}"].astype(str),
            "lo": {},
            "hi": {},
        }
        for method in METHODS:
            for level in LEVELS:
                item["lo"][(method, level)] = z[f"lo__{method}__{level}__{seed}"].astype(float)
                item["hi"][(method, level)] = z[f"hi__{method}__{level}__{seed}"].astype(float)
        out[seed] = item
    return out


def interval_score(y, lo, hi, level: float) -> np.ndarray:
    alpha = 1.0 - level
    return (
        (hi - lo)
        + (2.0 / alpha) * np.maximum(lo - y, 0.0)
        + (2.0 / alpha) * np.maximum(y - hi, 0.0)
    )


def wis_doc(y, median, intervals: dict[float, tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Weighted interval score in the Bracher et al. (2021) form used by the project."""
    y = np.asarray(y, float)
    median = np.asarray(median, float)
    acc = 0.5 * np.abs(y - median)
    for level, (lo, hi) in intervals.items():
        alpha = 1.0 - level
        acc = acc + (alpha / 2.0) * interval_score(y, lo, hi, level)
    return acc / (len(intervals) + 0.5)


def coverage(y, lo, hi) -> float:
    return float(np.mean((y >= lo) & (y <= hi)))


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(centre - half), float(centre + half)


def r2_score(y, g) -> float:
    y = np.asarray(y, float)
    g = np.asarray(g, float)
    return float(1.0 - np.sum((y - g) ** 2) / np.sum((y - np.mean(y)) ** 2))


def point_metrics(y, g) -> dict:
    y = np.asarray(y, float)
    g = np.asarray(g, float)
    err = y - g
    ae = np.abs(err)
    q = np.quantile(ae, [0.5, 0.75, 0.90, 0.95, 0.99])
    return {
        "n": int(len(y)),
        "mae": float(ae.mean()),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "r2": r2_score(y, g),
        "bias_pred_minus_true": float((g - y).mean()),
        "spearman": float(pd.Series(g).corr(pd.Series(y), method="spearman")),
        "ae_p50": float(q[0]),
        "ae_p75": float(q[1]),
        "ae_p90": float(q[2]),
        "ae_p95": float(q[3]),
        "ae_p99": float(q[4]),
        "err_p05": float(np.quantile(err, 0.05)),
        "err_p95": float(np.quantile(err, 0.95)),
        "share_ae_gt_mae": float((ae > ae.mean()).mean()),
        "share_ae_gt_2mae": float((ae > 2 * ae.mean()).mean()),
        "share_ae_gt_3mae": float((ae > 3 * ae.mean()).mean()),
        "share_ae_gt_rmse": float((ae > np.sqrt(np.mean(err ** 2))).mean()),
    }


def naive_gauss(g_cp, y_cp, g_eval, level: float):
    resid = np.asarray(y_cp, float) - np.asarray(g_cp, float)
    sigma = float(np.sqrt(np.mean(resid ** 2)))
    z = NormalDist().inv_cdf(0.5 + level / 2.0)
    g_eval = np.asarray(g_eval, float)
    return np.clip(g_eval - z * sigma, 0.0, None), g_eval + z * sigma


def naive_mae_band(g_cp, y_cp, g_eval):
    mae = float(np.mean(np.abs(np.asarray(y_cp, float) - np.asarray(g_cp, float))))
    g_eval = np.asarray(g_eval, float)
    return np.clip(g_eval - mae, 0.0, None), g_eval + mae


def oracle_band(y_eval, g_eval, level: float):
    resid = np.abs(np.asarray(y_eval, float) - np.asarray(g_eval, float))
    n = len(resid)
    k = min(max(int(np.ceil((n + 1) * level)), 1), n)
    q = float(np.sort(resid)[k - 1])
    g_eval = np.asarray(g_eval, float)
    return np.clip(g_eval - q, 0.0, None), g_eval + q


def bootstrap_diff(a, b, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """Paired document-level bootstrap of mean(a - b)."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    d = a - b
    rng = np.random.default_rng(seed)
    n = len(d)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    # Two-sided percentile p-value, matching the convention of the source reports.
    p = 2.0 * min((means <= 0).mean(), (means >= 0).mean())
    return {
        "mean_diff": float(d.mean()),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "p_value": float(min(1.0, p)),
        "n_docs": int(n),
    }


def save_csv(df: pd.DataFrame, name: str) -> Path:
    path = DATA_DIR / name
    df.to_csv(path, index=False)
    return path
