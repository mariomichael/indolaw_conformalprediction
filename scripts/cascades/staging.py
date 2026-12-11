"""Match the existing classifier and calibration archives to their splits.

Adapted from the 19 November archive helpers. The point and classification
models have already been evaluated and their outputs are read from disk.
"""
from functools import lru_cache
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from common import ARCHIVE, cat_from_pred, load_primary

SHRINK = 20.0
MIN_CELL = 20


@lru_cache(maxsize=1)
def primary():
    return load_primary()


def load_cp_w050(seed):
    data = primary()[seed]
    return {**data, "doc_id_te": data["doc_id"]}


def load_split(seed: int) -> pd.DataFrame:
    sp = pd.read_csv(ARCHIVE["outer_splits"] / f"split_seed{seed}.csv")
    if sp["doc_id"].duplicated().any():
        raise ValueError(f"duplicated doc_id in split {seed}")
    return sp


def load_labels() -> pd.Series:
    """Charge-family label, with rare classes grouped into ``lain-lain``."""
    lab = pd.read_csv(ARCHIVE["charge_labels"], usecols=["doc_id", "sub"])
    lab["sub"] = lab["sub"].fillna("tidak-diketahui").astype(str)
    vc = lab["sub"].value_counts()
    keep = set(vc[vc >= 200].index)
    lab["cls"] = np.where(lab["sub"].isin(keep), lab["sub"], "lain-lain")
    return lab.set_index("doc_id")["cls"]


def load_article_labels() -> pd.Series:
    art = pd.read_csv(ARCHIVE["article_labels"], usecols=["doc_id", "primary_label"])
    art["primary_label"] = art["primary_label"].fillna("lain-lain").astype(str)
    return art.set_index("doc_id")["primary_label"]


def load_base(seed: int) -> dict:
    """Frozen labels, categories and document ids for cal/test."""
    z = np.load(ARCHIVE["outer_labels"] / f"seed{seed}" / "labels.npz", allow_pickle=True)
    return {
        "y_ca": z["y_ca"].astype(float),
        "y_te": z["y_te"].astype(float),
        "cat_ca": z["cat_ca"].astype(str),
        "cat_te": z["cat_te"].astype(str),
        "doc_id_ca": z["doc_id_ca"].astype(str),
        "doc_id_te": z["doc_id_te"].astype(str),
    }


def load_stage(seed: int) -> dict:
    """Train-only charge and K4 probabilities from Phase 1."""
    z = np.load(ARCHIVE["stage_probabilities"] / f"stage_probs_seed{seed}.npz", allow_pickle=True)
    return {
        "P1_ca": z["P1_ca"].astype(float),
        "P1_te": z["P1_te"].astype(float),
        "cls1": np.array([str(c) for c in z["cls1"]]),
        "P2_ca": z["P2_ca"].astype(float),
        "P2_te": z["P2_te"].astype(float),
        "cls2": np.array([str(c) for c in z["cls2"]]),
        "doc_ca": z["doc_ca"].astype(str),
        "doc_te": z["doc_te"].astype(str),
        "cat_ca": z["cat_ca"].astype(str),
        "cat_te": z["cat_te"].astype(str),
    }


def load_article_probs(seed: int) -> dict:
    """Train-only article probabilities from 4 November."""
    z = np.load(ARCHIVE["article_probabilities"] / f"s2_lr_s{seed}.npz", allow_pickle=True)
    return {
        "P_ca": z["P_ca"].astype(float),
        "P_te": z["P_te"].astype(float),
        "classes": np.array([str(c) for c in z["classes"]]),
    }


def split_cal(seed: int, cat_ca, doc_ca):
    """Nested 50/50 calibration split, stratified by true K4."""
    idx = np.arange(len(cat_ca))
    fit_idx, cp_idx = train_test_split(
        idx, test_size=0.5, random_state=seed, stratify=cat_ca)
    return np.sort(fit_idx), np.sort(cp_idx)


def estimate_offsets(y, p, c1, c2, n1, n2, shrink: float = SHRINK,
                     min_cell: int = MIN_CELL) -> dict:
    """Hierarchical residual offsets: global -> stage1 -> stage2 -> cell."""
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    c1 = np.asarray(c1, int)
    c2 = np.asarray(c2, int)
    r = y - p
    g = float(r.mean())
    d1, n1c = {}, {}
    for a in range(n1):
        m = c1 == a
        n1c[a] = int(m.sum())
        d1[a] = float(r[m].mean() * n1c[a] / (n1c[a] + shrink)) if n1c[a] else 0.0
    d2, n2c = {}, {}
    for b in range(n2):
        m = c2 == b
        n2c[b] = int(m.sum())
        d2[b] = float(r[m].mean() * n2c[b] / (n2c[b] + shrink)) if n2c[b] else 0.0
    d12, n12 = {}, {}
    for a in range(n1):
        for b in range(n2):
            m = (c1 == a) & (c2 == b)
            n = int(m.sum())
            n12[(a, b)] = n
            if n >= min_cell:
                d12[(a, b)] = float(r[m].mean() * n / (n + shrink))
            else:
                d12[(a, b)] = d1[a] + d2[b] - g
    return {"global": g, "d1": d1, "d2": d2, "d12": d12,
            "n1": n1c, "n2": n2c, "n12": n12}


def build_article_compat(seed: int, charge_classes, article_classes) -> dict:
    """Map each charge family to articles seen with it in the training split."""
    sp = load_split(seed)
    train_ids = sp.loc[sp.part == "train", "doc_id"].astype(str).tolist()
    lab = load_labels()
    art = load_article_labels()
    allowed = {str(c): set() for c in charge_classes}
    article_set = set(map(str, article_classes))
    for d in train_ids:
        c = str(lab.get(d, "tidak-diketahui"))
        a = str(art.get(d, "lain-lain"))
        if c not in allowed:
            c = "lain-lain"
        if a not in article_set:
            a = "lain-lain"
        allowed[c].add(a)
    return allowed


def filtered_article_top1(P2, pred_charge_idx, charge_classes, article_classes,
                          compat: dict) -> np.ndarray:
    """Top-1 article after restricting to articles compatible with charge."""
    P2 = np.asarray(P2, float)
    out = np.empty(len(P2), int)
    article_classes = list(map(str, article_classes))
    for i, ci in enumerate(np.asarray(pred_charge_idx, int)):
        c = str(charge_classes[ci])
        allowed = compat.get(c, set())
        if allowed:
            mask = np.array([a in allowed for a in article_classes], bool)
            if mask.any():
                scores = np.where(mask, P2[i], -np.inf)
                out[i] = int(scores.argmax())
                continue
        out[i] = int(P2[i].argmax())
    return out


def map_to_classes(values, classes, fallback: str = "lain-lain") -> np.ndarray:
    idx = {str(c): i for i, c in enumerate(classes)}
    fb = idx.get(str(fallback), 0)
    return np.array([idx.get(str(v), fb) for v in values], int)
