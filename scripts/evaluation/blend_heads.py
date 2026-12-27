"""PM-BLEND adjustment heads from the archived 16 November experiment."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import ARCHIVE, CATS

BASE_FEATURES = ["p", "p2", "logp", "cnn", "sc", "lgbm", "cnn_std", "sc_std"]
META_NUM = ["stat_min", "stat_max", "stat_max_all", "n_articles",
            "stat_missing"]


def load_cached(seed: int) -> dict:
    d = ARCHIVE["outer_labels"] / f"seed{seed}"
    z = np.load(d / "labels.npz", allow_pickle=True)
    out = {
        "seed": seed,
        "y_ca": z["y_ca"].astype(float),
        "y_te": z["y_te"].astype(float),
        "cat_ca": z["cat_ca"].astype(str),
        "cat_te": z["cat_te"].astype(str),
        "doc_id_ca": z["doc_id_ca"].astype(str),
        "doc_id_te": z["doc_id_te"].astype(str),
    }
    for fname, key in (("cnn_baseline", "cnn_bag"),
                       ("cnn_small_conv", "cnn_small")):
        q = np.load(d / f"{fname}.npz")
        ca = q["p_ca"].astype(float)
        te = q["p_te"].astype(float)
        out[f"{key}_ca_seeds"] = ca
        out[f"{key}_te_seeds"] = te
        out[f"{key}_ca"] = ca.mean(0)
        out[f"{key}_te"] = te.mean(0)
        out[f"{key}_std_ca"] = ca.std(0)
        out[f"{key}_std_te"] = te.std(0)
    q = np.load(d / "lgbm.npz")
    out["lgbm_ca"] = q["p_ca"].astype(float)
    out["lgbm_te"] = q["p_te"].astype(float)
    out["ens_3way_ca"] = (out["cnn_bag_ca"] + out["cnn_small_ca"]
                          + out["lgbm_ca"]) / 3.0
    out["ens_3way_te"] = (out["cnn_bag_te"] + out["cnn_small_te"]
                          + out["lgbm_te"]) / 3.0
    return out


def base_frame(doc_ids, p, cnn, sc, lgbm, cnn_std, sc_std) -> pd.DataFrame:
    d = pd.DataFrame({
        "doc_id": np.asarray(doc_ids).astype(str),
        "p": np.asarray(p, float),
        "cnn": np.asarray(cnn, float),
        "sc": np.asarray(sc, float),
        "lgbm": np.asarray(lgbm, float),
        "cnn_std": np.asarray(cnn_std, float),
        "sc_std": np.asarray(sc_std, float),
    })
    d["p2"] = d["p"] ** 2
    d["logp"] = np.log1p(np.clip(d["p"], 0.0, None))
    return d


def attach_metadata(frame: pd.DataFrame, fit_doc_ids) -> pd.DataFrame:
    """Merge metadata and impute using fit rows only."""
    art = pd.read_csv(ARCHIVE["article_labels"])
    art = art.drop(columns=["primary_pasal", "primary_law", "all_pasal",
                            "all_laws", "primary_label"], errors="ignore")
    lab = pd.read_csv(ARCHIVE["charge_labels"], usecols=["doc_id", "sub", "klasifikasi"])
    m = frame.merge(art, on="doc_id", how="left").merge(
        lab, on="doc_id", how="left")
    for c in ("sub", "klasifikasi", "primary_family"):
        m[c] = m[c].fillna("unknown").astype(str)
    m["stat_missing"] = m["stat_max"].isna().astype(float)
    for c in ("stat_min", "stat_max", "stat_max_all", "n_articles"):
        m[c] = pd.to_numeric(m[c], errors="coerce")

    fit_mask = m["doc_id"].isin(set(map(str, fit_doc_ids)))
    med_max = float(m.loc[fit_mask, "stat_max"].median())
    med_max_all = float(m.loc[fit_mask, "stat_max_all"].median())
    if not np.isfinite(med_max):
        med_max = 0.0
    if not np.isfinite(med_max_all):
        med_max_all = 0.0
    m["stat_min"] = m["stat_min"].fillna(0.0)
    m["stat_max"] = m["stat_max"].fillna(med_max)
    m["stat_max_all"] = m["stat_max_all"].fillna(med_max_all)
    m["n_articles"] = m["n_articles"].fillna(0.0)
    return m


def encode_features(frame: pd.DataFrame, fit_mask: np.ndarray) -> pd.DataFrame:
    """One-hot encode categorical metadata using fit rows only."""
    out = frame.copy()
    for c in ("primary_family", "sub", "klasifikasi"):
        cats = sorted(out.loc[fit_mask, c].astype(str).unique())
        cat = pd.Categorical(out[c].astype(str), categories=cats)
        d = pd.get_dummies(cat, prefix=c, dtype=float)
        out = pd.concat([out.drop(columns=[c]), d], axis=1)
    cols = BASE_FEATURES + META_NUM + [
        c for c in out.columns
        if c.startswith(("primary_family_", "sub_", "klasifikasi_"))]
    cols = list(dict.fromkeys(cols))
    return out[cols].astype(np.float32)


def prepare(seed: int, fit_ids=None) -> dict:
    """Build raw features for cal/test; impute/encode with ``fit_ids`` only."""
    c = load_cached(seed)
    ca = base_frame(c["doc_id_ca"], c["ens_3way_ca"], c["cnn_bag_ca"],
                    c["cnn_small_ca"], c["lgbm_ca"], c["cnn_bag_std_ca"],
                    c["cnn_small_std_ca"])
    te = base_frame(c["doc_id_te"], c["ens_3way_te"], c["cnn_bag_te"],
                    c["cnn_small_te"], c["lgbm_te"], c["cnn_bag_std_te"],
                    c["cnn_small_std_te"])
    raw = pd.concat([ca, te], ignore_index=True)
    if fit_ids is None:
        fit_ids = c["doc_id_ca"]
    m = attach_metadata(raw, fit_ids)
    fit_mask = m["doc_id"].isin(set(map(str, fit_ids))).to_numpy()
    X = encode_features(m, fit_mask)
    n_ca = len(ca)
    X_ca = X.iloc[:n_ca].reset_index(drop=True)
    X_te = X.iloc[n_ca:].reset_index(drop=True)
    return {
        "seed": seed,
        "y_ca": c["y_ca"], "y_te": c["y_te"],
        "cat_ca": c["cat_ca"], "cat_te": c["cat_te"],
        "doc_id_ca": c["doc_id_ca"], "doc_id_te": c["doc_id_te"],
        "p_ca": c["ens_3way_ca"], "p_te": c["ens_3way_te"],
        "X_ca": X_ca, "X_te": X_te,
        "cols": list(X.columns),
    }


def fit_ridge(X_fit, y_fit, seed: int = 42):
    pipe = make_pipeline(
        StandardScaler(),
        RidgeCV(alphas=np.array([0.1, 1.0, 10.0, 100.0, 1000.0]),
                cv=KFold(5, shuffle=True, random_state=seed)))
    pipe.fit(np.asarray(X_fit, float), np.asarray(y_fit, float))
    return pipe


def predict_ridge(m, X):
    return np.clip(m.predict(np.asarray(X, float)), 0.0, None)


def fit_k4_logreg(X_fit, cat_fit, C: float = 0.5, seed: int = 42):
    pipe = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=C, max_iter=3000, class_weight="balanced",
                           random_state=seed))
    pipe.fit(np.asarray(X_fit, float), np.asarray(cat_fit, str))
    return pipe


def predict_k4(m, X):
    return m.predict(np.asarray(X, float))


def fit_bucket_maps(p_fit, y_fit, cat_fit, min_bucket: int = 10):
    p_fit = np.asarray(p_fit, float)
    y_fit = np.asarray(y_fit, float)
    cat_fit = np.asarray(cat_fit, str)
    A = np.column_stack([np.ones_like(p_fit), p_fit])
    coef, *_ = np.linalg.lstsq(A, y_fit, rcond=None)
    fallback = (float(coef[0]), float(coef[1]))
    maps = {}
    for c in CATS:
        m = cat_fit == c
        if int(m.sum()) < min_bucket:
            continue
        A = np.column_stack([np.ones(int(m.sum())), p_fit[m]])
        coef, *_ = np.linalg.lstsq(A, y_fit[m], rcond=None)
        maps[c] = (float(coef[0]), float(coef[1]))
    return maps, fallback


def apply_bucket_maps(p, cat, maps, fallback):
    p = np.asarray(p, float)
    cat = np.asarray(cat, str)
    out = p.copy()
    for c in CATS:
        m = cat == c
        if not m.any():
            continue
        a, b = maps.get(c, fallback)
        out[m] = a + b * p[m]
    return np.clip(out, 0.0, None)


def fit_bucket_model(X_fit, y_fit, cat_fit, p_fit, C: float = 0.5,
                     seed: int = 42, min_bucket: int = 10):
    k4 = fit_k4_logreg(X_fit, cat_fit, C=C, seed=seed)
    pred_fit = predict_k4(k4, X_fit)
    maps, fallback = fit_bucket_maps(p_fit, y_fit, pred_fit,
                                     min_bucket=min_bucket)
    return {"k4": k4, "maps": maps, "fallback": fallback}


def predict_bucket_model(m, X, p):
    cat = predict_k4(m["k4"], X)
    p_hat = apply_bucket_maps(p, cat, m["maps"], m["fallback"])
    return p_hat, cat


def oof_ridge(X, y, seed: int = 42):
    kf = KFold(5, shuffle=True, random_state=seed)
    out = np.empty(len(y))
    for tr, va in kf.split(X):
        m = fit_ridge(X[tr], y[tr], seed=seed)
        out[va] = predict_ridge(m, X[va])
    return out


def oof_bucket(X, y, cat, p, seed: int = 42, C: float = 0.5):
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    out = np.empty(len(y))
    out_cat = np.empty(len(y), dtype=object)
    for tr, va in skf.split(X, cat):
        m = fit_bucket_model(X[tr], y[tr], cat[tr], p[tr], C=C, seed=seed)
        out[va], out_cat[va] = predict_bucket_model(m, X[va], p[va])
    return out, out_cat
