"""Audit the seed-42 interval convention against crepes 0.9.1."""
import numpy as np
import pandas as pd
from crepes import ConformalRegressor

from common import LEVELS, cat_from_pred, load_primary, save_csv
from evaluation.recalibrate import verify


def check():
    run = load_primary()[42]
    g, h, t, y, z = [run[k] for k in ("g_fit", "g_cp", "g_te", "y_fit", "y_cp")]
    a, b = np.linalg.lstsq(np.c_[np.ones(len(g)), abs(g)], abs(y - g), rcond=None)[0]
    options = {
        "SC": ({}, {}),
        "NSC": ({"sigmas": np.maximum(.05, a + max(0, b) * abs(h))},
                {"sigmas": np.maximum(.05, a + max(0, b) * abs(t))}),
        "MSC": ({"bins": cat_from_pred(h)}, {"bins": cat_from_pred(t)}),
    }
    rows = []
    for method, (cal, test) in options.items():
        regressor = ConformalRegressor().fit(z - h, **cal)
        for level in LEVELS:
            predicted = regressor.predict_int(t, confidence=level, y_min=0, **test)
            original = np.c_[run["lo"][method, level], run["hi"][method, level]]
            delta = abs(predicted - original)
            rows.append(dict(method=method, level=level, max_delta=delta.max(),
                             different=np.any(delta > 1e-9, axis=1).sum()))
    result = pd.DataFrame(rows)
    verify("crepes", result, ["method", "level"])
    save_csv(result, "crepes.csv")
