"""Point metrics extracted from experiments/01_point_vs_cp.py."""
import pandas as pd
from common import load_primary, point_metrics, save_csv

point_rows = []
for seed, d in load_primary().items():
    row = {"seed": seed, **point_metrics(d["y_te"], d["g_te"])}
    point_rows.append(row)
point_by_seed = pd.DataFrame(point_rows)

point_summary = point_by_seed.drop(columns=["seed"]).agg(["mean", "std"]).T.reset_index()
point_summary.columns = ["metric", "mean", "sd"]
save_csv(point_by_seed, "point_metrics_by_seed.csv")
save_csv(point_summary, "point_metrics_summary.csv")

