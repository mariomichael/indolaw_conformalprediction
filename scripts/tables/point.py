"""The test-error table, adapted from the reference-model export."""
import pandas as pd

from common import DATA_DIR, SEEDS
from tables.formatting import booktabs, percent


def make():
    frame = pd.read_csv(DATA_DIR / "point_metrics_by_seed.csv").set_index("seed")
    measures = [
        ("MAE (years)", "mae", False), ("RMSE (years)", "rmse", False),
        (r"$R^2$", "r2", False), ("Bias (years)", "bias_pred_minus_true", False),
        ("Spearman correlation", "spearman", False),
        ("90th percentile (years)", "ae_p90", False),
        ("95th percentile (years)", "ae_p95", False),
        ("99th percentile (years)", "ae_p99", False),
        (r"Share above $2\times$ MAE (\%)", "share_ae_gt_2mae", True),
        (r"Share above $3\times$ MAE (\%)", "share_ae_gt_3mae", True),
    ]
    rows = []
    for title, field, is_share in measures:
        values = frame.loc[list(SEEDS), field]
        formatted = [percent(x, 2) if is_share else f"{x:.3f}"
                     for x in [*values, values.mean(), values.std()]]
        rows.append([title, *formatted])
    booktabs("tab_point_error", "lrrrrr", ["Measure", *map(str, SEEDS), "Mean", "SD"], rows)


if __name__ == "__main__":
    make()
