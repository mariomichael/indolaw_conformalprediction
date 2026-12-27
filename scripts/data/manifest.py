"""Describe and checksum the exact inputs needed for the reproduction."""
from __future__ import annotations

from hashlib import file_digest
import json

import numpy as np

from common import ARCHIVE, DATA_DIR, ROOT, SEEDS


def input_files():
    yield ARCHIVE["reference_intervals"]
    yield ARCHIVE["reference_metrics"]
    yield ARCHIVE["budget_summary"]
    yield ARCHIVE["cleaning_report"]
    yield ARCHIVE["charge_labels"]
    yield ARCHIVE["article_labels"]
    for seed in SEEDS:
        yield ARCHIVE["model_panel"] / f"intervals_seed{seed}.npz"
        yield ARCHIVE["outer_labels"] / f"seed{seed}" / "labels.npz"
        for model in ("cnn_baseline", "cnn_small_conv", "lgbm"):
            yield ARCHIVE["outer_labels"] / f"seed{seed}" / f"{model}.npz"
        yield ARCHIVE["outer_splits"] / f"split_seed{seed}.csv"
        yield ARCHIVE["stage_probabilities"] / f"stage_probs_seed{seed}.npz"
        yield ARCHIVE["article_probabilities"] / f"s2_lr_s{seed}.npz"
        for prefix in ("blend", "sets", "compare"):
            yield ARCHIVE["cascade"] / f"cascade_{prefix}_predictions_seed{seed}.npz"
    for name in ("point_metrics.csv", "all_metrics.csv"):
        yield ARCHIVE["model_panel"] / name
    for filename in (
        "cascade_compare_by_seed.csv", "cascade_compare_point_by_seed.csv",
        "cascade_compare_stage.csv", "cascade_compare_bootstrap_by_seed.csv",
        "interval_metrics_all_levels.csv", "point_metrics_by_seed.csv",
        "bootstrap_primary_by_seed.csv", "rq2_cells_90.csv", "rq2_rank_summary.csv",
        "rq2_budget_pairs.csv", "rq2_budget_summary.csv", "rq2_numbers.json",
        "round2_group_diagnostics.csv",
    ):
        yield ARCHIVE["cascade"] / filename


if __name__ == "__main__":
    entries = []
    for filename in input_files():
        with filename.open("rb") as source:
            sha256 = file_digest(source, "sha256").hexdigest()
        entry = {
            "file": filename.relative_to(ROOT).as_posix(),
            "bytes": filename.stat().st_size,
            "sha256": sha256,
        }
        if filename.suffix == ".npz":
            with np.load(filename, allow_pickle=True) as archive:
                entry["array_count"] = len(archive.files)
                entry["arrays"] = [
                    {"key": k, "shape": list(archive[k].shape), "dtype": str(archive[k].dtype)}
                    for k in archive.files
                ]
        entries.append(entry)
    (DATA_DIR / "input_manifest.json").write_text(
        json.dumps(entries, indent=2) + "\n", encoding="utf-8")
