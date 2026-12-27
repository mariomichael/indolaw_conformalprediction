"""Verify the prior paired table and render the bilingual v4 evidence."""
import argparse
import os
from pathlib import Path
import sys

import pandas as pd
import numpy as np

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE / "scripts"))


def verify_context(data):
    def read(stem):
        return pd.read_csv(data / (stem + ".csv"))

    temporal = read("v3_temporal_comparison")
    earlier = read("temporal").query("method == 'MSCN'")
    np.testing.assert_allclose(earlier[["n_cal", "n_test", "coverage", "width"]],
                               temporal[["early_cal", "test", "early_coverage", "early_width"]])
    print("Temporal", temporal[["early_cal", "original_cal", "early_width", "width",
                                "early_coverage", "coverage", "diff_width", "diff_pp"]].mean().to_dict())
    print("Ridge", read("ridge").pivot(index="seed", columns="method", values="wis"))
    print("Staged", read("cascade_compare_summary").query(
        "level == 0.9 and mode in ['flat_MSCN','A_top1_MSCN','B_top1_MSCN']")[["mode","width","wis"]])
    print("Group gaps", read("cascade_group_screens").query(
        "mode in ['CF-FLAT','CF-A','CF-B'] and screen in [0,30]").pivot(
        index="stratum", columns="mode", values="mean_abs_gap"))
    stage = read("cascade_compare_stage")
    print("Article ahead", stage.loc[stage.article_top1_acc > stage.k4_top1_acc, "seed"].tolist())
    print("Fallback share", stage.c_fallback_share.agg(["min", "mean", "max"]).to_dict())
    draws = read("redraw_five")
    winners = draws.loc[draws.groupby(["seed", "draw"]).wis.idxmin()]
    print("Winners", winners.method.value_counts().to_dict(), "full orders",
          read("v3_redraw_order").full_order.sum())


def tables(data, out, localized):
    from common import METHOD_LABELS, SEEDS
    from tables.formatting import booktabs
    from tables.indonesian import localize_table
    from tables.render import METHODS, paired_table

    out.mkdir(parents=True, exist_ok=True)
    paired_table(data, out)
    localize_table(out, localized, "tab_ch4_paired")
    for indonesian, target in [(False, out), (True, localized)]:
        def number(value, digits=3, signed=False):
            result = format(value, ("+" if signed else "") + f".{digits}f")
            return result.replace(".", ",") if indonesian else result

        widths = pd.read_csv(data / "v4_widths.csv")
        rows = []
        for method in METHODS:
            group = widths.loc[widths.method.eq(method)].set_index("seed")
            if not group.index.is_unique or set(group.index) != set(SEEDS):
                raise ValueError("Missing width data for " + method)
            rows.append([METHOD_LABELS[method], *[number(group.loc[s, "width"]) for s in SEEDS],
                         *[number(group[key].mean()) for key in ("width", "median_width", "width_q90")]])
        headers = ["Metode", *SEEDS, "Rerata", "Median", "P90"] if indonesian else [
            "Method", *SEEDS, "Mean", "Median", "P90"]
        booktabs("tab_v4_widths", "lrrrrrr", headers, rows, output=target)

        primary = pd.read_csv(data / "bootstrap_primary_by_seed.csv")
        metrics = ["WIS", "Cakupan", "Lebar"] if indonesian else ["WIS", "Coverage", "Width"]
        rows = []
        for comp, name in [("MSCN - SC", "CP-SC"), ("MSCN - Gauss", "BL-GAUSS")]:
            for metric, label in zip(("WIS", "coverage_90", "width_90"), metrics):
                values = primary.loc[primary.comparison.eq(comp) & primary.metric.eq(metric)].set_index("seed")
                rows.append([name, label, *[number(values.loc[s, "p_value"]) for s in SEEDS]])
        headers = ["Pembanding", "Ukuran", *SEEDS] if indonesian else ["Reference", "Measure", *SEEDS]
        booktabs("tab_v4_tails", "llrrr", headers, rows, output=target)

        dispersion = pd.read_csv(data / "v4_dispersion.csv")
        groups = ["Prediksi", "Tercatat"] if indonesian else ["Predicted", "Recorded"]
        measures = ["Rentang", "Rerata selisih", "Minimum"] if indonesian else ["Spread", "Mean gap", "Minimum"]
        rows = []
        for key, group in zip(["predicted", "observed"], groups):
            for metric, label in zip(["spread", "mad", "worst"], measures):
                values = dispersion.loc[dispersion.grouping.eq(key) & dispersion.metric.eq(metric)].set_index("seed")
                def interval(s):
                    lo, hi = [number(100 * values.loc[s, col], 2, True) for col in ("ci_lo", "ci_hi")]
                    return f"[{lo}, {hi}]"
                rows.append([group, label, number(100 * values.mean_diff.mean(), 2, True),
                             *[interval(s) for s in SEEDS]])
        headers = ["K4", "Ukuran", "Rerata", *SEEDS] if indonesian else ["K4", "Measure", "Mean", *SEEDS]
        booktabs("tab_v4_dispersion", "llrrrr", headers, rows, output=target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--thesis", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    work = args.out.resolve()
    os.environ.update(THESIS_ARCHIVE=str(work / "archive"), THESIS_RESULTS=str(work),
                      THESIS_CONFIG=str(CODE / "config.toml"))
    from tables.render import paired_table
    from tables.indonesian import localize_table

    data = CODE / "results"
    baseline = work / "baseline"
    baseline.mkdir(parents=True, exist_ok=True)
    paired_table(data, baseline, baseline=True)
    id_baseline = work / "baseline_id"
    localize_table(baseline, id_baseline, "tab_ch4_paired")
    tables(data, work / "tables", work / "tables_id")
    for folder, prior in [("tables", baseline), ("tables_id", id_baseline)]:
        file = "tab_ch4_paired.tex"
        original = (args.thesis / folder / file).read_text(encoding="utf8")
        if original not in [(prior / file).read_text(encoding="utf8"),
                            (work / folder / file).read_text(encoding="utf8")]:
            raise ValueError("Previous paired table mismatch: " + folder)
    verify_context(data)
    for folder in ("tables", "tables_id"):
        for file in (work / folder).glob("tab_*.tex"):
            (args.thesis / folder / file.name).write_bytes(file.read_bytes())


if __name__ == "__main__":
    main()
