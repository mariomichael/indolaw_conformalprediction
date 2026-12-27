"""Export the revision sensitivity, baseline and audit tables from aggregate CSVs."""

import pandas as pd

from common import DATA_DIR, GROUP_LABELS, SEEDS
from tables.formatting import booktabs, percent
from tables.render import METHODS, method, sd


def read(stem):
    return pd.read_csv(DATA_DIR / (stem + ".csv"))


def positive_tables():
    rows = []
    for key, group in read("positive_test_intervals").groupby("method"):
        rows.append((key, [
            method(key), sd(group.coverage.mean()*100, group.coverage.std()*100, 2),
            sd(group.width.mean(), group.width.std(), 2), sd(group.wis.mean(), group.wis.std()),
            percent(group.mean_gap.mean(), 2), percent(group.max_gap.mean(), 2),
        ]))
    booktabs("tab_positive_headline", "lrrrrr",
             ["Method", r"Coverage (\%)", "Width (yr)", "WIS", "Mean gap (pp)", "Max. gap (pp)"],
             [dict(rows)[key] for key in METHODS])
    source = read("positive_test_groups")
    selected = ("SC", "MSC", "MSCN", "MSC-true")
    groups = source[source.method.isin(selected)].groupby(["group", "method"]).mean(numeric_only=True)
    rows = []
    for label in GROUP_LABELS:
        for key in selected:
            row = groups.loc[(label, key)]
            rows.append([GROUP_LABELS[label].capitalize(), method(key), percent(row.coverage, 2),
                         percent(row.below, 2), percent(row.above, 2), f"{row.width:.2f}"])
    booktabs("tab_positive_groups", "llrrrr",
             ["Recorded group", "Method", r"Covered (\%)", r"Below (\%)", r"Above (\%)", "Width (yr)"], rows)
    zeros = source[source.group.eq("sangat_ringan")].set_index(["method", "seed"])
    rows = []
    for key in selected:
        values = zeros.loc[key]
        rows.append([method(key), *[f"{values.loc[s].below_zero_n}/{values.loc[s].below_full_n}"
                                     for s in SEEDS],
                     f"{values.below_zero_n.sum()}/{values.below_full_n.sum()}"])
    booktabs("tab_zero_misses", "lrrrr",
             ["Method", *map(str, SEEDS), "All test appearances"], rows)


def utility_splits():
    data = read("reference_utility").set_index(["method", "seed"]).sort_index()
    metrics = {"share_width_le_3": "Narrow",
               "coverage_given_width_le_3": "Coverage if narrow", "usable_rate_le_3": "Both"}
    rows = []
    for key in METHODS:
        split = data.loc[key]
        for index, (metric, label) in enumerate(metrics.items()):
            values = split.loc[list(SEEDS), metric]
            summary = [*values, values.mean(), values.std()]
            rows.append([method(key) if index == 0 else "", label,
                         *[percent(value, 2) if pd.notna(value) else "--" for value in summary]])
    booktabs("tab_utility_splits", "llrrrrr",
             ["Method", "Measure", *map(str, SEEDS), "Mean", "SD"], rows)


def width_table():
    data = read("coverage_by_width_decile").set_index(["method", "percentile_through"]).sort_index()
    rows = []
    for index in sorted(set(data.index.get_level_values("percentile_through"))):
        cells = [f"{index}th"]
        for key in ("MSCN", "NSC"):
            if (key, index) in data.index:
                row = data.loc[key, index]
                cells += [f"{int(row.n):,}", f"{row.mean_width:.2f}", percent(row.coverage, 2)]
            else:
                cells += ["--"] * 3
        rows.append(cells)
    booktabs("tab_width_deciles", "lrrrrrr",
             [r"\shortstack{Through\\ percentile}",
              r"\multicolumn{3}{c}{Mondrian normalized split conformal}",
              r"\multicolumn{3}{c}{Normalized split conformal}"], 
             [["", "Cases", "Width", r"Cov. (\%)", "Cases", "Width", r"Cov. (\%)"], *rows])


def source_tables():
    selection = read("duration_text_audit").query("set == 'All cleaned'")
    sections = {"riwayat_tuntutan": "Prosecution demand", "fakta": "Facts",
                "fakta_hukum": "Legal facts", "pertimbangan_hukum": "Legal considerations"}
    booktabs("tab_duration_audit", "lrr", ["Section or match definition", "Matches", r"Share (\%)"],
             [[sections.get(row.scope, row.scope), f"{row.match:,}", percent(row.match / row.n, 2)]
              for row in selection.itertuples()])
    order = ("Charge-family quantiles", "Reference conformal, all", "Prosecution demand",
             "Reference conformal, matched")
    stats = read("revision_baselines").groupby("method")
    rows = []
    for name in order:
        result = stats.get_group(name)
        row = result.mean(numeric_only=True)
        rows.append([name, f"{result.n_test.min():,}--{result.n_test.max():,}"
                     if result.n_test.nunique() > 1 else f"{result.n_test.iloc[0]:,}",
                     f"{row.mae:.3f}", percent(row.coverage, 2), f"{row.width:.2f}", f"{row.wis:.3f}"])
    booktabs("tab_revision_baselines", "lrrrrr",
             ["Method and test subset", "Per split", "MAE", r"Coverage (\%)", "Width", "WIS"], rows)
    demand = stats.get_group("Prosecution demand")
    booktabs("tab_demand_splits", "rrrrr",
             ["Split", "Fit", "Calibrate", "Test", "Fitted multiplier"],
             [[int(row.seed), int(row.n_fit), int(row.n_cal), int(row.n_test), f"{row.coefficient:.3f}"]
              for row in demand.itertuples()])


if __name__ == "__main__":
    positive_tables()
    utility_splits()
    width_table()
    if (DATA_DIR / "revision_baselines.csv").exists():
        source_tables()
