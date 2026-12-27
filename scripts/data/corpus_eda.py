"""Describe the cleaned corpus and generate the round-three LaTeX and figures."""

import json
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import ARCHIVE, DATA_DIR as OUT, OUT as ROOT, SEEDS, TABLE_DIR as TABLES
from figures.style import save

PARTS = ("train", "cal", "test")
GROUPS = {"sangat_ringan": "Very light", "ringan": "Light",
          "sedang": "Moderate", "berat": "Heavy"}
DAYS = ("0--479", "480--1{,}079", "1{,}080--1{,}799", "1{,}800 or more")
RESIDUAL = {"lain-lain", "tidak-diketahui"}
BLUE, ORANGE = "#17659A", "#B34B17"


def indexed_csv(path, columns):
    frame = pd.read_csv(path, usecols=["doc_id", *columns]).set_index("doc_id")
    if not frame.index.is_unique:
        raise ValueError(f"Duplicate IDs in {path}")
    return frame


def load():
    splits = {
        seed: indexed_csv(ARCHIVE["outer_splits"] / f"split_seed{seed}.csv", ["part", "cat_K4"])
        for seed in SEEDS
    }
    first = splits[SEEDS[0]]
    labels = indexed_csv(ARCHIVE["charge_labels"], ["days", "years", "sub"])
    articles = indexed_csv(ARCHIVE["article_labels"], ["primary_label"])
    corpus = first[["cat_K4"]].join(labels).join(articles)
    report = json.loads(ARCHIVE["cleaning_report"].read_text(encoding="utf8"))
    assert len(corpus) == report["rows"] == 22343
    missing = int(corpus["years"].isna().sum())
    for seed, split in splits.items():
        assert set(split.index) == set(corpus.index)
        pd.testing.assert_series_equal(split["cat_K4"].reindex(corpus.index), corpus["cat_K4"])
        with np.load(ARCHIVE["outer_labels"] / f"seed{seed}" / "labels.npz", allow_pickle=True) as saved:
            for suffix, part in (("ca", "cal"), ("te", "test")):
                ids = pd.Index(saved[f"doc_id_{suffix}"].astype(str))
                assert ids.is_unique and set(ids) == set(split.index[split["part"].eq(part)])
                target = pd.Series(saved[f"y_{suffix}"].astype(float), index=ids)
                known = corpus.loc[ids, "years"].dropna()
                np.testing.assert_allclose(target.loc[known.index], known, atol=1e-6)
                absent = ids.difference(known.index)
                corpus.loc[absent, "years"] = target.loc[absent]
                corpus.loc[absent, "days"] = (target.loc[absent] * 360).round()
    assert corpus["days"].notna().all() and corpus["years"].notna().all()
    np.testing.assert_allclose(corpus["days"] / 360, corpus["years"], atol=1e-6)
    assert np.isclose(corpus["years"].max(), report["distribution_after"]["max_years"])
    assert corpus["years"].eq(0).sum() == report["zero_target"]
    derived_groups = np.array(list(GROUPS))[np.digitize(corpus["days"], [480, 1080, 1800])]
    np.testing.assert_array_equal(derived_groups, corpus["cat_K4"])
    corpus.attrs["targets_from_prediction_archive"] = missing
    return corpus, splits, report


def write_tex(path, lines):
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def tex_int(value):
    return f"{int(value):,}".replace(",", "{,}")


def export(corpus, splits, report):
    years = corpus["years"]
    groups = corpus.groupby("cat_K4").years.agg(["size", "median"]).reindex(GROUPS)
    groups["percent"] = 100 * groups["size"] / len(corpus)
    groups["p25"] = corpus.groupby("cat_K4").years.quantile(.25)
    groups["p75"] = corpus.groupby("cat_K4").years.quantile(.75)
    groups.to_csv(OUT / "round3_eda_length_groups.csv", index_label="archive_group")

    partitions = pd.DataFrame({seed: split["part"].value_counts() for seed, split in splits.items()}).T
    partitions = partitions.loc[:, list(PARTS)]
    partitions.to_csv(OUT / "round3_eda_split_sizes.csv", index_label="seed")
    test = {seed: set(split.index[split["part"].eq("test")]) for seed, split in splits.items()}
    matrix = pd.DataFrame({a: {b: len(test[a] & test[b]) for b in SEEDS} for a in SEEDS})
    matrix.to_csv(OUT / "round3_eda_test_overlap.csv", index_label="seed")
    overlap = [matrix.loc[a, b] for a, b in combinations(SEEDS, 2)]

    stats = {
        "corpus": len(corpus), "zero": int(years.eq(0).sum()),
        "zero_pct": 100 * years.eq(0).mean(), "median": years.median(),
        "mean": years.mean(), "p25": years.quantile(.25), "p75": years.quantile(.75),
        "p90": years.quantile(.90), "maximum": years.max(),
        "median_tokens": report["distribution_after"]["median_tokens"],
        "test_overlap_min": int(min(overlap)), "test_overlap_max": int(max(overlap)),
        "targets_from_prediction_archive": corpus.attrs["targets_from_prediction_archive"],
    }
    ranks = {}
    label_rows = []
    for name, column in (("Charge", "sub"), ("Article", "primary_label")):
        source = corpus[column]
        named = source.dropna()
        residual = named.isin(RESIDUAL)
        counts = named.loc[~residual].value_counts()
        ranks[name] = counts
        label_rows.append({
            "label_type": name, "named_labels": len(counts), "largest_count": int(counts.iloc[0]),
            "labels_below_20": int(counts.lt(20).sum()), "residual_decisions": int(residual.sum()),
            "missing_decisions": int(source.isna().sum()),
        })
        counts.rename("decisions").to_csv(OUT / f"round3_eda_{name.lower()}_frequency.csv", index_label="label")
    pd.DataFrame(label_rows).to_csv(OUT / "round3_eda_label_summary.csv", index=False)
    (OUT / "round3_eda_summary.json").write_text(json.dumps(stats, indent=2) + "\n")

    macros = {
        "EDACorpus": tex_int(stats["corpus"]), "EDAZero": tex_int(stats["zero"]),
        "EDAZeroPct": f'{stats["zero_pct"]:.1f}', "EDAMedian": f'{stats["median"]:.1f}',
        "EDAMean": f'{stats["mean"]:.2f}', "EDALowerQuartile": f'{stats["p25"]:.2f}',
        "EDAUpperQuartile": f'{stats["p75"]:.2f}', "EDANinetieth": f'{stats["p90"]:.2f}',
        "EDAMax": f'{stats["maximum"]:.2f}', "EDAMedianTokens": tex_int(stats["median_tokens"]),
        "EDAOverlapMin": tex_int(stats["test_overlap_min"]),
        "EDAOverlapMax": tex_int(stats["test_overlap_max"]),
        "EDATargetsRecovered": tex_int(stats["targets_from_prediction_archive"]),
    }
    write_tex(ROOT / "thesis/config/round3_eda.tex", [
        "% Generated by experiments/12_corpus_eda.py.",
        *[rf"\newcommand{{\{key}}}{{{value}}}" for key, value in macros.items()],
    ])
    write_tex(TABLES / "tab_eda_lengths.tex", [
        r"\begin{tabular}{llrrr}", r"\toprule",
        r"Group & Sentence (days) & Decisions & Share (\%) & Median (years) \\",
        r"\midrule",
        *[f"{GROUPS[g]} & {d} & {tex_int(row['size'])} & {row['percent']:.1f} & {row['median']:.2f} " + r"\\"
          for ((g, row), d) in zip(groups.iterrows(), DAYS)],
        r"\bottomrule", r"\end{tabular}",
    ])
    write_tex(TABLES / "tab_eda_labels.tex", [
        r"\begin{tabular}{lrrrrr}", r"\toprule",
        r"Label & Named labels & Largest & Below 20 & Residual & Missing \\", r"\midrule",
        *[" & ".join([r["label_type"], *[tex_int(r[k]) for k in (
            "named_labels", "largest_count", "labels_below_20", "residual_decisions", "missing_decisions")]])
          + r" \\" for r in label_rows],
        r"\bottomrule", r"\end{tabular}",
    ])
    write_tex(TABLES / "tab_eda_overlap.tex", [
        r"\begin{tabular}{rrrr}", r"\toprule",
        "Seed & " + " & ".join(map(str, SEEDS)) + r" \\", r"\midrule",
        *[f"{seed} & " + " & ".join(tex_int(n) for n in matrix.loc[seed]) + r" \\" for seed in SEEDS],
        r"\bottomrule", r"\end{tabular}",
    ])
    write_tex(TABLES / "tab_eda_partitions.tex", [
        r"\begin{tabular}{lrrr}", r"\toprule",
        r"Seed & Training & Calibration & Test \\", r"\midrule",
        *[f"{seed} & " + " & ".join(tex_int(n) for n in row) + r" \\"
          for seed, row in partitions.iterrows()],
        r"\bottomrule", r"\end{tabular}",
    ])
    return stats, ranks


def integer(value):
    return f"{value:,}"


def rows_to_tex(name, headings, column_spec, rows):
    table = [fr"\begin{{tabularx}}{{\linewidth}}{{{column_spec}}}",
             r"\toprule", " & ".join(headings) + r" \\", r"\midrule"]
    table.extend(" & ".join(str(cell) for cell in row) + r" \\" for row in rows)
    table.extend([r"\bottomrule", r"\end{tabularx}"])
    (TABLES / f"tab_ch3_{name}.tex").write_text("\n".join(table) + "\n", encoding="utf-8")


def duration_figure(frame):
    years = frame.days.to_numpy() / 360
    widths = np.arange(0.0, 23.0, 0.5)
    counts, _ = np.histogram(years[years > 0], bins=widths)
    zeros = int((years == 0).sum())
    fig, axes = plt.subplots(2, 1, figsize=(6.1, 4.7), sharex=True, layout="constrained")
    for ax, log in zip(axes, (False, True)):
        positive = counts > 0
        ax.bar(widths[:-1][positive], counts[positive], width=.48,
               align="edge", color=BLUE, edgecolor="#174461", linewidth=.35)
        ax.scatter([0], [zeros], color=ORANGE, marker="s", s=22, zorder=4)
        ax.axvline(np.median(years), color=".15", linestyle="--", lw=1)
        ax.set(ylabel="Decisions (count)" if not log else "Decisions (log count)", xlim=(-.45, 23))
        if log:
            ax.set(yscale="log", ylim=(.7, max(counts) * 1.55))
        ax.grid(axis="y", color=".90", linewidth=.6)
    axes[0].plot([], [], color=ORANGE, marker="s", linestyle="", markersize=5,
                 label=f"{zeros} zero-length records")
    axes[0].plot([], [], color=".15", linestyle="--", label=f"Median: {np.median(years):g} years")
    axes[0].legend(loc="upper right", frameon=False)
    axes[1].set(xlabel="Recorded prison sentence (years)", xticks=range(0, 23, 2))
    save(fig, "fig_ch3_duration")


def corpus_tables(frame):
    report = json.loads(ARCHIVE["cleaning_report"].read_text(encoding="utf-8"))
    initial = report["cleaning"]["initial_rows"]
    actions = iter([("Document key", "Keep the first row for each key", "Unique rows"),
                    ("Recorded days", "Require a finite and non-negative target", "Valid targets"),
                    ("Normalized text", "Require at least 20 tokens across four sections", "Substantive text"),
                    ("Four-section text", "Keep the first exact text match", "Unique text"),
                    ("Converted years", "Apply the 30-year cleaning cap", "Cleaned corpus")])
    rows = [("Parse", "XML files", "Read metadata and four annotated sections", "Parsed rows", "0", integer(initial))]
    for k, step in enumerate(report["cleaning"]["steps"], 1):
        source, action, output = next(actions)
        rows.append((str(k), source, action, output, integer(step["removed"]), integer(step["remaining"])))
        if k == 2:
            rows.append(("2a", "Section text", "Normalize Unicode, redactions, case and spaces", "Normalized text", "0", integer(step["remaining"])))
    assert rows[-1][-1] == integer(len(frame))
    rows_to_tex("cleaning", ("Step", "Input", "Operation", "Output", "Dropped", "Remaining"),
                r"@{}lL{.17\linewidth}YL{.18\linewidth}rr@{}", rows)
    ranges = (r"$0\le d<480$", r"$480\le d<1{,}080$", r"$1{,}080\le d<1{,}800$", r"$d\ge 1{,}800$")
    years = (r"$[0,\,4/3)$", r"$[4/3,\,3)$", r"$[3,\,5)$", r"$[5,\,\infty)$")
    rows = [(name, day_range, year_range, integer((frame.cat_K4 == group).sum()),
             f"{frame.loc[frame.cat_K4 == group, 'days'].median() / 360:.2f}")
            for name, group, day_range, year_range in zip(GROUPS.values(), GROUPS, ranges, years)]
    rows_to_tex("k4", ("Group", "Boundary in days", "Range in years", "Cases", "Median (years)"),
                r"@{}Yllrr@{}", rows)
    days = frame.days.to_numpy()
    print("Whole-year positive lengths:", int(np.sum((days > 0) & (days % 360 == 0))))
    print("Duration summary in years:", np.quantile(days / 360, [0, .25, .5, .75, .90, 1]).tolist())


def main():
    (ROOT / 'thesis/config').mkdir(parents=True, exist_ok=True)
    corpus, splits, report = load()
    export(corpus, splits, report)
    corpus_tables(corpus)
    duration_figure(corpus)


if __name__ == '__main__':
    main()
