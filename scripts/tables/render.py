"""Export Chapter 4 tables using the original booktabs scheme."""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import DATA_DIR, GROUP_LABELS, METHOD_LABELS, MODEL_LABELS, SEEDS, TABLE_DIR
from tables.formatting import booktabs, percent as pct
from tables.point import make as point_table


METHODS = ("MAE-band", "Gauss", "SC", "NSC", "MSC", "MSCN", "CQR", "CQR-M")
MAIN = {
    "flat_MSCN": ("CF-FLAT", "flat"),
    "A_top1_MSCN": ("CF-A", "A_article"),
    "B_top1_MSCN": ("CF-B", "B_punishment"),
    "C_top1_AC": ("CF-C", "C_article_conditional"),
}
VARIANTS = {"A_union_SC": "CF-A-UNION", "B_union_SC": "CF-B-UNION",
            "C_union_AC": "CF-C-UNION", "A_fastpath": "CF-A-FAST", "B_fastpath": "CF-B-FAST"}
STRICT = 1 - 0.1 / 3


def read(name):
    return pd.read_csv(DATA_DIR / f"{name}.csv")


def method(m):
    return METHOD_LABELS.get(m, f"CP-{m}")


def sd(mu, sigma, digits=3):
    return "$" + f"{mu:.{digits}f}\\pm {sigma:.{digits}f}" + "$"


def cov(x):
    return pct(x, 2)


def level_label(level):
    return f"{level*100:.0f}" + r"\%"


def reference_tables():
    point_table()
    head = read("cp_primary_90_summary").set_index("method")
    calibration = read("calibration_summary").set_index("method")
    rows = []
    for m in METHODS:
        r, c = head.loc[m], calibration.loc[m]
        rows.append([method(m), sd(r.coverage_90*100, r.coverage_90_sd*100, 2),
                     sd(r.width_90, r.width_90_sd, 2), sd(r.wis, r.wis_sd, 4),
                     cov(c.mean_abs_coverage_error), cov(c.max_abs_coverage_error)])
    booktabs("tab_cp_headline", "lrrrrr",
             ["Method", r"Coverage (\%)", "Width (yr)", "WIS", "Mean gap (pp)", "Max. gap (pp)"], rows)
    all_levels = read("interval_metrics_all_levels")
    levels = sorted(all_levels.level.unique())
    mean = all_levels.groupby(["method", "level"])[["coverage", "width"]].mean()
    booktabs("tab_levels", "lrrrrrr", ["Method", *map(level_label, levels)], [
        [method(m), *[f"{pct(mean.loc[(m, lv), 'coverage'])} / {mean.loc[(m, lv), 'width']:.2f}"
                     for lv in levels]] for m in METHODS
    ])
    records = read("reference_groups")
    overall = records[records.grouping.eq("all")].set_index(["method", "seed"])
    booktabs("tab_ch4_wilson", "lrrr", ["Method", *map(str, SEEDS)], [
        [method(m), *[f"[{cov(overall.loc[(m, seed), 'wilson_lo'])}, "
                       f"{cov(overall.loc[(m, seed), 'wilson_hi'])}]" for seed in SEEDS]]
        for m in METHODS
    ])
    means = records[records.grouping.eq("recorded")].groupby(["group", "method"]).mean(numeric_only=True)
    booktabs("tab_group_coverage", "llrrrr",
             ["Recorded K4", "Method", r"Covered (\%)", r"Below (\%)", r"Above (\%)", "Width (yr)"], [
        [GROUP_LABELS[group].capitalize(), method(m), cov(means.loc[(group, m), "coverage"]),
         cov(means.loc[(group, m), "below"]), cov(means.loc[(group, m), "above"]),
         f"{means.loc[(group, m), 'width']:.2f}"]
        for group in GROUP_LABELS for m in ("SC", "MSC", "MSCN", "MSC-true")
    ])
    tails = read("reference_tail").groupby(["method", "error_quantile"]).coverage.mean()
    booktabs("tab_ch4_tail", "lrr",
             ["Method", r"Top tenth covered (\%)", r"Top 5\% covered (\%)"], [
        [method(m), pct(tails.loc[(m,.90)]), pct(tails.loc[(m,.95)])]
        for m in METHODS
    ])
    utility = read("reference_utility").groupby("method").mean(numeric_only=True)
    booktabs("tab_ch4_utility", "lrrr",
             ["Method", r"Narrow (\%)", r"Coverage if narrow (\%)", r"Both (\%)"], [
        [method(m), *[pct(utility.loc[m, col]) if pd.notna(utility.loc[m, col]) else "--"
                      for col in ("share_width_le_3", "coverage_given_width_le_3", "usable_rate_le_3")]]
        for m in METHODS
    ])


def ranking_tables():
    points = read("rq2_point_summary").set_index("model")
    booktabs("tab_ch4_six_points", "lrrr", ["Point model", r"$R^2$", "MAE (yr)", "RMSE (yr)"], [
        [name, *[sd(points.loc[m, f"{col}_mean"], points.loc[m, f"{col}_std"])
                 for col in ("r2", "mae", "rmse")]] for m, name in MODEL_LABELS.items()
    ])
    ranks = read("rq2_rank_summary").sort_values("mean_wis")
    booktabs("tab_rq2_rank", "lrrrrrr",
             ["Method", "Mean WIS", "Rank", "Wins", "Top two", r"Cov. (\%)", "Width (yr)"], [
        [method(r.method), f"{r.mean_wis:.4f}", f"{r.mean_rank_wis:.2f}", r.wins,
         r.top_two, cov(r.mean_coverage), f"{r.mean_width:.2f}"] for r in ranks.itertuples()
    ])
    matrix = read("rq2_per_model").sort_values(["model", "mean_wis"])
    booktabs("tab_appendix_rq2_full", "llrrr",
             ["Point model", "Method", r"Cov. (\%)", "Width (yr)", "WIS"], [
        [MODEL_LABELS[r.model], method(r.method), cov(r.mean_coverage),
         f"{r.mean_width:.2f}", f"{r.mean_wis:.4f}"] for r in matrix.itertuples()
    ])
    booktabs("tab_budget", "llrrrrr",
             ["Contrast", "Level", "Pairs", "Mean cov.", "Max. abs.", "Mean width", "Max. abs."], [
        ["Half minus full" if r.source == "cal_size" else r"70\% minus 30\% fit",
         level_label(r.level), r.n_pairs, f"{r.mean_delta_coverage*100:+.2f}", cov(r.max_abs_delta_coverage),
         f"{r.mean_delta_width:+.3f}", f"{r.max_abs_delta_width:.3f}"]
        for r in read("rq2_budget_summary").itertuples()
    ])


def cascade_tables():
    intervals = read("cascade_compare_by_seed")
    point = read("cascade_compare_point_by_seed")
    mean_point = point.groupby("variant")[["mae", "rmse"]].mean()
    avg = intervals.groupby(["mode", "level"]).mean(numeric_only=True)
    rows = []
    for mode, (name, key) in MAIN.items():
        # CF-C is supplementary in the English thesis. Its results remain in Appendix D.
        if name == "CF-C":
            continue
        p, r = mean_point.loc[key], avg.loc[(mode, .9)]
        rows.append([name, f"{p.mae:.3f}", f"{p.rmse:.3f}", cov(r.coverage), f"{r.width:.2f}",
                     f"{r.wis:.4f}", "--" if name=="CF-FLAT" else cov(r.joint_coverage)])
    booktabs("tab_cascade_compare", "lrrrrrr",
             ["Path", "MAE (yr)", "RMSE (yr)", r"Length (\%)", "Width (yr)", "WIS", r"Joint (\%)"], rows)
    rows = []
    for mode, lab in VARIANTS.items():
        r = avg.loc[(mode, .9)]
        rows.append([lab, "90.00", cov(r.coverage), cov(r.joint_coverage), f"{r.width:.2f}", f"{r.wis:.4f}"])
    for mode, lab in (("A_union_SC", "CF-A-BONF"), ("B_union_SC", "CF-B-BONF")):
        r = intervals[(intervals["mode"] == mode) & np.isclose(intervals.level, STRICT)].mean(numeric_only=True)
        rows.append([lab, "96.67", cov(r.coverage), cov(r.joint_coverage), f"{r.width:.2f}", "--"])
    booktabs("tab_cascade_sets_compare", "lrrrrr",
             ["Path", r"Layer level (\%)", r"Length (\%)", r"Joint (\%)", "Width (yr)", "WIS"], rows)
    stage = read("cascade_compare_stage")
    averages = stage.mean(numeric_only=True)
    stage_rows = [
        ("Top-label accuracy", "l1_top1_acc", "article_top1_acc", "k4_top1_acc", 100),
        ("Set coverage at 90", "l1_cov_90", "article_cov_90", "k4_cov_90", 100),
        ("Mean set size", "l1_size_90", "article_size_90", "k4_size_90", 1),
        ("Occupied fitting cells", None, "article_cells", "k4_cells", 1),
        ("Mean fitting-cell size", None, "article_mean_cell_size", "k4_mean_cell_size", 1),
        ("Fitting rows in sparse cells", None, "article_share_docs_in_cells_lt_20",
         "k4_share_docs_in_cells_lt_20", 100),
    ]
    booktabs("tab_cascade_stage", "lrrr", ["Measure", "L1 charge", "L2 article", "L2 K4"], [
        [name, *["--" if k is None else f"{averages[k]*scale:.2f}" + (r"\%" if scale == 100 else "")
                 for k in (a,b,c)]] for name,a,b,c,scale in stage_rows
    ])
    examples = read("cascade_compare_examples").groupby("case", sort=False).head(2)
    booktabs("tab_cascade_examples", "lllrrr",
             ["Example", "Article (A)", "K4 (B)", "Recorded (yr)", "A width", "B width"], [
        [lab, f"{r.true_article} / {r.pred_article}",
         f"{GROUP_LABELS[r.true_k4]} / {GROUP_LABELS[r.pred_k4]}", f"{r.y:.2f}",
         f"{r.A_width_90:.2f}", f"{r.B_width_90:.2f}"]
        for lab, r in zip("ABCD", examples.itertuples())
    ])
    by_seed = intervals[np.isclose(intervals.level, .9)].set_index(["mode", "seed"])
    ps = point.set_index(["variant", "seed"])
    rows = []
    for mode, (name, key) in MAIN.items():
        for seed in SEEDS:
            r, p = by_seed.loc[(mode, seed)], ps.loc[(key, seed)]
            rows.append([name, seed, f"{p.mae:.3f}", f"{p.rmse:.3f}", cov(r.coverage), f"{r.width:.2f}",
                         f"{r.wis:.4f}", "--" if name=="CF-FLAT" else cov(r.joint_coverage)])
    booktabs("tab_appendix_perseed", "llrrrrrr",
             ["Path", "Seed", "MAE (yr)", "RMSE (yr)", r"Length (\%)", "Width (yr)", "WIS", r"Joint (\%)"], rows)
    booktabs("tab_appendix_stage", "lrrrrrr",
             ["Seed", r"L1 acc. (\%)", r"Article acc. (\%)", r"K4 acc. (\%)", "A cells", "B cells", "C cutoffs"], [
        [int(r.seed), pct(r.l1_top1_acc), pct(r.article_top1_acc), pct(r.k4_top1_acc),
         int(r.article_cells), int(r.k4_cells), int(r.c_groups_used)] for r in stage.itertuples()
    ])
    screens = read("cascade_group_screens")
    pivot = screens.pivot(index=["stratum","screen","n_groups"], columns="mode", values="worst_coverage")
    group_name = {"severity": "K4", "charge": "Charge", "article": "Article"}
    booktabs("tab_ch4_group_screens", "llrrrrrr",
             ["Group", "Screen", "$n_g$", "FLAT", "A", "B", "A-UNION", "B-UNION"], [
        [group_name[s], int(screen) if screen else "--", int(n), *[pct(r[m]) for m in
         ("CF-FLAT", "CF-A", "CF-B", "CF-A-UNION", "CF-B-UNION")]]
        for (s, screen, n), r in pivot.iterrows()
    ])
    booktabs("tab_ch4_group_screens_c", "llrrrrrr",
             ["Group", "Screen", "$n_g$", "CP-SC", "C", "C-UNION", "C width", "C-UNION width"], [
        [group_name[s], int(screen) if screen else "--", int(n),
         *[pct(r[m]) for m in ("CP-SC", "CF-C", "CF-C-UNION")],
         *[f"{screens.loc[screens.stratum.eq(s) & screens.screen.eq(screen) & screens['mode'].eq(m), 'mean_width'].item():.2f}"
           for m in ("CF-C", "CF-C-UNION")]]
        for (s, screen, n), r in pivot.iterrows()
    ])


def hypotheses_table():
    runs = read("cascade_compare_by_seed")
    simple = runs[np.isclose(runs.level,.9)].groupby("mode").mean(numeric_only=True)
    strict = runs[np.isclose(runs.level,STRICT)].groupby("mode").mean(numeric_only=True)
    stage = read("cascade_compare_stage_summary").iloc[0]
    point = read("cascade_compare_point_summary").set_index("variant")
    flat, a, b, c = (simple.loc[m] for m in MAIN)
    envelope_names = ("A_union_SC", "B_union_SC")
    au, bu = (simple.loc[m] for m in envelope_names)
    ax, bx = (strict.loc[m] for m in envelope_names)
    af, bf = (simple.loc[m] for m in ("A_fastpath", "B_fastpath"))
    if not (min(r.wis for r in (a,b,c)) > flat.wis and a.width > flat.width and b.width > flat.width
            and stage.article_top1_acc < stage.k4_top1_acc and stage.article_size_90 > stage.k4_size_90
            and max(a.joint_coverage,b.joint_coverage,c.joint_coverage) < .90
            and min(ax.joint_coverage,bx.joint_coverage) >= .90
            and af.width > au.width and bf.width > bu.width
            and point.loc["flat", "mae"] < point.loc[["A_article", "B_punishment"], "mae"].min()):
        raise ValueError("The data no longer support the recorded hypothesis assessments.")
    booktabs("tab_ch4_hypotheses", r"@{}>{\raggedright\arraybackslash}p{.19\linewidth}>{\raggedright\arraybackslash}p{.42\linewidth}Y@{}",
             ["Claim or diagnostic", "Evidence across splits", "Assessment"], [
        ["Primary: interval efficiency", f"CF-A and CF-B have WIS {a.wis:.4f} and {b.wis:.4f} vs {flat.wis:.4f}.",
         "Unsupported under the preference rule."],
        ["Primary: joint coverage below target", f"Joint coverage is {cov(a.joint_coverage)}\\% for the article "
         f"path and {cov(b.joint_coverage)}\\% for the length-class path, below the {cov(stage.l1_top1_acc)}\\% "
         "mean charge-accuracy ceiling.", "Supported. Joint coverage is bounded by label accuracy."],
        ["Primary: no consistent point gain", f"Mean MAE is {point.loc['flat','mae']:.3f} years for CF-FLAT, "
         f"{point.loc['A_article','mae']:.3f} for CF-A and {point.loc['B_punishment','mae']:.3f} for CF-B.",
         "Supported. The small CF-B gain on seed 44 is inconclusive."],
        ["Supplementary: label difficulty", f"L2 accuracy is {cov(stage.article_top1_acc)}\\% for articles and "
         f"{cov(stage.k4_top1_acc)}\\% for K4. The sets average {stage.article_size_90:.2f} and "
         f"{stage.k4_size_90:.2f} labels.", "Supported on average. Accuracy reverses in one split."],
        ["Supplementary: label-set coverage and width", f"Ordinary length coverage is {cov(au.coverage)}\\% and {cov(bu.coverage)}\\%. "
         f"Stricter joint coverage is {cov(ax.joint_coverage)}\\% and {cov(bx.joint_coverage)}\\% at "
         f"{ax.width:.2f} and {bx.width:.2f} years. Routing adds "
         f"{af.width-au.width:.2f} and {bf.width-bu.width:.2f} years vs the ordinary envelopes.",
         "Supported for ordinary length coverage, mean stricter joint coverage and routing width. "
         "One or more splits miss the stricter joint target."],
    ], wide=True)


def primary_group_gaps_table():
    groups = read("cascade_group_screens").set_index(["stratum", "screen", "mode"]).sort_index()
    rows = []
    for stratum, screen, label in (("charge", 30, "Charge family"),
                                   ("article", 30, "Mapped article"),
                                   ("severity", 0, "Recorded length class")):
        data = groups.loc[(stratum, screen)]
        rows.append([label, *(cov(data.loc[mode, "mean_abs_gap"])
                               for mode in ("CF-FLAT", "CF-A", "CF-B"))])
    booktabs("tab_rq3_primary_gaps", "lrrr", ["Recorded group", "Direct", "Article path", "Length-class path"], rows)


def paired_table(source=DATA_DIR, output=TABLE_DIR, baseline=False):
    def load(stem):
        return pd.read_csv(source / f"{stem}.csv")

    primary = [("MSCN - SC", "WIS"), ("MSCN - Gauss", "WIS")]
    if not baseline:
        primary = [primary[0], ("MSCN - SC", "coverage_90"),
                   primary[1], ("MSCN - Gauss", "width_90")]
    sources = [
        (load("bootstrap_primary_by_seed"), primary),
        (load("bootstrap_mscn_nsc_by_seed"),
         [("MSCN - NSC","WIS"), ("MSCN - NSC","width_90"), ("MSCN - NSC","coverage_90")]),
        (load("cascade_compare_bootstrap_by_seed"),
         [(c, "WIS") for c in ("A - flat","B - flat","A - B","C - A","C - B","C - flat")] +
         [("C - A","width_90"),("C - A","coverage_90"),("B_union - A_union","width_90")]),
    ]
    rows = []
    names = {"Gauss":"GAUSS", "flat":"FLAT", "B_union":"B-UNION", "A_union":"A-UNION"}
    metric_names = {"WIS":"WIS", "width_90":"Width (yr)", "coverage_90":"Cov. (pp)"}
    for frame, pairs in sources:
        for comp, metric in pairs:
            values = frame[(frame.comparison == comp) & (frame.metric == metric)].set_index("seed")
            if not values.index.is_unique or set(values.index) != set(SEEDS):
                raise ValueError(f"Incomplete paired comparison: {comp}, {metric}")
            scale = 100 if metric == "coverage_90" else 1
            name = " -- ".join(names.get(x, x) for x in comp.split(" - "))
            digits = 3 if baseline or metric != "WIS" else 5
            rows.append([name, metric_names[metric], f"{scale*values.mean_diff.mean():+.{digits}f}",
                         *[f"[{scale*values.loc[s,'ci_lo']:+.{digits}f}, {scale*values.loc[s,'ci_hi']:+.{digits}f}]"
                           for s in SEEDS]])
    booktabs("tab_ch4_paired", "@{}llrrrr@{}", ["Contrast","Measure","Mean", *map(str, SEEDS)], rows,
             output=output)


if __name__ == "__main__":
    reference_tables()
    ranking_tables()
    cascade_tables()
    paired_table()
    primary_group_gaps_table()
    hypotheses_table()
