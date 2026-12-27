"""Render the remaining Chapter 4 and Appendix E vector figures."""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd

from common import (
    DATA_DIR, GROUP_LABELS, MODEL_LABELS, SEEDS, load_primary,
)
from evaluation.reference_diagnostics import bounds_for_seed
from figures.point import make as point_figure
from figures.style import BLUE, METHOD_COLOURS, ORANGE, PATH_COLOURS, SLATE, TEAL, WIDTH, save


FIGURE_METHODS = {
    "SC": "Split conformal", "NSC": "Normalized split conformal",
    "MSC": "Mondrian split conformal", "MSCN": "Mondrian normalized\nsplit conformal",
    "CQR": "Conformalized quantile regression", "CQR-M": "Mondrian conformalized\nquantile regression",
    "Gauss": "Gaussian band", "MAE-band": "Constant-MAE band",
    "MSC-true": "Mondrian (recorded group)",
}
FIGURE_MODELS = {
    "cnn_bag": "Bagged CNN", "cnn_small": "Small CNN", "lgbm": "LightGBM",
    "ens_3way": "Three-model mean", "ridge_stack": "Ridge stack", "ens_bucket": "Length-group corrected mean",
}

MAIN = {
    "flat_MSCN": "Direct", "A_top1_MSCN": "Article path", "B_top1_MSCN": "Length-class path",
    "C_top1_AC": "Article-conditional path",
}
MARKERS = ("o", "s", "^", "D", "v", "P", "x", "+")
DEPLOYABLE = ("SC", "NSC", "MSC", "MSCN", "CQR")
REFERENCE = ("MAE-band", "Gauss")


def read(stem):
    return pd.read_csv(DATA_DIR / f"{stem}.csv")


def canvas(height, rows=1, cols=1):
    return plt.subplots(rows, cols, figsize=(WIDTH, height), layout="constrained")


def grid(ax, axis="y"):
    ax.grid(axis=axis, color="0.87", linewidth=.65)


def calibration():
    curves = read("interval_metrics_all_levels").groupby(["method", "level"]).coverage.mean()
    fig, (ax, detail) = plt.subplots(
        2, 1, figsize=(WIDTH, 5.15), sharex=True, layout="constrained",
        gridspec_kw={"height_ratios": [1.35, 1]},
    )
    ax.plot([47, 100], [47, 100], color="0.47", linestyle=":", label="Nominal target")
    detail.axhline(0, color="0.47", linestyle=":", linewidth=.9)
    for i, method in enumerate((*DEPLOYABLE, *REFERENCE)):
        observed = curves.loc[method]
        colour = METHOD_COLOURS[method]
        style = {"marker": MARKERS[i], "ms": 4.3, "lw": 1.0, "color": colour,
                 "mfc": "white" if i % 2 == 0 else colour}
        ax.plot(100 * observed.index, 100 * observed,
                ls="--" if method in REFERENCE else "-", label=FIGURE_METHODS[method], **style)
        if method in DEPLOYABLE:
            detail.plot(100 * observed.index, 100 * (observed - observed.index), **style)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, loc="outside upper center", frameon=False,
               fontsize=9, columnspacing=1.0, handlelength=1.65)
    ax.set(ylabel="Observed coverage (%)", xlim=(47, 101), ylim=(45, 101))
    detail.set(ylabel="Conformal gap (pp)", xlabel="Nominal coverage (%)",
               xticks=[50, 80, 85, 90, 95, 99])
    grid(ax)
    grid(detail)
    save(fig, "fig02_coverage_vs_nominal")


def width_score():
    selected = (*DEPLOYABLE, *REFERENCE)
    rows = read("cp_primary_90_by_seed").query("method in @selected")
    fig, axes = canvas(3.5, cols=2)
    means = rows.groupby("method")[["width_90", "wis"]].mean().sort_values("wis")
    for ax, metric, xlab in zip(axes, ("width_90", "wis"), ("Mean width (years)", "Six-level WIS (years)")):
        for i, m in enumerate(means.index):
            values = rows.loc[rows.method.eq(m), metric]
            ax.hlines(i, values.min(), values.max(), color=METHOD_COLOURS[m], lw=1.35)
            ax.scatter(means.loc[m, metric], i, marker="o", color=METHOD_COLOURS[m], s=20, zorder=3)
        ax.set(xlabel=xlab, yticks=range(len(means)), yticklabels=[FIGURE_METHODS[m] for m in means.index])
        ax.invert_yaxis()
        grid(ax, "x")
    axes[0].tick_params(axis="y", labelsize=8)
    axes[1].tick_params(axis="y", labelleft=False)
    save(fig, "fig03_width_wis")


def utility():
    """Compare the study's calibration screen and narrow-and-covered rates."""
    selected = (*REFERENCE, *DEPLOYABLE)
    coverage = read("cp_primary_90_by_seed").groupby("method").coverage_90.mean()
    narrow = read("reference_utility").groupby("method").usable_rate_le_3.mean()
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 3.9), layout="constrained")
    y = np.arange(len(selected))
    left.axvspan(-1, 1, color="#E4F2F0", label="Within 1 pp")
    for i, method in enumerate(selected):
        gap = 100 * coverage[method] - 90
        passes = abs(gap) <= 1
        left.scatter(gap, i, color=BLUE if passes else SLATE, marker="o" if passes else "x", zorder=3)
        right.barh(i, 100 * narrow[method], color=TEAL if passes else "#D2D8DE", height=.55)
        right.text(100 * narrow[method] + 1, i, f"{100*narrow[method]:.1f}%", va="center", fontsize=8)
    left.axvline(0, color=".4", ls="--", lw=.8)
    left.set(yticks=y, yticklabels=[FIGURE_METHODS[m] for m in selected], xlabel="Coverage gap (pp)")
    left.tick_params(axis="y", labelsize=8)
    left.invert_yaxis()
    right.set(yticks=y, yticklabels=[], ylim=left.get_ylim(), xlim=(0, 100), xlabel="Narrow and covered (%)")
    right.set_title("Teal = passes\ncalibration screen", fontsize=8)
    left.set_title("90% target\nOne-point tolerance", fontsize=8)
    save(fig, "fig_rev3_usefulness")


def miss_direction():
    source = read("reference_groups").query("grouping == 'recorded'")
    means = source[source.method.isin(("SC", "MSCN"))].groupby(
        ["method", "group"])[["below", "above"]].mean() * 100
    indexes = np.arange(len(GROUP_LABELS))
    fig, axes = canvas(3.5, cols=2)
    for ax, m in zip(axes, ("SC", "MSCN")):
        values = means.loc[m].reindex(GROUP_LABELS)
        ax.bar(indexes, values.below, color=BLUE, label="Below lower bound")
        ax.bar(indexes, values.above, bottom=values.below, color="#F4C69E",
               edgecolor=ORANGE, hatch="///", label="Above upper bound")
        ax.set(title=FIGURE_METHODS[m], xticks=indexes, xticklabels=list(GROUP_LABELS.values()),
               ylim=(0, max(25, np.ceil(means.sum(axis=1).max() / 5) * 5)))
        ax.tick_params(axis="x", labelrotation=25)
        grid(ax)
    axes[0].set_ylabel("Test decisions (%)")
    axes[0].legend(frameon=False, fontsize=10, loc="upper left")
    axes[0].tick_params(axis="y", labelsize=8)
    axes[1].tick_params(axis="y", labelleft=False)
    fig.supxlabel("Recorded sentence-length group", fontsize=11)
    save(fig, "fig_round2_miss_direction")


def rank_heatmap():
    panel = read("rq2_cells_90")
    order = [(seed, model) for seed in SEEDS for model in MODEL_LABELS]
    methods = ("MSCN", "NSC", "MSC", "CQR", "SC")
    rank = panel.pivot(index=["split", "model"], columns="method", values="rank_wis")
    matrix = rank.reindex(index=order, columns=methods).to_numpy()
    fig, ax = canvas(6.75)
    ranks = ListedColormap(("#E4F2F0", "#A7D8D0", "#69B4B0", "#257D88", "#124658"))
    ax.imshow(matrix, cmap=ranks, vmin=.5, vmax=5.5, aspect="auto", interpolation="none")
    for row, col in np.ndindex(matrix.shape):
        value = int(matrix[row, col])
        ax.text(col, row, str(value), ha="center", va="center",
                color="white" if value >= 4 else "black")
    for start in range(len(MODEL_LABELS), len(order), len(MODEL_LABELS)):
        ax.axhline(start - .5, color="white", lw=2.5)
    ax.set(xticks=range(len(methods)), xticklabels=[FIGURE_METHODS[m] for m in methods],
           yticks=range(len(order)), yticklabels=[f"{s} · {FIGURE_MODELS[m]}" for s, m in order],
           xlabel="Interval method")
    ax.tick_params(length=0, axis="y", labelsize=8)
    ax.tick_params(axis="x", labelrotation=40, labelsize=8)
    for label in ax.get_xticklabels():
        label.set_ha("right")
    save(fig, "fig04_rank_heatmap")


def recorded_groups():
    groups = read("reference_groups").query("seed == 42 and grouping == 'recorded'")
    fig, ax = canvas(4.15)
    indexes = np.arange(len(GROUP_LABELS))
    for method, shift, marker in (("SC", -.16, "o"), ("MSCN", 0, "s"), ("MSC-true", .16, "^")):
        values = groups.set_index(["method", "group"]).loc[method].reindex(GROUP_LABELS)
        ax.errorbar(indexes + shift, 100 * values.coverage, marker=marker, ls="none",
                    color=METHOD_COLOURS[method], mfc="white", capsize=3,
                    yerr=100 * np.maximum(0, [values.coverage - values.wilson_lo,
                                             values.wilson_hi - values.coverage]),
                    label=FIGURE_METHODS[method])
    ax.axhline(90, ls="--", color=".5")
    ax.set(xlabel="Recorded sentence-length group", ylabel="Coverage (%)",
           xticks=indexes, xticklabels=list(GROUP_LABELS.values()))
    ax.legend(ncol=1, loc="lower center", bbox_to_anchor=(.5, 1.01), frameon=False)
    grid(ax)
    save(fig, "fig05_group_coverage")


def error_deciles():
    source = read("reference_deciles")
    means = source.groupby(["method", "error_decile"]).coverage.mean()
    fig, ax = canvas(2.85)
    for i, method in enumerate(("MAE-band", "Gauss", "SC", "MSCN")):
        r = means.loc[method]
        ax.plot(r.index, 100*r, color=METHOD_COLOURS[method], marker=MARKERS[i],
                ls="-" if i > 1 else "--", lw=1, label=FIGURE_METHODS[method])
    ax.set(xlabel="Absolute point error decile (10 = largest)", ylabel="Coverage (%)",
           xticks=range(1, 11), ylim=(-3, 103))
    ax.legend(frameon=False, fontsize=8, ncol=1, loc="lower left")
    grid(ax)
    save(fig, "fig06_error_decile")


def example_intervals():
    d = load_primary()[42]
    g, y = d["g_te"], d["y_te"]
    selected, = np.flatnonzero(np.isclose(y, 210 / 360) & (np.abs(g - .616) < .0005))
    examples = (selected, np.argmax(np.abs(y - g)))
    bounds = bounds_for_seed(d)
    methods = ("MAE-band", "Gauss", "SC", "MSCN")
    fig, axes = canvas(3.4, cols=2)
    for panel, (ax, case, title) in enumerate(zip(axes, examples, ("Running decision", "Largest point error"))):
        for i, method in enumerate(methods):
            lo, hi = bounds[method]
            colour = METHOD_COLOURS[method]
            ax.hlines(i, lo[case], hi[case], lw=1.9, color=colour)
            ax.scatter([lo[case], hi[case]], [i, i], s=13, color=colour)
        ax.axvline(y[case], color=".20", lw=1.15, label="Recorded")
        ax.axvline(g[case], color=TEAL, ls="--", lw=1.15, label="Point")
        ax.tick_params(axis="y", labelsize=8)
        ax.set(title=title, xlabel="Sentence length (years)", yticks=range(len(methods)),
               yticklabels=[FIGURE_METHODS[m] for m in methods], ylim=(3.55, -.55))
        if panel:
            ax.tick_params(axis="y", labelleft=False)
            ax.legend(frameon=False, loc="upper right")
        grid(ax, "x")
    save(fig, "fig07_example_intervals")


def budgets():
    source = read("rq2_budget_pairs")
    fig, axes = canvas(3.35, cols=2)
    for ax, key, title in zip(axes, ("cal_size", "nested_frac"),
                             ("Half minus full", "70% minus 30% fit")):
        for level, marker in ((.90, "o"), (.95, "s")):
            r = source[source.source.eq(key) & np.isclose(source.level, level)]
            ax.scatter(r.delta_width, 100*r.delta_coverage, marker=marker,
                       facecolor="white" if level == .90 else ORANGE,
                       edgecolor=BLUE if level == .90 else ORANGE,
                       linewidth=.9, s=34, label=f"{level:.0%} target")
        ax.axhline(0, color=".55", linewidth=.8)
        ax.axvline(0, color=".55", linewidth=.8)
        ax.set(title=title, xlabel="Change in width (years)", xlim=(-.25,.22), ylim=(-1.35,1.35))
        grid(ax)
    axes[0].set_ylabel("Change in coverage (pp)")
    axes[0].tick_params(axis="y", labelsize=8)
    axes[1].tick_params(axis="y", labelleft=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, frameon=False, loc="outside upper center")
    save(fig, "fig08_budget_sensitivity")


def cascade_point():
    names = {"flat": "Direct", "A_article": "Article path", "B_punishment": "Length-class path"}
    points = read("cascade_compare_point_by_seed")
    fig, axes = canvas(2.6, cols=2)
    for ax, metric in zip(axes, ("mae", "rmse")):
        for i, (name, label) in enumerate(names.items()):
            values = points.loc[points.variant.eq(name), metric]
            colour = PATH_COLOURS[i]
            ax.hlines(i, values.min(), values.max(), lw=1.35, color=colour)
            ax.scatter(values.mean(), i, color=colour, s=22, zorder=3)
        ax.set(xlabel=f"{metric.upper()} (years)", yticks=range(len(names)),
               yticklabels=list(names.values()), ylim=(2.45, -.45))
        grid(ax, "x")
    axes[0].tick_params(axis="y", labelsize=8)
    axes[1].tick_params(axis="y", labelleft=False)
    save(fig, "fig09_cascade_point")


def cascade_length():
    source = read("cascade_compare_by_seed").query("level == 0.90")
    fig, ax = canvas(3.1)
    for i, (mode, label) in enumerate(MAIN.items()):
        r = source.loc[source["mode"].eq(mode)]
        ax.scatter(r.width, 100*r.coverage, marker=MARKERS[i], s=32, facecolor="white",
                   edgecolor=PATH_COLOURS[i], label=label)
        ax.scatter(r.width.mean(), 100*r.coverage.mean(), marker=MARKERS[i], s=44,
                   color=PATH_COLOURS[i], zorder=4)
    ax.axhline(90, color=".55", linestyle="--")
    ax.set(xlabel="Mean 90% interval width (years)", ylabel="Length coverage (%)")
    ax.legend(frameon=False, ncol=2)
    grid(ax)
    save(fig, "fig10_cascade_mscn")


def cascade_stages():
    stage = read("cascade_compare_stage_summary").iloc[0]
    levels = ("Charge", "Article", "Length\nclass")
    indexes = np.arange(3)
    fig, axes = canvas(3.4, cols=2)
    ax = axes[0]
    ax.bar(indexes-.17, 100*stage[["l1_top1_acc", "article_top1_acc", "k4_top1_acc"]],
           width=.34, color=BLUE, label="Top label")
    ax.bar(indexes+.17, 100*stage[["l1_cov_90", "article_cov_90", "k4_cov_90"]],
           width=.34, color="#F4C69E", edgecolor=ORANGE, hatch="///", label="Label set")
    ax.set(ylabel="Label inclusion (%)", ylim=(0, 110))
    ax.legend(frameon=False, fontsize=10, loc="upper left", ncol=2)
    axes[1].bar(indexes, stage[["l1_size_90", "article_size_90", "k4_size_90"]],
                color=TEAL, width=.53)
    axes[1].set(ylabel="Mean labels per decision", ylim=(0, 3))
    for ax in axes:
        ax.set(xticks=indexes, xticklabels=levels)
        grid(ax)
    save(fig, "fig11_cascade_stage")


def cascade_joint():
    source = read("cascade_compare_by_seed")
    mean = source.groupby(["mode", "level"])[["width", "joint_coverage"]].mean()
    pathways = (("A_top1_MSCN", "A_union_SC", "A_fastpath", "Article path"),
                ("B_top1_MSCN", "B_union_SC", "B_fastpath", "Length-class path"))
    strict = 1 - .1 / 3
    fig, ax = canvas(3.35)
    for (base, union, route, label), marker, shade in zip(pathways, ("o", "s"), (BLUE, ORANGE)):
        r = mean.loc[[(base,.9), (union,.9)]]
        s = mean.loc[union].iloc[np.flatnonzero(np.isclose(mean.loc[union].index, strict))[0]]
        ax.plot([*r.width, s.width], [*r.joint_coverage.mul(100), s.joint_coverage*100],
                color=shade, marker=marker, lw=1.2, label=label)
        routed = mean.loc[(route,.9)]
        ax.scatter(routed.width, routed.joint_coverage*100, marker=marker,
                   edgecolor=shade, facecolor="white", s=55, zorder=3)
    ax.axhline(90, color=".6", ls="--", lw=1)
    ax.scatter([], [], marker="o", edgecolor=".2", facecolor="white", label="Candidate routing")
    ax.set(xlabel="Mean length interval width (years)", ylabel="Joint coverage (%)")
    ax.legend(frameon=False, loc="lower right")
    grid(ax)
    save(fig, "fig12_cascade_joint")


if __name__ == "__main__":
    for draw in (point_figure, calibration, width_score, utility, miss_direction, rank_heatmap,
                 recorded_groups, error_deciles, example_intervals, budgets, cascade_point,
                 cascade_length, cascade_stages, cascade_joint):
        draw()
