"""Generate the English Chapter 3 process figures for the supervisor revision."""

from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

OUT = Path(__file__).resolve().parent
COLOURS = {"start": "#d6eaf5", "process": "#ffffff", "io": "#f9ebcf",
           "store": "#e3f1e9", "decision": "#eee4f2"}
INK = "#24313b"


def symbol(ax, kind, x, y, width, height):
    left, bottom = x - width / 2, y - height / 2
    right, top = left + width, bottom + height
    style = dict(facecolor=COLOURS[kind], edgecolor=INK, linewidth=1.0)
    if kind == "start":
        patch = FancyBboxPatch((left, bottom), width, height,
                               boxstyle=f"round,pad=0,rounding_size={min(.19, height / 2)}", **style)
    elif kind == "process":
        patch = Rectangle((left, bottom), width, height, **style)
    elif kind == "io":
        shift = min(width * .12, .27)
        patch = Polygon([(left, bottom), (right-shift, bottom),
                         (right, top), (left+shift, top)], **style)
    elif kind == "decision":
        patch = Polygon([(left, y), (x, top), (right, y), (x, bottom)], **style)
    else:
        rim = height * .29
        ax.add_patch(Ellipse((x, bottom + rim / 2), width, rim, **style))
        ax.add_patch(Rectangle((left, bottom + rim / 2), width, height-rim, **style))
        ax.plot([left+.025, right-.025], [bottom + rim / 2]*2,
                color=COLOURS[kind], lw=2, solid_capstyle="butt")
        patch = Ellipse((x, top-rim/2), width, rim, **style)
    ax.add_patch(patch)


def arrow(ax, start, end):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=10,
                                color=INK, linewidth=1, shrinkA=0, shrinkB=0))


def chart(file, rows, links=None):
    gap, width, margin = .80, 5.83, .10
    figure_height = margin * 2 + gap * len(rows) + .77
    fig = plt.figure(figsize=(width, figure_height))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(0, figure_height))
    ax.set_axis_off()
    centres = {}
    text_boxes = []
    for row_index, row in enumerate(rows):
        count = len(row)
        cell = (width - .24) / count
        y = figure_height - margin - gap * (row_index + .5)
        for index, (key, kind, caption) in enumerate(row):
            x = .12 + cell * (index + .5)
            w = min(cell-.14, 4.35 if kind != "decision" else 3.45)
            h = .65 if kind == "decision" else (.70 if caption.count("\n") >= 2 else .51)
            centres[key] = (x, y, h)
            symbol(ax, kind, x, y, w, h)
            text = ax.text(x, y - (.045 if kind == "store" else 0), caption,
                           ha="center", va="center", color=INK, fontsize=9, linespacing=1.05)
            text_boxes.append((text, w - (.28 if kind == "io" else .10), h))
    if links is None:
        links = [(a[0][0], b[0][0], "") for a, b in zip(rows, rows[1:])]
    for source, target, label in links:
        x, y, height = centres[source]
        x2, y2, height2 = centres[target]
        start, end = (x, y - height / 2), (x2, y2 + height2 / 2)
        arrow(ax, start, end)
        if label:
            ax.text((x+x2)/2, (start[1]+end[1])/2 + .075, label, fontsize=10,
                    color=INK, ha="center", va="bottom")
    legend = [("start", "Start/end"), ("process", "Process"), ("io", "Input/output"),
              ("store", "Saved data"), ("decision", "Decision"), (None, "Flow")]
    cell = 1.65
    for index, (kind, label) in enumerate(legend):
        x = .50 + (index % 3) * cell
        y = .46 if index < 3 else .20
        if kind:
            symbol(ax, kind, x, y, .24, .15)
        else:
            arrow(ax, (x-.10, y), (x+.13, y))
        ax.text(x+.17, y, label, fontsize=10, va="center", color=INK)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for text, max_width, max_height in text_boxes:
        bounds = text.get_window_extent(renderer)
        if bounds.width / fig.dpi > max_width or bounds.height / fig.dpi > max_height:
            raise ValueError(f"{file}: text exceeds its symbol: {text.get_text()!r}")
    fig.savefig(OUT / (file + ".pdf"))
    plt.close(fig)


def line(*items):
    return [[(str(index), kind, caption)] for index, (kind, caption) in enumerate(items)]


def research_overview():
    """Show the comparisons and the inputs reused in RQ3."""
    width, height = 5.83, 8.03
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()
    labels = []

    def box(x, y, w, h, caption, kind="process", bold=False):
        symbol(ax, kind, x, y + h / 2, w, h)
        label = ax.text(x, y + h / 2 - (.045 if kind == "store" else 0), caption,
                        ha="center", va="center", color=INK, fontsize=9.4 if bold else 10,
                        fontweight="bold" if bold else "normal", linespacing=1.12)
        labels.append((label, w - (.34 if kind == "io" else .12), h))

    left, middle, right = 1.47, width / 2, 4.36
    column = 2.66
    box(middle, .06, 5.42, .76,
        "Shared archive: 22,343 decisions across three splits\nSeparate fitting, calibration and held-out test data", "store")
    arrow(ax, (middle, .82), (left, 1.11))
    arrow(ax, (middle, .82), (right, 1.11))

    box(left, 1.11, column, 1.06, 'RQ1  How wide must intervals\nbe for fixed point predictions\nto approach nominal coverage,\nand where does 90% coverage\nfall short by recorded K4 group?', bold=True)
    box(right, 1.11, column, 1.06, 'RQ2  Which of five conformal\nmethods most consistently\nminimizes WIS across six\npoint models and three splits?', bold=True)
    box(left, 2.34, column, .70,
        "Fixed PM-BLEND estimates\nBL-MAE, BL-GAUSS\nand conformal intervals")
    box(right, 2.34, column, .70,
        "Five conformal methods\nSix point models\nSeparate budget checks")
    box(left, 3.21, column, .72,
        "Coverage, width and WIS\nCoverage by recorded K4\nand among the largest errors", "io")
    box(right, 3.21, column, .72,
        "WIS ranks and wins\nRank agreement\nCoverage and width by budget", "io")
    for x in (left, right):
        arrow(ax, (x, 2.17), (x, 2.34))
        arrow(ax, (x, 3.04), (x, 3.21))
        arrow(ax, (x, 3.93), (x, 4.56))
    for x, label in ((left, "Reuse PM-BLEND\npoint estimates"),
                     (right, "Use CP-MSCN\nfor length calibration")):
        ax.text(x, 4.24, label, ha="center", va="center", color=INK, fontsize=10,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})

    box(middle, 4.56, 5.42, .71, 'RQ3  How do predicted labels change WIS and 90% width\nwhen the direct estimate already uses recorded\ncharge and article features?', bold=True)
    arrow(ax, (left, 5.27), (left, 5.48))
    arrow(ax, (right, 5.27), (right, 5.48))
    box(left, 5.48, column, 1.13,
        "CF-FLAT\nKeep the base estimate\nand calibrate the interval.")
    box(right, 5.48, column, 1.13,
        "CF-A and CF-B predict charge\nPredict article or length class.\nAdjust the base estimate.\nSupplementary checks: article\ncutoffs, label sets, stricter\ntargets and routing.")
    arrow(ax, (left, 6.61), (left, 6.82))
    arrow(ax, (right, 6.61), (right, 6.82))
    box(middle, 6.82, 5.42, .73,
        "Compare WIS and group calibration\nCheck width, point accuracy, length coverage\nand joint coverage where applicable", "io")

    for x, kind, caption in ((.33, "store", "Saved inputs"), (1.78, "process", "Comparison"),
                             (3.23, "io", "Evaluation output")):
        symbol(ax, kind, x, 7.84, .23, .14)
        ax.text(x + .17, 7.84, caption, va="center", color=INK, fontsize=10)
    arrow(ax, (4.86, 7.84), (5.10, 7.84))
    ax.text(5.16, 7.84, "Flow", va="center", color=INK, fontsize=10)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for label, max_width, max_height in labels:
        bounds = label.get_window_extent(renderer)
        if bounds.width / fig.dpi > max_width or bounds.height / fig.dpi > max_height:
            raise ValueError(f"sv_overview: text exceeds its symbol: {label.get_text()!r}")
    fig.savefig(OUT / "sv_overview.pdf")
    plt.close(fig)


def main():
    chart("sv_journey", [
        [("a","start","Start with published judgments")],
        [("b","store","Indo-Law archive: 22,630 annotated XML files")],
        [("c","process","Parse file keys, outcomes and selected text sections")],
        [("d","decision","Pass cleaning rules?")],
        [("e","io","Excluded records\nand reason"),("f","process","Convert days to years; label\ncharge, article and length")],
        [("g","store","Clean corpus: 22,343 decisions")],
        [("h","start","End: corpus ready for partitioning")],
    ], [("a","b",""),("b","c",""),("c","d",""),("d","e","No"),("d","f","Yes"),("f","g",""),("g","h","")])
    chart("sv_partitions", [
        [("a","start","Start with the cleaned corpus")],
        [("b","process","Repeat a stratified outer split for each seed\nusing the recorded length group")],
        [("c","store","Training (17,874)"),("d","store","Calibration (2,234)"),("e","store","Test (2,235)")],
        [("f","process","Fit base models"),("g","process","Stratify and halve\ncalibration"),("h","process","Hold outcomes\nfor scoring")],
        [("f1","io","Saved base\npredictions"),("i","store","Fitting half\n1,117 cases\nFit adjustments"),
         ("j","store","Conformal half\n1,117 cases\nSet cutoffs"),("h1","io","Held-out\ntest inputs")],
        [("k","start","End: evaluate fixed cutoffs on the test set")],
    ], [("a","b",""),("b","c",""),("b","d",""),("b","e",""),("c","f",""),("d","g",""),("e","h",""),("f","f1",""),("g","i",""),("g","j",""),("h","h1",""),("f1","k",""),("i","k",""),("j","k",""),("h1","k","")])
    chart("sv_point_interval", [
        [("a","start","Start with one completed judgment")],
        [("b","io","Selected judgment text and extracted metadata")],
        [("c","process","CNNs use section features\nand predict length"),("d","process","Boosted trees use text\ncounts to predict length")],
        [("e","store","Three stored base predictions and archived metadata")],
        [("f","process","Fit ridge and class heads; average estimates")],
        [("g","io","Fixed reference point estimate in years")],
        [("h","process","Score errors on conformal cases and set a cutoff")],
        [("i","io","Apply the cutoff to produce lower and upper bounds")],
        [("j","start","End: evaluate point estimate and interval on test")],
    ], [("a","b",""),("b","c",""),("b","d",""),("c","e",""),("d","e",""),("e","f",""),("f","g",""),("g","h",""),("h","i",""),("i","j","")])
    chart("sv_cascade", [
        [("a","start","Start with the same base length estimate")],
        [("b","decision","Use a staged path?")],
        [("c","process","Direct: keep the base estimate"),("d","process","Predict charge family and then\nan article or length class")],
        [("e","process","Use the standard\nconformal length cutoff"),("f","process","Apply the fitted offset for each path\nand calibrate candidate intervals")],
        [("g","io","Direct interval"),("h","io","Single-label interval or envelope\nover retained label paths")],
        [("i","start","End: compare length and applicable layer coverage")],
    ], [("a","b",""),("b","c","No"),("b","d","Yes"),("c","e",""),("d","f",""),("e","g",""),("f","h",""),("g","i",""),("h","i","")])
    research_overview()
    chart("sv_rq1",line(("start","Start RQ1 with one split"),
         ("store","Load reference point predictions and frozen partitions"),
         ("process","Build MAE and Gaussian bands and conformal intervals"),
         ("process","Score the same held-out cases at the stated levels"),
         ("process","Check recorded length groups and largest point errors"),
         ("io","Point error, coverage, width, WIS and practical width"),
         ("start","End: repeat across splits and assess the RQ1 hypothesis")))
    chart("sv_rq2",line(("start","Start RQ2 with the six point models"),
         ("store","Load predictions on all three split manifests"),
         ("process","Apply five conformal methods per model and split"),
         ("process","Rank six-level WIS and compare rank agreement"),
         ("process","Match archived budget rows for coverage and width"),
         ("io","Method ranking, rank agreement and budget differences"),
         ("start","End: assess the RQ2 hypothesis")))
    chart("sv_rq3",line(("start","Start RQ3 with the direct reference"),
         ("store","Load frozen center, label probabilities and partitions"),
         ("process","Compare direct, article and length-class paths"),
         ("process","Supplementary: article cutoffs, label sets,\nstricter targets and routing"),
         ("process","Check point error, length and group coverage,\nand applicable joint coverage"),
         ("io","Length and joint coverage, width and WIS"),
         ("start","End: assess the primary preference rule\nand supplementary hypotheses")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    OUT = args.out
    OUT.mkdir(parents=True, exist_ok=True)
    main()
