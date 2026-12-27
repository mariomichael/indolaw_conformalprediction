"""Rebuild revised Chapter 1 and 3 data figures using frozen research inputs."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import ARCHIVE, GROUP_LABELS, load_primary
from figures.style import WIDTH, BLUE, ORANGE, TEAL, save
from figures.render import FIGURE_METHODS


def article_distribution():
    charges = pd.read_csv(ARCHIVE["charge_labels"], usecols=["doc_id", "sub", "days"])
    articles = pd.read_csv(ARCHIVE["article_labels"], usecols=["doc_id", "primary_label"], dtype={"primary_label": str})
    ids = pd.read_csv(ARCHIVE["outer_splits"] / "split_seed42.csv", usecols=["doc_id"])
    joined = ids.merge(charges, on="doc_id", how="left").merge(articles, on="doc_id", how="left")
    fig, ax = plt.subplots(figsize=(WIDTH, 3.1), layout="constrained")
    for article, current, label, n, color, style, expected in (
        ("363", "477", "Aggravated theft", 1240, BLUE, "-", [.75, 3.]),
        ("365", "479", "Theft with violence", 585, ORANGE, "--", [480/360, 6.]),
    ):
        selected = joined.loc[joined["sub"].eq("pencurian") & joined.primary_label.eq(article), "days"]
        assert len(selected) == n and selected.notna().all()
        years = np.sort(selected.to_numpy() / 360)
        quantiles = np.quantile(years, [.1, .9])
        np.testing.assert_allclose(quantiles, expected)
        ax.step(np.r_[0, years], np.r_[0, 100*np.arange(1, n+1)/n], where="post", color=color, ls=style,
                label=f"{label} ({n:,})\nFormer Art. {article}, current Art. {current}")
        ax.scatter(quantiles, [10, 90], color=color, s=16)
    ax.set(xlabel="Recorded sentence length (years)", ylabel="Decisions at or below (%)", ylim=(0, 103))
    ax.set_xlim(left=0)
    ax.grid(axis="y", alpha=.25)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    save(fig, "fig_ch1_article_distributions")


def error_tail():
    errors = [np.sort(np.abs(d["y_te"]-d["g_te"]) / np.abs(d["y_te"]-d["g_te"]).mean()) for d in load_primary().values()]
    x = np.unique(np.r_[0, *errors])
    y = 100 * np.mean([(len(e)-np.searchsorted(e,x,side="right"))/len(e) for e in errors], axis=0)
    fig, ax = plt.subplots(figsize=(WIDTH, 3.05), layout="constrained")
    ax.step(x,y,where="post",color=BLUE)
    for threshold in (1,2,3):
        share = 100*np.mean([(e > threshold).mean() for e in errors])
        ax.vlines(threshold,0,share,linestyles="--",color=".5")
        ax.scatter(threshold,share,color=ORANGE,s=18)
    ax.set(xlim=(0,9),ylim=(0,102),xlabel="Error threshold (times the split mean absolute error)",ylabel="Test errors above threshold (%)")
    ax.yaxis.label.set_size(10)
    ax.grid(axis="y",alpha=.25)
    save(fig,"fig_ch1_point_error_tail")


def hypothetical_example():
    """Illustrate the same authored synthetic example with a recorded guide."""
    recorded = np.array([1., 3., 5.])
    estimates = np.array([1.8, 3.2, 4.2])
    mae = np.abs(recorded - estimates).mean()
    center = estimates[1]
    rows = [2, 1, 0]
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 3.1), layout="constrained")
    left.axvline(recorded.mean(), color=".5", ls="--", label="Mean-only baseline")
    left.hlines(rows, recorded, estimates, color=".55")
    left.scatter(recorded, rows, color=".2", marker="s", label="Recorded")
    left.scatter(estimates, rows, color=BLUE, marker="o", label="Prediction")
    left.set(xlim=(.65, 5.35), ylim=(-.65, 2.65), yticks=rows, yticklabels=["Case A", "Case B", "Case C"],
             xlabel="Sentence length (years)", title="(a) Point predictions")
    left.legend(loc="upper center", bbox_to_anchor=(.5, -.32), ncols=1, fontsize=8, frameon=False)
    right.axvline(recorded[1], color=".2", ls=":", label="Recorded (3 years)")
    right.scatter(center, 2, color=BLUE)
    right.errorbar(center, 1, xerr=mae, fmt="s", color=TEAL, capsize=4)
    right.errorbar(center, 0, xerr=[[center-1.1], [5.3-center]], fmt="D", color=ORANGE, capsize=4)
    right.set(xlim=(.65, 5.5), ylim=(-.65, 2.65), yticks=rows,
              yticklabels=["Point only", "MAE band", "90% conformal\ninterval"], xlabel="Sentence length (years)", title="(b) Case B reports")
    right.legend(loc="upper center", bbox_to_anchor=(.5, -.32), fontsize=8, frameon=False)
    for ax in (left, right):
        ax.tick_params(axis="y", labelsize=8, length=0)
        ax.grid(axis="x", alpha=.22)
    save(fig, "fig_point_mae_example")


def cleaning():
    report = json.loads((ARCHIVE["cleaning_report"]).read_text(encoding="utf-8"))["cleaning"]
    names = ["Parse XML", "Unique identifier", "Valid target", "Normalize text", "At least 20 tokens", "Unique selected text", "30-year cap"]
    first = report["initial_rows"]
    steps = report["steps"]
    remaining = [first,steps[0]["remaining"],steps[1]["remaining"],steps[1]["remaining"],*[step["remaining"] for step in steps[2:]]]
    removed = [0,steps[0]["removed"],steps[1]["removed"],0,*[step["removed"] for step in steps[2:]]]
    assert remaining[-1] == 22343 and sum(removed) == 287
    fig,(left,right) = plt.subplots(1,2,figsize=(WIDTH,3.2),layout="constrained",gridspec_kw={"width_ratios":[1.3,1]})
    y=np.arange(len(names))
    left.barh(y,remaining,color=BLUE)
    left.set(yticks=y,yticklabels=names,xlim=(0,27000),xlabel="Records remaining")
    left.tick_params(axis="y",labelsize=9)
    left.invert_yaxis()
    right.barh(y,removed,color=ORANGE)
    right.set(yticks=y,yticklabels=[],xlim=(0,max(removed)*1.27),xlabel="Records removed",ylim=left.get_ylim())
    for i,(r,m) in enumerate(zip(remaining,removed)):
        left.text(r+350,i,f"{r:,}",va="center",fontsize=8)
        right.text(m+3,i,str(m),va="center",fontsize=8)
    save(fig,"fig_ch3_cleaning")


def intervals():
    d=load_primary()[42]
    selected,=np.flatnonzero(np.isclose(d["y_te"],210/360) & (np.abs(d["g_te"]-.616)<.0005))
    methods=("SC","NSC","MSC","MSCN","CQR","CQR-M")
    fig,ax=plt.subplots(figsize=(WIDTH,3.55),layout="constrained")
    for i,m in enumerate(methods):
        lo=d["lo"][(m,.90)][selected]; hi=d["hi"][(m,.90)][selected]
        ax.plot([lo,hi],[i,i],"o-",color=BLUE,ms=3)
        ax.text(hi+.06,i,f"{lo:.3f}–{hi:.3f}",va="center",fontsize=8)
    ax.axvline(d["y_te"][selected],color=".2",lw=1,label=f'Recorded {d["y_te"][selected]:.3f} years')
    ax.axvline(d["g_te"][selected],color=TEAL,ls="--",label=f'Reference prediction {d["g_te"][selected]:.3f} years')
    ax.set(yticks=range(len(methods)),yticklabels=[FIGURE_METHODS[m] for m in methods],xlim=(0,2.65),xlabel="Prison sentence (years)",ylim=(len(methods)-.5,-.5))
    ax.tick_params(axis="y",labelsize=8)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,1.18),fontsize=8,frameon=False,ncols=2)
    ax.grid(axis="x",alpha=.25)
    save(fig,"fig_ch3_case_intervals")


def label_support():
    ids = pd.read_csv(ARCHIVE["outer_splits"] / "split_seed42.csv", usecols=["doc_id"])
    charge = ids.merge(pd.read_csv(ARCHIVE["charge_labels"], usecols=["doc_id", "sub"]), on="doc_id", how="left")["sub"].value_counts().drop(["lain-lain","tidak-diketahui"],errors="ignore")
    article = ids.merge(pd.read_csv(ARCHIVE["article_labels"], usecols=["doc_id", "primary_label"]), on="doc_id", how="left")["primary_label"].value_counts().drop(["lain-lain","tidak-diketahui"],errors="ignore")
    # Charge export and article file include corpus keys; validate named-label counts.
    assert len(charge)==62 and len(article)==50, (len(charge),len(article))
    fig,(top,bottom)=plt.subplots(2,1,figsize=(WIDTH,5),layout="constrained")
    for counts,label,color in ((charge,"Charge family",BLUE),(article,"Primary article",ORANGE)):
        top.plot(np.arange(1,len(counts)+1),counts.to_numpy(),label=label,color=color,marker=".",ms=3)
    top.set(yscale="log",xlabel="Rank among named labels",ylabel="Corpus decisions (log count)")
    top.legend(frameon=False)
    from common import cat_from_pred
    for i,(seed,d) in enumerate(load_primary().items()):
        counts=pd.Series(cat_from_pred(d["g_cp"])).value_counts().reindex(GROUP_LABELS,fill_value=0)
        bottom.bar(np.arange(4)+(i-1)*.22,counts,width=.22,label=str(seed))
    bottom.set(xticks=range(4),xticklabels=list(GROUP_LABELS.values()),xlabel="Predicted sentence-length group",ylabel="Calibration decisions")
    bottom.legend(title="Split seed",frameon=False,ncols=3,fontsize=8)
    save(fig,"fig_ch3_labels_and_support")


if __name__ == "__main__":
    for figure in (article_distribution, error_tail, hypothetical_example, cleaning, intervals, label_support):
        figure()
