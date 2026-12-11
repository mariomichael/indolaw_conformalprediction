"""Export the Chapter 5 scorecard from published Chapter 4 findings."""
from __future__ import annotations

import argparse
from pathlib import Path
import re


STAGED_EVIDENCE = {
    "H3a": r"Interval efficiency under the preference rule (Table~\ref{tab:cascade-compare}).",
    "H3b": r"L2 accuracy and label-set size (Table~\ref{tab:cascade-stage}).",
    "H3c": r"Single-label joint coverage (Table~\ref{tab:cascade-compare}).",
    "H3d": r"Envelope coverage, stricter targets and routing width (Table~\ref{tab:cascade-sets-compare}).",
    "H3e": r"Paired point errors (Table~\ref{tab:cascade-compare} and Section~4.4.2).",
}


def export(thesis: Path) -> None:
    results = (thesis / "src/01-body/bab4.tex").read_text(encoding="utf-8")
    verdicts = (
        "H1 is supported clause by clause.",
        "H2 is supported for the leading method across models and splits, with partial agreement for the full order.",
        "the budget part of H2 leaves the stability of the winner and the full order open.",
    )
    for verdict in verdicts:
        if verdict not in results:
            raise ValueError(f"Review the Chapter 5 scorecard after the Chapter 4 change: {verdict}")

    tables = thesis / "tables"
    h3_source = (tables / "tab_ch4_hypotheses.tex").read_text(encoding="utf-8")
    h3_rows = re.findall(r"^(H3[a-e]) & .+? & (.+?) \\\\$",
                         h3_source, flags=re.MULTILINE)
    if tuple(label for label, _ in h3_rows) != tuple(STAGED_EVIDENCE):
        raise ValueError("Expected the five ordered H3 assessments from Table 4.8.")

    rows = [
        ("H1",
         r"Coverage, the error tail and fixed point estimates (Section~4.2).",
         "Supported on all three clauses."),
        ("H2",
         r"WIS ranking, rank agreement and separate budget checks (Section~4.3).",
         "Supported for the winner. Partly supported for the full order. "
         "Rank stability across budgets remains open."),
    ]
    rows.extend((label, STAGED_EVIDENCE[label], verdict) for label, verdict in h3_rows)
    lines = [
        "% Generated from Chapter 4 conclusions and its staged hypothesis table.",
        r"\begin{tabularx}{\linewidth}{@{}lp{.38\linewidth}X@{}}",
        r"\toprule",
        r"Hypothesis & Evidence in Chapter 4 & Assessment \\",
        r"\midrule",
        *(" & ".join(row) + r" \\" for row in rows),
        r"\bottomrule",
        r"\end{tabularx}",
    ]
    (tables / "tab_ch5_hypotheses.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--thesis", type=Path, default=Path("../thesis"),
                        help="manuscript folder with the existing Chapter 4 assets")
    export(parser.parse_args().thesis)
