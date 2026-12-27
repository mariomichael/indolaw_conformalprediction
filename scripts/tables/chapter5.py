"""Export the Chapter 5 scorecard from published Chapter 4 findings."""
from __future__ import annotations

import argparse
from pathlib import Path
import re


STAGED_EVIDENCE = {
    "Primary: interval efficiency": r"Preference rule (Tables~\ref{tab:cascade-compare} and~\ref{tab:rq3-primary-gaps}).",
    "Primary: near-target length coverage": r"Overall and group coverage (Tables~\ref{tab:cascade-compare} and~\ref{tab:rq3-primary-gaps}).",
    "Primary: joint coverage below target": r"Single-label joint coverage (Table~\ref{tab:cascade-compare}).",
    "Primary: no consistent point gain": r"Paired point errors (Table~\ref{tab:cascade-compare} and Section~\ref{subsec:rq3-point}).",
    "Supplementary: label difficulty": r"Second-layer accuracy and label-set size (Table~\ref{tab:cascade-stage}).",
    "Supplementary: label-set coverage and width": r"Envelope coverage, stricter targets and routing width (Table~\ref{tab:cascade-sets-compare}).",
}


def export(thesis: Path, questions=None) -> None:
    if questions is None:
        results = (thesis / "src/01-body/bab4.tex").read_text(encoding="utf-8")
        for evidence in ['131 draws', '1.91 percentage points', '13 recorded terms', '0.31198']:
            if evidence not in results:
                raise ValueError(f'Check the Chapter 4 evidence for {evidence}')
        questions = re.findall(r'\\textbf\{RQ([123])\.\} (.*?\?)',
                               (thesis / 'src/01-body/bab1.tex').read_text(encoding='utf8'))
    def heading(n):
        return r'\multicolumn{3}{@{}p{\linewidth}@{}}{\textbf{RQ'+str(n)+'.} '+dict(questions)[str(n)]+'}'
    tables = thesis / 'tables'
    h3_source = (tables / 'tab_ch4_hypotheses.tex').read_text(encoding='utf8')
    h3_rows = dict(re.findall(r'^([^&\n]+?) & .+? & (.+?) \\\\$', h3_source, flags=re.M))
    h3_rows['Primary: near-target length coverage'] = 'Supported overall. Group gaps vary by label.'
    rows = [
        (heading(1),),
        ('RQ1 hypothesis',r'WIS and width against BL-GAUSS (Table~\ref{tab:ch4-paired}).',
         r'CP-MSCN covers 90.26\% at 2.85 years. Very light coverage is 82.97\%. Heavy coverage is 89.87\%, with 9.64\% above the upper endpoint.'),
        ('Redraws',r'PM-BLEND (Table~\ref{tab:redraw}).','CP-MSCN wins all 300. The full order recurs 131 times.'),
        ('RQ1a',r'Demand and positive-only calibration (Section~\ref{sec:revision-checks}).',
         'Demand comes close on MAE. Very-light coverage remains low.'),
        ('RQ1a: docket years',r'Matched later cases (Table~\ref{tab:temporal}).',
         r'Early calibration gives 93.93\% at 3.71 years versus 92.02\% at 2.90 years. Calibration sizes differ.'),
        ('RQ1a: error review',r'Largest misses (Table~\ref{tab:miss-review}).',
         'Thirteen upper and seven lower misses. Six lower misses match substitute terms.'),
        (heading(2),),
        ('RQ2 hypothesis',r'WIS ranks and budget checks (Section~\ref{subsec:prelim-rq2}).',
         'Supported for the winner. Agreement on the full order is weaker. Rank stability across budgets remains open.'),
        (heading(3),),
        ('Alternative base',r'PM-RIDGE (Table~\ref{tab:ridge}).','CF-B lowers mean WIS slightly, with a gain on seed 44 alone.'),
    ]
    rows.extend((label, evidence, h3_rows[label]) for label, evidence in STAGED_EVIDENCE.items())
    lines = [
        "% Generated from Chapter 4 conclusions and its staged hypothesis table.",
        r"\begin{tabularx}{\linewidth}{@{}>{\raggedright\arraybackslash}p{.19\linewidth}>{\raggedright\arraybackslash}p{.38\linewidth}Y@{}}",
        r"\toprule",
        r"Claim or diagnostic & Evidence & Assessment \\",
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


