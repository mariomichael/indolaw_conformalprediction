# Sentence-length uncertainty for Indonesian criminal judgments

This repository accompanies Mario Michael Jeremy Sitanggang’s thesis, *Evaluating Conformal Prediction to Quantify Uncertainty in Sentence Length Prediction for Indonesian Criminal Court Decisions*. It reproduces the v4 evaluation from frozen predictions using splits 42, 43 and 44. The full replay recomputes the results, verifies them against the supplied reference files and generates the analysis tables and figures.

## Inputs

1. Obtain **frozen-inputs-v4.zip** from the thesis author and extract it into a separate folder such as `../frozen-inputs`. The SHA-256 of the archive is `34876048db0bade8f23ea2f1802712a790ed6057f9a28eac169e059a878877bc`. The archive has 54 files. Keep the directory layout in [input_manifest.json](input_manifest.json). The program checks the SHA-256 of each input before loading it. Use only the verified archive because some NumPy files contain object arrays.
2. Download the [pinned indo-law ZIP](https://github.com/ir-nlp-csui/indo-law/archive/67340338adbc63021630947d905627eef0d7e43f.zip) and save it as `../indo-law.zip`. Leave it compressed. A tar.gz with the same release layout also works. The [dataset repository](https://github.com/ir-nlp-csui/indo-law) and [source paper](https://doi.org/10.3390/computers11060088) describe the annotations.
3. Use the [reference results](results/) shipped with the code. The replay reads the saved manual review and question wording as inputs. It uses the other result files to check the newly calculated outputs.

The frozen archive contains prediction arrays, labels, split manifests, stage probabilities, the cleaning report, budget-study records and historical comparison files. It includes document identifiers. Keep these inputs and the detailed replay outputs outside version control. The XML release is separate from the archive.

## Setup

The verified environment used Python 3.14.8 on Windows with the versions in [requirements.txt](requirements.txt). Run from the repository root.

```sh
python -m venv .venv
```

Activate the environment using `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on Linux or macOS. Then run

```sh
python -m pip install -r requirements.txt
python run.py --archive ../frozen-inputs --corpus ../indo-law.zip --out build/complete --complete --workers 3
```

Use `--workers 1` for sequential execution. The three workers process independent outer splits. The CPU replay takes several minutes. The slowest stage fits the adjustment and quantile heads for 300 calibration redraws. Each completed seed writes its own files. To resume an interrupted replay, use the same command and output directory with `--resume-redraws`. This option reuses completed per-seed files only when both the ridge and redraw files are present. The combined results must still match the reference files.

## What the replay does

- The core replay scores frozen PM-BLEND intervals, six point models, staged paths and label sets. It recomputes coverage, width, WIS, rankings, paired contrasts, group diagnostics and figures. The budget comparisons use matched records from the earlier budget experiments.
- The complete replay checks the archive’s original interval endpoints at all six levels. It refits the PM-BLEND heads and calibration components for 100 stratified redraws per split, including CP-CQR. It also fits the PM-RIDGE comparison and the two staged adjustments. The base CNN and LightGBM point models and the classifiers stay frozen.
- The XML checks audit duration matches, prosecution demands, decision references, years, life codes and the 20 largest uncovered errors. The replay recalculates the demand and lookup baselines, the positive-duration comparison and the earlier-year calibration on the same later cases.
- The v4 diagnostics reproduce the 2,000-resample paired intervals and tail fractions, the width summaries and the 1,000-resample K4 comparison. The independent `crepes` check uses version 0.9.1 and records its cutoff differences.
- The outputs are in `build/complete/data`, `build/complete/thesis/tables`, `build/complete/thesis/tables_id` and `build/complete/visualization`. See [artifacts.csv](artifacts.csv) for the English table and figure map. The reproduction generates analysis assets. The LaTeX manuscript and its build tools are separate.

## Verification

A successful complete replay writes `data/verified_results.json` with the checked files. It checks the recalculated rows by their split and method keys where applicable. The primary archive and staged replay also write `audit_all_checks.csv` and `audit_differences.csv`. The latter records the documented corrections to layer coverage, the strict joint comparison and the Kendall threshold. An unexplained discrepancy stops the run.

Expected checks include 22,343 cleaned decisions, 2,235 test decisions per split, 17 of 18 first-place rankings for CP-MSCN, 300 of 300 redraw wins and 131 complete order matches. The paired table is D.11. The three new diagnostics are D.29–D.31 in English and D.25–D.27 in Indonesian.

The manual judgment review is recorded in `results/judgment_review.csv`. To inspect the source rulings, match ranks in `data/local_review_keys.csv` to the corresponding XML documents. The script verifies the selected cases and recorded durations before aggregating the reviewed classifications. Legal mappings in `results/article_mapping.csv` and the interpretation of the rulings require human review. The cleaning counts and median token count come from the archived cleaning report. The replay starts from the supplied splits and predictions.

## Shorter runs

```sh
python run.py --archive ../frozen-inputs --out build/smoke --smoke
python run.py --archive ../frozen-inputs --out build/core
python scripts/evaluation/recalibrate.py --archive ../frozen-inputs --out build/redraws
python scripts/evaluation/v4_review.py --archive ../frozen-inputs --out build/diagnostics
```

The smoke test uses only the reference interval archive and rebuilds Table 4.1 and Figure 4.1. The core run evaluates the original archive without the additional experiments. The standalone recalibration command recomputes the three splits and checks the ridge and redraw results. The diagnostic command reproduces the primary bootstrap, width and K4 results. Use the complete command for the entire evaluation.

For manuscript maintainers, `scripts/data/article_mapping.py --thesis PATH` checks the English manuscript against the reviewed legal mappings. The PDF inspection scripts need the separate thesis workspace, its built PDFs and PyMuPDF.
