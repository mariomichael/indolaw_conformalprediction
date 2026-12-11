# Sentence-length uncertainty for Indonesian criminal judgments

This repository reproduces Chapter 4 of *Evaluating Conformal Prediction to Quantify Uncertainty in Sentence Length Prediction for Indonesian Criminal Court Decisions*. It uses frozen point predictions, interval bounds and stage probabilities. The full run checks point errors, coverage, width and weighted interval score against the archived outputs and generates the chapter and appendix assets.

## Setup and data

Use Python 3.12 and the pinned dependencies. From the repository root on Linux or macOS run:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

On Windows use `.venv\Scripts\python.exe` in place of `.venv/bin/python`.

The public source corpus is indo-law. Download the source tree at the recorded revision if you want to inspect the underlying XML and annotation documentation. The processed splits, trained-model outputs and archived evaluation ledgers are separate research artifacts. Obtain the frozen inputs from the thesis author. [Pinned indo-law source](https://github.com/ir-nlp-csui/indo-law/tree/67340338adbc63021630947d905627eef0d7e43f) · [Download source ZIP](https://github.com/ir-nlp-csui/indo-law/archive/67340338adbc63021630947d905627eef0d7e43f.zip) · [Dataset paper](https://doi.org/10.3390/computers11060088)

Under your input directory keep the paths listed in [input_manifest.json](input_manifest.json). The manifest records the SHA-256 and byte size of each input, plus the keys, shapes and data types of the arrays in each prediction file. The run checks the SHA-256 values before loading the study archive. The smoke test needs only the file listed under `reference_intervals` in [config.toml](config.toml). The full replay needs the entire manifest. The original XML and the large arrays stay outside this repository. The CSVs in `results/` contain aggregate results for inspection.

## Run

```sh
.venv/bin/python run.py --archive ../frozen-inputs --out build/smoke --smoke
.venv/bin/python run.py --archive ../frozen-inputs --out build/full
```

The smoke command writes Table 4.1 and Figure 4.1. The full command produces `thesis/tables/` and `visualization/` under the output directory. Copy those generated assets into the corresponding locations in the thesis checkout to build the manuscript. The [artifact map](artifacts.csv) gives the generator and output path for every Chapter 4 table and figure and every result table and figure in Appendices D and E. Run the full command to regenerate any item in the map.

The replay uses CPU operations for arrays, resampling and figures. It takes about 11 seconds on the Linux ARM64 workstation used for the thesis and peaked at about 255 MiB of resident memory. The smoke command provides a quick benchmark after setup. The point models are already fitted and the replay does not train them or require a GPU. Dependency installation and LaTeX build time are separate.

## Layout

| Location | Contents |
| --- | --- |
| `run.py`, `config.toml` | Reproduction entry point and archive layout, six coverage levels, split seeds and resampling settings |
| `scripts/data/` | Input manifest with checksums and array structure |
| `scripts/point/` | Point-metric replay, alignment checks and interval scoring for the frozen six-model panel |
| `scripts/conformal/` | Scoring for the reference model and its archived intervals, plus the two simple bands |
| `scripts/cascades/` | Replay of the previously implemented cascade and group diagnostics using archived fitted outputs |
| `scripts/evaluation/` | Reference group and tail diagnostics, panel ranking and budget summaries, and archive-to-replay audit |
| `scripts/tables/`, `scripts/figures/` | LaTeX table and vector figure exporters |
| `results/` | Small verified results and the documented differences from the historic audit ledger |

The audit emits `data/audit_all_checks.csv` and `data/audit_differences.csv` under the output directory. The second file lists level-matching corrections for envelope coverage, top-label accuracy corrections in single-label rows and the inclusive Kendall threshold correction. The archived input files are read-only during the run. The calibration-budget comparison uses the archived matched rows.

## Chapter 5 scorecard

From this directory, run `python scripts/tables/chapter5.py --thesis ../thesis` to generate Table 5.1 at `thesis/tables/tab_ch5_hypotheses.tex`. The exporter uses the existing Chapter 4 conclusions and carries forward the staged verdicts in Table 4.8. It runs with the Python standard library.

A LICENSE is for the author to choose.
