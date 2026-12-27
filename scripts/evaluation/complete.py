"""Assemble the thesis replay from the verified archive and a public XML ZIP."""
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd
from threadpoolctl import threadpool_limits

from common import ARCHIVE, DATA_DIR, OUT, SEEDS, TABLE_DIR, load_primary
from evaluation import additional, crepes_check, recalibrate, v3_checks, v4_review

CODE = Path(__file__).resolve().parents[2]
RESULTS = CODE / "results"


def source_audits():
    for script, report in [("case_search", "corpus_period.json"),
                           ("decision_references", "decision_references.json")]:
        subprocess.run([sys.executable, str(CODE / "scripts/data" / (script + ".py")),
                        "--corpus", os.environ["THESIS_CORPUS"], "--split",
                        str(ARCHIVE["outer_splits"] / "split_seed42.csv"), "--out", str(DATA_DIR)],
                       check=True)
        actual = json.loads((DATA_DIR / report).read_text(encoding="utf8"))
        prior = json.loads((RESULTS / report).read_text(encoding="utf8"))
        if actual != prior:
            raise ValueError(f"XML audit mismatch: {report}")


def additional_checks(labels):
    runs = load_primary()
    v4_review.verify_outputs(runs)
    crepes_check.check()
    years = v3_checks.checks()
    with threadpool_limits(1):
        additional.replay(labels, years)
    source_audits()


def export_tables():
    from tables import chapter5, indonesian, v3_summary, v4_review as v4_tables

    localized = OUT / "thesis/tables_id"
    localized.mkdir(parents=True, exist_ok=True)
    for stem in indonesian.STEMS:
        indonesian.localize_table(TABLE_DIR, localized, stem)
    v3_summary.export(DATA_DIR, DATA_DIR, OUT / "thesis", manual=RESULTS)
    v4_tables.verify_context(DATA_DIR)
    v4_tables.tables(DATA_DIR, TABLE_DIR, localized)
    questions = json.loads((RESULTS / "research_questions.json").read_text(encoding="utf8"))
    chapter5.export(OUT / "thesis", questions)
    indonesian.assessment_tables(TABLE_DIR, localized)


def check_results():
    from evaluation.v4_review import match

    compared = []
    for expected in sorted(RESULTS.glob("*.csv")):
        actual = DATA_DIR / expected.name
        if expected.name in {"article_mapping.csv", "judgment_review.csv", "audit_differences.csv"}:
            continue
        if not actual.exists():
            raise FileNotFoundError(f"Unreproduced result: {expected.name}")
        keys = {
            "redraw_five": ["seed", "draw", "method"], "positive_groups": ["seed", "method", "group"],
            "ridge": ["seed", "method"], "checks": ["seed", "method"], "temporal": ["seed", "method"],
            "ties": ["seed"], "slopes": ["seed", "group"], "corruption": ["seed", "method"],
            "crepes": ["method", "level"], "levels": ["seed", "method", "level"],
        }
        if expected.stem in keys:
            recalibrate.verify(expected.stem, pd.read_csv(actual), keys[expected.stem])
        else:
            match(pd.read_csv(actual), pd.read_csv(expected))
        compared.append(expected.name)
    for expected in sorted(RESULTS.glob("*.json")):
        if expected.name == "research_questions.json":
            continue
        actual = json.loads((DATA_DIR / expected.name).read_text(encoding="utf8"))
        if actual != json.loads(expected.read_text(encoding="utf8")):
            raise ValueError(f"Summary mismatch: {expected.name}")
        compared.append(expected.name)
    print(f"Verified {len(compared)} result files against the published checks.", flush=True)
    (DATA_DIR / "verified_results.json").write_text(json.dumps(compared, indent=2) + "\n", encoding="utf8")


def replay(workers, labels, resume_redraws):
    from data import corpus_eda

    corpus_eda.main()
    additional_checks(labels)
    pending = []
    for seed in SEEDS:
        finished = all((DATA_DIR / f"{name}_{seed}.csv").is_file() for name in ("ridge", "redraw"))
        if resume_redraws and finished:
            print(f"Checking saved seed {seed} in the output directory.", flush=True)
        else:
            pending.append(seed)
    if workers == 1:
        for seed in pending:
            recalibrate.replay_seed(seed)
    elif pending:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(recalibrate.replay_seed, pending))
    recalibrate.combine()
    export_tables()
    check_results()
