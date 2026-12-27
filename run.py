"""Reproduce Chapter 4 using the frozen inputs described in README.md."""
from __future__ import annotations

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import runpy
import sys
from time import perf_counter
import tomllib


HERE = Path(__file__).resolve().parent
FULL = (
    "data/manifest.py",
    "conformal/reference.py",
    "evaluation/reference_diagnostics.py",
    "point/model_panel.py",
    "evaluation/ranking.py",
    "cascades/compare.py",
    "cascades/group_diagnostics.py",
    "evaluation/revision_checks.py",
    "evaluation/audit.py",
    "tables/render.py",
    "tables/revision.py",
    "figures/render.py",
    "figures/chapters.py",
)
SMOKE = ("point/reference.py", "tables/point.py", "figures/point.py")


def verify_archive(archive, config, smoke):
    manifest = json.loads((HERE / "input_manifest.json").read_text(encoding="utf-8"))
    with config.open("rb") as stream:
        reference = tomllib.load(stream)["archive"]["reference_intervals"]
    if smoke:
        manifest = [entry for entry in manifest if entry["file"] == reference]
        if len(manifest) != 1:
            raise ValueError("The smoke input must match the reference archive manifest.")
    for entry in manifest:
        source = archive / entry["file"]
        with source.open("rb") as stream:
            checksum = file_digest(stream, "sha256").hexdigest()
        if checksum != entry["sha256"]:
            raise ValueError(f"Archive checksum mismatch: {entry['file']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path,
                        help="directory with the input layout in config.toml")
    parser.add_argument("--out", type=Path, default=HERE / "build")
    parser.add_argument("--config", type=Path, default=HERE / "config.toml")
    parser.add_argument("--corpus", type=Path, help="pinned indo-law XML archive for the text audit and baselines")
    parser.add_argument("--smoke", action="store_true",
                        help="rebuild the point table and Figure 4.1")
    parser.add_argument("--complete", action="store_true",
                        help="also recompute the additional v4 experiments and check their results")
    parser.add_argument("--workers", type=int, choices=[1, 2, 3], default=1,
                        help="parallel outer splits in the complete replay")
    parser.add_argument("--resume-redraws", action="store_true",
                        help="reuse finished per-seed redraws from this output folder after verification")
    args = parser.parse_args()
    if args.resume_redraws and not args.complete:
        parser.error("--resume-redraws requires --complete")
    if args.complete and (args.smoke or not args.corpus):
        parser.error("--complete requires --corpus and cannot be combined with --smoke")
    archive = args.archive.resolve(strict=True)
    out = args.out.resolve()
    if not archive.is_dir():
        parser.error("--archive must be a directory")
    config = args.config.resolve(strict=True)
    with config.open("rb") as stream:
        archive_paths = tomllib.load(stream)["archive"]
    if archive.is_relative_to(out) or any(
        (source := (archive / value).resolve()).is_relative_to(out)
        or out.is_relative_to(source) for value in archive_paths.values()
    ):
        parser.error("Choose a dedicated output directory away from the archived inputs.")
    corpus = args.corpus.resolve(strict=True) if args.corpus else None
    if corpus and corpus.is_relative_to(out):
        parser.error("Keep the XML archive outside the output directory.")
    verify_archive(archive, config, args.smoke)
    out.mkdir(parents=True, exist_ok=True)
    os.environ.update(THESIS_ARCHIVE=str(archive), THESIS_RESULTS=str(out),
                      THESIS_CONFIG=str(config),
                      THESIS_CORPUS=str(corpus) if corpus else "",
                      MPLBACKEND="Agg")
    sys.path.insert(0, str(HERE / "scripts"))
    begin = perf_counter()
    for task in SMOKE if args.smoke else FULL:
        start = perf_counter()
        if args.complete and task == "evaluation/revision_checks.py":
            from evaluation.revision_checks import main as revision_checks
            labels = revision_checks()
        else:
            runpy.run_path(str(HERE / "scripts" / task), run_name="__main__")
        print(f"{task}: {perf_counter() - start:.2f} s", flush=True)
    if not args.smoke:
        from figures import flowcharts
        flowcharts.OUT = out / "visualization"
        flowcharts.main()
    if args.complete:
        from evaluation.complete import replay
        replay(args.workers, labels, args.resume_redraws)
    print(f"Completed in {perf_counter() - begin:.2f} s", flush=True)


if __name__ == "__main__":
    main()
