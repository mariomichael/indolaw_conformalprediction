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
    "evaluation/audit.py",
    "tables/render.py",
    "figures/render.py",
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
    parser.add_argument("--smoke", action="store_true",
                        help="rebuild the point table and Figure 4.1")
    args = parser.parse_args()
    archive = args.archive.resolve(strict=True)
    out = args.out.resolve()
    if out.is_relative_to(archive) or archive.is_relative_to(out):
        parser.error("Choose a dedicated output directory separate from the input tree.")
    if not archive.is_dir():
        parser.error("--archive must be a directory")
    config = args.config.resolve(strict=True)
    verify_archive(archive, config, args.smoke)
    out.mkdir(parents=True, exist_ok=True)
    os.environ.update(THESIS_ARCHIVE=str(archive), THESIS_RESULTS=str(out),
                      THESIS_CONFIG=str(config),
                      MPLBACKEND="Agg")
    sys.path.insert(0, str(HERE / "scripts"))
    begin = perf_counter()
    for task in SMOKE if args.smoke else FULL:
        start = perf_counter()
        runpy.run_path(str(HERE / "scripts" / task), run_name="__main__")
        print(f"{task}: {perf_counter() - start:.2f} s", flush=True)
    print(f"Completed in {perf_counter() - begin:.2f} s", flush=True)


if __name__ == "__main__":
    main()
