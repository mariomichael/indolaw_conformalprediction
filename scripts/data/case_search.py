"""Screen the public XML archive for comparable fatal traffic cases and audit dates.

Output contains decision IDs, dates and Boolean screening features only. Review
full judgments manually before comparing them; extracted labels can be wrong.
"""
import argparse
import csv
import json
import re
import tarfile
import zipfile
from pathlib import Path
from collections import Counter
from xml.etree import ElementTree as ET
from itertools import combinations

MONTH = r"januari|februari|maret|april|mei|juni|juli|agustus|september|oktober|november|nopember|desember"
FACTORS = {
    "no_prior": r"belum pernah dihukum|tidak pernah dihukum",
    "remorse": r"menyesal",
    "admission": r"mengaku|terus terang|berterus terang",
    "polite": r"sopan",
    "reconciliation": r"damai|memaafkan|memberikan maaf",
    "aid": r"bantuan|santunan",
    "promise": r"tidak akan mengulang",
}


def xml_records(path):
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if "/dataset/" in name and name.endswith(".xml"):
                    yield ET.fromstring(archive.read(name))
    else:
        with tarfile.open(path, "r|*") as archive:
            for member in archive:
                if "/dataset/" in member.name and member.name.endswith(".xml"):
                    yield ET.parse(archive.extractfile(member)).getroot()


def section(root, name):
    node = root.find(name)
    return " ".join(" ".join(node.itertext()).lower().split()) if node is not None else ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.split.open(encoding="utf-8", newline="") as handle:
        ids = {row["doc_id"] for row in csv.DictReader(handle)}
    header_years, closing_years = Counter(), Counter()
    matched, candidates = set(), []
    anomalies = []
    for root in xml_records(args.corpus):
        doc_id = root.get("id")
        if doc_id not in ids:
            continue
        matched.add(doc_id)
        header = section(root, "kepala_putusan")
        closing = section(root, "penutup")
        years = re.findall(r"\bpid(?:[a-z]*|\s+[a-z]+){0,3}\s+((?:19|20)\d{2})\b", header)
        date_years = re.findall(rf"\b(?:{MONTH})\s+((?:19|20)\d{{2}})\b", closing)
        plausible = [int(y) for y in date_years]
        if plausible:
            closing_years.update([max(plausible)])
        if years:
            year = int(years[0])
            if year > 2019 and plausible:
                anomalies.append({"id": doc_id, "header": year, "closing": max(plausible)})
            else:
                header_years.update([year])
        reasoning = section(root, "pertimbangan_hukum") or section(root, "fakta")
        verdict = section(root, "amar_putusan")
        if not re.search(r"pasal 310 ayat (?:4|empat)\b", reasoning) or "meninggal dunia" not in verdict:
            continue
        # Screen the final disposition and last sentencing-reasons paragraph.
        reasons = re.split(r"(?:hal hal|keadaan) yang memberatkan", reasoning)[-1]
        if not re.search(r"(?:hal hal|keadaan) yang meringankan", reasons):
            continue
        days = int(float(root.get("lama_hukuman")))
        candidates.append({"id": doc_id, "url": root.get("url"), "days": days,
                           **{key: bool(re.search(value, reasons)) for key, value in FACTORS.items()},
                           "truck": "truk" in reasoning, "other_injury": bool(re.search(r"luka (?:berat|ringan)", verdict)),
                           "additional_article": bool(re.search(r"pasal 310 ayat [123]\b|pasal 312\b", reasons))})
    assert matched == ids, (len(matched), len(ids))
    pairs = []
    for first, second in combinations(candidates, 2):
        if any(row["other_injury"] or row["additional_article"] for row in (first, second)):
            continue
        gap = abs(first["days"] - second["days"])
        if gap < 720 or not all(row["truck"] and row["no_prior"] and row["remorse"] and row["reconciliation"] for row in (first, second)):
            continue
        agreement = sum(first[key] == second[key] for key in FACTORS)
        pairs.append({"first": first["id"], "second": second["id"], "matching_factors": agreement, "gap_days": gap})
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("case_candidates", candidates), ("case_pairs", sorted(pairs, key=lambda r: (-r["matching_factors"], -r["gap_days"])))):
        if rows:
            with (args.out / f"{name}.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    report = {"matched": len(matched), "header_year_counts": dict(sorted(header_years.items())),
              "closing_year_counts": dict(sorted(closing_years.items())),
              "unreadable_headers": len(ids) - sum(header_years.values()) - len(anomalies),
              "no_readable_closing_date": len(ids) - sum(closing_years.values()), "header_anomalies": anomalies,
              "candidates": len(candidates), "pairs": len(pairs)}
    (args.out / "corpus_period.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
