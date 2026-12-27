"""Count written references to earlier decisions in the pinned indo-law XML.

The screen counts documents, not citations or verified legal authorities. A
numbered reference must follow a decision-related expression and have a docket
year earlier than the document's readable case-number year. Same-year and
unreadable references are reported separately. No judgment prose is exported.
"""
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

from case_search import section, xml_records


POINT_SECTIONS = {"riwayat_tuntutan", "fakta", "fakta_hukum", "pertimbangan_hukum"}
KEYWORD = re.compile(r"\b(?:yurisprudensi|jurisprudensi|yurispridensi|yurisprodensi|yurispruensi)\b")
PREFIX = re.compile(r"putusan(?:nya)?\s+(?:mahkamah\s+(?:agung|konstitusi)|ma\b|mari\b|pengadilan\s+(?:negeri|tinggi)|pn\b|pt\b|(?:no(?:mor)?|nomer|n[o0])\b)|(?:yurisprudensi|jurisprudensi|yurispridensi)\b")
# The released XML converts punctuation in docket numbers to spaces and
# sometimes replaces the case serial with _unk_. Exclude KMA/SK decrees.
DOCKET = re.compile(
    r"(?<!\w)(?:\d{1,6}|_unk_)\s+(?:(?:k|pk)\s+)?"
    r"(?:pid(?:\s+(?:sus|b|c|a|umum|khusus|kr|anak|mil|tpk|tipikor)){0,3}|"
    r"pdt(?:\s+(?:g|p|sus)){0,2}|kr|sip|kn|tun|puu|phk)\s+"
    r"(?P<year>(?:18|19|20)\d{2})(?!\d)"
)
HEADER_YEAR = re.compile(r"\bpid(?:[a-z]*|\s+[a-z]+){0,3}\s+((?:19|20)\d{2})\b")


def indicators(text, year):
    text = re.sub(r"[./-]", " ", text)
    text = " ".join(text.split())
    # Literal substring checks avoid costly regex scans on unrelated text.
    keyword = bool(KEYWORD.search(text)) if "yuris" in text or "juris" in text else False
    earlier = set()
    unresolved = False
    if "putusan" in text or keyword:
        for prefix in PREFIX.finditer(text):
            # Limit the search to the citation's immediate context. Stop at
            # the next decision reference so unrelated later dockets do not
            # become associated with this prefix.
            tail = text[prefix.end():prefix.end() + 160]
            next_prefix = PREFIX.search(tail)
            if next_prefix:
                tail = tail[:next_prefix.start()]
            for match in DOCKET.finditer(tail):
                if year is not None and int(match["year"]) < year:
                    earlier.add(match.group())
                else:
                    unresolved = True
    return keyword, earlier, unresolved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.split.open(encoding="utf-8", newline="") as handle:
        ids = {row["doc_id"] for row in csv.DictReader(handle)}
    totals = {name: Counter() for name in ("release", "analysis")}
    seen = set()
    matches = []
    for root in xml_records(args.corpus):
        doc_id = root.get("id")
        header = HEADER_YEAR.search(section(root, "kepala_putusan"))
        year = int(header[1]) if header and int(header[1]) <= 2019 else None
        flags = {name: set() for name in ("full_text", "point_text", "facts_text")}
        referenced = set()
        for element in root:
            if element.tag == "kepala_putusan":
                continue
            text = " ".join(element.itertext()).lower()
            # Most sections contain no decision-related phrase.
            if "putusan" not in text and "yuris" not in text and "juris" not in text:
                continue
            keyword, earlier, unresolved = indicators(text, year)
            keys = set()
            if keyword:
                keys.add("keyword")
            if earlier:
                keys.add("earlier_docket")
            if unresolved:
                keys.add("other_docket")
            flags["full_text"].update(keys)
            if element.tag in POINT_SECTIONS:
                flags["point_text"].update(keys)
            if element.tag == "fakta":
                flags["facts_text"].update(keys)
            referenced.update(earlier)
        scopes = ["release"]
        if doc_id in ids and doc_id not in seen:
            seen.add(doc_id)
            scopes.append("analysis")
            if flags["full_text"]:
                matches.append({"id": doc_id, "case_year": year or "",
                                **{name: ";".join(sorted(values)) for name, values in flags.items()},
                                "earlier_dockets": ";".join(sorted(referenced))})
        for scope in scopes:
            totals[scope]["documents"] += 1
            totals[scope]["unreadable_case_year"] += year is None
            for name, values in flags.items():
                for key in values:
                    totals[scope][f"{name}_{key}"] += 1
                totals[scope][f"{name}_either"] += bool(values & {"keyword", "earlier_docket"})
    assert seen == ids, (len(seen), len(ids))
    args.out.mkdir(parents=True, exist_ok=True)
    report = {name: dict(sorted(counts.items())) for name, counts in totals.items()}
    (args.out / "decision_references.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (args.out / "decision_reference_matches.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(matches[0]))
        writer.writeheader()
        writer.writerows(matches)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
