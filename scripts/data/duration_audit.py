"""Scan the four archived model inputs for duration expressions and a requested prison term."""

from __future__ import annotations

import re
import unicodedata

import pandas as pd

from data.case_search import section, xml_records


SECTIONS = ("riwayat_tuntutan", "fakta", "fakta_hukum", "pertimbangan_hukum")
ONES = dict(zip("nol satu dua tiga empat lima enam tujuh delapan sembilan".split(), range(10)))
SPECIAL = {"sepuluh": 10, "sebelas": 11, "seratus": 100, "seribu": 1000}
WORDS = r"(?:nol|satu|dua|tiga|empat|lima|enam|tujuh|delapan|sembilan|sepuluh|sebelas|seratus|seribu|belas|puluh|ratus|ribu)"
SPELLED = rf"{WORDS}(?:\s+{WORDS}){{0,5}}"
AMOUNT = rf"(?:[0-9]{{1,5}}(?:\s+{SPELLED})?|{SPELLED})"
UNIT = r"tahun|bulan|minggu|hari"
COMPONENT = rf"(?P<amount>{AMOUNT})\s+(?P<unit>{UNIT})\b"
PART = re.compile(COMPONENT)
DURATION = re.compile(rf"(?<!\w){COMPONENT}(?:(?:\s+dan)?\s+(?:{AMOUNT})\s+(?:{UNIT})\b){{0,3}}")
# Require an explicit prison term, followed immediately by its duration.
PRISON = re.compile(r"\b(?:pidana\s+penjara|hukuman\s+penjara)(?:\s+(?:penjara|selama|selama-lamanya|sebesar))?\s+")
SUBSTITUTE = re.compile(r"\b(?:subsidi[ae]ir|subsid[ae]r|pengganti|apabila|jika|paling\s+(?:lama|singkat))\b")
DAYS = {"tahun": 360, "bulan": 30, "minggu": 7, "hari": 1}


def number(text):
    tokens = text.split()
    if tokens[0].isdigit():
        value = int(tokens[0])
        if len(tokens) == 1 or number(" ".join(tokens[1:])) == value:
            return value
        return None
    if len(tokens) == 1:
        return ONES.get(tokens[0], SPECIAL.get(tokens[0]))
    first = ONES.get(tokens[0])
    scale = {"belas": 10, "puluh": 10, "ratus": 100, "ribu": 1000}.get(tokens[1])
    if first is None or scale is None:
        return None
    rest = number(" ".join(tokens[2:])) if len(tokens) > 2 else 0
    if rest is None or rest >= scale:
        return None
    return first + 10 if tokens[1] == "belas" and rest == 0 else first * scale + rest


def duration(expression):
    parts = [(number(part["amount"]), DAYS[part["unit"]]) for part in PART.finditer(expression)]
    if any(value is None for value, _ in parts):
        return None
    scales = [scale for _, scale in parts]
    if scales != sorted(set(scales), reverse=True):
        return None
    return sum(value * scale for value, scale in parts)


def normalize(text):
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\b(?:dua|tiga|empat|lima|enam|tujuh|delapan|sembilan)belas\b",
                  lambda match: match[0][:-5] + " belas", text)
    return " ".join(re.sub(r"[^\w\s-]", " ", text).split())


def demand(text):
    values = set()
    for cue in PRISON.finditer(text):
        # Secondary terms and statutory ranges can appear close to the cue.
        if SUBSTITUTE.search(text[max(0, cue.start() - 45):cue.start()]):
            continue
        match = DURATION.match(text, cue.end())
        if match and not re.match(r"\s+(?:atau|sampai|hingga)\s+", text[match.end():]):
            value = duration(match[0])
            if value is not None and value > 0:
                values.add(value)
    return values.pop() if len(values) == 1 else None


def scan(corpus, ids):
    """Return only identifiers, duration values, flags and source charge labels."""
    rows = {}
    for root in xml_records(corpus):
        key = root.get("id")
        if key not in ids or key in rows:
            continue
        days = int(root.get("lama_hukuman"))
        sources = {tag: normalize(section(root, tag)) for tag in SECTIONS}
        exact = re.compile(rf"(?<!\w){days}\s+hari\b") if days >= 0 else None
        row = {"target_days": days, "charge": root.get("sub_klasifikasi") or "",
               "verdict_code": root.get("amar") or "", "literal_days": False,
               "demand_present": bool(sources[SECTIONS[0]]),
               "demand_days": demand(sources[SECTIONS[0]])}
        for tag, text in sources.items():
            row[tag] = any(duration(match[0]) == days for match in DURATION.finditer(text))
            row["literal_days"] |= any(exact.fullmatch(match[0]) for match in DURATION.finditer(text))
        rows[key] = row
    if rows.keys() != ids:
        raise ValueError(f"Missing cleaned judgment IDs: {len(ids - rows.keys())}")
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("doc_id")
