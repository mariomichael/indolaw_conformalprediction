"""Check the manuscript's historical article references against reviewed mappings.

The mapping CSV records manual legal-source review. This check verifies coverage
of the explicit citations in the manuscript; it does not infer legal equivalence.
"""
import argparse
import csv
import re
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--thesis", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, default=Path(__file__).resolve().parents[2] / "results/article_mapping.csv")
    args = parser.parse_args()
    with args.mapping.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    source = {path.name: path.read_text(encoding="utf-8") for path in (args.thesis / "src").rglob("*.tex")}
    theft_pair = (
        r"Article~363[^\n]*?Article~365[^\n]*?The current equivalents are "
        r"Articles~477 and 479 of Law No\.~1 of 2023"
    )
    checks = {
        ("former KUHP", "1"): ("bab1.tex", r"former KUHP Art\.~1 and Law No\.~1 of 2023 Art\.~1"),
        ("former KUHP", "263"): ("bab3.tex", r"Article~263[^\n]*?Art\.~391"),
        ("former KUHP", "363"): ("bab1.tex", theft_pair),
        ("former KUHP", "365"): ("bab1.tex", theft_pair),
        ("former KUHP", "372"): ("bab3.tex", r"372 and 374 .*?Arts\.~486 and 488"),
        ("former KUHP", "374"): ("bab3.tex", r"372 and 374 .*?Arts\.~486 and 488"),
        ("Law 22/2009", "310(4)"): ("bab1.tex", r"Article~310\(4\) remains .*?Law No\.~1 of 2026, Annex~I, item~67"),
        ("Law 8/1981", "197(1)(d) and (f)"): ("bab1.tex", r"197\(1\)\(d\) and \(f\), now addressed by Law No\.~20 of 2025 Art\.~250\(1\)\(d\) and \(f\)"),
        ("Law 48/2009", "50(1)"): ("bab1.tex", r"Article~50\(1\) of the Judicial Power Law"),
        ("PERMA 1/2020", "3(c)"): ("bab1.tex", r"Supreme Court Regulation No\.~1 of 2020 .*?Art\.~3\(c\)"),
    }
    for row in rows:
        key = row["former_law"], row["former_article"]
        filename, pattern = checks[key]
        if not re.search(pattern, source[filename]):
            raise ValueError(f"Missing mapped citation: {key}")
        print(f"{key[0]} {key[1]} -> {row['current_law']} {row['current_article']}: {filename}")


if __name__ == "__main__":
    main()
