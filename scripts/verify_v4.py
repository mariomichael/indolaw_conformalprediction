"""Check the v4 builds and render changed pages for visual review."""
import re
from pathlib import Path

import pymupdf as pdf
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
PAGES = ROOT / ".work" / "v4-pages"
PAGES.mkdir(exist_ok=True)


def verify(lang, name):
    folder = ROOT / ".work" / ("latex-" + lang)
    log = (folder / (name + ".log")).read_text(encoding="utf8", errors="replace")
    errors = re.findall(r"^.*(?:Warning:|Overfull|undefined|multiply defined|^!).*$", log, re.M | re.I)
    assert not errors, errors
    doc = pdf.open(folder / (name + ".pdf"))
    texts = [" ".join(page.get_text().split()) for page in doc]
    assert all("??" not in t for t in texts)
    links = [link for page in doc for link in page.get_links()
             if link["kind"] in (pdf.LINK_GOTO, pdf.LINK_NAMED)]
    assert all(0 <= link["page"] < len(doc) for link in links)
    destinations = doc.resolve_names()
    assert all(link["nameddest"] in destinations for link in links if "nameddest" in link)
    for index in (4, 8, 10, 12, 14):
        assert re.search(r"11 (December|Desember) 2026", texts[index])
    assert any(re.search(r"26 (December|Desember) 2026", t) for t in texts[27:])
    assert all("PM-RIDGE" in t and "PM-BLEND" in t and "450" in t and "493" in t
               and "300" in t and "22" in t and "90" in t for t in texts[16:18])
    assert any("585" in t and ("1,171" in t or "1.171" in t) and "70" in t for t in texts[26:35])
    if lang == "en":
        assert "Rama, and Arya" in texts[12] and "her old laptop" in texts[12]
    markers = ["D.11", "K4 coverage diagnostics", "diagnostik cakupan K4", "Two-sided bootstrap tail",
               "Proporsi ekor dua sisi", "The paired hypothesis held", "Hipotesis berpasangan",
               "Hasil ketiga", "The next checks", "Pemeriksaan berikutnya", "17.63%", "17,63%",
               "450", "493", "64.56%", "64,56%", "1,171", "1.171", "WIS and width against BL-GAUSS",
               "WIS dan lebar dibanding BL-GAUSS", "D.29", "D.30", "D.31", "D.25", "D.26", "D.27"]
    pages = set(range(17, 26))
    for i, t in enumerate(texts):
        if any(m in t for m in markers) and 26 <= i < len(doc) - 10:
            pages.add(i + 1)
    labels = {}
    for path in folder.rglob("*.aux"):
        for label, number, printed in re.findall(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}\{([^}]*)\}",
                                                  path.read_text(encoding="utf8", errors="replace")):
            labels[label] = (number, printed)
    for key in ("tab:ch4-paired", "tab:v4-widths", "tab:v4-tails", "tab:v4-dispersion",
                "tab:cascade-stage", "tab:ch5-hypotheses", "subsec:ch4-cf-c", "subsec:rq1-answer",
                "subsec:bootstrap", "subsec:rq3-layers" if lang == "en" else "sec:rq3-layers-id"):
        number, printed = labels[key]
        print(lang, key, number, printed)
        if key.startswith("tab:"):
            assert any(number in t for t in texts[22:25]), key
        matches = [i + 1 for i, t in enumerate(texts) if i > 25 and t.startswith(printed + " ")]
        pages.update(matches)
        if key == "tab:v4-dispersion":
            assert any("Predicted" in texts[i-1] or "Prediksi" in texts[i-1] for i in matches)
    pages.update(i + 1 for i, t in enumerate(texts) if "Decisions at or below" in t or
                 "WIS dan lebar" in t or "Lower WIS and width" in t or
                 "K4 dispersion" in t or "Tabel D.25" in t or "Table D.29" in t)
    assert labels["tab:ch4-paired"][0] == "D.11"
    if lang == "en":
        assert labels["subsec:rq3-layers"][0] == "4.5.6"
    assert not any("Sections 3.5.2 and 4)" in t or "earlier calibration widened" in t
                   or "Section 4.5.4)" in t and "article predictor ahead" in t for t in texts)
    print(lang, len(doc), "pages", len(links), "internal links", "review pages", sorted(pages))
    for n in sorted(pages):
        prefix = PAGES / f"{lang}-{n}"
        doc[n - 1].get_pixmap(dpi=105).save(str(prefix) + ".png")
    for start in range(0, len(pages), 9):
        group = sorted(pages)[start:start + 9]
        sheet = Image.new("RGB", (1200, 1740), "white")
        for j, n in enumerate(group):
            img = Image.open(PAGES / f"{lang}-{n}.png")
            img.thumbnail((395, 550))
            x, y = (j % 3) * 400, (j // 3) * 580
            sheet.paste(img, (x, y+20))
            ImageDraw.Draw(sheet).text((x+10, y), f"{lang} {n}", fill="black")
        sheet.save(PAGES / f"{lang}-sheet-{start//9}.png")


if __name__ == "__main__":
    verify("en", "thesis")
    verify("id", "IND_Skripsi")
