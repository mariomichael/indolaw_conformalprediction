"""Localize the revised tables for the standalone Indonesian manuscript."""

import argparse
from pathlib import Path
import re


HEADINGS = {
    "Method": "Metode", "Study measure": "Ukuran", "Measure": "Ukuran",
    "Coverage": "Cakupan", "Width": "Lebar", "Mean gap": "Rerata selisih",
    "Max. gap": "Maks. selisih", "yr": "thn", "pp": "poin",
    "Top tenth covered": "Cakupan desil teratas", "Top 5\\% covered": "Cakupan 5\\% teratas",
    "Coverage if narrow": "Cakupan jika sempit", "Narrow": "Sempit", "Both": "Keduanya", "Mean": "Rerata",
    "Recorded group": "Kelompok tercatat", "Covered": "Tercakup", "Below": "Di bawah",
    "Above": "Di atas", "All test appearances": "Seluruh pengamatan uji",
    "Section or match definition": "Bagian atau definisi kecocokan", "Matches": "Jumlah kecocokan",
    "Share": "Proporsi", "Method and test subset": "Metode dan data uji", "Per split": "Per pembagian",
    "Fit": "Penyesuaian", "Calibrate": "Kalibrasi", "Test": "Uji", "Split": "Pembagian",
    "Fitted multiplier": "Koefisien estimasi", "Through": "Hingga", "percentile": "persentil",
    "Cases": "Jumlah", "Cov.": "Cakupan", "Contrast": "Kontras", "Width (yr)": "Lebar (thn)",
    "Cov. (pp)": "Cakupan (poin)", "Very light": "Sangat ringan", "Light": "Ringan",
    "Moderate": "Sedang", "Heavy": "Berat", "Prosecution demand": "Tuntutan jaksa",
    "Legal facts": "Fakta hukum", "Legal considerations": "Pertimbangan hukum", "Facts": "Fakta",
    "Any of four": "Setidaknya satu dari empat bagian",
    "Exact integer followed by days": r"Bilangan bulat diikuti kata \emph{hari}",
    "Charge-family quantiles": "Kuantil rumpun dakwaan",
    "Reference conformal, all": "Acuan konformal, seluruh uji",
    "Reference conformal, matched": "Acuan konformal, uji sepadan",
    "Mondrian normalized split conformal": "Mondrian ternormalisasi",
    "Normalized split conformal": "Konformal ternormalisasi",
    "Direct": "Langsung", "Article path": "Jalur pasal", "Length-class path": "Jalur kelas",
    "Charge family": "Rumpun dakwaan", "Mapped article": "Pasal terpetakan",
    "Recorded length class": "Kelas durasi tercatat",
}

STEMS = (
    "tab_cp_headline", "tab_ch4_tail", "tab_ch4_paired", "tab_positive_headline",
    "tab_positive_groups", "tab_zero_misses", "tab_utility_splits", "tab_duration_audit",
    "tab_revision_baselines", "tab_demand_splits", "tab_width_deciles", "tab_rq3_primary_gaps",
)

CLAIMS = (
    "Efisiensi interval", "Cakupan gabungan label tunggal", "Akurasi titik",
    "Kesulitan label", "Cakupan dan lebar himpunan label",
)
EVIDENCE = (
    "WIS jalur pasal dan kelas masing-masing {} dan {}, dibandingkan {} pada jalur langsung.",
    r"Cakupan gabungan jalur pasal {}\% dan kelas {}\%, di bawah batas akurasi dakwaan {}\%.",
    "MAE jalur langsung {}, jalur pasal {}, dan jalur kelas {} tahun.",
    r"Akurasi pasal {}\% dan kelas {}\%. Rerata ukuran himpunan masing-masing {} dan {} label.",
    r"Cakupan durasi biasa {}\% dan {}\%. Cakupan gabungan target ketat {}\% dan {}\% pada "
    "{} dan {} tahun. Perutean menambah lebar {} dan {} tahun.",
)
ASSESSMENTS = (
    "Tidak didukung menurut aturan preferensi.",
    "Didukung. Akurasi label membatasi cakupan gabungan.",
    "Didukung secara rata-rata. Selisih kecil pada pembagian 44 tidak konklusif.",
    "Didukung secara rata-rata. Urutan akurasi berbalik pada satu pembagian.",
    "Didukung untuk cakupan durasi biasa, rerata cakupan gabungan ketat, dan biaya perutean. "
    "Target ketat tidak tercapai pada semua pembagian.",
)
REFERENCES = (
    r"Tabel~\ref{tab:cascade-compare} dan~\ref{tab:rq3-primary-gaps}.",
    r"Tabel~\ref{tab:cascade-compare}.",
    r"Tabel~\ref{tab:cascade-compare}.",
    r"Tabel~\ref{tab:cascade-stage}.",
    r"Tabel~\ref{tab:cascade-sets-compare}.",
)


def assessment_tables(source, out):
    frame = (source / "tab_ch4_hypotheses.tex").read_text(encoding="utf-8")
    rows = frame.split(r"\midrule")[1].split(r"\bottomrule")[0].strip().splitlines()
    localized = []
    for content, claim, evidence, verdict in zip(rows, CLAIMS, EVIDENCE, ASSESSMENTS, strict=True):
        data = re.findall(r"\b\d+\.\d+\b", content.split(" & ")[1])
        localized.append(" & ".join((claim, evidence.format(*[n.replace(".", ",") for n in data]), verdict)) + r" \\")
    start, end = frame.split(r"\midrule")[0], frame.split(r"\bottomrule")[1]
    start = start.replace("Claim or diagnostic & Evidence across splits & Assessment",
                          "Klaim atau diagnostik & Bukti lintas pembagian & Penilaian")
    (out / "tab_ch4_hypotheses.tex").write_text(
        start + r"\midrule" + "\n" + "\n".join(localized) + "\n" + r"\bottomrule" + end, encoding="utf-8")
    scorecard = (source / "tab_ch5_hypotheses.tex").read_text(encoding="utf-8")
    start, end = scorecard.split(r"\midrule")[0], scorecard.split(r"\bottomrule")[1]
    start = start.replace("Claim or diagnostic & Evidence & Assessment",
                          "Klaim atau diagnostik & Bukti pada Bab 4 & Penilaian")
    summary = [
        ("Hipotesis RQ1",r"WIS dan lebar dibanding BL-GAUSS (Tabel~\ref{tab:ch4-paired}).",
         r"CP-MSCN mencapai 90,26\% pada 2,85 tahun. Cakupan sangat ringan 82,97\%. Cakupan berat 89,87\%, dengan 9,64\% di atas batas atas."),
        ("Kalibrasi ulang",r"PM-BLEND (Tabel~\ref{tab:redraw}).",
         "CP-MSCN unggul pada 300 pengulangan. Urutan lengkap terulang 131 kali."),
        ("RQ1a",r"Tuntutan dan durasi positif (Bagian~\ref{sec:revision-checks}).",r"MAE tuntutan mendekati PM-BLEND. Cakupan sangat ringan tetap rendah setelah kalibrasi ulang."),
        ("RQ1a: tahun perkara",r"Putusan uji yang sama (Tabel~\ref{tab:temporal}).",
         r"Kalibrasi awal mencapai 93,93\% pada 3,71 tahun, dibandingkan 92,02\% pada 2,90 tahun. Ukuran kalibrasi berbeda."),
        ("RQ1a: telaah galat",r"Galat terbesar (Tabel~\ref{tab:miss-review}).",
         "Sebanyak 13 luaran di atas dan tujuh di bawah. Enam luaran di bawah cocok dengan pidana pengganti denda."),
        ("Hipotesis RQ2",r"Peringkat WIS dan anggaran kalibrasi (Bagian~\ref{subsec:prelim-rq2}).",
         "Pemenang konsisten. Urutan lengkap kurang stabil. Kestabilan lintas anggaran belum teruji."),
        ("Acuan alternatif",r"PM-RIDGE (Tabel~\ref{tab:ridge}).",
         "CF-B sedikit menurunkan WIS rata-rata. Peningkatan hanya terjadi pada seed 44."),
        *zip(CLAIMS, REFERENCES, ASSESSMENTS),
    ]
    (out / "tab_ch5_hypotheses.tex").write_text(
        start + r"\midrule" + "\n" + "\n".join(" & ".join(row) + r" \\" for row in summary)
        + "\n" + r"\bottomrule" + end, encoding="utf-8")


def localize_table(source, out, stem):
    choices = "|".join(map(re.escape, sorted(HEADINGS, key=len, reverse=True)))
    pattern = re.compile(rf"(?<![\w-])(?:{choices})(?![\w-])")
    out.mkdir(parents=True, exist_ok=True)
    content = (source / (stem + ".tex")).read_text(encoding="utf-8")
    content = pattern.sub(lambda match: HEADINGS[match[0]], content)
    content = re.sub(r"(?<!\w)(\d+)th(?= &)", r"\1", content)
    content = re.sub(r"(?<![\w])\d{1,3}(?:,\d{3})+(?!\d)|(?<!\w)\d+\.\d+(?!\w)",
                     lambda match: match[0].translate(str.maketrans(".,", ",.")), content)
    (out / (stem + ".tex")).write_text(content, encoding="utf-8")


def localize(source, out):
    for stem in STEMS:
        localize_table(source, out, stem)
    assessment_tables(source, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    localize(args.source, args.out)


