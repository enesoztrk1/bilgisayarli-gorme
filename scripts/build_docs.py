"""Dokümanlardaki sayıları ve kod satır numaralarını gerçek çıktılardan otomatik yazar.

Dokümanlarda elle sayı YAZILMAZ. Bunun yerine işaretli bölgeler kullanılır:

    <!-- AUTO:anahtar -->...eski içerik...<!-- /AUTO -->

Bu script, `run_comparison.py` çıktılarını (ozet.json, karsilastirma.csv),
pytest sonucunu (results/pytest.xml) ve kaynak dosyaları okuyup işaretli
bölgelerin içini yeniden yazar. İki tür anahtar vardır:
  * adlandırılmış bloklar (ör. "tablo_dogruluk", "konum_fft")
  * satır numaraları: "L src/our_matcher.py | def fft1d("  → o metnin geçtiği satır

Ayrıca sunum_materyali/ klasörünü (grafikler, tablo PNG/CSV, formül görselleri,
örnek yan yana çıktılar) üretir.

Çalıştırma:  .venv\\Scripts\\python scripts\\build_docs.py
(`run_comparison.py` bitince bunu kendiliğinden çağırır.)
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DOCUMENTS = ("README.md", "docs/SUNUM_NOTLARI.md", "docs/DEMO_SENARYOSU.md", "sunum_materyali/SLAYT_ICERIKLERI.md")
AUTO_PATTERN = re.compile(r"<!-- AUTO:(?P<key>.+?) -->(?P<body>.*?)<!-- /AUTO -->", re.S)
METHODS = ("TM_SQDIFF", "TM_SQDIFF_NORMED", "TM_CCORR", "TM_CCORR_NORMED", "TM_CCOEFF", "TM_CCOEFF_NORMED")

# Kod turu: (dosya, satırı bulan benzersiz metin, sunumda ne söylenecek)
CODE_TOUR: tuple[tuple[str, str, str], ...] = (
    (
        "src/opencv_matcher.py",
        "return cv2.matchTemplate(",
        "Çıktı 1'in tamamı tek satır: OpenCV skor haritasını üretir.",
    ),
    ("src/opencv_matcher.py", "cv2.minMaxLoc(score_map)", "En iyi konum: SQDIFF'te min_loc, diğerlerinde max_loc."),
    ("src/our_matcher.py", "def match_template(", "Ortak arayüz: `variant` ile naif / doğrudan toplam / FFT seçilir."),
    ("src/our_matcher.py", "for y in range(out_h):", "Naif sürüm: template'i piksel piksel kaydıran iç içe döngü."),
    ("src/our_matcher.py", "numerator[y, x] = np.sum((tpl - window) ** 2)", "Formülün kendisi: Σ(T − I)²."),
    (
        "src/our_matcher.py",
        "window_centered = window - window.mean(axis=(0, 1))",
        "CCOEFF: pencerenin ortalaması çıkarılır.",
    ),
    ("src/our_matcher.py", "def integral_image(", "Integral görüntü: iki cumsum, başa sıfır satır/sütun."),
    (
        "src/our_matcher.py",
        "return ii[h:, w:] - ii[:-h, w:] - ii[h:, :-w] + ii[:-h, :-w]",
        "4 köşe formülü, tüm pencereler için tek satırda.",
    ),
    (
        "src/our_matcher.py",
        "windows = sliding_window_view(strip, w, axis=1)",
        "Doğrudan toplam: kopyasız kayan pencere görünümü.",
    ),
    ("src/our_matcher.py", 'result += np.einsum("ijk,k->ij"', "Template satırıyla iç çarpım, sonuç biriktirilir."),
    ("src/our_matcher.py", "def bit_reversed_indices(", "FFT 1. adım: bit-ters sıralama."),
    ("src/our_matcher.py", "twiddle = np.exp(", "FFT 2. adım: dönme çarpanları e^(−2πik/N)."),
    ("src/our_matcher.py", "np.add(src[..., 0, :], wb, out=dst[..., 0, :])", "Kelebek: üst = a + w·b, alt = a − w·b."),
    ("src/our_matcher.py", "def fft2d(", "2B FFT = satırlara 1B FFT + sütunlara 1B FFT."),
    (
        "src/our_matcher.py",
        "packed.real[:, :height, :width] = image_planes",
        "Sıfır doldurma + görüntü/template'i tek FFT'ye paketleme.",
    ),
    (
        "src/our_matcher.py",
        "spectrum = np.sum(image_spectrum * np.conj(template_spectrum), axis=0)",
        "Korelasyon teoremi: F(I)·conj(F(T)).",
    ),
    ("src/our_matcher.py", "def _scores_from_correlation(", "OpenCV'nin common_matchTemplate'i: 6 yöntem 3 terimden."),
    (
        "src/our_matcher.py",
        "numerator = np.maximum(window_sqsum - 2.0 * cross + template_sqsum, 0.0)",
        "SQDIFF açılımı + 0'a kırpma.",
    ),
    ("src/our_matcher.py", "numerator -= template_mean[c] * window_sum_per_channel[c]", "ΣT′I′ = ΣTI − T̄·ΣI."),
    ("src/our_matcher.py", "def apply_normalization(", "Normalizasyon ve OpenCV'nin kenar durum kuralları."),
    (
        "src/our_matcher.py",
        "too_small = diff2 <= np.minimum(0.5, 10.0 * FLT_EPSILON * window_sqsum)",
        "Düz bölge koruması (NaN/inf yok).",
    ),
    ("src/postprocess.py", "def min_max_loc(", "Kendi minMaxLoc'umuz: satır öncelikli, ilk rastlanan."),
    ("src/postprocess.py", "def non_max_suppression(", "Kendi NMS'imiz: en iyiyi tut, örtüşenleri at."),
)


# ---------------------------------------------------------------------------
# Veri okuma ve biçimlendirme
# ---------------------------------------------------------------------------


def load_results(results_dir: Path) -> tuple[dict, list[dict]]:
    summary = json.loads((results_dir / "ozet.json").read_text(encoding="utf-8"))
    with open(results_dir / "karsilastirma.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    return summary, rows


def fnum(value: float | None, digits: int = 3) -> str:
    """Süreleri okunaklı yaz: 0.177 → '0.177', 4.38 → '4.38', 218.1 → '218'."""
    if value is None:
        return "—"
    if value >= 100:
        return f"{value:.0f}"
    if value >= 10:
        return f"{value:.1f}"
    return f"{value:.{digits - 1}f}" if value >= 1 else f"{value:.{digits}f}"


def span(values: list[float], unit: str = "") -> str:
    low, high = min(values), max(values)
    return f"{fnum(low)}{unit}" if fnum(low) == fnum(high) else f"{fnum(low)}–{fnum(high)}{unit}"


def md_table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n" + "\n".join(lines) + "\n"


def line_of(path: str, needle: str) -> int:
    """`needle` metninin dosyada geçtiği satır numarası (1'den başlar); tek olmalı."""
    lines = (ROOT / path).read_text(encoding="utf-8").splitlines()
    hits = [i + 1 for i, line in enumerate(lines) if needle in line]
    if len(hits) != 1:
        raise ValueError(f"'{needle}' {path} içinde {len(hits)} kez geçiyor (tam 1 olmalı).")
    return hits[0]


def pytest_counts() -> str:
    """results/pytest.xml (JUnit) dosyasından test sayıları."""
    path = ROOT / "results" / "pytest.xml"
    if not path.is_file():
        return "henüz çalıştırılmadı"
    root = ET.parse(path).getroot()
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    total = int(suite.get("tests", 0))
    failed = int(suite.get("failures", 0)) + int(suite.get("errors", 0))
    skipped = int(suite.get("skipped", 0))
    passed = total - failed - skipped
    text = f"{total} test: {passed} geçti"
    if failed:
        text += f", {failed} başarısız"
    if skipped:
        text += f", {skipped} atlandı"
    return text


# ---------------------------------------------------------------------------
# Bloklar
# ---------------------------------------------------------------------------


def build_blocks(summary: dict, rows: list[dict], results_dir: Path) -> dict[str, str]:
    main, small = summary["main_scene"], summary["small_scene"]
    timing = summary["timing"]
    main_gray = [t for t in timing if t["scene"] == main and t["mode"] == "gray"]
    main_color = [t for t in timing if t["scene"] == main and t["mode"] == "color"]
    small_gray = [t for t in timing if t["scene"] == small and t["mode"] == "gray"]
    sizes = summary["sizes"]
    main_img, main_tpl = sizes[main]["image"], sizes[main]["template"]
    small_img, small_tpl = sizes[small]["image"], sizes[small]["template"]
    n = summary["comparisons"]

    def per_method(method: str, key: str) -> int:
        return sum(r[key] == "True" for r in rows if r["method"] == method)

    total_per_method = n // len(METHODS)
    accuracy = md_table(
        [
            "Yöntem",
            "En kötü göreli hata (doğrudan)",
            "En kötü göreli hata (FFT)",
            "Konum aynı (doğrudan)",
            "Konum aynı (FFT)",
        ],
        [
            [
                m,
                f"{summary['worst_relative_direct'][m]:.1e}",
                f"{summary['worst_relative_fft'][m]:.1e}",
                f"{per_method(m, 'same_location')}/{total_per_method}",
                f"{per_method(m, 'fft_same_location')}/{total_per_method}",
            ]
            for m in METHODS
        ],
    )
    time_table = md_table(
        ["Yöntem", "OpenCV gri", "Doğrudan gri", "FFT gri", "OpenCV renkli", "Doğrudan renkli", "FFT renkli"],
        [
            [
                g["method"],
                f"{fnum(g['opencv_ms'])} ms",
                f"{fnum(g['direct_ms'])} ms",
                f"{fnum(g['fft_ms'])} ms",
                f"{fnum(c['opencv_ms'])} ms",
                f"{fnum(c['direct_ms'])} ms",
                f"{fnum(c['fft_ms'])} ms",
            ]
            for g, c in zip(main_gray, main_color)
        ],
    )
    naive_ratios = [t["naive_ms"] / t["direct_ms"] for t in small_gray]
    naive_table = md_table(
        ["Yöntem", "Naif", "Doğrudan toplam", "Kendi FFT'miz", "OpenCV", "Naif / doğrudan"],
        [
            [
                t["method"],
                f"{fnum(t['naive_ms'])} ms",
                f"{fnum(t['direct_ms'])} ms",
                f"{fnum(t['fft_ms'])} ms",
                f"{fnum(t['opencv_ms'])} ms",
                f"{r:.0f}×",
            ]
            for t, r in zip(small_gray, naive_ratios)
        ],
    )
    sweep = summary["sweep"]
    sweep_table = md_table(
        ["Template", "OpenCV", "Doğrudan toplam", "Kendi FFT'miz", "Hızlı olan (bizim)"],
        [
            [
                f"{s['template_size']}×{s['template_size']}",
                f"{fnum(s['opencv_ms'])} ms",
                f"{fnum(s['direct_ms'])} ms",
                f"{fnum(s['fft_ms'])} ms",
                "FFT" if s["fft_ms"] < s["direct_ms"] else "Doğrudan",
            ]
            for s in sweep
        ],
    )
    crossover = next((s["template_size"] for s in sweep if s["fft_ms"] < s["direct_ms"]), None)
    largest = sweep[-1]
    robust = summary["robustness"]
    robust_table = md_table(
        ["Bozulma", *[m.replace("TM_", "").replace("_NORMED", "_N") for m in METHODS], "Başarılı"],
        [[r["bozulma"], *["✓" if r[m] >= 0.5 else "✗" for m in METHODS], f"{r['basarili']}/6"] for r in robust],
    )
    robust_by_label = {r["bozulma"]: r for r in robust}

    def robust_count(label: str) -> str:
        return f"{robust_by_label[label]['basarili']}/6" if label in robust_by_label else "—"

    def robust_survivors(label: str) -> str:
        r = robust_by_label.get(label)
        names = [m for m in METHODS if r and r[m] >= 0.5]
        return ", ".join(names) if names else "hiçbiri"

    stamp = datetime.fromtimestamp((results_dir / "ozet.json").stat().st_mtime).strftime("%d.%m.%Y %H:%M")
    code_tour = md_table(
        ["#", "Dosya : satır", "Ne anlatılacak"],
        [[str(i), f"`{path}:{line_of(path, needle)}`", say] for i, (path, needle, say) in enumerate(CODE_TOUR, 1)],
    )

    return {
        "rapor_bilgisi": (
            f"Bu sayılar `scripts/run_comparison.py` çalıştırmasından ({stamp}, süre ölçümü: 1 ısınma + "
            f"{summary['repeats']} tekrar, medyan) `scripts/build_docs.py` ile otomatik yazıldı."
        ),
        "sahne_sayisi": str(len(summary["scenes"])),
        "karsilastirma_sayisi": str(n),
        "konum_dogrudan": f"{summary['same_location_direct']}/{n}",
        "konum_fft": f"{summary['same_location_fft']}/{n}",
        "en_kotu_goreli": f"{max(summary['worst_relative_direct'].values()):.1e}",
        "en_kotu_goreli_fft": f"{max(summary['worst_relative_fft'].values()):.1e}",
        "fft_dogrudan_fark": f"{summary['max_fft_vs_direct_relative']:.0e}",
        "tablo_dogruluk": accuracy,
        "ana_sahne": f"`{main}` ({main_img[0]}×{main_img[1]}, template {main_tpl[0]}×{main_tpl[1]})",
        "kucuk_sahne": f"`{small}` ({small_img[0]}×{small_img[1]}, template {small_tpl[0]}×{small_tpl[1]})",
        "tablo_sure": time_table,
        "sure_opencv_gri": span([t["opencv_ms"] for t in main_gray], " ms"),
        "sure_dogrudan_gri": span([t["direct_ms"] for t in main_gray], " ms"),
        "sure_fft_gri": span([t["fft_ms"] for t in main_gray], " ms"),
        "sure_dogrudan_renkli": span([t["direct_ms"] for t in main_color], " ms"),
        "sure_fft_renkli": span([t["fft_ms"] for t in main_color], " ms"),
        "opencv_kat": span([t["direct_ms"] / t["opencv_ms"] for t in main_gray]) + " kat",
        "tablo_naif": naive_table,
        "naif_hizlanma": f"{min(naive_ratios):.0f}–{max(naive_ratios):.0f} kat",
        "sure_naif": span([t["naive_ms"] for t in small_gray], " ms"),
        "tablo_sablon": sweep_table,
        "fft_kesisim": f"{crossover}×{crossover}" if crossover else "ölçülen aralıkta yok",
        "fft_en_buyuk": (
            f"{largest['template_size']}×{largest['template_size']} template'te doğrudan toplam "
            f"{fnum(largest['direct_ms'])} ms, FFT {fnum(largest['fft_ms'])} ms "
            f"({largest['direct_ms'] / largest['fft_ms']:.1f} kat)"
        ),
        "fft_sabit": span([s["fft_ms"] for s in sweep], " ms"),
        "tablo_dayaniklilik": robust_table,
        "dayaniklilik_olcek07": robust_count("Ölçek 0.7"),
        "dayaniklilik_olcek08": robust_survivors("Ölçek 0.8"),
        "dayaniklilik_donme20": robust_survivors("Dönme 20°"),
        "dayaniklilik_donme10": robust_survivors("Dönme 10°"),
        "dayaniklilik_parlaklik": robust_count("Parlaklık +80"),
        "test_sayisi": pytest_counts(),
        "kod_turu": code_tour,
    }


def resolve(key: str, blocks: dict[str, str]) -> str:
    if key.startswith("L "):  # satır numarası: "L dosya | metin"
        path, needle = (part.strip() for part in key[2:].split("|", 1))
        return str(line_of(path, needle))
    if key not in blocks:
        raise KeyError(f"Bilinmeyen AUTO anahtarı: {key}")
    return blocks[key]


def update_document(path: Path, blocks: dict[str, str]) -> int:
    text = path.read_text(encoding="utf-8")
    count = 0

    def replace(match: re.Match) -> str:
        nonlocal count
        count += 1
        return f"<!-- AUTO:{match['key']} -->{resolve(match['key'], blocks)}<!-- /AUTO -->"

    new_text = AUTO_PATTERN.sub(replace, text)
    path.write_text(new_text, encoding="utf-8")
    return count


# ---------------------------------------------------------------------------
# Sunum materyali
# ---------------------------------------------------------------------------


def build_materials(summary: dict, results_dir: Path, out_dir: Path) -> None:
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    from src import opencv_matcher, our_matcher  # noqa: PLC0415
    from src.robustness import Degradation, run_trial  # noqa: PLC0415
    from src.utils import convert_mode, load_image, save_image  # noqa: PLC0415
    from src.visualize import (  # noqa: PLC0415
        OPENCV_COLOR,
        OURS_COLOR,
        difference_heatmap,
        draw_matches,
        score_heatmap,
        side_by_side,
    )

    charts = out_dir / "grafikler"
    charts.mkdir(parents=True, exist_ok=True)
    for png in results_dir.glob("*.png"):
        shutil.copy2(png, charts / png.name)

    # Sonuç tablosu (CSV + PNG)
    main = summary["main_scene"]
    timing = {t["method"]: t for t in summary["timing"] if t["scene"] == main and t["mode"] == "gray"}
    header = ["Yöntem", "Göreli hata (doğr.)", "Göreli hata (FFT)", "OpenCV ms", "Doğrudan ms", "FFT ms"]
    table_rows = [
        [
            m,
            f"{summary['worst_relative_direct'][m]:.1e}",
            f"{summary['worst_relative_fft'][m]:.1e}",
            fnum(timing[m]["opencv_ms"]),
            fnum(timing[m]["direct_ms"]),
            fnum(timing[m]["fft_ms"]),
        ]
        for m in METHODS
    ]
    with open(out_dir / "sonuc_tablosu.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(table_rows)
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.axis("off")
    table = ax.table(cellText=table_rows, colLabels=header, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1, 1.9)
    for (r, _), cell in table.get_celld().items():
        cell.set_edgecolor("#d8d7d2")
        if r == 0:
            cell.set_facecolor("#f1f0ec")
            cell.set_text_props(weight="bold")
    ax.set_title(
        f"OpenCV ile karşılaştırma — konum aynı: {summary['same_location_direct']}/{summary['comparisons']} "
        f"(doğrudan), {summary['same_location_fft']}/{summary['comparisons']} (FFT). Süreler: {main}, gri",
        fontsize=12,
        loc="left",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "sonuc_tablosu.png", dpi=200)
    plt.close(fig)

    # Formül görselleri (matplotlib mathtext — LaTeX kurulumu gerekmez)
    formulas = {
        "01_sqdiff": r"$R_{SQDIFF}=\sum_{x',y'}\left(T(x',y')-I(x+x',y+y')\right)^2$",
        "02_sqdiff_normed": r"$R_{SQDIFF\_NORMED}=\dfrac{\sum (T-I)^2}{\sqrt{\sum T^2\cdot\sum I^2}}$",
        "03_ccorr": r"$R_{CCORR}=\sum T\cdot I$",
        "04_ccorr_normed": r"$R_{CCORR\_NORMED}=\dfrac{\sum T\cdot I}{\sqrt{\sum T^2\cdot\sum I^2}}$",
        "05_ccoeff": r"$R_{CCOEFF}=\sum T'\cdot I',\quad T'=T-\bar{T},\ I'=I-\bar{I}$",
        "06_ccoeff_normed": r"$R_{CCOEFF\_NORMED}=\dfrac{\sum T'\cdot I'}{\sqrt{\sum T'^2\cdot\sum I'^2}}$",
        "07_acilimlar": r"$\sum(T-I)^2=\sum I^2-2\sum TI+\sum T^2,\quad \sum T'I'=\sum TI-\bar{T}\sum I$",
        "08_integral": r"$S=ii(D)-ii(B)-ii(C)+ii(A)$",
        "09_korelasyon_teoremi": (
            r"$I\star T=\mathcal{F}^{-1}\left(\mathcal{F}(I)\cdot\overline{\mathcal{F}(T)}\right)$"
        ),
        "10_kelebek": r"$X_{ust}=a+w\,b,\quad X_{alt}=a-w\,b,\quad w=e^{-2\pi i k/N}$",
    }
    formula_dir = out_dir / "formuller"
    formula_dir.mkdir(exist_ok=True)
    for name, tex in formulas.items():
        fig = plt.figure(figsize=(10, 1.4))
        fig.text(0.02, 0.5, tex, fontsize=26, va="center")
        fig.savefig(formula_dir / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.15, facecolor="white")
        plt.close(fig)

    # Örnek yan yana çıktılar
    samples = Path(summary.get("samples_dir", ROOT / "data" / "samples"))
    examples = out_dir / "ornek_ciktilar"
    examples.mkdir(exist_ok=True)
    method = "TM_CCOEFF_NORMED"
    image = load_image(samples / main)
    template = load_image(samples / "templates" / main)
    size = (template.shape[1], template.shape[0])
    cv_map = opencv_matcher.match_template(image, template, method)
    our_map = our_matcher.match_template(image, template, method, "fft")
    cv_best = opencv_matcher.find_best_match(cv_map, method, size)
    our_best = our_matcher.find_best_match(our_map, method, size)
    save_image(
        examples / "1_yan_yana_tespit.png",
        side_by_side(
            [draw_matches(image, [cv_best], OPENCV_COLOR), draw_matches(image, [our_best], OURS_COLOR)],
            [f"OpenCV: ({cv_best.x},{cv_best.y})", f"Bizim (FFT): ({our_best.x},{our_best.y})"],
        ),
    )
    save_image(
        examples / "2_yan_yana_skor_ve_fark.png",
        side_by_side(
            [
                score_heatmap(cv_map, method, cv_best),
                score_heatmap(our_map, method, our_best),
                difference_heatmap(abs(cv_map.astype(float) - our_map)),
            ],
            ["OpenCV skor haritasi", "Bizim skor haritasi", f"|fark| max {abs(cv_map - our_map).max():.1e}"],
        ),
    )
    for index, (scene, threshold) in enumerate((("2_coklu_sahne.png", 0.8), ("5_gercek_paralar.png", 0.6)), 3):
        if not (samples / scene).is_file():
            continue
        image = load_image(samples / scene)
        template = load_image(samples / "templates" / scene)
        size = (template.shape[1], template.shape[0])
        cv_found = opencv_matcher.find_all_matches(
            opencv_matcher.match_template(image, template, method), method, size, threshold
        )
        our_found = our_matcher.find_all_matches(
            our_matcher.match_template(image, template, method), method, size, threshold
        )
        save_image(
            examples / f"{index}_coklu_{Path(scene).stem}.png",
            side_by_side(
                [draw_matches(image, cv_found, OPENCV_COLOR, True), draw_matches(image, our_found, OURS_COLOR, True)],
                [f"OpenCV: {len(cv_found)} nesne (esik {threshold})", f"Bizim: {len(our_found)} nesne"],
            ),
        )
    gray = convert_mode(load_image(samples / main), "gray")
    gray_template = convert_mode(load_image(samples / "templates" / main), "gray")
    best = opencv_matcher.find_best_match(opencv_matcher.match_template(gray, gray_template, method), method, size)
    panels, titles = [], []
    for label, degradation in (("Bozulma yok", Degradation()), ("Olcek 0.7", Degradation(scale=0.7))):
        degraded, _truth, results = run_trial(gray, gray_template, (best.x, best.y), degradation)
        found = next(m for name, m, _ in results if name == method)
        iou = next(i for name, _, i in results if name == method)
        canvas = draw_matches(degraded, [found], (12, 163, 12) if iou >= 0.5 else (59, 59, 208))
        panels.append(canvas)
        titles.append(f"{label}: IoU {iou:.2f}")
    save_image(examples / "5_dayaniklilik_olcek.png", side_by_side(panels, titles))


def build(results_dir: Path | None = None, docs_root: Path | None = None, materials: bool = True) -> None:
    results_dir = results_dir or ROOT / "results" / "comparison"
    docs_root = docs_root or ROOT
    summary, rows = load_results(results_dir)
    blocks = build_blocks(summary, rows, results_dir)
    for relative in DOCUMENTS:
        path = docs_root / relative
        if path.is_file():
            count = update_document(path, blocks)
            print(f"  {relative}: {count} otomatik bölge güncellendi")
    if materials:
        build_materials(summary, results_dir, docs_root / "sunum_materyali")
        print(f"  sunum_materyali/ üretildi: {docs_root / 'sunum_materyali'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Dokümanları ve sunum materyalini güncelle")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results" / "comparison")
    parser.add_argument("--no-materials", action="store_true", help="yalnızca dokümanları güncelle")
    args = parser.parse_args()
    build(args.results_dir, materials=not args.no_materials)


if __name__ == "__main__":
    main()
