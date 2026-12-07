"""ÇIKTI 2 — Bizim implementasyonumuzun OpenCV ile karşılaştırma raporu.

Ölçülenler:
  * Doğruluk (tüm sahneler × gri/renkli × 6 yöntem): OpenCV ile skor farkı
    (maksimum / ortalama mutlak fark, göreli hata), en iyi konum, IoU —
    hem doğrudan toplam hem kendi FFT'miz için
  * Süre (ana sahne, gri + renkli): OpenCV / doğrudan toplam / FFT
  * Naif / doğrudan toplam / FFT / OpenCV hızı (en küçük sahnede)
  * Template boyutu taraması: doğrudan toplam O(N·n), FFT ise template'ten bağımsız
  * Dayanıklılık deneyi: ölçek, dönme, parlaklık, gürültü, bulanıklık

Çıktılar (--output-dir, varsayılan results/comparison/):
  karsilastirma.csv, sablon_boyutu.csv, dayaniklilik.csv, ozet.json
  sure_karsilastirma.png, naif_dogrudan_fft_opencv.png, sablon_boyutu_sure.png,
  hata_karsilastirma.png, skor_haritalari.png
Sonunda (varsayılan olarak) `build_docs.py` çağrılır: README, sunum notları ve
sunum_materyali/ içindeki sayılar bu çıktılardan otomatik güncellenir.

Çalıştırma:  .venv\\Scripts\\python scripts\\run_comparison.py [--repeats 3] [--no-docs]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # ekransız ortamda da PNG üretilebilsin
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src import opencv_matcher, our_matcher
from src.compare import compare_method, difference_map, time_function
from src.postprocess import similarity_map
from src.robustness import STANDARD_DEGRADATIONS, SUCCESS_IOU, run_trial
from src.utils import METHODS, convert_mode, disable_power_throttling, list_sample_images, load_image
from src.visualize import FFT_HEX, NAIVE_HEX, OPENCV_HEX, OURS_HEX

PREFERRED_MAIN_SCENE = "1_tekil_sahne.png"
SWEEP_METHOD = "TM_CCOEFF_NORMED"
SWEEP_SIZES = (16, 32, 48, 64, 96, 128, 160)

# Grafik stili: sade, okunaklı, projektöre uygun
INK, INK_MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK_MUTED,
        "xtick.color": INK_MUTED,
        "ytick.color": INK_MUTED,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
SHORT = {m: m.replace("TM_", "").replace("_NORMED", "\nNORMED") for m in METHODS}


def scene_pairs(samples_dir: Path) -> list[Path]:
    """Hazır template'i olan sahneler."""
    return [p for p in list_sample_images(samples_dir) if (samples_dir / "templates" / p.name).is_file()]


def load_pair(samples_dir: Path, name: str, mode: str) -> tuple[np.ndarray, np.ndarray]:
    image = convert_mode(load_image(samples_dir / name), mode)
    template = convert_mode(load_image(samples_dir / "templates" / name), mode)
    return image, template


def print_table(title: str, header: list[str], rows: list[list[str]]) -> None:
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(header)]
    line = "  ".join("-" * w for w in widths)
    print(f"\n{title}\n{line}")
    print("  ".join(h.ljust(w) if i == 0 else h.rjust(w) for i, (h, w) in enumerate(zip(header, widths))))
    print(line)
    for r in rows:
        print("  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(r, widths))))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def ms(seconds: float | None) -> float | None:
    return None if seconds is None else seconds * 1000


# ---------------------------------------------------------------------------
# Grafikler
# ---------------------------------------------------------------------------


def _style_axis(ax: plt.Axes, ylabel: str) -> None:
    ax.set_yscale("log")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)


def _label_bars(ax: plt.Axes, bars, fmt: str) -> None:
    for bar in bars:
        ax.annotate(
            fmt.format(bar.get_height()),
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            color=INK_MUTED,
        )


def plot_grouped_times(series: dict[str, tuple[list[float], str]], title: str, path: Path, dpi: int) -> None:
    """Yöntem başına gruplanmış süre çubukları (ms, log ölçek)."""
    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(METHODS))
    width = 0.84 / len(series)
    for i, (label, (values, color)) in enumerate(series.items()):
        offset = (i - (len(series) - 1) / 2) * width
        bars = ax.bar(x + offset, values, width * 0.92, label=label, color=color)
        _label_bars(ax, bars, "{:.3g}")
    ax.set_xticks(x, [SHORT[m] for m in METHODS])
    _style_axis(ax, "Süre (ms, log ölçek)")
    ax.set_title(title, loc="left")
    ax.legend(frameon=False, loc="upper left", ncols=len(series))
    ax.margins(y=0.18)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def plot_sweep(rows: list[dict], path: Path, dpi: int) -> None:
    """Template boyutu → süre: doğrudan toplam büyür, FFT sabit kalır."""
    fig, ax = plt.subplots(figsize=(11, 5))
    sizes = [r["template_size"] for r in rows]
    for key, label, color in (
        ("opencv_ms", "OpenCV", OPENCV_HEX),
        ("direct_ms", "Bizim — doğrudan toplam", OURS_HEX),
        ("fft_ms", "Bizim — kendi FFT'miz", FFT_HEX),
    ):
        values = [r[key] for r in rows]
        ax.plot(sizes, values, marker="o", markersize=8, linewidth=2, color=color, label=label)
        ax.annotate(
            f"{values[-1]:.3g} ms",
            (sizes[-1], values[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=INK_MUTED,
        )
    ax.set_xticks(sizes, [f"{s}×{s}" for s in sizes])
    _style_axis(ax, "Süre (ms, log ölçek)")
    ax.set_xlabel("Template boyutu")
    ax.set_title(f"Template büyüdükçe süre — {SWEEP_METHOD}, gri", loc="left")
    ax.legend(frameon=False, loc="upper left")
    ax.margins(x=0.1)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def plot_errors(direct: list[float], fft: list[float], path: Path, dpi: int) -> None:
    fig, ax = plt.subplots(figsize=(12, 4.8))
    x = np.arange(len(METHODS))
    series = ((-0.2, direct, "Doğrudan toplam", OURS_HEX), (0.2, fft, "Kendi FFT'miz", FFT_HEX))
    for offset, values, label, color in series:
        bars = ax.bar(x + offset, values, 0.37, label=label, color=color)
        _label_bars(ax, bars, "{:.1e}")
    ax.set_xticks(x, [SHORT[m] for m in METHODS])
    _style_axis(ax, "Göreli hata (log ölçek)")
    ax.set_title("OpenCV ile en kötü göreli fark (tüm sahneler, gri + renkli)", loc="left")
    ax.legend(frameon=False, loc="upper left")
    ax.margins(y=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def plot_score_maps(results: list[dict], path: Path, dpi: int) -> None:
    """6 satır × 3 sütun: OpenCV haritası, bizim haritamız, |fark|."""
    fig, axes = plt.subplots(len(results), 3, figsize=(11, 2.9 * len(results)))
    for row_axes, r in zip(axes, results):
        method = r["method"]
        diff = difference_map(r["opencv_map"], r["our_map"])
        panels = [
            (similarity_map(r["opencv_map"], method), "viridis", f"OpenCV — {method}"),
            (similarity_map(r["our_map"], method), "viridis", "Bizim implementasyon"),
            (diff, "inferno", f"|fark|  (max {diff.max():.2e})"),
        ]
        for ax, (data, cmap, title) in zip(row_axes, panels):
            im = ax.imshow(data, cmap=cmap)
            ax.set_title(title, fontsize=10, loc="left")
            ax.set_xticks([])
            ax.set_yticks([])
        fig.colorbar(im, ax=row_axes[2], fraction=0.046, pad=0.04)
    fig.suptitle("Skor haritaları (parlak = iyi eşleşme)", x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Deneyler
# ---------------------------------------------------------------------------


def template_size_sweep(image: np.ndarray, repeats: int) -> list[dict]:
    """Aynı görüntüde farklı boyutlarda template ile süre ölçümü."""
    rows = []
    h, w = image.shape[:2]
    for size in SWEEP_SIZES:
        if size > min(h, w):
            continue
        y0, x0 = (h - size) // 2, (w - size) // 2
        template = image[y0 : y0 + size, x0 : x0 + size].copy()
        timings = {}
        for key, fn, extra in (
            ("opencv_ms", opencv_matcher.match_template, ()),
            ("direct_ms", our_matcher.match_template, ("optimized",)),
            ("fft_ms", our_matcher.match_template, ("fft",)),
        ):
            timings[key] = ms(time_function(fn, image, template, SWEEP_METHOD, *extra, repeats=repeats))
        rows.append({"template_size": size, **timings})
    return rows


def robustness_experiment(image: np.ndarray, template: np.ndarray) -> list[dict]:
    """Standart bozulmalar altında 6 yöntemin başarısı (gerçek konum: bozulmamış en iyi eşleşme)."""
    size = (template.shape[1], template.shape[0])
    best = opencv_matcher.find_best_match(
        opencv_matcher.match_template(image, template, "TM_CCOEFF_NORMED"), "TM_CCOEFF_NORMED", size
    )
    rows = []
    for degradation in STANDARD_DEGRADATIONS:
        _, _, results = run_trial(image, template, (best.x, best.y), degradation)
        row: dict = {"bozulma": degradation.label()}
        for method, _, iou in results:
            row[method] = round(iou, 3)
        row["basarili"] = sum(iou >= SUCCESS_IOU for _, _, iou in results)
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenCV ↔ bizim implementasyon karşılaştırması")
    parser.add_argument("--samples-dir", type=Path, default=ROOT / "data" / "samples")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "comparison")
    parser.add_argument("--repeats", type=int, default=3, help="süre ölçümünde tekrar sayısı (medyan)")
    parser.add_argument("--dpi", type=int, default=200, help="grafik çözünürlüğü (sunum için yüksek)")
    parser.add_argument("--no-docs", action="store_true", help="dokümanları otomatik güncelleme")
    args = parser.parse_args()

    disable_power_throttling()  # Windows verimlilik modu süre ölçümünü bozmasın
    samples_dir, output_dir = args.samples_dir, args.output_dir
    scenes = [p.name for p in scene_pairs(samples_dir)]
    if not scenes:
        print("Örnek bulunamadı. Önce:  python scripts/generate_samples.py")
        sys.exit(1)
    output_dir.mkdir(parents=True, exist_ok=True)

    main_scene = PREFERRED_MAIN_SCENE if PREFERRED_MAIN_SCENE in scenes else scenes[0]
    small_scene = min(scenes, key=lambda n: load_image(samples_dir / n).size)  # naif sürüm için

    # --- 1. Doğruluk (tüm sahneler) + süre (ana ve küçük sahne) --------------
    all_rows: list[dict] = []
    for scene in scenes:
        for mode in ("gray", "color"):
            image, template = load_pair(samples_dir, scene, mode)
            timed = scene in (main_scene, small_scene)
            print(
                f"Ölçülüyor: {scene} ({'gri' if mode == 'gray' else 'renkli'}, {image.shape[1]}x{image.shape[0]}, "
                f"template {template.shape[1]}x{template.shape[0]}{', süre dahil' if timed else ''})...",
                flush=True,
            )
            for method in METHODS:
                row = compare_method(
                    image,
                    template,
                    method,
                    repeats=args.repeats,
                    measure_time=timed,
                    include_naive=(scene == small_scene and mode == "gray"),
                    naive_repeats=args.repeats,
                )
                row.update(scene=scene, mode=mode)
                all_rows.append(row)

    # --- 2. Template boyutu taraması ve dayanıklılık -------------------------
    print("Ölçülüyor: template boyutu taraması...", flush=True)
    main_gray, main_gray_template = load_pair(samples_dir, main_scene, "gray")
    sweep = template_size_sweep(main_gray, args.repeats)
    print("Ölçülüyor: dayanıklılık deneyi...", flush=True)
    robustness = robustness_experiment(main_gray, main_gray_template)

    # --- Terminal tabloları ---------------------------------------------------
    for mode in ("gray", "color"):
        rows = [r for r in all_rows if r["scene"] == main_scene and r["mode"] == mode]
        print_table(
            f"TABLO 1{'a' if mode == 'gray' else 'b'} — {main_scene} ({'gri' if mode == 'gray' else 'renkli'})",
            ["Yöntem", "Max |fark|", "Göreli hata", "FFT göreli", "Konum aynı", "OpenCV ms", "Doğrudan ms", "FFT ms"],
            [
                [
                    r["method"],
                    f"{r['max_abs_diff']:.3e}",
                    f"{r['relative_error']:.2e}",
                    f"{r['fft_relative_error']:.2e}",
                    "EVET" if r["same_location"] and r["fft_same_location"] else "HAYIR",
                    f"{ms(r['opencv_time_s']):.2f}",
                    f"{ms(r['our_time_s']):.1f}",
                    f"{ms(r['fft_time_s']):.1f}",
                ]
                for r in rows
            ],
        )

    summary_rows, worst_direct, worst_fft = [], [], []
    for method in METHODS:
        rows = [r for r in all_rows if r["method"] == method]
        worst_direct.append(max(r["relative_error"] for r in rows))
        worst_fft.append(max(r["fft_relative_error"] for r in rows))
        summary_rows.append(
            [
                method,
                f"{worst_direct[-1]:.2e}",
                f"{worst_fft[-1]:.2e}",
                f"{max(r['fft_vs_direct_max_abs'] for r in rows):.1e}",
                f"{sum(r['same_location'] for r in rows)}/{len(rows)}",
                f"{sum(r['fft_same_location'] for r in rows)}/{len(rows)}",
            ]
        )
    print_table(
        f"TABLO 2 — Tüm sahneler ({len(scenes)} sahne × gri/renkli) özeti",
        ["Yöntem", "Doğrudan göreli", "FFT göreli", "FFT−doğrudan |fark|", "Konum (doğr.)", "Konum (FFT)"],
        summary_rows,
    )

    small = [r for r in all_rows if r["scene"] == small_scene and r["mode"] == "gray"]
    print_table(
        f"TABLO 3 — Hız: {small_scene} (gri)",
        ["Yöntem", "Naif ms", "Doğrudan ms", "FFT ms", "OpenCV ms", "Naif/Doğrudan"],
        [
            [
                r["method"],
                f"{ms(r['naive_time_s']):.1f}",
                f"{ms(r['our_time_s']):.2f}",
                f"{ms(r['fft_time_s']):.2f}",
                f"{ms(r['opencv_time_s']):.3f}",
                f"{r['naive_time_s'] / r['our_time_s']:.0f}x",
            ]
            for r in small
        ],
    )
    print_table(
        f"TABLO 4 — Template boyutu taraması: {main_scene} (gri, {SWEEP_METHOD})",
        ["Template", "OpenCV ms", "Doğrudan ms", "FFT ms"],
        [
            [f"{s}x{s}", f"{r['opencv_ms']:.2f}", f"{r['direct_ms']:.1f}", f"{r['fft_ms']:.1f}"]
            for r in sweep
            for s in [r["template_size"]]
        ],
    )
    print_table(
        f"TABLO 5 — Dayanıklılık: {main_scene} (gri), başarı = IoU >= {SUCCESS_IOU}",
        ["Bozulma", *[m.replace("TM_", "") for m in METHODS], "Başarılı"],
        [
            [
                r["bozulma"],
                *[("OK " if r[m] >= SUCCESS_IOU else "X  ") + f"{r[m]:.2f}" for m in METHODS],
                f"{r['basarili']}/6",
            ]
            for r in robustness
        ],
    )

    # --- CSV + JSON -----------------------------------------------------------
    csv_rows = []
    for r in all_rows:
        row = dict(r)
        for key in ("opencv_time_s", "our_time_s", "fft_time_s", "naive_time_s"):
            row[key.replace("_s", "_ms")] = ms(r[key])
        csv_rows.append(row)
    write_csv(
        output_dir / "karsilastirma.csv",
        csv_rows,
        [
            "scene",
            "mode",
            "method",
            "max_abs_diff",
            "mean_abs_diff",
            "relative_error",
            "fft_max_abs_diff",
            "fft_relative_error",
            "fft_vs_direct_max_abs",
            "same_location",
            "fft_same_location",
            "iou",
            "opencv_loc",
            "our_loc",
            "fft_loc",
            "opencv_score",
            "our_score",
            "opencv_time_ms",
            "our_time_ms",
            "fft_time_ms",
            "naive_time_ms",
            "naive_max_abs_diff",
        ],
    )
    write_csv(output_dir / "sablon_boyutu.csv", sweep, ["template_size", "opencv_ms", "direct_ms", "fft_ms"])
    write_csv(output_dir / "dayaniklilik.csv", robustness, ["bozulma", *METHODS, "basarili"])

    summary = {
        "samples_dir": str(samples_dir.resolve()),
        "scenes": scenes,
        "main_scene": main_scene,
        "small_scene": small_scene,
        "repeats": args.repeats,
        "comparisons": len(all_rows),
        "same_location_direct": sum(r["same_location"] for r in all_rows),
        "same_location_fft": sum(r["fft_same_location"] for r in all_rows),
        "worst_relative_direct": dict(zip(METHODS, worst_direct)),
        "worst_relative_fft": dict(zip(METHODS, worst_fft)),
        "max_fft_vs_direct_relative": max(
            r["fft_vs_direct_max_abs"] / max(float(np.abs(r["our_map"]).max()), 1.0) for r in all_rows
        ),
        "timing": [
            {
                "scene": r["scene"],
                "mode": r["mode"],
                "method": r["method"],
                "opencv_ms": ms(r["opencv_time_s"]),
                "direct_ms": ms(r["our_time_s"]),
                "fft_ms": ms(r["fft_time_s"]),
                "naive_ms": ms(r["naive_time_s"]),
            }
            for r in all_rows
            if r["our_time_s"] is not None
        ],
        "sweep": sweep,
        "robustness": robustness,
        "sizes": {
            n: {
                "image": list(load_image(samples_dir / n).shape[1::-1]),
                "template": list(load_image(samples_dir / "templates" / n).shape[1::-1]),
            }
            for n in (main_scene, small_scene)
        },
    }
    (output_dir / "ozet.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # --- Grafikler ------------------------------------------------------------
    main_rows = [r for r in all_rows if r["scene"] == main_scene and r["mode"] == "gray"]
    plot_grouped_times(
        {
            "OpenCV": ([ms(r["opencv_time_s"]) for r in main_rows], OPENCV_HEX),
            "Bizim — doğrudan toplam": ([ms(r["our_time_s"]) for r in main_rows], OURS_HEX),
            "Bizim — kendi FFT'miz": ([ms(r["fft_time_s"]) for r in main_rows], FFT_HEX),
        },
        f"Çalışma süresi — {main_scene} (gri)",
        output_dir / "sure_karsilastirma.png",
        args.dpi,
    )
    plot_grouped_times(
        {
            "OpenCV": ([ms(r["opencv_time_s"]) for r in small], OPENCV_HEX),
            "Doğrudan toplam": ([ms(r["our_time_s"]) for r in small], OURS_HEX),
            "Kendi FFT'miz": ([ms(r["fft_time_s"]) for r in small], FFT_HEX),
            "Naif (döngülü)": ([ms(r["naive_time_s"]) for r in small], NAIVE_HEX),
        },
        f"Naif / doğrudan toplam / FFT / OpenCV — {small_scene} (gri)",
        output_dir / "naif_dogrudan_fft_opencv.png",
        args.dpi,
    )
    if sweep:
        plot_sweep(sweep, output_dir / "sablon_boyutu_sure.png", args.dpi)
    plot_errors(worst_direct, worst_fft, output_dir / "hata_karsilastirma.png", args.dpi)
    plot_score_maps(main_rows, output_dir / "skor_haritalari.png", max(110, args.dpi - 40))
    print(f"\nCSV, JSON ve grafikler kaydedildi: {output_dir}")

    if not args.no_docs:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from build_docs import build  # noqa: PLC0415 — aynı klasördeki script

        build(output_dir)


if __name__ == "__main__":
    main()
