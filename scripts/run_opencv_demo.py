"""ÇIKTI 1 — OpenCV implementasyonunun sonuçlarını üretir.

Her örnek sahne için 6 yöntemin tamamı `cv2.matchTemplate` + `cv2.minMaxLoc`
ile çalıştırılır. Çıktılar (--output-dir, varsayılan results/opencv/):
  <sahne>_<yöntem>.png      — tespit kutusu + skor ısı haritası (yan yana)
  coklu_<sahne>.png         — çoklu sahnelerde eşik + NMS ile tüm nesneler
  opencv_sonuclari.csv      — konum, skor ve süre tablosu

Çalıştırma:  .venv\\Scripts\\python scripts\\run_opencv_demo.py
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src import opencv_matcher
from src.compare import time_function
from src.utils import METHODS, disable_power_throttling, list_sample_images, load_image, save_image
from src.visualize import OPENCV_COLOR, draw_matches, score_heatmap, side_by_side

# Çoklu tespit örnekleri: sahne → benzerlik eşiği (TM_CCOEFF_NORMED)
MULTI_SCENES: dict[str, float] = {"2_coklu_sahne.png": 0.8, "5_gercek_paralar.png": 0.6}


def main() -> None:
    parser = argparse.ArgumentParser(description="Çıktı 1: OpenCV sonuçları")
    parser.add_argument("--samples-dir", type=Path, default=ROOT / "data" / "samples")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "opencv")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    disable_power_throttling()  # Windows verimlilik modu süre ölçümünü bozmasın
    samples_dir, output_dir = args.samples_dir, args.output_dir
    scenes = [p for p in list_sample_images(samples_dir) if (samples_dir / "templates" / p.name).is_file()]
    if not scenes:
        print("Örnek bulunamadı. Önce:  python scripts/generate_samples.py")
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    print(f"{'Sahne':24s} {'Yöntem':18s} {'Konum (x,y)':>12s} {'Skor':>14s} {'Süre (ms)':>10s}")
    print("-" * 82)
    for scene_path in scenes:
        image = load_image(scene_path)
        template = load_image(samples_dir / "templates" / scene_path.name)
        size = (template.shape[1], template.shape[0])
        for method in METHODS:
            score_map = opencv_matcher.match_template(image, template, method)
            best = opencv_matcher.find_best_match(score_map, method, size)
            seconds = time_function(opencv_matcher.match_template, image, template, method, repeats=args.repeats)

            panel = side_by_side(
                [draw_matches(image, [best], OPENCV_COLOR), score_heatmap(score_map, method, best)],
                [f"OpenCV {method} - konum ({best.x},{best.y})", "Skor haritasi (parlak = iyi)"],
            )
            save_image(output_dir / f"{scene_path.stem}_{method}.png", panel)
            rows.append(
                {
                    "sahne": scene_path.name,
                    "yontem": method,
                    "x": best.x,
                    "y": best.y,
                    "skor": best.score,
                    "sure_ms": seconds * 1000,
                }
            )
            print(
                f"{scene_path.name:24s} {method:18s} {f'({best.x},{best.y})':>12s} "
                f"{best.score:14.6g} {seconds * 1000:10.2f}"
            )
        print()

    method = "TM_CCOEFF_NORMED"
    for scene_name, threshold in MULTI_SCENES.items():
        path = samples_dir / scene_name
        if not (path.is_file() and (samples_dir / "templates" / scene_name).is_file()):
            continue
        image = load_image(path)
        template = load_image(samples_dir / "templates" / scene_name)
        score_map = opencv_matcher.match_template(image, template, method)
        matches = opencv_matcher.find_all_matches(
            score_map, method, (template.shape[1], template.shape[0]), threshold=threshold, iou_threshold=0.3
        )
        title = f"OpenCV coklu tespit (esik {threshold} + NMS): {len(matches)} nesne"
        save_image(
            output_dir / f"coklu_{path.stem}.png",
            side_by_side([draw_matches(image, matches, OPENCV_COLOR, show_index=True)], [title]),
        )
        print(f"Çoklu tespit — {scene_name} ({method}, eşik {threshold}): {len(matches)} nesne bulundu.")

    with open(output_dir / "opencv_sonuclari.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Sonuçlar kaydedildi: {output_dir}")


if __name__ == "__main__":
    main()
