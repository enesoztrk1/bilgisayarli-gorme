"""Lisansı serbest gerçek fotoğrafları scikit-image veri klasöründen projeye kopyalar.

Bu script yalnızca bir kez, projeyi hazırlarken çalıştırıldı; çıktıları
(data/samples/5_..8_*.png ve templates/) projeye dosya olarak eklendi. Demo ve
testler scikit-image'a İHTİYAÇ DUYMAZ. Script, template'lerin görüntünün
hangi bölgesinden kesildiğini belgelemek ve işlemi tekrarlanabilir kılmak için
projede tutuluyor. Lisanslar: data/samples/LISANSLAR.md

Kullanım:
    python scripts/import_real_photos.py --skimage-data <skimage/data klasörü>
    (verilmezse kurulu scikit-image paketinin veri klasörü kullanılır)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils import load_image, save_image

# kaynak dosya → (hedef isim, template kutusu (x, y, w, h), açıklama)
PHOTOS: dict[str, tuple[str, tuple[int, int, int, int], str]] = {
    "coins.png": ("5_gercek_paralar.png", (82, 98, 46, 48), "çoklu eşleşme: bir madeni para"),
    "coffee.png": ("6_gercek_kahve.png", (322, 236, 82, 90), "tekil eşleşme: kaşığın ucu"),
    "brick.png": ("7_gercek_tugla.png", (150, 150, 48, 58), "tekrarlayan desen: bir tuğla"),
    "gravel.png": ("8_gercek_cakil.png", (300, 120, 60, 50), "dokulu sahne: çakıl parçası"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--skimage-data", type=Path, help="scikit-image 'data' klasörü")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "samples")
    args = parser.parse_args()

    source_dir = args.skimage_data
    if source_dir is None:
        try:
            import skimage  # noqa: PLC0415 — isteğe bağlı bağımlılık
        except ImportError:
            print("scikit-image kurulu değil; --skimage-data ile veri klasörünü verin.")
            return
        source_dir = Path(skimage.__file__).parent / "data"

    for source_name, (target_name, (x, y, w, h), description) in PHOTOS.items():
        image = load_image(source_dir / source_name, "color")
        save_image(args.output_dir / target_name, image)
        save_image(args.output_dir / "templates" / target_name, image[y : y + h, x : x + w].copy())
        print(f"  {target_name:24s} {image.shape[1]}x{image.shape[0]}, template {w}x{h} @ ({x},{y}) — {description}")


if __name__ == "__main__":
    main()
