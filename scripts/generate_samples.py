"""Telif sorunu olmayan, tamamen programla üretilmiş örnek görüntüler oluşturur.

Üretilenler (data/samples/):
  1_tekil_sahne.png   — tek bir hedef ikon içeren kalabalık sahne (tekil eşleşme)
  2_coklu_sahne.png   — aynı "madeni para" şeklinin 7 kez tekrarlandığı sahne (çoklu eşleşme)
  3_dokulu_sahne.png  — rastgele doku; template dokunun bir parçası
  4_kucuk_sahne.png   — naif sürümün canlı demosu için küçük sahne
Her sahnenin template'i data/samples/templates/ altına aynı isimle kaydedilir.

Rastgelelik sabit tohumla (seed) yapılır; her çalıştırmada aynı görüntüler çıkar.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils import save_image

SAMPLES_DIR = ROOT / "data" / "samples"


def gradient_background(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Yumuşak renk geçişli arka plan + hafif gürültü."""
    y = np.linspace(0, 1, h)[:, None]
    x = np.linspace(0, 1, w)[None, :]
    base = np.stack(
        [
            170 + 50 * x + 0 * y,
            150 + 60 * y + 0 * x,
            140 + 40 * (1 - x) * y,
        ],
        axis=2,
    )
    noise = rng.normal(0, 6, (h, w, 3))
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def add_noise(image: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    return np.clip(image.astype(np.float64) + rng.normal(0, sigma, image.shape), 0, 255).astype(np.uint8)


def draw_distractors(img: np.ndarray, count: int, rng: np.random.Generator) -> None:
    """Rastgele dikdörtgen, daire ve çizgilerle sahneyi kalabalıklaştırır."""
    h, w = img.shape[:2]
    for _ in range(count):
        color = tuple(int(c) for c in rng.integers(30, 230, 3))
        kind = rng.integers(0, 3)
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        if kind == 0:
            cv2.rectangle(img, (x, y), (x + int(rng.integers(15, 70)), y + int(rng.integers(15, 70))), color, -1)
        elif kind == 1:
            cv2.circle(img, (x, y), int(rng.integers(8, 35)), color, -1, cv2.LINE_AA)
        else:
            cv2.line(img, (x, y), (int(rng.integers(0, w)), int(rng.integers(0, h))), color, 3, cv2.LINE_AA)


def draw_target_icon(img: np.ndarray, x: int, y: int, size: int) -> None:
    """Tekil sahnedeki benzersiz hedef: ev şeklinde ikon + 'CV' yazısı."""
    s = size
    cv2.rectangle(img, (x, y), (x + s, y + s), (245, 245, 245), -1)
    cv2.rectangle(img, (x, y), (x + s, y + s), (40, 40, 40), 2)
    roof = np.array([[x + 6, y + s // 2], [x + s // 2, y + 6], [x + s - 6, y + s // 2]], np.int32)
    cv2.fillPoly(img, [roof], (40, 60, 200), cv2.LINE_AA)
    cv2.rectangle(img, (x + 12, y + s // 2), (x + s - 12, y + s - 6), (60, 150, 60), -1)
    cv2.putText(
        img, "CV", (x + s // 2 - 11, y + s - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA
    )


def draw_coin(img: np.ndarray, cx: int, cy: int, r: int) -> None:
    """Çoklu sahnedeki tekrarlanan nesne: üzerinde '5' yazan madeni para."""
    cv2.circle(img, (cx, cy), r, (40, 170, 215), -1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), r, (20, 110, 150), 2, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), r - 7, (30, 140, 190), 2, cv2.LINE_AA)
    cv2.putText(img, "5", (cx - 8, cy + 9), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 90, 130), 2, cv2.LINE_AA)


def wood_background(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Ahşap masa benzeri çizgili doku."""
    y = np.arange(h)[:, None]
    x = np.arange(w)[None, :]
    stripes = 0.5 + 0.5 * np.sin(x / 9.0 + 3 * np.sin(y / 40.0))
    base = np.stack([60 + 30 * stripes, 95 + 40 * stripes, 135 + 50 * stripes], axis=2)
    base = np.broadcast_to(base, (h, w, 3))
    return add_noise(base.astype(np.uint8), 5, rng)


def make_single_scene(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    img = gradient_background(480, 640, rng)
    draw_distractors(img, 45, rng)
    x, y, size = 410, 250, 64
    draw_target_icon(img, x, y, size)
    img = add_noise(img, 4, rng)
    template = img[y - 4 : y + size + 5, x - 4 : x + size + 5].copy()
    return img, template


def make_multi_scene(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    img = wood_background(480, 640, rng)
    r = 28
    centers = [(90, 90), (260, 120), (470, 80), (150, 300), (360, 260), (540, 330), (290, 410)]
    # Dikkat dağıtıcılar: farklı renk/boyutta daireler ve kareler
    for cx, cy, color in [(560, 190, (150, 150, 160)), (60, 420, (60, 60, 170)), (450, 430, (150, 150, 160))]:
        cv2.circle(img, (cx, cy), 24, color, -1, cv2.LINE_AA)
    cv2.rectangle(img, (180, 190), (230, 240), (200, 200, 200), -1)
    for cx, cy in centers:
        draw_coin(img, cx, cy, r)
    img = add_noise(img, 6, rng)
    cx, cy = centers[0]
    m = r + 4
    template = img[cy - m : cy + m, cx - m : cx + m].copy()
    return img, template


def make_texture_scene(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Farklı ölçeklerde bulanıklaştırılmış gürültülerin toplamı → doğal doku."""
    h, w = 480, 640
    texture = np.zeros((h, w, 3))
    for sigma, weight in [(2, 0.35), (6, 0.4), (18, 0.25)]:
        noise = rng.normal(0, 1, (h, w, 3))
        noise = cv2.GaussianBlur(noise, (0, 0), sigma)
        texture += weight * noise / noise.std()
    img = np.clip(128 + 45 * texture, 0, 255).astype(np.uint8)
    template = img[300:350, 200:260].copy()
    return img, template


def make_small_scene(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    img = gradient_background(120, 160, rng)
    draw_distractors(img, 10, rng)
    draw_target_icon(img, 95, 50, 40)
    template = img[48:93, 93:138].copy()
    return img, template


def main() -> None:
    parser = argparse.ArgumentParser(description="Sentetik örnek görüntüleri üretir")
    parser.add_argument("--output-dir", type=Path, default=SAMPLES_DIR)
    args = parser.parse_args()

    rng = np.random.default_rng(2024)
    scenes = {
        "1_tekil_sahne.png": make_single_scene(rng),
        "2_coklu_sahne.png": make_multi_scene(rng),
        "3_dokulu_sahne.png": make_texture_scene(rng),
        "4_kucuk_sahne.png": make_small_scene(rng),
    }
    for name, (image, template) in scenes.items():
        save_image(args.output_dir / name, image)
        save_image(args.output_dir / "templates" / name, template)
        print(
            f"  {name:22s} görüntü {image.shape[1]}x{image.shape[0]}, template {template.shape[1]}x{template.shape[0]}"
        )
    print(f"Örnekler kaydedildi: {args.output_dir}")


if __name__ == "__main__":
    main()
