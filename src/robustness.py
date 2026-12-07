"""Dayanıklılık deneyi: görüntüyü bozup 6 yöntemin hâlâ doğru yeri bulup bulmadığını ölçer.

Hem web demosunun "Dayanıklılık" sekmesi hem de `run_comparison.py` raporu bu
modülü kullanır; böylece demoda görülen ile raporda yazan sonuç aynı koddan gelir.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import our_matcher
from .postprocess import Match, box_iou
from .utils import METHODS

SUCCESS_IOU: float = 0.5  # bulunan kutu ile gerçek konum arasındaki IoU bu değeri geçerse başarılı


@dataclass(frozen=True)
class Degradation:
    """Görüntüye uygulanacak bozulmalar (varsayılanlar = bozulma yok)."""

    noise: float = 0.0  # Gauss gürültüsü standart sapması
    brightness: int = 0  # her piksele eklenen sabit
    blur: float = 0.0  # Gauss bulanıklığı sigma
    scale: float = 1.0  # ölçek (merkez etrafında)
    angle: float = 0.0  # dönme açısı (derece)

    def label(self) -> str:
        parts = []
        if self.scale != 1.0:
            parts.append(f"Ölçek {self.scale:g}")
        if self.angle:
            parts.append(f"Dönme {self.angle:g}°")
        if self.brightness:
            parts.append(f"Parlaklık {self.brightness:+d}")
        if self.noise:
            parts.append(f"Gürültü σ={self.noise:g}")
        if self.blur:
            parts.append(f"Bulanıklık σ={self.blur:g}")
        return ", ".join(parts) or "Yok"


def degrade(image: np.ndarray, d: Degradation) -> tuple[np.ndarray, np.ndarray]:
    """Ölçek/dönme → bulanıklık → parlaklık → gürültü uygular; afin matrisi de döner."""
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), d.angle, d.scale)
    out = cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if d.blur > 0:
        out = cv2.GaussianBlur(out, (0, 0), d.blur)
    out = out.astype(np.float64) + d.brightness
    if d.noise > 0:
        out += np.random.default_rng(0).normal(0, d.noise, out.shape)  # sabit tohum: tekrarlanabilir
    return np.clip(out, 0, 255).astype(np.uint8), matrix


def truth_box(
    origin: tuple[int, int], template_size: tuple[int, int], matrix: np.ndarray, scale: float
) -> tuple[int, int, int, int]:
    """Template'in gerçek konumunun bozulmadan sonraki karşılığı (merkez afin dönüşümle taşınır)."""
    tw, th = template_size
    center = matrix @ np.array([origin[0] + tw / 2, origin[1] + th / 2, 1.0])
    return (
        round(center[0] - tw * scale / 2),
        round(center[1] - th * scale / 2),
        round(tw * scale),
        round(th * scale),
    )


def run_trial(
    image: np.ndarray,
    template: np.ndarray,
    origin: tuple[int, int],
    d: Degradation,
    variant: str = "optimized",
) -> tuple[np.ndarray, tuple[int, int, int, int], list[tuple[str, Match, float]]]:
    """Bozulmuş görüntüde 6 yöntemi çalıştırır.

    Returns:
        (bozulmuş görüntü, gerçek kutu, [(yöntem, bulunan eşleşme, IoU), ...])
    """
    degraded, matrix = degrade(image, d)
    size = (template.shape[1], template.shape[0])
    truth = truth_box(origin, size, matrix, d.scale)
    results = []
    for method in METHODS:
        score_map = our_matcher.match_template(degraded, template, method, variant)
        best = our_matcher.find_best_match(score_map, method, size)
        results.append((method, best, box_iou(best.box, truth)))
    return degraded, truth, results


# Raporda ve sunum notlarında kullanılan standart deney listesi
STANDARD_DEGRADATIONS: tuple[Degradation, ...] = (
    Degradation(),
    Degradation(scale=0.9),
    Degradation(scale=0.8),
    Degradation(scale=0.7),
    Degradation(scale=1.2),
    Degradation(angle=10),
    Degradation(angle=20),
    Degradation(angle=45),
    Degradation(brightness=80),
    Degradation(brightness=-80),
    Degradation(noise=40),
    Degradation(noise=80),
    Degradation(blur=4),
    Degradation(blur=8),
)
