"""Görselleştirme: tespit kutuları, skor ısı haritaları, yan yana görüntüler.

Sadece çizim/gösterim yapar; hiçbir eşleştirme hesabı içermez. OpenCV'nin
çizim fonksiyonları (rectangle, putText, applyColorMap) burada serbesttir.
"""

from __future__ import annotations

import cv2
import numpy as np

from .postprocess import Match, similarity_map

# Sunumun her yerinde (kutular, grafikler, arayüz) aynı renkler:
# OpenCV = mavi, Bizim (doğrudan toplam) = turuncu, Bizim FFT = aqua, Naif = sarı.
# HEX değerleri grafikler/arayüz için, BGR karşılıkları OpenCV çizimleri için.
OPENCV_HEX, OURS_HEX, FFT_HEX, NAIVE_HEX = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
OPENCV_COLOR: tuple[int, int, int] = (214, 120, 42)  # mavi (BGR)
OURS_COLOR: tuple[int, int, int] = (52, 104, 235)  # turuncu (BGR)
TEXT_COLOR: tuple[int, int, int] = (255, 255, 255)


def to_bgr(image: np.ndarray) -> np.ndarray:
    """Gri veya float görüntüyü çizim yapılabilir uint8 BGR görüntüye çevirir."""
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image.copy()


def _line_thickness(image: np.ndarray) -> int:
    """Kutu kalınlığı görüntü boyutuyla orantılı olsun (projektörde görünür)."""
    return max(2, round(max(image.shape[:2]) / 250))


def draw_matches(
    image: np.ndarray,
    matches: list[Match],
    color: tuple[int, int, int],
    show_index: bool = False,
) -> np.ndarray:
    """Tespit kutularını görüntünün bir kopyasına çizer."""
    canvas = to_bgr(image)
    thickness = _line_thickness(canvas)
    for index, match in enumerate(matches, start=1):
        cv2.rectangle(
            canvas, (match.x, match.y), (match.x + match.w - 1, match.y + match.h - 1), color, thickness, cv2.LINE_AA
        )
        if show_index:
            _put_label(canvas, str(index), (match.x + 2, match.y + 2), color)
    return canvas


def _put_label(canvas: np.ndarray, text: str, origin: tuple[int, int], color: tuple[int, int, int]) -> None:
    """Renkli zemin üzerine okunaklı küçük etiket."""
    scale = max(0.4, max(canvas.shape[:2]) / 1200)
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = origin
    cv2.rectangle(canvas, (x, y), (x + tw + 4, y + th + baseline + 2), color, -1)
    cv2.putText(canvas, text, (x + 2, y + th + 1), cv2.FONT_HERSHEY_SIMPLEX, scale, TEXT_COLOR, 1, cv2.LINE_AA)


def scale_to_uint8(values: np.ndarray) -> np.ndarray:
    """Değerleri [0, 255] aralığına doğrusal ölçekler (kendi min-max ölçeklememiz)."""
    values = np.asarray(values, dtype=np.float64)
    low, high = float(values.min()), float(values.max())
    if high - low <= 0:
        return np.zeros(values.shape, dtype=np.uint8)
    return np.round((values - low) / (high - low) * 255.0).astype(np.uint8)


def score_heatmap(score_map: np.ndarray, method: str, best: Match | None = None) -> np.ndarray:
    """Skor haritasını renkli ısı haritasına çevirir; parlak = daha iyi eşleşme.

    SQDIFF'te küçük skor iyi olduğu için önce "benzerlik" ölçeğine çevrilir;
    böylece 6 yöntemin hepsinde en iyi nokta aynı renkte (sarı) görünür.
    """
    heat = cv2.applyColorMap(scale_to_uint8(similarity_map(score_map, method)), cv2.COLORMAP_VIRIDIS)
    if best is not None:
        # En iyi konum: koyu dış halka + beyaz iç halka → viridis'in hem koyu hem sarı ucunda görünür.
        radius = max(5, round(max(heat.shape[:2]) / 55))
        width = max(1, radius // 3)
        cv2.circle(heat, (best.x, best.y), radius, (29, 24, 22), width + 2, cv2.LINE_AA)
        cv2.circle(heat, (best.x, best.y), radius, (255, 255, 255), width, cv2.LINE_AA)
    return heat


def difference_heatmap(diff: np.ndarray) -> np.ndarray:
    """Fark haritası |R_opencv − R_bizim| için ısı haritası (siyah = fark yok)."""
    return cv2.applyColorMap(scale_to_uint8(diff), cv2.COLORMAP_INFERNO)


def add_title(image: np.ndarray, title: str, bar_height: int = 34) -> np.ndarray:
    """Görüntünün üstüne başlık şeridi ekler (rapor PNG'leri için)."""
    image = to_bgr(image)
    bar = np.full((bar_height, image.shape[1], 3), 30, dtype=np.uint8)
    scale = 0.55 if image.shape[1] > 260 else 0.4
    cv2.putText(bar, title, (8, bar_height - 11), cv2.FONT_HERSHEY_SIMPLEX, scale, TEXT_COLOR, 1, cv2.LINE_AA)
    return np.vstack([bar, image])


def side_by_side(images: list[np.ndarray], titles: list[str] | None = None, gap: int = 12) -> np.ndarray:
    """Görüntüleri aynı yüksekliğe getirip yan yana birleştirir."""
    titles = titles or [""] * len(images)
    target_h = max(img.shape[0] for img in images)
    panels = []
    for img, title in zip(images, titles):
        img = to_bgr(img)
        if img.shape[0] != target_h:
            new_w = max(1, round(img.shape[1] * target_h / img.shape[0]))
            img = cv2.resize(img, (new_w, target_h), interpolation=cv2.INTER_NEAREST)
        panels.append(add_title(img, title) if title else img)
    spacer = np.full((panels[0].shape[0], gap, 3), 255, dtype=np.uint8)
    row = [panels[0]]
    for panel in panels[1:]:
        row += [spacer, panel]
    return np.hstack(row)
