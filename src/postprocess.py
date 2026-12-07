"""Skor haritasından tespit çıkarma — kendi yazdığımız minMaxLoc, eşikleme ve NMS.

Skor haritası tek başına "nesne nerede?" sorusunu cevaplamaz; bu modül:
  * `min_max_loc`      → `cv2.minMaxLoc` karşılığı (tek en iyi eşleşme)
  * `similarity_map`   → her yöntemi "1 = en iyi" ölçeğine taşır (eşik için)
  * `non_max_suppression` → üst üste binen kutulardan en iyisini tutar
  * `find_all_matches` → eşik + NMS ile çoklu tespit
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .utils import NORMED_METHODS, is_min_method

# Çok düşük eşikte milyonlarca aday oluşmasın diye NMS'e girecek aday sınırı.
MAX_CANDIDATES: int = 20_000
# Eşik karşılaştırmasında yuvarlama payı: mükemmel eşleşmede OpenCV (float32)
# 0.99999994, biz (float64) 1.0 hesaplarız. Eşik 1.0 iken ikisi de "mükemmel"
# sayılsın diye benzerlik >= eşik − THRESHOLD_EPS kullanılır (iki tarafta da aynı).
THRESHOLD_EPS: float = 1e-6


@dataclass(frozen=True)
class Match:
    """Bir tespit: sol üst köşe (x, y), boyut (w, h) ve skor."""

    x: int
    y: int
    w: int
    h: int
    score: float

    @property
    def box(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.w, self.h

    @property
    def center(self) -> tuple[int, int]:
        return self.x + self.w // 2, self.y + self.h // 2


def min_max_loc(score_map: np.ndarray) -> tuple[float, float, tuple[int, int], tuple[int, int]]:
    """`cv2.minMaxLoc` karşılığı: (min_değer, max_değer, min_konum, max_konum).

    Haritayı satır-öncelikli (row-major) sırada tarar; birden fazla piksel aynı
    uç değere sahipse İLK rastlananı döndürür — OpenCV ile aynı eşitlik kuralı.
    Konumlar OpenCV gibi (x, y) = (sütun, satır) biçimindedir.
    """
    if score_map.size == 0:
        raise ValueError("Skor haritası boş.")
    flat = np.ascontiguousarray(score_map, dtype=np.float64).ravel()
    width = score_map.shape[1]

    min_value = float(flat.min())
    max_value = float(flat.max())
    # Uç değere eşit ilk elemanın düz (flat) indeksi → (satır, sütun)
    min_row, min_col = divmod(int(np.flatnonzero(flat == min_value)[0]), width)
    max_row, max_col = divmod(int(np.flatnonzero(flat == max_value)[0]), width)
    return min_value, max_value, (min_col, min_row), (max_col, max_row)


def find_best_match(score_map: np.ndarray, method: str, template_size: tuple[int, int]) -> Match:
    """En iyi tek eşleşme. SQDIFF türlerinde minimum, diğerlerinde maksimum.

    Args:
        template_size: (genişlik, yükseklik).
    """
    min_value, max_value, min_loc, max_loc = min_max_loc(score_map)
    if is_min_method(method):
        loc, value = min_loc, min_value
    else:
        loc, value = max_loc, max_value
    return Match(loc[0], loc[1], template_size[0], template_size[1], value)


def similarity_map(score_map: np.ndarray, method: str) -> np.ndarray:
    """Skorları "büyük = daha iyi, 1 = mükemmel" ölçeğine çevirir.

    * TM_SQDIFF_NORMED : 1 − R      (R ∈ [0, 1], 0 = mükemmel)
    * TM_CCORR_NORMED  : R          (R ∈ [0, 1])
    * TM_CCOEFF_NORMED : R          (R ∈ [−1, 1])
    * Normalize olmayanlar: haritanın kendi min/max değerine göre [0, 1]'e
      ölçeklenir (min-max ölçekleme, cv2.normalize kullanmadan).
    """
    score_map = np.asarray(score_map, dtype=np.float64)
    if method in NORMED_METHODS:
        return 1.0 - score_map if method == "TM_SQDIFF_NORMED" else score_map.copy()

    low, high = float(score_map.min()), float(score_map.max())
    if high - low <= 0:
        return np.ones_like(score_map)
    scaled = (score_map - low) / (high - low)
    return 1.0 - scaled if is_min_method(method) else scaled


def box_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    """İki kutunun kesişim / birleşim oranı (IoU). Kutu = (x, y, w, h)."""
    return float(_iou_one_to_many(np.asarray(box_a, dtype=np.float64), np.asarray([box_b], dtype=np.float64))[0])


def _iou_one_to_many(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Bir kutunun, kutu dizisindeki her kutuyla IoU değeri (vektörize)."""
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[0] + box[2], boxes[:, 0] + boxes[:, 2])
    y2 = np.minimum(box[1] + box[3], boxes[:, 1] + boxes[:, 3])
    intersection = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    union = box[2] * box[3] + boxes[:, 2] * boxes[:, 3] - intersection
    return np.where(union > 0, intersection / np.where(union > 0, union, 1.0), 0.0)


def non_max_suppression(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float, max_keep: int = 100) -> list[int]:
    """Açgözlü (greedy) Non-Maximum Suppression.

    Neden gerekli? Gerçek eşleşmenin etrafındaki komşu pikseller de eşiği
    geçer; NMS olmadan tek nesne için onlarca kutu çıkar.

    Algoritma:
      1. Adayları skora göre büyükten küçüğe sırala.
      2. En iyi adayı tut.
      3. Onunla IoU'su eşikten büyük olan (üst üste binen) adayları at.
      4. Aday kalmayana (veya `max_keep`'e ulaşana) kadar tekrarla.

    Returns:
        Tutulan adayların indeksleri (skor sırasıyla).
    """
    if len(boxes) == 0:
        return []
    boxes = np.asarray(boxes, dtype=np.float64)
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")
    keep: list[int] = []
    while order.size > 0 and len(keep) < max_keep:
        best = int(order[0])
        keep.append(best)
        rest = order[1:]
        overlaps = _iou_one_to_many(boxes[best], boxes[rest])
        order = rest[overlaps <= iou_threshold]
    return keep


def find_all_matches(
    score_map: np.ndarray,
    method: str,
    template_size: tuple[int, int],
    threshold: float,
    iou_threshold: float = 0.3,
    max_matches: int = 100,
) -> list[Match]:
    """Eşik + NMS ile çoklu tespit.

    Args:
        threshold: `similarity_map` ölçeğinde (1 = mükemmel) alt sınır.
        iou_threshold: Bu orandan fazla örtüşen kutular aynı nesne sayılır.
    """
    similarity = similarity_map(score_map, method)
    rows, cols = np.nonzero(similarity >= threshold - THRESHOLD_EPS)
    candidate_scores = similarity[rows, cols]

    if candidate_scores.size > MAX_CANDIDATES:
        # Sadece en iyi MAX_CANDIDATES aday NMS'e girer (bellek/süre güvenliği).
        top = np.argpartition(-candidate_scores, MAX_CANDIDATES)[:MAX_CANDIDATES]
        rows, cols, candidate_scores = rows[top], cols[top], candidate_scores[top]

    w, h = template_size
    boxes = np.stack([cols, rows, np.full_like(cols, w), np.full_like(cols, h)], axis=1)
    kept = non_max_suppression(boxes, candidate_scores, iou_threshold, max_matches)
    return [Match(int(cols[i]), int(rows[i]), w, h, float(candidate_scores[i])) for i in kept]
