"""ÇIKTI 1 — OpenCV ile template matching.

`our_matcher` ile AYNI arayüze sahiptir:
    match_template(image, template, method)            → skor haritası
    find_best_match(score_map, method, template_size)  → en iyi eşleşme (cv2.minMaxLoc)
    find_all_matches(score_map, method, template_size, threshold, ...) → çoklu tespit
Böylece demo ve karşılaştırma scriptleri iki tarafı da aynı şekilde çağırır.
"""

from __future__ import annotations

import cv2
import numpy as np

from .postprocess import MAX_CANDIDATES, THRESHOLD_EPS, Match
from .utils import NORMED_METHODS, check_method, is_min_method, validate_inputs

# Metin yöntem adı → OpenCV sabiti (ör. "TM_SQDIFF" → cv2.TM_SQDIFF)
CV_METHODS: dict[str, int] = {
    "TM_SQDIFF": cv2.TM_SQDIFF,
    "TM_SQDIFF_NORMED": cv2.TM_SQDIFF_NORMED,
    "TM_CCORR": cv2.TM_CCORR,
    "TM_CCORR_NORMED": cv2.TM_CCORR_NORMED,
    "TM_CCOEFF": cv2.TM_CCOEFF,
    "TM_CCOEFF_NORMED": cv2.TM_CCOEFF_NORMED,
}


def match_template(image: np.ndarray, template: np.ndarray, method: str) -> np.ndarray:
    """`cv2.matchTemplate` sarmalayıcısı. Skor haritası float32 döner (OpenCV'nin tipi).

    OpenCV yalnızca uint8 veya float32 girdi kabul eder ve ikisinin tipi aynı
    olmalıdır; float64 gelirse float32'ye çeviriyoruz.
    """
    check_method(method)
    validate_inputs(image, template)
    if image.dtype != np.uint8 or template.dtype != np.uint8:
        image = image.astype(np.float32)
        template = template.astype(np.float32)
    return cv2.matchTemplate(image, template, CV_METHODS[method])


def find_best_match(score_map: np.ndarray, method: str, template_size: tuple[int, int]) -> Match:
    """`cv2.minMaxLoc` ile en iyi eşleşme. SQDIFF'te min, diğerlerinde max."""
    min_value, max_value, min_loc, max_loc = cv2.minMaxLoc(score_map)
    if is_min_method(method):
        loc, value = min_loc, min_value
    else:
        loc, value = max_loc, max_value
    return Match(int(loc[0]), int(loc[1]), template_size[0], template_size[1], float(value))


def find_all_matches(
    score_map: np.ndarray,
    method: str,
    template_size: tuple[int, int],
    threshold: float,
    iou_threshold: float = 0.3,
    max_matches: int = 100,
) -> list[Match]:
    """OpenCV araçlarıyla çoklu tespit: eşik + `cv2.dnn.NMSBoxes`.

    Eşik, bizim taraftaki ile aynı "1 = mükemmel" benzerlik ölçeğindedir;
    normalize olmayan yöntemler `cv2.normalize` ile [0, 1]'e taşınır.
    """
    if method in NORMED_METHODS:
        similarity = 1.0 - score_map if method == "TM_SQDIFF_NORMED" else score_map
    else:
        similarity = cv2.normalize(score_map, None, 0.0, 1.0, cv2.NORM_MINMAX)
        if is_min_method(method):
            similarity = 1.0 - similarity

    threshold = threshold - THRESHOLD_EPS  # float32 yuvarlama payı (bkz. postprocess.THRESHOLD_EPS)
    rows, cols = np.nonzero(similarity >= threshold)
    if rows.size == 0:
        return []
    scores = similarity[rows, cols].astype(np.float32)
    if scores.size > MAX_CANDIDATES:  # bizim taraftaki ile aynı aday sınırı
        top = np.argpartition(-scores, MAX_CANDIDATES)[:MAX_CANDIDATES]
        rows, cols, scores = rows[top], cols[top], scores[top]
    w, h = template_size
    boxes = [[int(x), int(y), w, h] for x, y in zip(cols, rows)]
    # top_k=0: NMS'ten ÖNCE aday kırpılmasın (top_k, adayları en iyi k ile sınırlar ve
    # zayıf ama ayrık tepeleri hiç değerlendirmez). Sınır NMS'ten sonra uygulanır —
    # bizim implementasyonumuzla aynı anlam.
    kept = cv2.dnn.NMSBoxes(boxes, scores.tolist(), float(threshold), float(iou_threshold), top_k=0)
    kept = np.asarray(kept, dtype=int).ravel()
    return [Match(int(cols[i]), int(rows[i]), w, h, float(scores[i])) for i in kept[:max_matches]]
