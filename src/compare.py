"""OpenCV ile bizim implementasyonumuzu kıyaslayan metrikler.

* Skor haritası farkı: maksimum / ortalama mutlak fark, göreli hata
* Konum: en iyi eşleşme aynı mı, tespit kutuları arası IoU
* Süre: ısınma turu + çoklu tekrar + medyan
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import opencv_matcher, our_matcher
from .postprocess import box_iou


@dataclass(frozen=True)
class ScoreDifference:
    """İki skor haritası arasındaki fark özetleri."""

    max_abs: float  # max |R_opencv − R_bizim|
    mean_abs: float  # ortalama |R_opencv − R_bizim|
    relative: float  # max_abs / (OpenCV haritasının değer aralığı)


def score_difference(reference: np.ndarray, ours: np.ndarray) -> ScoreDifference:
    """Skor haritalarını float64'te kıyaslar.

    Göreli hata = maksimum fark / skorların ölçeği; ölçek, skor aralığı
    (max − min) ile en büyük mutlak skordan büyük olanıdır. Böylece değerleri
    milyonlarca olan TM_SQDIFF ile [0, 1] aralığındaki normalize yöntemler aynı
    ölçekte yorumlanabilir; harita neredeyse sabitse de (aralık ≈ 0) oran şişmez.
    """
    if reference.shape != ours.shape:
        raise ValueError(f"Skor haritası boyutları farklı: {reference.shape} ≠ {ours.shape}")
    ref = reference.astype(np.float64)
    diff = np.abs(ref - ours.astype(np.float64))
    scale = max(float(ref.max() - ref.min()), float(np.abs(ref).max()))
    if scale <= 0:
        scale = 1.0
    return ScoreDifference(float(diff.max()), float(diff.mean()), float(diff.max()) / scale)


def difference_map(reference: np.ndarray, ours: np.ndarray) -> np.ndarray:
    """|R_opencv − R_bizim| haritası (görselleştirme için)."""
    return np.abs(reference.astype(np.float64) - ours.astype(np.float64))


def time_function(fn: Callable[..., Any], *args: Any, repeats: int = 5, warmup: int = 1) -> float:
    """Fonksiyonun medyan çalışma süresi (saniye).

    Isınma turu: ilk çağrıda önbellek, bellek ayırma vb. etkiler süreyi şişirir;
    o turları ölçüme katmıyoruz. Medyan, ortalamaya göre aykırı ölçümlere
    (ör. işletim sisteminin araya girmesi) daha dayanıklıdır.
    """
    for _ in range(warmup):
        fn(*args)
    durations = []
    for _ in range(max(1, repeats)):
        start = time.perf_counter()
        fn(*args)
        durations.append(time.perf_counter() - start)
    return statistics.median(durations)


def compare_method(
    image: np.ndarray,
    template: np.ndarray,
    method: str,
    repeats: int = 3,
    measure_time: bool = True,
    include_naive: bool = False,
    naive_repeats: int = 1,
) -> dict[str, Any]:
    """Tek bir yöntem için OpenCV ↔ bizim implementasyon (doğrudan toplam + FFT) karşılaştırması.

    Args:
        measure_time: False ise yalnızca doğruluk ölçülür (hızlı).
        include_naive: True ise naif sürüm de çalıştırılır (sadece küçük görüntüler için).

    Returns:
        Tablo satırı olarak kullanılabilecek sözlük (sayısal değerler + skor haritaları).
        "our_*" alanları doğrudan toplam ("optimized"), "fft_*" alanları kendi FFT'miz içindir.
    """
    template_size = (template.shape[1], template.shape[0])

    cv_map = opencv_matcher.match_template(image, template, method)
    our_map = our_matcher.match_template(image, template, method, "optimized")
    fft_map = our_matcher.match_template(image, template, method, "fft")
    cv_best = opencv_matcher.find_best_match(cv_map, method, template_size)
    our_best = our_matcher.find_best_match(our_map, method, template_size)
    fft_best = our_matcher.find_best_match(fft_map, method, template_size)
    diff = score_difference(cv_map, our_map)
    fft_diff = score_difference(cv_map, fft_map)

    row: dict[str, Any] = {
        "method": method,
        "max_abs_diff": diff.max_abs,
        "mean_abs_diff": diff.mean_abs,
        "relative_error": diff.relative,
        "fft_max_abs_diff": fft_diff.max_abs,
        "fft_relative_error": fft_diff.relative,
        "fft_vs_direct_max_abs": float(np.max(np.abs(fft_map - our_map))),
        "opencv_loc": (cv_best.x, cv_best.y),
        "our_loc": (our_best.x, our_best.y),
        "fft_loc": (fft_best.x, fft_best.y),
        "same_location": (cv_best.x, cv_best.y) == (our_best.x, our_best.y),
        "fft_same_location": (cv_best.x, cv_best.y) == (fft_best.x, fft_best.y),
        "iou": box_iou(cv_best.box, our_best.box),
        "opencv_score": cv_best.score,
        "our_score": our_best.score,
        "opencv_time_s": None,
        "our_time_s": None,
        "fft_time_s": None,
        "naive_time_s": None,
        "naive_max_abs_diff": None,
        "opencv_map": cv_map,
        "our_map": our_map,
    }
    if measure_time:
        row["opencv_time_s"] = time_function(opencv_matcher.match_template, image, template, method, repeats=repeats)
        row["our_time_s"] = time_function(
            our_matcher.match_template, image, template, method, "optimized", repeats=repeats
        )
        row["fft_time_s"] = time_function(our_matcher.match_template, image, template, method, "fft", repeats=repeats)
    if include_naive:
        naive_map = our_matcher.match_template(image, template, method, "naive")
        row["naive_max_abs_diff"] = score_difference(cv_map, naive_map).max_abs
        row["naive_time_s"] = time_function(
            our_matcher.match_template, image, template, method, "naive", repeats=naive_repeats, warmup=0
        )
    return row
