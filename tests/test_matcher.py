"""Bizim implementasyonumuzun (naif / doğrudan toplam / FFT) OpenCV ile tutarlılık testleri.

Çalıştırma:  .venv\\Scripts\\python -m pytest
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src import opencv_matcher, our_matcher
from src.compare import score_difference
from src.postprocess import box_iou, find_all_matches, min_max_loc, non_max_suppression
from src.utils import METHODS, TemplateMatchingError, convert_mode, decode_image_bytes, is_min_method

# OpenCV float32, biz float64 hesaplıyoruz. Göreli hata (fark / skor ölçeği)
# bu sınırın altında olmalı. Bu testlerdeki tipik değerler 1e-8 .. 1e-5 arasındadır.
RELATIVE_TOLERANCE = 1e-4
# Normalize yöntemlerde skorlar [-1, 1] aralığında; mutlak fark sınırı.
NORMED_ABS_TOLERANCE = 1e-4
VARIANTS = our_matcher.VARIANTS


def make_scene(height: int, width: int, color: bool, seed: int) -> np.ndarray:
    """Yumuşatılmış rastgele doku: her pencere farklı olsun diye."""
    rng = np.random.default_rng(seed)
    shape = (height, width, 3) if color else (height, width)
    image = rng.integers(0, 256, shape, dtype=np.uint8)
    return cv2.GaussianBlur(image, (5, 5), 0)


def float32_noise_bound(image: np.ndarray, template: np.ndarray) -> float:
    """OpenCV'nin float32 hesabında beklenen mutlak yuvarlama hatası ölçeği.

    Ara terim ΣT·I en fazla sqrt(ΣT² · ΣI²) olabilir (Cauchy-Schwarz). float32'de
    bu büyüklükteki bir sayının yuvarlama adımı ≈ FLT_EPSILON × büyüklük. Gerçek
    skor ~0 iken (ör. düz görüntüde TM_CCOEFF) OpenCV bu kadar "gürültü" üretir.
    """
    img = image.astype(np.float64)
    tpl = template.astype(np.float64)
    magnitude = np.sqrt(np.sum(tpl**2) * np.max(img**2) * tpl.size)  # ΣI² ≤ n · max(I²)
    return 64 * our_matcher.FLT_EPSILON * float(magnitude)


def assert_close_to_opencv(image: np.ndarray, template: np.ndarray, method: str, variant: str = "optimized") -> None:
    cv_map = opencv_matcher.match_template(image, template, method)
    our_map = our_matcher.match_template(image, template, method, variant)

    assert our_map.shape == cv_map.shape
    assert np.all(np.isfinite(our_map)), "NaN/inf üretilmemeli"
    diff = score_difference(cv_map, our_map)
    within_float32_noise = not method.endswith("NORMED") and diff.max_abs < float32_noise_bound(image, template)
    assert diff.relative < RELATIVE_TOLERANCE or within_float32_noise, (
        f"{method}/{variant}: göreli hata {diff.relative:.2e}, mutlak fark {diff.max_abs:.2e}"
    )
    if method.endswith("NORMED"):
        assert diff.max_abs < NORMED_ABS_TOLERANCE, f"{method}/{variant}: mutlak fark {diff.max_abs:.2e}"


SIZES = [
    # (görüntü_h, görüntü_w, template_y, template_x, template_h, template_w)
    (60, 80, 10, 20, 15, 12),
    (97, 131, 40, 55, 31, 23),
    (150, 120, 100, 7, 40, 50),
]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("color", [False, True], ids=["gri", "renkli"])
@pytest.mark.parametrize("size", SIZES, ids=lambda s: f"{s[1]}x{s[0]}_t{s[5]}x{s[4]}")
def test_matches_opencv(variant: str, method: str, color: bool, size: tuple[int, ...]) -> None:
    """6 yöntem × gri/renk × 3 sürüm × 3 boyut: skorlar OpenCV ile tolerans içinde, konum aynı."""
    ih, iw, ty, tx, th, tw = size
    image = make_scene(ih, iw, color, seed=ih + iw)
    template = image[ty : ty + th, tx : tx + tw].copy()
    assert_close_to_opencv(image, template, method, variant)

    cv_best = opencv_matcher.find_best_match(opencv_matcher.match_template(image, template, method), method, (tw, th))
    our_best = our_matcher.find_best_match(
        our_matcher.match_template(image, template, method, variant), method, (tw, th)
    )
    if method != "TM_CCORR":
        # Template görüntüden kesildiği için gerçek konum (tx, ty) bulunmalı.
        assert (our_best.x, our_best.y) == (tx, ty)
    # TM_CCORR parlaklığa duyarlıdır, en iyi konum template'in yeri olmayabilir;
    # ama OpenCV ile aynı yer olmalı.
    assert (our_best.x, our_best.y) == (cv_best.x, cv_best.y)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("color", [False, True], ids=["gri", "renkli"])
def test_three_variants_agree(method: str, color: bool) -> None:
    """Naif, doğrudan toplam ve FFT birbirini doğrulamalı (üçü de float64)."""
    image = make_scene(30, 40, color, seed=7)
    template = image[8:19, 12:21].copy()
    naive = our_matcher.match_template(image, template, method, "naive")
    scale = max(float(np.abs(naive).max()), 1.0)
    for variant in ("optimized", "fft"):
        other = our_matcher.match_template(image, template, method, variant)
        assert np.max(np.abs(naive - other)) / scale < 1e-9, variant


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("method", METHODS)
def test_float_input(variant: str, method: str) -> None:
    """float32 girdi de (OpenCV'nin kabul ettiği diğer tip) doğru çalışmalı."""
    image = make_scene(50, 60, False, seed=3).astype(np.float32) / 255.0
    template = image[5:20, 10:30].copy()
    assert_close_to_opencv(image, template, method, variant)


@pytest.mark.parametrize("method", METHODS)
def test_large_template_fft(method: str) -> None:
    """Büyük template (FFT'nin avantajlı olduğu durum) ve 2'nin kuvveti olmayan boyutlar."""
    image = make_scene(203, 317, True, seed=13)
    template = image[20:150, 30:210].copy()
    assert_close_to_opencv(image, template, method, "fft")


# ---------------------------------------------------------------------------
# Kendi FFT'miz (np.fft YALNIZCA burada, doğruluğu kanıtlamak için kullanılır)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2, 4, 8, 64, 512, 2048])
def test_fft1d_matches_numpy(n: int) -> None:
    rng = np.random.default_rng(n)
    x = rng.normal(size=(3, n)) + 1j * rng.normal(size=(3, n))
    np.testing.assert_allclose(our_matcher.fft1d(x), np.fft.fft(x), atol=1e-9 * max(n, 1))
    np.testing.assert_allclose(our_matcher.fft1d(our_matcher.fft1d(x), inverse=True), x, atol=1e-12)


@pytest.mark.parametrize("shape", [(1, 1), (4, 8), (64, 32), (2, 128, 256)])
def test_fft2d_matches_numpy(shape: tuple[int, ...]) -> None:
    a = np.random.default_rng(1).normal(size=shape)
    np.testing.assert_allclose(our_matcher.fft2d(a), np.fft.fft2(a), atol=1e-9)
    np.testing.assert_allclose(our_matcher.fft2d(our_matcher.fft2d(a), inverse=True).real, a, atol=1e-12)


def test_fft1d_rejects_non_power_of_two() -> None:
    with pytest.raises(ValueError, match="2'nin kuvveti"):
        our_matcher.fft1d(np.zeros(6))


def test_bit_reversal_and_next_power() -> None:
    assert our_matcher.bit_reversed_indices(8).tolist() == [0, 4, 2, 6, 1, 5, 3, 7]
    assert [our_matcher.next_power_of_two(n) for n in (1, 2, 3, 5, 64, 65)] == [1, 2, 4, 8, 64, 128]


def test_cross_correlation_fft_equals_direct() -> None:
    image = our_matcher.to_float_planes(make_scene(45, 70, True, seed=4))
    template = our_matcher.to_float_planes(make_scene(12, 9, True, seed=5))
    direct = our_matcher.cross_correlation(image, template)
    fft = our_matcher.cross_correlation_fft(image, template)
    np.testing.assert_allclose(fft, direct, rtol=1e-11, atol=1e-6)


# ---------------------------------------------------------------------------
# Kenar durumları
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("value", [0, 128], ids=["siyah", "gri128"])
def test_flat_image(variant: str, method: str, value: int) -> None:
    """Tek renkli görüntü: payda 0 olur; OpenCV ile aynı sabit sonuç, NaN yok."""
    image = np.full((40, 50), value, dtype=np.uint8)
    template = np.full((10, 12), value, dtype=np.uint8)
    cv_map = opencv_matcher.match_template(image, template, method)
    our_map = our_matcher.match_template(image, template, method, variant)
    assert np.all(np.isfinite(our_map))
    # Normalize olmayanlarda OpenCV'nin float32 yuvarlama gürültüsüne izin ver
    # (ör. TM_CCOEFF'te doğru değer 0, OpenCV ±0.125 verebilir).
    atol = 1e-4 if method.endswith("NORMED") else max(1e-4, float32_noise_bound(image, template))
    np.testing.assert_allclose(our_map, cv_map, atol=atol, rtol=1e-6)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("method", METHODS)
def test_flat_template_on_textured_image(variant: str, method: str) -> None:
    """Düz template (varyans 0) — CCOEFF_NORMED'de OpenCV tüm haritayı 1 yapar."""
    image = make_scene(40, 50, False, seed=11)
    template = np.full((8, 8), 90, dtype=np.uint8)
    assert_close_to_opencv(image, template, method, variant)
    if method == "TM_CCOEFF_NORMED":
        assert np.all(our_matcher.match_template(image, template, method, variant) == 1.0)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("method", METHODS)
def test_partially_flat_image(variant: str, method: str) -> None:
    """Görüntünün bir kısmı düz, bir kısmı dokulu: kenar kuralları karışık bölgede de doğru."""
    image = make_scene(60, 80, False, seed=5)
    image[:, :40] = 200
    template = image[20:35, 30:50].copy()  # yarısı düz, yarısı dokulu
    assert_close_to_opencv(image, template, method, variant)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("color", [False, True], ids=["gri", "renkli"])
def test_template_same_size_as_image(variant: str, method: str, color: bool) -> None:
    """Template = görüntü boyutu → 1x1 skor haritası."""
    image = make_scene(25, 30, color, seed=2)
    assert our_matcher.match_template(image, image.copy(), method, variant).shape == (1, 1)
    assert_close_to_opencv(image, image.copy(), method, variant)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("method", METHODS)
def test_one_pixel_template(variant: str, method: str) -> None:
    """1x1 template → skor haritası görüntüyle aynı boyutta."""
    image = make_scene(20, 25, False, seed=9)
    template = image[4:5, 6:7].copy()
    assert our_matcher.match_template(image, template, method, variant).shape == (20, 25)
    assert_close_to_opencv(image, template, method, variant)


# ---------------------------------------------------------------------------
# Girdi doğrulama ve dosya formatları
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("image", "template", "fragment"),
    [
        (np.zeros((10, 10), np.uint8), np.zeros((12, 5), np.uint8), "büyük olamaz"),
        (np.zeros((10, 10), np.uint8), np.zeros((0, 3), np.uint8), "boş"),
        (np.zeros((0, 0), np.uint8), np.zeros((1, 1), np.uint8), "boş"),
        (np.zeros((10, 10, 3), np.uint8), np.zeros((3, 3), np.uint8), "Kanal sayıları"),
        (np.zeros((10, 10), np.int32), np.zeros((3, 3), np.int32), "tipi"),
        (np.zeros((10, 10), np.uint16), np.zeros((3, 3), np.uint16), "tipi"),
        (np.zeros((10, 10, 4), np.uint8), np.zeros((3, 3, 4), np.uint8), "kanallı"),
        (np.zeros((10, 10, 3, 2), np.uint8), np.zeros((3, 3), np.uint8), "boyutlu"),
        (None, np.zeros((3, 3), np.uint8), "None"),
        ([[1, 2]], np.zeros((1, 1), np.uint8), "NumPy"),
        (np.full((10, 10), np.nan, np.float32), np.zeros((3, 3), np.float32), "NaN"),
    ],
)
def test_input_validation(image, template, fragment: str) -> None:
    """Hatalı girdilerde Türkçe ve anlaşılır hata; çökme yok (her iki implementasyonda)."""
    for variant in VARIANTS:
        with pytest.raises(TemplateMatchingError, match=fragment):
            our_matcher.match_template(image, template, "TM_SQDIFF", variant)
    with pytest.raises(TemplateMatchingError, match=fragment):
        opencv_matcher.match_template(image, template, "TM_SQDIFF")


def test_unknown_method_and_variant() -> None:
    image, template = np.zeros((5, 5), np.uint8), np.zeros((2, 2), np.uint8)
    with pytest.raises(TemplateMatchingError, match="Bilinmeyen yöntem"):
        our_matcher.match_template(image, template, "TM_XYZ")
    with pytest.raises(ValueError, match="Bilinmeyen sürüm"):
        our_matcher.match_template(image, template, "TM_SQDIFF", "gpu")


def test_alpha_png_is_loaded_as_three_channels() -> None:
    """Alpha kanallı (BGRA) PNG yüklenince alpha atılır, 3 kanal olarak eşleştirilebilir."""
    bgra = np.dstack([make_scene(30, 40, True, seed=1), np.full((30, 40), 128, np.uint8)])
    ok, encoded = cv2.imencode(".png", bgra)
    assert ok
    image = decode_image_bytes(encoded.tobytes(), "color")
    assert image.shape == (30, 40, 3)
    assert_close_to_opencv(image, image[5:15, 10:25].copy(), "TM_CCOEFF_NORMED", "fft")


def test_16bit_png_is_loaded_as_8bit() -> None:
    """16-bit PNG yüklenince 8-bit'e çevrilir (OpenCV matchTemplate 16-bit kabul etmez)."""
    image16 = (make_scene(30, 40, False, seed=2).astype(np.uint16) * 257).astype(np.uint16)
    ok, encoded = cv2.imencode(".png", image16)
    assert ok
    image = decode_image_bytes(encoded.tobytes(), "gray")
    assert image.dtype == np.uint8 and image.shape == (30, 40)
    assert_close_to_opencv(image, image[3:13, 4:20].copy(), "TM_SQDIFF_NORMED")


def test_gray_template_with_color_image() -> None:
    """Gri template + renkli görüntü: doğrudan verilirse Türkçe hata; mod dönüşümüyle çalışır."""
    color_image = make_scene(40, 50, True, seed=6)
    gray_template = convert_mode(color_image, "gray")[10:20, 5:25].copy()
    with pytest.raises(TemplateMatchingError, match="Kanal sayıları"):
        our_matcher.match_template(color_image, gray_template, "TM_CCOEFF_NORMED")
    template = convert_mode(gray_template, "color")
    gray_image = convert_mode(color_image, "gray")
    assert our_matcher.match_template(gray_image, gray_template, "TM_CCOEFF_NORMED").shape == (31, 31)
    assert our_matcher.match_template(convert_mode(gray_image, "color"), template, "TM_CCOEFF_NORMED").shape == (31, 31)


def test_corrupt_file_bytes() -> None:
    for data in (b"", b"bu bir resim degil", b"\x89PNG\r\n\x1a\n" + b"\x00" * 20):
        with pytest.raises(TemplateMatchingError, match="okunamadı"):
            decode_image_bytes(data)


# ---------------------------------------------------------------------------
# Yardımcılar: integral görüntü, minMaxLoc, IoU, NMS, çoklu eşleşme
# ---------------------------------------------------------------------------


def test_integral_image_matches_opencv() -> None:
    plane = make_scene(17, 23, False, seed=1)
    np.testing.assert_allclose(our_matcher.integral_image(plane), cv2.integral(plane, sdepth=cv2.CV_64F))


def test_window_sums_bruteforce() -> None:
    plane = make_scene(12, 15, False, seed=4).astype(np.float64)
    sums = our_matcher.window_sums(our_matcher.integral_image(plane), 4, 6)
    expected = np.array([[plane[y : y + 4, x : x + 6].sum() for x in range(10)] for y in range(9)])
    np.testing.assert_allclose(sums, expected)


def test_min_max_loc_matches_opencv() -> None:
    rng = np.random.default_rng(0)
    scores = rng.random((37, 53)).astype(np.float32)
    scores[5, 7] = scores[20, 30] = 2.0  # eşitlik: ilk rastlanan seçilmeli
    scores[30, 2] = scores[1, 40] = -1.0
    ours = min_max_loc(scores)
    theirs = cv2.minMaxLoc(scores)
    assert ours[2] == theirs[2] and ours[3] == theirs[3]
    assert ours[0] == pytest.approx(theirs[0]) and ours[1] == pytest.approx(theirs[1])


def test_box_iou() -> None:
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert box_iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(50 / 150)
    assert box_iou((0, 0, 10, 10), (20, 20, 5, 5)) == 0.0


def test_nms_keeps_best_and_suppresses_overlaps() -> None:
    boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [50, 50, 10, 10], [51, 50, 10, 10]])
    scores = np.array([0.8, 0.9, 0.7, 0.95])
    assert non_max_suppression(boxes, scores, iou_threshold=0.3) == [3, 1]


def test_multi_match_counts_agree_with_opencv() -> None:
    """Aynı nesneden 4 kopya: iki taraf da 4 nesne bulmalı."""
    image = np.full((120, 160), 40, np.uint8)
    patch = make_scene(20, 20, False, seed=8)
    positions = [(10, 10), (100, 15), (30, 80), (120, 90)]
    for x, y in positions:
        image[y : y + 20, x : x + 20] = patch
    method = "TM_CCOEFF_NORMED"
    ours = find_all_matches(our_matcher.match_template(image, patch, method, "fft"), method, (20, 20), 0.9)
    theirs = opencv_matcher.find_all_matches(opencv_matcher.match_template(image, patch, method), method, (20, 20), 0.9)
    assert sorted((m.x, m.y) for m in ours) == sorted(positions)
    assert sorted((m.x, m.y) for m in theirs) == sorted(positions)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("threshold", [0.3, 0.6, 0.9])
def test_multi_match_identical_boxes_at_any_threshold(method: str, threshold: float) -> None:
    """Düşük eşikte de (çok sayıda aday) iki taraf aynı kutuları bulmalı.

    Regresyon testi: cv2.dnn.NMSBoxes'un top_k parametresi adayları NMS'ten önce
    kırptığında OpenCV tarafı daha az nesne buluyordu.
    """
    image = make_scene(120, 160, False, seed=21)
    template = image[30:50, 40:65].copy()
    size = (25, 20)
    ours = find_all_matches(our_matcher.match_template(image, template, method), method, size, threshold)
    theirs = opencv_matcher.find_all_matches(
        opencv_matcher.match_template(image, template, method), method, size, threshold
    )
    assert len(ours) == len(theirs)
    matched = sum(any(box_iou(o.box, t.box) > 0.5 for t in theirs) for o in ours)
    assert matched == len(ours)


def test_is_min_method() -> None:
    assert [is_min_method(m) for m in METHODS] == [True, True, False, False, False, False]
