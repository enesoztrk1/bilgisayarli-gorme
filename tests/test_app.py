"""Web demosu testleri (Streamlit AppTest): uygulama başsız çalıştırılıp etkileşimler denenir.

Her senaryoda: istisna (traceback) yok, beklenmeyen hata mesajı yok. Hatalı girdilerde
ise kullanıcı dostu Türkçe hata mesajı görünmeli.
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from src.utils import METHODS, list_sample_images

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app.py")
SAMPLES = [p.name for p in list_sample_images(ROOT / "data" / "samples")]


def new_app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    return at


def assert_clean(at: AppTest, allow_errors: bool = False) -> None:
    exceptions = [str(e.value)[:300] for e in at.exception]
    assert not exceptions, f"İstisna oluştu: {exceptions}"
    if not allow_errors:
        errors = [e.value for e in at.error]
        assert not errors, f"Hata mesajı: {errors}"


def sidebar_radio(at: AppTest, label: str):
    return next(r for r in at.sidebar.radio if r.label == label)


def select_sample(at: AppTest, name: str) -> None:
    box = at.sidebar.selectbox[0]
    box.select_index(list(box.options).index(Path(name).stem))  # seçenekler dosya kökü olarak görünür
    at.run()


def metric_values(at: AppTest, label: str) -> list[str]:
    return [m.value for m in at.metric if m.label == label]


def png_bytes(image: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


@pytest.fixture(scope="module")
def app() -> AppTest:
    return new_app()


def test_initial_load(app: AppTest) -> None:
    assert_clean(app)
    assert len(app.tabs) == 5
    locations = metric_values(app, "Konum (x, y)")
    assert len(locations) == 2 and locations[0] == locations[1], locations


@pytest.mark.parametrize("sample", SAMPLES)
@pytest.mark.parametrize("mode", ["gray", "color"])
def test_every_sample_and_mode(sample: str, mode: str) -> None:
    at = new_app()
    sidebar_radio(at, "Renk modu").set_value(mode)
    at.run()
    select_sample(at, sample)
    assert_clean(at)
    locations = metric_values(at, "Konum (x, y)")
    assert locations[0] == locations[1], f"{sample}/{mode}: {locations}"


@pytest.mark.parametrize("variant", ["optimized", "fft"])
@pytest.mark.parametrize("method", METHODS)
def test_every_method_and_variant(app: AppTest, method: str, variant: str) -> None:
    app.radio(key="live_variant").set_value(variant)
    app.selectbox(key="live_method").set_value(method)
    app.run()
    assert_clean(app)
    locations = metric_values(app, "Konum (x, y)")
    assert locations[0] == locations[1]


def test_naive_on_small_scene_runs_without_warning() -> None:
    at = new_app()
    select_sample(at, "4_kucuk_sahne.png")
    at.radio(key="live_variant").set_value("naive")
    at.run()
    assert_clean(at)
    assert not at.warning
    locations = metric_values(at, "Konum (x, y)")
    assert locations[0] == locations[1]


def test_naive_on_large_image_warns_and_shrinks() -> None:
    at = new_app()
    sidebar_radio(at, "Renk modu").set_value("color")
    at.run()
    at.radio(key="live_variant").set_value("naive")
    at.run()
    assert_clean(at)
    assert any("Naif sürüm bu boyutta" in w.value for w in at.warning)
    assert any("küçültülmüş" in i.value for i in at.info)
    at.toggle(key="live_shrink").set_value(False)
    at.run()
    assert_clean(at)
    assert any("çalıştırılmadı" in i.value for i in at.info)


@pytest.mark.parametrize("threshold", [0.3, 0.5, 0.8, 1.0])
@pytest.mark.parametrize("sample", ["2_coklu_sahne.png", "5_gercek_paralar.png"])
def test_multi_match_counts_equal(sample: str, threshold: float) -> None:
    at = new_app()
    select_sample(at, sample)
    at.slider(key="multi_threshold").set_value(threshold)
    at.run()
    assert_clean(at)
    counts = metric_values(at, "Bulunan nesne")
    assert len(counts) == 2 and counts[0] == counts[1], counts


def test_methods_tab_and_speed_section(app: AppTest) -> None:
    app.button(key="run_methods").click()
    app.run()
    assert_clean(app)
    table = next(df.value for df in app.dataframe if "Yöntem" in df.value.columns)
    assert len(table) == 6
    assert set(table["Konum aynı"]) == {"✓"}
    app.button(key="run_speed").click()
    app.run()
    assert_clean(app)
    speed = next(df.value for df in app.dataframe if "İmplementasyon" in df.value.columns)
    assert len(speed) == 4


@pytest.mark.parametrize(
    "values",
    [
        {"Gürültü (σ)": 0.0, "Parlaklık": 0, "Bulanıklık (σ)": 0.0, "Ölçek": 1.0, "Dönme (°)": 0},
        {"Gürültü (σ)": 80.0, "Parlaklık": 100, "Bulanıklık (σ)": 8.0, "Ölçek": 1.5, "Dönme (°)": 45},
        {"Gürültü (σ)": 0.0, "Parlaklık": -100, "Bulanıklık (σ)": 0.0, "Ölçek": 0.5, "Dönme (°)": -45},
    ],
    ids=["varsayilan", "maksimum", "minimum"],
)
def test_robustness_extremes(values: dict) -> None:
    at = new_app()
    sliders = {s.label: s for s in at.slider}
    for label, value in values.items():
        sliders[label].set_value(value)
    next(b for b in at.button if "Uygula" in str(b.label)).click()
    at.run()
    assert_clean(at)
    summary = [m.value for m in at.markdown if "Başarılı yöntem sayısı" in m.value]
    assert summary
    if values["Ölçek"] == 1.0 and values["Dönme (°)"] == 0:
        assert "6 / 6" in summary[0]


def test_algorithm_tab_slider(app: AppTest) -> None:
    step = app.slider(key="algo_step")
    for value in (0, step.max // 2, step.max):
        step.set_value(value)
        app.run()
        assert_clean(app)


def test_region_selection_with_sliders() -> None:
    at = new_app()
    sidebar_radio(at, "Template kaynağı").set_value("Görüntüden bölge seç")
    at.run()
    assert_clean(at)
    next(r for r in at.radio if r.label == "Seçim aracı").set_value("Kaydırıcılarla seç")
    at.run()
    width = next(s for s in at.slider if s.label == "Genişlik")
    for value in (width.min, width.max):
        width.set_value(value)
        at.run()
        assert_clean(at)


# ---------------------------------------------------------------------------
# Kullanıcının yüklediği dosyalar (hatalı girdiler dahil)
# ---------------------------------------------------------------------------


def upload_image(at: AppTest, data: bytes, name: str = "foto.png") -> None:
    sidebar_radio(at, "Kaynak").set_value("Kendi görüntüm")
    at.run()
    at.sidebar.file_uploader[0].set_value((name, data, "image/png"))
    at.run()


def test_corrupt_upload_shows_turkish_error() -> None:
    at = new_app()
    upload_image(at, b"bu bir resim degil", "bozuk.png")
    assert_clean(at, allow_errors=True)
    assert any("okunamadı" in e.value for e in at.error)


def test_huge_upload_is_resized() -> None:
    at = new_app()
    rng = np.random.default_rng(0)
    huge = cv2.GaussianBlur(rng.integers(0, 256, (2400, 3200, 3), dtype=np.uint8), (9, 9), 0)
    upload_image(at, png_bytes(huge))
    sidebar_radio(at, "Template kaynağı").set_value("Görüntüden bölge seç")
    at.run()
    assert_clean(at)
    assert any("ölçeklendi" in c.value for c in at.sidebar.caption)


def test_template_larger_than_image_shows_turkish_error() -> None:
    at = new_app()
    upload_image(at, png_bytes(np.full((40, 50, 3), 120, np.uint8)))
    sidebar_radio(at, "Template kaynağı").set_value("Template dosyası yükle")
    at.run()
    at.sidebar.file_uploader[1].set_value(("sablon.png", png_bytes(np.full((80, 90, 3), 50, np.uint8)), "image/png"))
    at.run()
    assert_clean(at, allow_errors=True)
    assert any("büyük olamaz" in e.value for e in at.error)


def test_alpha_and_16bit_uploads() -> None:
    rng = np.random.default_rng(1)
    base = cv2.GaussianBlur(rng.integers(0, 256, (120, 160, 3), dtype=np.uint8), (5, 5), 0)
    alpha = np.dstack([base, np.full((120, 160), 200, np.uint8)])
    sixteen = base.astype(np.uint16) * 257
    for image in (alpha, sixteen):
        at = new_app()
        upload_image(at, png_bytes(image))
        sidebar_radio(at, "Template kaynağı").set_value("Görüntüden bölge seç")
        at.run()
        assert_clean(at)
        locations = metric_values(at, "Konum (x, y)")
        assert locations[0] == locations[1]


# ---------------------------------------------------------------------------
# Performans
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", ["optimized", "fft"])
def test_live_comparison_under_two_seconds(variant: str) -> None:
    """Varsayılan örnekte (gri) yöntem değiştirince canlı karşılaştırma 2 saniyenin altında bitmeli."""
    at = new_app()
    at.radio(key="live_variant").set_value(variant)
    at.run()
    durations = []
    for method in ("TM_SQDIFF", "TM_CCORR_NORMED", "TM_CCOEFF"):  # önbellekte olmayan hesaplar
        at.selectbox(key="live_method").set_value(method)
        start = time.perf_counter()
        at.run()
        durations.append(time.perf_counter() - start)
        assert_clean(at)
    assert max(durations) < 2.0, f"{variant}: {[f'{d:.2f} s' for d in durations]}"
