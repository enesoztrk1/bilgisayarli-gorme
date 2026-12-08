"""Web demosu testleri (Streamlit AppTest): uygulama başsız çalıştırılıp etkileşimler denenir.

Her senaryoda: istisna (traceback) yok, beklenmeyen hata mesajı yok. Hatalı girdilerde
ise kullanıcı dostu Türkçe hata mesajı görünmeli.

Arayüz kendi HTML bileşenlerini kullanır (ui/components.py): ölçümler `data-metric`/`data-value`,
notlar `data-tone`, tablolar `data-table`/`data-col` öznitelikleriyle okunur.
"""

from __future__ import annotations

import re
import time
from html import unescape
from html.parser import HTMLParser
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


def markdowns(at: AppTest, sidebar: bool = False) -> list[str]:
    return [m.value for m in (at.sidebar.markdown if sidebar else at.markdown)]


def notes(at: AppTest, tone: str) -> list[str]:
    """Belirtilen tondaki not bileşenlerinin düz metni (info | warn | error)."""
    pattern = re.compile(rf"<div class='tm-note tm-note--{tone}'[^>]*>(.*)</div>", re.S)
    found = []
    for value in markdowns(at):
        match = pattern.search(value)
        if match:
            found.append(unescape(re.sub(r"<[^>]+>", " ", match.group(1))))
    return found


def error_messages(at: AppTest) -> list[str]:
    return [e.value for e in at.error] + notes(at, "error")


def assert_clean(at: AppTest, allow_errors: bool = False) -> None:
    exceptions = [str(e.value)[:300] for e in at.exception]
    assert not exceptions, f"İstisna oluştu: {exceptions}"
    if not allow_errors:
        errors = error_messages(at)
        assert not errors, f"Hata mesajı: {errors}"


def sidebar_radio(at: AppTest, label: str):
    return next(r for r in at.sidebar.radio if r.label == label)


def select_sample(at: AppTest, name: str) -> None:
    box = at.sidebar.selectbox[0]
    box.select_index(list(box.options).index(Path(name).stem))  # seçenekler dosya kökü olarak görünür
    at.run()


METRIC = re.compile(r"data-metric='([^']*)' data-value='([^']*)'")


def metric_values(at: AppTest, label: str) -> list[str]:
    """Ölçüm kartlarının değerleri (sayfadaki sırayla)."""
    values = []
    for value in markdowns(at):
        values += [unescape(v) for k, v in METRIC.findall(value) if unescape(k) == label]
    return values


class _TableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[dict[str, str]] = []
        self._col: str | None = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "tr":
            self.rows.append({})
        elif tag == "td" and "data-col" in attrs:
            self._col = attrs["data-col"]
            self.rows[-1][self._col] = ""

    def handle_endtag(self, tag):
        if tag == "td":
            self._col = None

    def handle_data(self, data):
        if self._col is not None:
            self.rows[-1][self._col] += data.strip()


def table_rows(at: AppTest, table_id: str) -> list[dict[str, str]]:
    """`data-table` kimliğiyle basılmış HTML tablonun satırları (sütun → hücre metni)."""
    for value in markdowns(at):
        if f"data-table='{table_id}'" in value:
            parser = _TableParser()
            parser.feed(value)
            return [row for row in parser.rows if row]
    raise AssertionError(f"'{table_id}' tablosu bulunamadı")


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
    assert not at.warning and not notes(at, "warn")
    locations = metric_values(at, "Konum (x, y)")
    assert locations[0] == locations[1]


def test_naive_on_large_image_warns_and_shrinks() -> None:
    at = new_app()
    sidebar_radio(at, "Renk modu").set_value("color")
    at.run()
    at.radio(key="live_variant").set_value("naive")
    at.run()
    assert_clean(at)
    assert any("Naif sürüm bu boyutta" in w for w in notes(at, "warn"))
    assert any("küçültülmüş" in i for i in notes(at, "info"))
    at.toggle(key="live_shrink").set_value(False)
    at.run()
    assert_clean(at)
    assert any("çalıştırılmadı" in i for i in notes(at, "info"))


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
    table = table_rows(app, "methods")
    assert len(table) == 6
    assert [row["Yöntem"] for row in table] == list(METHODS)
    assert {row["Konum aynı"] for row in table} == {"aynı"}
    assert all(row["OpenCV konum"] == row["Bizim konum"] for row in table)
    app.button(key="run_speed").click()
    app.run()
    assert_clean(app)
    speed = table_rows(app, "speed")
    assert len(speed) == 4
    assert speed[0]["İmplementasyon"] == "OpenCV" and speed[0]["Süre"].endswith(("ms", "s"))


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
    summary = [m for m in markdowns(at) if "Başarılı yöntem sayısı" in m]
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
    assert any("okunamadı" in e for e in error_messages(at))


def test_huge_upload_is_resized() -> None:
    at = new_app()
    rng = np.random.default_rng(0)
    huge = cv2.GaussianBlur(rng.integers(0, 256, (2400, 3200, 3), dtype=np.uint8), (9, 9), 0)
    upload_image(at, png_bytes(huge))
    sidebar_radio(at, "Template kaynağı").set_value("Görüntüden bölge seç")
    at.run()
    assert_clean(at)
    assert any("ölçeklendi" in m for m in markdowns(at, sidebar=True))


def test_template_larger_than_image_shows_turkish_error() -> None:
    at = new_app()
    upload_image(at, png_bytes(np.full((40, 50, 3), 120, np.uint8)))
    sidebar_radio(at, "Template kaynağı").set_value("Template dosyası yükle")
    at.run()
    at.sidebar.file_uploader[1].set_value(("sablon.png", png_bytes(np.full((80, 90, 3), 50, np.uint8)), "image/png"))
    at.run()
    assert_clean(at, allow_errors=True)
    assert any("büyük olamaz" in e for e in error_messages(at))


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


def test_uploaded_file_name_is_escaped() -> None:
    """Dosya adı arayüze HTML olarak basılırken kaçırılmalı (unsafe_allow_html güvenliği)."""
    rng = np.random.default_rng(2)
    image = cv2.GaussianBlur(rng.integers(0, 256, (120, 160, 3), dtype=np.uint8), (5, 5), 0)
    at = new_app()
    upload_image(at, png_bytes(image), "<img src=x onerror=alert(1)>.png")
    assert_clean(at)
    sidebar = " ".join(markdowns(at, sidebar=True))
    assert "<img src=x" not in sidebar
    assert "&lt;img src=x onerror=alert(1)&gt;.png" in sidebar


def page_css(at: AppTest) -> str:
    return next(m for m in markdowns(at) if m.startswith("<style>"))


def test_presentation_mode() -> None:
    """Sunum modu: taban yazı büyür, yardımcı metinler gizlenir; skor haritaları 2 sütuna iner."""
    hide_help = ".stApp .tm-help, .stApp .tm-optional"
    at = new_app()
    css = page_css(at)
    assert "html { font-size: 16px; }" in css and hide_help not in css
    at.toggle(key="presentation_mode").set_value(True)
    at.run()
    assert_clean(at)
    css = page_css(at)
    assert "html { font-size: 19px; }" in css and hide_help in css
    at.button(key="run_methods").click()
    at.run()
    assert_clean(at)
    assert len(table_rows(at, "methods")) == 6
    locations = metric_values(at, "Konum (x, y)")
    assert len(locations) == 2 and locations[0] == locations[1]


def test_no_emoji_or_check_marks_in_interface(app: AppTest) -> None:
    text = " ".join(markdowns(app) + markdowns(app, sidebar=True))
    assert not re.search("[\u2713\u2717\u2714\u2716\U0001f300-\U0001faff\u2600-\u27bf]", text)


# ---------------------------------------------------------------------------
# Manuel testte bulunan sorunların regresyon testleri
# ---------------------------------------------------------------------------


def main_layout(at: AppTest) -> list[str]:
    """Ana alanın üst düzey öğe tipleri (sekmeler dahil). Sekmelerin yeri değişmemeli."""
    return [getattr(node, "type", type(node).__name__) for node in at.main.children.values()]


def test_layout_above_tabs_is_constant_for_every_template_source() -> None:
    """Sorun 4: template kaynağı değişince sekmeler sayfada aynı sırada kalmalı.

    Streamlit sekme bileşenini sayfadaki sırasıyla tanır; üstüne bir panel eklenirse bileşen
    yeniden kurulur ve kullanıcı ilk sekmeye atılır.
    """
    at = new_app()
    reference = main_layout(at)
    assert reference[-1] == "tab_container"
    for source in ("Görüntüden bölge seç", "Template dosyası yükle", "Hazır template"):
        sidebar_radio(at, "Template kaynağı").set_value(source)
        at.run()
        assert_clean(at)
        assert main_layout(at) == reference, source
    # Hata durumunda da (bozuk dosya) sekmelerin yeri aynı kalır
    upload_image(at, b"bozuk", "bozuk.png")
    assert any("okunamadı" in e for e in error_messages(at))
    assert main_layout(at) == reference


def test_algorithm_formulas_are_split_into_lines(app: AppTest) -> None:
    """Sorun 2: ΣT'I' ve ΣI'² açılımları ayrı satırlarda (tek satırda sağdan taşıyordu)."""
    formulas = [latex.value.strip("$\n") for latex in app.latex]
    assert r"\sum I'^2=\sum I^2-\frac{(\sum I)^2}{n}" in formulas
    assert r"\sum T'I'=\sum TI-\bar{T}\sum I" in formulas
    assert not any(r"\qquad \sum I'^2" in f for f in formulas)


def test_interface_texts_describe_opencv_dft_correctly(app: AppTest) -> None:
    """Sorun 3: OpenCV CPU'da ΣT·I'yı her zaman DFT ile hesaplar; 'büyük template'lerde' ifadesi yanlıştı."""
    app.button(key="run_methods").click()
    app.run()
    app.button(key="run_speed").click()
    app.run()
    text = " ".join(markdowns(app) + markdowns(app, sidebar=True))
    assert "büyük template'lerde bunu DFT" not in text
    assert "her zaman blok blok DFT" in text
    assert "kendi yazdığımız FFT" in text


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
