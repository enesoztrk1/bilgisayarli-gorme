"""Template Matching — canlı web demosu (Streamlit).

Çalıştırma:  run_demo.bat   veya   .venv\\Scripts\\streamlit run app.py

Sekmeler:
  1. Canlı karşılaştırma  — OpenCV ve bizim implementasyon yan yana + fark analizi
  2. Çoklu eşleşme        — eşik + NMS ile birden fazla nesne
  3. Altı yöntem          — tüm yöntemler tek tıkla: doğruluk, fark, süre
  4. Dayanıklılık         — gürültü, parlaklık, bulanıklık, ölçek, dönme
  5. Algoritma            — formüller, kayan pencere, integral görüntü

Görünüm katmanı: ui/theme.py (tasarım belirteçleri, CSS) ve ui/components.py (HTML bileşenleri).
Tasarım kararları: docs/TASARIM.md
"""

from __future__ import annotations

import hashlib
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import streamlit as st

from src import opencv_matcher, our_matcher
from src.compare import difference_map, score_difference
from src.postprocess import Match, box_iou
from src.robustness import SUCCESS_IOU, Degradation, run_trial
from src.utils import (
    METHOD_DESCRIPTIONS,
    METHODS,
    TemplateMatchingError,
    convert_mode,
    decode_image_bytes,
    disable_power_throttling,
    list_sample_images,
    load_image,
    resize_max_side,
    validate_inputs,
)
from src.visualize import (
    FFT_HEX,
    NAIVE_HEX,
    OPENCV_COLOR,
    OPENCV_HEX,
    OURS_COLOR,
    OURS_HEX,
    difference_heatmap,
    draw_matches,
    score_heatmap,
    side_by_side,
)
from ui import components as ui
from ui.components import BarRow, Column, Html, Metric
from ui.cropper import CROP_STROKE, box_from_component_value, crop_default_coords
from ui.theme import COLORS, build_css, colormap_stops

try:  # Fare ile bölge seçimi; paket yoksa kaydırıcılara düşülür.
    from PIL import Image
    from streamlit_cropper import st_cropper

    CROPPER_AVAILABLE = True
except Exception:
    CROPPER_AVAILABLE = False

ROOT = Path(__file__).resolve().parent
SAMPLES_DIR = ROOT / "data" / "samples"
TEMPLATES_DIR = SAMPLES_DIR / "templates"
FAVICON = ROOT / "static" / "favicon.png"
NAIVE_BUDGET_S = 5.0  # naif sürüm bu süreyi aşacaksa uyar ve küçült
GOOD_BGR, BAD_BGR = (12, 163, 12), (59, 59, 208)  # durum renkleri (yeşil / kırmızı), BGR
GOOD_HEX, BAD_HEX = "#0ca30c", "#d03b3b"
VIRIDIS = colormap_stops(cv2.COLORMAP_VIRIDIS)
INFERNO = colormap_stops(cv2.COLORMAP_INFERNO)
VARIANT_FUNCTIONS = {
    "optimized": "NumPy · doğrudan toplam",
    "fft": "NumPy · kendi FFT'miz",
    "naive": "Python döngüleri",
}

st.set_page_config(
    page_title="Template Matching",
    page_icon=str(FAVICON) if FAVICON.is_file() else None,
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Hesaplama (önbellekli)
# ---------------------------------------------------------------------------


@st.cache_resource
def _init_process() -> bool:
    """Bir kez: Windows güç kısmasını kapat (canlı demoda sabit hız için)."""
    return disable_power_throttling()


def _measure(fn: Callable[..., Any], *args: Any) -> tuple[Any, float]:
    """Fonksiyonu çalıştırıp süresini ölçer. Hızlıysa (<0.2 s) 4 tekrar daha yapıp medyan alır."""
    start = time.perf_counter()
    result = fn(*args)
    first = time.perf_counter() - start
    if first >= 0.2:
        return result, first
    durations = []
    for _ in range(4):
        start = time.perf_counter()
        fn(*args)
        durations.append(time.perf_counter() - start)
    return result, statistics.median(durations)


@st.cache_data(show_spinner=False, max_entries=96)
def run_opencv(image: np.ndarray, template: np.ndarray, method: str) -> tuple[np.ndarray, float]:
    return _measure(opencv_matcher.match_template, image, template, method)


@st.cache_data(show_spinner=False, max_entries=96)
def run_ours(image: np.ndarray, template: np.ndarray, method: str, variant: str) -> tuple[np.ndarray, float]:
    return _measure(our_matcher.match_template, image, template, method, variant)


@st.cache_data(show_spinner=False, max_entries=32)
def load_sample(path: str, modified: float) -> np.ndarray:
    return load_image(path, "color")


@st.cache_data(show_spinner=False, max_entries=16)
def decode_upload(data: bytes) -> np.ndarray:
    return decode_image_bytes(data, "color")


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------


@dataclass
class Context:
    """Seçili görüntü + template; tüm sekmeler bunu kullanır."""

    image: np.ndarray
    template: np.ndarray
    mode: str
    name: str
    key: str  # görüntü + template + mod kimliği (önbellek/oturum anahtarı)
    template_origin: tuple[int, int] | None  # template görüntüden kesildiyse sol üst köşesi

    @property
    def template_size(self) -> tuple[int, int]:
        return self.template.shape[1], self.template.shape[0]


def fmt_score(value: float) -> str:
    return f"{value:.4g}" if abs(value) >= 1e4 else f"{value:.4f}"


def fmt_time(seconds: float) -> str:
    return f"{seconds * 1000:.1f} ms" if seconds < 1 else f"{seconds:.2f} s"


def time_metric(label: str, seconds: float) -> Metric:
    value, unit = fmt_time(seconds).split(" ")
    return Metric(label, value, unit)


def fmt_size(width: int, height: int) -> str:
    return f"{width} × {height} px"


def short_hash(arr: np.ndarray) -> str:
    return hashlib.md5(arr.tobytes() + str(arr.shape).encode()).hexdigest()[:10]


def to_rgb(image: np.ndarray) -> np.ndarray:
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def show_error(exc: Exception) -> None:
    """Kullanıcıya traceback yerine anlaşılır mesaj göster."""
    if isinstance(exc, TemplateMatchingError):
        ui.show(ui.note(str(exc), "error", title="Girdi kullanılamıyor"))
    else:
        ui.show(ui.note(f"{type(exc).__name__}: {exc}", "error", title="Beklenmeyen bir hata oluştu"))


def score_colorbar() -> None:
    ui.show(ui.colorbar(VIRIDIS, "düşük benzerlik", "yüksek benzerlik"))


def method_select(key: str, label: str = "Yöntem") -> str:
    return st.selectbox(label, METHODS, index=5, key=key)


def shrink_for_naive(image: np.ndarray, template: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Naif sürüm süre bütçesine sığana kadar görüntü ve template'i birlikte küçültür."""
    factor = 1.0
    while factor > 0.05:
        factor *= 0.9
        new_t = (max(3, round(template.shape[1] * factor)), max(3, round(template.shape[0] * factor)))
        new_i = (max(new_t[0], round(image.shape[1] * factor)), max(new_t[1], round(image.shape[0] * factor)))
        est = our_matcher.estimate_naive_seconds(
            (new_i[1], new_i[0], *image.shape[2:]), (new_t[1], new_t[0], *template.shape[2:])
        )
        if est <= NAIVE_BUDGET_S * 0.6:
            break
    small_image = cv2.resize(image, new_i, interpolation=cv2.INTER_AREA)
    small_template = cv2.resize(template, new_t, interpolation=cv2.INTER_AREA)
    return small_image, small_template, factor


# ---------------------------------------------------------------------------
# Kenar çubuğu: görüntü ve template seçimi
# ---------------------------------------------------------------------------


def select_template_region(image: np.ndarray, color_image: np.ndarray, key: str) -> tuple[np.ndarray, tuple[int, int]]:
    """Görüntü üzerinde bölge seçerek template oluşturur (fare veya kaydırıcı)."""
    h, w = image.shape[:2]
    tools = ["Fare ile seç", "Kaydırıcılarla seç"] if CROPPER_AVAILABLE else ["Kaydırıcılarla seç"]
    tool = st.radio("Seçim aracı", tools, horizontal=True, key=f"tool_{key}")

    if tool == "Fare ile seç":
        left_col, right_col = st.columns([3, 1], gap="large")
        with left_col:
            rgb = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
            # Bileşen her yeniden çalıştırmada kutuyu buradaki koordinatlara çeker; bu yüzden son seçilen
            # kutu gönderilir (önce bileşenin bu turdaki değeri, yoksa önceki turda saklanan kutu).
            box_key = f"crop_box_{key}"
            last_box = box_from_component_value(st.session_state.get(f"crop_{key}"), w, h)
            default = crop_default_coords(last_box or st.session_state.get(box_key), w, h)
            box = st_cropper(
                Image.fromarray(rgb),
                realtime_update=True,
                box_color=OURS_HEX,
                return_type="box",
                default_coords=default,
                key=f"crop_{key}",
                stroke_width=CROP_STROKE,
            )
        if not box:  # bileşen henüz değer döndürmediyse varsayılan kutu
            box = {
                "left": default[0],
                "top": default[2],
                "width": default[1] - default[0],
                "height": default[3] - default[2],
            }
        bw = min(w, max(3, int(box["width"])))
        bh = min(h, max(3, int(box["height"])))
        x = max(0, min(int(box["left"]), w - bw))
        y = max(0, min(int(box["top"]), h - bh))
        st.session_state[box_key] = (x, y, bw, bh)
    else:
        left_col, right_col = st.columns([3, 1], gap="large")
        with right_col:
            bw = st.slider("Genişlik", 3, w, min(60, w), key=f"sw_{key}")
            bh = st.slider("Yükseklik", 3, h, min(60, h), key=f"sh_{key}")
            x = st.slider("x (sol)", 0, w - bw, min(w // 2, w - bw), key=f"sx_{key}")
            y = st.slider("y (üst)", 0, h - bh, min(h // 2, h - bh), key=f"sy_{key}")
        with left_col:
            preview = color_image.copy()
            cv2.rectangle(preview, (x, y), (x + bw - 1, y + bh - 1), OURS_COLOR, 2, cv2.LINE_AA)
            st.image(preview, channels="BGR", width="stretch")
            ui.show(ui.figure_caption("Canlı önizleme — turuncu kutu template olarak kullanılır"))

    template = image[y : y + bh, x : x + bw].copy()
    with right_col:
        st.image(to_rgb(template), width="stretch")
        ui.show(ui.image_meta([("Template", fmt_size(bw, bh)), ("Konum", f"({x}, {y})")]))
    return template, (x, y)


def resize_like_image(tpl: np.ndarray, scale: float) -> np.ndarray:
    """Template'i görüntüyle aynı oranda küçült ki boyutlar tutarlı kalsın."""
    if scale >= 1:
        return tpl
    size = (max(1, round(tpl.shape[1] * scale)), max(1, round(tpl.shape[0] * scale)))
    return cv2.resize(tpl, size, interpolation=cv2.INTER_AREA)


def build_context(region_slot: Any) -> Context | None:
    """Kenar çubuğundaki seçimlerden çalışma bağlamını oluşturur.

    `region_slot`: sekmelerin üstünde her zaman var olan kap. Bölge seçme paneli buraya çizilir;
    böylece sekmelerin sayfadaki yeri değişmez ve kullanıcı hangi sekmedeyse orada kalır.
    """
    with st.sidebar:
        ui.show(ui.sidebar_section("Girdi görüntüsü", first=True))
        samples = list_sample_images(SAMPLES_DIR)
        source = st.radio("Kaynak", ["Örnek görüntü", "Kendi görüntüm"], label_visibility="collapsed")
        if source == "Örnek görüntü":
            if not samples:
                ui.show(ui.note("data/samples klasöründe görüntü yok. Önce generate_samples.py çalıştırın.", "error"))
                return None
            sample = st.selectbox("Örnek", samples, format_func=lambda p: p.stem)
            raw = load_sample(str(sample), sample.stat().st_mtime)
            name = sample.name
        else:
            upload = st.file_uploader("Görüntü dosyası", type=["png", "jpg", "jpeg", "bmp", "webp", "tif", "tiff"])
            if upload is None:
                ui.show(ui.help_text("PNG, JPG, BMP, WEBP veya TIFF dosyası seçin."))
                return None
            raw = decode_upload(upload.getvalue())
            name = upload.name

        mode = st.radio(
            "Renk modu", ["gray", "color"], horizontal=True, format_func=lambda m: "Gri" if m == "gray" else "Renkli"
        )
        max_side = st.select_slider(
            "En uzun kenar",
            [320, 480, 640, 800, 1024],
            value=640,
            format_func=lambda v: f"{v} px",
            help="Büyük görüntüler bu boyuta küçültülür; arayüz akıcı kalır.",
        )
        color_image, scale = resize_max_side(raw, max_side)
        image = convert_mode(color_image, mode)
        st.image(to_rgb(image), width="stretch")
        meta = [("Dosya", name), ("Boyut", fmt_size(image.shape[1], image.shape[0]))]
        if scale < 1:
            meta.append(("Özgün", f"{fmt_size(raw.shape[1], raw.shape[0])} (ölçeklendi)"))
        ui.show(ui.image_meta(meta))

        ui.show(ui.sidebar_section("Template"))
        has_ready = (TEMPLATES_DIR / name).is_file() and source == "Örnek görüntü"
        options = (["Hazır template"] if has_ready else []) + ["Görüntüden bölge seç", "Template dosyası yükle"]
        template_source = st.radio("Template kaynağı", options, label_visibility="collapsed")

    template_origin = None
    if template_source == "Hazır template":
        tpl = load_sample(str(TEMPLATES_DIR / name), (TEMPLATES_DIR / name).stat().st_mtime)
        template = convert_mode(resize_like_image(tpl, scale), mode)
    elif template_source == "Template dosyası yükle":
        with st.sidebar:
            tpl_upload = st.file_uploader("Template dosyası", type=["png", "jpg", "jpeg", "bmp", "webp"])
            if tpl_upload is None:
                ui.show(ui.help_text("Görüntüden küçük bir template dosyası seçin."))
                return None
        template = convert_mode(resize_like_image(decode_upload(tpl_upload.getvalue()), scale), mode)
    else:
        with region_slot, st.expander("Template bölgesi", expanded=True):
            template, template_origin = select_template_region(image, color_image, f"{name}_{max_side}")

    with st.sidebar:
        thumb, _ = st.columns([1, 1.4])
        thumb.image(to_rgb(template), width="stretch")
        ui.show(ui.image_meta([("Boyut", fmt_size(template.shape[1], template.shape[0]))]))

    validate_inputs(image, template)
    key = f"{short_hash(image)}_{short_hash(template)}"
    return Context(image, template, mode, name, key, template_origin)


# ---------------------------------------------------------------------------
# Sekme 1 — Canlı karşılaştırma
# ---------------------------------------------------------------------------


def result_panel(
    title: str,
    function: str,
    color_hex: str,
    color_bgr: tuple[int, int, int],
    image: np.ndarray,
    score_map: np.ndarray,
    method: str,
    best: Match,
    seconds: float,
) -> None:
    """Karşılaştırma paneli. OpenCV ve bizim panel birebir aynı yapıdadır; yalnızca renk değişir."""
    ui.show(ui.panel_header(title, function, color_hex))
    st.image(draw_matches(image, [best], color_bgr), channels="BGR", width="stretch")
    ui.show(
        ui.metric_row(
            [
                Metric("En iyi skor", fmt_score(best.score)),
                Metric("Konum (x, y)", f"{best.x}, {best.y}"),
                time_metric("Süre", seconds),
            ]
        )
    )
    st.image(score_heatmap(score_map, method, best), channels="BGR", width="stretch")
    score_colorbar()
    ui.show(ui.figure_caption("Skor haritası — halka en iyi konumu gösterir"))


def render_live_tab(ctx: Context) -> None:
    c1, c2 = st.columns([1, 1.25], gap="large")
    with c1:
        method = method_select("live_method")
        ui.show(ui.help_text(METHOD_DESCRIPTIONS[method]))
    variant = c2.radio(
        "Bizim sürüm",
        list(our_matcher.VARIANTS),
        horizontal=True,
        key="live_variant",
        format_func=lambda v: our_matcher.VARIANT_LABELS[v],
        help="Doğrudan toplam: ΣT·I vektörize toplam. Kendi FFT'miz: ΣT·I, OpenCV'nin de kullandığı korelasyon "
        "teoremiyle, kendi yazdığımız FFT üzerinden. Naif: formül iç içe döngülerle.",
    )

    image, template = ctx.image, ctx.template
    if variant == "naive":
        estimate = our_matcher.estimate_naive_seconds(image.shape, template.shape)
        if estimate > NAIVE_BUDGET_S:
            ui.show(
                ui.note(
                    f"Naif sürüm bu boyutta yaklaşık {estimate:.0f} saniye sürer. Demonun donmaması için "
                    "görüntü ve template birlikte küçültülebilir.",
                    "warn",
                )
            )
            if st.toggle("Otomatik küçült", value=True, key="live_shrink"):
                image, template, factor = shrink_for_naive(image, template)
                ui.show(
                    ui.note(
                        f"İki taraf da aynı küçültülmüş girdiyle çalıştı: görüntü {fmt_size(*image.shape[1::-1])}, "
                        f"template {fmt_size(*template.shape[1::-1])} (ölçek {factor:.2f})."
                    )
                )
            else:
                ui.show(ui.note("Naif sürüm çalıştırılmadı. Otomatik küçültmeyi açın veya başka bir sürüm seçin."))
                return

    size = (template.shape[1], template.shape[0])
    with st.spinner("Hesaplanıyor…"):
        cv_map, cv_time = run_opencv(image, template, method)
        our_map, our_time = run_ours(image, template, method, variant)
    cv_best = opencv_matcher.find_best_match(cv_map, method, size)
    our_best = our_matcher.find_best_match(our_map, method, size)

    left, right = st.columns(2, gap="large")
    with left:
        result_panel(
            "OpenCV",
            "cv2.matchTemplate · cv2.minMaxLoc",
            OPENCV_HEX,
            OPENCV_COLOR,
            image,
            cv_map,
            method,
            cv_best,
            cv_time,
        )
    with right:
        result_panel(
            "Bizim implementasyon",
            VARIANT_FUNCTIONS[variant],
            OURS_HEX,
            OURS_COLOR,
            image,
            our_map,
            method,
            our_best,
            our_time,
        )

    diff = score_difference(cv_map, our_map)
    same = (cv_best.x, cv_best.y) == (our_best.x, our_best.y)
    ui.show(ui.section_header("Fark analizi", "İki skor haritasının piksel piksel karşılaştırması", rule=True))
    d1, d2 = st.columns([1, 1.3], gap="large")
    with d1:
        st.image(difference_heatmap(difference_map(cv_map, our_map)), channels="BGR", width="stretch")
        ui.show(ui.colorbar(INFERNO, "0", f"{diff.max_abs:.2e}"))
        ui.show(ui.figure_caption("|R_OpenCV − R_bizim| — siyah: fark yok; ölçek en büyük farka göre"))
    with d2:
        ui.show(
            ui.summary_line(
                "En iyi konum",
                ui.chip("En iyi konumlar aynı", "good") if same else ui.chip("En iyi konumlar farklı", "bad"),
            )
        )
        ratio = our_time / cv_time if cv_time > 0 else float("inf")
        ui.show(
            ui.metric_row(
                [
                    Metric("Maks. mutlak fark", f"{diff.max_abs:.3e}"),
                    Metric("Ort. mutlak fark", f"{diff.mean_abs:.3e}"),
                    Metric("Göreli hata", f"{diff.relative:.2e}"),
                    Metric("Kutu IoU", f"{box_iou(cv_best.box, our_best.box):.3f}"),
                    Metric("Skor haritası", f"{cv_map.shape[1]} × {cv_map.shape[0]}", "px"),
                    Metric("Süre oranı (bizim / OpenCV)", f"{ratio:.0f}", "×"),
                ],
                columns=2,
            )
        )
        ui.show(
            ui.note(
                "Farkın sıfır olmamasının sebebi: OpenCV skorları float32, biz float64 hesaplıyoruz; toplama sırası "
                "da farklı (OpenCV CPU'da ΣT·I'yı blok blok DFT ile alır). Farklar float32 yuvarlama seviyesindedir "
                "ve en iyi konumu değiştirmez."
            )
        )


# ---------------------------------------------------------------------------
# Sekme 2 — Çoklu eşleşme
# ---------------------------------------------------------------------------


def render_multi_tab(ctx: Context) -> None:
    ui.show(
        ui.help_text(
            "Skor haritası eşiklenir, eşiği geçen adaylar Non-Maximum Suppression ile tekilleştirilir. Önerilen "
            "girdiler: 2_coklu_sahne (eşik 0.80) veya gerçek fotoğraf 5_gercek_paralar (eşik 0.60), hazır template ile."
        )
    )
    c1, c2, c3 = st.columns([1.4, 1, 1], gap="large")
    with c1:
        method = method_select("multi_method")
    threshold = c2.slider(
        "Benzerlik eşiği",
        0.30,
        1.00,
        0.80,
        0.01,
        key="multi_threshold",
        help="1 = mükemmel eşleşme. Normalize olmayan yöntemlerde skorlar önce [0, 1] aralığına ölçeklenir.",
    )
    iou = c3.slider(
        "NMS IoU eşiği",
        0.05,
        0.90,
        0.30,
        0.05,
        key="multi_iou",
        help="Bu orandan fazla örtüşen kutular aynı nesne sayılır.",
    )

    with st.spinner("Hesaplanıyor…"):
        cv_map, _ = run_opencv(ctx.image, ctx.template, method)
        our_map, _ = run_ours(ctx.image, ctx.template, method, "optimized")
    cv_matches = opencv_matcher.find_all_matches(cv_map, method, ctx.template_size, threshold, iou)
    our_matches = our_matcher.find_all_matches(our_map, method, ctx.template_size, threshold, iou)

    def panel(title: str, function: str, color_hex: str, color_bgr: tuple[int, int, int], matches: list) -> None:
        ui.show(ui.panel_header(title, function, color_hex))
        top = max((m.score for m in matches), default=None)
        ui.show(
            ui.metric_row(
                [
                    Metric("Bulunan nesne", str(len(matches))),
                    Metric("En yüksek benzerlik", "—" if top is None else f"{top:.4f}"),
                ]
            )
        )
        st.image(draw_matches(ctx.image, matches, color_bgr, show_index=True), channels="BGR", width="stretch")

    left, right = st.columns(2, gap="large")
    with left:
        panel("OpenCV", "eşik + cv2.dnn.NMSBoxes", OPENCV_HEX, OPENCV_COLOR, cv_matches)
    with right:
        panel("Bizim implementasyon", "eşik + kendi NMS'imiz", OURS_HEX, OURS_COLOR, our_matches)

    paired = sum(any(box_iou(o.box, c.box) > 0.5 for c in cv_matches) for o in our_matches)
    if paired == len(our_matches) == len(cv_matches):
        status = ui.chip(f"İki taraf aynı {len(our_matches)} nesneyi buldu", "good")
        ui.show(ui.summary_line("Karşılaştırma", status))
    else:
        status = ui.chip(f"Eşleşen tespit: {paired} (OpenCV {len(cv_matches)}, bizim {len(our_matches)})", "bad")
        ui.show(ui.summary_line("Karşılaştırma", status))
        ui.show(ui.help_text("Eşik sınırındaki adaylar float32/float64 farkıyla değişebilir."))
    if our_matches:
        with st.expander(f"Tespit listesi — bizim implementasyon ({len(our_matches)})"):
            ui.show(
                ui.data_table(
                    "detections",
                    [
                        Column("#", "#", "num"),
                        Column("x", "x", "num"),
                        Column("y", "y", "num"),
                        Column("benzerlik", "Benzerlik", "num"),
                    ],
                    [{"#": i, "x": m.x, "y": m.y, "benzerlik": f"{m.score:.4f}"} for i, m in enumerate(our_matches, 1)],
                )
            )


# ---------------------------------------------------------------------------
# Sekme 3 — 6 yöntem karşılaştırması
# ---------------------------------------------------------------------------

METHOD_COLUMNS = [
    Column("Yöntem", "Yöntem", "code"),
    Column("OpenCV konum", "OpenCV", "num", sep=True),
    Column("Bizim konum", "Bizim", "num"),
    Column("Konum aynı", "Eşleşme"),
    Column("Doğru yer", "Doğru yer"),
    Column("Max |fark|", "Maks. |fark|", "num", sep=True),
    Column("Göreli hata", "Göreli", "num"),
    Column("FFT göreli hata", "Göreli (FFT)", "num"),
    Column("OpenCV süre", "OpenCV", "num", sep=True),
    Column("Doğrudan süre", "Doğrudan", "num"),
    Column("FFT süre", "FFT", "num"),
]
METHOD_GROUPS = [("", 1), ("Konum (x, y)", 4), ("Fark (OpenCV'ye göre)", 3), ("Süre", 3)]


def render_methods_tab(ctx: Context, presentation: bool) -> None:
    head, action = st.columns([3, 1], vertical_alignment="bottom")
    head.markdown(
        ui.help_text(
            "Seçili görüntü ve template için altı yöntemin tamamı OpenCV, bizim doğrudan toplam ve bizim FFT "
            "sürümüyle çalıştırılır."
        ),
        unsafe_allow_html=True,
    )
    state_key = f"methods_{ctx.key}"
    if action.button("6 yöntemi çalıştır", type="primary", key="run_methods", width="stretch"):
        rows, grids = [], []
        progress = st.progress(0.0, text="Hesaplanıyor…")
        for i, method in enumerate(METHODS):
            cv_map, cv_time = run_opencv(ctx.image, ctx.template, method)
            our_map, our_time = run_ours(ctx.image, ctx.template, method, "optimized")
            fft_map, fft_time = run_ours(ctx.image, ctx.template, method, "fft")
            cv_best = opencv_matcher.find_best_match(cv_map, method, ctx.template_size)
            our_best = our_matcher.find_best_match(our_map, method, ctx.template_size)
            diff = score_difference(cv_map, our_map)
            correct = None
            if ctx.template_origin is not None:
                correct = box_iou(our_best.box, (*ctx.template_origin, *ctx.template_size)) >= 0.5
            same = (cv_best.x, cv_best.y) == (our_best.x, our_best.y)
            rows.append(
                {
                    "Yöntem": method,
                    "OpenCV konum": f"{cv_best.x}, {cv_best.y}",
                    "Bizim konum": f"{our_best.x}, {our_best.y}",
                    "Konum aynı": Html(ui.chip("aynı", "good") if same else ui.chip("farklı", "bad")),
                    "Doğru yer": "—"
                    if correct is None
                    else Html(ui.chip("doğru", "good") if correct else ui.chip("yanlış", "bad")),
                    "Max |fark|": f"{diff.max_abs:.2e}",
                    "Göreli hata": f"{diff.relative:.1e}",
                    "FFT göreli hata": f"{score_difference(cv_map, fft_map).relative:.1e}",
                    "OpenCV süre": fmt_time(cv_time),
                    "Doğrudan süre": fmt_time(our_time),
                    "FFT süre": fmt_time(fft_time),
                }
            )
            grids.append(
                (
                    method,
                    side_by_side([score_heatmap(cv_map, method, cv_best), score_heatmap(our_map, method, our_best)]),
                )
            )
            progress.progress((i + 1) / len(METHODS), text=f"{method} tamamlandı")
        progress.empty()
        st.session_state[state_key] = (rows, grids)

    if state_key not in st.session_state:
        ui.show(
            ui.empty_state(
                "Henüz çalıştırılmadı", "“6 yöntemi çalıştır” butonuna basın; sonuçlar bu girdi için saklanır."
            )
        )
        return
    rows, grids = st.session_state[state_key]
    if ctx.template_origin is None:  # doğru konum bilinmiyor → sütun boş kalacağı için gösterilmez
        columns = [c for c in METHOD_COLUMNS if c.key != "Doğru yer"]
        groups = [(title, span - 1 if title.startswith("Konum") else span) for title, span in METHOD_GROUPS]
    else:
        columns, groups = METHOD_COLUMNS, METHOD_GROUPS
    ui.show(ui.data_table("methods", columns, rows, groups))
    notes = [
        "TM_CCORR parlak bölgelere yanlı olduğu için template'in gerçek yerini kaçırabilir; "
        "bu yöntemin bilinen zayıflığıdır."
    ]
    if ctx.template_origin is None:
        notes.insert(0, "“Doğru yer” sütunu yalnızca template görüntüden bölge seçilerek oluşturulduğunda gösterilir.")
    ui.show(ui.help_text(" ".join(notes)))

    ui.show(ui.section_header("Skor haritaları", "Her yöntemde parlak bölge yüksek benzerlik demektir", rule=True))
    per_row = 2 if presentation else 3
    for start in range(0, len(grids), per_row):
        cols = st.columns(per_row, gap="medium")
        for col, (method, grid) in zip(cols, grids[start : start + per_row]):
            with col:
                ui.show(ui.figure_title(method))
                st.image(grid, channels="BGR", width="stretch")
                ui.show(ui.pair_caption([("OpenCV", OPENCV_HEX), ("Bizim", OURS_HEX)]))
    score_colorbar()

    render_speed_section(ctx)


def render_speed_section(ctx: Context) -> None:
    """Aynı girdide 4 implementasyonun süresi: naif, doğrudan toplam, kendi FFT'miz, OpenCV."""
    ui.show(
        ui.section_header(
            "Hız karşılaştırması", "Aynı girdide naif, doğrudan toplam, kendi FFT'miz ve OpenCV", rule=True
        )
    )
    c1, c2, _ = st.columns([1.4, 1, 1.6], vertical_alignment="bottom", gap="large")
    with c1:
        method = method_select("speed_method")
    state_key = f"speed_{ctx.key}_{method}"
    if c2.button("Süreleri ölç", key="run_speed", width="stretch"):
        with st.spinner("Ölçülüyor…"):
            _, cv_time = run_opencv(ctx.image, ctx.template, method)
            _, direct_time = run_ours(ctx.image, ctx.template, method, "optimized")
            _, fft_time = run_ours(ctx.image, ctx.template, method, "fft")
            estimate = our_matcher.estimate_naive_seconds(ctx.image.shape, ctx.template.shape)
            naive_time = run_ours(ctx.image, ctx.template, method, "naive")[1] if estimate <= NAIVE_BUDGET_S else None
            rows = []
            for name, color, seconds in (
                ("OpenCV", OPENCV_HEX, cv_time),
                ("Bizim — doğrudan toplam", OURS_HEX, direct_time),
                ("Bizim — kendi FFT'miz", FFT_HEX, fft_time),
                ("Bizim — naif", NAIVE_HEX, naive_time),
            ):
                rows.append(
                    BarRow(
                        name,
                        color,
                        seconds,
                        fmt_time(seconds) if seconds is not None else f"çalıştırılmadı (tahmini {estimate:.0f} s)",
                        f"{seconds / cv_time:.0f}× yavaş" if seconds is not None and name != "OpenCV" else "—",
                    )
                )
        st.session_state[state_key] = rows
    if state_key not in st.session_state:
        ui.show(ui.empty_state("Henüz ölçülmedi", "Bir yöntem seçip “Süreleri ölç” butonuna basın."))
        return
    ui.show(ui.bar_table("speed", st.session_state[state_key]))
    ui.show(
        ui.help_text(
            "Doğrudan toplamın süresi template boyutuyla büyür (O(N·n)); FFT'nin süresi neredeyse yalnızca görüntü "
            "boyutuna bağlıdır (O(N log N)). Bu yüzden büyük template'lerde FFT öne geçer. OpenCV ise ΣT·I'yı "
            "CPU'da template boyutundan bağımsız olarak her zaman blok blok DFT ile hesaplar. Naif sürüm, "
            "demoyu dondurmaması için tahmini süresi "
            f"{NAIVE_BUDGET_S:.0f} s'yi aşınca çalıştırılmaz."
        )
    )


# ---------------------------------------------------------------------------
# Sekme 4 — Dayanıklılık
# ---------------------------------------------------------------------------


def draw_truth_box(canvas: np.ndarray, box: tuple[int, int, int, int]) -> None:
    """Gerçek konumu kesikli çizgiyle çizer (koyu alt çizgi + beyaz üst çizgi: her zeminde görünür)."""
    x, y, w, h = box
    for color, thickness in (((29, 24, 22), 3), ((255, 255, 255), 1)):
        for px in range(x, x + w, 8):
            cv2.line(canvas, (px, y), (min(px + 4, x + w), y), color, thickness)
            cv2.line(canvas, (px, y + h), (min(px + 4, x + w), y + h), color, thickness)
        for py in range(y, y + h, 8):
            cv2.line(canvas, (x, py), (x, min(py + 4, y + h)), color, thickness)
            cv2.line(canvas, (x + w, py), (x + w, min(py + 4, y + h)), color, thickness)


def render_robustness_tab(ctx: Context) -> None:
    ui.show(
        ui.help_text(
            "Template sabit kalır, görüntü bozulur. Template matching piksel piksel karşılaştırma yaptığı için "
            "özellikle ölçek ve dönme değişimine karşı dayanıksızdır."
        )
    )

    # Gerçek konum: template görüntüden kesildiyse o konum, değilse bozulmamış görüntüdeki en iyi eşleşme.
    if ctx.template_origin is not None:
        truth = ctx.template_origin
    else:
        base_map, _ = run_opencv(ctx.image, ctx.template, "TM_CCOEFF_NORMED")
        best = opencv_matcher.find_best_match(base_map, "TM_CCOEFF_NORMED", ctx.template_size)
        truth = (best.x, best.y)

    with st.form("robust_form", border=False):
        c1, c2, c3, c4, c5 = st.columns(5, gap="medium")
        noise = c1.slider("Gürültü (σ)", 0.0, 80.0, 0.0, 5.0)
        brightness = c2.slider("Parlaklık", -100, 100, 0, 10)
        blur = c3.slider("Bulanıklık (σ)", 0.0, 8.0, 0.0, 0.5)
        scale = c4.slider("Ölçek", 0.5, 1.5, 1.0, 0.05)
        angle = c5.slider("Dönme (°)", -45, 45, 0, 5)
        submitted = st.form_submit_button("Uygula ve 6 yöntemi çalıştır", type="primary")

    state_key = f"robust_{ctx.key}"
    if submitted:
        degradation = Degradation(noise=noise, brightness=brightness, blur=blur, scale=scale, angle=angle)
        with st.spinner("6 yöntem çalışıyor…"):
            degraded, truth_box, results = run_trial(ctx.image, ctx.template, truth, degradation)
        st.session_state[state_key] = (degraded, truth_box, results, degradation.label())

    if state_key not in st.session_state:
        ui.show(
            ui.empty_state(
                "Henüz çalıştırılmadı",
                "Kaydırıcıları ayarlayıp butona basın. Hepsi varsayılandayken referans sonuç elde edilir.",
            )
        )
        return

    degraded, truth_box, results, label = st.session_state[state_key]
    successes = sum(iou >= SUCCESS_IOU for _, _, iou in results)
    ui.show(ui.section_header("Sonuç", f"Uygulanan bozulma: {label}", rule=True))
    ui.show(
        ui.summary_line(
            f"Başarılı yöntem sayısı: {successes} / 6",
            ui.chip(f"Ölçüt: IoU ≥ {SUCCESS_IOU}"),
            legend=[
                ("Başarılı tespit", f"background:{GOOD_HEX}"),
                ("Başarısız tespit", f"background:{BAD_HEX}"),
                ("Gerçek konum", f"background:#ffffff;border:1px dashed {COLORS['text']}"),
            ],
        )
    )
    cols = st.columns(3, gap="medium")
    for i, (method, best, iou) in enumerate(results):
        ok = iou >= SUCCESS_IOU
        canvas = draw_matches(degraded, [best], GOOD_BGR if ok else BAD_BGR)
        draw_truth_box(canvas, truth_box)
        with cols[i % 3]:
            ui.show(ui.figure_title(method, ui.chip(f"IoU {iou:.2f}", "good" if ok else "bad")))
            st.image(canvas, channels="BGR", width="stretch")


# ---------------------------------------------------------------------------
# Sekme 5 — Algoritma nasıl çalışır
# ---------------------------------------------------------------------------

GRID_LINE_BGR = (214, 220, 221)  # COLORS["border"]


def grid_image(
    values: np.ndarray,
    cell: int = 46,
    highlight: tuple[int, int, int, int] | None = None,
    color: tuple[int, int, int] = OURS_COLOR,
) -> np.ndarray:
    """Küçük bir sayı matrisini hücreleri ve değerleri görünen bir resim olarak çizer."""
    rows, cols = values.shape
    canvas = np.full((rows * cell, cols * cell, 3), 255, np.uint8)
    finite = values[np.isfinite(values)]
    top = float(finite.max()) if finite.size and finite.max() > 0 else 1.0
    for r in range(rows):
        for c in range(cols):
            corner1, corner2 = (c * cell, r * cell), ((c + 1) * cell - 1, (r + 1) * cell - 1)
            if np.isfinite(values[r, c]):  # NaN = henüz hesaplanmadı → boş hücre
                shade = int(245 - 175 * values[r, c] / top)  # açık gri → koyu gri
                cv2.rectangle(canvas, corner1, corner2, (shade, shade, shade), -1)
                text = str(int(values[r, c]))
                ink = (255, 255, 255) if shade < 150 else (29, 24, 22)
                scale = 0.6 if len(text) < 3 else 0.5
                cv2.putText(
                    canvas,
                    text,
                    (c * cell + cell // 2 - int(6.5 * scale / 0.6) * len(text), r * cell + cell // 2 + 7),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    scale,
                    ink,
                    1,
                    cv2.LINE_AA,
                )
            cv2.rectangle(canvas, corner1, corner2, GRID_LINE_BGR, 1)
    if highlight is not None:
        x, y, w, h = highlight
        cv2.rectangle(canvas, (x * cell, y * cell), ((x + w) * cell - 1, (y + h) * cell - 1), color, 4)
    return canvas


def formula_group(title: str, note: str) -> None:
    ui.show(f"<p class='tm-formula-group'>{ui.esc(title)} <span>— {ui.esc(note)}</span></p>")


def render_algorithm_tab() -> None:
    ui.show(
        "<p class='tm-step'>Template görüntü üzerinde piksel piksel kaydırılır; her konumda template ile altındaki "
        "pencere bir benzerlik ya da fark ölçüsüyle karşılaştırılır. Sonuç, her konum için bir skor içeren "
        "<strong>(H − h + 1) × (W − w + 1)</strong> boyutlu skor haritasıdır.</p>"
    )
    f1, f2 = st.columns(2, gap="large")
    with f1:
        formula_group("Fark tabanlı", "en iyi = minimum")
        st.latex(r"R_{SQDIFF}(x,y)=\sum_{x',y'}\big(T(x',y')-I(x+x',y+y')\big)^2")
        st.latex(r"R_{SQDIFF\_NORMED}=\frac{\sum (T-I)^2}{\sqrt{\sum T^2\cdot\sum I^2}}")
        formula_group("Korelasyon", "en iyi = maksimum")
        st.latex(r"R_{CCORR}=\sum T\cdot I")
        st.latex(r"R_{CCORR\_NORMED}=\frac{\sum T\cdot I}{\sqrt{\sum T^2\cdot\sum I^2}}")
    with f2:
        formula_group("Korelasyon katsayısı", "ortalaması çıkarılmış, en iyi = maksimum")
        st.latex(r"T'=T-\bar{T}, \qquad I'=I-\bar{I}_{pencere}")
        st.latex(r"R_{CCOEFF}=\sum T'\cdot I'")
        st.latex(r"R_{CCOEFF\_NORMED}=\frac{\sum T'\cdot I'}{\sqrt{\sum T'^2\cdot\sum I'^2}}")
        formula_group("Hızlı sürümlerdeki açılımlar", "doğrudan toplam ve FFT; aynı sonuç, daha az işlem")
        st.latex(r"\sum (T-I)^2=\sum I^2-2\sum TI+\sum T^2")
        st.latex(r"\sum T'I'=\sum TI-\bar{T}\sum I")
        st.latex(r"\sum I'^2=\sum I^2-\frac{(\sum I)^2}{n}")

    ui.show(ui.section_header("Kayan pencere", "Kaydırıcıyla pencereyi adım adım ilerletin", rule=True))
    demo_image = np.array([[(3 * r + 5 * c + (r * c) % 7) % 10 for c in range(9)] for r in range(7)], dtype=np.float64)
    demo_template = demo_image[2:5, 4:7].copy()
    method = "TM_SQDIFF"
    full_map = our_matcher.match_template_naive(demo_image, demo_template, method)
    out_h, out_w = full_map.shape
    step = st.slider("Adım (pencere sırası)", 0, out_h * out_w - 1, 0, key="algo_step")
    y, x = divmod(step, out_w)
    window = demo_image[y : y + 3, x : x + 3]
    s1, s2, s3 = st.columns([2.2, 1, 1.6], gap="large")
    with s1:
        st.image(grid_image(demo_image, highlight=(x, y, 3, 3)), channels="BGR", width="stretch")
        ui.show(ui.figure_caption(f"Görüntü 9 × 7 — pencere konumu (x = {x}, y = {y})"))
    with s2:
        st.image(grid_image(demo_template, color=OPENCV_COLOR), channels="BGR", width="stretch")
        ui.show(ui.figure_caption("Template 3 × 3"))
    with s3:
        terms = " + ".join(f"({int(t)}−{int(i)})²" for t, i in zip(demo_template.ravel()[:3], window.ravel()[:3]))
        ui.show(
            f"<p class='tm-step'><code>TM_SQDIFF</code> bu pencerede:<br>{ui.esc(terms)} + … = "
            f"<strong>{full_map[y, x]:.0f}</strong></p>"
        )
        partial = np.full(full_map.shape, np.nan)
        partial.ravel()[: step + 1] = full_map.ravel()[: step + 1]
        st.image(grid_image(partial, cell=48, highlight=(x, y, 1, 1)), channels="BGR", width="stretch")
        ui.show(ui.figure_caption("Skor haritası 7 × 5 — adım adım doluyor"))
        ui.show(ui.help_text("Template (4, 2) konumundan kesildiği için orada skor 0 olur: en iyi eşleşme (minimum)."))

    ui.show(
        ui.section_header("Integral görüntü", "Pencere toplamı, pencere boyutundan bağımsız olarak O(1)", rule=True)
    )
    small = np.array(
        [[2, 1, 3, 0, 1], [1, 4, 1, 2, 2], [3, 0, 2, 5, 1], [1, 2, 1, 1, 3], [0, 3, 2, 1, 4]], dtype=np.float64
    )
    ii = our_matcher.integral_image(small)
    wy, wx, wh, ww = 1, 1, 3, 3
    a, b, c, d = ii[wy, wx], ii[wy, wx + ww], ii[wy + wh, wx], ii[wy + wh, wx + ww]
    i1, i2, i3 = st.columns([1, 1.2, 1.4], gap="large")
    with i1:
        st.image(grid_image(small, highlight=(wx, wy, ww, wh)), channels="BGR", width="stretch")
        ui.show(ui.figure_caption("Görüntü 5 × 5"))
    with i2:
        st.image(grid_image(ii, cell=40), channels="BGR", width="stretch")
        ui.show(ui.figure_caption("Integral görüntü 6 × 6 (başta sıfır satır ve sütun)"))
    with i3:
        ui.show(
            "<p class='tm-step'>Her hücre, sol üstündeki tüm piksellerin toplamıdır. Herhangi bir dikdörtgenin "
            "toplamı yalnızca <strong>dört köşe</strong> ile bulunur:</p>"
        )
        st.latex(r"S = ii_{D} - ii_{B} - ii_{C} + ii_{A}")
        ui.show(
            f"<p class='tm-step'>Vurgulanan 3 × 3 pencere: <strong>{d:.0f} − {b:.0f} − {c:.0f} + {a:.0f} = "
            f"{d - b - c + a:.0f}</strong> (doğrudan toplam: {small[wy : wy + wh, wx : wx + ww].sum():.0f}).</p>"
        )
        ui.show(
            ui.help_text(
                "Pencere ne kadar büyük olursa olsun maliyet sabittir. Böylece ΣI ve ΣI² terimleri tüm pencereler "
                "için tek geçişte hesaplanır. ΣT·I'yı OpenCV CPU'da her zaman blok blok DFT ile hesaplar; biz "
                "ΣT·I'yı hem doğrudan toplamla hem de kendi yazdığımız FFT ile hesaplıyoruz. Sonuç matematiksel "
                "olarak aynıdır."
            )
        )


# ---------------------------------------------------------------------------
# Ana akış
# ---------------------------------------------------------------------------


def main() -> None:
    _init_process()
    presentation = bool(st.session_state.get("presentation_mode", False))
    ui.show(ui.style_tag(build_css(presentation)))
    ui.show(
        ui.page_header(
            "Bilgisayarlı Görmenin Temelleri · Ders projesi",
            "Template Matching",
            "OpenCV ile sıfırdan yazdığımız implementasyonun karşılaştırmalı ölçümü",
            [("OpenCV", OPENCV_HEX), ("Bizim implementasyon", OURS_HEX)],
        )
    )

    # Sekmelerin üstündeki düzen her durumda aynı kalmalı: Streamlit sekmeleri sayfadaki sıralarıyla
    # tanır; üstlerine öğe eklenip çıkarsa sekme bileşeni yeniden kurulur ve ilk sekmeye dönülür.
    # Bölge seçme paneli ve hata mesajları bu sabit kabın içine çizilir.
    region_slot = st.container()
    try:
        ctx = build_context(region_slot)
    except Exception as exc:
        with region_slot:
            show_error(exc)
        ctx = None

    with st.sidebar:
        ui.show(ui.sidebar_section("Görünüm"))
        st.toggle(
            "Sunum modu",
            key="presentation_mode",
            help="Projeksiyon için: yazılar ve görseller bir kademe büyür, yardımcı metinler gizlenir.",
        )

    tabs = st.tabs(["Canlı karşılaştırma", "Çoklu eşleşme", "Altı yöntem", "Dayanıklılık", "Algoritma"])
    renderers: list[Callable[[Context], None]] = [
        render_live_tab,
        render_multi_tab,
        lambda c: render_methods_tab(c, presentation),
        render_robustness_tab,
    ]
    for tab, render in zip(tabs[:4], renderers):
        with tab:
            if ctx is None:
                ui.show(ui.empty_state("Girdi bekleniyor", "Kenar çubuğundan geçerli bir görüntü ve template seçin."))
                continue
            try:
                render(ctx)
            except Exception as exc:
                show_error(exc)
    with tabs[4]:
        try:
            render_algorithm_tab()
        except Exception as exc:
            show_error(exc)


main()
