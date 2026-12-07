"""Template Matching — canlı web demosu (Streamlit).

Çalıştırma:  run_demo.bat   veya   .venv\\Scripts\\streamlit run app.py

Sekmeler:
  1. Canlı Karşılaştırma  — OpenCV ve bizim implementasyon yan yana + fark paneli
  2. Çoklu Eşleşme        — eşik + NMS ile birden fazla nesne
  3. 6 Yöntem             — tüm yöntemler tek tıkla: doğruluk, fark, süre
  4. Dayanıklılık         — gürültü, parlaklık, bulanıklık, ölçek, dönme
  5. Algoritma            — formüller, kayan pencere, integral görüntü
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
import pandas as pd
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
    OPENCV_COLOR,
    OPENCV_HEX,
    OURS_COLOR,
    OURS_HEX,
    difference_heatmap,
    draw_matches,
    score_heatmap,
    side_by_side,
)

try:  # Fare ile bölge seçimi; paket yoksa kaydırıcılara düşülür.
    from PIL import Image
    from streamlit_cropper import st_cropper

    CROPPER_AVAILABLE = True
except Exception:
    CROPPER_AVAILABLE = False

ROOT = Path(__file__).resolve().parent
SAMPLES_DIR = ROOT / "data" / "samples"
TEMPLATES_DIR = SAMPLES_DIR / "templates"
NAIVE_BUDGET_S = 5.0  # naif sürüm bu süreyi aşacaksa uyar ve küçült
GOOD_HEX, BAD_HEX = "#0ca30c", "#d03b3b"
GOOD_BGR, BAD_BGR = (12, 163, 12), (59, 59, 208)

st.set_page_config(page_title="Template Matching Demo", layout="wide", initial_sidebar_state="expanded")

st.markdown(
    """
    <style>
      html { font-size: 17px; }
      .block-container { padding-top: 2.2rem; padding-bottom: 2rem; max-width: 1500px; }
      h1 { font-size: 2.0rem !important; margin-bottom: 0 !important; }
      .subtitle { color: #52514e; font-size: 1.05rem; margin: 0.2rem 0 1rem 0; }
      .side-title { font-weight: 700; font-size: 1.15rem; padding: 0.35rem 0.75rem;
                     border-left: 6px solid; background: #f1f0ec; border-radius: 4px; margin-bottom: 0.6rem; }
      .badge-ok   { display:inline-block; padding: 0.25rem 0.7rem; border-radius: 999px;
                     background: #e3f4e3; color: #006300; font-weight: 700; }
      .badge-bad  { display:inline-block; padding: 0.25rem 0.7rem; border-radius: 999px;
                     background: #fbe5e5; color: #a32222; font-weight: 700; }
      [data-testid="stMetricValue"] { font-size: 1.45rem; }
      [data-testid="stMetricLabel"] p { font-size: 0.92rem; color: #52514e; }
      .stTabs [data-baseweb="tab"] p { font-size: 1.05rem; font-weight: 600; }
      .legend-dot { display:inline-block; width: 0.8rem; height: 0.8rem; border-radius: 3px;
                     margin: 0 0.35rem -0.05rem 0.9rem; }
    </style>
    """,
    unsafe_allow_html=True,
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


def short_hash(arr: np.ndarray) -> str:
    return hashlib.md5(arr.tobytes() + str(arr.shape).encode()).hexdigest()[:10]


def side_title(text: str, color_hex: str) -> None:
    st.markdown(f"<div class='side-title' style='border-color:{color_hex}'>{text}</div>", unsafe_allow_html=True)


def badge(ok: bool, ok_text: str, bad_text: str) -> str:
    return f"<span class='badge-ok'>✓ {ok_text}</span>" if ok else f"<span class='badge-bad'>✗ {bad_text}</span>"


def show_error(exc: Exception) -> None:
    """Kullanıcıya traceback yerine anlaşılır mesaj göster."""
    if isinstance(exc, TemplateMatchingError):
        st.error(str(exc))
    else:
        st.error(f"Beklenmeyen bir hata oluştu: {type(exc).__name__}: {exc}")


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
        left_col, right_col = st.columns([3, 1])
        with left_col:
            rgb = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
            default = (w // 2 - w // 10, w // 2 + w // 10, h // 2 - h // 10, h // 2 + h // 10)
            box = st_cropper(
                Image.fromarray(rgb),
                realtime_update=True,
                box_color=OURS_HEX,
                return_type="box",
                default_coords=default,
                key=f"crop_{key}",
                stroke_width=2,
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
    else:
        left_col, right_col = st.columns([3, 1])
        with right_col:
            bw = st.slider("Genişlik", 3, w, min(60, w), key=f"sw_{key}")
            bh = st.slider("Yükseklik", 3, h, min(60, h), key=f"sh_{key}")
            x = st.slider("x (sol)", 0, w - bw, min(w // 2, w - bw), key=f"sx_{key}")
            y = st.slider("y (üst)", 0, h - bh, min(h // 2, h - bh), key=f"sy_{key}")
        with left_col:
            preview = color_image.copy()
            cv2.rectangle(preview, (x, y), (x + bw - 1, y + bh - 1), OURS_COLOR, 2, cv2.LINE_AA)
            st.image(preview, channels="BGR", width="stretch", caption="Canlı önizleme")

    template = image[y : y + bh, x : x + bw].copy()
    with right_col:
        st.image(
            template if template.ndim == 2 else cv2.cvtColor(template, cv2.COLOR_BGR2RGB),
            caption=f"Template {bw}×{bh} — konum ({x}, {y})",
            width="stretch",
        )
    return template, (x, y)


def build_context() -> Context | None:
    """Kenar çubuğundaki seçimlerden çalışma bağlamını oluşturur."""
    with st.sidebar:
        st.header("Görüntü")
        samples = list_sample_images(SAMPLES_DIR)
        source = st.radio("Kaynak", ["Örnek görüntü", "Kendi görüntüm"], horizontal=True)
        if source == "Örnek görüntü":
            if not samples:
                st.error("data/samples klasöründe görüntü yok. Önce `generate_samples.py` çalıştırın.")
                return None
            sample = st.selectbox("Örnek seç", samples, format_func=lambda p: p.stem)
            raw = load_sample(str(sample), sample.stat().st_mtime)
            name = sample.name
        else:
            upload = st.file_uploader("Görüntü yükle", type=["png", "jpg", "jpeg", "bmp", "webp", "tif", "tiff"])
            if upload is None:
                st.info("Bir görüntü yükleyin.")
                return None
            raw = decode_upload(upload.getvalue())
            name = upload.name

        mode = st.radio(
            "Renk modu", ["gray", "color"], horizontal=True, format_func=lambda m: "Gri" if m == "gray" else "Renkli"
        )
        max_side = st.select_slider(
            "En uzun kenar (piksel)",
            [320, 480, 640, 800, 1024],
            value=640,
            help="Büyük görüntüler bu boyuta küçültülür; arayüz akıcı kalır.",
        )
        color_image, scale = resize_max_side(raw, max_side)
        image = convert_mode(color_image, mode)
        if scale < 1:
            st.caption(
                f"Görüntü {raw.shape[1]}×{raw.shape[0]} → {color_image.shape[1]}×{color_image.shape[0]} "
                "olarak ölçeklendi."
            )

        st.header("Template")
        has_ready = (TEMPLATES_DIR / name).is_file() and source == "Örnek görüntü"
        options = (["Hazır template"] if has_ready else []) + ["Görüntüden bölge seç", "Template dosyası yükle"]
        template_source = st.radio("Template kaynağı", options)

    template_origin = None
    if template_source == "Hazır template":
        tpl = load_sample(str(TEMPLATES_DIR / name), (TEMPLATES_DIR / name).stat().st_mtime)
        if scale < 1:
            tpl = cv2.resize(
                tpl,
                (max(1, round(tpl.shape[1] * scale)), max(1, round(tpl.shape[0] * scale))),
                interpolation=cv2.INTER_AREA,
            )
        template = convert_mode(tpl, mode)
    elif template_source == "Template dosyası yükle":
        with st.sidebar:
            tpl_upload = st.file_uploader("Template yükle", type=["png", "jpg", "jpeg", "bmp", "webp"])
        if tpl_upload is None:
            st.info("Kenar çubuğundan bir template dosyası yükleyin.")
            return None
        tpl = decode_upload(tpl_upload.getvalue())
        if scale < 1:  # görüntüyle aynı oranda küçült ki boyutlar tutarlı kalsın
            tpl = cv2.resize(
                tpl,
                (max(1, round(tpl.shape[1] * scale)), max(1, round(tpl.shape[0] * scale))),
                interpolation=cv2.INTER_AREA,
            )
        template = convert_mode(tpl, mode)
    else:
        with st.expander("Template bölgesini seç", expanded=True):
            template, template_origin = select_template_region(image, color_image, f"{name}_{max_side}")

    with st.sidebar:
        st.image(
            template if template.ndim == 2 else cv2.cvtColor(template, cv2.COLOR_BGR2RGB),
            caption=f"Aktif template ({template.shape[1]}×{template.shape[0]})",
            width=160,
        )

    validate_inputs(image, template)
    key = f"{short_hash(image)}_{short_hash(template)}"
    return Context(image, template, mode, name, key, template_origin)


# ---------------------------------------------------------------------------
# Sekme 1 — Canlı karşılaştırma
# ---------------------------------------------------------------------------


def result_panel(
    title: str,
    color_hex: str,
    color_bgr: tuple[int, int, int],
    image: np.ndarray,
    score_map: np.ndarray,
    method: str,
    best: Match,
    seconds: float,
) -> None:
    side_title(title, color_hex)
    st.image(draw_matches(image, [best], color_bgr), channels="BGR", width="stretch")
    c1, c2, c3 = st.columns(3)
    c1.metric("En iyi skor", fmt_score(best.score))
    c2.metric("Konum (x, y)", f"({best.x}, {best.y})")
    c3.metric("Süre", fmt_time(seconds))
    st.image(
        score_heatmap(score_map, method, best),
        channels="BGR",
        width="stretch",
        caption="Skor haritası — parlak = iyi eşleşme, kırmızı halka = en iyi konum",
    )


def render_live_tab(ctx: Context) -> None:
    method = st.selectbox(
        "Yöntem", METHODS, index=5, key="live_method", format_func=lambda m: f"{m} — {METHOD_DESCRIPTIONS[m]}"
    )
    c2, c3 = st.columns([3, 1])
    variant = c2.radio(
        "Bizim sürüm",
        list(our_matcher.VARIANTS),
        horizontal=True,
        key="live_variant",
        format_func=lambda v: our_matcher.VARIANT_LABELS[v],
        help="Doğrudan toplam: ΣT·I vektörize toplam. Kendi FFT'miz: OpenCV'nin yöntemi "
        "(korelasyon teoremi). Naif: formül iç içe döngülerle.",
    )

    image, template = ctx.image, ctx.template
    if variant == "naive":
        estimate = our_matcher.estimate_naive_seconds(image.shape, template.shape)
        if estimate > NAIVE_BUDGET_S:
            st.warning(
                f"Naif sürüm bu boyutta yaklaşık **{estimate:.0f} saniye** sürer. "
                "Demonun donmaması için görüntü ve template birlikte küçültülebilir."
            )
            if c3.toggle("Otomatik küçült", value=True, key="live_shrink"):
                image, template, factor = shrink_for_naive(image, template)
                st.info(
                    f"İki taraf da aynı küçültülmüş girdiyle çalıştı: görüntü {image.shape[1]}×{image.shape[0]}, "
                    f"template {template.shape[1]}×{template.shape[0]} (ölçek {factor:.2f})."
                )
            else:
                st.info("Naif sürüm çalıştırılmadı. 'Otomatik küçült'ü açın veya başka bir sürüm seçin.")
                return

    size = (template.shape[1], template.shape[0])
    with st.spinner("Hesaplanıyor..."):
        cv_map, cv_time = run_opencv(image, template, method)
        our_map, our_time = run_ours(image, template, method, variant)
    cv_best = opencv_matcher.find_best_match(cv_map, method, size)
    our_best = our_matcher.find_best_match(our_map, method, size)

    left, right = st.columns(2, gap="large")
    with left:
        result_panel(
            "OpenCV — cv2.matchTemplate + cv2.minMaxLoc",
            OPENCV_HEX,
            OPENCV_COLOR,
            image,
            cv_map,
            method,
            cv_best,
            cv_time,
        )
    with right:
        label = our_matcher.VARIANT_LABELS[variant].lower()
        result_panel(
            f"Bizim implementasyon ({label})", OURS_HEX, OURS_COLOR, image, our_map, method, our_best, our_time
        )

    st.divider()
    st.subheader("Fark analizi")
    diff = score_difference(cv_map, our_map)
    same = (cv_best.x, cv_best.y) == (our_best.x, our_best.y)
    d1, d2 = st.columns([1, 1.4], gap="large")
    with d1:
        st.image(
            difference_heatmap(difference_map(cv_map, our_map)),
            channels="BGR",
            width="stretch",
            caption="|R_OpenCV − R_bizim| (siyah = fark yok; renkler en büyük farka göre ölçeklidir)",
        )
    with d2:
        st.markdown(badge(same, "En iyi konumlar aynı", "En iyi konumlar farklı"), unsafe_allow_html=True)
        st.write("")
        m1, m2 = st.columns(2)
        m1.metric("Maksimum mutlak fark", f"{diff.max_abs:.3e}")
        m2.metric("Ortalama mutlak fark", f"{diff.mean_abs:.3e}")
        m3, m4 = st.columns(2)
        m3.metric("Göreli hata", f"{diff.relative:.2e}")
        m4.metric("Kutu IoU", f"{box_iou(cv_best.box, our_best.box):.3f}")
        m5, m6 = st.columns(2)
        m5.metric("Skor haritası boyutu", f"{cv_map.shape[1]}×{cv_map.shape[0]}")
        ratio = our_time / cv_time if cv_time > 0 else float("inf")
        m6.metric("Süre oranı (bizim / OpenCV)", f"{ratio:.0f}×")
        st.caption(
            "Farkın sıfır olmamasının sebebi: OpenCV skorları **float32**, biz **float64** hesaplıyoruz; "
            "toplama sırası da farklı (OpenCV CPU'da ΣT·I'yı her zaman blok blok DFT ile alıyor). "
            "Farklar float32 yuvarlama seviyesindedir ve en iyi konumu değiştirmez."
        )


# ---------------------------------------------------------------------------
# Sekme 2 — Çoklu eşleşme
# ---------------------------------------------------------------------------


def render_multi_tab(ctx: Context) -> None:
    st.caption(
        "Skor haritası eşiklenir, eşiği geçen adaylar Non-Maximum Suppression ile tekilleştirilir. "
        "Önerilen: **2_coklu_sahne** (eşik 0.80) veya gerçek fotoğraf **5_gercek_paralar** (eşik 0.60), "
        "hazır template ile."
    )
    c1, c2, c3 = st.columns([2, 1, 1])
    method = c1.selectbox(
        "Yöntem", METHODS, index=5, key="multi_method", format_func=lambda m: f"{m} — {METHOD_DESCRIPTIONS[m]}"
    )
    threshold = c2.slider(
        "Benzerlik eşiği",
        0.30,
        1.00,
        0.80,
        0.01,
        key="multi_threshold",
        help="1 = mükemmel eşleşme. Normalize olmayan yöntemlerde skorlar önce [0, 1]'e ölçeklenir.",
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

    with st.spinner("Hesaplanıyor..."):
        cv_map, _ = run_opencv(ctx.image, ctx.template, method)
        our_map, _ = run_ours(ctx.image, ctx.template, method, "optimized")
    cv_matches = opencv_matcher.find_all_matches(cv_map, method, ctx.template_size, threshold, iou)
    our_matches = our_matcher.find_all_matches(our_map, method, ctx.template_size, threshold, iou)

    left, right = st.columns(2, gap="large")
    with left:
        side_title("OpenCV — eşik + cv2.dnn.NMSBoxes", OPENCV_HEX)
        st.metric("Bulunan nesne", len(cv_matches))
        st.image(draw_matches(ctx.image, cv_matches, OPENCV_COLOR, show_index=True), channels="BGR", width="stretch")
    with right:
        side_title("Bizim — eşik + kendi NMS'imiz", OURS_HEX)
        st.metric("Bulunan nesne", len(our_matches))
        st.image(draw_matches(ctx.image, our_matches, OURS_COLOR, show_index=True), channels="BGR", width="stretch")

    paired = sum(any(box_iou(o.box, c.box) > 0.5 for c in cv_matches) for o in our_matches)
    st.markdown(
        badge(
            paired == len(our_matches) == len(cv_matches),
            f"İki taraf aynı {len(our_matches)} nesneyi buldu",
            f"Eşleşen tespit: {paired} (OpenCV {len(cv_matches)}, bizim {len(our_matches)}) — "
            "eşik sınırındaki adaylar float32/float64 farkıyla değişebilir",
        ),
        unsafe_allow_html=True,
    )
    if our_matches:
        with st.expander("Tespit listesi (bizim)"):
            st.dataframe(
                pd.DataFrame(
                    [{"#": i, "x": m.x, "y": m.y, "benzerlik": round(m.score, 4)} for i, m in enumerate(our_matches, 1)]
                ),
                hide_index=True,
            )


# ---------------------------------------------------------------------------
# Sekme 3 — 6 yöntem karşılaştırması
# ---------------------------------------------------------------------------


def render_methods_tab(ctx: Context) -> None:
    st.caption(
        "Seçili görüntü ve template için 6 yöntemin tamamı hem OpenCV hem bizim optimize "
        "implementasyonumuzla çalıştırılır."
    )
    state_key = f"methods_{ctx.key}"
    if st.button("6 yöntemi çalıştır", type="primary", key="run_methods"):
        rows, grids = [], []
        progress = st.progress(0.0, text="Hesaplanıyor...")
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
            rows.append(
                {
                    "Yöntem": method,
                    "OpenCV konum": f"({cv_best.x}, {cv_best.y})",
                    "Bizim konum": f"({our_best.x}, {our_best.y})",
                    "Konum aynı": "✓" if (cv_best.x, cv_best.y) == (our_best.x, our_best.y) else "✗",
                    "Doğru yer": "—" if correct is None else ("✓" if correct else "✗"),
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
        st.info("Butona basın; sonuçlar bu görüntü/template için saklanır.")
        return
    rows, grids = st.session_state[state_key]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if ctx.template_origin is None:
        st.caption("'Doğru yer' sütunu yalnızca template görüntüden bölge seçilerek oluşturulduğunda doldurulur.")
    st.caption(
        "Not: TM_CCORR parlak bölgelere yanlı olduğu için template'in gerçek yerini kaçırabilir; "
        "bu bir hata değil, yöntemin bilinen zayıflığıdır."
    )
    for start in (0, 3):
        cols = st.columns(3)
        for col, (method, grid) in zip(cols, grids[start : start + 3]):
            with col:
                st.markdown(f"**{method}**")
                st.image(grid, channels="BGR", width="stretch", caption="Sol: OpenCV · Sağ: Bizim")

    render_speed_section(ctx)


def render_speed_section(ctx: Context) -> None:
    """Aynı girdide 4 implementasyonun süresi: naif, doğrudan toplam, kendi FFT'miz, OpenCV."""
    st.divider()
    st.subheader("Hız karşılaştırması: naif · doğrudan toplam · kendi FFT'miz · OpenCV")
    method = st.selectbox("Yöntem", METHODS, index=5, key="speed_method")
    state_key = f"speed_{ctx.key}_{method}"
    if st.button("4 implementasyonun süresini ölç", key="run_speed"):
        with st.spinner("Ölçülüyor..."):
            rows = []
            _, cv_time = run_opencv(ctx.image, ctx.template, method)
            _, direct_time = run_ours(ctx.image, ctx.template, method, "optimized")
            _, fft_time = run_ours(ctx.image, ctx.template, method, "fft")
            estimate = our_matcher.estimate_naive_seconds(ctx.image.shape, ctx.template.shape)
            naive_time = run_ours(ctx.image, ctx.template, method, "naive")[1] if estimate <= NAIVE_BUDGET_S else None
            for name, seconds in (
                ("OpenCV", cv_time),
                ("Bizim — doğrudan toplam", direct_time),
                ("Bizim — kendi FFT'miz", fft_time),
                ("Bizim — naif", naive_time),
            ):
                rows.append(
                    {
                        "İmplementasyon": name,
                        "Süre": fmt_time(seconds)
                        if seconds is not None
                        else f"çalıştırılmadı (tahmini {estimate:.0f} s)",
                        "OpenCV'ye göre": f"{seconds / cv_time:.0f}× yavaş"
                        if seconds is not None and name != "OpenCV"
                        else "—",
                    }
                )
        st.session_state[state_key] = rows
    if state_key in st.session_state:
        st.dataframe(pd.DataFrame(st.session_state[state_key]), hide_index=True, width="stretch")
        st.caption(
            "Doğrudan toplamın süresi template boyutuyla büyür (O(N·n)); FFT'nin süresi neredeyse yalnızca "
            "görüntü boyutuna bağlıdır (O(N log N)). Bu yüzden büyük template'lerde FFT öne geçer — OpenCV de "
            "korelasyonu CPU'da DFT ile hesaplar. Naif sürüm büyük girdide demoyu dondurmasın diye "
            f"tahmini süresi {NAIVE_BUDGET_S:.0f} s'yi aşınca çalıştırılmaz."
        )


# ---------------------------------------------------------------------------
# Sekme 4 — Dayanıklılık
# ---------------------------------------------------------------------------


def render_robustness_tab(ctx: Context) -> None:
    st.caption(
        "Template sabit kalır, görüntü bozulur. Template matching piksel piksel karşılaştırma "
        "yaptığı için özellikle **ölçek** ve **dönme** değişimine karşı dayanıksızdır."
    )

    # Gerçek konum: template görüntüden kesildiyse o konum, değilse bozulmamış görüntüdeki en iyi eşleşme.
    if ctx.template_origin is not None:
        truth = ctx.template_origin
    else:
        base_map, _ = run_opencv(ctx.image, ctx.template, "TM_CCOEFF_NORMED")
        best = opencv_matcher.find_best_match(base_map, "TM_CCOEFF_NORMED", ctx.template_size)
        truth = (best.x, best.y)

    with st.form("robust_form"):
        c1, c2, c3, c4, c5 = st.columns(5)
        noise = c1.slider("Gürültü (σ)", 0.0, 80.0, 0.0, 5.0)
        brightness = c2.slider("Parlaklık", -100, 100, 0, 10)
        blur = c3.slider("Bulanıklık (σ)", 0.0, 8.0, 0.0, 0.5)
        scale = c4.slider("Ölçek", 0.5, 1.5, 1.0, 0.05)
        angle = c5.slider("Dönme (°)", -45, 45, 0, 5)
        submitted = st.form_submit_button("Uygula ve 6 yöntemi çalıştır", type="primary")

    state_key = f"robust_{ctx.key}"
    if submitted:
        degradation = Degradation(noise=noise, brightness=brightness, blur=blur, scale=scale, angle=angle)
        with st.spinner("6 yöntem çalışıyor..."):
            degraded, truth_box, results = run_trial(ctx.image, ctx.template, truth, degradation)
        st.session_state[state_key] = (degraded, truth_box, results, degradation.label())

    if state_key not in st.session_state:
        st.info("Kaydırıcıları ayarlayıp butona basın (hepsi varsayılandayken referans sonuç elde edilir).")
        return

    degraded, truth_box, results, label = st.session_state[state_key]
    st.caption(f"Uygulanan bozulma: {label}")
    successes = sum(iou >= SUCCESS_IOU for _, _, iou in results)
    st.markdown(
        f"**Başarılı yöntem sayısı: {successes} / 6** — başarı ölçütü: bulunan kutu ile gerçek konum "
        f"arasındaki IoU ≥ {SUCCESS_IOU} (gerçek konum beyaz kesikli kutuyla gösterilir)."
    )
    cols = st.columns(3)
    for i, (method, best, iou) in enumerate(results):
        ok = iou >= SUCCESS_IOU
        canvas = draw_matches(degraded, [best], GOOD_BGR if ok else BAD_BGR)
        x, y, w, h = truth_box
        for px in range(x, x + w, 8):  # kesikli çizgiyle gerçek konum
            cv2.line(canvas, (px, y), (min(px + 4, x + w), y), (255, 255, 255), 1)
            cv2.line(canvas, (px, y + h), (min(px + 4, x + w), y + h), (255, 255, 255), 1)
        for py in range(y, y + h, 8):
            cv2.line(canvas, (x, py), (x, min(py + 4, y + h)), (255, 255, 255), 1)
            cv2.line(canvas, (x + w, py), (x + w, min(py + 4, y + h)), (255, 255, 255), 1)
        with cols[i % 3]:
            st.markdown(f"**{method}** &nbsp; {badge(ok, f'IoU {iou:.2f}', f'IoU {iou:.2f}')}", unsafe_allow_html=True)
            st.image(canvas, channels="BGR", width="stretch")


# ---------------------------------------------------------------------------
# Sekme 5 — Algoritma nasıl çalışır
# ---------------------------------------------------------------------------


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
                ink = (255, 255, 255) if shade < 150 else (30, 30, 30)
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
            cv2.rectangle(canvas, corner1, corner2, (200, 200, 200), 1)
    if highlight is not None:
        x, y, w, h = highlight
        cv2.rectangle(canvas, (x * cell, y * cell), ((x + w) * cell - 1, (y + h) * cell - 1), color, 4)
    return canvas


def render_algorithm_tab() -> None:
    st.markdown(
        "**Fikir:** Template görüntü üzerinde piksel piksel kaydırılır; her konumda template ile "
        "altındaki pencere bir benzerlik/fark ölçüsüyle karşılaştırılır. Sonuç, her konum için bir skor "
        "içeren **(H − h + 1) × (W − w + 1)** boyutlu skor haritasıdır."
    )
    f1, f2 = st.columns(2)
    with f1:
        st.markdown("**Fark tabanlı** — en iyi = minimum")
        st.latex(r"R_{SQDIFF}(x,y)=\sum_{x',y'}\big(T(x',y')-I(x+x',y+y')\big)^2")
        st.latex(r"R_{SQDIFF\_NORMED}=\frac{\sum (T-I)^2}{\sqrt{\sum T^2\cdot\sum I^2}}")
        st.markdown("**Korelasyon** — en iyi = maksimum")
        st.latex(r"R_{CCORR}=\sum T\cdot I")
        st.latex(r"R_{CCORR\_NORMED}=\frac{\sum T\cdot I}{\sqrt{\sum T^2\cdot\sum I^2}}")
    with f2:
        st.markdown("**Korelasyon katsayısı** (ortalaması çıkarılmış) — en iyi = maksimum")
        st.latex(r"T'=T-\bar{T}, \qquad I'=I-\bar{I}_{pencere}")
        st.latex(r"R_{CCOEFF}=\sum T'\cdot I'")
        st.latex(r"R_{CCOEFF\_NORMED}=\frac{\sum T'\cdot I'}{\sqrt{\sum T'^2\cdot\sum I'^2}}")
        st.markdown("**Optimize sürümde kullanılan açılımlar**")
        st.latex(r"\sum (T-I)^2=\sum I^2-2\sum TI+\sum T^2")
        st.latex(r"\sum T'I'=\sum TI-\bar{T}\sum I \qquad \sum I'^2=\sum I^2-\frac{(\sum I)^2}{n}")

    st.divider()
    st.subheader("Kayan pencere — adım adım")
    demo_image = np.array([[(3 * r + 5 * c + (r * c) % 7) % 10 for c in range(9)] for r in range(7)], dtype=np.float64)
    demo_template = demo_image[2:5, 4:7].copy()
    method = "TM_SQDIFF"
    full_map = our_matcher.match_template_naive(demo_image, demo_template, method)
    out_h, out_w = full_map.shape
    step = st.slider("Adım (pencere sırası)", 0, out_h * out_w - 1, 0, key="algo_step")
    y, x = divmod(step, out_w)
    window = demo_image[y : y + 3, x : x + 3]
    s1, s2, s3 = st.columns([2.2, 1, 1.6])
    with s1:
        st.image(
            grid_image(demo_image, highlight=(x, y, 3, 3)),
            channels="BGR",
            caption=f"Görüntü 9×7 — pencere konumu (x={x}, y={y})",
            width="stretch",
        )
    with s2:
        st.image(grid_image(demo_template, color=OPENCV_COLOR), channels="BGR", caption="Template 3×3", width="stretch")
    with s3:
        terms = " + ".join(f"({int(t)}−{int(i)})²" for t, i in zip(demo_template.ravel()[:3], window.ravel()[:3]))
        st.markdown(f"**TM_SQDIFF** bu pencerede:\n\n{terms} + … = **{full_map[y, x]:.0f}**")
        partial = np.full(full_map.shape, np.nan)
        partial.ravel()[: step + 1] = full_map.ravel()[: step + 1]
        st.image(
            grid_image(partial, cell=48, highlight=(x, y, 1, 1)),
            channels="BGR",
            width="stretch",
            caption="Skor haritası 7×5 — adım adım doluyor",
        )
        st.caption("Template (4, 2) konumundan kesildiği için orada skor 0 olur — en iyi eşleşme (minimum).")

    st.divider()
    st.subheader("Integral görüntü — pencere toplamı O(1)")
    small = np.array(
        [[2, 1, 3, 0, 1], [1, 4, 1, 2, 2], [3, 0, 2, 5, 1], [1, 2, 1, 1, 3], [0, 3, 2, 1, 4]], dtype=np.float64
    )
    ii = our_matcher.integral_image(small)
    wy, wx, wh, ww = 1, 1, 3, 3
    a, b, c, d = ii[wy, wx], ii[wy, wx + ww], ii[wy + wh, wx], ii[wy + wh, wx + ww]
    i1, i2, i3 = st.columns([1, 1.2, 1.4])
    with i1:
        st.image(grid_image(small, highlight=(wx, wy, ww, wh)), channels="BGR", caption="Görüntü 5×5", width="stretch")
    with i2:
        st.image(
            grid_image(ii, cell=40),
            channels="BGR",
            caption="Integral görüntü 6×6 (başta sıfır satır/sütun)",
            width="stretch",
        )
    with i3:
        st.markdown(
            "Her hücre, sol-üstündeki tüm piksellerin toplamıdır. Herhangi bir dikdörtgenin "
            "toplamı yalnızca **4 köşe** ile bulunur:"
        )
        st.latex(r"S = ii_{D} - ii_{B} - ii_{C} + ii_{A}")
        st.markdown(
            f"Vurgulanan 3×3 pencere: **{d:.0f} − {b:.0f} − {c:.0f} + {a:.0f} = {d - b - c + a:.0f}** "
            f"(doğrudan toplam: {small[wy : wy + wh, wx : wx + ww].sum():.0f})."
        )
        st.markdown(
            "Pencere ne kadar büyük olursa olsun maliyet **sabittir**. Böylece ΣI ve ΣI² terimleri "
            "tüm pencereler için tek geçişte hesaplanır. ΣT·I ise vektörize doğrudan toplamla hesaplanır "
            "(OpenCV büyük template'lerde bunu DFT ile yapar; sonuç matematiksel olarak aynıdır)."
        )


# ---------------------------------------------------------------------------
# Ana akış
# ---------------------------------------------------------------------------


def main() -> None:
    _init_process()
    st.title("Template Matching")
    st.markdown(
        "<div class='subtitle'>OpenCV ile sıfırdan yazdığımız implementasyonun canlı karşılaştırması"
        f"<span class='legend-dot' style='background:{OPENCV_HEX}'></span>OpenCV"
        f"<span class='legend-dot' style='background:{OURS_HEX}'></span>Bizim</div>",
        unsafe_allow_html=True,
    )

    try:
        ctx = build_context()
    except Exception as exc:
        show_error(exc)
        ctx = None

    tabs = st.tabs(["Canlı Karşılaştırma", "Çoklu Eşleşme", "6 Yöntem", "Dayanıklılık", "Algoritma Nasıl Çalışır"])
    renderers = [render_live_tab, render_multi_tab, render_methods_tab, render_robustness_tab]
    for tab, render in zip(tabs[:4], renderers):
        with tab:
            if ctx is None:
                st.info("Önce kenar çubuğundan geçerli bir görüntü ve template seçin.")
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
