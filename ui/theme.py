"""Tasarım belirteçleri ve sayfa CSS'i — arayüzdeki bütün stil buradan gelir.

Belirteçler (renk, tipografi, boşluk, köşe) CSS değişkenlerine çevrilir; bileşenler
(`ui/components.py`) yalnızca bu değişkenleri kullanır. `.streamlit/config.toml`
içindeki tema renkleri buradaki değerlerin kopyasıdır (tests/test_ui.py denetler).

Streamlit'e özgü seçiciler (`data-testid`, `data-baseweb`) Streamlit 1.68 ile
denenmiştir. CSS yüklenemese de uygulama çalışır; hiçbir işlev CSS'e bağlı değildir.
Ayrıntılar ve gerekçeler: docs/TASARIM.md
"""

from __future__ import annotations

import re
from functools import lru_cache

import cv2
import numpy as np

from src.visualize import FFT_HEX, NAIVE_HEX, OPENCV_HEX, OURS_HEX

COLORS: dict[str, str] = {
    "bg": "#f7f7f5",
    "surface": "#ffffff",
    "sidebar": "#efeee9",
    "subtle": "#f1f0ec",
    "border": "#dddcd6",
    "border_strong": "#868991",
    "text": "#16181d",
    "text_2": "#474a52",
    "text_3": "#63666e",
    "opencv": OPENCV_HEX,
    "ours": OURS_HEX,
    "fft": FFT_HEX,
    "naive": NAIVE_HEX,
    "good": "#1d6b2a",
    "good_bg": "#e7f1e6",
    "bad": "#a12a2a",
    "bad_bg": "#f9e9e7",
    "warn": "#7a5200",
    "warn_bg": "#f8efd9",
}

FONT_SANS = "'IBM Plex Sans', 'Segoe UI', system-ui, sans-serif"
FONT_MONO = "'IBM Plex Mono', Consolas, 'Courier New', monospace"

# Taban yazı boyutu (px). Her şey rem cinsinden olduğu için sunum modunda tüm ölçek birlikte büyür.
BASE_FONT_PX = 16
PRESENTATION_FONT_PX = 19

# rem cinsinden tipografi ölçeği (16 px tabanda: 12, 13, 14, 16, 20, 26, 28)
TYPE_SCALE: dict[str, float] = {
    "overline": 0.75,
    "small": 0.8125,
    "label": 0.875,
    "body": 1.0,
    "section": 1.25,
    "metric": 1.625,
    "title": 1.75,
}

SPACE: dict[str, int] = {"1": 4, "2": 8, "3": 12, "4": 16, "5": 24, "6": 32, "7": 48}  # px
RADIUS: dict[str, int] = {"control": 4, "panel": 6}  # px
CONTENT_MAX_WIDTH = 1440  # px
PRESENTATION_MAX_WIDTH = 1760  # px


def css_variables() -> str:
    """Belirteçleri `:root` CSS değişkenlerine çevirir."""
    lines = [f"--tm-{name.replace('_', '-')}: {value};" for name, value in COLORS.items()]
    lines += [f"--tm-fs-{name}: {value}rem;" for name, value in TYPE_SCALE.items()]
    lines += [f"--tm-space-{name}: {value}px;" for name, value in SPACE.items()]
    lines += [f"--tm-radius-{name}: {value}px;" for name, value in RADIUS.items()]
    lines += [f"--tm-font-sans: {FONT_SANS};", f"--tm-font-mono: {FONT_MONO};"]
    return ":root {\n  " + "\n  ".join(lines) + "\n}"


_BASE_CSS = """
/* ---------- Streamlit kromunu gizle: araç çubuğu, menü, Deploy, durum göstergesi, alt bilgi ---------- */
/* Kenar çubuğunu açma oku (stExpandSidebarButton) araç çubuğunun içinde çizilir: araç çubuğu yalnızca
   o ok yokken (kenar çubuğu açıkken) gizlenir; menü, Deploy ve durum göstergesi kendi kurallarıyla gizli. */
[data-testid="stToolbar"]:not(:has([data-testid="stExpandSidebarButton"])),
[data-testid="stMainMenu"], [data-testid="stAppDeployButton"],
[data-testid="stDecoration"], [data-testid="stStatusWidget"], footer { display: none !important; }
[data-testid="stHeader"] { background: transparent; height: 0; min-height: 0; }
[data-testid="stExpandSidebarButton"] { position: fixed; top: var(--tm-space-3); left: var(--tm-space-3); }

/* ---------- Sayfa ---------- */
html { font-size: __BASE__px; }
body, .stApp { background: var(--tm-bg); color: var(--tm-text); font-family: var(--tm-font-sans); }
.block-container, [data-testid="stMainBlockContainer"] {
  max-width: __MAXW__px; padding: var(--tm-space-6) var(--tm-space-6) var(--tm-space-7);
}
@media (max-width: 1360px) {
  .block-container, [data-testid="stMainBlockContainer"] {
    padding-left: var(--tm-space-5); padding-right: var(--tm-space-5);
  }
}
[data-testid="stVerticalBlock"] { gap: var(--tm-space-4); }
/* Streamlit markdown kapsayıcısına -1rem alt boşluk veriyor; bileşenler kendi boşluğunu yönetir */
[data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }
[data-testid="stMarkdownContainer"] > :last-child { margin-bottom: 0; }
h1, h2, h3, h4 { font-family: var(--tm-font-sans); letter-spacing: -0.01em; color: var(--tm-text); }
code, kbd, .tm-mono { font-family: var(--tm-font-mono); }
code { background: var(--tm-subtle); color: var(--tm-text); padding: 0.05em 0.3em; border-radius: 3px;
       font-size: 0.92em; }
strong, b { font-weight: 600; }
:focus-visible { outline: 2px solid var(--tm-text) !important; outline-offset: 2px !important; }
hr { border-color: var(--tm-border) !important; }
.katex { font-size: 1.08em; }
/* Formüller sütun genişliğine göre küçülür (container query): dar sütunda ve sunum modunda kesilmez.
   En uzun formül (R_SQDIFF) yaklaşık 21 em genişliğinde → 4.4cqi ile her zaman sığar. */
[data-testid="stElementContainer"]:has(.katex-display) { container-type: inline-size; }
.katex-display > .katex { font-size: min(1.08em, 4.4cqi); }

/* ---------- Kenar çubuğu ---------- */
[data-testid="stSidebar"] { background: var(--tm-sidebar); border-right: 1px solid var(--tm-border); }
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding-top: var(--tm-space-5); }
[data-testid="stSidebarHeader"] { height: var(--tm-space-6); min-height: 0;
  padding: var(--tm-space-2) var(--tm-space-4); }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: var(--tm-space-3); }
[data-testid="stSidebar"] [data-testid="stImage"] img { border: 1px solid var(--tm-border);
  border-radius: var(--tm-radius-control); background: var(--tm-surface); }

/* ---------- Girdi bileşenleri ---------- */
[data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label {
  font-size: var(--tm-fs-label); font-weight: 500; color: var(--tm-text-2);
}
[data-baseweb="select"] > div, [data-testid="stFileUploaderDropzone"] {
  border-radius: var(--tm-radius-control); border-color: var(--tm-border-strong); background: var(--tm-surface);
}
[data-testid="stFileUploaderDropzone"] { border: 1px dashed var(--tm-border-strong); }
[data-testid="stRadio"] label p, [data-testid="stCheckbox"] label p { font-size: var(--tm-fs-body); }
[data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"] {
  font-family: var(--tm-font-mono); font-size: var(--tm-fs-small); color: var(--tm-text-3);
}
[data-testid="stSliderThumbValue"] { font-family: var(--tm-font-mono); font-size: var(--tm-fs-small);
  color: var(--tm-text); }
[data-testid="stTooltipIcon"] svg { color: var(--tm-text-3); }
/* Seçilmemiş radyo ve kapalı anahtar: 3:1 kontrastlı kenarlık (WCAG 1.4.11) */
[data-testid="stRadioOption"]:not([data-selected="true"]) > div > div:first-child {
  border-color: var(--tm-border-strong) !important; box-shadow: inset 0 0 0 1px var(--tm-border-strong); }
[data-testid="stCheckbox"] label:has(input[role="switch"]:not(:checked)) > div:first-of-type {
  background: var(--tm-border-strong) !important;
  }

/* Butonlar: birincil = koyu mürekkep dolgu, ikincil = kenarlıklı */
.stButton button, .stFormSubmitButton button {
  border-radius: var(--tm-radius-control); font-weight: 500; padding: 0.45rem 1rem; min-height: 2.5rem;
  transition: background-color 120ms ease, border-color 120ms ease;
}
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] {
  background: var(--tm-text); border: 1px solid var(--tm-text); color: #ffffff;
}
[data-testid="stBaseButton-primary"]:hover, [data-testid="stBaseButton-primaryFormSubmit"]:hover {
  background: #2c2f36; border-color: #2c2f36; color: #ffffff;
}
[data-testid="stBaseButton-secondary"] { background: var(--tm-surface); border: 1px solid var(--tm-border-strong);
  color: var(--tm-text); }
[data-testid="stBaseButton-secondary"]:hover { border-color: var(--tm-text); color: var(--tm-text);
  background: var(--tm-surface); }

/* ---------- Sekmeler: alt çizgili aktif sekme, sakin pasif durum ---------- */
[data-testid="stTabs"] [data-baseweb="tab-list"] { gap: var(--tm-space-6); border-bottom: 1px solid var(--tm-border);
  }
[data-testid="stTabs"] [data-baseweb="tab"] { padding: var(--tm-space-3) 0; height: auto; background: transparent; }
[data-testid="stTabs"] [data-baseweb="tab"] p { font-size: var(--tm-fs-body); font-weight: 500;
  color: var(--tm-text-3); }
[data-testid="stTabs"] [data-baseweb="tab"]:hover p { color: var(--tm-text); }
[data-testid="stTabs"] [data-baseweb="tab"][aria-selected="true"] p { color: var(--tm-text); font-weight: 600; }
[data-testid="stTabs"] [data-baseweb="tab-highlight"] { background: var(--tm-text); height: 2px; }
[data-testid="stTabs"] [data-baseweb="tab-border"] { display: none; }
[data-testid="stTabs"] [data-baseweb="tab-panel"] { padding-top: var(--tm-space-5); }

/* ---------- Görseller, açılır bölümler, form ---------- */
[data-testid="stMain"] [data-testid="stImage"] img { border: 1px solid var(--tm-border);
  border-radius: var(--tm-radius-panel); background: var(--tm-surface); }
[data-testid="stImageCaption"], [data-testid="stCaptionContainer"] { color: var(--tm-text-3);
  font-size: var(--tm-fs-small); }
[data-testid="stExpander"] details { border: 1px solid var(--tm-border); border-radius: var(--tm-radius-panel);
  background: var(--tm-surface); }
[data-testid="stExpander"] summary p { font-weight: 500; }
[data-testid="stForm"] { border: 1px solid var(--tm-border); border-radius: var(--tm-radius-panel);
  background: var(--tm-surface); padding: var(--tm-space-4) var(--tm-space-5); }
[data-testid="stProgress"] [role="progressbar"] > div > div > div { background: var(--tm-text); }
[data-testid="stSpinner"] { color: var(--tm-text-2); font-size: var(--tm-fs-label); }

/* ================= Proje bileşenleri (ui/components.py) ================= */
.tm-header { display: flex; align-items: flex-end; justify-content: space-between; gap: var(--tm-space-5);
  padding-bottom: var(--tm-space-4); margin-bottom: var(--tm-space-2); border-bottom: 1px solid var(--tm-border); }
.tm-overline { font-size: var(--tm-fs-overline); line-height: 1rem; font-weight: 600; letter-spacing: 0.06em;
  color: var(--tm-text-3); margin: 0 0 var(--tm-space-1); }
.tm-title { font-size: var(--tm-fs-title); line-height: 1.2; font-weight: 600; margin: 0; letter-spacing: -0.015em; }
.tm-subtitle { font-size: var(--tm-fs-body); color: var(--tm-text-2); margin: var(--tm-space-1) 0 0; }
.tm-legend { display: flex; gap: var(--tm-space-4); flex-shrink: 0; font-size: var(--tm-fs-label);
  color: var(--tm-text-2); }
.tm-legend span, .tm-key { display: inline-flex; align-items: center; gap: var(--tm-space-2); white-space: nowrap; }
.tm-swatch { display: inline-block; width: 10px; height: 10px; border-radius: 2px; flex-shrink: 0; }

.tm-side-section { font-size: var(--tm-fs-overline); font-weight: 600; letter-spacing: 0.06em;
  color: var(--tm-text-3); margin: var(--tm-space-3) 0 calc(-1 * var(--tm-space-1)); padding-top: var(--tm-space-5);
  border-top: 1px solid var(--tm-border); }
.tm-side-section.tm-first { border-top: 0; padding-top: 0; margin-top: 0; }
.tm-meta { display: grid; grid-template-columns: auto 1fr; gap: 2px var(--tm-space-3); font-size: var(--tm-fs-small);
  color: var(--tm-text-3); margin: 0; }
.tm-meta dd { margin: 0; color: var(--tm-text); font-family: var(--tm-font-mono); overflow: hidden;
  text-overflow: ellipsis; white-space: nowrap; }

.tm-section { margin: var(--tm-space-5) 0 0; }
.tm-section-title { font-size: var(--tm-fs-section); line-height: 1.4; font-weight: 600; margin: 0; padding: 0; }
.tm-section p { font-size: var(--tm-fs-label); color: var(--tm-text-3); margin: var(--tm-space-1) 0 0;
  max-width: 72ch; }
.tm-section-rule { border-top: 1px solid var(--tm-border); padding-top: var(--tm-space-5);
  margin-top: var(--tm-space-6); }

.tm-panel-head { display: flex; align-items: baseline; gap: var(--tm-space-3); padding-bottom: var(--tm-space-2);
  border-bottom: 2px solid var(--tm-panel-color, var(--tm-border)); min-width: 0; }
.tm-panel-head .tm-swatch { align-self: center; }
.tm-panel-title { font-size: var(--tm-fs-body); font-weight: 600; margin: 0; padding: 0; white-space: nowrap; }
.tm-panel-head span.tm-fn { font-family: var(--tm-font-mono); font-size: var(--tm-fs-small); color: var(--tm-text-3);
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; min-width: 0; }

.tm-metrics { container-type: inline-size; display: grid;
  grid-template-columns: repeat(var(--tm-cols, 3), minmax(0, 1fr)); gap: 1px;
  background: var(--tm-border); border: 1px solid var(--tm-border); border-radius: var(--tm-radius-panel);
  overflow: hidden; }
.tm-metric { padding: var(--tm-space-3) var(--tm-space-4); min-width: 0; background: var(--tm-surface); }
.tm-metric-label { font-size: var(--tm-fs-small); color: var(--tm-text-3); white-space: nowrap; overflow: hidden;
  text-overflow: ellipsis; }
.tm-metric-value { font-size: min(var(--tm-fs-metric), calc(var(--tm-fit, 16.5cqi) / var(--tm-cols, 3)));
  line-height: 1.25; font-weight: 500; color: var(--tm-text);
  font-variant-numeric: tabular-nums; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  margin-top: 2px; }
.tm-metric-unit { font-size: 0.6em; font-weight: 400; color: var(--tm-text-3); margin-left: 0.2em; }

.tm-caption { font-size: var(--tm-fs-small); color: var(--tm-text-3); margin: calc(-1 * var(--tm-space-2)) 0 0;
  line-height: 1.45; }
.tm-colorbar { display: grid; grid-template-columns: auto 1fr auto; align-items: center; gap: var(--tm-space-2);
  font-size: var(--tm-fs-small); color: var(--tm-text-3); margin-top: calc(-1 * var(--tm-space-2)); }
.tm-colorbar-ramp { height: 8px; border-radius: 2px; border: 1px solid var(--tm-border); }
.tm-colorbar span { font-variant-numeric: tabular-nums; white-space: nowrap; }

.tm-chip { display: inline-flex; align-items: center; gap: 6px; padding: 2px 8px;
  border-radius: var(--tm-radius-control);
  font-size: var(--tm-fs-small); font-weight: 500; line-height: 1.4; white-space: nowrap; vertical-align: middle;
  background: var(--tm-subtle); color: var(--tm-text-2); border: 1px solid transparent;
  font-variant-numeric: tabular-nums; }
.tm-chip svg { width: 14px; height: 14px; flex-shrink: 0; }
.tm-chip--good { background: var(--tm-good-bg); color: var(--tm-good); }
.tm-chip--bad { background: var(--tm-bad-bg); color: var(--tm-bad); }

.tm-note { display: flex; gap: var(--tm-space-3); align-items: flex-start;
  padding: var(--tm-space-3) var(--tm-space-4);
  border: 1px solid var(--tm-border); border-left: 3px solid var(--tm-border-strong);
  border-radius: var(--tm-radius-control);
  background: var(--tm-surface); font-size: var(--tm-fs-label); line-height: 1.5; color: var(--tm-text-2); }
.tm-note svg { width: 18px; height: 18px; flex-shrink: 0; margin-top: 1px; color: var(--tm-text-3); }
.tm-note strong { color: var(--tm-text); }
.tm-note--warn { border-left-color: #c98a00; }
.tm-note--warn svg { color: var(--tm-warn); }
.tm-note--error { border-left-color: var(--tm-bad); }
.tm-note--error svg { color: var(--tm-bad); }
.tm-note-title { display: block; color: var(--tm-text); font-weight: 600; margin-bottom: 2px; }

.tm-empty { display: flex; gap: var(--tm-space-4); align-items: center; padding: var(--tm-space-6) var(--tm-space-5);
  border: 1px dashed var(--tm-border-strong); border-radius: var(--tm-radius-panel); color: var(--tm-text-3); }
.tm-empty svg { width: 28px; height: 28px; flex-shrink: 0; }
.tm-empty strong { display: block; color: var(--tm-text); font-weight: 600; font-size: var(--tm-fs-body); }
.tm-empty span { font-size: var(--tm-fs-label); }

.tm-help { font-size: var(--tm-fs-label); color: var(--tm-text-3); line-height: 1.5; margin: 0; max-width: 90ch; }
.tm-summary { display: flex; align-items: center; gap: var(--tm-space-3); flex-wrap: wrap;
  font-size: var(--tm-fs-body); }
.tm-summary .tm-legend-inline { margin-left: auto; display: flex; gap: var(--tm-space-4);
  font-size: var(--tm-fs-small); color: var(--tm-text-3); }
.tm-summary b { font-variant-numeric: tabular-nums; }

.tm-table-wrap { overflow-x: auto; border: 1px solid var(--tm-border); border-radius: var(--tm-radius-panel);
  background: var(--tm-surface); container-type: inline-size; }
/* Tablo yazısı tablonun genişliğine göre ölçeklenir (container query): dar pencerede de kesilmeden sığar */
.tm-table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums;
  font-size: clamp(11px, 1.5cqi, var(--tm-table-max, 14px)); }
.tm-table th { background: var(--tm-subtle); color: var(--tm-text-2); font-weight: 500; font-size: 0.95em;
  text-align: left; vertical-align: bottom; padding: 0.55em 0.6em; border-bottom: 1px solid var(--tm-border);
  line-height: 1.25; }
.tm-table thead tr.tm-group th { background: var(--tm-surface); color: var(--tm-text-2); font-weight: 600;
  border-bottom: 1px solid var(--tm-border); white-space: nowrap; }
.tm-table td { padding: 0.5em 0.6em; border-bottom: 1px solid var(--tm-border); white-space: nowrap;
  color: var(--tm-text); }
.tm-table tbody tr:last-child td { border-bottom: 0; }
.tm-table tbody tr:hover td { background: #fafaf8; }
.tm-table .tm-num { text-align: right; font-family: var(--tm-font-mono); }
.tm-table .tm-code { font-family: var(--tm-font-mono); }
.tm-table th.tm-num { text-align: right; font-family: var(--tm-font-sans); }
.tm-table th.tm-code { font-family: var(--tm-font-sans); }
.tm-table .tm-sep { border-left: 1px solid var(--tm-border); }
.tm-table .tm-chip { font-size: 1em; padding: 1px 0.45em; gap: 0.3em; }
.tm-table .tm-chip svg { width: 1em; height: 1em; }
.tm-table .tm-muted { color: var(--tm-text-3); }

.tm-bars td.tm-bar-cell { width: 55%; }
.tm-bar { height: 10px; border-radius: 0 2px 2px 0; min-width: 2px; }
.tm-bar-empty { font-size: var(--tm-fs-small); color: var(--tm-text-3); }

.tm-fig-title { display: flex; align-items: center; justify-content: space-between; gap: var(--tm-space-2);
  font-family: var(--tm-font-mono); font-size: var(--tm-fs-label); font-weight: 500; color: var(--tm-text);
  margin: 0; }
.tm-pair-caption { display: flex; justify-content: space-around; font-size: var(--tm-fs-small);
  color: var(--tm-text-3); margin-top: calc(-1 * var(--tm-space-2)); }
.tm-formula-group { font-size: var(--tm-fs-label); font-weight: 600; color: var(--tm-text-2);
  margin: var(--tm-space-2) 0 0; }
.tm-formula-group span { font-weight: 400; color: var(--tm-text-3); }
.tm-step { font-size: var(--tm-fs-body); line-height: 1.6; }
.tm-step code { font-size: var(--tm-fs-label); }
"""

_COMPONENTS_MARKER = "/* ================= Proje bileşenleri (ui/components.py) ================= */"

_PRESENTATION_CSS = """
/* ---------- Sunum modu: bir kademe büyük yazı ve görsel, daha az yardımcı metin ---------- */
.tm-help, .tm-optional, [data-testid="stTooltipIcon"] { display: none !important; }
.tm-subtitle { display: none; }
.tm-table { --tm-table-max: 16px; }
"""


def _scope(css: str, prefix: str = ".stApp ") -> str:
    """Bileşen kurallarının seçicilerini `.stApp` altına alır.

    Streamlit'in markdown stilleri (`[data-testid=stMarkdownContainer] p` gibi) daha özgül olduğu için
    bileşenlerin yazı boyutu/boşluk kuralları aksi hâlde ezilir.
    """
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    rules = []
    for chunk in css.split("}"):
        if "{" not in chunk:
            continue
        selectors, body = chunk.split("{", 1)
        scoped = ", ".join(prefix + sel.strip() for sel in selectors.split(",") if sel.strip())
        rules.append(f"{scoped} {{{body.strip()}}}")
    return "\n" + "\n".join(rules) + "\n"


def build_css(presentation: bool = False) -> str:
    """Sayfaya basılacak `<style>` içeriği. Sunum modunda taban yazı ve içerik genişliği büyür."""
    base = PRESENTATION_FONT_PX if presentation else BASE_FONT_PX
    width = PRESENTATION_MAX_WIDTH if presentation else CONTENT_MAX_WIDTH
    streamlit_css, component_css = _BASE_CSS.split(_COMPONENTS_MARKER)
    css = css_variables() + streamlit_css.replace("__BASE__", str(base)).replace("__MAXW__", str(width))
    css += _scope(component_css)
    if presentation:
        css += _scope(_PRESENTATION_CSS)
    return css


@lru_cache(maxsize=4)
def colormap_stops(colormap: int, count: int = 9) -> tuple[str, ...]:
    """OpenCV renk haritasının eşit aralıklı renkleri (renk çubuğu için, haritayla birebir aynı)."""
    ramp = np.linspace(0, 255, count).round().astype(np.uint8).reshape(-1, 1)
    bgr = cv2.applyColorMap(ramp, colormap).reshape(-1, 3)
    return tuple(f"#{r:02x}{g:02x}{b:02x}" for b, g, r in bgr)
