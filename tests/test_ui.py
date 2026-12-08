"""Arayüz katmanı testleri: bileşenler (HTML escape), sunum modu CSS'i, tasarım belirteçleri.

Streamlit çalıştırmadan, bileşen fonksiyonlarının ürettiği HTML üzerinden denenir.
"""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np
import pytest

from ui import components as ui
from ui.components import BarRow, Column, Html, Metric
from ui.cropper import CROP_STROKE, crop_default_coords, initial_box
from ui.theme import (
    BASE_FONT_PX,
    COLORS,
    CONTENT_MAX_WIDTH,
    PRESENTATION_FONT_PX,
    PRESENTATION_MAX_WIDTH,
    build_css,
    colormap_stops,
)

ROOT = Path(__file__).resolve().parents[1]
EVIL = "<script>alert('x')</script>&\"'"
EMOJI = re.compile("[✓✗✔✖\U0001f300-\U0001faff☀-➿]")


# ---------------------------------------------------------------------------
# HTML escape
# ---------------------------------------------------------------------------


def test_esc_escapes_and_keeps_trusted_html() -> None:
    assert ui.esc(EVIL) == "&lt;script&gt;alert(&#x27;x&#x27;)&lt;/script&gt;&amp;&quot;&#x27;"
    assert ui.esc(Html("<b>güvenli</b>")) == "<b>güvenli</b>"
    assert ui.esc(42) == "42"


@pytest.mark.parametrize(
    "markup",
    [
        ui.image_meta([("Dosya", EVIL)]),
        ui.page_header(EVIL, EVIL, EVIL, [(EVIL, "#000")]),
        ui.panel_header(EVIL, EVIL, "#2a78d6"),
        ui.metric_row([Metric(EVIL, EVIL, EVIL)]),
        ui.chip(EVIL, "good"),
        ui.note(EVIL, "error", title=EVIL),
        ui.empty_state(EVIL, EVIL),
        ui.help_text(EVIL),
        ui.figure_caption(EVIL),
        ui.figure_title(EVIL),
        ui.section_header(EVIL, EVIL),
        ui.summary_line(EVIL, legend=[(EVIL, "background:#fff")]),
        ui.data_table("t", [Column("a", EVIL)], [{"a": EVIL}]),
        ui.bar_table("s", [BarRow(EVIL, "#2a78d6", 0.01, EVIL, EVIL)]),
    ],
    ids=lambda m: m[:30],
)
def test_components_escape_user_text(markup: str) -> None:
    assert "<script>" not in markup
    assert "&lt;script&gt;" in markup


def test_table_cells_render_trusted_chips_and_escape_text() -> None:
    markup = ui.data_table(
        "methods",
        [Column("Yöntem", "Yöntem", "code"), Column("Süre", "Süre", "num", sep=True), Column("Durum", "Durum")],
        [{"Yöntem": "TM_SQDIFF", "Süre": "<1 ms", "Durum": Html(ui.chip("aynı", "good"))}],
        groups=[("", 1), ("Grup", 2)],
    )
    assert "data-table='methods'" in markup
    assert "<td class='tm-num tm-sep' data-col='Süre'>&lt;1 ms</td>" in markup
    assert "class='tm-chip tm-chip--good'" in markup
    assert "<th colspan='2' class='tm-sep'>Grup</th>" in markup


def test_metric_row_exposes_label_value_and_unit() -> None:
    markup = ui.metric_row([Metric("Süre", "6.1", "ms"), Metric("Konum (x, y)", "406, 246")], columns=2)
    assert "data-metric='Süre' data-value='6.1'" in markup
    assert "<span class=tm-metric-unit>ms</span>" in markup
    assert "--tm-cols:2" in markup


def test_note_tones_and_roles() -> None:
    assert "role='alert'" in ui.note("x", "error")
    assert "role='status'" in ui.note("x", "warn")
    with pytest.raises(KeyError):
        ui.note("x", "renkli")


def test_bar_table_log_scale_and_unmeasured_row() -> None:
    rows = [
        BarRow("OpenCV", "#2a78d6", 0.005, "5.0 ms", "—"),
        BarRow("Bizim", "#eb6834", 0.5, "500.0 ms", "100× yavaş"),
        BarRow("Naif", "#eda100", None, "çalıştırılmadı", "—"),
    ]
    markup = ui.bar_table("speed", rows)
    widths = [float(w) for w in re.findall(r"width:([\d.]+)%", markup)]
    assert widths[1] == pytest.approx(100.0) and 4 < widths[0] < widths[1]
    assert "ölçülmedi" in markup


# ---------------------------------------------------------------------------
# Tema ve sunum modu
# ---------------------------------------------------------------------------


def test_css_variables_come_from_tokens() -> None:
    css = build_css()
    for name, value in COLORS.items():
        assert f"--tm-{name.replace('_', '-')}: {value};" in css


def test_presentation_mode_css() -> None:
    normal, presentation = build_css(False), build_css(True)
    assert f"html {{ font-size: {BASE_FONT_PX}px; }}" in normal
    assert f"html {{ font-size: {PRESENTATION_FONT_PX}px; }}" in presentation
    assert f"max-width: {CONTENT_MAX_WIDTH}px" in normal
    assert f"max-width: {PRESENTATION_MAX_WIDTH}px" in presentation
    hide = ".stApp .tm-help, .stApp .tm-optional"
    assert hide not in normal and hide in presentation


def test_component_rules_are_scoped_to_app() -> None:
    """Bileşen kuralları `.stApp` altında: Streamlit'in markdown stillerini ezebilmek için."""
    css = build_css()
    component_part = css[css.index(".stApp .tm-header") :]
    selectors = re.findall(r"(?m)^([^{}\n]+)\{", component_part)
    assert selectors and all(part.strip().startswith(".stApp ") for s in selectors for part in s.split(","))


def test_config_theme_matches_tokens() -> None:
    config = (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    theme = config[config.index("[theme]") : config.index("[[theme.fontFaces]]")]
    values = dict(re.findall(r'(?m)^(\w+)\s*=\s*"(#[0-9a-f]{6})"', theme))
    assert values["primaryColor"] == COLORS["text"]
    assert values["backgroundColor"] == COLORS["bg"]
    assert values["secondaryBackgroundColor"] == COLORS["subtle"]
    assert values["textColor"] == COLORS["text"]
    assert values["borderColor"] == COLORS["border"]
    sidebar = config[config.index("[theme.sidebar]") :]
    assert re.search(rf'backgroundColor = "{COLORS["sidebar"]}"', sidebar)


def _contrast(foreground: str, background: str) -> float:
    def luminance(hex_color: str) -> float:
        channels = [int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
        linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

    high, low = sorted((luminance(foreground), luminance(background)), reverse=True)
    return (high + 0.05) / (low + 0.05)


@pytest.mark.parametrize(
    ("foreground", "background"),
    [
        ("text", "bg"),
        ("text_2", "bg"),
        ("text_3", "bg"),
        ("text_3", "sidebar"),
        ("text_3", "surface"),
        ("text_2", "subtle"),
        ("good", "good_bg"),
        ("bad", "bad_bg"),
        ("warn", "warn_bg"),
    ],
)
def test_text_contrast_meets_wcag_aa(foreground: str, background: str) -> None:
    assert _contrast(COLORS[foreground], COLORS[background]) >= 4.5


def test_control_border_contrast_meets_wcag_non_text() -> None:
    assert _contrast(COLORS["border_strong"], COLORS["bg"]) >= 2.95  # ~3:1 (WCAG 1.4.11)
    assert _contrast(COLORS["border_strong"], COLORS["surface"]) >= 3.0


def test_colorbar_matches_opencv_colormap() -> None:
    stops = colormap_stops(cv2.COLORMAP_VIRIDIS)
    assert len(stops) == 9
    for level, stop in ((0, stops[0]), (255, stops[-1])):
        b, g, r = cv2.applyColorMap(np.full((1, 1), level, np.uint8), cv2.COLORMAP_VIRIDIS)[0, 0]
        assert stop == f"#{r:02x}{g:02x}{b:02x}"
    assert stops[0] == "#440154"  # viridis'in koyu mor ucu


def test_interface_sources_have_no_emoji() -> None:
    for path in [ROOT / "app.py", *(ROOT / "ui").glob("*.py")]:
        assert not EMOJI.search(path.read_text(encoding="utf-8")), path.name


def test_embedded_assets_have_licenses() -> None:
    assert (ROOT / "static" / "fonts" / "OFL-IBM-Plex.txt").is_file()
    assert (ROOT / "static" / "icons" / "LICENSE-Lucide.txt").is_file()
    assert len(list((ROOT / "static" / "fonts").glob("*.woff2"))) == 5


def test_turkish_uppercase_in_labels() -> None:
    assert ui.tr_upper("Girdi görüntüsü") == "GİRDİ GÖRÜNTÜSÜ"
    assert "BİLGİSAYARLI" in ui.page_header("Bilgisayarlı", "T", "s", [])
    assert "text-transform: uppercase" not in build_css()


# ---------------------------------------------------------------------------
# Bölge seçme kutusu (sorun 5)
# ---------------------------------------------------------------------------


def test_crop_starts_from_last_selected_box() -> None:
    """Bileşen yeniden çizildiğinde (ör. sunum modu) kutu son seçilen yerde başlamalı."""
    assert crop_default_coords(None, 640, 480) == (256, 384, 192, 288)
    assert initial_box(640, 480) == (256, 192, 128, 96)
    # Ön yüz kenar kalınlığını boyuta eklediği için gönderirken düşülür → kutu her turda büyümez
    left, right, top, bottom = crop_default_coords((100, 50, 80, 60), 640, 480)
    assert (left, top) == (100, 50)
    assert (right - left + CROP_STROKE, bottom - top + CROP_STROKE) == (80, 60)


def test_crop_box_is_clamped_to_image() -> None:
    left, right, top, bottom = crop_default_coords((630, 470, 200, 200), 640, 480)
    assert 0 <= left < right <= 640 and 0 <= top < bottom <= 480
