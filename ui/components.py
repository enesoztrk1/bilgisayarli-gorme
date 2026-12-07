"""Arayüz bileşenleri: tekrar eden görsel parçalar için HTML üreten küçük fonksiyonlar.

Her fonksiyon bir HTML metni döndürür; sayfaya `show()` ile basılır. Böylece bileşenler
Streamlit olmadan test edilebilir (tests/test_ui.py).

Güvenlik: bileşenlere verilen her metin HTML-escape edilir. Yalnızca kaynak kodda yazılmış,
bilinçli olarak biçimlendirilmiş metinler `Html(...)` ile işaretlenip olduğu gibi basılır;
bunların içine giren değişken değerler de `esc()` ile kaçırılmalıdır.

Not: Streamlit HTML'i önce Markdown olarak işler. Boş satır ve satır başı girinti HTML bloğunu
bozacağı için bileşenler tek satırlık HTML üretir.
"""

from __future__ import annotations

import html
import math
from collections.abc import Sequence
from dataclasses import dataclass

import streamlit as st

from .icons import icon


class Html(str):
    """Escape edilmeyecek, kaynak kodda yazılmış güvenilir HTML parçası."""


def esc(value: object) -> str:
    """Metni HTML-escape eder; `Html` ile işaretlenmiş güvenilir parçaya dokunmaz."""
    if isinstance(value, Html):
        return str(value)
    return html.escape(str(value), quote=True)


def tr_upper(text: str) -> str:
    """Türkçe büyük harf: i → İ, ı → I (CSS text-transform bunu dil ayarına göre yapmaz)."""
    return text.replace("i", "İ").replace("ı", "I").upper()


def show(markup: str) -> None:
    """Bileşen HTML'ini sayfaya basar."""
    st.markdown(markup, unsafe_allow_html=True)


def style_tag(css: str) -> str:
    return f"<style>{css}</style>"


# ---------------------------------------------------------------------------
# Başlıklar
# ---------------------------------------------------------------------------


def page_header(overline: str, title: str, subtitle: str, legend: Sequence[tuple[str, str]]) -> str:
    keys = "".join(f"<span><i class='tm-swatch' style='background:{esc(c)}'></i>{esc(t)}</span>" for t, c in legend)
    return (
        "<header class='tm-header'><div>"
        f"<p class='tm-overline'>{esc(tr_upper(overline))}</p>"
        f"<div class='tm-title' role='heading' aria-level='1'>{esc(title)}</div>"
        f"<p class='tm-subtitle'>{esc(subtitle)}</p>"
        f"</div><div class='tm-legend' aria-label='Renk açıklaması'>{keys}</div></header>"
    )


def sidebar_section(title: str, first: bool = False) -> str:
    return f"<div class='tm-side-section{' tm-first' if first else ''}'>{esc(tr_upper(title))}</div>"


def section_header(title: str, description: str | None = None, rule: bool = False) -> str:
    desc = f"<p class='tm-optional'>{esc(description)}</p>" if description else ""
    heading = f"<div class='tm-section-title' role='heading' aria-level='2'>{esc(title)}</div>"
    return f"<div class='tm-section{' tm-section-rule' if rule else ''}'>{heading}{desc}</div>"


def panel_header(title: str, function: str, color: str) -> str:
    """Karşılaştırma paneli başlığı. İki panel aynı yapıdadır; yalnızca renk değişir."""
    return (
        f"<div class='tm-panel-head' style='--tm-panel-color:{esc(color)}'>"
        f"<i class='tm-swatch' style='background:{esc(color)}'></i>"
        f"<div class='tm-panel-title' role='heading' aria-level='3'>{esc(title)}</div>"
        f"<span class='tm-fn' title='{esc(function)}'>{esc(function)}</span></div>"
    )


def image_meta(rows: Sequence[tuple[str, str]]) -> str:
    """Kenar çubuğundaki görüntü bilgisi (ad, boyut...). Değerler kullanıcıdan gelebilir → escape."""
    items = "".join(f"<dt>{esc(k)}</dt><dd title='{esc(v)}' data-key='{esc(k)}'>{esc(v)}</dd>" for k, v in rows)
    return f"<dl class='tm-meta'>{items}</dl>"


def help_text(text: str) -> str:
    """Sakin yardımcı metin; sunum modunda gizlenir."""
    return f"<p class='tm-help'>{esc(text)}</p>"


# ---------------------------------------------------------------------------
# Ölçümler ve durumlar
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Metric:
    label: str
    value: str
    unit: str = ""


def metric_row(metrics: Sequence[Metric], columns: int | None = None) -> str:
    """Ölçüm kartları: küçük etiket, büyük tabular değer, ayrı tonda birim.

    `data-metric` / `data-value` öznitelikleri testlerin değerleri okuyabilmesi içindir.
    `columns` verilirse kartlar o kadar sütunlu ızgaraya dizilir (ör. 6 kart, 2 sütun).
    """
    cols = columns or len(metrics)
    cells = "".join(
        f"<div class='tm-metric' data-metric='{esc(m.label)}' data-value='{esc(m.value)}'>"
        f"<div class='tm-metric-label' title='{esc(m.label)}'>{esc(m.label)}</div>"
        f"<div class='tm-metric-value'>{esc(m.value)}"
        f"{f'<span class=tm-metric-unit>{esc(m.unit)}</span>' if m.unit else ''}</div></div>"
        for m in metrics
    )
    return f"<div class='tm-metrics' style='--tm-cols:{cols}'>{cells}</div>"


def chip(text: str, tone: str = "neutral") -> str:
    """Durum etiketi. tone: neutral | good | bad.

    İyi/kötü durumlarda ikon da eklenir: renk tek başına anlam taşımaz.
    """
    symbol = {"good": icon("circle-check"), "bad": icon("circle-x")}.get(tone, "")
    return f"<span class='tm-chip tm-chip--{esc(tone)}' data-tone='{esc(tone)}'>{symbol}{esc(text)}</span>"


def note(text: str, tone: str = "info", title: str | None = None) -> str:
    """Tek, ince vurgulu not satırı. tone: info | warn | error."""
    symbol = {"info": "info", "warn": "triangle-alert", "error": "circle-alert"}[tone]
    role = "alert" if tone == "error" else "status"
    head = f"<span class='tm-note-title'>{esc(title)}</span>" if title else ""
    return (
        f"<div class='tm-note tm-note--{tone}' role='{role}' data-tone='{tone}'>"
        f"{icon(symbol)}<div>{head}{esc(text)}</div></div>"
    )


def empty_state(title: str, text: str) -> str:
    """Henüz sonuç olmayan alan için yer tutucu."""
    return (
        f"<div class='tm-empty' data-empty='1'>{icon('image')}"
        f"<div><strong>{esc(title)}</strong><span>{esc(text)}</span></div></div>"
    )


def summary_line(text: str, chip_html: str = "", legend: Sequence[tuple[str, str]] = ()) -> str:
    """Özet satırı: metin + durum etiketi; isteğe bağlı sağda küçük renk açıklaması (etiket, CSS arka planı)."""
    keys = "".join(
        f"<span class='tm-key'><i class='tm-swatch' style='{esc(style)}'></i>{esc(label)}</span>"
        for label, style in legend
    )
    side = f"<span class='tm-legend-inline tm-optional'>{keys}</span>" if keys else ""
    return f"<div class='tm-summary'><span>{esc(text)}</span>{chip_html}{side}</div>"


# ---------------------------------------------------------------------------
# Figür yardımcıları
# ---------------------------------------------------------------------------


def figure_caption(text: str) -> str:
    return f"<p class='tm-caption'>{esc(text)}</p>"


def colorbar(stops: Sequence[str], low: str, high: str) -> str:
    """Isı haritasının renk ölçeği: düşük uç, renk geçişi, yüksek uç."""
    ramp = ", ".join(esc(s) for s in stops)
    return (
        f"<div class='tm-colorbar'><span>{esc(low)}</span>"
        f"<div class='tm-colorbar-ramp' style='background:linear-gradient(90deg, {ramp})'></div>"
        f"<span>{esc(high)}</span></div>"
    )


def figure_title(title: str, chip_html: str = "") -> str:
    return f"<div class='tm-fig-title'><span>{esc(title)}</span>{chip_html}</div>"


def pair_caption(items: Sequence[tuple[str, str]]) -> str:
    """Yan yana birleştirilmiş görüntünün her yarısı için renk işaretli etiket."""
    keys = "".join(
        f"<span class='tm-key'><i class='tm-swatch' style='background:{esc(c)}'></i>{esc(t)}</span>" for t, c in items
    )
    return f"<div class='tm-pair-caption'>{keys}</div>"


# ---------------------------------------------------------------------------
# Tablolar
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Column:
    key: str
    label: str
    kind: str = "text"  # text | num | code
    sep: bool = False  # solunda dikey ayırıcı (sütun grubu başlangıcı)


def data_table(
    table_id: str,
    columns: Sequence[Column],
    rows: Sequence[dict[str, object]],
    groups: Sequence[tuple[str, int]] | None = None,
) -> str:
    """Sayılar sağa hizalı, tabular rakamlı, ince satır ayırıcılı tablo.

    `groups`: üstte sütun grubu başlıkları, (başlık, kapsadığı sütun sayısı).
    Hücre değeri `Html` ise (ör. chip) olduğu gibi, değilse escape edilerek basılır.
    """

    def cls(col: Column) -> str:
        names = {"num": "tm-num", "code": "tm-code"}.get(col.kind, "")
        names += " tm-sep" if col.sep else ""
        return f" class='{names.strip()}'" if names.strip() else ""

    head = ""
    if groups:
        cells, index = [], 0
        for title, span in groups:
            sep = " class='tm-sep'" if index and columns[index].sep else ""
            cells.append(f"<th colspan='{span}'{sep}>{esc(title)}</th>")
            index += span
        head += f"<tr class='tm-group'>{''.join(cells)}</tr>"
    head += "<tr>" + "".join(f"<th{cls(c)} scope='col'>{esc(c.label)}</th>" for c in columns) + "</tr>"
    body = "".join(
        "<tr>"
        + "".join(f"<td{cls(c)} data-col='{esc(c.key)}'>{esc(row.get(c.key, ''))}</td>" for c in columns)
        + "</tr>"
        for row in rows
    )
    return (
        f"<div class='tm-table-wrap'><table class='tm-table' data-table='{esc(table_id)}'>"
        f"<thead>{head}</thead><tbody>{body}</tbody></table></div>"
    )


RELATIVE_COL = "OpenCV'ye göre"


@dataclass(frozen=True)
class BarRow:
    label: str
    color: str
    seconds: float | None  # None = çalıştırılmadı
    value: str
    relative: str


def bar_table(table_id: str, rows: Sequence[BarRow]) -> str:
    """Süre karşılaştırması: çubuk uzunluğu logaritmik ölçekte (en hızlı ile en yavaş arası)."""
    measured = [r.seconds for r in rows if r.seconds]
    low = math.log10(min(measured) / 2) if measured else 0.0
    high = math.log10(max(measured)) if measured else 1.0
    span = max(high - low, 1e-9)
    body = []
    for r in rows:
        if r.seconds:
            width = 4 + 96 * (math.log10(r.seconds) - low) / span
            bar = f"<div class='tm-bar' style='width:{width:.1f}%;background:{esc(r.color)}'></div>"
        else:
            bar = "<span class='tm-bar-empty'>ölçülmedi</span>"
        body.append(
            f"<tr><td data-col='İmplementasyon'><span class='tm-key'><i class='tm-swatch' "
            f"style='background:{esc(r.color)}'></i>{esc(r.label)}</span></td>"
            f"<td class='tm-bar-cell'>{bar}</td>"
            f"<td class='tm-num' data-col='Süre'>{esc(r.value)}</td>"
            f"<td class='tm-num tm-muted' data-col='{esc(RELATIVE_COL)}'>{esc(r.relative)}</td></tr>"
        )
    return (
        f"<div class='tm-table-wrap'><table class='tm-table tm-bars' data-table='{esc(table_id)}'>"
        "<thead><tr><th scope='col'>İmplementasyon</th><th scope='col'>Süre (logaritmik ölçek)</th>"
        "<th class='tm-num' scope='col'>Süre</th><th class='tm-num' scope='col'>OpenCV'ye göre</th></tr></thead>"
        f"<tbody>{''.join(body)}</tbody></table></div>"
    )
