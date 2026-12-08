"""Gerçek tarayıcı uçtan uca testi (Playwright).

Streamlit sunucusu gerçekten başlatılır, sistemdeki Edge veya Chrome ile açılır
(tarayıcı indirilmez). Her sekme açılır, ana etkileşimler tıklanır (fareyle
template bölgesi seçme dahil) ve şunlar doğrulanır:
  * tarayıcı konsolunda hata yok,
  * localhost dışına HİÇBİR ağ isteği gitmiyor (CDN, font, analitik yok),
  * sayfada yatay taşma yok (projektörde okunabilirlik),
  * Streamlit'in araç çubuğu / Deploy butonu görünmüyor, gömülü fontlar yüklü,
    arayüzde emoji ve ✓/✗ işareti yok, sunum modu çalışıyor,
  * her sekmenin ekran görüntüsü docs/img/ altına kaydediliyor
    (1280x720 ve 1920x1080 çözünürlükte).
Playwright veya uygun tarayıcı yoksa test atlanır (sebebiyle birlikte).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

sync_api = pytest.importorskip("playwright.sync_api", reason="playwright kurulu değil (requirements-dev.txt)")

from scripts.demo_launcher import find_free_port

ROOT = Path(__file__).resolve().parents[1]
IMG_DIR = ROOT / "docs" / "img"
VIEWPORTS = {"1280x720": (1280, 720), "1920x1080": (1920, 1080)}
LOCAL_PREFIXES = (
    "http://localhost",
    "ws://localhost",
    "http://127.0.0.1",
    "ws://127.0.0.1",
    "data:",
    "blob:",
    "about:",
)


@pytest.fixture(scope="module")
def server_url():
    port = find_free_port(8601)
    process = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "app.py", "--server.port", str(port), "--server.headless", "true"],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    url = f"http://localhost:{port}"
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/_stcore/health", timeout=2) as response:
                if response.status == 200:
                    break
        except OSError:
            time.sleep(0.5)
    else:
        process.terminate()
        pytest.fail("Streamlit sunucusu 90 saniyede başlamadı.")
    yield url
    process.terminate()
    process.wait(timeout=20)


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as playwright:
        last_error = None
        for channel in ("msedge", "chrome"):
            try:
                launched = playwright.chromium.launch(channel=channel, headless=True)
                break
            except Exception as error:
                last_error = error
        else:
            pytest.skip(f"Edge veya Chrome bulunamadı: {last_error}")
        yield launched
        launched.close()


def wait_idle(page, extra: float = 1.0) -> None:
    """Streamlit'in 'çalışıyor' göstergesi kaybolana kadar bekle."""
    time.sleep(0.6)
    for _ in range(240):
        if page.locator('[data-testid="stStatusWidget"]').count() == 0:
            break
        time.sleep(0.5)
    time.sleep(extra)


def no_horizontal_overflow(page) -> bool:
    return page.evaluate("() => document.documentElement.scrollWidth <= window.innerWidth + 1")


EMOJI = re.compile("[\u2713\u2717\u2714\u2716\U0001f300-\U0001faff\u2600-\u27bf]")


def assert_designed_chrome(page) -> None:
    """Varsayılan Streamlit izleri gizli, gömülü fontlar yüklü, metinde emoji yok."""
    for testid in ("stToolbar", "stAppDeployButton", "stMainMenu", "stStatusWidget", "stDecoration"):
        locator = page.locator(f'[data-testid="{testid}"]')
        assert locator.count() == 0 or not locator.first.is_visible(), f"{testid} görünür"
    assert page.evaluate("() => document.fonts.check('16px \"IBM Plex Sans\"')"), "IBM Plex Sans yüklenmedi"
    assert page.evaluate("() => document.fonts.check('16px \"IBM Plex Mono\"')"), "IBM Plex Mono yüklenmedi"
    text = page.locator('[data-testid="stApp"]').inner_text()
    assert not EMOJI.search(text), f"Arayüzde emoji/işaret var: {EMOJI.findall(text)[:5]}"


@pytest.mark.parametrize("resolution", list(VIEWPORTS))
def test_browser_end_to_end(server_url: str, browser, resolution: str) -> None:
    width, height = VIEWPORTS[resolution]
    context = browser.new_context(viewport={"width": width, "height": height})
    page = context.new_page()
    console_errors: list[str] = []
    external_requests: list[str] = []
    page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: console_errors.append(str(e)))
    page.on("request", lambda r: None if r.url.startswith(LOCAL_PREFIXES) else external_requests.append(r.url))
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    def shot(name: str) -> None:
        page.screenshot(path=str(IMG_DIR / f"{resolution}_{name}.png"))

    page.goto(server_url)
    page.wait_for_selector('[data-testid="stTabs"]', timeout=90_000)
    wait_idle(page, 2)
    assert page.get_by_text("En iyi konumlar aynı").count() == 1
    assert no_horizontal_overflow(page)
    assert_designed_chrome(page)
    shot("1_canli")

    tabs = page.get_by_role("tab")
    # Sekme 3: 6 yöntem + hız karşılaştırması
    tabs.nth(2).click()
    wait_idle(page)
    page.get_by_role("button", name="6 yöntemi çalıştır").click()
    wait_idle(page, 1.5)
    page.get_by_role("button", name="Süreleri ölç").click()
    wait_idle(page, 1.5)
    assert page.get_by_text("Bizim — kendi FFT'miz").count() >= 1
    assert page.locator("[data-table='methods'] tbody tr").count() == 6
    assert no_horizontal_overflow(page)
    shot("3_alti_yontem")

    # Sekme 4: dayanıklılık
    tabs.nth(3).click()
    wait_idle(page)
    page.get_by_role("button", name="Uygula ve 6 yöntemi çalıştır").click()
    wait_idle(page, 1.5)
    assert page.get_by_text("Başarılı yöntem sayısı: 6 / 6").count() == 1
    shot("4_dayaniklilik")

    # Sekme 5: algoritma
    tabs.nth(4).click()
    wait_idle(page)
    shot("5_algoritma")

    # Sekme 2: çoklu eşleşme — gerçek fotoğraf (paralar)
    page.locator('[data-testid="stSidebar"] [data-testid="stSelectbox"]').first.click()
    page.get_by_role("option").filter(has_text="5_gercek_paralar").first.click()
    wait_idle(page, 1.5)
    tabs.nth(1).click()
    wait_idle(page, 1.5)
    assert page.get_by_text("İki taraf aynı").count() == 1
    assert no_horizontal_overflow(page)
    shot("2_coklu")

    # Fareyle template bölgesi seçme (kırpma bileşeni bir iframe içinde)
    page.locator('[data-testid="stSidebar"] [data-testid="stSelectbox"]').first.click()
    page.get_by_role("option").filter(has_text="1_tekil_sahne").first.click()
    wait_idle(page)
    page.locator('[data-testid="stSidebar"] label').filter(has_text="bölge").first.click()
    wait_idle(page, 3)
    tabs.nth(0).click()
    frame = page.frame_locator("iframe").first
    canvas = frame.locator("canvas").last
    canvas.wait_for(timeout=30_000)
    region_position = page.locator('[data-testid="stExpander"] dd[data-key="Konum"]').first
    before = region_position.inner_text()
    box = canvas.bounding_box()
    cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    page.mouse.move(cx, cy)
    page.mouse.down()
    page.mouse.move(cx + box["width"] * 0.15, cy + box["height"] * 0.1, steps=12)
    page.mouse.up()
    wait_idle(page, 2.5)
    after = region_position.inner_text()
    assert before != after, "Fareyle seçilen bölge template'i değiştirmedi"
    assert page.get_by_text("En iyi konumlar aynı").count() == 1
    shot("6_bolge_secimi")

    # Sunum modu: taban yazı boyutu büyür, taşma olmaz
    page.locator('[data-testid="stSidebar"] label').filter(has_text="Sunum modu").first.click()
    wait_idle(page, 1.5)
    assert page.evaluate("() => getComputedStyle(document.documentElement).fontSize") == "19px"
    assert no_horizontal_overflow(page)
    assert page.get_by_text("En iyi konumlar aynı").count() == 1
    page.locator('[data-testid="stMain"]').evaluate("element => element.scrollTo(0, 0)")
    time.sleep(0.5)
    shot("7_sunum_modu")

    context.close()
    assert not console_errors, f"Tarayıcı konsol hataları: {console_errors[:5]}"
    assert not external_requests, f"Dış ağ istekleri: {external_requests[:5]}"


# ---------------------------------------------------------------------------
# Manuel testte bulunan sorunların regresyon testleri
# ---------------------------------------------------------------------------

FITS_JS = """() => {
  const wrap = document.querySelector("[data-table='methods']")?.closest('.tm-table-wrap');
  const formulas = [...document.querySelectorAll('.katex-display')].filter(e => e.offsetParent).map(e => {
    const box = e.closest('[data-testid=stElementContainer]').getBoundingClientRect();
    let right = 0;
    for (const base of e.querySelectorAll('.katex-html .base')) {
      right = Math.max(right, base.getBoundingClientRect().right);
    }
    return right - box.right;
  });
  return {table: wrap ? wrap.scrollWidth - wrap.clientWidth : null, formula: Math.max(-1e9, ...formulas)};
}"""


def open_app(browser, server_url: str, width: int, height: int):
    context = browser.new_context(viewport={"width": width, "height": height})
    page = context.new_page()
    page.goto(server_url)
    page.wait_for_selector('[data-testid="stTabs"]', timeout=90_000)
    wait_idle(page, 1.5)
    return context, page


def toggle_presentation(page) -> None:
    page.locator('[data-testid="stSidebar"] label').filter(has_text="Sunum modu").first.click()
    wait_idle(page, 1.5)


@pytest.mark.parametrize("presentation", [False, True], ids=["normal", "sunum"])
@pytest.mark.parametrize("size", [(1200, 700), (1229, 539), (1280, 720)], ids=lambda s: f"{s[0]}x{s[1]}")
def test_table_and_formulas_fit_without_clipping(server_url: str, browser, size, presentation: bool) -> None:
    """Sorun 1 ve 2: altı yöntem tablosu ve formüller 1200 px'e kadar kesilmeden sığmalı (kaydırma da yok)."""
    width, height = size
    context, page = open_app(browser, server_url, width, height)
    if presentation:
        toggle_presentation(page)
    tabs = page.get_by_role("tab")
    tabs.nth(2).click()
    wait_idle(page)
    page.get_by_role("button", name="6 yöntemi çalıştır").click()
    page.locator("[data-table='methods']").wait_for(timeout=60_000)
    wait_idle(page, 1)
    fits = page.evaluate(FITS_JS)
    assert fits["table"] is not None and fits["table"] <= 0, f"tablo {fits['table']} px taşıyor"
    assert page.locator("[data-table='methods'] th").filter(has_text="FFT").last.is_visible()
    assert no_horizontal_overflow(page)
    if size == (1229, 539) and not presentation:
        page.screenshot(path=str(IMG_DIR / "1229x539_3_alti_yontem.png"))
    tabs.nth(4).click()
    wait_idle(page)
    fits = page.evaluate(FITS_JS)
    assert fits["formula"] <= 0, f"formül {fits['formula']:.0f} px taşıyor"
    assert no_horizontal_overflow(page)
    if size == (1229, 539) and not presentation:
        page.screenshot(path=str(IMG_DIR / "1229x539_5_algoritma.png"))
    context.close()


def test_active_tab_is_kept_when_template_source_changes(server_url: str, browser) -> None:
    """Sorun 4: kenar çubuğunda template kaynağı değişince kullanıcı bulunduğu sekmede kalmalı."""
    context, page = open_app(browser, server_url, 1280, 720)
    tabs = page.get_by_role("tab")
    sidebar = page.locator('[data-testid="stSidebar"]')
    for index in (2, 3):
        tabs.nth(index).click()
        wait_idle(page)
        for source in ("Görüntüden bölge seç", "Template dosyası yükle", "Hazır template"):
            sidebar.locator("label").filter(has_text=source).first.click()
            wait_idle(page, 1.5)
            assert tabs.nth(index).get_attribute("aria-selected") == "true", f"{source}: sekme {index} kaybedildi"
        toggle_presentation(page)
        assert tabs.nth(index).get_attribute("aria-selected") == "true", "sunum modu sekmeyi değiştirdi"
        toggle_presentation(page)
    context.close()


def test_crop_box_is_kept_when_presentation_mode_toggles(server_url: str, browser) -> None:
    """Sorun 5: sunum modu açılıp kapanınca kırpma kutusu son seçilen yerde kalmalı (görüntü = durum)."""
    import cv2  # noqa: PLC0415 — yalnızca bu testte gerekli
    import numpy as np  # noqa: PLC0415

    from src.visualize import OURS_COLOR as OURS_BGR  # noqa: PLC0415 — kutu rengi (BGR)

    def canvas_pixels(canvas) -> np.ndarray:
        return cv2.imdecode(np.frombuffer(canvas.screenshot(), np.uint8), cv2.IMREAD_COLOR).astype(np.int16)

    def box_edges(img: np.ndarray) -> tuple[list[int], list[int]]:
        """Turuncu seçim kutusunun kenar satırları ve sütunları (kutu rengindeki uzun düz çizgiler)."""
        mask = np.abs(img - np.array(OURS_BGR)).max(axis=2) < 45
        return np.where(mask.sum(axis=1) > 40)[0].tolist(), np.where(mask.sum(axis=0) > 30)[0].tolist()

    def same_box(a: np.ndarray, b: np.ndarray) -> bool:
        """İki ekran görüntüsünde kutu aynı yerde mi (±2 px; tuval ölçeklemesi/alt piksel kayması payı)."""
        for edges_a, edges_b in zip(box_edges(a), box_edges(b)):
            if not edges_a or not edges_b:
                return False
            if any(min(abs(x - y) for y in edges_b) > 2 for x in edges_a):
                return False
            if any(min(abs(x - y) for y in edges_a) > 2 for x in edges_b):
                return False
        return True

    context, page = open_app(browser, server_url, 1280, 720)
    page.locator('[data-testid="stSidebar"] label').filter(has_text="bölge").first.click()
    wait_idle(page, 3)
    canvas = page.frame_locator("iframe").first.locator("canvas").last
    canvas.wait_for(timeout=30_000)
    position = page.locator('[data-testid="stExpander"] dd[data-key="Konum"]').first
    start = position.inner_text()
    box = canvas.bounding_box()
    cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    page.mouse.move(cx, cy)
    page.mouse.down()
    page.mouse.move(cx - box["width"] * 0.25, cy - box["height"] * 0.2, steps=12)
    page.mouse.up()
    wait_idle(page, 2.5)
    selected = position.inner_text()
    assert selected != start, "sürükleme template'i değiştirmedi"
    after_drag = canvas_pixels(canvas)
    assert box_edges(after_drag)[1], "seçim kutusu tuvalde bulunamadı"

    toggle_presentation(page)  # açık
    canvas.wait_for(timeout=30_000)
    assert position.inner_text() == selected
    assert same_box(after_drag, canvas_pixels(canvas)), "kutu sunum modunda başa döndü"
    toggle_presentation(page)  # kapalı
    canvas.wait_for(timeout=30_000)
    assert position.inner_text() == selected
    assert same_box(after_drag, canvas_pixels(canvas)), "kutu sunum modu kapanınca başa döndü"
    context.close()
