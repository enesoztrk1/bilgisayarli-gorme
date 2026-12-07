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
