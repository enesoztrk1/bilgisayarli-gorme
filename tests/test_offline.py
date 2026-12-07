"""İnternetsiz çalışma testi: kod ve ayar dosyalarında dış adres (CDN, font, analitik) olmamalı.

Çalışma zamanındaki ağ istekleri ayrıca gerçek tarayıcı testinde (test_e2e.py)
izlenir; orada da localhost dışına tek bir istek bile gitmemeli.
"""

from __future__ import annotations

import re
import socket
from pathlib import Path

import pytest

from scripts.demo_launcher import find_free_port

ROOT = Path(__file__).resolve().parents[1]
SCANNED_DIRS = ("src", "scripts", "ui", ".streamlit")
SCANNED_FILES = ("app.py", "setup.bat", "run_demo.bat", "test_all.bat", "requirements.txt", "requirements-dev.txt")
URL_PATTERN = re.compile(r"(?:https?|wss?)://(?!localhost[:/]|127\.0\.0\.1[:/])[^\s\"'<>)]+", re.I)


def scanned_paths() -> list[Path]:
    paths = [ROOT / name for name in SCANNED_FILES]
    for folder in SCANNED_DIRS:
        paths += [p for p in (ROOT / folder).rglob("*") if p.suffix in (".py", ".toml", ".bat", ".txt", ".css", ".js")]
    return [p for p in paths if p.is_file()]


@pytest.mark.parametrize("path", scanned_paths(), ids=lambda p: str(p.relative_to(ROOT)))
def test_no_external_urls(path: Path) -> None:
    text = path.read_text(encoding="utf-8", errors="replace")
    found = URL_PATTERN.findall(text)
    assert not found, f"{path.name} dış adres içeriyor: {found}"


def test_streamlit_config_is_offline_friendly() -> None:
    # tomllib Python 3.11+'da var; 3.10 desteği için satırları basitçe okuyoruz.
    settings: dict[str, str] = {}
    font_urls: list[str] = []
    for line in (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8").splitlines():
        match = re.match(r'\s*(\w+)\s*=\s*("([^"]*)"|[^\s#]+)', line)
        if match:
            key, value = match.group(1), match.group(3) if match.group(3) is not None else match.group(2)
            settings[key] = value
            if key == "url":
                font_urls.append(value)
    assert settings["gatherUsageStats"] == "false"  # kullanım istatistiği kapalı
    assert settings["headless"] == "true"  # e-posta sorusu çıkmaz
    assert settings["address"] == "localhost"  # dış IP sorgusu yapılmaz
    assert settings["enableStaticServing"] == "true"  # gömülü fontlar yerelden sunulur
    # Fontlar yalnızca projeye gömülü dosyalardan gelir (harici font yok)
    assert font_urls, "config.toml'da gömülü font tanımı yok"
    for url in font_urls:
        assert url.startswith("app/static/"), url
        assert (ROOT / url.removeprefix("app/")).is_file(), f"Font dosyası yok: {url}"


@pytest.mark.parametrize("name", ["setup.bat", "run_demo.bat", "test_all.bat"])
def test_batch_files_use_crlf(name: str) -> None:
    """cmd.exe, LF satır sonlu .bat dosyalarında etiketleri/komutları bozuk okur → CRLF şart."""
    data = (ROOT / name).read_bytes()
    assert data.count(b"\n") == data.count(b"\r\n"), f"{name} CRLF satır sonu kullanmalı"
    assert data.isascii(), f"{name} yalnızca ASCII içermeli (kod sayfası sorunlarına karşı)"


def test_free_port_is_found() -> None:
    """run_demo.bat'ın kullandığı başlatıcı: dolu port atlanmalı."""
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        busy_port = busy.getsockname()[1]
        assert find_free_port(busy_port, 5) != busy_port
