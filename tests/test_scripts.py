"""Script testleri: her script geçici bir klasörde, küçük girdiyle hatasız çalışmalı.

Scriptler ayrı süreçte (subprocess) çalıştırılır, tıpkı kullanıcının komut
satırından çalıştırdığı gibi. Proje klasöründeki gerçek sonuçlara dokunulmaz.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.utils import load_image, save_image

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def run_script(name: str, *args: str) -> subprocess.CompletedProcess:
    result = subprocess.run(
        [sys.executable, str(SCRIPTS / name), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=600,
        cwd=ROOT,
    )
    assert result.returncode == 0, f"{name} başarısız:\n{result.stdout}\n{result.stderr}"
    assert "Traceback" not in result.stderr
    return result


@pytest.fixture(scope="module")
def tiny_samples(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """İki küçük sahne + template (Türkçe karakterli klasör adıyla)."""
    folder = tmp_path_factory.mktemp("örnek_şçğ") / "küçük örnekler"
    rng = np.random.default_rng(0)
    for name, (h, w), (y, x, th, tw) in (
        ("1_tekil_sahne.png", (90, 120), (30, 50, 24, 20)),
        ("4_kucuk_sahne.png", (48, 64), (10, 12, 12, 14)),
    ):
        image = cv2.GaussianBlur(rng.integers(0, 256, (h, w, 3), dtype=np.uint8), (5, 5), 0)
        save_image(folder / name, image)
        save_image(folder / "templates" / name, image[y : y + th, x : x + tw].copy())
    return folder


def test_generate_samples(tmp_path: Path) -> None:
    out = tmp_path / "çıktı klasörü"
    result = run_script("generate_samples.py", "--output-dir", str(out))
    assert "Örnekler kaydedildi" in result.stdout
    for name in ("1_tekil_sahne.png", "2_coklu_sahne.png", "3_dokulu_sahne.png", "4_kucuk_sahne.png"):
        assert load_image(out / name).ndim == 3
        assert load_image(out / "templates" / name).ndim == 3


def test_generate_samples_is_deterministic(tmp_path: Path) -> None:
    """Sabit tohum: üretilen dosyalar projedeki örneklerle piksel piksel aynı olmalı."""
    run_script("generate_samples.py", "--output-dir", str(tmp_path))
    for name in ("1_tekil_sahne.png", "4_kucuk_sahne.png"):
        assert np.array_equal(load_image(tmp_path / name), load_image(ROOT / "data" / "samples" / name))


def test_run_opencv_demo(tiny_samples: Path, tmp_path: Path) -> None:
    result = run_script(
        "run_opencv_demo.py", "--samples-dir", str(tiny_samples), "--output-dir", str(tmp_path), "--repeats", "1"
    )
    assert "Sonuçlar kaydedildi" in result.stdout
    assert (tmp_path / "opencv_sonuclari.csv").is_file()
    assert len(list(tmp_path.glob("1_tekil_sahne_TM_*.png"))) == 6
    assert len(list(tmp_path.glob("4_kucuk_sahne_TM_*.png"))) == 6


def test_run_comparison_and_build_docs(tiny_samples: Path, tmp_path: Path) -> None:
    out = tmp_path / "karşılaştırma"
    result = run_script(
        "run_comparison.py",
        "--samples-dir",
        str(tiny_samples),
        "--output-dir",
        str(out),
        "--repeats",
        "1",
        "--dpi",
        "60",
        "--no-docs",
    )
    for table in ("TABLO 1a", "TABLO 2", "TABLO 3", "TABLO 4", "TABLO 5"):
        assert table in result.stdout
    for name in (
        "karsilastirma.csv",
        "sablon_boyutu.csv",
        "dayaniklilik.csv",
        "ozet.json",
        "sure_karsilastirma.png",
        "naif_dogrudan_fft_opencv.png",
        "sablon_boyutu_sure.png",
        "hata_karsilastirma.png",
        "skor_haritalari.png",
    ):
        assert (out / name).is_file(), name
    summary = json.loads((out / "ozet.json").read_text(encoding="utf-8"))
    assert summary["comparisons"] == 2 * 2 * 6
    assert summary["same_location_direct"] == summary["comparisons"]
    assert summary["same_location_fft"] == summary["comparisons"]

    # Doküman üretimi: gerçek dokümanların kopyası üzerinde, tüm AUTO bölgeleri çözülmeli.
    sys.path.insert(0, str(SCRIPTS))
    from build_docs import DOCUMENTS, build  # noqa: PLC0415

    docs_root = tmp_path / "docs kopyası"
    for relative in DOCUMENTS:
        if (ROOT / relative).is_file():
            (docs_root / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / relative, docs_root / relative)
    build(out, docs_root=docs_root, materials=True)
    readme = (docs_root / "README.md").read_text(encoding="utf-8")
    assert "<!-- AUTO:" in readme
    assert (docs_root / "sunum_materyali" / "sonuc_tablosu.png").is_file()
    assert len(list((docs_root / "sunum_materyali" / "formuller").glob("*.png"))) == 10
