"""Kütüphane sınırı testi: algoritmanın özünde hazır fonksiyon kullanılmadığını kanıtlar.

`our_matcher.py` ve `postprocess.py` dosyaları AST (soyut sözdizimi ağacı) ile
taranır. Yorum ve docstring'ler koda dahil olmadığı için sayılmaz; yalnızca
gerçek import ve çağrılar denetlenir.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CHECKED_FILES = [ROOT / "src" / "our_matcher.py", ROOT / "src" / "postprocess.py"]

FORBIDDEN_MODULES = ("cv2", "scipy", "skimage", "numpy.fft", "pyfftw", "torch", "tensorflow")
# Modül adından bağımsız olarak yasak olan nitelik zincirleri (np.fft.fft, numpy.correlate, ...)
FORBIDDEN_ATTRIBUTES = ("fft", "correlate", "convolve", "matchTemplate", "minMaxLoc", "filter2D", "dft")


def _dotted_name(node: ast.AST) -> str:
    """`np.fft.fft` gibi nitelik zincirini metne çevirir."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def find_violations(source: str) -> list[str]:
    tree = ast.parse(source)
    violations = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in FORBIDDEN_MODULES or alias.name in FORBIDDEN_MODULES:
                    violations.append(f"satır {node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module.split(".")[0] in FORBIDDEN_MODULES or module in FORBIDDEN_MODULES:
                violations.append(f"satır {node.lineno}: from {module} import ...")
            for alias in node.names:
                if alias.name in FORBIDDEN_ATTRIBUTES:
                    violations.append(f"satır {node.lineno}: from {module} import {alias.name}")
        elif isinstance(node, ast.Attribute):
            name = _dotted_name(node)
            root = name.split(".")[0]
            # yalnızca modül nitelikleri: np.fft, numpy.correlate vb. (kendi fonksiyonlarımız ast.Name'dir)
            if root in ("np", "numpy", "cv2", "scipy") and node.attr in FORBIDDEN_ATTRIBUTES:
                violations.append(f"satır {node.lineno}: {name}")
    return violations


@pytest.mark.parametrize("path", CHECKED_FILES, ids=lambda p: p.name)
def test_no_forbidden_library_calls(path: Path) -> None:
    violations = find_violations(path.read_text(encoding="utf-8"))
    assert not violations, f"{path.name} yasak kullanım içeriyor:\n" + "\n".join(violations)


@pytest.mark.parametrize(
    "snippet",
    [
        "import cv2",
        "import scipy.signal",
        "from scipy import ndimage",
        "from skimage.feature import match_template",
        "import numpy as np\nnp.fft.fft2([1])",
        "import numpy as np\nnp.correlate([1], [1])",
        "import numpy\nnumpy.convolve([1], [1])",
        "from numpy.fft import fft",
        "from numpy import correlate",
    ],
)
def test_detector_catches_violations(snippet: str) -> None:
    """Denetleyicinin kendisi de çalışıyor mu? Bilinen ihlalleri yakalamalı."""
    assert find_violations(snippet)


def test_docstrings_and_own_functions_are_allowed() -> None:
    """Docstring'deki 'cv2.matchTemplate' ve kendi fft1d fonksiyonumuz ihlal sayılmaz."""
    source = '"""cv2.matchTemplate ve np.fft karşılığı."""\ndef fft1d(x):\n    return x\ny = fft1d(1)\n'
    assert find_violations(source) == []
