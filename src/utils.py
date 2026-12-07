"""Ortak yardımcılar: yöntem listesi, görüntü yükleme, girdi doğrulama, ölçekleme.

Bu modül algoritmanın kendisini içermez; hem OpenCV sarmalayıcısı hem de bizim
implementasyonumuz aynı doğrulama kurallarını kullansın diye buradadır.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

# OpenCV'deki 6 yöntem. İsimleri metin olarak tutuyoruz; böylece bizim
# implementasyonumuz cv2 sabitlerine bağımlı olmaz.
METHODS: tuple[str, ...] = (
    "TM_SQDIFF",
    "TM_SQDIFF_NORMED",
    "TM_CCORR",
    "TM_CCORR_NORMED",
    "TM_CCOEFF",
    "TM_CCOEFF_NORMED",
)

NORMED_METHODS: tuple[str, ...] = ("TM_SQDIFF_NORMED", "TM_CCORR_NORMED", "TM_CCOEFF_NORMED")

METHOD_DESCRIPTIONS: dict[str, str] = {
    "TM_SQDIFF": "Kare farklar toplamı (en iyi = minimum)",
    "TM_SQDIFF_NORMED": "Normalize kare farklar (en iyi = minimum, 0..1)",
    "TM_CCORR": "Çapraz korelasyon (en iyi = maksimum)",
    "TM_CCORR_NORMED": "Normalize çapraz korelasyon (en iyi = maksimum, 0..1)",
    "TM_CCOEFF": "Korelasyon katsayısı / ortalaması çıkarılmış (en iyi = maksimum)",
    "TM_CCOEFF_NORMED": "Normalize korelasyon katsayısı (en iyi = maksimum, -1..1)",
}

IMAGE_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


class TemplateMatchingError(ValueError):
    """Kullanıcıya gösterilebilecek, Türkçe açıklamalı girdi hatası."""


def is_min_method(method: str) -> bool:
    """SQDIFF türlerinde skor bir *fark* olduğu için en iyi eşleşme minimumdur."""
    return method in ("TM_SQDIFF", "TM_SQDIFF_NORMED")


def check_method(method: str) -> None:
    """Yöntem adı geçerli değilse anlaşılır bir hata fırlatır."""
    if method not in METHODS:
        raise TemplateMatchingError(f"Bilinmeyen yöntem: '{method}'. Geçerli yöntemler: {', '.join(METHODS)}")


def validate_inputs(image: np.ndarray, template: np.ndarray) -> None:
    """Görüntü ve template'in eşleştirmeye uygun olup olmadığını kontrol eder.

    Kurallar OpenCV'nin `matchTemplate` ön koşullarıyla aynıdır; farkı, hatayı
    Türkçe ve açıklayıcı biçimde vermemizdir.
    """
    for name, arr in (("Görüntü", image), ("Template", template)):
        if arr is None:
            raise TemplateMatchingError(f"{name} yüklenemedi (boş / None).")
        if not isinstance(arr, np.ndarray):
            raise TemplateMatchingError(f"{name} bir NumPy dizisi olmalı.")
        if arr.size == 0:
            raise TemplateMatchingError(f"{name} boş (0 piksel).")
        if arr.ndim not in (2, 3):
            raise TemplateMatchingError(
                f"{name} 2 boyutlu (gri) veya 3 boyutlu (renkli) olmalı; şu an {arr.ndim} boyutlu."
            )
        if arr.ndim == 3 and arr.shape[2] not in (1, 3):
            raise TemplateMatchingError(f"{name} 1 veya 3 kanallı olmalı; şu an {arr.shape[2]} kanallı.")
        if arr.dtype not in (np.uint8, np.float32, np.float64):
            raise TemplateMatchingError(f"{name} tipi uint8, float32 veya float64 olmalı; şu an {arr.dtype}.")
        if arr.dtype != np.uint8 and not np.all(np.isfinite(arr)):
            raise TemplateMatchingError(f"{name} NaN veya sonsuz değer içeriyor.")

    if channels(image) != channels(template):
        raise TemplateMatchingError(
            f"Kanal sayıları uyuşmuyor: görüntü {channels(image)} kanallı, "
            f"template {channels(template)} kanallı. İkisi de gri veya ikisi de renkli olmalı."
        )
    ih, iw = image.shape[:2]
    th, tw = template.shape[:2]
    if th > ih or tw > iw:
        raise TemplateMatchingError(
            f"Template ({tw}x{th}) görüntüden ({iw}x{ih}) büyük olamaz. "
            "Daha küçük bir bölge seçin veya daha büyük bir görüntü kullanın."
        )


def channels(arr: np.ndarray) -> int:
    """Dizinin kanal sayısı (gri görüntü için 1)."""
    return 1 if arr.ndim == 2 else arr.shape[2]


def output_shape(image: np.ndarray, template: np.ndarray) -> tuple[int, int]:
    """Skor haritasının boyutu: (H - h + 1) x (W - w + 1)."""
    return image.shape[0] - template.shape[0] + 1, image.shape[1] - template.shape[1] + 1


def decode_image_bytes(data: bytes, mode: str = "color") -> np.ndarray:
    """Bellekteki dosya içeriğini (ör. web'den yüklenen) görüntüye çevirir."""
    flag = cv2.IMREAD_GRAYSCALE if mode == "gray" else cv2.IMREAD_COLOR
    buffer = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(buffer, flag) if buffer.size else None
    if image is None:
        raise TemplateMatchingError("Dosya bir görüntü olarak okunamadı (bozuk veya desteklenmeyen format).")
    return image


def load_image(path: str | Path, mode: str = "color") -> np.ndarray:
    """Diskten görüntü okur.

    `cv2.imread` Windows'ta Türkçe karakterli yollarda başarısız olabildiği için
    dosyayı byte olarak okuyup `cv2.imdecode` ile çözüyoruz.
    """
    path = Path(path)
    if not path.is_file():
        raise TemplateMatchingError(f"Dosya bulunamadı: {path}")
    return decode_image_bytes(path.read_bytes(), mode)


def save_image(path: str | Path, image: np.ndarray) -> None:
    """Görüntüyü diske yazar (Türkçe karakterli yollarda da çalışır)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix or ".png", image)
    if not ok:
        raise TemplateMatchingError(f"Görüntü kaydedilemedi: {path}")
    encoded.tofile(str(path))


def convert_mode(image: np.ndarray, mode: str) -> np.ndarray:
    """Görüntüyü 'gray' (tek kanal) veya 'color' (BGR, 3 kanal) moduna çevirir."""
    if mode == "gray":
        if image.ndim == 3 and image.shape[2] == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image if image.ndim == 2 else image[:, :, 0]
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image


def resize_max_side(image: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    """En uzun kenar `max_side`'ı aşıyorsa görüntüyü oranını koruyarak küçültür.

    Dönen ikinci değer uygulanan ölçek katsayısıdır (1.0 = değişmedi).
    """
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return image, 1.0
    scale = max_side / longest
    new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA), scale


def disable_power_throttling() -> bool:
    """Windows 11'in bu sürece uyguladığı güç kısmayı (EcoQoS) kapatır.

    Neden? Windows, pencere sahibi olmayan (konsoldan/arka planda çalışan)
    süreçleri birkaç saniyelik yoğun hesaplamadan sonra verimlilik moduna alıp
    ~6 kat yavaşlatabiliyor; ölçümlerimizde 0.22 s süren işlem 1.4 s'ye çıktı.
    Bu hem süre karşılaştırmasını bozar hem de canlı demoyu yavaşlatır.
    Windows dışındaki sistemlerde veya hata olursa sessizce False döner.
    """
    if sys.platform != "win32":
        return False
    try:
        import ctypes  # noqa: PLC0415 — yalnızca Windows'ta gerekli
        from ctypes import wintypes  # noqa: PLC0415

        class PowerThrottlingState(ctypes.Structure):
            _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        # ControlMask = EXECUTION_SPEED (1), StateMask = 0 → "hız kısma kapalı"
        state = PowerThrottlingState(1, 1, 0)
        process_power_throttling = 4  # PROCESS_INFORMATION_CLASS.ProcessPowerThrottling
        return bool(
            kernel32.SetProcessInformation(
                kernel32.GetCurrentProcess(), process_power_throttling, ctypes.byref(state), ctypes.sizeof(state)
            )
        )
    except (OSError, AttributeError):
        return False


def list_sample_images(folder: str | Path) -> list[Path]:
    """Klasördeki tüm görüntü dosyalarını (alt klasörler hariç) isim sırasıyla listeler.

    Kullanıcının `data/samples/` içine koyduğu fotoğraflar da otomatik listelenir.
    """
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
