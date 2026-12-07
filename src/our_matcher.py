"""ÇIKTI 2 — Template Matching'in sıfırdan implementasyonu.

OpenCV'nin `cv2.matchTemplate` fonksiyonunun 6 yöntemini hiçbir hazır
korelasyon/eşleştirme/FFT fonksiyonu kullanmadan, yalnızca temel NumPy
aritmetiğiyle hesaplar. Üç sürüm vardır:

1. "naive"     `match_template_naive`     Eğitsel sürüm. Her pencere için formül
                                          iç içe döngülerle açıkça hesaplanır.
2. "optimized" `match_template_optimized` ΣT·I vektörize DOĞRUDAN toplamla,
                                          ΣI ve ΣI² kendi integral görüntümüzle.
3. "fft"       `match_template_fft`       OpenCV'nin CPU yolunun yöntemi: ΣT·I
                                          kendi yazdığımız FFT ile (korelasyon
                                          teoremi), ΣI ve ΣI² yine integral
                                          görüntüyle.

2 ve 3 aynı türetme kodunu (`_scores_from_correlation`) paylaşır; tek farkları
ΣT·I teriminin nasıl hesaplandığıdır. Bu, OpenCV'nin `templmatch.cpp`
dosyasındaki yapının aynısıdır: `crossCorr` (DFT ile ΣT·I) + `common_matchTemplate`
(integral görüntü + normalizasyon).

Notasyon: T = template (h x w), I = görüntüdeki aynı boyuttaki pencere,
n = h * w (piksel sayısı), C = kanal sayısı (gri: 1, renkli: 3).

Renkli görüntülerde OpenCV skorları kanallar üzerinden TOPLAR; biz de öyle
yapıyoruz (her Σ satır + sütun + kanal üzerinden alınır). CCOEFF'te ortalama her
kanal için ayrı çıkarılır — OpenCV'deki gibi.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .postprocess import find_all_matches, find_best_match  # noqa: F401  (ortak arayüz)
from .utils import check_method, output_shape, validate_inputs

# OpenCV'nin C kodunda kullandığı makine epsilon sabitleri.
FLT_EPSILON: float = float(np.finfo(np.float32).eps)  # ≈ 1.19e-07
DBL_EPSILON: float = float(np.finfo(np.float64).eps)  # ≈ 2.22e-16

VARIANTS: tuple[str, ...] = ("optimized", "fft", "naive")
VARIANT_LABELS: dict[str, str] = {
    "optimized": "Doğrudan toplam",
    "fft": "Kendi FFT'miz",
    "naive": "Naif (döngülü)",
}


# ---------------------------------------------------------------------------
# Ortak arayüz
# ---------------------------------------------------------------------------


def match_template(image: np.ndarray, template: np.ndarray, method: str, variant: str = "optimized") -> np.ndarray:
    """`cv2.matchTemplate` karşılığı. Skor haritasını (float64) döndürür.

    Args:
        image: Aranacak görüntü (H x W veya H x W x 3), uint8/float32/float64.
        template: Aranan parça (h x w veya h x w x 3), görüntüyle aynı kanal sayısında.
        method: "TM_SQDIFF", ..., "TM_CCOEFF_NORMED".
        variant: "optimized" (varsayılan), "fft" veya "naive".

    Returns:
        (H - h + 1) x (W - w + 1) boyutlu skor haritası.
    """
    if variant == "optimized":
        return match_template_optimized(image, template, method)
    if variant == "fft":
        return match_template_fft(image, template, method)
    if variant == "naive":
        return match_template_naive(image, template, method)
    raise ValueError(f"Bilinmeyen sürüm: '{variant}'. Geçerli sürümler: {', '.join(VARIANTS)}")


# ---------------------------------------------------------------------------
# Yapı taşları: düzlemler, integral görüntü, doğrudan korelasyon
# ---------------------------------------------------------------------------


def to_float_planes(arr: np.ndarray) -> np.ndarray:
    """Görüntüyü (C, H, W) düzeninde, bitişik (contiguous) float64 diziye çevirir.

    Neden kanal-önce düzen? Her kanal düzlemi bellekte bitişik olunca kayan
    pencere görünümleri önbellek dostu olur; ölçümlerimizde renkli görüntüde
    ~6 kat hız kazandırdı.
    """
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    return np.ascontiguousarray(arr.transpose(2, 0, 1))


def integral_image(plane: np.ndarray) -> np.ndarray:
    """Integral görüntü (summed-area table) — `cv2.integral` karşılığı.

    ii[y, x] = (0..y-1, 0..x-1) dikdörtgenindeki piksellerin toplamı.
    Başa bir satır ve bir sütun sıfır eklenir; böylece pencere toplamında
    kenar kontrolüne gerek kalmaz. Çıktı boyutu (H+1) x (W+1).

    Önce satırlar boyunca, sonra sütunlar boyunca kümülatif toplam almak,
    her pikselde "sol üst köşeye kadar olan toplam"ı verir.
    """
    plane = np.asarray(plane, dtype=np.float64)
    ii = np.zeros((plane.shape[0] + 1, plane.shape[1] + 1), dtype=np.float64)
    ii[1:, 1:] = np.cumsum(np.cumsum(plane, axis=0), axis=1)
    return ii


def window_sums(ii: np.ndarray, h: int, w: int) -> np.ndarray:
    """Integral görüntüden tüm h x w pencerelerin toplamını O(1)/pencere ile çıkarır.

    Bir pencerenin toplamı yalnızca 4 köşe değeriyle bulunur:
        S = ii[alt-sağ] - ii[üst-sağ] - ii[alt-sol] + ii[üst-sol]
    Dilimleme (slicing) ile bu işlem tüm pencereler için tek seferde yapılır.
    Pencere boyutu ne olursa olsun maliyet sabittir — hızın kaynağı budur.
    """
    return ii[h:, w:] - ii[:-h, w:] - ii[h:, :-w] + ii[:-h, :-w]


def cross_correlation(image_planes: np.ndarray, template_planes: np.ndarray) -> np.ndarray:
    """Tüm pencereler için ΣT·I (kanallar üzerinden toplanmış) — vektörize doğrudan toplam.

    Strateji: template'in her (kanal, satır) çifti için, görüntünün ilgili
    şeridi üzerinde w genişliğinde kayan pencere *görünümü* oluşturulur ve
    template satırıyla `einsum` ile iç çarpım alınır:

        R[i, j] += Σ_k  I[c, i + dy, j + k] * T[c, dy, k]

    `sliding_window_view` veri KOPYALAMAZ (yalnızca adım/stride bilgisini
    değiştirir), bu yüzden ek bellek sadece çıktı boyutu kadardır. Ölçümde
    piksel piksel "shift-and-accumulate" yaklaşımından 4-20 kat hızlı çıktı.
    Maliyet: O(çıktı_pikseli · template_pikseli).
    """
    channels_count, height, width = image_planes.shape
    _, h, w = template_planes.shape
    out_h, out_w = height - h + 1, width - w + 1
    result = np.zeros((out_h, out_w), dtype=np.float64)
    for c in range(channels_count):
        for dy in range(h):
            strip = image_planes[c, dy : dy + out_h, :]  # (out_h, W)
            windows = sliding_window_view(strip, w, axis=1)  # (out_h, out_w, w) — görünüm
            result += np.einsum("ijk,k->ij", windows, template_planes[c, dy])
    return result


# ---------------------------------------------------------------------------
# Kendi FFT'miz (iteratif radix-2 Cooley–Tukey)
# ---------------------------------------------------------------------------


def next_power_of_two(n: int) -> int:
    """n'den büyük veya eşit en küçük 2'nin kuvveti (radix-2 FFT bunu ister)."""
    power = 1
    while power < n:
        power *= 2
    return power


def bit_reversed_indices(n: int) -> np.ndarray:
    """0..n-1 indekslerinin bitleri ters çevrilmiş sırası (n = 2^k).

    Örnek n = 8:  0 1 2 3 4 5 6 7  →  0 4 2 6 1 5 3 7
    (3 = 011₂ ters çevrilince 110₂ = 6). İteratif FFT, girdiyi bu sıraya dizince
    kelebek (butterfly) işlemlerini yerinde ve sırayla yapabilir.
    """
    bits = n.bit_length() - 1
    indices = np.arange(n)
    reversed_indices = np.zeros(n, dtype=np.int64)
    for b in range(bits):
        reversed_indices |= ((indices >> b) & 1) << (bits - 1 - b)
    return reversed_indices


def fft1d(x: np.ndarray, inverse: bool = False) -> np.ndarray:
    """Son eksen boyunca 1B ayrık Fourier dönüşümü — iteratif radix-2 Cooley–Tukey.

    DFT tanımı: X[k] = Σ_n x[n] · e^(−2πi·k·n/N). Doğrudan hesap O(N²)'dir.
    Cooley–Tukey fikri: N noktalı DFT = çift indisli N/2'lik DFT + (dönme
    çarpanı ×) tek indisli N/2'lik DFT. Bunu log₂N kez tekrarlamak O(N log N) eder.

    İteratif uygulama:
      1. Girdiyi bit-ters sıraya diz.
      2. Blok boyu 2, 4, 8, ..., N için her blokta "kelebek" uygula:
             üst = a + w·b,   alt = a − w·b,   w = e^(∓2πi·k/blok)
    Tüm bloklar ve öndeki eksenler (ör. görüntünün satırları) NumPy ile aynı
    anda işlenir; Python döngüsü yalnızca log₂N aşama kadardır.

    Args:
        x: Son ekseninin uzunluğu 2'nin kuvveti olan dizi.
        inverse: True ise ters dönüşüm (işaret + ve sonuç N'e bölünür).
    """
    x = np.asarray(x, dtype=np.complex128)
    n = x.shape[-1]
    if n & (n - 1):
        raise ValueError(f"FFT uzunluğu 2'nin kuvveti olmalı; {n} verildi.")
    lead_shape = x.shape[:-1]
    x = x[..., bit_reversed_indices(n)]  # 1. adım: bit-ters sıra (kopya, bitişik)
    out = np.empty_like(x)  # her aşamada x → out yazılır, sonra rolleri değişir
    product = np.empty((*lead_shape, n // 2), dtype=np.complex128)  # w·b ara sonucu
    sign = 1.0 if inverse else -1.0
    block = 2
    while block <= n:
        half = block // 2
        twiddle = np.exp(sign * 2j * np.pi * np.arange(half) / block)  # dönme çarpanları
        src = x.reshape(*lead_shape, n // block, 2, half)  # her blok: [a yarısı | b yarısı]
        dst = out.reshape(*lead_shape, n // block, 2, half)
        wb = product.reshape(*lead_shape, n // block, half)
        np.multiply(src[..., 1, :], twiddle, out=wb)  # w·b
        np.add(src[..., 0, :], wb, out=dst[..., 0, :])  # üst = a + w·b
        np.subtract(src[..., 0, :], wb, out=dst[..., 1, :])  # alt = a − w·b
        x, out = out, x
        block *= 2
    return x / n if inverse else x


def fft2d(a: np.ndarray, inverse: bool = False) -> np.ndarray:
    """Son iki eksen boyunca 2B FFT: önce her satıra, sonra her sütuna 1B FFT.

    2B DFT ayrıştırılabilir (separable) olduğu için satır-sütun ayrı ayrı
    dönüştürülebilir. Öndeki eksenler (ör. kanallar) toplu işlenir.
    """
    rows_done = _fft_rows_in_chunks(a, inverse)
    columns = np.ascontiguousarray(rows_done.swapaxes(-1, -2))  # sütunları satır yap
    return _fft_rows_in_chunks(columns, inverse).swapaxes(-1, -2)


def _fft_rows_in_chunks(a: np.ndarray, inverse: bool) -> np.ndarray:
    """Her satıra 1B FFT uygular; satırları işlemci önbelleğine sığan gruplar halinde işler.

    FFT'nin her aşaması tüm diziyi bir kez tarar. Dizi önbellekten büyükse her
    aşama ana bellekten okumak zorunda kalır. ~0.5 MB'lık gruplar önbellekte kalır;
    ölçümümüzde 512x1024 dizide satır geçişi 116 ms'den 40 ms'ye indi. Sonuç aynıdır.
    """
    length = a.shape[-1]
    flat = np.asarray(a, dtype=np.complex128).reshape(-1, length)
    out = np.empty_like(flat)
    rows_per_chunk = max(1, 32768 // length)  # 32768 karmaşık sayı ≈ 0.5 MB
    for start in range(0, flat.shape[0], rows_per_chunk):
        out[start : start + rows_per_chunk] = fft1d(flat[start : start + rows_per_chunk], inverse)
    return out.reshape(a.shape)


def cross_correlation_fft(image_planes: np.ndarray, template_planes: np.ndarray) -> np.ndarray:
    """ΣT·I terimini kendi FFT'mizle hesaplar (korelasyon teoremi).

    Korelasyon teoremi:  I ⋆ T = F⁻¹( F(I) · conj(F(T)) )
    Uzayda kaydırarak toplama, frekans uzayında tek bir eleman-eleman çarpıma
    dönüşür. Maliyet O(N log N); template boyutundan neredeyse bağımsızdır.

    Sıfır doldurma (padding) iki sebeple gerekir:
      1. Radix-2 FFT uzunluğun 2'nin kuvveti olmasını ister → P ≥ H, Q ≥ W.
      2. Eleman-eleman çarpım için template, görüntüyle AYNI boyutta olmalı →
         template sol üst köşeye yerleştirilip kalanı sıfırla doldurulur.
    DFT'nin korelasyonu dairesel (cyclic) olduğundan sonuç kenarlarda "sarar";
    ama geçerli bölgedeki (y ≤ H−h, x ≤ W−w) her pencere görüntünün içinde
    kaldığı için o bölgede sarma oluşmaz. Sadece o bölgeyi alıyoruz.

    Hız hilesi — iki gerçek sinyali tek FFT'ye paketleme: görüntü ve template
    gerçek sayılardır. z = I + i·T karmaşık dizisinin tek bir FFT'sinden ikisinin
    spektrumu da simetriyle ayrılır (Z⁻ = Z'nin (−k) indisli elemanı):
        F(I) = (Z + conj(Z⁻)) / 2        F(T) = (Z − conj(Z⁻)) / (2i)
    Böylece 3 yerine 2 adet 2B FFT yeterli olur.

    Kanallar: Fourier dönüşümü doğrusal olduğundan kanalların spektrum
    çarpımları toplanıp TEK bir ters FFT alınır (OpenCV de kanalları toplar).
    """
    channels_count, height, width = image_planes.shape
    _, h, w = template_planes.shape
    padded_h, padded_w = next_power_of_two(height), next_power_of_two(width)

    # Sıfır doldurma + paketleme: gerçek kısım = görüntü, sanal kısım = template.
    packed = np.zeros((channels_count, padded_h, padded_w), dtype=np.complex128)
    packed.real[:, :height, :width] = image_planes
    packed.imag[:, :h, :w] = template_planes

    z = fft2d(packed)
    # Z⁻[k1, k2] = Z[(−k1) mod P, (−k2) mod Q]: ters çevir ve bir adım kaydır.
    z_neg = np.roll(z[:, ::-1, ::-1], shift=(1, 1), axis=(1, 2))
    image_spectrum = (z + np.conj(z_neg)) / 2
    template_spectrum = (z - np.conj(z_neg)) / 2j

    spectrum = np.sum(image_spectrum * np.conj(template_spectrum), axis=0)  # korelasyon teoremi
    correlation = fft2d(spectrum, inverse=True).real
    return correlation[: height - h + 1, : width - w + 1]


# ---------------------------------------------------------------------------
# Normalizasyon (OpenCV kenar durum kuralları)
# ---------------------------------------------------------------------------


def apply_normalization(
    numerator: np.ndarray,
    window_energy: np.ndarray,
    window_sqsum: np.ndarray,
    template_norm: float,
    method: str,
) -> np.ndarray:
    """Normalize yöntemlerde bölme işlemi — OpenCV'nin kenar durum kurallarıyla.

    OpenCV `common_matchTemplate` içindeki mantığın birebir karşılığı:

        diff2 = max(pencere_enerjisi, 0)
        diff2 <= min(0.5, 10·FLT_EPSILON·ΣI²)  ise  payda = 0   (yuvarlama koruması)
        değilse                                     payda = sqrt(diff2) · ||T||

        |pay| < payda          → skor = pay / payda           (normal durum)
        |pay| < 1.125·payda    → skor = ±1                    (yuvarlama taşması kırpılır)
        aksi halde             → skor = 0  (SQDIFF_NORMED'de 1)

    Böylece düz (tek renk) bölgelerde payda ~0 olduğunda NaN/inf ASLA oluşmaz.

    Args:
        numerator: Pay (SQDIFF için Σ(T-I)², CCORR için ΣTI, CCOEFF için ΣT'I').
        window_energy: Pencere enerjisi (ΣI² veya CCOEFF_NORMED'de ΣI'²).
        window_sqsum: Ham ΣI² (eşik kontrolünde kullanılır).
        template_norm: sqrt(ΣT²) veya CCOEFF_NORMED'de sqrt(ΣT'²).
        method: Normalize yöntem adı.
    """
    numerator = np.asarray(numerator, dtype=np.float64)
    diff2 = np.maximum(window_energy, 0.0)
    too_small = diff2 <= np.minimum(0.5, 10.0 * FLT_EPSILON * window_sqsum)
    denominator = np.where(too_small, 0.0, np.sqrt(diff2) * template_norm)

    abs_num = np.abs(numerator)
    safe_denominator = np.where(denominator > 0, denominator, 1.0)  # bölme uyarısını önler
    fallback = 1.0 if method == "TM_SQDIFF_NORMED" else 0.0
    return np.where(
        abs_num < denominator,
        numerator / safe_denominator,
        np.where(abs_num < denominator * 1.125, np.where(numerator > 0, 1.0, -1.0), fallback),
    )


def _template_is_flat(template_planes: np.ndarray) -> bool:
    """Template'in varyansı (kanallar toplamı) ~0 mı? (OpenCV: templNorm < DBL_EPSILON)

    Düz template'te CCOEFF_NORMED tanımsızdır (0/0); OpenCV bu durumda tüm
    haritayı 1 yapar. Biz de aynısını yapıyoruz.
    """
    centered = template_planes - template_planes.mean(axis=(1, 2), keepdims=True)
    n = template_planes.shape[1] * template_planes.shape[2]
    return float(np.sum(centered**2)) / n < DBL_EPSILON


# ---------------------------------------------------------------------------
# Optimize sürümler (doğrudan toplam ve FFT) — ortak türetme
# ---------------------------------------------------------------------------


def match_template_optimized(image: np.ndarray, template: np.ndarray, method: str) -> np.ndarray:
    """ΣT·I'yı vektörize doğrudan toplamla hesaplayan hızlı sürüm."""
    return _scores_from_correlation(image, template, method, cross_correlation)


def match_template_fft(image: np.ndarray, template: np.ndarray, method: str) -> np.ndarray:
    """ΣT·I'yı kendi FFT'mizle hesaplayan sürüm — OpenCV'nin CPU yolunun yöntemi."""
    return _scores_from_correlation(image, template, method, cross_correlation_fft)


def _scores_from_correlation(image: np.ndarray, template: np.ndarray, method: str, correlate) -> np.ndarray:
    """OpenCV'nin `common_matchTemplate` mantığı: 6 yöntemi 3 temel terimden türetir.

    Adımlar:
      1. ΣT·I        → `correlate` (doğrudan toplam veya FFT)
      2. ΣI, ΣI²     → kendi integral görüntümüzden O(1)/pencere
      3. ΣT, ΣT²     → template için bir kez hesaplanır
      4. Yöntem formülü bu terimlerden türetilir:
           SQDIFF      = ΣI² − 2·ΣTI + ΣT²
           CCOEFF pay  = ΣT'I' = ΣTI − Σ_c ortalama(T_c)·ΣI_c
           ΣI'²        = ΣI² − Σ_c (ΣI_c)² / n
    """
    check_method(method)
    validate_inputs(image, template)

    img = to_float_planes(image)
    tpl = to_float_planes(template)
    channels_count, h, w = tpl.shape
    n = h * w

    if method == "TM_CCOEFF_NORMED" and _template_is_flat(tpl):
        return np.ones(output_shape(image, template), dtype=np.float64)

    cross = correlate(img, tpl)  # ΣT·I
    if method == "TM_CCORR":
        return cross

    # Pencere toplamları: her kanal için ΣI_c, tüm kanallar için ΣI².
    window_sum_per_channel = [window_sums(integral_image(img[c]), h, w) for c in range(channels_count)]
    window_sqsum = sum(window_sums(integral_image(img[c] ** 2), h, w) for c in range(channels_count))

    template_mean = tpl.mean(axis=(1, 2))  # her kanalın ortalaması
    template_sqsum = float(np.sum(tpl**2))  # ΣT²

    if method in ("TM_SQDIFF", "TM_SQDIFF_NORMED"):
        # Açılım: Σ(T−I)² = ΣI² − 2ΣTI + ΣT². Yuvarlamayla negatife düşerse 0'a kırp.
        numerator = np.maximum(window_sqsum - 2.0 * cross + template_sqsum, 0.0)
        if method == "TM_SQDIFF":
            return numerator
        return apply_normalization(numerator, window_sqsum, window_sqsum, np.sqrt(template_sqsum), method)

    if method == "TM_CCORR_NORMED":
        return apply_normalization(cross, window_sqsum, window_sqsum, np.sqrt(template_sqsum), method)

    # CCOEFF türleri: ortalaması çıkarılmış korelasyon.
    # ΣT'I' = Σ(T − T̄)(I − Ī) = ΣTI − T̄·ΣI   (kanal başına T̄, sonra toplam)
    numerator = cross.copy()
    for c in range(channels_count):
        numerator -= template_mean[c] * window_sum_per_channel[c]
    if method == "TM_CCOEFF":
        return numerator

    # ΣI'² = ΣI² − (ΣI)²/n  (kanal başına), ΣT'² = ΣT² − n·T̄²
    window_energy = window_sqsum - sum(s**2 for s in window_sum_per_channel) / n
    template_centered_sqsum = template_sqsum - n * float(np.sum(template_mean**2))
    return apply_normalization(
        numerator, window_energy, window_sqsum, np.sqrt(max(template_centered_sqsum, 0.0)), method
    )


# ---------------------------------------------------------------------------
# Naif (eğitsel) sürüm
# ---------------------------------------------------------------------------


def match_template_naive(image: np.ndarray, template: np.ndarray, method: str) -> np.ndarray:
    """Formülü her pencere için doğrudan uygulayan eğitsel sürüm.

    Template görüntü üzerinde sol üstten başlayıp piksel piksel kaydırılır;
    her konumda (y, x) template ile altındaki pencere karşılaştırılır.
    Karmaşıklık O(çıktı_pikseli · template_pikseli) — sadece küçük görüntüler için.
    """
    check_method(method)
    validate_inputs(image, template)

    # (H, W, C) düzeninde float64: pencere[y:y+h, x:x+w] ifadesi okunaklı kalsın.
    img = np.asarray(image, dtype=np.float64)
    tpl = np.asarray(template, dtype=np.float64)
    if img.ndim == 2:
        img, tpl = img[:, :, None], tpl[:, :, None]

    h, w = tpl.shape[:2]
    out_h, out_w = output_shape(image, template)

    if method == "TM_CCOEFF_NORMED" and _template_is_flat(to_float_planes(template)):
        return np.ones((out_h, out_w), dtype=np.float64)

    # Template'e ait sabit terimler (döngü dışında bir kez).
    tpl_centered = tpl - tpl.mean(axis=(0, 1))  # T' = T − ortalama(T), kanal başına
    tpl_norm = np.sqrt(np.sum(tpl**2))  # sqrt(ΣT²)
    tpl_centered_norm = np.sqrt(np.sum(tpl_centered**2))  # sqrt(ΣT'²)

    numerator = np.zeros((out_h, out_w))  # formülün payı
    window_energy = np.zeros((out_h, out_w))  # paydadaki pencere terimi
    window_sqsum = np.zeros((out_h, out_w))  # ΣI² (kenar durum kontrolü için)

    for y in range(out_h):
        for x in range(out_w):
            window = img[y : y + h, x : x + w]  # I: template altındaki pencere

            if method in ("TM_SQDIFF", "TM_SQDIFF_NORMED"):
                numerator[y, x] = np.sum((tpl - window) ** 2)  # Σ(T − I)²
            elif method in ("TM_CCORR", "TM_CCORR_NORMED"):
                numerator[y, x] = np.sum(tpl * window)  # Σ(T · I)
            else:
                window_centered = window - window.mean(axis=(0, 1))  # I' = I − ortalama(I)
                numerator[y, x] = np.sum(tpl_centered * window_centered)  # Σ(T' · I')
                window_energy[y, x] = np.sum(window_centered**2)  # ΣI'²

            window_sqsum[y, x] = np.sum(window**2)  # ΣI²

    if method in ("TM_SQDIFF", "TM_CCORR", "TM_CCOEFF"):
        return numerator

    # Normalize yöntemler: pay / sqrt(ΣT² · ΣI²) veya pay / sqrt(ΣT'² · ΣI'²).
    # Bölme, optimize sürümle aynı kenar durum kurallarını kullanır.
    if method == "TM_CCOEFF_NORMED":
        return apply_normalization(numerator, window_energy, window_sqsum, tpl_centered_norm, method)
    return apply_normalization(numerator, window_sqsum, window_sqsum, tpl_norm, method)


def estimate_naive_seconds(image_shape: tuple[int, ...], template_shape: tuple[int, ...]) -> float:
    """Naif sürümün yaklaşık süresi (saniye) — arayüzde donmayı önlemek için.

    Her pencere için sabit bir Python/NumPy maliyeti (~12 µs) ve piksel başına
    küçük bir hesap maliyeti varsayan, ölçümle kalibre edilmiş kaba ve temkinli
    bir tahmindir (160x120 görüntü + 45x45 template'te ölçülen: 8-16 µs/pencere).
    """
    out_h = image_shape[0] - template_shape[0] + 1
    out_w = image_shape[1] - template_shape[1] + 1
    channels_count = image_shape[2] if len(image_shape) == 3 else 1
    template_pixels = template_shape[0] * template_shape[1] * channels_count
    windows = max(out_h, 0) * max(out_w, 0)
    return windows * (12e-6 + template_pixels * 2e-9)
