# Template Matching: OpenCV ve Sıfırdan Implementasyon

"Bilgisayarlı Görmenin Temelleri" dersi projesi. Konu **Template Matching**: büyük bir görüntüde küçük bir parçanın (template) nerede olduğunu bulmak.

| Çıktı | İçerik | Nerede |
|---|---|---|
| **Çıktı 1** | OpenCV implementasyonu: `cv2.matchTemplate` + `cv2.minMaxLoc`, 6 yöntem | `src/opencv_matcher.py`, `scripts/run_opencv_demo.py` → `results/opencv/` |
| **Çıktı 2** | OpenCV'nin yönteminin **sıfırdan** implementasyonu: naif, doğrudan toplam ve **kendi FFT'miz** + OpenCV ile karşılaştırma | `src/our_matcher.py`, `src/postprocess.py`, `scripts/run_comparison.py` → `results/comparison/` |
| **Canlı demo** | Yan yana karşılaştırma, çoklu eşleşme, hız, dayanıklılık, algoritma anlatımı | `app.py` (Streamlit, internetsiz) + `ui/` (tema ve bileşenler) |

![Canlı karşılaştırma](docs/img/1920x1080_1_canli.png)

| Altı yöntem ve hız | Sunum modu (1280×720) |
|---|---|
| ![Altı yöntem](docs/img/1920x1080_3_alti_yontem.png) | ![Sunum modu](docs/img/1280x720_7_sunum_modu.png) |

Arayüzün tasarım kararları (renk, tipografi, boşluk, bileşenler): [`docs/TASARIM.md`](docs/TASARIM.md). Yeniden tasarımdan önceki ekran görüntüleri `docs/img/oncesi/` altında.

---

## Hızlı başlangıç (Windows)

1. **`setup.bat`** dosyasına çift tıklayın (bir kez). Python 3.10–3.13'ü bulur, `.venv` sanal ortamını kurar ve bağımlılıkları yükler. İnternet varsa internetten, yoksa projedeki `wheels/` klasöründen **internetsiz** kurar.
2. **`run_demo.bat`** dosyasına çift tıklayın. Boş bir port seçer (8501 doluysa 8502, …) ve tarayıcıyı kendiliğinden açar. İnternet gerekmez.
3. (İsteğe bağlı) **`test_all.bat`**: kod kalitesi + tüm testler. Sonunda `TUM TESTLER GECTI` yazar.

| Komut | Ne yapar |
|---|---|
| `.venv\Scripts\python scripts\run_opencv_demo.py` | Çıktı 1 → `results/opencv/` |
| `.venv\Scripts\python scripts\run_comparison.py` | Çıktı 2 raporu → `results/comparison/` (~2 dk). Bitince dokümanlardaki sayıları ve `sunum_materyali/` klasörünü kendiliğinden günceller |
| `.venv\Scripts\python -m pytest` | Tüm testler |
| `.venv\Scripts\python scripts\generate_samples.py` | Sentetik örnekleri yeniden üretir |

**Kendi fotoğrafınız:** Görüntüyü `data/samples/` klasörüne koyun, demo onu otomatik olarak listeler. Template'i demoda fareyle seçin ya da aynı isimle `data/samples/templates/` altına koyun.

---

## Klasör yapısı

```
BilgisayarliGormeProje/
├── app.py                     # Streamlit web demo (5 sekme)
├── src/
│   ├── our_matcher.py         # ÇIKTI 2: naif + doğrudan toplam + kendi FFT'miz, 6 yöntem
│   ├── opencv_matcher.py      # ÇIKTI 1: OpenCV sarmalayıcısı (aynı arayüz)
│   ├── postprocess.py         # kendi minMaxLoc, eşikleme, NMS
│   ├── compare.py             # metrikler: fark, IoU, süre
│   ├── robustness.py          # dayanıklılık deneyi (demo + rapor ortak)
│   ├── visualize.py           # kutu, ısı haritası, yan yana görüntü
│   └── utils.py               # yükleme (Türkçe yol uyumlu), doğrulama, ölçekleme
├── scripts/
│   ├── run_opencv_demo.py     # Çıktı 1
│   ├── run_comparison.py      # Çıktı 2: tablolar + CSV + JSON + grafikler
│   ├── build_docs.py          # dokümanlardaki sayıları/satır numaralarını otomatik yazar
│   ├── generate_samples.py    # sentetik örnekler
│   ├── import_real_photos.py  # gerçek fotoğrafların nereden kesildiği (bir kez çalıştı)
│   └── demo_launcher.py       # boş port + tarayıcı açma (run_demo.bat kullanır)
├── data/samples/              # 4 sentetik + 4 gerçek fotoğraf, templates/, LISANSLAR.md
├── ui/                        # demonun görünüm katmanı: theme.py (belirteçler, CSS), components.py, icons.py
├── static/                    # gömülü fontlar (IBM Plex, OFL) ve ikonlar (Lucide, ISC) — internetsiz
├── tests/                     # birim, kütüphane sınırı, internetsiz, script, AppTest, arayüz, E2E
├── docs/                      # SUNUM_NOTLARI.md, DEMO_SENARYOSU.md, TASARIM.md, img/
├── sunum_materyali/           # slaytlara konacak grafikler, tablolar, formüller, SLAYT_ICERIKLERI.md
├── wheels/                    # internetsiz kurulum paketleri (Python 3.10–3.13, Windows)
└── setup.bat · run_demo.bat · test_all.bat · requirements*.txt · pyproject.toml
```

`our_matcher` ve `opencv_matcher` aynı arayüzü sunar: `match_template`, `find_best_match`, `find_all_matches`. Demo iki tarafı da aynı kodla çağırır.

---

## Algoritma

OpenCV dokümantasyonundaki formüllerin birebir aynısı (T: template, I: pencere, n = w·h):

| Yöntem | Formül | En iyi |
|---|---|---|
| TM_SQDIFF | Σ(T − I)² | min |
| TM_SQDIFF_NORMED | Σ(T − I)² / √(ΣT² · ΣI²) | min |
| TM_CCORR | Σ(T · I) | max |
| TM_CCORR_NORMED | Σ(T · I) / √(ΣT² · ΣI²) | max |
| TM_CCOEFF | Σ(T′ · I′), T′ = T − T̄, I′ = I − Ī | max |
| TM_CCOEFF_NORMED | Σ(T′ · I′) / √(ΣT′² · ΣI′²) | max |

**OpenCV ne yapıyor?** `templmatch.cpp` kaynak kodu (4.x) iki adımdan oluşur:
1. `crossCorr`: ΣT·I terimi. CPU'da **her zaman** blok blok **DFT** ile hesaplanır (blok boyu ≈ 4.5 × template, en az 256). Doğrudan hesap yalnızca OpenCL yolunda, iki template boyutu da 18'den küçükken kullanılır.
2. `common_matchTemplate`: ΣI ve ΣI² integral görüntüden okunur, 6 yöntem bu üç terimden türetilir ve normalizasyonda düz bölgeler için özel kurallar uygulanır.

**Bizim üç sürümümüz** (`variant` parametresi):

| Sürüm | ΣT·I nasıl hesaplanıyor | Karmaşıklık |
|---|---|---|
| `naive` | Her pencere için formül iç içe döngüyle (eğitsel) | O(N · n) |
| `optimized` | Vektörize doğrudan toplam (`sliding_window_view` + `einsum`, kopyasız) | O(N · n) |
| `fft` | **Kendi yazdığımız** iteratif radix-2 Cooley–Tukey FFT + korelasyon teoremi | O(N log N) |

`optimized` ve `fft` aynı türetme kodunu (OpenCV'nin `common_matchTemplate` karşılığı) ve aynı kenar durum kurallarını kullanır. Kendi integral görüntümüz, minMaxLoc'umuz ve NMS'imiz de var.

**Kütüphane sınırı:** Hoca temel algoritmanın hazır fonksiyonsuz yazılmasını istedi. Bu yüzden FFT'yi de kendimiz yazdık. `our_matcher.py` ve `postprocess.py` dosyalarında `cv2`, `scipy`, `skimage`, `np.fft`, `np.correlate` ve `np.convolve` **yok**. Bunu bir test (`tests/test_library_limits.py`) dosyaları AST ile tarayarak otomatik olarak kanıtlıyor. OpenCV yalnızca okuma/yazma, renk dönüşümü, resize ve çizim için kullanılıyor.

---

## Sonuçlar

<!-- AUTO:rapor_bilgisi -->Bu sayılar `scripts/run_comparison.py` çalıştırmasından (07.12.2026 23:55, süre ölçümü: 1 ısınma + 3 tekrar, medyan) `scripts/build_docs.py` ile otomatik yazıldı.<!-- /AUTO -->

**Doğruluk:** <!-- AUTO:sahne_sayisi -->8<!-- /AUTO --> sahne × gri/renkli × 6 yöntem = <!-- AUTO:karsilastirma_sayisi -->96<!-- /AUTO --> karşılaştırmada en iyi konum OpenCV ile aynı: doğrudan toplam **<!-- AUTO:konum_dogrudan -->96/96<!-- /AUTO -->**, kendi FFT'miz **<!-- AUTO:konum_fft -->96/96<!-- /AUTO -->**.
<!-- AUTO:tablo_dogruluk -->
| Yöntem | En kötü göreli hata (doğrudan) | En kötü göreli hata (FFT) | Konum aynı (doğrudan) | Konum aynı (FFT) |
|---|---|---|---|---|
| TM_SQDIFF | 5.7e-08 | 5.7e-08 | 16/16 | 16/16 |
| TM_SQDIFF_NORMED | 5.4e-08 | 5.4e-08 | 16/16 | 16/16 |
| TM_CCORR | 5.8e-07 | 5.8e-07 | 16/16 | 16/16 |
| TM_CCORR_NORMED | 2.4e-06 | 2.4e-06 | 16/16 | 16/16 |
| TM_CCOEFF | 2.1e-05 | 2.1e-05 | 16/16 | 16/16 |
| TM_CCOEFF_NORMED | 2.3e-05 | 2.3e-05 | 16/16 | 16/16 |
<!-- /AUTO -->
*Göreli hata = max |R_OpenCV − R_bizim| / skor ölçeği. Farkın kaynağı OpenCV'nin float32, bizim float64 hesaplamamız.*

**Süre**, <!-- AUTO:ana_sahne -->`1_tekil_sahne.png` (640×480, template 73×73)<!-- /AUTO -->:
<!-- AUTO:tablo_sure -->
| Yöntem | OpenCV gri | Doğrudan gri | FFT gri | OpenCV renkli | Doğrudan renkli | FFT renkli |
|---|---|---|---|---|---|---|
| TM_SQDIFF | 6.41 ms | 222 ms | 232 ms | 17.8 ms | 701 ms | 471 ms |
| TM_SQDIFF_NORMED | 7.14 ms | 242 ms | 218 ms | 18.4 ms | 692 ms | 471 ms |
| TM_CCORR | 1.99 ms | 215 ms | 196 ms | 7.99 ms | 661 ms | 448 ms |
| TM_CCORR_NORMED | 2.80 ms | 233 ms | 212 ms | 13.5 ms | 694 ms | 479 ms |
| TM_CCOEFF | 3.08 ms | 226 ms | 243 ms | 10.9 ms | 692 ms | 456 ms |
| TM_CCOEFF_NORMED | 4.58 ms | 233 ms | 226 ms | 14.0 ms | 723 ms | 475 ms |
<!-- /AUTO -->
**Naif / doğrudan / FFT / OpenCV**, <!-- AUTO:kucuk_sahne -->`4_kucuk_sahne.png` (160×120, template 45×45)<!-- /AUTO -->:
<!-- AUTO:tablo_naif -->
| Yöntem | Naif | Doğrudan toplam | Kendi FFT'miz | OpenCV | Naif / doğrudan |
|---|---|---|---|---|---|
| TM_SQDIFF | 71.7 ms | 3.98 ms | 12.6 ms | 0.188 ms | 18× |
| TM_SQDIFF_NORMED | 73.5 ms | 3.40 ms | 12.5 ms | 0.197 ms | 22× |
| TM_CCORR | 69.7 ms | 4.55 ms | 11.8 ms | 0.093 ms | 15× |
| TM_CCORR_NORMED | 65.5 ms | 3.06 ms | 11.9 ms | 0.117 ms | 21× |
| TM_CCOEFF | 133 ms | 3.87 ms | 13.4 ms | 0.127 ms | 34× |
| TM_CCOEFF_NORMED | 130 ms | 4.01 ms | 13.0 ms | 0.157 ms | 32× |
<!-- /AUTO -->
**Template büyüdükçe:** doğrudan toplam O(N·n) ile büyüyor, FFT ise template'ten neredeyse bağımsız (<!-- AUTO:fft_sabit -->207–235 ms<!-- /AUTO -->). FFT, <!-- AUTO:fft_kesisim -->96×96<!-- /AUTO --> template'ten itibaren daha hızlı. <!-- AUTO:fft_en_buyuk -->160×160 template'te doğrudan toplam 713 ms, FFT 207 ms (3.4 kat)<!-- /AUTO -->.
<!-- AUTO:tablo_sablon -->
| Template | OpenCV | Doğrudan toplam | Kendi FFT'miz | Hızlı olan (bizim) |
|---|---|---|---|---|
| 16×16 | 4.20 ms | 52.4 ms | 223 ms | Doğrudan |
| 32×32 | 4.34 ms | 84.8 ms | 229 ms | Doğrudan |
| 48×48 | 3.52 ms | 137 ms | 235 ms | Doğrudan |
| 64×64 | 4.05 ms | 190 ms | 217 ms | Doğrudan |
| 96×96 | 4.55 ms | 339 ms | 211 ms | FFT |
| 128×128 | 3.79 ms | 497 ms | 215 ms | FFT |
| 160×160 | 3.79 ms | 713 ms | 207 ms | FFT |
<!-- /AUTO -->
![Template boyutu ve süre](results/comparison/sablon_boyutu_sure.png)

**Dayanıklılık** (ana sahne, gri, başarı = IoU ≥ 0.5):
<!-- AUTO:tablo_dayaniklilik -->
| Bozulma | SQDIFF | SQDIFF_N | CCORR | CCORR_N | CCOEFF | CCOEFF_N | Başarılı |
|---|---|---|---|---|---|---|---|
| Yok | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | 6/6 |
| Ölçek 0.9 | ✗ | ✓ | ✗ | ✓ | ✓ | ✓ | 4/6 |
| Ölçek 0.8 | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | 2/6 |
| Ölçek 0.7 | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | 0/6 |
| Ölçek 1.2 | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | 5/6 |
| Dönme 10° | ✗ | ✓ | ✗ | ✓ | ✓ | ✓ | 4/6 |
| Dönme 20° | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | 2/6 |
| Dönme 45° | ✗ | ✗ | ✗ | ✗ | ✓ | ✗ | 1/6 |
| Parlaklık +80 | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | 5/6 |
| Parlaklık -80 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | 6/6 |
| Gürültü σ=40 | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | 5/6 |
| Gürültü σ=80 | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | 5/6 |
| Bulanıklık σ=4 | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | 5/6 |
| Bulanıklık σ=8 | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | 5/6 |
<!-- /AUTO -->
Tüm tablolar ve ham veriler: `results/comparison/` (CSV + `ozet.json`). Slayt için hazır görseller: `sunum_materyali/`.

---

## Testler

`test_all.bat` (son çalıştırma: <!-- AUTO:test_sayisi -->465 test: 465 geçti<!-- /AUTO -->):
- **Birim:** 6 yöntem × gri/renkli × 3 sürüm × farklı boyutlar, OpenCV ile tolerans ve konum eşitliği. Kenar durumları: 1×1 template, template = görüntü, düz görüntü, template > görüntü, boş dizi, alpha kanallı PNG, 16-bit PNG, gri template + renkli görüntü, bozuk dosya. Kendi FFT'mizin `np.fft` ile karşılaştırılması (`np.fft` yalnızca test dosyasında, doğruluğu kanıtlamak için kullanılıyor).
- **Kütüphane sınırı:** AST taraması.
- **İnternetsiz çalışma:** kod ve ayarlarda dış adres yok. Tarayıcı testinde localhost dışına tek bir istek bile gitmiyor.
- **Scriptler:** geçici, Türkçe karakterli bir klasörde küçük girdiyle çalıştırılıyor.
- **Web demo (AppTest):** her sekme, her örnek, her yöntem, eşik ve kaydırıcı uç değerleri, bozuk dosya, çok büyük görüntü, template > görüntü. Ayrıca performans: canlı karşılaştırma 2 saniyenin altında bitiyor.
- **Gerçek tarayıcı (Playwright + Edge/Chrome):** 1280×720 ve 1920×1080 çözünürlükte tüm sekmeler, fareyle bölge seçme, konsol hatası yok. Ekran görüntüleri `docs/img/` altında.

---

## Sorun giderme

- **"Python bulunamadı":** Python 3.12'yi python.org'dan "Add python.exe to PATH" seçeneğiyle kurun.
- **Proje başka bilgisayara kopyalandı:** `.venv` taşınamaz. `setup.bat` bunu algılayıp yeniden oluşturur.
- **İnternet yok:** `setup.bat` otomatik olarak `wheels/` klasörünü kullanır.
- **Türkçe karakterli veya boşluklu yol** (ör. `C:\Users\Ömer Şahin\Masaüstü\Proje Klasörü`): desteklenir. Tüm görüntü okuma/yazma `np.fromfile` + `cv2.imdecode` / `cv2.imencode` + `tofile` ile yapılır.
- **Süreler beklenenden uzun:** Windows 11, arka plandaki süreçleri birkaç saniye yoğun hesaplamadan sonra verimlilik moduna alıp ~6 kat yavaşlatabiliyor. Demo ve scriptler bunu kendi süreçleri için kapatıyor (`utils.disable_power_throttling`). Sunumda dizüstünü prize takın.

Görüntü lisansları: `data/samples/LISANSLAR.md`.
