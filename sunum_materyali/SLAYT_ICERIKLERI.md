# Slayt İçerikleri

Her slayt için önerilen başlık, kısa metin ve bu klasördeki görsel. Sayılar otomatik: <!-- AUTO:rapor_bilgisi -->Bu sayılar `scripts/run_comparison.py` çalıştırmasından (07.12.2026 23:55, süre ölçümü: 1 ısınma + 3 tekrar, medyan) `scripts/build_docs.py` ile otomatik yazıldı.<!-- /AUTO -->

---

### 1. Template Matching nedir?
- Büyük bir görüntüde küçük bir parçayı (template) bulmak.
- Template piksel piksel kaydırılır ve her konumda bir skor hesaplanır → skor haritası.
- **Görsel:** `ornek_ciktilar/1_yan_yana_tespit.png`

### 2. OpenCV'nin 6 yöntemi
- Fark: SQDIFF, SQDIFF_NORMED (en iyi = min)
- Korelasyon: CCORR, CCORR_NORMED (en iyi = max)
- Korelasyon katsayısı: CCOEFF, CCOEFF_NORMED (en iyi = max)
- **Görsel:** `formuller/01_sqdiff.png` … `formuller/06_ccoeff_normed.png`

### 3. Çıktı 1: OpenCV implementasyonu
- `cv2.matchTemplate` → skor haritası, `cv2.minMaxLoc` → en iyi konum
- Çoklu nesne: eşik + `cv2.dnn.NMSBoxes`
- **Görsel:** `ornek_ciktilar/2_yan_yana_skor_ve_fark.png` (sol panel)

### 4. OpenCV'nin içinde ne var? (`templmatch.cpp`)
- `crossCorr`: ΣT·I → CPU'da her zaman blok blok **DFT**
- `common_matchTemplate`: ΣI, ΣI² → **integral görüntü**, 6 yöntem bu terimlerden türetilir
- Düz bölgeler için özel normalizasyon kuralları (NaN yok)

### 5. Çıktı 2: Sıfırdan implementasyonumuz, 3 sürüm
- **Naif:** formül, iç içe döngü (eğitsel)
- **Doğrudan toplam:** kopyasız kayan pencere + einsum
- **Kendi FFT'miz:** radix-2 Cooley–Tukey + korelasyon teoremi (OpenCV'nin yöntemi)
- Hazır fonksiyon yok: AST taramalı otomatik test bunu kanıtlıyor
- **Görsel:** `formuller/09_korelasyon_teoremi.png`, `formuller/10_kelebek.png`

### 6. Integral görüntü
- Her hücre = sol-üstteki piksellerin toplamı
- Herhangi bir pencerenin toplamı 4 sayıyla: S = D − B − C + A, yani O(1)
- **Görsel:** `formuller/08_integral.png` + demodaki 5×5 örnek

### 7. Doğruluk: OpenCV ile karşılaştırma
- <!-- AUTO:karsilastirma_sayisi -->96<!-- /AUTO --> karşılaştırmada en iyi konum aynı: doğrudan <!-- AUTO:konum_dogrudan -->96/96<!-- /AUTO -->, FFT <!-- AUTO:konum_fft -->96/96<!-- /AUTO -->
- En kötü göreli fark <!-- AUTO:en_kotu_goreli -->2.3e-05<!-- /AUTO --> (OpenCV float32, biz float64)
- **Görsel:** `sonuc_tablosu.png`, `grafikler/hata_karsilastirma.png`, `grafikler/skor_haritalari.png`

### 8. Hız: naif vs doğrudan vs FFT vs OpenCV
- Ana sahne (gri): OpenCV <!-- AUTO:sure_opencv_gri -->1.99–7.14 ms<!-- /AUTO -->, doğrudan <!-- AUTO:sure_dogrudan_gri -->215–242 ms<!-- /AUTO -->, FFT <!-- AUTO:sure_fft_gri -->196–243 ms<!-- /AUTO -->
- Naif → optimize: <!-- AUTO:naif_hizlanma -->15–34 kat<!-- /AUTO --> hızlanma
- **Görsel:** `grafikler/naif_dogrudan_fft_opencv.png`, `grafikler/sure_karsilastirma.png`

### 9. FFT neden önemli?
- Doğrudan toplam O(N·n): template büyüdükçe yavaşlar
- FFT O(N log N): template'ten neredeyse bağımsız (<!-- AUTO:fft_sabit -->207–235 ms<!-- /AUTO -->)
- <!-- AUTO:fft_en_buyuk -->160×160 template'te doğrudan toplam 713 ms, FFT 207 ms (3.4 kat)<!-- /AUTO -->
- **Görsel:** `grafikler/sablon_boyutu_sure.png`

### 10. Çoklu eşleşme (gerçek fotoğraf)
- Eşikleme + Non-Maximum Suppression
- İki taraf aynı nesneleri buluyor
- **Görsel:** `ornek_ciktilar/4_coklu_5_gercek_paralar.png`, `ornek_ciktilar/3_coklu_2_coklu_sahne.png`

### 11. Sınırlamalar
- Ölçek 0.7: <!-- AUTO:dayaniklilik_olcek07 -->0/6<!-- /AUTO --> başarılı · Dönme 20°: yalnızca <!-- AUTO:dayaniklilik_donme20 -->TM_CCOEFF, TM_CCOEFF_NORMED<!-- /AUTO -->
- TM_CCORR parlaklığa duyarlı, hemen her bozulmada başarısız
- Çözüm fikirleri: görüntü piramidi, ORB/SIFT gibi öznitelikler
- **Görsel:** `ornek_ciktilar/5_dayaniklilik_olcek.png`

### 12. Sonuç
- OpenCV'nin yöntemini (DFT + integral görüntü + normalizasyon kuralları) sıfırdan yazdık
- Sonuçlar OpenCV ile aynı konumu buluyor, farklar yalnızca float32 yuvarlama seviyesinde
- Canlı demo, testler (<!-- AUTO:test_sayisi -->421 test: 421 geçti<!-- /AUTO -->) ve otomatik raporlar
