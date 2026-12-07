# Sunum Notları: Template Matching

Sunum 4 bölümden oluşuyor ve her bölümü bir üye anlatıyor. Belgenin yapısı:
- **Bölüm 1–4:** ana noktalar ve hocanın sorabileceği sorular + kısa cevaplar
- **Kod turu:** gerçek satır numaralarıyla, sunumda hangi satırın hangi sırayla gösterileceği
- **Kişi kartları:** her üye için dosyalar, 1 dakikalık konuşma metni ve en zor 5 soru

Canlı demonun adım adım akışı: `docs/DEMO_SENARYOSU.md`.

> <!-- AUTO:rapor_bilgisi -->Bu sayılar `scripts/run_comparison.py` çalıştırmasından (07.12.2026 23:55, süre ölçümü: 1 ısınma + 3 tekrar, medyan) `scripts/build_docs.py` ile otomatik yazıldı.<!-- /AUTO --> Satır numaraları da kaynak koddan otomatik bulunuyor. Kod değişirse `python scripts/build_docs.py` hepsini günceller.

---

## Bölüm 1: Template matching teorisi ve 6 yöntem

**Gösterilecek:** Web demo, *Algoritma Nasıl Çalışır* sekmesi

### Ana noktalar
- **Problem:** Büyük bir görüntüde (I, W×H) küçük bir parçanın (template T, w×h) nerede olduğunu bulmak.
- **Yöntem:** Template görüntü üzerinde piksel piksel kaydırılır. Her (x, y) konumunda template ile altındaki pencere karşılaştırılır ve bir skor üretilir.
- **Çıktı:** (H − h + 1) × (W − w + 1) boyutlu skor haritası. Template'in sol üst köşesi, template görüntüden taşmayacak şekilde gezdirilir.
- **6 yöntem, 3 aile:**

| Aile | Yöntem | Formül | En iyi |
|---|---|---|---|
| Fark | TM_SQDIFF | Σ(T − I)² | **min** |
| Fark | TM_SQDIFF_NORMED | Σ(T − I)² / √(ΣT² · ΣI²) | **min** |
| Korelasyon | TM_CCORR | Σ(T · I) | max |
| Korelasyon | TM_CCORR_NORMED | Σ(T · I) / √(ΣT² · ΣI²) | max |
| Katsayı | TM_CCOEFF | Σ(T′ · I′), T′ = T − T̄, I′ = I − Ī | max |
| Katsayı | TM_CCOEFF_NORMED | Σ(T′ · I′) / √(ΣT′² · ΣI′²) | max |

- **Normalizasyon** skoru parlaklık/kontrast ölçeğinden bağımsız yapar. CCOEFF_NORMED aslında Pearson korelasyon katsayısıdır ve [−1, 1] aralığındadır.

### Olası sorular
1. **SQDIFF'te neden minimum alıyoruz?** SQDIFF bir *fark* ölçüsü. Template ile pencere aynıysa her pikselde T − I = 0 olur ve toplam 0'dır. Fark arttıkça skor büyür. Diğer yöntemler *benzerlik* ölçtüğü için onlarda maksimum alınır.
2. **Neden normalize yöntemler daha dayanıklı?** Paydaki √ΣI² (veya √ΣI′²) penceredeki enerjiyi ölçer. Görüntü bir sabitle çarpılırsa (kontrast) pay ve payda aynı oranda büyür ve oran değişmez. CCOEFF_NORMED ayrıca ortalamayı çıkardığı için sabit eklemeye (parlaklık) de dayanıklıdır.
3. **TM_CCORR neden sık yanlış yer buluyor?** Σ T·I parlak piksellerde büyüktür. Template'e hiç benzemeyen ama çok parlak bir bölge daha yüksek skor alabilir. Dayanıklılık deneyimizde CCORR, bozulmamış görüntü dışındaki hemen her bozulmada başarısız oldu.
4. **CCOEFF ile CCORR arasındaki fark ne?** CCOEFF template ve pencereden kendi ortalamalarını çıkarır. Böylece sadece *desenin* (ortalamadan sapmaların) benzerliği ölçülür.
5. **Skor haritası neden görüntüden küçük?** Template'in tamamen görüntünün içinde kalabileceği konum sayısı her eksende (W − w + 1) ve (H − h + 1). Kenar dolgusu yapılmaz. OpenCV de yapmaz.

---

## Bölüm 2: OpenCV implementasyonu (Çıktı 1)

**Gösterilecek:** `src/opencv_matcher.py`, `scripts/run_opencv_demo.py`, `results/opencv/`

### Ana noktalar
- `cv2.matchTemplate` skor haritasını (`src/opencv_matcher.py:`<!-- AUTO:L src/opencv_matcher.py | return cv2.matchTemplate( -->40<!-- /AUTO -->), `cv2.minMaxLoc` en iyi konumu (`:`<!-- AUTO:L src/opencv_matcher.py | cv2.minMaxLoc(score_map) -->45<!-- /AUTO -->) verir. Çoklu tespit için eşik + `cv2.dnn.NMSBoxes` kullanılır.
- `opencv_matcher` ile `our_matcher` **aynı arayüze** sahip. Demo iki tarafı aynı kodla çağırıyor, bu yüzden karşılaştırma adil.
- **OpenCV'nin içinde ne var?** `templmatch.cpp` (4.x) kaynağını okuduk:
  - `crossCorr`: ΣT·I terimi CPU'da **her zaman DFT** ile hesaplanır. Görüntü bloklara bölünür (blok ≈ 4.5 × template boyutu, en az 256 − template + 1). Her blok `getOptimalDFTSize` ile DFT'ye uygun boyuta doldurulur. Kanallar ayrı ayrı korele edilip **toplanır**.
  - `common_matchTemplate`: ΣI ve ΣI² `integral()` ile alınır, 6 yöntem türetilir, normalizasyonda düz bölgeler için özel kurallar uygulanır.
  - 8-bit görüntüde SQDIFF / SQDIFF_NORMED için hesap float64'te (`use64f`), diğerlerinde float32'de yapılır.
- `run_opencv_demo.py` her sahne × 6 yöntem için kutulu görüntü + ısı haritası PNG'leri ve bir CSV üretir.

### Olası sorular
6. **OpenCV bu kadar hızlı nasıl çalışıyor?** C++ ve SIMD komutları, çok çekirdekli paralellik ve ΣT·I için DFT kullanıyor. Pencere toplamları için de integral görüntü kullanıyor (bizim gibi).
7. **OpenCV ne zaman DFT'ye geçiyor?** CPU yolunda *geçmiyor*, baştan **her zaman** DFT kullanıyor (`crossCorr` içinde doğrudan toplam dalı yok). Doğrudan (naif) hesap yalnızca OpenCL/GPU yolunda var, o da template'in iki boyutu da 18 pikselden küçükse (`useNaive` fonksiyonu). Bizim ölçümümüzde kendi FFT'miz <!-- AUTO:fft_kesisim -->96×96<!-- /AUTO --> template'ten itibaren doğrudan toplamdan hızlı. Bu yüzden ikisini de yazdık.
8. **minMaxLoc birden çok eşit maksimum varsa hangisini döndürür?** Satır öncelikli taramada ilk rastlananı. Bizim `min_max_loc` fonksiyonumuz da aynı kuralla çalışıyor ve bunu test ediyoruz.
9. **Template görüntüden büyükse OpenCV ne yapar?** Her iki boyutta da büyükse ikisinin yerini değiştirir (`needswap`), karışık durumda hata verir. Biz bunu bilinçli olarak reddedip Türkçe bir hata mesajı gösteriyoruz.
10. **Renkli görüntüde ne oluyor?** Her kanal için ayrı korelasyon alınıp **toplanıyor** ve tek bir skor haritası çıkıyor. CCOEFF'te ortalama her kanal için ayrı çıkarılıyor. Bizimki de aynısını yapıyor.

---

## Bölüm 3: Kendi implementasyonumuz: naif, doğrudan toplam, FFT (Çıktı 2)

**Gösterilecek:** `src/our_matcher.py`, `src/postprocess.py`, *Algoritma* sekmesi, *6 Yöntem* sekmesinin hız bölümü

### Ana noktalar
- **Üç sürüm, tek arayüz:** `match_template(image, template, method, variant)`.
  1. **Naif:** formül her pencere için iç içe döngüyle. Satır satır anlatılabilir ama yavaş.
  2. **Doğrudan toplam (`optimized`):** ΣT·I, template satırı başına kopyasız kayan pencere görünümü (`sliding_window_view`) + `einsum` ile hesaplanır.
  3. **Kendi FFT'miz (`fft`):** **OpenCV'nin kullandığı yöntem.** İteratif radix-2 Cooley–Tukey FFT'yi sıfırdan yazdık (bit-ters sıralama + kelebek adımları). 2B FFT = satırlara + sütunlara 1B FFT. Korelasyon teoremiyle ΣT·I tek bir çarpıma dönüşüyor.
- **Ortak türetme (OpenCV'nin `common_matchTemplate`'i):** ΣI ve ΣI² kendi integral görüntümüzden O(1)/pencere. Ardından SQDIFF = ΣI² − 2ΣTI + ΣT², ΣT′I′ = ΣTI − T̄·ΣI, ΣI′² = ΣI² − (ΣI)²/n.
- **Kenar durumları OpenCV ile birebir aynı** (kaynak koddan doğrulandı): payda ≤ min(0.5, 10·FLT_EPSILON·ΣI²) ise 0 sayılır. |pay| < payda ise bölünür, < 1.125·payda ise ±1'e kırpılır, aksi halde 0 (SQDIFF_NORMED'de 1) yazılır. Düz template'te CCOEFF_NORMED = 1. **NaN/inf asla oluşmaz.**
- **Kütüphane sınırı:** Hoca temel algoritmanın hazır fonksiyonsuz yazılmasını istedi. Bu yüzden FFT'yi de kendimiz yazdık. `our_matcher.py` ve `postprocess.py` içinde `cv2`, `scipy`, `np.fft`, `np.correlate` ve `np.convolve` yok. Bunu bir test, dosyaları AST ile tarayarak kanıtlıyor.
- **Doğruluk:** üç sürüm birbirini doğruluyor. FFT ile doğrudan toplam arasındaki göreli fark en fazla <!-- AUTO:fft_dogrudan_fark -->1e-12<!-- /AUTO -->.

### Olası sorular
11. **Integral görüntü neden hızlandırır?** ii[y, x] sol-üstteki tüm piksellerin toplamı. Bir kere hesaplanınca herhangi bir dikdörtgenin toplamı **4 değerle** bulunur: S = D − B − C + A. Pencere boyutundan bağımsız 3 işlem yeter.
12. **Integral görüntüyle ΣT·I de hesaplanabilir mi?** Hayır. ΣT·I template'in her pikseliyle ayrı ayrı çarpım içerir, ağırlıksız bir toplam değildir. Bunun için doğrudan toplam ya da FFT gerekir.
13. **FFT neden hızlandırır?** DFT'yi doğrudan hesaplamak N noktada O(N²) işlem ister. Cooley–Tukey, N noktalı DFT'yi iki adet N/2'lik DFT'ye (çift ve tek indisler) böler. Bunu log₂N kez tekrarlayınca O(N log N) olur. Korelasyonda doğrudan toplam her pencere için template'in tüm pikselleriyle çarpım yapar: O(N·n). FFT'de ise maliyet template boyutundan neredeyse bağımsızdır. Ölçümümüzde FFT'nin süresi template büyüdükçe neredeyse sabit kaldı (<!-- AUTO:fft_sabit -->207–235 ms<!-- /AUTO -->), doğrudan toplam ise büyüdü. <!-- AUTO:fft_en_buyuk -->160×160 template'te doğrudan toplam 713 ms, FFT 207 ms (3.4 kat)<!-- /AUTO -->.
14. **Korelasyon teoremi nedir?** Uzayda bir sinyali diğerinin üzerinde kaydırarak çarpıp toplamak (korelasyon), frekans uzayında tek bir eleman-eleman çarpıma eşittir: I ⋆ T = F⁻¹( F(I) · conj(F(T)) ). Konvolüsyon teoreminin korelasyon hali. Konvolüsyondan farkı, template'in ters çevrilmemesi; bu yüzden eşleniğini (conj) alıyoruz.
15. **Neden sıfır doldurma (padding) gerekiyor?** (1) Radix-2 FFT uzunluğun 2'nin kuvveti olmasını ister, bu yüzden boyutu bir sonraki 2'nin kuvvetine tamamlıyoruz. (2) Eleman-eleman çarpım için template'in görüntüyle aynı boyutta olması gerekir: template sol üst köşeye konur, gerisi sıfırla doldurulur. (3) DFT'nin korelasyonu dairesel (cyclic) olduğundan kenarlarda "sarma" olur. Ama geçerli bölgedeki her pencere görüntünün içinde kaldığı için o bölge etkilenmez. Sadece o bölgeyi alıyoruz.
16. **FFT'de hangi hileleri kullandınız?** İkisi de anlatılabilir: (a) Görüntü ve template gerçek sayı olduğu için ikisini tek karmaşık diziye paketleyip (z = I + i·T) tek FFT alıyor, spektrumları simetriyle ayırıyoruz: 3 yerine 2 FFT. (b) Satırları işlemci önbelleğine sığacak gruplar halinde dönüştürüyoruz (ölçümde satır geçişi 116 ms'den 40 ms'ye indi).
17. **Naif ve optimize sürümün doğru olduğunu nereden biliyorsunuz?** Üç sürüm birbirinden farklı yollarla hesaplıyor (formül, açılım + doğrudan toplam, açılım + FFT) ve sonuçları göreli 1e-9 içinde aynı. Kendi FFT'mizin `np.fft` ile karşılaştırması *yalnızca test dosyasında* yapılıyor (~1e-13 fark). Hepsi OpenCV ile de karşılaştırılıyor.

---

## Bölüm 4: Karşılaştırma sonuçları ve sınırlamalar

**Gösterilecek:** `scripts/run_comparison.py` çıktısı, `sunum_materyali/grafikler/`, demonun *6 Yöntem* ve *Dayanıklılık* sekmeleri

### Ana noktalar (sayılar otomatik)
- **Doğruluk:** <!-- AUTO:karsilastirma_sayisi -->96<!-- /AUTO --> karşılaştırmada (<!-- AUTO:sahne_sayisi -->8<!-- /AUTO --> sahne × gri/renkli × 6 yöntem) en iyi konum OpenCV ile aynı: doğrudan toplam <!-- AUTO:konum_dogrudan -->96/96<!-- /AUTO -->, FFT <!-- AUTO:konum_fft -->96/96<!-- /AUTO -->. En kötü göreli hata <!-- AUTO:en_kotu_goreli -->2.3e-05<!-- /AUTO -->.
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
- **Hız**, <!-- AUTO:ana_sahne -->`1_tekil_sahne.png` (640×480, template 73×73)<!-- /AUTO -->, gri: OpenCV <!-- AUTO:sure_opencv_gri -->1.99–7.14 ms<!-- /AUTO -->, doğrudan toplam <!-- AUTO:sure_dogrudan_gri -->215–242 ms<!-- /AUTO --> (OpenCV'den <!-- AUTO:opencv_kat -->33.9–108 kat<!-- /AUTO --> yavaş), kendi FFT'miz <!-- AUTO:sure_fft_gri -->196–243 ms<!-- /AUTO -->. Renkli: doğrudan <!-- AUTO:sure_dogrudan_renkli -->661–723 ms<!-- /AUTO -->, FFT <!-- AUTO:sure_fft_renkli -->448–479 ms<!-- /AUTO -->.
- **Naif / doğrudan:** <!-- AUTO:kucuk_sahne -->`4_kucuk_sahne.png` (160×120, template 45×45)<!-- /AUTO --> üzerinde naif <!-- AUTO:sure_naif -->65.5–133 ms<!-- /AUTO -->, yani optimize sürüm <!-- AUTO:naif_hizlanma -->15–34 kat<!-- /AUTO --> daha hızlı.
- **Template boyutu:**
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
- **Dayanıklılık** (ana sahne, gri, başarı = IoU ≥ 0.5):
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
  Çıkarımlar: ölçek ve dönme asıl zayıflık. Ölçek 0.7'de başarılı yöntem sayısı <!-- AUTO:dayaniklilik_olcek07 -->0/6<!-- /AUTO -->. Ölçek 0.8'de dayananlar: <!-- AUTO:dayaniklilik_olcek08 -->TM_CCOEFF, TM_CCOEFF_NORMED<!-- /AUTO -->. Dönme 20°'de dayananlar: <!-- AUTO:dayaniklilik_donme20 -->TM_CCOEFF, TM_CCOEFF_NORMED<!-- /AUTO -->. TM_CCORR hemen her bozulmada başarısız.

### Olası sorular
18. **OpenCV ile aranızdaki fark neden sıfır değil?** OpenCV skorları **float32** (~7 anlamlı basamak), biz **float64** (~16 basamak) ile hesaplıyoruz. Toplama sırası da farklı (OpenCV blok blok DFT kullanıyor). Farklar float32'nin çözünürlüğü seviyesinde ve hiçbir durumda en iyi konumu değiştirmiyor.
19. **CCOEFF'te hata neden diğerlerinden büyük?** ΣT′I′ = ΣTI − T̄·ΣI işleminde birbirine yakın iki büyük sayı çıkarılıyor. float32'de bu "yakın sayıların farkı" (catastrophic cancellation) göreli hatayı büyütür. Düşük kontrastlı template'lerde bu etki artar: denediğimiz düz bir bölgede OpenCV ile fark 9e-4'e çıktı, bizim FFT ile doğrudan toplam arasındaki fark ise 1e-10'du. Yani hata OpenCV'nin float32'sinden geliyor.
20. **Ölçek değişirse ne olur?** Template matching piksel piksel karşılaştırır. Nesne küçülünce pikseller hizalanmaz ve skor çöker (tablo: ölçek 0.7 → <!-- AUTO:dayaniklilik_olcek07 -->0/6<!-- /AUTO -->). Çözüm: görüntü piramidi (birden çok ölçekte arama) veya ölçekten bağımsız öznitelikler (SIFT/ORB).
21. **Dönme olursa?** Yöntem dönmeye karşı değişmez değil. 10°'de dayananlar: <!-- AUTO:dayaniklilik_donme10 -->TM_SQDIFF_NORMED, TM_CCORR_NORMED, TM_CCOEFF, TM_CCOEFF_NORMED<!-- /AUTO -->. 20°'de dayananlar: <!-- AUTO:dayaniklilik_donme20 -->TM_CCOEFF, TM_CCOEFF_NORMED<!-- /AUTO -->. Çözüm: template'i birden çok açıda aramak veya ORB/SIFT kullanmak.
22. **Parlaklık +80'de neden çoğu yöntem dayandı?** Sabit b eklenince Σ(T − I − b)² = Σ(T − I)² − 2bΣ(T − I) + n·b² olur. n·b² her konumda aynıdır, sıralamayı bozmaz. Hedef belirgin olduğu için diğer terim de bozmadı (<!-- AUTO:dayaniklilik_parlaklik -->5/6<!-- /AUTO --> başarılı). Ama teoride parlaklığa tam değişmez olan sadece CCOEFF_NORMED (piksel 255'te doymadıkça).
23. **`disable_power_throttling` ne işe yarıyor?** Windows 11, pencere sahibi olmayan (arka planda çalışan) süreçleri birkaç saniye yoğun hesaplamadan sonra "verimlilik moduna" alıp yavaşlatıyor. Ölçümümüzde aynı işlem 0.22 s'den 1.4 s'ye çıktı. Bu fonksiyon Windows'un `SetProcessInformation` API'si ile *sadece kendi sürecimiz için* bu kısmayı kapatıyor. Sonuçları değiştirmez, sadece süre ölçümlerini ve demoyu tutarlı yapar. Windows dışında hiçbir şey yapmaz.
24. **Çoklu eşleşmede eşik tam 1.0 iken neden 1e-6 pay var?** Mükemmel eşleşmede OpenCV float32'de 0.99999994, biz 1.0 hesaplıyoruz. Pay olmasa eşik 1.0'da OpenCV 0, biz 1 nesne buluyorduk (testlerimiz bunu yakaladı). Pay iki tarafa da aynı uygulanıyor.

---

## Kod turu (sunumda gösterilecek satırlar)

Sıra: önce OpenCV (2 satır), sonra bizim implementasyonumuz. Naiften başlanır, sonra doğrudan toplama, en son FFT'ye geçilir. Ortak türetme ve kenar durumlarıyla biter. Satır numaraları otomatik.
<!-- AUTO:kod_turu -->
| # | Dosya : satır | Ne anlatılacak |
|---|---|---|
| 1 | `src/opencv_matcher.py:40` | Çıktı 1'in tamamı tek satır: OpenCV skor haritasını üretir. |
| 2 | `src/opencv_matcher.py:45` | En iyi konum: SQDIFF'te min_loc, diğerlerinde max_loc. |
| 3 | `src/our_matcher.py:54` | Ortak arayüz: `variant` ile naif / doğrudan toplam / FFT seçilir. |
| 4 | `src/our_matcher.py:457` | Naif sürüm: template'i piksel piksel kaydıran iç içe döngü. |
| 5 | `src/our_matcher.py:462` | Formülün kendisi: Σ(T − I)². |
| 6 | `src/our_matcher.py:466` | CCOEFF: pencerenin ortalaması çıkarılır. |
| 7 | `src/our_matcher.py:93` | Integral görüntü: iki cumsum, başa sıfır satır/sütun. |
| 8 | `src/our_matcher.py:117` | 4 köşe formülü, tüm pencereler için tek satırda. |
| 9 | `src/our_matcher.py:141` | Doğrudan toplam: kopyasız kayan pencere görünümü. |
| 10 | `src/our_matcher.py:142` | Template satırıyla iç çarpım, sonuç biriktirilir. |
| 11 | `src/our_matcher.py:159` | FFT 1. adım: bit-ters sıralama. |
| 12 | `src/our_matcher.py:204` | FFT 2. adım: dönme çarpanları e^(−2πik/N). |
| 13 | `src/our_matcher.py:209` | Kelebek: üst = a + w·b, alt = a − w·b. |
| 14 | `src/our_matcher.py:216` | 2B FFT = satırlara 1B FFT + sütunlara 1B FFT. |
| 15 | `src/our_matcher.py:273` | Sıfır doldurma + görüntü/template'i tek FFT'ye paketleme. |
| 16 | `src/our_matcher.py:282` | Korelasyon teoremi: F(I)·conj(F(T)). |
| 17 | `src/our_matcher.py:361` | OpenCV'nin common_matchTemplate'i: 6 yöntem 3 terimden. |
| 18 | `src/our_matcher.py:397` | SQDIFF açılımı + 0'a kırpma. |
| 19 | `src/our_matcher.py:409` | ΣT′I′ = ΣTI − T̄·ΣI. |
| 20 | `src/our_matcher.py:292` | Normalizasyon ve OpenCV'nin kenar durum kuralları. |
| 21 | `src/our_matcher.py:322` | Düz bölge koruması (NaN/inf yok). |
| 22 | `src/postprocess.py:45` | Kendi minMaxLoc'umuz: satır öncelikli, ilk rastlanan. |
| 23 | `src/postprocess.py:115` | Kendi NMS'imiz: en iyiyi tut, örtüşenleri at. |
<!-- /AUTO -->
**Nasıl anlatılır:**
1. **OpenCV (Bölüm 2):** "Çıktı 1 tek satır: `matchTemplate` haritayı, `minMaxLoc` en iyi konumu veriyor. Ama bu tek satırın içinde DFT, integral görüntü ve normalizasyon var. Biz hepsini kendimiz yazdık."
2. **Naif (Bölüm 3):** iç içe döngüyü göster, `np.sum((tpl - window) ** 2)` satırının formülün aynısı olduğunu vurgula. "Bu doğru ama her pencerede template'in tüm pikselleriyle çarpım yapıyor."
3. **Integral görüntü:** iki `cumsum` ve 4 köşe formülü. Demoda Algoritma sekmesindeki sayısal örnek (29 − 6 − 7 + 2 = 18).
4. **Doğrudan toplam:** `sliding_window_view` kopya yapmıyor, `einsum` template satırıyla iç çarpım alıyor.
5. **FFT:** bit-ters sıralama → dönme çarpanları → kelebek. 2B = satır + sütun. Paketleme ve sıfır doldurma satırı, sonra korelasyon teoremi satırı.
6. **Ortak türetme:** SQDIFF açılımı ve ΣT′I′ satırı, ardından `apply_normalization` içindeki düz bölge koruması ("NaN asla oluşmuyor, OpenCV'nin kuralının aynısı").
7. **Son işlem:** kendi `min_max_loc` ve `non_max_suppression` fonksiyonlarımız.

---

## Kişi kartları

### 1. üye: Teori ve 6 yöntem
- **Dosyalar:** demo *Algoritma Nasıl Çalışır* sekmesi, `sunum_materyali/formuller/`, `src/utils.py` (yöntem listesi, `is_min_method`)
- **1 dakikalık metin:** "Template matching, küçük bir parçayı büyük bir görüntüde arar. Template'i piksel piksel kaydırıyoruz ve her konumda bir skor hesaplıyoruz. Sonuçta (H − h + 1) × (W − w + 1) boyutunda bir skor haritası çıkıyor. OpenCV'de 6 yöntem var, üç aileye ayrılıyorlar. Kare farklar (SQDIFF) bir fark ölçüsü, o yüzden en iyi eşleşme minimum. Korelasyon (CCORR) ve korelasyon katsayısı (CCOEFF) benzerlik ölçüsü, onlarda en iyi eşleşme maksimum. Normalize sürümler skoru parlaklık ve kontrasttan bağımsız yapıyor. CCOEFF_NORMED aslında Pearson korelasyon katsayısı, −1 ile 1 arasında. Demoda bu kaydırıcıyla pencereyi gezdirip skor haritasının nasıl dolduğunu görüyoruz."
- **En zor 5 soru:**
  1. *CCOEFF_NORMED neden Pearson korelasyonu?* T′ ve I′ ortalaması çıkarılmış vektörler. ΣT′I′ / √(ΣT′²·ΣI′²) iki vektör arasındaki açının kosinüsü, bu da tam olarak Pearson'ın r formülü.
  2. *SQDIFF ile CCORR arasındaki matematiksel bağ ne?* Σ(T − I)² = ΣT² − 2ΣTI + ΣI². ΣT² sabit, ΣI² ise pencereye bağlı. ΣI² her yerde aynı olsaydı SQDIFF'i minimize etmek CCORR'u maksimize etmekle aynı olurdu. Fark ΣI² teriminden geliyor; CCORR'un parlak bölgelere kaymasının sebebi de bu.
  3. *CCORR_NORMED neden çoklu sahnede ayırt edici değil?* Ortalama çıkarılmadığı için pikseller hep pozitif ve iki vektörün açısı hep küçük. Neredeyse her pencere 0.9'un üzerinde skor alıyor.
  4. *Skor haritasında konum neyi gösteriyor?* Template'in sol üst köşesinin görüntüdeki koordinatını (x = sütun, y = satır). Kutunun merkezi değil.
  5. *Template matching ile öznitelik eşleştirme (SIFT) farkı?* Template matching ham piksel yoğunluklarını karşılaştırır, ölçek ve dönmeye değişmez değildir. SIFT anahtar noktalarda ölçek/dönmeden bağımsız tanımlayıcılar kullanır.

### 2. üye: OpenCV implementasyonu (Çıktı 1)
- **Dosyalar:** `src/opencv_matcher.py` (satır <!-- AUTO:L src/opencv_matcher.py | return cv2.matchTemplate( -->40<!-- /AUTO --> ve <!-- AUTO:L src/opencv_matcher.py | cv2.minMaxLoc(score_map) -->45<!-- /AUTO -->), `scripts/run_opencv_demo.py`, `results/opencv/`
- **1 dakikalık metin:** "Çıktı 1, OpenCV'nin kendi fonksiyonlarıyla template matching. `cv2.matchTemplate` skor haritasını, `cv2.minMaxLoc` en iyi konumu veriyor. SQDIFF'te minimum, diğerlerinde maksimum konumu alıyoruz. Birden fazla nesne için haritayı eşikleyip `cv2.dnn.NMSBoxes` ile üst üste binen kutuları eliyoruz. OpenCV'nin kaynak kodunu inceledik: CPU'da ΣT·I terimini her zaman blok blok DFT ile hesaplıyor, pencere toplamlarını integral görüntüden alıyor ve normalize yöntemlerde düz bölgeler için özel kurallar uyguluyor. Bizim implementasyonumuz bu yapının aynısı. `run_opencv_demo.py` her sahne ve her yöntem için sonuçları kaydediyor."
- **En zor 5 soru:**
  1. *OpenCV'nin DFT blok boyu nasıl seçiliyor?* Blok ≈ 4.5 × template boyutu, en az 256 − template + 1, en fazla skor haritası kadar. Sonra `getOptimalDFTSize` ile DFT'nin hızlı olduğu bir boyuta (2, 3 ve 5'in çarpımı) yuvarlanıyor.
  2. *OpenCV neden bazı yöntemlerde float64 kullanıyor?* 8-bit girdide SQDIFF ve SQDIFF_NORMED için sonucu float64'te hesaplayıp float32'ye çeviriyor (`use64f`), çünkü ΣI² − 2ΣTI + ΣT² açılımında büyük sayıların farkı alınıyor. Bu yüzden bizimle farkı SQDIFF'te en küçük.
  3. *NMSBoxes'ta neden top_k=0 kullandınız?* top_k, adayları NMS'ten *önce* en iyi k ile sınırlıyor. 100 aday hep aynı nesnenin etrafına düştüğü için OpenCV tarafı daha az nesne buluyordu. top_k=0 ile sınır NMS'ten sonra uygulanıyor, bizimkiyle aynı anlam.
  4. *matchTemplate hangi veri tiplerini kabul eder?* Yalnızca 8-bit (uint8) ve float32. Görüntü ve template aynı tipte olmalı. 16-bit görüntüyü yüklerken 8-bit'e çeviriyoruz.
  5. *Template görüntüden büyükse?* OpenCV iki boyutta da büyükse yer değiştiriyor (`needswap`), karışık durumda hata veriyor. Biz Türkçe bir hata mesajı gösteriyoruz.

### 3. üye: Kendi implementasyonumuz (Çıktı 2)
- **Dosyalar:** `src/our_matcher.py` (naif: satır <!-- AUTO:L src/our_matcher.py | for y in range(out_h): -->457<!-- /AUTO -->, integral: <!-- AUTO:L src/our_matcher.py | def integral_image( -->93<!-- /AUTO -->, doğrudan: <!-- AUTO:L src/our_matcher.py | def cross_correlation( -->120<!-- /AUTO -->, FFT: <!-- AUTO:L src/our_matcher.py | def fft1d( -->174<!-- /AUTO -->, korelasyon teoremi: <!-- AUTO:L src/our_matcher.py | def cross_correlation_fft( -->243<!-- /AUTO -->, normalizasyon: <!-- AUTO:L src/our_matcher.py | def apply_normalization( -->292<!-- /AUTO -->), `src/postprocess.py`, `tests/test_library_limits.py`
- **1 dakikalık metin:** "Çıktı 2'de OpenCV'nin yöntemini hiçbir hazır fonksiyon kullanmadan yazdık. Üç sürümümüz var. Naif sürüm formülü her pencere için döngüyle hesaplıyor, algoritmayı anlatmak için. Doğrudan toplam sürümü ΣT·I terimini kopyasız kayan pencerelerle hızlı hesaplıyor. FFT sürümü ise OpenCV'nin kullandığı yöntem: Cooley–Tukey FFT'yi kendimiz yazdık ve korelasyon teoremiyle kaydırma-toplamayı tek bir çarpıma çevirdik. Pencere toplamlarını kendi integral görüntümüzle O(1)'de alıyoruz, 6 yöntemi bu üç terimden türetiyoruz. Düz bölgelerde sıfıra bölmeyi OpenCV'nin kaynak kodundaki kuralların aynısıyla engelliyoruz. Hazır fonksiyon kullanmadığımızı bir test, dosyaları tarayarak kanıtlıyor."
- **En zor 5 soru:**
  1. *Kelebek (butterfly) adımı ne yapıyor?* Bit-ters sıraya dizilmiş dizide her blok iki yarıya ayrılır: a (ilk yarı) ve b (ikinci yarı). Yeni değerler üst = a + w·b, alt = a − w·b, burada w = e^(−2πik/blok) dönme çarpanı. Blok boyu 2, 4, 8, …, N şeklinde log₂N aşama sürer.
  2. *Neden bit-ters sıralama?* Cooley–Tukey diziyi tekrar tekrar çift/tek indislere böler. Bu bölmelerin sonucunda elemanların sırası, indislerin ikili gösteriminin tersine eşit olur. Baştan bu sıraya dizince kelebekler yerinde ve sırayla yapılabilir.
  3. *FFT her zaman daha mı hızlı?* Hayır. Küçük template'te doğrudan toplam daha hızlı. Ölçümümüzde FFT <!-- AUTO:fft_kesisim -->96×96<!-- /AUTO --> template'ten itibaren öne geçiyor. Bizim FFT'miz uzunluğu 2'nin kuvvetine tamamladığı için (ör. 640 → 1024) OpenCV'ninkinden daha fazla dolgu yapıyor.
  4. *Düz bölgede neden NaN çıkmıyor?* Paydaki pencere enerjisi `min(0.5, 10·FLT_EPSILON·ΣI²)`'den küçükse payda 0 kabul ediliyor ve skor 0 (SQDIFF_NORMED'de 1) yazılıyor. Bu kural OpenCV'nin kaynak kodundan birebir alındı ve testlerle doğrulanıyor.
  5. *Renkli görüntüde FFT nasıl çalışıyor?* Fourier dönüşümü doğrusal olduğu için kanalların spektrum çarpımları toplanıp tek bir ters FFT alınıyor. Sonuç kanallar üzerinden toplanmış korelasyon, tıpkı OpenCV'deki gibi.

### 4. üye: Karşılaştırma ve sınırlamalar
- **Dosyalar:** `scripts/run_comparison.py`, `src/compare.py`, `src/robustness.py`, `results/comparison/`, `sunum_materyali/`
- **1 dakikalık metin:** "Bizim sonuçlarımızı OpenCV ile karşılaştırdık. <!-- AUTO:karsilastirma_sayisi -->96<!-- /AUTO --> karşılaştırmanın tamamında en iyi konum aynı. Skorlardaki fark en fazla <!-- AUTO:en_kotu_goreli -->2.3e-05<!-- /AUTO --> göreli, bu da OpenCV'nin float32 hassasiyetinden kaynaklanıyor. Hızda OpenCV C++ ve çok çekirdek sayesinde önde. Bizim tarafta naif sürümden optimize sürüme <!-- AUTO:naif_hizlanma -->15–34 kat<!-- /AUTO --> hızlandık. FFT'nin süresi template boyutundan bağımsız kalıyor, büyük template'lerde doğrudan toplamı geçiyor. Yöntemin sınırlarını da ölçtük: ölçek veya dönme değişince template matching başarısız oluyor. Ölçek 0.7'de başarılı yöntem sayısı <!-- AUTO:dayaniklilik_olcek07 -->0/6<!-- /AUTO -->. Gürültü ve bulanıklıkta ise CCORR dışındaki yöntemler dayanıyor."
- **En zor 5 soru:**
  1. *Süreyi nasıl ölçtünüz, neden medyan?* Önce bir ısınma turu (önbellek ve bellek ayırma etkileri), sonra birden fazla tekrar ve medyan. Medyan, işletim sisteminin araya girmesi gibi aykırı ölçümlere ortalamadan daha dayanıklı.
  2. *Göreli hatayı nasıl tanımladınız?* max |R_OpenCV − R_bizim| / max(skor aralığı, en büyük |skor|). Böylece değerleri milyonlarca olan SQDIFF ile [0, 1] aralığındaki normalize yöntemler aynı ölçekte yorumlanabiliyor.
  3. *Dayanıklılıkta "başarı"yı nasıl ölçtünüz?* Gerçek konumu bozulmayla aynı afin dönüşümle taşıdık. Bulunan kutu ile gerçek kutu arasındaki IoU ≥ 0.5 ise başarılı saydık.
  4. *Ölçek sorununu nasıl çözerdiniz?* Görüntü piramidi: template'i (veya görüntüyü) birkaç ölçekte yeniden boyutlandırıp her ölçekte arar, en iyi skoru alırız. Maliyet ölçek sayısıyla çarpılır.
  5. *Sizin implementasyonunuz OpenCV'den daha mı doğru?* Daha *hassas* (float64), çünkü yuvarlama hatası daha küçük. Ama bu fark konum bulmayı hiç değiştirmiyor. Pratikte ikisi aynı sonucu veriyor.
