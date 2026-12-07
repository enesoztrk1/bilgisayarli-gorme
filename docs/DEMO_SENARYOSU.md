# Canlı Demo Senaryosu

Toplam süre: **~8 dakika**. Her adımda: tıklanacak yer → söylenecek cümle → tahmini süre.
Sayılar en son karşılaştırma çalıştırmasından otomatik alınıyor: <!-- AUTO:rapor_bilgisi -->Bu sayılar `scripts/run_comparison.py` çalıştırmasından (07.12.2026 23:55, süre ölçümü: 1 ısınma + 3 tekrar, medyan) `scripts/build_docs.py` ile otomatik yazıldı.<!-- /AUTO -->

## Sunumdan önce (5 dk)
1. Dizüstünü **prize takın**, Windows güç modunu "En iyi performans" yapın.
2. `run_demo.bat` → tarayıcı açılır. İlk açılış birkaç saniye sürebilir.
3. Tarayıcıda **F11** (tam ekran) ve gerekirse **Ctrl + / Ctrl −** ile yakınlaştırma. Demo 1280×720 ve 1920×1080'de test edildi.
   Projektörde kenar çubuğunun en altındaki **Sunum modu** anahtarını açın: yazılar ve görseller bir kademe büyür, yardımcı metinler gizlenir.
4. Bir kez *Altı yöntem* sekmesinde *6 yöntemi çalıştır* butonuna basıp önbelleği ısıtın (sonra sunumda anında açılır).

## Akış

| # | Tıkla | Söyle | Süre |
|---|---|---|---|
| 1 | Açılış ekranı: **Canlı karşılaştırma**, `1_tekil_sahne`, Hazır template, TM_CCOEFF_NORMED | "Solda OpenCV'nin `matchTemplate` + `minMaxLoc` sonucu, sağda sıfırdan yazdığımız implementasyon. İkisi de aynı yeri buluyor." | 40 sn |
| 2 | Aşağı kaydır: **Fark analizi** | "Fark haritası neredeyse siyah. En büyük fark float32 yuvarlama seviyesinde. OpenCV float32, biz float64 hesaplıyoruz. 'En iyi konumlar aynı' rozeti yeşil." | 40 sn |
| 3 | **Bizim sürüm → Kendi FFT'miz** | "Bu OpenCV'nin kullandığı yöntem: ΣT·I terimini kendi yazdığımız FFT ile, korelasyon teoremiyle hesaplıyoruz. Sonuç yine aynı." | 30 sn |
| 4 | **Yöntem → TM_SQDIFF**, sonra **Renk modu → Renkli** | "SQDIFF bir fark ölçüsü, burada en iyi eşleşme minimum. Renkli görüntüde skorlar kanallar üzerinden toplanıyor, OpenCV'deki gibi." | 40 sn |
| 5 | **Template kaynağı → Görüntüden bölge seç**, kutuyu fareyle başka bir yere sürükle | "Hocam, istediğiniz bölgeyi seçebilirsiniz. İki taraf anında aynı yeri buluyor." | 50 sn |
| 6 | Örnek → `4_kucuk_sahne`, **Bizim sürüm → Naif** | "Naif sürüm formülü iç içe döngüyle hesaplıyor, algoritmayı anlatmak için. Büyük görüntüde otomatik uyarı verip küçültüyor, demo donmuyor." | 40 sn |
| 7 | Örnek → `5_gercek_paralar` (gerçek fotoğraf), **Çoklu eşleşme**, eşik 0.60 | "Gerçek fotoğraf. Eşikleme + kendi NMS'imizle birden çok para bulunuyor, OpenCV ile aynı sayıda." Eşiği 0.80'e çekip azaldığını göster. | 60 sn |
| 8 | Örnek → `1_tekil_sahne`, **Altı yöntem → 6 yöntemi çalıştır**, aşağıda **Süreleri ölç** | "6 yöntemin hepsinde konum aynı. Hız: OpenCV C++ ile önde, bizim FFT'miz template boyutundan bağımsız." CCORR ısı haritasının parlak bölgelere kaydığını göster. | 60 sn |
| 9 | **Dayanıklılık** → önce **Uygula** (6/6), sonra **Ölçek 0.7 → Uygula**, sonra **Ölçek 1.0, Dönme 20 → Uygula** | "Yöntemin sınırlarını biliyoruz: ölçek 0.7'de <!-- AUTO:dayaniklilik_olcek07 -->0/6<!-- /AUTO --> başarılı. 20° dönmede yalnızca şunlar dayanıyor: <!-- AUTO:dayaniklilik_donme20 -->TM_CCOEFF, TM_CCOEFF_NORMED<!-- /AUTO -->." | 60 sn |
| 10 | **Algoritma** → adım kaydırıcısını sürükle, integral görüntü örneği | "Kayan pencere böyle doluyor. Integral görüntüyle her pencere toplamı 4 sayıyla bulunuyor: 29 − 6 − 7 + 2 = 18." | 50 sn |

## Kod gösterimi (soru gelirse, ~2 dk)
VS Code'da `src/our_matcher.py` açın. Satır numaraları için `docs/SUNUM_NOTLARI.md` → *Kod turu*. Kısayol: **Ctrl+G** + satır numarası.

## Yedek plan: demo açılmazsa
Sırasıyla deneyin:
1. **Port/tarayıcı sorunu:** `run_demo.bat` penceresinde yazan adresi (ör. `http://localhost:8502`) tarayıcıya elle yazın.
2. **Kurulum sorunu:** `setup.bat` dosyasını tekrar çalıştırın (internet yoksa `wheels/` klasöründen kurar, ~2 dk).
3. **Hiçbiri olmazsa:** hazır çıktıları gösterin. Hepsi gerçek çalıştırmalardan üretildi:
   - `sunum_materyali/ornek_ciktilar/`: yan yana tespit, skor ve fark haritası, çoklu eşleşme, dayanıklılık örneği
   - `sunum_materyali/grafikler/`: süre, template boyutu, hata, skor haritaları
   - `sunum_materyali/sonuc_tablosu.png`: özet tablo
   - `docs/img/`: demonun her sekmesinin ekran görüntüsü (1280×720 ve 1920×1080)
   - Terminalde: `.venv\Scripts\python scripts\run_comparison.py --no-docs --repeats 1` (tabloları canlı basar, ~1 dk)
