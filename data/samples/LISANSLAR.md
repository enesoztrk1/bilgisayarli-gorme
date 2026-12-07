# Örnek görüntülerin kaynakları ve lisansları

## Programla üretilmiş görüntüler (1–4)

`1_tekil_sahne.png`, `2_coklu_sahne.png`, `3_dokulu_sahne.png` ve `4_kucuk_sahne.png` dosyalarını `scripts/generate_samples.py` sabit bir rastgele tohumla (seed) sıfırdan çiziyor. Hiçbir dış kaynak kullanılmadı. Görüntüler bu projeye aittir ve serbestçe kullanılabilir.

## Gerçek fotoğraflar (5–8)

Hepsi [scikit-image](https://scikit-image.org) paketiyle (sürüm 0.26.0) dağıtılan veri görüntüleridir. Lisans bilgileri scikit-image'ın `skimage/data/_fetchers.py` dosyasındaki açıklamalardan aynen alındı. Kopyalama ve template kesme işlemini `scripts/import_real_photos.py` yaptı. Kırpma koordinatları o dosyada yazıyor. İnsan yüzü içeren görüntü kullanılmadı.

| Dosya | scikit-image adı | Kaynak | Lisans | Kullanım |
|---|---|---|---|---|
| `5_gercek_paralar.png` | `coins` | Pompeii'den Yunan sikkeleri, Brooklyn Museum Collection (opencollection/archives/image/51611) | "No known copyright restrictions" (bilinen telif kısıtlaması yok) | Çoklu eşleşme |
| `6_gercek_kahve.png` | `coffee` | Pikolo Espresso Bar, fotoğraf: Rachel Michetti | CC0 ("No copyright restrictions. CC0 by the photographer") | Tekil eşleşme (kaşık) |
| `7_gercek_tugla.png` | `brick` | CC0Textures (Bricks25) | Creative Commons CC0 | Tekrarlayan desen |
| `8_gercek_cakil.png` | `gravel` | CC0Textures (Gravel04) | Creative Commons CC0 | Dokulu sahne |

scikit-image'ın kendisi BSD-3-Clause lisanslıdır.

## Arayüz fontları ve ikonları

Web demosunun arayüzü (`app.py`, `ui/`) internetten hiçbir şey indirmez; kullandığı font ve ikonlar projeye gömülüdür (`static/`).

| Dosyalar | Kaynak | Lisans | Lisans dosyası |
|---|---|---|---|
| `static/fonts/IBMPlexSans-{Regular,Medium,SemiBold}.woff2` | IBM Plex Sans 2.0.0 (npm: `@ibm/plex-sans`), IBM Corp. | SIL Open Font License 1.1 | `static/fonts/OFL-IBM-Plex.txt` |
| `static/fonts/IBMPlexMono-{Regular,Medium}.woff2` | IBM Plex Mono 2.5.0 (npm: `@ibm/plex-mono`), IBM Corp. | SIL Open Font License 1.1 | `static/fonts/OFL-IBM-Plex.txt` |
| `static/icons/*.svg`, `ui/icons.py` | Lucide 1.88.0 (npm: `lucide-static`), Lucide Contributors | ISC | `static/icons/LICENSE-Lucide.txt` |

Fontlar değiştirilmeden kopyalandı. Lucide ikonlarından yalnızca kullanılan altısının (info, triangle-alert, circle-alert, circle-check, circle-x, image) çizim verisi `ui/icons.py` içine alındı. `static/favicon.png` bu projede çizildi.
