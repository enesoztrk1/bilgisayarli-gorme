# Arayüz tasarımı

Web demosunun (`app.py`) görsel dili. Bütün değerler tek bir yerden gelir: `ui/theme.py` içindeki
tasarım belirteçleri → CSS değişkenleri. `.streamlit/config.toml` içindeki tema renkleri bu belirteçlerin
kopyasıdır; `tests/test_ui.py` ikisinin aynı kaldığını denetler.

## Yön

**Ölçüm aracı.** Demo bir laboratuvar cihazının ekranı gibi okunmalı: veriler öne çıksın, arayüz geri
çekilsin. Bu yüzden:

- Arayüz kromu (butonlar, sekmeler, seçiciler, odak halkası) **renksizdir**: koyu mürekkep ve nötr griler.
  Renk yalnızca veriyi taşır: OpenCV mavi, bizim implementasyon turuncu, FFT yeşil, naif sarı. Ekranda
  bir renk görüldüğünde, o renk her zaman bir implementasyonu ya da bir durumu anlatır.
- Hiyerarşiyi boyut, ağırlık ve boşluk kurar; dolgu kutuları ve gölgeler kurmaz.
- Sayılar tabular rakamla ve birimleri ayrı tonda yazılır; sütunlar alt alta hizalanır.
- Emoji yok. Durumlar küçük etiketlerle (chip) gösterilir; ikonlar tek bir çizgisel setten gelir (Lucide).

## Renk

| Belirteç | Hex | Kullanım | Kontrast (WCAG) |
|---|---|---|---|
| `bg` | `#f7f7f5` | sayfa zemini (kırık beyaz) | — |
| `surface` | `#ffffff` | panel, figür, tablo | — |
| `sidebar` | `#efeee9` | kenar çubuğu | — |
| `subtle` | `#f1f0ec` | tablo başlığı, chip zemini | — |
| `border` | `#dddcd6` | ince ayırıcılar (1 px) | dekoratif |
| `border_strong` | `#868991` | girdi kenarlığı | 3.1 : 1 (bg) |
| `text` | `#16181d` | ana metin, birincil buton, odak halkası | 16.6 : 1 (bg) |
| `text_2` | `#474a52` | ikincil metin, etiketler | 8.3 : 1 (bg) |
| `text_3` | `#63666e` | yardımcı metin, birimler, figür açıklamaları | 5.4 : 1 (bg), 4.9 : 1 (sidebar) |
| `opencv` | `#2a78d6` | OpenCV (kutular, işaretler) | yalnızca işaret, metin değil |
| `ours` | `#eb6834` | bizim implementasyon (doğrudan toplam) | yalnızca işaret |
| `fft` | `#1baf7a` | bizim FFT | yalnızca işaret |
| `naive` | `#eda100` | bizim naif | yalnızca işaret |
| `good` / `good_bg` | `#1d6b2a` / `#e7f1e6` | "aynı", "başarılı" etiketi | 5.7 : 1 |
| `bad` / `bad_bg` | `#a12a2a` / `#f9e9e7` | "farklı", "başarısız", hata | 6.2 : 1 |
| `warn` / `warn_bg` | `#7a5200` / `#f8efd9` | uyarı notu | 6.0 : 1 |

Kontrastlar WCAG 2.1 bağıl parlaklık formülüyle hesaplandı; tüm metin çiftleri AA (4.5 : 1) üstünde.
Seri renkleri hiçbir zaman metin rengi olarak kullanılmaz; yanlarında her zaman yazılı etiket bulunur
(renk körlüğü için). Durum renkleri seri renklerinden ayrıdır ve daima metinle birlikte görünür.

Isı haritaları: skor haritası **viridis** (tek yönlü, algısal olarak düzgün, renk körü dostu), fark
haritası **inferno** (siyah = fark yok). Her ısı haritasının altında ölçek çubuğu ve uç değerleri vardır.

## Tipografi

**IBM Plex Sans** (metin) ve **IBM Plex Mono** (kod, yöntem adları, tablo sayıları). İkisi aynı ailenin
parçası olduğu için birlikte tutarlı durur; teknik/mühendislik karakterleri ölçüm aracı hissine uygundur.
Plex Sans'ın rakamları varsayılan olarak eşit genişliktedir (tabular). Fontlar `static/fonts/` altında
gömülüdür (SIL OFL 1.1) ve Streamlit'in statik dosya sunumuyla yerelden yüklenir; internetten font çekilmez.

| Rol | Boyut / satır yüksekliği | Ağırlık |
|---|---|---|
| Sayfa başlığı | 28 / 34 px | 600 |
| Bölüm başlığı | 20 / 28 px | 600 |
| Panel başlığı | 16 / 24 px | 600 |
| Gövde | 16 / 24 px | 400 |
| Ölçüm değeri | 26 / 32 px | 500, tabular |
| Etiket, figür açıklaması | 13 / 18 px | 400–500 |
| Üst etiket (overline) | 12 / 16 px, harf aralığı 0.06 em | 600 |

**Sunum modu** taban boyutu 16 → 19 px'e çıkarır (her şey `rem` olduğu için tüm ölçek birlikte büyür),
içerik genişliğini artırır, figür ızgaralarını 3 sütundan 2 sütuna indirir ve yardımcı metinleri gizler.

## Boşluk, köşe, kenarlık

- Boşluk ölçeği 4 px tabanlı: **4, 8, 12, 16, 24, 32, 48**. Bileşen içi 8–16, bileşenler arası 24, bölümler arası 48.
- Köşe yarıçapı: **4 px** girdiler, chip ve butonlar; **6 px** panel ve figürler. Tam yuvarlak (pill) kullanılmaz.
- Kenarlık: 1 px `border`. Gölge yok; katmanları kenarlık ve zemin tonu ayırır.
- Odak: 2 px `text` rengi halka, 2 px boşlukla (`:focus-visible`).
- İçerik genişliği en fazla 1440 px; 1920 px ekranda boşluk iki yana eşit dağılır.

## Bileşenler (`ui/components.py`)

| Bileşen | Görevi |
|---|---|
| `page_header` | ders adı, proje adı, alt başlık ve renk açıklaması (OpenCV / Bizim) |
| `sidebar_section` | kenar çubuğu grup başlığı |
| `image_meta` | seçili görüntünün adı, boyutu ve modu |
| `panel_header` | karşılaştırma panelinin başlığı: renk işareti + ad + kullanılan fonksiyon |
| `metric_row` | ölçüm kartları: küçük etiket, büyük tabular değer, ayrı tonda birim |
| `figure_caption` / `colorbar` | figür açıklaması ve ısı haritası ölçeği |
| `chip` | durum etiketi (aynı / farklı, başarılı / başarısız) |
| `note` | tek satırlık sakin not; tonlar: bilgi, uyarı, hata |
| `empty_state` | "Henüz çalıştırılmadı" durumu |
| `data_table` | sağa hizalı tabular sayılar, ince satır ayırıcılar |
| `bar_table` | süre karşılaştırması: implementasyon, logaritmik çubuk, değer |
| `section_header` | bölüm başlığı + isteğe bağlı açıklama |

Kullanıcıdan gelen her metin (dosya adı vb.) bileşenlere girmeden önce HTML-escape edilir.

## Streamlit'e dair

- Üst araç çubuğu, menü, Deploy butonu, "çalışıyor" göstergesi ve alt bilgi CSS ile gizlenir
  (`ui/theme.py`, Streamlit 1.68'in `data-testid` seçicileri). CSS yüklenemezse uygulama varsayılan
  Streamlit görünümüyle çalışmaya devam eder; hiçbir işlev CSS'e bağlı değildir.
- Hesaplama sürerken Streamlit'in köşe göstergesi yerine ilgili alanda "Hesaplanıyor" satırı görünür.
- Tablolar `st.dataframe` yerine HTML tablo olarak çizilir: sağa hizalama ve tabular rakam için.
