"""Fareyle bölge seçme (streamlit-cropper) için yardımcılar.

streamlit-cropper'ın ön yüzü, her yeniden çalıştırmada kutuyu Python'dan gelen
`default_coords` değerine geri çeker (React `useEffect([args])`). Sabit bir varsayılan
gönderilirse sunum modu açılıp kapanınca veya yöntem değişince kutu görsel olarak
başa döner, seçili template ise eski yerinde kalır. Bu yüzden bileşene her seferinde
son seçilen kutu gönderilir.
"""

from __future__ import annotations

CROP_STROKE = 2  # px; ön yüz kutunun dış sınırını (kenar kalınlığı dahil) döndürür


def initial_box(width: int, height: int) -> tuple[int, int, int, int]:
    """İlk açılıştaki kutu (x, y, genişlik, yükseklik): görüntünün ortasında, boyutunun beşte biri."""
    return width // 2 - width // 10, height // 2 - height // 10, 2 * (width // 10), 2 * (height // 10)


def crop_default_coords(
    last_box: tuple[int, int, int, int] | None, width: int, height: int
) -> tuple[int, int, int, int]:
    """Bileşene gönderilecek (sol, sağ, üst, alt) koordinatları.

    Son seçilen kutu varsa o kullanılır. Ön yüz kenar kalınlığını kutunun boyutuna eklediği
    için genişlik/yükseklikten kenar kalınlığı düşülür; böylece kutu her turda büyümez.
    """
    x, y, w, h = last_box or initial_box(width, height)
    x = max(0, min(x, width - 3))
    y = max(0, min(y, height - 3))
    w = max(3, min(w, width - x))
    h = max(3, min(h, height - y))
    if last_box is not None:
        w, h = max(1, w - CROP_STROKE), max(1, h - CROP_STROKE)
    return x, x + w, y, y + h


def display_ratio(width: int, height: int, limit: int = 700) -> tuple[float, float]:
    """streamlit-cropper görüntüyü en fazla 700 px'e küçültür; (genişlik, yükseklik) oranı = özgün / gösterilen."""
    shown_w, shown_h = width, height
    if shown_h > limit:
        ratio = limit / shown_h
        shown_w, shown_h = int(shown_w * ratio), int(shown_h * ratio)
    if shown_w > limit:
        ratio = limit / shown_w
        shown_w, shown_h = int(shown_w * ratio), int(shown_h * ratio)
    return width / shown_w, height / shown_h


def box_from_component_value(value: object, width: int, height: int) -> tuple[int, int, int, int] | None:
    """Bileşenin oturumdaki son değerini ({'coords': {...}}, gösterim pikselleri) özgün koordinatlara çevirir.

    Bu değer, kullanıcının o anki sürüklemesini içerir; bir önceki turda saklanan kutudan daha günceldir.
    """
    if not isinstance(value, dict) or not isinstance(value.get("coords"), dict):
        return None
    coords = value["coords"]
    try:
        rw, rh = display_ratio(width, height)
        return (
            max(0, int(coords["left"] * rw)),
            max(0, int(coords["top"] * rh)),
            int(coords["width"] * rw),
            int(coords["height"] * rh),
        )
    except (KeyError, TypeError, ValueError):
        return None
