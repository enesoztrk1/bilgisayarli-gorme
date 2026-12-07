"""Web demosunu başlatır: boş port bulur, sunucu hazır olunca tarayıcıyı açar.

run_demo.bat bu scripti çağırır. Adımlar:
  1. 8501'den başlayarak boş bir port bul (8501 doluysa 8502, 8503, ...).
  2. Arka planda sunucunun hazır olmasını bekle (/_stcore/health), sonra
     varsayılan tarayıcıda http://localhost:<port> adresini aç.
  3. Streamlit sunucusunu bu süreçte çalıştır (Ctrl+C ile kapanır).
Hiçbir dış adrese bağlanılmaz; yalnızca bu bilgisayardaki (localhost) sunucu kullanılır.
"""

from __future__ import annotations

import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIRST_PORT = 8501
PORT_ATTEMPTS = 20


def find_free_port(start: int = FIRST_PORT, attempts: int = PORT_ATTEMPTS) -> int:
    """`start`'tan itibaren dinlenmeyen ilk portu döndürür."""
    for port in range(start, start + attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError(f"{start}-{start + attempts - 1} arasında boş port bulunamadı.")


def open_browser_when_ready(port: int, timeout: float = 90.0) -> None:
    """Sunucu sağlık kontrolüne cevap verince tarayıcıyı açar."""
    url = f"http://localhost:{port}"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            # 127.0.0.1: "localhost" bazı sistemlerde önce IPv6'ya (::1) çözülüyor, sunucu IPv4'te dinliyor.
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=2) as response:
                if response.status == 200:
                    webbrowser.open(url)
                    return
        except OSError:
            time.sleep(0.5)
    print(f"Tarayıcı otomatik açılamadı. Elle açın: {url}")


def main() -> None:
    port = find_free_port()
    if port != FIRST_PORT:
        print(f"Port {FIRST_PORT} kullanımda; {port} kullanılıyor.")
    print(f"Demo adresi: http://localhost:{port}   (kapatmak için bu pencerede Ctrl+C)")
    threading.Thread(target=open_browser_when_ready, args=(port,), daemon=True).start()

    from streamlit.web import cli as streamlit_cli  # noqa: PLC0415 — yalnızca başlatırken gerekli

    sys.argv = ["streamlit", "run", str(ROOT / "app.py"), "--server.port", str(port)]
    sys.exit(streamlit_cli.main())


if __name__ == "__main__":
    main()
