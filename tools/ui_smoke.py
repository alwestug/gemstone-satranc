#!/usr/bin/env python3
"""Arayüz duman testi (Playwright, isteğe bağlı geliştirme aracı).

Çalışan sunucuya bağlanır, temel akışı dener ve ekran görüntüsü üretir:

    python3 -m pip install playwright
    python3 tools/ui_smoke.py http://127.0.0.1:8765/

Tarayıcı ikilisi indirmez; sistemdeki Microsoft Edge ya da Chrome'u kullanır.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8765/"
KOK = Path(__file__).resolve().parents[1]
EKRAN_GORUNTUSU = KOK / "docs" / "arayuz.png"


def main() -> int:
    hatalar: list[str] = []
    with sync_playwright() as p:
        tarayici = None
        for kanal in ("msedge", "chrome"):
            try:
                tarayici = p.chromium.launch(channel=kanal, headless=True)
                break
            except Exception as exc:  # noqa: BLE001 - kanal yoksa diğerini dene
                print(f"{kanal} açılamadı: {exc}", file=sys.stderr)
        if tarayici is None:
            print("Edge/Chrome bulunamadı; tarayıcı ikilisi indirilmedi.", file=sys.stderr)
            return 2

        sayfa = tarayici.new_page(viewport={"width": 1440, "height": 1000}, locale="tr-TR")
        sayfa.on("console", lambda m: hatalar.append(f"console: {m.text}") if m.type == "error" else None)
        sayfa.on("pageerror", lambda e: hatalar.append(f"pageerror: {e}"))

        sayfa.goto(URL, wait_until="networkidle")
        assert "Satranç Koçu" in sayfa.title(), sayfa.title()
        assert sayfa.get_by_role("button", name="Tavsiye ver").is_visible()

        # 1) Öneri akışı
        sayfa.get_by_role("button", name="Tavsiye ver").click()
        sayfa.wait_for_function(
            "document.body.innerText.includes('Devam:')", timeout=20_000
        )
        metin = sayfa.locator("body").inner_text()
        assert "ÖNERİLEN HAMLE" in metin
        assert re.search(r"Devam: \S+", metin), "öneri hamlesi görünmedi"
        hamle = re.search(r"Devam: (\S+)", metin).group(1)
        print(f"öneri: {hamle}")

        # 2) Yeni oyun + FEN uygulama
        sayfa.get_by_role("button", name="Yeni oyun").click()
        sayfa.get_by_placeholder(re.compile("FEN yapıştır")).fill("8/8/8/8/8/8/8/K6k w - - 0 1")
        sayfa.get_by_role("button", name="Uygula").click()
        sayfa.wait_for_function("document.body.innerText.includes('Oyun bitti')", timeout=10_000)
        sayfa.get_by_role("button", name="Yeni oyun").click()
        sayfa.wait_for_timeout(800)

        EKRAN_GORUNTUSU.parent.mkdir(parents=True, exist_ok=True)
        sayfa.screenshot(path=str(EKRAN_GORUNTUSU), full_page=True)
        print(f"ekran görüntüsü: {EKRAN_GORUNTUSU}")

        tarayici.close()

    if hatalar:
        print("Konsol hataları:", *hatalar, sep="\n  ", file=sys.stderr)
        return 1
    print("UI duman testi geçti.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
