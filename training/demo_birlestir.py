"""Tarayıcı demosunu tek dosyaya paketler (ağırlıklar gömülü).

`docs/demo/index.html` + `docs/demo/agirliklar.js` → `docs/demo/satranc-kocu-demo.html`

Tek dosya, internet/sunucu/kurulum gerektirmeden açılır; e-postaya eklenebilir
(varsayılan çıktı ~6 MB). Kamera izni verilmezse fotoğraf yükleme de çalışır.

Kullanım::

    python training/demo_birlestir.py
"""

from __future__ import annotations

from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
DEMO = KOK / "docs" / "demo"
HTML = DEMO / "index.html"
AGIRLIK = DEMO / "agirliklar.js"
CIKTI = DEMO / "satranc-kocu-demo.html"


def main() -> int:
    html = HTML.read_text(encoding="utf-8")
    agirlik = AGIRLIK.read_text(encoding="utf-8")
    etiket = '<script src="agirliklar.js"></script>'
    if etiket not in html:
        raise SystemExit(f"beklenen script etiketi bulunamadı: {etiket}")
    # </script> dizisi ağırlıklarda geçmez (base64 + JSON); yine de kaçış uygula.
    gomulu = "<script>" + agirlik.replace("</script", "<\\/script") + "</script>"
    html = html.replace(etiket, gomulu)
    CIKTI.write_text(html, encoding="utf-8")
    print(f"yazıldı: {CIKTI} ({CIKTI.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
