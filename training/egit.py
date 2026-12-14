#!/usr/bin/env python3
"""Model eğitimi için ince sarmalayıcı.

Jüri ve ekip için tek giriş noktası: ``python3 training/egit.py``.
Asıl eğitim kodu ``src/chesscoach/train.py`` içindedir; kart üzerinde eğitim
yapılmaz, model geliştirme makinesinde üretilir.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))


def main() -> int:
    ayristirici = argparse.ArgumentParser(description="Satranç Koçu CNN modelini eğitir.")
    ayristirici.add_argument("--epochs", type=int, default=24)
    ayristirici.add_argument("--samples", type=int, default=100, help="sınıf başına eğitim örneği")
    ayristirici.add_argument("--model-dir", default=str(KOK / "model"))
    ayarlar = ayristirici.parse_args()

    from chesscoach.train import train_model

    sonuc = train_model(
        model_dir=ayarlar.model_dir,
        epochs=ayarlar.epochs,
        samples_per_class=ayarlar.samples,
        log=lambda mesaj: print(mesaj, flush=True),
    )
    print(json.dumps(sonuc, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
