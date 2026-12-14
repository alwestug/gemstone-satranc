"""Test setini repoya yazılabilir hâle getirir (Stockfish etiketleriyle).

Eğitim betiğiyle **aynı** oyun bazlı ayrım kullanılır; böylece test setindeki
hiçbir pozisyon eğitimde görülmemiş olur. Çıktı jüri tarafından doğrudan
kullanılabilir: ``test-seti/pozisyonlar.jsonl``.

Kullanım::

    python training/test_seti_olustur.py --etiketler veri/etiketler.npz \
        --cikti test-seti/pozisyonlar.jsonl --adet 500
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import chess
import numpy as np

from distil import _ayir

PROMO = {0: None, 1: chess.QUEEN, 2: chess.ROOK, 3: chess.BISHOP, 4: chess.KNIGHT}


def main() -> int:
    ap = argparse.ArgumentParser(description="Test setini JSONL olarak yazar.")
    ap.add_argument("--etiketler", type=Path, default=Path("veri/etiketler.npz"))
    ap.add_argument("--cikti", type=Path, default=Path("test-seti/pozisyonlar.jsonl"))
    ap.add_argument("--adet", type=int, default=500)
    ap.add_argument("--tohum", type=int, default=7)
    args = ap.parse_args()

    veri = dict(np.load(args.etiketler, allow_pickle=False))
    _, _, test_i = _ayir(veri["oyun"], args.tohum)

    rng = np.random.default_rng(123)
    if len(test_i) > args.adet:
        test_i = rng.choice(test_i, size=args.adet, replace=False)
        test_i.sort()

    args.cikti.parent.mkdir(parents=True, exist_ok=True)
    with args.cikti.open("w", encoding="utf-8") as f:
        for i in test_i:
            hamle = chess.Move(int(veri["frm"][i]), int(veri["to"][i]), PROMO[int(veri["promo"][i])])
            satir = {
                "fen": str(veri["fen"][i]),
                "en_iyi_hamle": hamle.uci(),
                "cp": int(veri["cp"][i]),
                "oyun": int(veri["oyun"][i]),
            }
            f.write(json.dumps(satir, ensure_ascii=False) + "\n")

    print(f"{len(test_i)} pozisyon yazıldı: {args.cikti}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
