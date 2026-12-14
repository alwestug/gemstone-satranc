"""Pozisyon havuzu üretimi — Stockfish etiketlemesinden önceki adım.

Rastgele oyunlar oynanır ve oyun ortası/oyun sonu pozisyonları örneklenir.
Amaç gerçek turnuva dağılımını birebir taklit etmek değil; **çeşitli, yasal ve
malzeme dengesi makul** bir pozisyon havuzu üretmektir. Etiketleri Stockfish
vereceği için hamle kalitesi burada önemli değildir.

Kullanım::

    python training/pozisyon_uret.py --oyun 4000 --cikti veri/pozisyonlar.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess

PIECE_VALUE = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}

ACILIS_PLY = 12       # ilk plies tamamen rastgele (açılış çeşitliliği)
ORNEK_BASLANGIC = 8   # bu plieden itibaren örnek alınır
ORNEK_ARALIK = 2      # her 2 yarı-hamlede bir
MAKS_PLY = 160
MIN_TAS = 12          # 12'den az taşlı pozisyonlar (çıplak şahlar) atlanır
MAKS_MALZEME_FARKI = 900


def _malzeme_farki(board: chess.Board) -> int:
    fark = 0
    for square, piece in board.piece_map().items():
        deger = PIECE_VALUE[piece.piece_type]
        fark += deger if piece.color == chess.WHITE else -deger
    return abs(fark)


def _oyun_uret(oyun_no: int, tohum: int) -> list[dict]:
    rng = random.Random(tohum + oyun_no)
    board = chess.Board()
    kayitlar: list[dict] = []

    for ply in range(MAKS_PLY):
        if board.is_game_over(claim_draw=False):
            break
        yasal = list(board.legal_moves)
        if not yasal:
            break

        if ply >= ORNEK_BASLANGIC and ply % ORNEK_ARALIK == 0:
            if len(board.piece_map()) >= MIN_TAS and _malzeme_farki(board) <= MAKS_MALZEME_FARKI:
                kayitlar.append({"fen": board.fen(), "oyun": oyun_no, "ply": ply})

        board.push(rng.choice(yasal))

    return kayitlar


def uret(oyun_sayisi: int, tohum: int, isci: int) -> list[dict]:
    parcalar: list[list[dict]] = []
    with ProcessPoolExecutor(max_workers=isci) as havuz:
        for sonuc in havuz.map(_oyun_uret, range(oyun_sayisi), [tohum] * oyun_sayisi, chunksize=32):
            parcalar.append(sonuc)
    return [kayit for parca in parcalar for kayit in parca]


def main() -> int:
    ap = argparse.ArgumentParser(description="Rastgele oyunlardan pozisyon havuzu üretir.")
    ap.add_argument("--oyun", type=int, default=4000, help="oyun sayısı")
    ap.add_argument("--tohum", type=int, default=20261213)
    ap.add_argument("--isci", type=int, default=0, help="0 = otomatik")
    ap.add_argument("--cikti", type=Path, default=Path("veri/pozisyonlar.jsonl"))
    args = ap.parse_args()

    import os

    isci = args.isci or max(1, (os.cpu_count() or 4) - 1)
    kayitlar = uret(args.oyun, args.tohum, isci)

    args.cikti.parent.mkdir(parents=True, exist_ok=True)
    with args.cikti.open("w", encoding="utf-8") as f:
        for kayit in kayitlar:
            f.write(json.dumps(kayit, ensure_ascii=False) + "\n")

    oyun = len({k["oyun"] for k in kayitlar})
    print(f"{len(kayitlar)} pozisyon · {oyun} oyun · {args.cikti}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
