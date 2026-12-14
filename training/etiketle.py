"""Stockfish etiketleme — öğretmen model.

Her pozisyon için Stockfish'in en iyi hamlesi ve değerlendirmesi (santipiyon)
kaydedilir. Çıktı ``veri/etiketler_<shard>.npz``:

    fen    : pozisyonlar (kodlama eğitim sırasında yapılır, dosya küçük kalır)
    oyun   : oyun kimliği (eğitim/doğrulama/test ayrımı oyun bazında yapılır)
    frm    : hamlenin başlangıç karesi      (0-63)
    to     : hamlenin bitiş karesi          (0-63)
    promo  : terfi indeksi                  (0-4)
    cp     : değerlendirme, beyaz bakışından santipiyon (mate ±10000)

Windows'ta Stockfish'i ``multiprocessing`` işçileri içinde açmak kilitleniyor
(asyncio + spawn). Bu yüzden paralellik **ayrı süreçlerle** yapılır: her süreç
``--baslangic``/``--adet`` ile kendi dilimini işler, sonra ``birlestir.py``
dosyaları tek npz'de toplar.

Kullanım::

    python training/etiketle.py --stockfish <stockfish.exe> --derinlik 10 \
        --girdi veri/pozisyonlar.jsonl --baslangic 0 --adet 20000 \
        --cikti veri/etiketler_00.npz
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import chess
import chess.engine

PROMO = {None: 0, chess.QUEEN: 1, chess.ROOK: 2, chess.BISHOP: 3, chess.KNIGHT: 4}


def main() -> int:
    ap = argparse.ArgumentParser(description="Pozisyonları Stockfish ile etiketler.")
    ap.add_argument("--stockfish", required=True, help="Stockfish çalıştırılabilir dosyası")
    ap.add_argument("--girdi", type=Path, default=Path("veri/pozisyonlar.jsonl"))
    ap.add_argument("--cikti", type=Path, default=Path("veri/etiketler.npz"))
    ap.add_argument("--derinlik", type=int, default=10)
    ap.add_argument("--baslangic", type=int, default=0)
    ap.add_argument("--adet", type=int, default=0, help="0 = dilimin sonuna kadar")
    ap.add_argument("--sinir", type=int, default=0, help="hızlı deneme için")
    args = ap.parse_args()

    kayitlar = [json.loads(s) for s in args.girdi.read_text(encoding="utf-8").splitlines() if s.strip()]
    if args.sinir:
        kayitlar = kayitlar[: args.sinir]
    dilim = kayitlar[args.baslangic: args.baslangic + args.adet if args.adet else None]

    print(f"{len(dilim)} pozisyon · derinlik {args.derinlik} · başlangıç {args.baslangic}", flush=True)
    basla = time.time()

    motor = chess.engine.SimpleEngine.popen_uci(args.stockfish)
    motor.configure({"Threads": 1, "Hash": 64})

    fens: list[str] = []
    oyunlar: list[int] = []
    frm: list[int] = []
    to: list[int] = []
    promo: list[int] = []
    cp: list[int] = []
    hata = 0

    try:
        for i, kayit in enumerate(dilim, 1):
            try:
                board = chess.Board(kayit["fen"])
                if board.is_game_over(claim_draw=False):
                    continue
                bilgi = motor.analyse(board, chess.engine.Limit(depth=args.derinlik))
                pv = bilgi.get("pv") or []
                if not pv:
                    continue
                hamle: chess.Move = pv[0]
                skor = bilgi["score"].pov(chess.WHITE).score(mate_score=10000)
                if skor is None:
                    continue
                fens.append(kayit["fen"])
                oyunlar.append(int(kayit["oyun"]))
                frm.append(hamle.from_square)
                to.append(hamle.to_square)
                promo.append(PROMO[hamle.promotion])
                cp.append(int(max(-10000, min(10000, skor))))
            except Exception:
                hata += 1
            if i % 5000 == 0:
                gecen = time.time() - basla
                print(f"  {i}/{len(dilim)} · {i / gecen:.0f} poz/s · {gecen:.0f} sn", flush=True)
    finally:
        motor.quit()

    if not fens:
        print("HATA: hiç etiket üretilemedi", flush=True)
        return 1

    import numpy as np

    args.cikti.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.cikti,
        fen=np.array(fens),
        oyun=np.array(oyunlar, dtype=np.int32),
        frm=np.array(frm, dtype=np.int8),
        to=np.array(to, dtype=np.int8),
        promo=np.array(promo, dtype=np.int8),
        cp=np.array(cp, dtype=np.int16),
        derinlik=np.int32(args.derinlik),
    )
    print(
        f"tamam: {len(fens)} etiket · {hata} atlandı · {time.time() - basla:.0f} sn · {args.cikti}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
