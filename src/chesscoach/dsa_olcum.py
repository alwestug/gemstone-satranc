"""DSA ölçümü — ``test-seti/`` üzerinde başarım ve gecikme.

Jüri ``degerlendir.sh`` üzerinden bu betiği çalıştırır; betik **internet
gerektirmez** ve Stockfish çağırmaz: test setindeki öğretmen etiketleri repoda
hazır durur.

Test seti biçimi (``test-seti/pozisyonlar.jsonl``, satır başına bir JSON)::

    {"fen": "...", "en_iyi_hamle": "e2e4", "cp": 34, "oyun": 12}

Kullanım::

    python -m chesscoach.dsa_olcum --test-seti test-seti --cikti sonuc.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import chess

from .dsa import DsaEngine, best_legal_move, encode_board


def _oku(yol: Path) -> list[dict]:
    if yol.is_dir():
        yol = yol / "pozisyonlar.jsonl"
    return [json.loads(s) for s in yol.read_text(encoding="utf-8").splitlines() if s.strip()]


def olc(model_dir: Path, test_seti: Path, adet: int = 0) -> dict:
    motor = DsaEngine(model_dir / "dsa.onnx", model_dir / "dsa_meta.json")
    kayitlar = _oku(test_seti)
    if adet:
        kayitlar = kayitlar[:adet]

    dogru1 = dogru3 = 0
    deger_hatasi: list[float] = []
    sureler: list[float] = []
    rastgele_beklenen = 0.0
    gecersiz = 0

    for kayit in kayitlar:
        board = chess.Board(kayit["fen"])
        rastgele_beklenen += 1.0 / max(1, board.legal_moves.count())
        x = encode_board(board)[None, :, :, :]
        basla = time.perf_counter()
        value, from_logits, to_logits, promo_logits = motor.session.run(
            motor.output_names, {motor.input_name: x}
        )
        sureler.append((time.perf_counter() - basla) * 1000.0)

        tahmin, scored = best_legal_move(
            board, from_logits.reshape(-1), to_logits.reshape(-1), promo_logits.reshape(-1)
        )
        if tahmin is None:
            gecersiz += 1
            continue

        hedef = chess.Move.from_uci(kayit["en_iyi_hamle"])
        dogru1 += int(tahmin == hedef)
        dogru3 += int(any(m == hedef for m, _ in scored[:3]))
        # Değer sıradaki oyuncunun bakışından; test setindeki cp beyaz bakışında.
        beklenen_cp = float(kayit["cp"]) * (1.0 if board.turn == chess.WHITE else -1.0)
        # Ağın değer çıkışı ±deger_olcegi ile sınırlıdır; hedef de aynı aralığa
        # kırpılarak karşılaştırılır (aksi hâlde MAE modelin değil ölçeğin hatası olur).
        o = motor.deger_olcegi
        beklenen_cp = max(-o, min(o, beklenen_cp))
        deger_hatasi.append(abs(float(value.reshape(-1)[0]) * o - beklenen_cp))

    n = max(1, len(kayitlar) - gecersiz)
    sureler.sort()
    return {
        "ornek": len(kayitlar),
        "top1": dogru1 / n,
        "rastgele_top1": rastgele_beklenen / n,
        "top3": dogru3 / n,
        "deger_mae_cp": statistics.fmean(deger_hatasi) if deger_hatasi else float("nan"),
        "gecikme_ortalama_ms": statistics.fmean(sureler),
        "gecikme_p50_ms": sureler[len(sureler) // 2],
        "gecikme_p95_ms": sureler[int(len(sureler) * 0.95)],
        "tahta_sn": 1000.0 / max(1e-9, statistics.fmean(sureler)),
        "saglayici": motor.provider,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="DSA ağını test setinde ölçer.")
    ap.add_argument("--model-dizini", type=Path, default=Path("model"))
    ap.add_argument("--test-seti", type=Path, default=Path("test-seti"))
    ap.add_argument("--cikti", type=Path, default=Path("sonuc.json"))
    ap.add_argument("--adet", type=int, default=0)
    args = ap.parse_args()

    m = olc(args.model_dizini, args.test_seti, args.adet)
    print("=" * 58)
    print("DSA ölçümü")
    print("=" * 58)
    print(f"  örnek            : {m['ornek']}")
    print(f"  top-1 hamle uyumu: {m['top1']:.4f}")
    print(f"  rastgele taban    : {m['rastgele_top1']:.4f}")
    print(f"  top-3 hamle uyumu: {m['top3']:.4f}")
    print(f"  değer MAE        : {m['deger_mae_cp']:.1f} cp")
    print(f"  gecikme p50/p95  : {m['gecikme_p50_ms']:.2f} / {m['gecikme_p95_ms']:.2f} ms")
    print(f"  tahta/sn         : {m['tahta_sn']:.0f}")
    print(f"  sağlayıcı        : {m['saglayici']}")

    sonuc = {
        "metrik_adi": "top1_hamle_uyumu",
        "metrik_degeri": round(m["top1"], 4),
        "top3_hamle_uyumu": round(m["top3"], 4),
        "rastgele_taban_top1": round(m["rastgele_top1"], 4),
        "deger_mae_cp": round(m["deger_mae_cp"], 2),
        "fps": round(m["tahta_sn"], 1),
        "gecikme_ortalama_ms": round(m["gecikme_ortalama_ms"], 2),
        "gecikme_p95_ms": round(m["gecikme_p95_ms"], 2),
        "ornek_sayisi": m["ornek"],
        "saglayici": m["saglayici"],
    }
    args.cikti.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n  yazıldı: {args.cikti}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
