"""DSA ağını ONNX'e aktarır ve INT8'e nicemler.

Kart tarafı ONNX Runtime + ``TIDLExecutionProvider`` bekler; bu yüzden giriş
şekli **sabit** (``1×18×8×8``) ve dinamik eksen yoktur.

Kullanım::

    python training/onnx_aktar.py --agirlik model/dsa.pt --cikti-dizini model
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from distil import DsaNet
from chesscoach.dsa import encode_fen


def _kalibrasyon_verisi(etiketler: Path, adet: int) -> list[np.ndarray]:
    veri = np.load(etiketler, allow_pickle=False)
    fens = veri["fen"]
    # Tüm havuzdan eşit aralıkla seç: kalibrasyon tek oyuna sıkışmasın.
    adim = max(1, len(fens) // adet)
    secili = [fens[i] for i in range(0, len(fens), adim)][:adet]
    return [encode_fen(str(f))[None, :, :, :] for f in secili]


def main() -> int:
    ap = argparse.ArgumentParser(description="DSA ağını ONNX'e aktarır ve INT8'e nicemler.")
    ap.add_argument("--agirlik", type=Path, default=Path("model/dsa.pt"))
    ap.add_argument("--etiketler", type=Path, default=Path("veri/etiketler.npz"))
    ap.add_argument("--cikti-dizini", type=Path, default=Path("model"))
    ap.add_argument("--kalibrasyon", type=int, default=300)
    args = ap.parse_args()

    kayit = torch.load(args.agirlik, map_location="cpu", weights_only=False)
    net = DsaNet(**{k: v for k, v in kayit["config"].items()})
    net.load_state_dict(kayit["state_dict"])
    net.eval()

    fp32 = args.cikti_dizini / "dsa_fp32.onnx"
    int8 = args.cikti_dizini / "dsa.onnx"
    args.cikti_dizini.mkdir(parents=True, exist_ok=True)

    ornek = torch.zeros(1, 18, 8, 8, dtype=torch.float32)
    torch.onnx.export(
        net,
        (ornek,),
        str(fp32),
        input_names=["board"],
        output_names=["value", "from_logits", "to_logits", "promo_logits"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"fp32: {fp32} ({fp32.stat().st_size / 1e6:.2f} MB)")

    # --- doğruluk kontrolü: torch vs onnxruntime ---------------------------
    import onnxruntime as ort

    oturum = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"])
    x = _kalibrasyon_verisi(args.etiketler, 1)[0]
    torch_cikti = [t.detach().numpy() for t in net(torch.from_numpy(x))]
    onnx_cikti = oturum.run(None, {"board": x})
    fark = max(float(np.abs(a - b).max()) for a, b in zip(torch_cikti, onnx_cikti))
    print(f"fp32 torch↔onnx en büyük fark: {fark:.2e}")
    if fark > 1e-4:
        print("UYARI: fp32 dışa aktarımda fark beklenenden büyük")

    # --- INT8 nicemleme ----------------------------------------------------
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_dynamic,
        quantize_static,
    )

    class Okuyucu(CalibrationDataReader):
        def __init__(self, ornekler: list[np.ndarray]) -> None:
            self.ornekler = ornekler
            self.i = 0

        def get_next(self):
            if self.i >= len(self.ornekler):
                return None
            x = self.ornekler[self.i]
            self.i += 1
            return {"board": x}

    try:
        quantize_static(
            str(fp32),
            str(int8),
            Okuyucu(_kalibrasyon_verisi(args.etiketler, args.kalibrasyon)),
            quant_format=QuantFormat.QDQ,
            per_channel=True,
            activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8,
        )
        yontem = "statik QDQ (INT8)"
    except Exception as hata:  # pragma: no cover - ortam farkı
        print(f"statik nicemleme başarısız ({hata}); dinamik deneniyor")
        quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)
        yontem = "dinamik (INT8 ağırlık)"

    boyut = int8.stat().st_size / 1e6
    print(f"int8: {int8} ({boyut:.2f} MB) · {yontem}")

    # --- INT8 doğruluk kaybı ----------------------------------------------
    # Kalibrasyon örnekleri havuzdan **eşit aralıkla** seçildi; bu yüzden
    # karşılaştırma da aynı indekslerle yapılır (sıralı i ile karıştırılmaz).
    oturum8 = ort.InferenceSession(str(int8), providers=["CPUExecutionProvider"])
    veri = np.load(args.etiketler, allow_pickle=False)
    fens = veri["fen"]
    adim = max(1, len(fens) // 120)
    secili = list(range(0, len(fens), adim))[:120]

    from chesscoach.dsa import best_legal_move
    import chess

    uyum = 0
    for j in secili:
        board = chess.Board(str(fens[j]))
        x = encode_fen(str(fens[j]))[None, :, :, :]
        a = oturum8.run(None, {"board": x})
        hamle, _ = best_legal_move(board, a[1].reshape(-1), a[2].reshape(-1), a[3].reshape(-1))
        uyum += int(
            hamle is not None
            and hamle.from_square == int(veri["frm"][j])
            and hamle.to_square == int(veri["to"][j])
        )
    print(f"int8 top-1 (kalibrasyon örneklemi, yasal maske): {uyum / len(secili):.3f}")

    meta_yolu = args.cikti_dizini / "dsa_meta.json"
    meta = json.loads(meta_yolu.read_text(encoding="utf-8")) if meta_yolu.exists() else {}
    meta.update({"onnx": int8.name, "boyut_mb": round(boyut, 2), "nicemleme": yontem})
    meta_yolu.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"meta güncellendi: {meta_yolu}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
