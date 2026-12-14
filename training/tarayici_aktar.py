"""İki ağı (taş tanıma + DSA) tarayıcı için tek bir `agirliklar.js` dosyasına aktarır.

Amaç: kurulum gerektirmeyen, `file://` ile bile açılabilen bir demo. Bu yüzden
evrişim katmanlarındaki BatchNorm katsayıları **evrişime katlanır** (fold);
tarayıcıda yalnızca `conv3x3 + ReLU` ve `linear` gerekir.

Çıktı biçimi::

    window.AGIRLIKLAR = {
      "tas":  {"siniflar": [...], "mean": [...], "std": [...],
               "convs": [{"w": {"b64": "...", "shape": [o,c,3,3]}, "b": {...}}, ...],
               "fc": {"w": ..., "b": ...}},
      "dsa":  {"deger_olcek": 1200, "convs": [...], "yogun": ..., "baskalar": {...}}
    }

Kullanım::

    python training/tarayici_aktar.py
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import torch

KOK = Path(__file__).resolve().parent.parent
MODEL = KOK / "model"
CIKTI = KOK / "docs" / "demo" / "agirliklar.js"


def _b64(dizi: np.ndarray) -> dict:
    dizi = np.ascontiguousarray(dizi.astype(np.float32))
    return {
        "b64": base64.b64encode(dizi.tobytes()).decode("ascii"),
        "shape": list(dizi.shape),
    }


def _katla_bn(conv_w: np.ndarray, conv_b: np.ndarray, bn) -> tuple[np.ndarray, np.ndarray]:
    """BatchNorm2d'yi evrişime katar: y = conv(x)*s + t."""
    gamma = bn.weight.detach().numpy().astype(np.float32)
    beta = bn.bias.detach().numpy().astype(np.float32)
    mean = bn.running_mean.detach().numpy().astype(np.float32)
    var = bn.running_var.detach().numpy().astype(np.float32)
    s = gamma / np.sqrt(var + float(bn.eps))
    w = conv_w * s[:, None, None, None]
    b = (conv_b - mean) * s + beta
    return w.astype(np.float32), b.astype(np.float32)


def tas_agi() -> dict:
    raw = np.load(MODEL / "chess_cnn.npz")
    meta = json.loads((MODEL / "model.json").read_text(encoding="utf-8"))
    convs = []
    i = 1
    while f"conv{i}_w" in raw:
        convs.append(
            {
                "w": _b64(raw[f"conv{i}_w"]),
                "b": _b64(raw[f"conv{i}_b"]),
            }
        )
        i += 1
    return {
        "siniflar": meta["classes"],
        "mean": [float(x) for x in meta["mean"]],
        "std": [float(x) for x in meta["std"]],
        "girdi": int(meta.get("input_size", 64)),
        "convs": convs,
        "fc": {"w": _b64(raw["fc_w"]), "b": _b64(raw["fc_b"])},
    }


def dsa_agi() -> dict:
    import sys

    sys.path.insert(0, str(KOK / "training"))
    from distil import DsaNet

    kayit = torch.load(MODEL / "dsa.pt", map_location="cpu", weights_only=False)
    cfg = kayit["config"]
    net = DsaNet(**cfg)
    net.load_state_dict(kayit["state_dict"])
    net.eval()
    meta = json.loads((MODEL / "dsa_meta.json").read_text(encoding="utf-8"))

    convs = []
    # govde sıralaması: Conv(0), BN(1), ReLU(2), Conv(3), BN(4), ...
    for idx in (0, 3, 6):
        conv = net.govde[idx]
        bn = net.govde[idx + 1]
        cw = conv.weight.detach().numpy()
        cb = np.zeros(cw.shape[0], dtype=np.float32)
        w, b = _katla_bn(cw, cb, bn)
        convs.append({"w": _b64(w), "b": _b64(b)})

    return {
        "kanal": list(cfg["kanal"]),
        "gizli": int(cfg["gizli"]),
        "deger_olcek": float(meta.get("deger_olcegi", 1200.0)),
        "convs": convs,
        "yogun": {"w": _b64(net.yogun[1].weight.detach().numpy()), "b": _b64(net.yogun[1].bias.detach().numpy())},
        "deger": {"w": _b64(net.deger.weight.detach().numpy()), "b": _b64(net.deger.bias.detach().numpy())},
        "kaynak": {"w": _b64(net.kaynak.weight.detach().numpy()), "b": _b64(net.kaynak.bias.detach().numpy())},
        "hedef": {"w": _b64(net.hedef.weight.detach().numpy()), "b": _b64(net.hedef.bias.detach().numpy())},
        "terfi": {"w": _b64(net.terfi.weight.detach().numpy()), "b": _b64(net.terfi.bias.detach().numpy())},
    }


def main() -> int:
    CIKTI.parent.mkdir(parents=True, exist_ok=True)
    veri = {"tas": tas_agi(), "dsa": dsa_agi()}
    metin = "window.AGIRLIKLAR = " + json.dumps(veri, separators=(",", ":")) + ";\n"
    CIKTI.write_text(metin, encoding="utf-8")
    print(f"yazıldı: {CIKTI} ({CIKTI.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
