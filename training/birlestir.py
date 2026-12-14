"""Etiket dilimlerini tek dosyada birleştirir.

Kullanım::

    python training/birlestir.py --dizin veri --desen "etiketler_*.npz" \
        --cikti veri/etiketler.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description="Etiket dilimlerini birleştirir.")
    ap.add_argument("--dizin", type=Path, default=Path("veri"))
    ap.add_argument("--desen", default="etiketler_*.npz")
    ap.add_argument("--cikti", type=Path, default=Path("veri/etiketler.npz"))
    args = ap.parse_args()

    parcalar = sorted(args.dizin.glob(args.desen))
    if not parcalar:
        print("HATA: dilim bulunamadı")
        return 1

    alanlar = ("fen", "oyun", "frm", "to", "promo", "cp")
    toplam: dict[str, list[np.ndarray]] = {a: [] for a in alanlar}
    derinlik = 0
    for yol in parcalar:
        veri = np.load(yol, allow_pickle=False)
        for a in alanlar:
            toplam[a].append(veri[a])
        derinlik = int(veri["derinlik"]) if "derinlik" in veri else derinlik
        print(f"  {yol.name}: {len(veri['fen'])}")

    birlesik = {a: np.concatenate(toplam[a]) for a in alanlar}
    args.cikti.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.cikti, derinlik=np.int32(derinlik), **birlesik)
    print(f"birleşti: {len(birlesik['fen'])} etiket · {args.cikti}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
