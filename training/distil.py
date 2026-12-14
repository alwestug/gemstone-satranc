"""Damıtma eğitimi — Stockfish etiketlerinden küçük ağ.

Öğretmen: Stockfish (derinlik ``D``). Öğrenci: ~1,1 M parametreli CNN.
Kayıp: değerlendirme (MSE) + çarpanlara ayrılmış politika (from/to) + terfi.

Hız notu: pozisyon kodlaması (FEN → 18×8×8) **bir kez** yapılıp bellekte
``int8`` dizi olarak tutulur. Böylece her turda yalnızca ileri/geri geçiş
hesaplanır; CPU'da 210 bin pozisyonla 14 tur birkaç saat değil, dakikalar alır.

Kullanım::

    python training/distil.py --etiketler veri/etiketler.npz --cikti model/dsa.pt
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from chesscoach.dsa import PLANES, encode_board

# ------------------------------------------------------------------- model


class DsaNet(nn.Module):
    def __init__(self, planes: int = PLANES, kanal: tuple[int, int, int] = (40, 80, 80),
                 gizli: int = 320) -> None:
        super().__init__()
        c1, c2, c3 = kanal
        self.govde = nn.Sequential(
            nn.Conv2d(planes, c1, 3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c1, c2, 3, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.Conv2d(c2, c3, 3, padding=1, bias=False),
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=True),
        )
        self.yogun = nn.Sequential(nn.Flatten(), nn.Linear(c3 * 64, gizli), nn.ReLU(inplace=True))
        self.deger = nn.Linear(gizli, 1)
        self.kaynak = nn.Linear(gizli, 64)
        self.hedef = nn.Linear(gizli, 64)
        self.terfi = nn.Linear(gizli, 5)

    def forward(self, x: torch.Tensor):
        h = self.yogun(self.govde(x))
        return (
            torch.tanh(self.deger(h)).squeeze(-1),
            self.kaynak(h),
            self.hedef(h),
            self.terfi(h),
        )


# -------------------------------------------------------------------- veri
def kodla(fens: np.ndarray, ilerleme: int = 20000) -> np.ndarray:
    """FEN dizisini ``(N, 18, 8, 8) int8`` tensöre çevirir."""
    n = len(fens)
    x = np.empty((n, PLANES, 8, 8), dtype=np.int8)
    basla = time.time()
    for i, fen in enumerate(fens):
        x[i] = encode_board(chess.Board(str(fen))).astype(np.int8)
        if ilerleme and (i + 1) % ilerleme == 0:
            print(f"  kodlandı {i + 1}/{n} · {time.time() - basla:.0f} sn", flush=True)
    return x


def _ayir(oyun: np.ndarray, tohum: int = 7) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Oyun bazında ayırır: aynı oyunun kareleri iki kümede birden olmaz."""
    rng = np.random.default_rng(tohum)
    benzersiz = np.unique(oyun)
    rng.shuffle(benzersiz)
    n = len(benzersiz)
    egitim = set(benzersiz[: int(n * 0.90)].tolist())
    dogrulama = set(benzersiz[int(n * 0.90): int(n * 0.95)].tolist())
    test = set(benzersiz[int(n * 0.95):].tolist())

    def maske(kume: set[int]) -> np.ndarray:
        return np.array([i for i, o in enumerate(oyun) if int(o) in kume], dtype=np.int64)

    return maske(egitim), maske(dogrulama), maske(test)


@torch.no_grad()
def _top1(net: nn.Module, x: np.ndarray, frm: np.ndarray, to: np.ndarray,
          sinir: int = 8000, parca: int = 1024) -> float:
    """Yaklaşık top-1: (from, to) ortak argmax'ı.

    Yasal maske kullanmaz (o, ``dsa_olcum`` içinde ve FEN gerektirir). Hedef
    zaten yasal olduğundan bu üst sınır değil, alt sınırdır: maskeli ölçüm
    buradan daha yüksek çıkar.
    """
    net.eval()
    n = min(len(x), sinir) if sinir else len(x)
    dogru = 0
    for i in range(0, n, parca):
        xb = torch.from_numpy(x[i: i + parca].astype(np.float32))
        _, f, t, _ = net(xb)
        tahmin = (f.unsqueeze(2) + t.unsqueeze(1)).flatten(1).argmax(dim=1)
        gercek = torch.from_numpy(frm[i: i + parca].astype(np.int64)) * 64 + torch.from_numpy(
            to[i: i + parca].astype(np.int64)
        )
        dogru += int((tahmin == gercek).sum())
    return dogru / max(1, n)


KONFIG: dict = {"planes": PLANES, "kanal": (32, 64, 64), "gizli": 256}


def egit(args) -> dict:
    torch.manual_seed(args.tohum)
    np.random.seed(args.tohum)
    torch.set_num_threads(args.is_parcacigi)

    veri = dict(np.load(args.etiketler, allow_pickle=False))
    egitim_i, dogrulama_i, test_i = _ayir(veri["oyun"], args.tohum)
    if args.sinir:
        egitim_i = egitim_i[: args.sinir]
    print(f"eğitim {len(egitim_i)} · doğrulama {len(dogrulama_i)} · test {len(test_i)}", flush=True)

    print("kodlama (bir kez)...", flush=True)
    t0 = time.time()
    X = kodla(veri["fen"])
    print(f"kodlama bitti: {X.nbytes / 1e6:.0f} MB · {time.time() - t0:.0f} sn", flush=True)

    frm = veri["frm"].astype(np.int64)
    to = veri["to"].astype(np.int64)
    promo = veri["promo"].astype(np.int64)
    # Değer hedefi **sıradaki oyuncunun** bakışından: Stockfish cp'si beyaz
    # bakışındadır; siyah sırasındayken işaret çevrilir. Arayüz de bu yönü
    # kullanır (engine.evaluate ile aynı sözleşme).
    beyaz_sira = np.array(
        [chess.Board(str(f)).turn == chess.WHITE for f in veri["fen"]], dtype=bool
    )
    cp_stm = np.where(beyaz_sira, veri["cp"].astype(np.float32), -veri["cp"].astype(np.float32))
    deger = np.tanh(np.clip(cp_stm, -args.deger_olcek, args.deger_olcek) / args.deger_olcek)

    net = DsaNet(**KONFIG)
    print(f"parametre: {sum(p.numel() for p in net.parameters()) / 1e6:.3f} M", flush=True)
    iyilestirici = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.agirlik_cezasi)
    zamanlayici = torch.optim.lr_scheduler.CosineAnnealingLR(iyilestirici, T_max=args.epoch)

    rng = np.random.default_rng(args.tohum)
    en_iyi = -1.0
    gecmis: list[dict] = []

    for epoch in range(1, args.epoch + 1):
        net.train()
        basla = time.time()
        sira = rng.permutation(len(egitim_i))
        toplam = 0.0
        adim = 0
        for i in range(0, len(sira), args.batch):
            sec = egitim_i[sira[i: i + args.batch]]
            xb = torch.from_numpy(X[sec].astype(np.float32))
            vb = torch.from_numpy(deger[sec])
            fb = torch.from_numpy(frm[sec])
            tb = torch.from_numpy(to[sec])
            pb = torch.from_numpy(promo[sec])

            v, f, t, p = net(xb)
            kayip = args.deger_agirlik * F.mse_loss(v, vb)
            kayip = kayip + F.cross_entropy(f, fb) + F.cross_entropy(t, tb)
            terfi_m = pb > 0
            if terfi_m.any():
                kayip = kayip + 0.5 * F.cross_entropy(p[terfi_m], pb[terfi_m])
            iyilestirici.zero_grad(set_to_none=True)
            kayip.backward()
            iyilestirici.step()
            toplam += kayip.detach().item()
            adim += 1
        zamanlayici.step()

        d_top1 = _top1(net, X[dogrulama_i], frm[dogrulama_i], to[dogrulama_i], sinir=8000)
        kayit = {
            "epoch": epoch,
            "kayip": round(toplam / max(1, adim), 4),
            "dogrulama_top1": round(d_top1, 4),
            "sn": round(time.time() - basla, 1),
        }
        gecmis.append(kayit)
        print(
            f"epoch {epoch:2d} · kayıp {kayit['kayip']:.3f} · "
            f"doğrulama top-1 {d_top1:.3f} · {kayit['sn']:.0f} sn",
            flush=True,
        )
        if d_top1 > en_iyi:
            en_iyi = d_top1
            torch.save(
                {
                    "state_dict": net.state_dict(),
                    "config": KONFIG,
                    "metrik": {"dogrulama_top1": d_top1, "epoch": epoch},
                },
                args.cikti,
            )

    t_top1 = _top1(net, X[test_i], frm[test_i], to[test_i])
    print(f"test top-1 (oyun bazında ayrık): {t_top1:.4f}", flush=True)

    args.cikti.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": net.state_dict(),
            "config": KONFIG,
            "metrik": {"dogrulama_top1": en_iyi, "test_top1": t_top1},
        },
        args.cikti,
    )
    meta = {
        "ad": "Damıtılmış Satranç Ağı (DSA)",
        "girdi": [1, PLANES, 8, 8],
        "cikti": ["value", "from_logits", "to_logits", "promo_logits"],
        "deger_olcegi": args.deger_olcek,
        "deger_bakisi": "siradaki_oyuncu",
        "egitim_ornek": int(len(egitim_i)),
        "dogrulama_ornek": int(len(dogrulama_i)),
        "test_ornek": int(len(test_i)),
        "dogrulama_top1": round(en_iyi, 4),
        "test_top1": round(t_top1, 4),
        "ogretmen": "Stockfish",
        "ogretmen_derinlik": int(veri["derinlik"]) if "derinlik" in veri else None,
        "tohum": args.tohum,
        "epoch": args.epoch,
        "gecmis": gecmis,
    }
    (args.cikti.parent / "dsa_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"kaydedildi: {args.cikti}", flush=True)
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description="Stockfish etiketlerinden DSA ağını eğitir.")
    ap.add_argument("--etiketler", type=Path, default=Path("veri/etiketler.npz"))
    ap.add_argument("--cikti", type=Path, default=Path("model/dsa.pt"))
    ap.add_argument("--epoch", type=int, default=12)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--tohum", type=int, default=7)
    ap.add_argument("--is-parcacigi", type=int, default=8, help="torch CPU iş parçacığı")
    ap.add_argument("--deger-olcek", type=float, default=1200.0, help="değer hedefi ±cp sınırı")
    ap.add_argument("--deger-agirlik", type=float, default=1.5)
    ap.add_argument("--agirlik-cezasi", type=float, default=3e-4)
    ap.add_argument("--kanal", default="32,64,64", help="evrişim kanalları")
    ap.add_argument("--gizli", type=int, default=256)
    ap.add_argument("--sinir", type=int, default=0, help="hızlı deneme için eğitim örneği sınırı")
    args = ap.parse_args()
    KONFIG["kanal"] = tuple(int(x) for x in str(args.kanal).split(","))
    KONFIG["gizli"] = int(args.gizli)
    egit(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
