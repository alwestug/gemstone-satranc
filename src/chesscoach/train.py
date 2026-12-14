"""Küçük CNN eğitimi, doğrulama ve model dışa aktarma.

Model 64×64 RGB kareyi 13 sınıftan birine (12 taş + boş kare) ayırır. Eğitim
için sentetik Unicode taş görselleri ve kullanıcının topladığı gerçek şablonlar
birlikte kullanılır. Eğitim bittikten sonra:

* ``model/chess_cnn.pt``  — PyTorch ağırlıkları (yeniden eğitim için)
* ``model/chess_cnn.npz`` — NumPy ağırlıkları (ONNX olmadan da çalışır)
* ``model/chess_cnn.onnx``— ONNX (varsa; TIDL/onnxruntime için)
* ``model/model.json``    — sınıf listesi ve normalizasyon bilgisi

Eğitim yalnızca geliştirme makinesinde yapılır; kart üzerinde yalnızca çıkarım
çalışır.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

import numpy as np

from . import dataset, recognize
from .config import DATA_DIR, MODEL_DIR, TEMPLATES_DIR

INPUT_SIZE = 64
NUM_CLASSES = len(recognize.CLASS_FOLDERS)
TRAIN_SET_DIR = DATA_DIR / "train-set"
VAL_SET_DIR = DATA_DIR / "val-set"

# Eğitimde kullanılan normalizasyon (recognize.CNN_MEAN/STD ile aynı olmalı).
MEAN = recognize.CNN_MEAN
STD = recognize.CNN_STD


def build_model(num_classes: int = NUM_CLASSES):
    """Eğitim için Conv-BN-ReLU yığını döndürür (torch tembel içe aktarılır)."""
    import torch.nn as nn

    class ChessCellNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 8, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(8),
                nn.ReLU(inplace=True),
                nn.Conv2d(8, 16, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(16),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, 24, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(24),
                nn.ReLU(inplace=True),
                nn.Conv2d(24, 32, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
            )
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.classifier = nn.Linear(32, num_classes)

        def forward(self, x):
            x = self.features(x)
            x = self.pool(x).flatten(1)
            return self.classifier(x)

    return ChessCellNet()


class _CellDataset:
    """Klasörlerden 64×64 kare okuyan, isteğe bağlı büyüten veri kümesi."""

    def __init__(self, root: Path, classes: list[str], augment: bool = False, seed: int = 0) -> None:
        self.root = Path(root)
        self.classes = list(classes)
        self.augment = augment
        self.seed = seed
        self.samples: list[tuple[Path, int]] = []
        for index, folder in enumerate(self.classes):
            dizin = self.root / "goruntuler" / folder
            if not dizin.exists():
                continue
            for path in sorted(dizin.glob("*")):
                if path.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp"):
                    self.samples.append((path, index))
        self._counter = 0

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        import cv2
        import torch

        path, label = self.samples[index]
        image = cv2.imread(str(path))
        if image is None:
            image = np.zeros((INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8)
        if self.augment:
            self._counter += 1
            image = dataset.augment_template(image, INPUT_SIZE, self.seed + self._counter)
        else:
            image = cv2.resize(image, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - np.asarray(MEAN, dtype=np.float32)) / np.asarray(STD, dtype=np.float32)
        tensor = torch.from_numpy(np.transpose(rgb, (2, 0, 1)))
        return tensor, label


def _as_torch_dataset(root: Path, classes: list[str], augment: bool, seed: int):
    """``_CellDataset`` sınıfını torch Dataset olarak kullanılabilir hale getirir."""
    import torch.utils.data as tud

    base = _CellDataset(root, classes, augment, seed)

    class _Wrapped(tud.Dataset):
        def __len__(self) -> int:
            return len(base)

        def __getitem__(self, index: int):
            return base[index]

    return _Wrapped()


def prepare_datasets(
    per_class: int = 160,
    val_per_class: int = 40,
    seed: int = 42,
    log: Callable[[str], None] | None = None,
) -> tuple[Path, Path]:
    """Eğitim ve doğrulama klasörlerini hazırlar (gerçek şablon varsa kullanır)."""
    log = log or (lambda _msg: None)
    TRAIN_SET_DIR.mkdir(parents=True, exist_ok=True)
    VAL_SET_DIR.mkdir(parents=True, exist_ok=True)

    gercek = sum(
        1
        for folder in recognize.CLASS_FOLDERS
        if (TEMPLATES_DIR / folder).exists()
        and any((TEMPLATES_DIR / folder).glob("*.*"))
    )
    if gercek >= 6:
        log(f"Gerçek şablonlar bulundu ({gercek} sınıf); eğitim seti şablonlardan büyütülüyor.")
        dataset.templates_to_dataset(TRAIN_SET_DIR, per_class=per_class, seed=seed)
    else:
        log("Gerçek şablon yok; sentetik taş görselleriyle eğitim seti üretiliyor.")
        dataset.generate_classification_dataset(
            TRAIN_SET_DIR, per_class=per_class, seed=seed, variant="train"
        )
    log("Doğrulama seti (farklı tohum) üretiliyor…")
    dataset.generate_classification_dataset(
        VAL_SET_DIR, per_class=val_per_class, seed=seed + 991, variant="val"
    )
    return TRAIN_SET_DIR, VAL_SET_DIR


def _fold_bn(model):
    """Conv+BN çiftlerini tek Conv'a indirger; çıkarım için sade ağ döndürür."""
    import torch
    import torch.nn as nn

    folds = []
    index = 0
    modules = list(model.features.children())
    while index < len(modules):
        conv = modules[index]
        if (
            index + 1 < len(modules)
            and isinstance(conv, nn.Conv2d)
            and isinstance(modules[index + 1], nn.BatchNorm2d)
        ):
            bn = modules[index + 1]
            gamma = bn.weight.detach()
            beta = bn.bias.detach()
            mean = bn.running_mean
            var = bn.running_var
            eps = bn.eps
            std = torch.sqrt(var + eps)
            w = conv.weight.detach() * (gamma / std).reshape(-1, 1, 1, 1)
            b = beta - gamma * mean / std
            folds.append((w.clone(), b.clone()))
            index += 2
        else:
            index += 1

    class Folded(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.convs = nn.ModuleList()
            self.classifier = model.classifier
            for w, b in folds:
                kat = nn.Conv2d(w.shape[1], w.shape[0], 3, stride=2, padding=1, bias=True)
                kat.weight.data.copy_(w)
                kat.bias.data.copy_(b)
                self.convs.append(kat)

        def forward(self, x):
            for kat in self.convs:
                x = torch.relu(kat(x))
            x = x.mean(dim=(2, 3))
            return self.classifier(x)

    folded = Folded().eval()
    return folded


def _export_numpy(folded, model_dir: Path, classes: list[str]) -> Path:
    path = model_dir / "chess_cnn.npz"
    arrays: dict[str, np.ndarray] = {}
    for i, conv in enumerate(folded.convs, start=1):
        arrays[f"conv{i}_w"] = conv.weight.detach().cpu().numpy().astype(np.float32)
        arrays[f"conv{i}_b"] = conv.bias.detach().cpu().numpy().astype(np.float32)
    arrays["fc_w"] = folded.classifier.weight.detach().cpu().numpy().astype(np.float32)
    arrays["fc_b"] = folded.classifier.bias.detach().cpu().numpy().astype(np.float32)
    np.savez_compressed(path, **arrays)
    return path


def _export_onnx(folded, model_dir: Path, log: Callable[[str], None]) -> Path | None:
    import torch

    path = model_dir / "chess_cnn.onnx"
    dummy = torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE, dtype=torch.float32)
    try:
        torch.onnx.export(
            folded,
            dummy,
            str(path),
            input_names=["input"],
            output_names=["logits"],
            opset_version=17,
            dynamo=False,
            do_constant_folding=True,
        )
        log(f"ONNX modeli yazıldı: {path.name}")
        return path
    except Exception as exc:  # onnx paketi yoksa buraya düşer
        log(
            "ONNX dışa aktarma atlandı "
            f"({type(exc).__name__}: {str(exc)[:120]}). "
            "`pip install onnx` sonrası tekrar deneyin; NumPy model yine de çalışır."
        )
        return None


def _accuracy(model, loader) -> float:
    import torch

    model.eval()
    dogru = 0
    toplam = 0
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images)
            tahmin = logits.argmax(dim=1)
            dogru += int((tahmin == labels).sum().item())
            toplam += int(labels.numel())
    return dogru / max(1, toplam)


def train_model(
    model_dir: Path | str = MODEL_DIR,
    epochs: int = 8,
    samples_per_class: int = 160,
    log: Callable[[str], None] | None = None,
    seed: int = 42,
) -> dict:
    """Modeli eğitir; ağırlıkları kaydeder ve doğruluk özetini döndürür."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    log = log or (lambda _msg: None)
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)

    baslangic = time.time()
    train_dir, val_dir = prepare_datasets(per_class=samples_per_class, seed=seed, log=log)
    classes = list(recognize.CLASS_FOLDERS)

    train_ds = _as_torch_dataset(train_dir, classes, augment=True, seed=seed + 7)
    val_ds = _as_torch_dataset(val_dir, classes, augment=False, seed=seed)
    if len(train_ds) == 0:
        raise RuntimeError("Eğitim örneği bulunamadı; veri seti üretilemedi")
    log(f"Eğitim örneği: {len(train_ds)} · doğrulama: {len(val_ds)} · sınıf: {len(classes)}")

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=0, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=0)

    model = build_model(len(classes))
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    en_iyi = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        toplam_kayip = 0.0
        ornek = 0
        for images, labels in train_loader:
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            toplam_kayip += float(loss.item()) * int(labels.numel())
            ornek += int(labels.numel())
        scheduler.step()
        val_acc = _accuracy(model, val_loader)
        en_iyi = max(en_iyi, val_acc)
        log(
            f"Tur {epoch}/{epochs} · kayıp {toplam_kayip / max(1, ornek):.3f} · "
            f"doğrulama doğruluğu {val_acc * 100:.1f}%"
        )

    model.eval()
    folded = _fold_bn(model)
    torch.save(model.state_dict(), model_dir / "chess_cnn.pt")
    npz_path = _export_numpy(folded, model_dir, classes)
    onnx_path = _export_onnx(folded, model_dir, log)

    meta = {
        "classes": classes,
        "input_size": INPUT_SIZE,
        "mean": list(MEAN),
        "std": list(STD),
        "accuracy": round(en_iyi, 4),
        "epochs": epochs,
        "samples_per_class": samples_per_class,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "framework": "pytorch",
        "onnx": bool(onnx_path),
        "sure_sn": round(time.time() - baslangic, 1),
    }
    (model_dir / "model.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log(f"Model kaydedildi: {npz_path.name}" + (" + ONNX" if onnx_path else ""))
    return {
        "accuracy": en_iyi,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "epochs": epochs,
        "npz": str(npz_path),
        "onnx": str(onnx_path) if onnx_path else None,
        "seconds": round(time.time() - baslangic, 1),
    }
