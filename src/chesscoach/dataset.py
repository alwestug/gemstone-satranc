"""Sentetik veri üretimi ve şablonlardan eğitim seti hazırlama.

Gerçek taş fotoğrafları olmadan da boru hattını çalıştırmak için Unicode
satranç sembollerinden sentetik kareler üretilir. Kullanıcı kendi taşlarını
``data/templates/`` altına topladığında, aynı betik bu gerçek örnekleri
büyütüp eğitim setine çevirir.
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Iterable

import numpy as np

from . import recognize
from .config import TEMPLATES_DIR
from .render import get_font

FOLDERS = recognize.CLASS_FOLDERS


def _rng(seed: int | None = None) -> random.Random:
    return random.Random(seed)


def _background(size: int, rng: random.Random) -> np.ndarray:
    """Ahşap/renkli/desenli rastgele kare arka planı."""
    palet = [
        (240, 217, 181), (181, 136, 99), (235, 235, 225), (118, 150, 86),
        (210, 210, 210), (200, 170, 130), (160, 160, 165), (225, 200, 160),
    ]
    base = np.array(rng.choice(palet), dtype=np.float32)
    arr = np.ones((size, size, 3), dtype=np.float32) * base
    # Hafif dikey gradyan
    ramp = np.linspace(-1, 1, size, dtype=np.float32)[:, None, None]
    arr += ramp * rng.uniform(-12, 12)
    # Doku: yumuşak, düşük frekanslı ahşap tanesi (kamera görüntüsüne benzer)
    if rng.random() < 0.6:
        small = np.array([[rng.uniform(-1, 1) for _ in range(4)] for _ in range(4)], dtype=np.float32)
        import cv2
        texture = cv2.resize(small, (size, size), interpolation=cv2.INTER_CUBIC)
        arr += texture[:, :, None] * rng.uniform(2, 7)
        arr = cv2.GaussianBlur(arr, (0, 0), 0.8)
    # Hafif pozlama farkı
    arr += rng.gauss(0, 2.0)
    return np.clip(arr, 0, 255).astype(np.uint8)


def make_cell(label: str, size: int = 64, seed: int | None = None) -> np.ndarray:
    """Tek bir kare görüntüsü üretir (BGR). ``label`` '.', 'P', 'n' vb."""
    from PIL import Image, ImageDraw, ImageFilter

    rng = _rng(seed)
    bg = _background(size, rng)
    img = Image.fromarray(bg[:, :, ::-1])  # BGR -> RGB
    draw = ImageDraw.Draw(img)

    if label not in (".", "?", ""):
        glyph = recognize.PIECE_UNICODE.get(label, "")
        if glyph:
            font = get_font(max(10, int(size * rng.uniform(0.62, 0.90))))
            bbox = draw.textbbox((0, 0), glyph, font=font, stroke_width=2)
            w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
            # Rastgele konum; taşın kare dışına taşmasını sınırla
            margin = size * 0.12
            x = rng.uniform(margin, max(margin, size - w - margin)) - bbox[0]
            y = rng.uniform(margin, max(margin, size - h - margin)) - bbox[1]
            if label.isupper():
                fill, stroke = (248, 248, 244), (25, 25, 28)
            else:
                fill, stroke = (24, 24, 28), (230, 230, 226)
            # Gölge
            shadow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
            sd = ImageDraw.Draw(shadow)
            sd.text((x + 2, y + 3), glyph, font=font, fill=(0, 0, 0, 90), stroke_width=2, stroke_fill=(0, 0, 0, 90))
            img = Image.alpha_composite(img.convert("RGBA"), shadow).convert("RGB")
            draw = ImageDraw.Draw(img)
            draw.text((x, y), glyph, font=font, fill=fill, stroke_width=2, stroke_fill=stroke)

    # Hafif döndürme, bulanıklık, parlaklık
    angle = rng.uniform(-9, 9)
    if abs(angle) > 1:
        img = img.rotate(angle, resample=Image.BICUBIC, expand=False)
    if rng.random() < 0.35:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 1.1)))
    arr = np.array(img).astype(np.float32)
    arr *= rng.uniform(0.85, 1.15)
    arr += rng.uniform(-10, 10)
    arr += np.random.default_rng(seed).normal(0, rng.uniform(1.0, 5.0), arr.shape)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr[:, :, ::-1].copy()  # RGB -> BGR


def make_board(
    fen: str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    size: int = 640,
    seed: int | None = None,
    perspective: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Sentetik bir tahta görüntüsü ve (varsa) köşeleri üretir."""
    import chess
    import cv2

    from .render import render_board

    rng = _rng(seed)
    board = chess.Board(fen)
    img = render_board(board, size=size, style=rng.choice(["wood", "green", "blue"]))
    # Işık/gürültü
    arr = img.astype(np.float32)
    arr *= rng.uniform(0.9, 1.1)
    arr += rng.uniform(-8, 8)
    arr += np.random.default_rng(seed).normal(0, 3.0, arr.shape)
    img = np.clip(arr, 0, 255).astype(np.uint8)
    if not perspective:
        return img, None

    # Rastgele perspektif: tahtayı daha büyük bir tuvale yerleştir
    pad = int(size * 0.28)
    canvas_size = size + 2 * pad
    src = np.array([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]], dtype=np.float32)
    jitter = size * 0.06
    dst = src + np.array([
        [rng.uniform(-jitter, jitter), rng.uniform(-jitter, jitter)],
        [rng.uniform(-jitter, jitter), rng.uniform(-jitter, jitter)],
        [rng.uniform(-jitter, jitter), rng.uniform(-jitter, jitter)],
        [rng.uniform(-jitter, jitter), rng.uniform(-jitter, jitter)],
    ], dtype=np.float32) + pad
    matrix = cv2.getPerspectiveTransform(src, dst)
    canvas = np.full((canvas_size, canvas_size, 3), (35, 30, 26), dtype=np.uint8)
    warped = cv2.warpPerspective(img, matrix, (canvas_size, canvas_size))
    mask = cv2.warpPerspective(np.full((size, size), 255, dtype=np.uint8), matrix, (canvas_size, canvas_size))
    canvas[mask > 0] = warped[mask > 0]
    # Köşeleri geri hesapla
    corners = cv2.perspectiveTransform(src.reshape(-1, 1, 2), matrix).reshape(-1, 2)
    return canvas, corners


def generate_classification_dataset(
    out_dir: Path | str,
    per_class: int = 200,
    seed: int = 1234,
    classes: Iterable[str] | None = None,
    variant: str = "train",
) -> dict[str, int]:
    """Sınıf klasörleri + ``siniflar.txt`` içeren bir veri seti üretir."""
    import cv2

    out_dir = Path(out_dir)
    classes = list(classes or FOLDERS)
    images_dir = out_dir / "goruntuler"
    images_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "siniflar.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")
    counts: dict[str, int] = {}
    for ci, folder in enumerate(classes):
        label = recognize.FOLDER_TO_LABEL.get(folder, ".")
        target = images_dir / folder
        target.mkdir(parents=True, exist_ok=True)
        # Önceki üretimden kalan fazla örnekleri temizle (yalnızca kendi adlarımız).
        for eski in target.glob("ornek_*.jpg"):
            eski.unlink()
        for i in range(per_class):
            # Eğitim ve test setleri farklı tohum/dağılım kullanır.
            cell_seed = seed + ci * 100_003 + i * 17 + (0 if variant == "train" else 7_000_000)
            cell = make_cell(label, size=64, seed=cell_seed)
            cv2.imwrite(str(target / f"ornek_{i:04d}.jpg"), cell, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        counts[folder] = per_class
    return counts


def augment_template(image: np.ndarray, size: int = 64, seed: int | None = None) -> np.ndarray:
    """Toplanan gerçek şablonu rastgele büyütür (eğitim için)."""
    import cv2

    rng = _rng(seed)
    img = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    # Döndürme + ölçek + kaydırma
    angle = rng.uniform(-10, 10)
    scale = rng.uniform(0.82, 1.12)
    tx = rng.uniform(-0.08, 0.08) * size
    ty = rng.uniform(-0.08, 0.08) * size
    matrix = cv2.getRotationMatrix2D((size / 2, size / 2), angle, scale)
    matrix[0, 2] += tx
    matrix[1, 2] += ty
    img = cv2.warpAffine(img, matrix, (size, size), borderMode=cv2.BORDER_REFLECT_101)
    # Renk/parlaklık
    img = img.astype(np.float32)
    img *= rng.uniform(0.85, 1.15)
    img += rng.uniform(-12, 12)
    # Rastgele renk tonu (arka planı çeşitlendir)
    tint = np.array([rng.uniform(-10, 10), rng.uniform(-10, 10), rng.uniform(-10, 10)], dtype=np.float32)
    img += tint.reshape(1, 1, 3)
    # Bulanıklık / gürültü
    if rng.random() < 0.35:
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.2, 0.9))
    img += np.random.default_rng(seed).normal(0, rng.uniform(1.0, 5.0), img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def templates_to_dataset(
    out_dir: Path | str,
    per_class: int = 220,
    seed: int = 42,
    templates_dir: Path | str | None = None,
) -> dict[str, int]:
    """``data/templates`` altındaki gerçek örnekleri çoğaltıp veri seti yapar."""
    import cv2

    templates_dir = Path(templates_dir) if templates_dir else TEMPLATES_DIR
    out_dir = Path(out_dir)
    images_dir = out_dir / "goruntuler"
    images_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "siniflar.txt").write_text("\n".join(FOLDERS) + "\n", encoding="utf-8")
    counts: dict[str, int] = {}
    for ci, folder in enumerate(FOLDERS):
        label = recognize.FOLDER_TO_LABEL.get(folder, ".")
        source = templates_dir / folder
        images = sorted(source.glob("*.png")) + sorted(source.glob("*.jpg")) if source.exists() else []
        target = images_dir / folder
        target.mkdir(parents=True, exist_ok=True)
        if images:
            for i in range(per_class):
                img = cv2.imread(str(images[i % len(images)]))
                if img is None:
                    continue
                cell = augment_template(img, 64, seed + ci * 100_003 + i * 13)
                cv2.imwrite(str(target / f"ornek_{i:04d}.jpg"), cell, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            counts[folder] = per_class
        else:
            for i in range(per_class):
                cell = make_cell(label, 64, seed + ci * 100_003 + i * 19 + 500_000)
                cv2.imwrite(str(target / f"ornek_{i:04d}.jpg"), cell, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            counts[folder] = per_class
    return counts
