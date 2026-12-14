"""Kare görüntüsünden taş tanıma.

İki arka uç vardır:

* ``TemplateBank`` — kullanıcının kendi taşlarından toplanan görüntülerle en
  yakın komşu (correlation). Hızlıdır, kamera görüntüsünde güvenilirdir.
* ``CNNBank`` — küçük bir evrişimli sinir ağı (ONNX). Kart üzerinde TIDL
  hızlandırıcısında çalışabilir. Model ``model/chess_cnn.onnx`` dosyasından
  yüklenir.

Her iki arka uç da 64 kareyi tek seferde (batch) sınıflandırır; böylece kamera
döngüsünde kare kare Python döngüsü maliyeti oluşmaz.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from . import geometry
from .config import MODEL_DIR, TEMPLATES_DIR

EMPTY = "."
UNKNOWN = "?"

PIECE_LABELS = ["P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k"]
ALL_LABELS = PIECE_LABELS + [EMPTY]

# Sınıf klasörü sırası — modelin çıkış sırası ve test-seti/siniflar.txt ile aynı.
CLASS_FOLDERS = [
    "bos",
    "wP", "wN", "wB", "wR", "wQ", "wK",
    "bP", "bN", "bB", "bR", "bQ", "bK",
]
FOLDER_TO_LABEL = {
    "bos": EMPTY,
    "wP": "P", "wN": "N", "wB": "B", "wR": "R", "wQ": "Q", "wK": "K",
    "bP": "p", "bN": "n", "bB": "b", "bR": "r", "bQ": "q", "bK": "k",
}
LABEL_TO_FOLDER = {v: k for k, v in FOLDER_TO_LABEL.items()}

PIECE_UNICODE = {
    "P": "♙", "N": "♘", "B": "♗", "R": "♖", "Q": "♕", "K": "♔",
    "p": "♟", "n": "♞", "b": "♝", "r": "♜", "q": "♛", "k": "♚",
    EMPTY: "",
}

# Arka plandan "belirgin" sayılan parlaklık farkı (0..1).
CONTRAST_DELTA = 0.08

# CNN girdi normalizasyonu (eğitim betiğiyle aynı)
CNN_MEAN = (0.485, 0.456, 0.406)
CNN_STD = (0.229, 0.224, 0.225)


def label_to_folder(label: str) -> str:
    if label not in LABEL_TO_FOLDER:
        raise ValueError(f"geçersiz etiket: {label!r}")
    return LABEL_TO_FOLDER[label]


def folder_to_label(folder: str) -> str | None:
    return FOLDER_TO_LABEL.get(folder)


def _piece_score(gray: np.ndarray) -> float:
    """Karede taş olma olasılığı (0 = boş, 1 = belirgin taş).

    İki ipucu birleştirilir: merkez ile kenar arasındaki parlaklık farkı ve
    kenar yoğunluğu. Düz zeminli/ahşap boş karelerde ikisi de düşüktür; taşın
    gövdesi ve dış hattı ikisini de yükseltir. Böylece parlaklık değişimlerine
    dayalı eski piksel sayımından daha kararlıdır.
    """
    import cv2

    h, w = gray.shape[:2]
    if h < 8 or w < 8:
        return 0.0
    center = gray[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
    ring = np.concatenate(
        [
            gray[: h // 5].ravel(),
            gray[-h // 5 :].ravel(),
            gray[:, : w // 5].ravel(),
            gray[:, -w // 5 :].ravel(),
        ]
    )
    contrast = abs(float(np.median(center)) - float(np.median(ring)))
    kenar = cv2.Canny((gray * 255).astype(np.uint8), 40, 120)
    edge = float(np.mean(kenar > 0))
    return float(
        min(1.0, contrast / 0.10) * 0.7
        + min(1.0, max(0.0, edge - 0.02) / 0.10) * 0.3
    )


def analyze_cell(cell: np.ndarray, size: int = 32) -> tuple[np.ndarray, float, float]:
    """Kareyi sabit boyutlu, arka plandan arındırılmış birim vektöre çevirir.

    Returns:
        ``(feature, energy, coverage)``. ``coverage`` arka plandan belirgin
        şekilde sapan piksel oranıdır; boş kare kararı bunu kullanır.
    """
    import cv2

    if cell is None or cell.size == 0:
        return np.zeros(size * size, dtype=np.float32), 0.0, 0.0

    img = cv2.resize(cell, (size, size), interpolation=cv2.INTER_AREA)
    if img.ndim == 2:
        gray = img.astype(np.float32)
    else:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray /= 255.0

    band = max(2, size // 8)
    patches = [gray[:band, :band], gray[:band, -band:], gray[-band:, :band], gray[-band:, -band:]]
    background = float(np.median([np.median(p) for p in patches]))

    difference = gray - background
    energy = float(np.mean(np.abs(difference)))
    coverage = _piece_score(gray)

    feature = difference - difference.mean()
    norm = float(np.linalg.norm(feature))
    if norm > 1e-6:
        feature /= norm
    return feature.ravel().astype(np.float32), energy, coverage


def normalize_cell(cell: np.ndarray, size: int = 32) -> tuple[np.ndarray, float]:
    feature, energy, _ = analyze_cell(cell, size)
    return feature, energy


def _flatten_cells(cells: Sequence[Sequence[np.ndarray]] | Sequence[np.ndarray]) -> list[np.ndarray]:
    if not cells:
        return []
    first = cells[0]
    if isinstance(first, np.ndarray):
        return list(cells)  # type: ignore[arg-type]
    return [cell for row in cells for cell in row]  # type: ignore[union-attr]


@dataclass
class Recognition:
    labels: list[list[str]]
    distances: list[list[float]]
    coverage: list[list[float]]
    confidence: float = 0.0

    @property
    def unknown_count(self) -> int:
        return sum(label == UNKNOWN for row in self.labels for label in row)

    @property
    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for row in self.labels:
            for label in row:
                out[label] = out.get(label, 0) + 1
        return out


class TemplateBank:
    """``data/templates/`` altındaki taş görüntülerinden oluşan şablon bankası."""

    def __init__(
        self,
        root: Path | str | None = None,
        size: int = 32,
        empty_coverage: float = 0.10,
        unknown_distance: float = 0.42,
    ) -> None:
        self.root = Path(root) if root is not None else TEMPLATES_DIR
        self.size = int(size)
        self.empty_coverage = float(empty_coverage)
        self.unknown_distance = float(unknown_distance)
        self.vectors: dict[str, np.ndarray] = {}
        self.counts_by_label: dict[str, int] = {}
        self._load()

    def _load(self) -> None:
        import cv2

        if not self.root.exists():
            return
        vectors: dict[str, list[np.ndarray]] = {}
        for folder in sorted(self.root.iterdir()):
            if not folder.is_dir():
                continue
            label = folder_to_label(folder.name)
            if label is None:
                continue
            for image_path in sorted(folder.glob("*")):
                if image_path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".bmp"):
                    continue
                image = cv2.imread(str(image_path))
                if image is None:
                    continue
                feature, _, _ = analyze_cell(image, self.size)
                vectors.setdefault(label, []).append(feature)
        for label, items in vectors.items():
            self.vectors[label] = np.stack(items).astype(np.float32)
            self.counts_by_label[label] = len(items)

    @property
    def labels(self) -> list[str]:
        return sorted(self.vectors)

    def counts(self) -> dict[str, int]:
        return dict(sorted(self.counts_by_label.items()))

    def __len__(self) -> int:
        return sum(len(v) for v in self.vectors.values())

    def __bool__(self) -> bool:
        return len(self) > 0

    def classify_batch(self, cells: Sequence[np.ndarray]) -> tuple[list[str], list[float], list[float]]:
        """Bir kare listesini etiketler. Dönen: etiket, mesafe, kapsama."""
        n = len(cells)
        labels = [UNKNOWN] * n
        distances = [float("inf")] * n
        coverages = [0.0] * n
        if n == 0:
            return labels, distances, coverages

        features = np.zeros((n, self.size * self.size), dtype=np.float32)
        for i, cell in enumerate(cells):
            feat, _, cov = analyze_cell(cell, self.size)
            features[i] = feat
            coverages[i] = cov

        # Boş kare şablonu toplandıysa o da bir sınıf gibi yarışır; böylece boş
        # karelerde eşik kararsız kalsa bile doğru etiket kazanır.
        candidate_labels = list(self.vectors)
        best_sim = np.full(n, -1.0, dtype=np.float32)
        best_label = np.array([UNKNOWN] * n, dtype=object)
        for label in candidate_labels:
            sims = features @ self.vectors[label].T  # (n, m)
            sim = sims.max(axis=1)
            mask = sim > best_sim
            if np.any(mask):
                best_sim[mask] = sim[mask]
                best_label[mask] = label

        for i in range(n):
            # Hızlı ve güvenilir boş kare yolu
            if coverages[i] < self.empty_coverage:
                labels[i] = EMPTY
                distances[i] = 0.0
                continue
            distance = max(0.0, 1.0 - float(best_sim[i]))
            secilen = str(best_label[i])
            if secilen != UNKNOWN and distance <= self.unknown_distance:
                labels[i] = secilen
                distances[i] = distance
            else:
                labels[i] = UNKNOWN
                distances[i] = distance
        return labels, distances, coverages

    def classify(self, cell: np.ndarray) -> tuple[str, float]:
        labels, distances, _ = self.classify_batch([cell])
        return labels[0], distances[0]


class CNNBank:
    """ONNX modeliyle kare sınıflandırma (TIDL/CUDA/CPU sağlayıcıları)."""

    def __init__(self, model_path: Path | str | None = None, meta_path: Path | str | None = None) -> None:
        import onnxruntime as ort

        self.model_path = Path(model_path) if model_path else MODEL_DIR / "chess_cnn.onnx"
        self.meta_path = Path(meta_path) if meta_path else MODEL_DIR / "model.json"
        if not self.model_path.exists():
            raise FileNotFoundError(f"CNN modeli bulunamadı: {self.model_path}")

        meta = {}
        if self.meta_path.exists():
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.classes: list[str] = meta.get("classes", CLASS_FOLDERS)
        self.input_size = int(meta.get("input_size", 64))
        self.mean = np.asarray(meta.get("mean", CNN_MEAN), dtype=np.float32)
        self.std = np.asarray(meta.get("std", CNN_STD), dtype=np.float32)

        available = ort.get_available_providers()
        tercih = ["TIDLExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
        providers = [p for p in tercih if p in available] or available
        self.session = ort.InferenceSession(str(self.model_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.providers = self.session.get_providers()

    def __len__(self) -> int:
        return len(self.classes)

    def __bool__(self) -> bool:
        return True

    def _preprocess(self, cells: Sequence[np.ndarray]) -> np.ndarray:
        import cv2

        batch = np.zeros((len(cells), 3, self.input_size, self.input_size), dtype=np.float32)
        for i, cell in enumerate(cells):
            if cell is None or cell.size == 0:
                continue
            img = cv2.resize(cell, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA)
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            rgb = (rgb - self.mean) / self.std
            batch[i] = np.transpose(rgb, (2, 0, 1))
        return batch

    def classify_batch(self, cells: Sequence[np.ndarray]) -> tuple[list[str], list[float], list[float]]:
        import cv2

        n = len(cells)
        if n == 0:
            return [], [], []
        batch = self._preprocess(cells)
        logits = self.session.run(None, {self.input_name: batch})[0]
        logits = np.asarray(logits, dtype=np.float32)
        if logits.ndim != 2:
            logits = logits.reshape(n, -1)
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = exp / np.maximum(exp.sum(axis=1, keepdims=True), 1e-9)
        idx = probs.argmax(axis=1)
        labels = [FOLDER_TO_LABEL.get(self.classes[int(i)], UNKNOWN) for i in idx]
        confidence = probs.max(axis=1)
        distances = (1.0 - confidence).astype(float).tolist()

        coverages = [cell_coverage(cell) for cell in cells]
        return labels, distances, coverages

    def classify(self, cell: np.ndarray) -> tuple[str, float]:
        labels, distances, _ = self.classify_batch([cell])
        return labels[0], distances[0]


def cell_coverage(cell: np.ndarray) -> float:
    """Karede taş olma puanı (boş kare kararı için; 0 = boş, 1 = taş)."""
    import cv2

    if cell is None or cell.size == 0:
        return 0.0
    if cell.ndim == 3:
        gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    else:
        gray = cell.astype(np.float32) / 255.0
    return _piece_score(gray)


class NumpyCNNBank:
    """NumPy ağırlıklarıyla CNN çıkarımı.

    ``model/chess_cnn.npz`` dosyasını kullanır. onnxruntime veya onnx paketi
    gerektirmez; böylece model ONNX'e aktarılamasa bile uygulama çalışır.
    """

    def __init__(self, weights_path: Path | str | None = None, meta_path: Path | str | None = None) -> None:
        self.model_path = Path(weights_path) if weights_path else MODEL_DIR / "chess_cnn.npz"
        self.meta_path = Path(meta_path) if meta_path else MODEL_DIR / "model.json"
        if not self.model_path.exists():
            raise FileNotFoundError(f"NumPy CNN ağırlıkları bulunamadı: {self.model_path}")
        meta = {}
        if self.meta_path.exists():
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.classes: list[str] = meta.get("classes", CLASS_FOLDERS)
        self.input_size = int(meta.get("input_size", 64))
        self.mean = np.asarray(meta.get("mean", CNN_MEAN), dtype=np.float32)
        self.std = np.asarray(meta.get("std", CNN_STD), dtype=np.float32)

        raw = np.load(self.model_path)
        self.convs: list[tuple[np.ndarray, np.ndarray]] = []
        index = 1
        while f"conv{index}_w" in raw:
            self.convs.append((raw[f"conv{index}_w"].astype(np.float32), raw[f"conv{index}_b"].astype(np.float32)))
            index += 1
        if not self.convs or "fc_w" not in raw:
            raise ValueError("Model dosyası beklenen katmanları içermiyor")
        self.fc_w = raw["fc_w"].astype(np.float32)
        self.fc_b = raw["fc_b"].astype(np.float32)

    def __len__(self) -> int:
        return len(self.classes)

    def __bool__(self) -> bool:
        return True

    @staticmethod
    def _conv2d_stride2(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
        """3×3, stride 2, padding 1 evrişim (im2col + matmul)."""
        n, c, h, wd = x.shape
        o, _, kh, kw = w.shape
        ph, pw = kh // 2, kw // 2
        xp = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
        ho = (h + 2 * ph - kh) // 2 + 1
        wo = (wd + 2 * pw - kw) // 2 + 1
        cols = np.empty((n, c, kh, kw, ho, wo), dtype=np.float32)
        for i in range(kh):
            for j in range(kw):
                cols[:, :, i, j, :, :] = xp[:, :, i : i + ho * 2 : 2, j : j + wo * 2 : 2]
        cols = cols.transpose(0, 4, 5, 1, 2, 3).reshape(n * ho * wo, c * kh * kw)
        out = cols @ w.reshape(o, -1).T + b
        return out.reshape(n, ho, wo, o).transpose(0, 3, 1, 2)

    def _preprocess(self, cells: Sequence[np.ndarray]) -> np.ndarray:
        import cv2

        batch = np.zeros((len(cells), 3, self.input_size, self.input_size), dtype=np.float32)
        for i, cell in enumerate(cells):
            if cell is None or cell.size == 0:
                continue
            img = cv2.resize(cell, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA)
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            rgb = (rgb - self.mean) / self.std
            batch[i] = np.transpose(rgb, (2, 0, 1))
        return batch

    def classify_batch(self, cells: Sequence[np.ndarray]) -> tuple[list[str], list[float], list[float]]:
        import cv2

        n = len(cells)
        if n == 0:
            return [], [], []
        x = self._preprocess(cells)
        for w, b in self.convs:
            x = np.maximum(self._conv2d_stride2(x, w, b), 0.0)
        pooled = x.mean(axis=(2, 3))
        logits = pooled @ self.fc_w.T + self.fc_b
        logits = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= np.maximum(probs.sum(axis=1, keepdims=True), 1e-9)
        idx = probs.argmax(axis=1)
        labels = [FOLDER_TO_LABEL.get(self.classes[int(i)], UNKNOWN) for i in idx]
        distances = (1.0 - probs.max(axis=1)).astype(float).tolist()
        coverages = [cell_coverage(cell) for cell in cells]
        return labels, distances, coverages

    def classify(self, cell: np.ndarray) -> tuple[str, float]:
        labels, distances, _ = self.classify_batch([cell])
        return labels[0], distances[0]


class NullRecognizer:
    """Şablon/model yokken her kareyi bilinmiyor sayar."""

    def __len__(self) -> int:
        return 0

    def __bool__(self) -> bool:
        return False

    def classify_batch(self, cells: Sequence[np.ndarray]) -> tuple[list[str], list[float], list[float]]:
        n = len(cells)
        return [UNKNOWN] * n, [float("inf")] * n, [0.0] * n

    def classify(self, cell: np.ndarray) -> tuple[str, float]:
        return UNKNOWN, float("inf")

    def counts(self) -> dict[str, int]:
        return {}


def load_recognizer(settings, model_dir: Path | str | None = None):
    """Ayarlara göre uygun tanıyıcıyı yükler."""
    model_dir = Path(model_dir) if model_dir else MODEL_DIR
    backend = settings.backend
    cnn_path = model_dir / "chess_cnn.onnx"
    meta_path = model_dir / "model.json"

    if backend == "template":
        return TemplateBank(
            empty_coverage=settings.empty_coverage,
            unknown_distance=settings.unknown_distance,
        )
    if backend == "cnn":
        if cnn_path.exists():
            try:
                return CNNBank(cnn_path, meta_path)
            except Exception:
                pass
        npz_path = model_dir / "chess_cnn.npz"
        if npz_path.exists():
            try:
                return NumpyCNNBank(npz_path, meta_path)
            except Exception:
                pass
        return TemplateBank(
            empty_coverage=settings.empty_coverage,
            unknown_distance=settings.unknown_distance,
        )

    # auto: yeterli şablon varsa şablon, yoksa CNN (ONNX → NumPy), o da yoksa
    # kısmi şablon veya boş tanıyıcı.
    bank = TemplateBank(
        empty_coverage=settings.empty_coverage,
        unknown_distance=settings.unknown_distance,
    )
    if len(bank) >= 10:
        return bank
    if cnn_path.exists():
        try:
            return CNNBank(cnn_path, meta_path)
        except Exception:
            pass
    npz_path = model_dir / "chess_cnn.npz"
    if npz_path.exists():
        try:
            return NumpyCNNBank(npz_path, meta_path)
        except Exception:
            pass
    return bank if len(bank) else NullRecognizer()


def recognize_board(
    board_img: np.ndarray,
    recognizer,
    grid: int = geometry.GRID,
) -> Recognition:
    """Kuş bakışı tahta görüntüsünü 8x8 etiket ızgarasına çevirir."""
    cells = geometry.split_cells(board_img, grid)
    flat = _flatten_cells(cells)
    labels, distances, coverages = recognizer.classify_batch(flat)
    label_grid = [labels[r * grid:(r + 1) * grid] for r in range(grid)]
    distance_grid = [distances[r * grid:(r + 1) * grid] for r in range(grid)]
    coverage_grid = [coverages[r * grid:(r + 1) * grid] for r in range(grid)]
    known = sum(1 for lab in labels if lab != UNKNOWN)
    confidence = known / max(1, len(labels))
    return Recognition(label_grid, distance_grid, coverage_grid, confidence)


def piece_at(grid: list[list[str]], square: str, orientation: str = "white") -> str:
    row, col = geometry.square_coords(square, orientation)
    return grid[row][col]


def grid_to_fen(
    grid: list[list[str]],
    orientation: str = "white",
    turn: str = "w",
    castling: str = "-",
    ep: str = "-",
    halfmove: int = 0,
    fullmove: int = 1,
) -> str:
    """Izgaradan FEN üretir. Bilinmeyen kareler boş kabul edilir."""
    ranks = []
    for rank in range(8, 0, -1):
        empty = 0
        chunk = ""
        for file_index in range(8):
            square = f"{geometry.FILES[file_index]}{rank}"
            label = piece_at(grid, square, orientation)
            if label in (EMPTY, UNKNOWN):
                empty += 1
            else:
                if empty:
                    chunk += str(empty)
                    empty = 0
                chunk += label
        if empty:
            chunk += str(empty)
        ranks.append(chunk)
    return "/".join(ranks) + f" {turn} {castling} {ep} {halfmove} {fullmove}"


def fen_to_grid(fen: str, orientation: str = "white") -> list[list[str]]:
    """FEN yerleşimini 8x8 etiket ızgarasına çevirir (sıra/oyuncu bilgisi olmadan)."""
    import chess

    board = chess.Board(fen)
    grid = [[EMPTY] * geometry.GRID for _ in range(geometry.GRID)]
    for square, piece in board.piece_map().items():
        row, col = geometry.square_coords(chess.square_name(square), orientation)
        grid[row][col] = piece.symbol()
    return grid


def ascii_grid(grid: list[list[str]], orientation: str = "white") -> str:
    lines = ["    a b c d e f g h", "  +-----------------+"]
    for row in range(8):
        rank = 8 - row if orientation == "white" else row + 1
        cells = " ".join(grid[row][col] for col in range(8))
        lines.append(f"{rank} | {cells} |")
    lines.append("  +-----------------+")
    lines.append("    a b c d e f g h")
    return "\n".join(lines)
