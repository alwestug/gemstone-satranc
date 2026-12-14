"""Damıtılmış Satranç Ağı (DSA) — kodlama, hamle indeksleme ve kart üstü çıkarım.

Tasarım ilkesi: ağ **arama yapmaz**. Stockfish'in derin araması eğitim sırasında
öğretmen olarak kullanılır; karta giden ağ tek ileri geçişte değerlendirme ve
hamle olasılığı üretir. Çıkarım yalnızca ONNX Runtime ile yapılır (kartta
``TIDLExecutionProvider``, masaüstünde ``CPUExecutionProvider``).

Politika başlığı **çarpanlara ayrılmıştır** (from × to × terfi). 64×64×5 yerine
64+64+5 çıkış: hem model küçülür hem de yasal hamle maskesiyle birleştirmek
kolaylaşır. Bu, kart tarafında çıkış tensörünü ~40 kat küçültür.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import chess
import numpy as np

#: Girdi düzlemi sayısı: 12 taş + sıra + 4 rok + 1 geçerken-alma
PLANES = 18
#: Çıkış boyutları
FROM_SIZE = 64
TO_SIZE = 64
PROMO_SIZE = 5

#: Terfi sırası: yok, vezir, kale, fil, at
PROMO_INDEX: dict[int | None, int] = {
    None: 0,
    chess.QUEEN: 1,
    chess.ROOK: 2,
    chess.BISHOP: 3,
    chess.KNIGHT: 4,
}
INDEX_PROMO: list[int | None] = [None, chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT]


# --------------------------------------------------------------------- kodlama
def encode_board(board: chess.Board) -> np.ndarray:
    """Tahtayı ``(18, 8, 8)`` float32 tensöre çevirir.

    Kare indeksi ``row = square // 8`` (sıra), ``col = square % 8`` (kolon).
    Renk ayrımı düzlemle yapılır, taş değeriyle değil; böylece ağ iki renk için
    de aynı filtreleri öğrenebilir.
    """
    planes = np.zeros((PLANES, 8, 8), dtype=np.float32)
    for square, piece in board.piece_map().items():
        row, col = divmod(square, 8)
        offset = 0 if piece.color == chess.WHITE else 6
        planes[piece.piece_type - 1 + offset, row, col] = 1.0

    planes[12, :, :] = 1.0 if board.turn == chess.WHITE else -1.0

    if board.has_kingside_castling_rights(chess.WHITE):
        planes[13, :, :] = 1.0
    if board.has_queenside_castling_rights(chess.WHITE):
        planes[14, :, :] = 1.0
    if board.has_kingside_castling_rights(chess.BLACK):
        planes[15, :, :] = 1.0
    if board.has_queenside_castling_rights(chess.BLACK):
        planes[16, :, :] = 1.0

    ep = board.ep_square
    if ep is not None:
        row, col = divmod(ep, 8)
        planes[17, row, col] = 1.0
    return planes


def encode_fen(fen: str) -> np.ndarray:
    return encode_board(chess.Board(fen))


def move_targets(move: chess.Move) -> tuple[int, int, int]:
    """Hamleyi ``(from, to, terfi)`` indekslerine çevirir."""
    return move.from_square, move.to_square, PROMO_INDEX[move.promotion]


def move_logits(
    from_logits: np.ndarray, to_logits: np.ndarray, promo_logits: np.ndarray, move: chess.Move
) -> float:
    """Tek bir hamlenin çarpanlara ayrılmış skoru."""
    f, t, p = move_targets(move)
    return float(from_logits[f] + to_logits[t] + promo_logits[p])


def best_legal_move(
    board: chess.Board,
    from_logits: np.ndarray,
    to_logits: np.ndarray,
    promo_logits: np.ndarray,
) -> tuple[chess.Move | None, list[tuple[chess.Move, float]]]:
    """Yasal hamleler içinde en yüksek skorlu hamleyi seçer.

    Ağın ürettiği (from, to) çifti yasal olmayabilir; bu yüzden skor **her zaman**
    ``board.legal_moves`` üzerinde hesaplanır. Kartta bu döngü 30-40 hamleliktir,
    ölçülebilir bir maliyeti yoktur.
    """
    legal = list(board.legal_moves)
    if not legal:
        return None, []
    scored = [(m, move_logits(from_logits, to_logits, promo_logits, m)) for m in legal]
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored[0][0], scored


# -------------------------------------------------------------------- çıkarım
class DsaEngine:
    """ONNX dosyasından yüklenen damıtılmış ağ.

    ``providers`` verilmezse kartta TIDL, masaüstünde CPU denenir; hiçbiri yoksa
    ``RuntimeError`` yükseltir (çağıran taraf alfa-beta motoruna düşer).
    """

    def __init__(self, model_path: str | Path, meta_path: str | Path | None = None) -> None:
        import onnxruntime as ort

        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"DSA modeli bulunamadı: {self.model_path}")

        options = ort.SessionOptions()
        # Kartta tek çekirdek yeterli; masaüstünde de gecikmeyi öngörülebilir kılar.
        options.intra_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        available = ort.get_available_providers()
        tercih = [p for p in ("TIDLExecutionProvider", "CPUExecutionProvider") if p in available]
        if not tercih:
            raise RuntimeError(f"Uygun ONNX sağlayıcısı yok: {available}")
        self.session = ort.InferenceSession(str(self.model_path), options, providers=tercih)
        self.provider = tercih[0]

        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

        self.meta: dict = {}
        if meta_path and Path(meta_path).exists():
            self.meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
        # Değer biriminin santipiyon ölçeği eğitimde belirlenir (varsayılan 600).
        self.deger_olcegi = float(self.meta.get("deger_olcegi", 600.0))

    # ------------------------------------------------------------------ çalıştır
    def raw(self, board: chess.Board) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        x = encode_board(board)[None, :, :, :]
        value, from_logits, to_logits, promo_logits = self.session.run(
            self.output_names, {self.input_name: x}
        )
        return (
            float(value.reshape(-1)[0]),
            from_logits.reshape(-1),
            to_logits.reshape(-1),
            promo_logits.reshape(-1),
        )

    def analyze(self, board: chess.Board, adet: int = 3) -> tuple[chess.Move | None, int, list[tuple[chess.Move, float]]]:
        """En iyi hamle, santipiyon değeri ve ilk ``adet`` aday."""
        value, from_logits, to_logits, promo_logits = self.raw(board)
        best, scored = best_legal_move(board, from_logits, to_logits, promo_logits)
        cp = int(round(value * self.deger_olcegi))
        return best, cp, scored[:adet]

    def best_move(self, board: chess.Board) -> chess.Move | None:
        return self.analyze(board, adet=1)[0]


# ------------------------------------------------------------------- yardımcı
def load_dsa(model_dir: str | Path) -> DsaEngine | None:
    """``model/dsa.onnx`` varsa yükler, yoksa ``None`` döndürür."""
    model_dir = Path(model_dir)
    onnx_path = model_dir / "dsa.onnx"
    if not onnx_path.exists():
        return None
    try:
        return DsaEngine(onnx_path, model_dir / "dsa_meta.json")
    except Exception:
        return None


def policy_entropy(from_logits: np.ndarray, to_logits: np.ndarray) -> float:
    """Politika dağılımının entropisi — belirsiz konumları işaretlemek için."""
    def _softmax(x: np.ndarray) -> np.ndarray:
        e = np.exp(x - x.max())
        return e / e.sum()

    p = _softmax(from_logits)
    q = _softmax(to_logits)
    return float(-(p * np.log(p + 1e-9)).sum() - (q * np.log(q + 1e-9)).sum())


def iter_legal_scores(board: chess.Board, from_logits: np.ndarray, to_logits: np.ndarray,
                      promo_logits: np.ndarray) -> Iterable[tuple[chess.Move, float]]:
    for move in board.legal_moves:
        yield move, move_logits(from_logits, to_logits, promo_logits, move)
