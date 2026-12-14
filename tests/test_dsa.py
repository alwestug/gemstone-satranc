"""DSA kodlama ve hamle seçimi testleri (ONNX gerekmez)."""

from __future__ import annotations

import chess
import numpy as np

from chesscoach.dsa import (
    PLANES,
    PROMO_INDEX,
    best_legal_move,
    encode_board,
    encode_fen,
    move_logits,
    move_targets,
    policy_entropy,
)


def test_kodlama_boyutu_ve_degerleri():
    board = chess.Board()
    x = encode_board(board)
    assert x.shape == (PLANES, 8, 8)
    assert x.dtype == np.float32
    # Başlangıç: 16 beyaz + 16 siyah taş = 32 dolu kare
    assert float(x[:12].sum()) == 32.0
    # Sıra beyazda
    assert float(x[12].mean()) == 1.0
    # Tüm rok hakları açık
    assert float(x[13:17].mean()) == 1.0
    # Geçerken alma yok
    assert float(x[17].sum()) == 0.0


def test_kodlama_siyah_sira_ve_ep():
    board = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1")
    x = encode_board(board)
    assert float(x[12].mean()) == -1.0
    row, col = divmod(chess.E3, 8)
    assert x[17, row, col] == 1.0


def test_fen_kodlamasi_ayni():
    board = chess.Board()
    assert np.array_equal(encode_board(board), encode_fen(board.fen()))


def test_hamle_indeksleri():
    hamle = chess.Move.from_uci("e2e4")
    assert move_targets(hamle) == (chess.E2, chess.E4, 0)
    terfi = chess.Move.from_uci("e7e8q")
    assert move_targets(terfi) == (chess.E7, chess.E8, PROMO_INDEX[chess.QUEEN])


def test_sadece_yasal_hamle_secer():
    board = chess.Board()
    from_logits = np.zeros(64, dtype=np.float32)
    to_logits = np.zeros(64, dtype=np.float32)
    promo_logits = np.zeros(5, dtype=np.float32)
    # Karelerin çoğuna yüksek skor ver; ağ "yasal olmayan" kareleri işaret etse bile
    # seçim yalnızca board.legal_moves içinden yapılmalı.
    from_logits[:] = 5.0
    to_logits[:] = 5.0
    secilen, scored = best_legal_move(board, from_logits, to_logits, promo_logits)
    assert secilen in board.legal_moves
    assert len(scored) == board.legal_moves.count()


def test_en_yuksek_skorlu_hamle():
    board = chess.Board()
    from_logits = np.zeros(64, dtype=np.float32)
    to_logits = np.zeros(64, dtype=np.float32)
    promo_logits = np.zeros(5, dtype=np.float32)
    from_logits[chess.G1] = 10.0
    to_logits[chess.F3] = 10.0
    secilen, _ = best_legal_move(board, from_logits, to_logits, promo_logits)
    assert secilen == chess.Move.from_uci("g1f3")


def test_hamle_skoru_bilesenleri():
    from_logits = np.arange(64, dtype=np.float32)
    to_logits = np.arange(64, dtype=np.float32) * 2
    promo_logits = np.array([0, 10, 1, 2, 3], dtype=np.float32)
    hamle = chess.Move.from_uci("e7e8q")
    beklenen = from_logits[chess.E7] + to_logits[chess.E8] + 10
    assert move_logits(from_logits, to_logits, promo_logits, hamle) == beklenen


def test_entropi_pozitif():
    rastgele = np.random.default_rng(0).normal(size=64).astype(np.float32)
    assert policy_entropy(rastgele, rastgele) > 0.0
    keskin = np.full(64, -100.0, dtype=np.float32)
    keskin[0] = 100.0
    assert policy_entropy(keskin, keskin) < 0.1
