import chess
import pytest

from chesscoach.engine import Analysis, Engine, format_score


INITIAL = chess.Board()
MATE_IN_ONE = "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"
CHECKMATE = "6k1/5ppp/8/8/8/8/5PPP/1R4K1 b - - 0 1"


def test_analyze_returns_legal_move():
    sonuc = Engine(time_limit_ms=200, max_depth=2).analyze(INITIAL, time_limit_ms=200, max_depth=2)
    assert isinstance(sonuc, Analysis)
    assert sonuc.best_uci
    assert chess.Move.from_uci(sonuc.best_uci) in INITIAL.legal_moves
    assert sonuc.pv_san
    assert sonuc.explanation
    assert sonuc.depth >= 1


def test_analyze_finds_mate_in_one():
    sonuc = Engine(time_limit_ms=600, max_depth=3).analyze(
        chess.Board(MATE_IN_ONE), time_limit_ms=600, max_depth=3
    )
    assert sonuc.best_san.startswith("Ra8")
    assert sonuc.mate_in == 1
    assert sonuc.score_text.startswith("Mat")


def test_checkmate_position_reports_game_over():
    board = chess.Board()
    board.push_san("f3")
    board.push_san("e5")
    board.push_san("g4")
    board.push_san("Qh4#")
    assert board.is_checkmate()
    sonuc = Engine().analyze(board)
    assert sonuc.game_over
    assert "mat" in sonuc.game_over.lower()


def test_stalemate_position_reports_game_over():
    board = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
    assert board.is_stalemate()
    sonuc = Engine().analyze(board)
    assert sonuc.game_over.lower() == "pat"


def test_alternatives_are_legal_and_scored():
    sonuc = Engine(time_limit_ms=250, max_depth=2).analyze(
        INITIAL, time_limit_ms=250, max_depth=2, multipv=3
    )
    assert 1 <= len(sonuc.alternatives) <= 3
    for alt in sonuc.alternatives:
        assert chess.Move.from_uci(alt.uci) in INITIAL.legal_moves
        assert isinstance(alt.san, str) and alt.san


def test_format_score():
    assert format_score(150) == "+1.50"
    assert format_score(-25) == "-0.25"
    assert format_score(0, mate_in=3) == "Mat 3"
    assert format_score(0, mate_in=-2) == "Rakip mat 2"


def test_engine_handles_hanging_queen():
    # Beyaz vezir bedava asılı; motor siyah için Qxd1 alışını bulmalı.
    board = chess.Board("3qk3/8/8/8/8/8/8/K2Q4 b - - 0 1")
    sonuc = Engine(time_limit_ms=800, max_depth=3).analyze(board, time_limit_ms=800, max_depth=3)
    move = chess.Move.from_uci(sonuc.best_uci)
    assert move.to_square == chess.D1
