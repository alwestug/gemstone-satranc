import chess
import pytest

from chesscoach.coach import Coach
from chesscoach.config import Settings


@pytest.fixture()
def coach():
    settings = Settings()
    settings.source = "demo"
    settings.auto_advise = False
    settings.engine_time_ms = 300
    settings.engine_depth = 2
    c = Coach(settings)
    try:
        yield c
    finally:
        c.close()


def test_state_contains_expected_fields(coach):
    durum = coach.state()
    for anahtar in ("fen", "turn", "grid", "move_log", "settings", "template_counts"):
        assert anahtar in durum
    assert len(durum["grid"]) == 8
    assert durum["fen"] == chess.STARTING_FEN


def test_demo_frame_and_analysis(coach):
    frame = coach.capture()
    assert frame is not None and frame.ndim == 3
    coach.observe(frame)
    ok, _ = coach.request_analysis()
    assert ok
    sonuc = coach.wait_analysis(timeout=6.0)
    assert sonuc is not None and sonuc.best_uci
    assert chess.Move.from_uci(sonuc.best_uci) in chess.Board().legal_moves


def test_apply_move_and_undo(coach):
    ok, mesaj = coach.apply_uci("e2e4")
    assert ok, mesaj
    assert coach.board.fen().split(" ")[0].startswith("rnbqkbnr")
    assert coach.move_log == ["e4"]
    ok, _ = coach.undo()
    assert ok
    assert coach.board.fen() == chess.STARTING_FEN
    assert coach.move_log == []


def test_apply_illegal_move_rejected(coach):
    ok, mesaj = coach.apply_uci("e2e5")
    assert not ok
    assert "yasal" in mesaj.lower()


def test_set_fen_valid_and_invalid(coach):
    ok, _ = coach.set_fen("8/8/8/8/8/8/8/K6k w - - 0 1")
    assert ok
    ok, mesaj = coach.set_fen("bozuk fen")
    assert not ok
    assert "FEN" in mesaj


def test_user_color_and_turn_flags(coach):
    coach.set_user_color("black")
    assert coach.state()["user_color"] == "black"
    assert coach.state()["user_turn"] is False
    coach.set_user_color("white")
    assert coach.state()["user_turn"] is True


def test_invalid_corners_rejected(coach):
    ok, mesaj = coach.set_corners([[0, 0], [0, 0], [1, 1], [2, 2]])
    assert not ok
    assert "köşe" in mesaj.lower() or "çakış" in mesaj.lower()


def test_template_collect_requires_image(coach):
    ok, mesaj = coach.collect_template("e2", "P")
    assert not ok
    assert "görüntü" in mesaj.lower()
