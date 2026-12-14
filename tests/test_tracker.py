import chess

from chesscoach import tracker


def test_board_to_grid_matches_start_position():
    grid = tracker.board_to_grid(chess.Board())
    assert grid[0][0] == "r"
    assert grid[0][4] == "k"
    assert grid[4][4] == "."
    assert grid[7][4] == "K"
    assert len(grid) == 8 and len(grid[0]) == 8


def test_infer_single_push():
    board = chess.Board()
    board.push_uci("e2e4")
    grid = tracker.board_to_grid(board)
    sonuc = tracker.MoveInferrer(board=chess.Board()).infer(grid)
    assert sonuc.confident
    assert sonuc.uci == ["e2e4"]
    assert sonuc.san == ["e4"]
    assert sonuc.mismatches == 0


def test_infer_castling():
    board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    board.push_uci("e1g1")
    grid = tracker.board_to_grid(board)
    sonuc = tracker.MoveInferrer(board=chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")).infer(grid)
    assert sonuc.confident
    assert sonuc.uci == ["e1g1"]
    assert sonuc.san == ["O-O"]


def test_infer_promotion():
    board = chess.Board("8/P7/8/8/8/8/8/K6k w - - 0 1")
    board.push_uci("a7a8q")
    grid = tracker.board_to_grid(board)
    sonuc = tracker.MoveInferrer(board=chess.Board("8/P7/8/8/8/8/8/K6k w - - 0 1")).infer(grid)
    assert sonuc.confident
    assert sonuc.uci == ["a7a8q"]


def test_unknown_cells_are_ignored():
    board = chess.Board()
    board.push_uci("d2d4")
    grid = tracker.board_to_grid(board)
    grid[3][3] = tracker.UNKNOWN
    sonuc = tracker.MoveInferrer(board=chess.Board()).infer(grid)
    assert sonuc.confident
    assert sonuc.uci == ["d2d4"]


def test_false_observation_not_confident():
    grid = [[tracker.EMPTY] * 8 for _ in range(8)]
    grid[0][0] = "Q"
    sonuc = tracker.MoveInferrer(board=chess.Board()).infer(grid)
    assert not sonuc.confident


def test_format_move_line():
    line = tracker.format_move_line(chess.STARTING_FEN, ["e4", "e5", "Nf3"])
    assert line.startswith("1. e4 e5 2. Nf3")
