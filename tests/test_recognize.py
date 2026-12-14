import chess
import numpy as np
import pytest

from chesscoach import dataset, recognize


def _make_templates(root, labels=(("P", "wP"), ("n", "bN"), (".", "bos"))):
    import cv2

    for label, folder in labels:
        dizin = root / folder
        dizin.mkdir(parents=True, exist_ok=True)
        for i in range(3):
            cv2.imwrite(str(dizin / f"o{i}.png"), dataset.make_cell(label, 64, seed=i * 37 + 3))


def test_empty_cell_has_low_coverage():
    empty = dataset.make_cell(".", 64, seed=11)
    piece = dataset.make_cell("P", 64, seed=11)
    _, _, empty_cov = recognize.analyze_cell(empty)
    _, _, piece_cov = recognize.analyze_cell(piece)
    assert empty_cov < piece_cov
    assert piece_cov > 0.02


def test_template_bank_roundtrip(tmp_path):
    _make_templates(tmp_path)
    bank = recognize.TemplateBank(root=tmp_path, empty_coverage=0.08, unknown_distance=0.5)
    assert len(bank) == 9
    assert bank.counts() == {".": 3, "P": 3, "n": 3}

    # Aynı tohumdan üretilen görüntü, şablonla neredeyse birebir eşleşmeli.
    for label, seed in (("P", 3), ("n", 40), (".", 77)):
        etiket, mesafe = bank.classify(dataset.make_cell(label, 64, seed=seed))
        assert etiket == label, f"{label} -> {etiket}"
        assert mesafe >= 0

    # Boş kare, düşük taş puanıyla hızlı yoldan tanınmalı.
    bos = dataset.make_cell(".", 64, seed=11)
    assert recognize.cell_coverage(bos) < 0.12


def test_template_bank_unknown_when_empty():
    bank = recognize.TemplateBank(root="olmayan-klasor", unknown_distance=0.2)
    assert not bank
    etiket, _ = bank.classify(dataset.make_cell("P", 64, seed=1))
    assert etiket == recognize.UNKNOWN


def test_grid_to_fen_known_position():
    grid = recognize.fen_to_grid(chess.STARTING_FEN)
    fen = recognize.grid_to_fen(grid)
    assert fen.split(" ")[0] == chess.STARTING_FEN.split(" ")[0]


def test_fen_to_grid_black_orientation():
    grid = recognize.fen_to_grid(chess.STARTING_FEN, "black")
    assert grid[7][7] == "r"
    assert grid[0][0] == "R"


def test_ascii_grid_has_ranks():
    text = recognize.ascii_grid(recognize.fen_to_grid(chess.STARTING_FEN))
    assert "8 |" in text and "1 |" in text and "a b c d e f g h" in text


def test_numpy_cnn_matches_labels():
    from chesscoach.config import MODEL_DIR

    npz = MODEL_DIR / "chess_cnn.npz"
    if not npz.exists():
        pytest.skip("NumPy CNN modeli yok; `python -m chesscoach train` ile üretin")
    bank = recognize.NumpyCNNBank(npz, MODEL_DIR / "model.json")
    dogru = 0
    toplam = len(recognize.PIECE_LABELS)
    for i, label in enumerate(recognize.PIECE_LABELS):
        etiket, _ = bank.classify(dataset.make_cell(label, 64, seed=5000 + i))
        dogru += int(etiket == label)
    assert dogru / toplam >= 0.5, f"doğruluk {dogru}/{toplam}"


def test_numpy_cnn_batch_shapes():
    from chesscoach.config import MODEL_DIR

    npz = MODEL_DIR / "chess_cnn.npz"
    if not npz.exists():
        pytest.skip("NumPy CNN modeli yok")
    bank = recognize.NumpyCNNBank(npz, MODEL_DIR / "model.json")
    cells = [dataset.make_cell(recognize.PIECE_LABELS[i], 64, seed=i) for i in range(5)]
    labels, distances, cov = bank.classify_batch(cells)
    assert len(labels) == len(distances) == len(cov) == 5
    assert all(isinstance(x, str) for x in labels)
    assert np.all(np.isfinite(distances))
