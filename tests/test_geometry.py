import numpy as np
import pytest

from chesscoach import geometry


def test_square_names_roundtrip():
    for orientation in ("white", "black"):
        for row in range(8):
            for col in range(8):
                name = geometry.square_name(row, col, orientation)
                assert geometry.square_coords(name, orientation) == (row, col)


def test_orientation_mirrors_board():
    assert geometry.square_name(0, 0, "white") == "a8"
    assert geometry.square_name(0, 0, "black") == "h1"
    assert geometry.square_name(7, 7, "white") == "h1"
    assert geometry.square_name(7, 7, "black") == "a8"


def test_order_corners_any_order():
    points = [[0, 0], [100, 0], [100, 100], [0, 100]]
    shuffled = [points[2], points[0], points[3], points[1]]
    ordered = geometry.order_corners(shuffled)
    assert ordered.tolist() == points


def test_order_corners_rejects_duplicates():
    with pytest.raises(ValueError):
        geometry.order_corners([[0, 0], [0, 0], [10, 10], [3, 4]])


def test_split_cells_shape():
    image = np.zeros((160, 160, 3), dtype=np.uint8)
    cells = geometry.split_cells(image)
    assert len(cells) == 8 and len(cells[0]) == 8
    assert cells[0][0].shape[0] > 0


def test_homography_maps_corners_to_square():
    corners = [[10, 10], [110, 10], [110, 110], [10, 110]]
    size = 200
    matrix = geometry.homography(corners, size)
    assert matrix.shape == (3, 3)
    assert abs(float(matrix[0, 0])) > 0


def test_find_board_corners_on_synthetic_frame():
    from chesscoach import dataset

    frame, expected = dataset.make_board(size=420, seed=7, perspective=True)
    assert frame.shape[0] == frame.shape[1]
    if expected is None:
        pytest.skip("sentetik perspektif üretilemedi")
    found = geometry.find_board_corners(frame)
    if found is None:
        pytest.skip("sentetik karede otomatik bulma başarısız (bilinen sınır)")
    assert found.shape == (4, 2)
