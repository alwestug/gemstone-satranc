import json

import pytest

from chesscoach import dataset, evaluate


def _test_dir(tmp_path, seed, per_class=4):
    test_dir = tmp_path / "test-seti"
    dataset.generate_classification_dataset(
        test_dir, per_class=per_class, seed=seed, classes=["wP", "bN"], variant="test"
    )
    return test_dir


def test_evaluate_uses_available_backend(tmp_path):
    from chesscoach.config import MODEL_DIR

    if not (MODEL_DIR / "chess_cnn.npz").exists():
        pytest.skip("CNN modeli yok; `python -m chesscoach train` ile üretin")
    sonuc = evaluate.evaluate_test_set(_test_dir(tmp_path, 777), backend="cnn")
    assert sonuc.samples == 8
    assert sonuc.accuracy >= 0.6, sonuc.accuracy
    assert sonuc.backend == "NumpyCNNBank"
    assert set(sonuc.per_class) == {"wP", "bN"}


def test_evaluate_reports_unknown_for_missing_model(tmp_path, monkeypatch):
    test_dir = _test_dir(tmp_path, 91, per_class=2)
    sonuc = evaluate.evaluate_test_set(test_dir, model_dir=tmp_path / "bos-model", backend="template")
    assert sonuc.samples == 4
    assert sonuc.accuracy == 0.0
    assert sonuc.unknown_count == 4


def test_write_result_format(tmp_path):
    from chesscoach.config import MODEL_DIR

    if not (MODEL_DIR / "chess_cnn.npz").exists():
        pytest.skip("CNN modeli yok")
    test_dir = _test_dir(tmp_path, 91, per_class=2)
    payload = evaluate.evaluate_and_write(test_dir, output_dir=tmp_path / "out", backend="cnn")
    assert payload["metrik_adi"] == "siniflandirma_dogrulugu"
    assert 0.0 <= payload["metrik_degeri"] <= 1.0
    path = tmp_path / "out" / "sonuc.json"
    assert path.exists()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["metrik_adi"] == "siniflandirma_dogrulugu"


def test_load_test_set_missing_raises(tmp_path):
    try:
        evaluate.evaluate_test_set(tmp_path, backend="template")
    except RuntimeError as exc:
        assert "Test seti" in str(exc)
    else:
        raise AssertionError("boş test seti hata vermeliydi")
