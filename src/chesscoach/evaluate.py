"""Test seti değerlendirmesi ve performans ölçümü.

Yarışma biçimi: ``test-seti/siniflar.txt`` her satırda bir sınıf klasörü,
``test-seti/goruntuler/<sinif>/*.jpg`` örnek görüntüler. Metrik, sınıflandırma
doğruluğudur. Bu modül ayrıca ``sonuc.json`` üretir (``metrik_adi``,
``metrik_degeri``).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from . import recognize
from .config import MODEL_DIR, TEST_SET_DIR, Settings

RESULT_NAME = "sonuc.json"
METRIC_NAME = "siniflandirma_dogrulugu"


@dataclass
class EvaluationResult:
    metric_name: str = METRIC_NAME
    accuracy: float = 0.0
    samples: int = 0
    correct: int = 0
    per_class: dict[str, dict[str, float]] = field(default_factory=dict)
    backend: str = ""
    mean_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    wrong_examples: list[dict[str, str]] = field(default_factory=list)
    unknown_count: int = 0

    def to_json(self) -> dict:
        return {
            "metrik_adi": self.metric_name,
            "metrik_degeri": round(float(self.accuracy), 6),
            "ornek_sayisi": self.samples,
            "dogru": self.correct,
            "arka_uc": self.backend,
            "gecikme_ort_ms": round(self.mean_latency_ms, 3),
            "gecikme_p95_ms": round(self.p95_latency_ms, 3),
            "fps": round(1000.0 / self.mean_latency_ms, 2) if self.mean_latency_ms > 0 else 0.0,
            "bilinmeyen": self.unknown_count,
            "sinif_bazinda": {
                name: {
                    "dogruluk": round(info["accuracy"], 6),
                    "ornek": int(info["samples"]),
                }
                for name, info in self.per_class.items()
            },
            "ek_metrikler": {
                "yanlis_ornekler": self.wrong_examples[:10],
            },
        }


def load_test_set(root: Path | str = TEST_SET_DIR) -> tuple[list[str], list[tuple[Path, str]]]:
    """``siniflar.txt`` ve görüntüleri okur."""
    root = Path(root)
    classes_path = root / "siniflar.txt"
    if classes_path.exists():
        classes = [line.strip() for line in classes_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        images_root = root / "goruntuler"
        classes = sorted(p.name for p in images_root.iterdir() if p.is_dir()) if images_root.exists() else []
    images_root = root / "goruntuler"
    samples: list[tuple[Path, str]] = []
    for folder in classes:
        dizin = images_root / folder
        if not dizin.exists():
            continue
        for path in sorted(dizin.glob("*")):
            if path.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp"):
                samples.append((path, folder))
    return classes, samples


def _build_recognizer(model_dir: Path, backend: str = "auto"):
    settings = Settings()
    settings.backend = backend
    return recognize.load_recognizer(settings, model_dir)


def evaluate_test_set(
    test_dir: Path | str = TEST_SET_DIR,
    model_dir: Path | str = MODEL_DIR,
    backend: str = "auto",
    batch_size: int = 64,
    limit: int | None = None,
    log: Callable[[str], None] | None = None,
) -> EvaluationResult:
    """Test setindeki görüntüleri sınıflandırır ve doğruluğu döndürür."""
    import cv2

    log = log or (lambda _msg: None)
    test_dir = Path(test_dir)
    model_dir = Path(model_dir)
    classes, samples = load_test_set(test_dir)
    if not samples:
        raise RuntimeError(f"Test seti boş: {test_dir}. Önce `python -m chesscoach make-test-set` çalıştırın.")
    if limit:
        samples = samples[:limit]

    recognizer = _build_recognizer(model_dir, backend)
    log(f"Tanıyıcı: {type(recognizer).__name__} · örnek: {len(samples)} · sınıf: {len(classes)}")

    result = EvaluationResult(samples=len(samples), backend=type(recognizer).__name__)
    per_class: dict[str, list[int]] = {c: [0, 0] for c in classes}
    sureler: list[float] = []

    for start in range(0, len(samples), batch_size):
        chunk = samples[start:start + batch_size]
        cells = []
        for path, _folder in chunk:
            image = cv2.imread(str(path))
            if image is None:
                image = np.zeros((64, 64, 3), dtype=np.uint8)
            cells.append(image)
        begin = time.perf_counter()
        labels, _distances, _coverage = recognizer.classify_batch(cells)
        sureler.append((time.perf_counter() - begin) * 1000.0 / max(1, len(cells)))
        for (path, folder), label in zip(chunk, labels):
            expected = recognize.FOLDER_TO_LABEL.get(folder, folder)
            stats = per_class.setdefault(folder, [0, 0])
            stats[1] += 1
            if label == recognize.UNKNOWN:
                result.unknown_count += 1
            if label == expected:
                stats[0] += 1
                result.correct += 1
            elif len(result.wrong_examples) < 10:
                result.wrong_examples.append(
                    {"dosya": str(path.relative_to(test_dir)), "beklenen": expected, "bulunan": label}
                )

    result.accuracy = result.correct / max(1, result.samples)
    if sureler:
        result.mean_latency_ms = float(np.mean(sureler))
        result.p95_latency_ms = float(np.percentile(sureler, 95))
    result.per_class = {
        folder: {"accuracy": stats[0] / max(1, stats[1]), "samples": stats[1]}
        for folder, stats in per_class.items()
        if stats[1]
    }
    log(f"Doğruluk: {result.accuracy * 100:.2f}% ({result.correct}/{result.samples})")
    for folder, info in sorted(result.per_class.items(), key=lambda kv: kv[1]["accuracy"]):
        log(f"  {folder:>4}: {info['accuracy'] * 100:5.1f}%  ({info['samples']} örnek)")
    return result


def write_result(result: EvaluationResult, output_dir: Path | str) -> Path:
    """``sonuc.json`` dosyasını yazar."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / RESULT_NAME
    path.write_text(json.dumps(result.to_json(), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def evaluate_and_write(
    test_dir: Path | str = TEST_SET_DIR,
    output_dir: Path | str | None = None,
    model_dir: Path | str = MODEL_DIR,
    backend: str = "auto",
    log: Callable[[str], None] | None = None,
) -> dict:
    result = evaluate_test_set(test_dir, model_dir, backend, log=log)
    output = Path(output_dir) if output_dir else Path(test_dir)
    path = write_result(result, output)
    payload = result.to_json()
    payload["dosya"] = str(path)
    return payload
