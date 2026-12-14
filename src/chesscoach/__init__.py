"""Satranç Koçu — kameradan tahtayı okuyup hamle öneren uçta yapay zekâ uygulaması."""

from __future__ import annotations

import os

# Windows'ta torch (eğitim) ile OpenCV/onnxruntime aynı süreçte yüklenince
# iki OpenMP çalışma zamanı çakışabiliyor. Bu, yalnızca yerel eğitim içindir;
# kart üzerindeki çıkarım torch kullanmaz.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

__version__ = "0.1.0"
__all__ = ["__version__"]
