"""Görüntü kaynakları: USB/MIPI kamera, ekran, sabit görüntü ve demo tahtası.

Kamera ve ekran kaynakları yalnızca gerektiğinde açılır; testlerde kamera
gerekmez. Demo kaynağı, gerçek kamera olmadan arayüzü ve motoru denemek için
sentetik bir tahta üretir.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Protocol

import numpy as np

from .config import Settings


def _camera_backends() -> list[int]:
    """Platforma göre kamera arka uçları.

    DirectShow yalnızca Windows'ta anlamlıdır; Linux/kart üzerinde CAP_DSHOW
    sabiti bulunsa bile açılmaz, bu yüzden orada yalnızca varsayılan kullanılır.
    """
    import cv2

    if sys.platform == "win32" and hasattr(cv2, "CAP_DSHOW"):
        return [cv2.CAP_DSHOW, cv2.CAP_ANY]
    return [cv2.CAP_ANY]


class FrameSource(Protocol):
    def open(self) -> None: ...
    def read(self) -> np.ndarray | None: ...
    def close(self) -> None: ...
    def describe(self) -> str: ...


class CameraSource:
    def __init__(self, index: int = 0, width: int = 1280, height: int = 720) -> None:
        self.index = int(index)
        self.width = int(width)
        self.height = int(height)
        self.cap = None

    def open(self) -> None:
        import cv2

        # Windows'ta DirectShow genellikle daha hızlı açılır; olmazsa varsayılan.
        for backend in _camera_backends():
            cap = cv2.VideoCapture(self.index, backend)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                self.cap = cap
                return
            cap.release()
        raise RuntimeError(f"Kamera açılamadı (indeks {self.index}). Başka bir indeks deneyin.")

    def read(self) -> np.ndarray | None:
        if self.cap is None:
            return None
        ok, frame = self.cap.read()
        return frame if ok else None

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def describe(self) -> str:
        return f"Kamera {self.index}"


class ScreenSource:
    def __init__(self, monitor: int = 1) -> None:
        self.monitor = int(monitor)
        self.sct = None

    def open(self) -> None:
        import mss

        # mss nesnesi oluşturulduğu iş parçacığında kullanılmalı.
        self.sct = mss.mss()

    def read(self) -> np.ndarray | None:
        if self.sct is None:
            return None
        try:
            monitor = self.sct.monitors[self.monitor]
        except IndexError:
            monitor = self.sct.monitors[1]
        raw = self.sct.grab(monitor)
        frame = np.asarray(raw)[:, :, :3]  # BGRA -> BGR
        return frame.copy()

    def close(self) -> None:
        if self.sct is not None:
            try:
                self.sct.close()
            except Exception:
                pass
            self.sct = None

    def describe(self) -> str:
        return f"Ekran {self.monitor}"


class ImageSource:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.frame: np.ndarray | None = None

    def open(self) -> None:
        import cv2

        frame = cv2.imread(str(self.path))
        if frame is None:
            raise RuntimeError(f"Görüntü okunamadı: {self.path}")
        self.frame = frame

    def read(self) -> np.ndarray | None:
        return None if self.frame is None else self.frame.copy()

    def close(self) -> None:
        self.frame = None

    def describe(self) -> str:
        return f"Görüntü: {self.path.name}"


class DemoSource:
    """Gerçek kamera olmadan sentetik tahta üretir.

    ``board`` nesnesi dışarıdan güncellenir; kaynak her okumada tahtayı
    yeniden çizer. Böylece arayüz, motor ve demo akışı kamerasız test edilir.
    """

    def __init__(self, board=None, orientation: str = "white", size: int = 720) -> None:
        import chess

        self.board = board or chess.Board()
        self.orientation = orientation
        self.size = int(size)
        self._last = 0.0
        self.fps = 8.0

    def open(self) -> None:
        pass

    def read(self) -> np.ndarray | None:
        from .render import render_board

        # Demo kaynağı çok hızlı dönmesin; gerçek kamera hissi
        simdi = time.perf_counter()
        if self._last and simdi - self._last < 1.0 / self.fps:
            time.sleep(max(0.0, 1.0 / self.fps - (simdi - self._last)))
        self._last = time.perf_counter()
        return render_board(
            self.board,
            orientation=self.orientation,
            size=self.size,
            show_coords=True,
            style="wood",
        )

    def close(self) -> None:
        pass

    def describe(self) -> str:
        return "Demo tahtası (sentetik)"


def open_source(settings: Settings) -> FrameSource:
    """Ayarlara göre kaynak nesnesini oluşturur (henüz açmaz)."""
    if settings.source == "screen":
        return ScreenSource(settings.screen_monitor)
    if settings.source == "image":
        return ImageSource(settings.image_path)
    if settings.source == "demo":
        import chess

        return DemoSource(chess.Board(), settings.orientation)
    return CameraSource(settings.camera_index)


def list_cameras(max_index: int = 4) -> list[int]:
    """Hızlı kamera taraması. Açılamayan indeksleri atlar."""
    import cv2

    found = []
    for i in range(max_index + 1):
        cap = cv2.VideoCapture(i, _camera_backends()[0])
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                found.append(i)
        cap.release()
    return found
