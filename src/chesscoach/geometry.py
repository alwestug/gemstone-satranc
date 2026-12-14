"""Tahta geometrisi: köşe sıralama, perspektif düzeltme, karelere bölme ve
kameradaki tahtayı otomatik bulma.

Bu modül OpenCV'yi yalnızca gerektiğinde içe aktarır; böylece köşe/kare
hesapları (ve testleri) OpenCV olmadan da çalışır.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

FILES = "abcdefgh"
GRID = 8


def order_corners(points: Sequence[Sequence[float]]) -> np.ndarray:
    """4 köşeyi sol-üst, sağ-üst, sağ-alt, sol-alt sırasına dizer.

    Kullanıcı köşelere hangi sırayla tıklarsa tıklasın sonuç aynıdır.
    """
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if pts.shape[0] != 4:
        raise ValueError(f"4 köşe gerekli, {pts.shape[0]} geldi")

    total = pts.sum(axis=1)          # x + y
    diff = pts[:, 0] - pts[:, 1]     # x - y

    tl = pts[int(np.argmin(total))]
    br = pts[int(np.argmax(total))]
    tr = pts[int(np.argmax(diff))]
    bl = pts[int(np.argmin(diff))]
    ordered = np.array([tl, tr, br, bl], dtype=np.float32)

    if len({tuple(p) for p in ordered.tolist()}) != 4:
        raise ValueError("Köşeler çakışıyor; lütfen 4 farklı köşeye tıkla")
    return ordered


def homography(corners: Sequence[Sequence[float]], size: int = 800) -> np.ndarray:
    """Kamera → kuş bakışı dönüşüm matrisini döndürür."""
    import cv2

    src = order_corners(corners)
    dst = np.array(
        [[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]], dtype=np.float32
    )
    return cv2.getPerspectiveTransform(src, dst)


def warp_board(frame: np.ndarray, corners: Sequence[Sequence[float]], size: int = 800) -> np.ndarray:
    """Tahtayı kuş bakışı, kare bir görüntüye dönüştürür."""
    import cv2

    matrix = homography(corners, size)
    return cv2.warpPerspective(frame, matrix, (size, size))


def cell_bounds(size: int, grid: int = GRID) -> list[tuple[int, int, int, int]]:
    """Kare sınırlarını (y0, y1, x0, x1) satır-öncelikli sırayla döndürür."""
    edges = np.linspace(0, size, grid + 1).round().astype(int)
    bounds = []
    for r in range(grid):
        for c in range(grid):
            bounds.append((int(edges[r]), int(edges[r + 1]), int(edges[c]), int(edges[c + 1])))
    return bounds


def split_cells(board_img: np.ndarray, grid: int = GRID) -> list[list[np.ndarray]]:
    """Kuş bakışı tahta görüntüsünü 8x8 kareye böler.

    Dönen liste ``cells[row][col]`` biçimindedir; (0, 0) görüntüdeki sol-üst karedir.
    """
    height, width = board_img.shape[:2]
    if height != width:
        raise ValueError("Tahta görüntüsü kare olmalı")
    bounds = cell_bounds(height, grid)
    cells: list[list[np.ndarray]] = [[] for _ in range(grid)]
    for r in range(grid):
        for c in range(grid):
            y0, y1, x0, x1 = bounds[r * grid + c]
            cells[r].append(board_img[y0:y1, x0:x1])
    return cells


def square_name(row: int, col: int, orientation: str = "white") -> str:
    """Izgara hücresini satranç karesine çevirir (ör. (0, 0) -> 'a8')."""
    if not (0 <= row < GRID and 0 <= col < GRID):
        raise ValueError("row/col 0..7 aralığında olmalı")
    if orientation == "white":
        rank = GRID - row
        file_index = col
    else:
        rank = row + 1
        file_index = GRID - 1 - col
    return f"{FILES[file_index]}{rank}"


def square_coords(name: str, orientation: str = "white") -> tuple[int, int]:
    """Satranç karesini ızgara hücresine çevirir (ör. 'a8' -> (0, 0))."""
    if len(name) != 2 or name[0] not in FILES or name[1] not in "12345678":
        raise ValueError(f"geçersiz kare adı: {name!r}")
    file_index = FILES.index(name[0])
    rank = int(name[1])
    if orientation == "white":
        return GRID - rank, file_index
    return rank - 1, GRID - 1 - file_index


def square_center(name: str, size: int) -> tuple[float, float]:
    """Kare adının kuş bakışı görüntüdeki merkezi."""
    row, col = square_coords(name, "white")
    step = size / GRID
    return (col + 0.5) * step, (row + 0.5) * step


def square_polygon(name: str, size: int, margin: float = 0.06) -> np.ndarray:
    """Kare adının kuş bakışı görüntüdeki dört köşesi."""
    row, col = square_coords(name, "white")
    step = size / GRID
    dx = step * margin
    x0, y0 = col * step + dx, row * step + dx
    x1, y1 = (col + 1) * step - dx, (row + 1) * step - dx
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)


def project_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Noktaları 3x3 homografi ile dönüştürür."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    out = cv2_perspective_transform(pts, matrix)
    return out.reshape(-1, 2)


def cv2_perspective_transform(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.perspectiveTransform(points, matrix)


def _quad_area(pts: np.ndarray) -> float:
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _side_lengths(pts: np.ndarray) -> tuple[float, float, float, float]:
    lengths = []
    for i in range(4):
        lengths.append(float(np.linalg.norm(pts[i] - pts[(i + 1) % 4])))
    return tuple(lengths)  # type: ignore[return-value]


def find_board_corners(frame: np.ndarray, min_area_ratio: float = 0.08) -> np.ndarray | None:
    """Karedeki en olası satranç tahtasının 4 köşesini bulur.

    Yöntem: gri ton → bulanıklaştırma → Canny/adaptif eşik → dış hatlar →
    4 köşeli, dışbükey ve kareye yakın en büyük dörtgen. Bulamazsa ``None``.
    Otomatik bulma başarısız olursa arayüzden elle 4 köşe tıklanabilir.
    """
    import cv2

    if frame is None or frame.size == 0:
        return None

    h, w = frame.shape[:2]
    frame_area = float(h * w)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    kenar_goruntuleri = []
    kenar_goruntuleri.append(cv2.Canny(gray, 40, 130))
    kenar_goruntuleri.append(cv2.Canny(gray, 80, 200))
    # Düşük kontrastlı/ahşap tahtalar için adaptif eşik
    adaptive = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 51, 5
    )
    kenar_goruntuleri.append(cv2.Canny(adaptive, 30, 120))

    en_iyi: tuple[float, np.ndarray] | None = None
    for edges in kenar_goruntuleri:
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:40]:
            area = abs(cv2.contourArea(cnt))
            if area < frame_area * min_area_ratio:
                continue
            peri = cv2.arcLength(cnt, True)
            if peri <= 0:
                continue
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
            if len(approx) != 4 or not cv2.isContourConvex(approx):
                continue
            pts = order_corners(approx.reshape(4, 2))
            a, b, c, d = _side_lengths(pts)
            if min(a, b, c, d) <= 1:
                continue
            # Karşılıklı kenarlar birbirine yakın, uzunluk oranı kareye yakın olmalı
            yatay = (a + c) / 2.0
            dikey = (b + d) / 2.0
            oran = yatay / dikey if dikey else 0.0
            if not (0.62 <= oran <= 1.62):
                continue
            karelik = 1.0 - min(abs(oran - 1.0), 0.6) / 0.6
            # İç alanı ve kareliği birleştir; çerçeve/kenar gürültüsünü ele
            skor = (area / frame_area) * (0.35 + 0.65 * karelik)
            if en_iyi is None or skor > en_iyi[0]:
                en_iyi = (skor, pts)

    if en_iyi is None:
        return None
    pts = en_iyi[1]
    # Çok küçük ya da neredeyse tüm kareyi kaplayan (yanlış) bulguları ele
    if _quad_area(pts) < frame_area * min_area_ratio:
        return None
    return pts


def board_angle(corners: Sequence[Sequence[float]]) -> float:
    """Tahtanın üst kenarının yatayla yaptığı açı (derece)."""
    pts = order_corners(corners)
    dx = float(pts[1][0] - pts[0][0])
    dy = float(pts[1][1] - pts[0][1])
    return math.degrees(math.atan2(dy, dx))
