"""Tahta ve kamera görüntüsü çizimleri.

2B tahta (tarayıcı ve demo kaynağı için), kamera üzerine öneri oku ve JPEG
dönüşümleri burada. Taşlar Unicode satranç sembolleriyle çizilir; ek görsel
dosya gerekmez.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Iterable

import numpy as np

from . import geometry, recognize

_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\seguisym.ttf",
    r"C:\Windows\Fonts\DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansSymbols2-Regular.ttf",
]

_FONT_PATH: str | None = None


def _font_path() -> str | None:
    global _FONT_PATH
    if _FONT_PATH is not None:
        return _FONT_PATH or None
    for candidate in _FONT_CANDIDATES:
        if Path(candidate).exists():
            _FONT_PATH = candidate
            return candidate
    try:
        import matplotlib
        p = Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf" / "DejaVuSans.ttf"
        if p.exists():
            _FONT_PATH = str(p)
            return _FONT_PATH
    except Exception:
        pass
    _FONT_PATH = ""
    return None


def get_font(size: int):
    from PIL import ImageFont

    path = _font_path()
    if path:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            pass
    return ImageFont.load_default()


# --------------------------------------------------------------------------- 2B tahta


def render_board(
    board,
    orientation: str = "white",
    size: int = 640,
    last_move: tuple[str, str] | None = None,
    arrow: tuple[str, str] | None = None,
    show_coords: bool = True,
    style: str = "wood",
) -> np.ndarray:
    """Bir ``chess.Board`` konumunu BGR görüntü olarak çizer."""
    from PIL import Image, ImageDraw

    if style == "green":
        light, dark = (238, 238, 210), (118, 150, 86)
    elif style == "blue":
        light, dark = (222, 227, 230), (110, 140, 170)
    else:
        light, dark = (240, 217, 181), (181, 136, 99)

    img = Image.new("RGB", (size, size), (30, 30, 34))
    draw = ImageDraw.Draw(img)
    step = size / 8.0
    font = get_font(int(step * 0.68))
    coord_font = get_font(max(10, int(step * 0.16)))

    for row in range(8):
        for col in range(8):
            x0, y0 = col * step, row * step
            x1, y1 = (col + 1) * step, (row + 1) * step
            color = light if (row + col) % 2 == 0 else dark
            draw.rectangle([x0, y0, x1, y1], fill=color)
            if show_coords:
                square = geometry.square_name(row, col, orientation)
                if col == 0:
                    draw.text((x0 + 3, y0 + 2), square[1], font=coord_font, fill=(70, 60, 50))
                if row == 7:
                    draw.text((x1 - step * 0.16, y1 - step * 0.22), square[0], font=coord_font, fill=(70, 60, 50))

    # Vurgular
    if last_move:
        for sq in last_move:
            try:
                row, col = geometry.square_coords(sq, orientation)
            except ValueError:
                continue
            overlay = Image.new("RGBA", (size, size), (0, 0, 0, 0))
            od = ImageDraw.Draw(overlay)
            od.rectangle(
                [col * step, row * step, (col + 1) * step, (row + 1) * step],
                fill=(255, 220, 80, 80),
            )
            img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
            draw = ImageDraw.Draw(img)

    # Taşlar
    for row in range(8):
        for col in range(8):
            square = geometry.square_name(row, col, orientation)
            piece = board.piece_at(__import__("chess").parse_square(square))
            if piece is None:
                continue
            glyph = recognize.PIECE_UNICODE.get(piece.symbol(), "")
            if not glyph:
                continue
            x0, y0 = col * step, row * step
            bbox = draw.textbbox((0, 0), glyph, font=font)
            w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
            tx = x0 + (step - w) / 2 - bbox[0]
            ty = y0 + (step - h) / 2 - bbox[1]
            if piece.color:
                fill, stroke = (250, 250, 245), (30, 30, 30)
            else:
                fill, stroke = (28, 28, 30), (225, 225, 225)
            draw.text((tx, ty), glyph, font=font, fill=fill, stroke_width=2, stroke_fill=stroke)

    # Öneri oku
    if arrow:
        _draw_board_arrow(draw, arrow, orientation, step, size)

    return np.array(img)[:, :, ::-1].copy()


def _draw_board_arrow(draw, arrow: tuple[str, str], orientation: str, step: float, size: int) -> None:
    try:
        r1, c1 = geometry.square_coords(arrow[0], orientation)
        r2, c2 = geometry.square_coords(arrow[1], orientation)
    except ValueError:
        return
    x1, y1 = (c1 + 0.5) * step, (r1 + 0.5) * step
    x2, y2 = (c2 + 0.5) * step, (r2 + 0.5) * step
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if length < 1:
        return
    ux, uy = dx / length, dy / length
    # Oku kısalt, böylece taşın üstünü kapatmasın
    start = (x1 + ux * step * 0.22, y1 + uy * step * 0.22)
    end = (x2 - ux * step * 0.30, y2 - uy * step * 0.30)
    width = max(3, int(step * 0.10))
    draw.line([start, end], fill=(40, 220, 120), width=width)
    head = max(10, int(step * 0.26))
    left = (end[0] - ux * head - uy * head * 0.55, end[1] - uy * head + ux * head * 0.55)
    right = (end[0] - ux * head + uy * head * 0.55, end[1] - uy * head - ux * head * 0.55)
    draw.polygon([end, left, right], fill=(40, 220, 120))


def render_board_png(board, **kwargs) -> bytes:
    import cv2

    image = render_board(board, **kwargs)
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("PNG kodlanamadı")
    return buf.tobytes()


def to_jpeg(frame: np.ndarray, quality: int = 80) -> bytes:
    import cv2

    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("JPEG kodlanamadı")
    return buf.tobytes()


# --------------------------------------------------------------------------- kamera üzerine çizim


def draw_camera_overlay(
    frame: np.ndarray,
    corners,
    board,
    orientation: str = "white",
    recommendation: tuple[str, str] | None = None,
    last_move: tuple[str, str] | None = None,
    label: str = "",
) -> np.ndarray:
    """Kamera karesinin üzerine tahta karesi vurgusu ve öneri oku çizer."""
    import cv2

    if frame is None or corners is None:
        return frame
    h, w = frame.shape[:2]
    size = 640
    try:
        matrix = geometry.homography(corners, size)
        inv = np.linalg.inv(matrix)
    except Exception:
        return frame

    overlay = frame.copy()
    renkler = []
    if last_move:
        renkler += [(0, 220, 255), (0, 220, 255)]
    if recommendation:
        renkler += [(60, 240, 120), (60, 240, 120)]
    for sq in {s for pair in (last_move or (), recommendation or ()) for s in pair}:
        try:
            poly = geometry.square_polygon(sq, size, margin=0.03)
            pts = geometry.project_points(poly, inv).astype(np.int32)
            cv2.fillPoly(overlay, [pts], (40, 200, 100) if recommendation and sq in recommendation else (0, 200, 255))
        except Exception:
            continue
    cv2.addWeighted(overlay, 0.30, frame, 0.70, 0, frame)

    if recommendation:
        try:
            s, t = recommendation
            p1 = geometry.project_points(np.array([geometry.square_center(s, size)], dtype=np.float32), inv)[0]
            p2 = geometry.project_points(np.array([geometry.square_center(t, size)], dtype=np.float32), inv)[0]
            p1 = tuple(int(v) for v in p1)
            p2 = tuple(int(v) for v in p2)
            cv2.arrowedLine(frame, p1, p2, (0, 0, 0), 8, cv2.LINE_AA, tipLength=0.25)
            cv2.arrowedLine(frame, p1, p2, (60, 240, 120), 4, cv2.LINE_AA, tipLength=0.25)
        except Exception:
            pass

    if label:
        # OpenCV Hershey fontu Türkçe karakterleri desteklemez; ASCII'e indir.
        text = label.encode("ascii", "replace").decode("ascii")
        cv2.rectangle(frame, (10, 10), (10 + 9 * len(text), 38), (20, 20, 24), -1)
        cv2.putText(frame, text, (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 240, 240), 2, cv2.LINE_AA)
    return frame
