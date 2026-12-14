"""Hamle çıkarımı.

Görünen tahta, mevcut konumun yasal hamleleriyle karşılaştırılır: her aday
hamle (ve istenirse rakibin cevabı) simüle edilir, sonuç görüntüyle en az
uyuşmazlık veren dizi seçilir. Bu yaklaşım sayesinde rok, geçerken alma
(en passant) ve terfi gibi özel hamleler için ayrı kod gerekmez.

Kaynak: ``chess-vision`` projesinin MIT lisanslı ``tracker`` modülü, bu proje
için uyarlanmıştır.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

import chess

from . import geometry

EMPTY = "."
UNKNOWN = "?"


@dataclass
class Inference:
    """Bir gözlemden çıkarılan hamle dizisi."""

    moves: list[chess.Move] = field(default_factory=list)
    san: list[str] = field(default_factory=list)
    mismatches: int = 0
    confident: bool = False
    ambiguous: bool = False
    candidates: int = 0

    @property
    def uci(self) -> list[str]:
        return [move.uci() for move in self.moves]

    def __bool__(self) -> bool:
        return self.confident

    def __str__(self) -> str:
        if not self.moves:
            return "(hamle yok)"
        flag = "" if self.confident else f" [güvenilmez, uyumsuzluk={self.mismatches}]"
        return " ".join(self.san) + flag


def board_to_grid(board: chess.Board, orientation: str = "white") -> list[list[str]]:
    """Konumu, kamera görüntüsüyle aynı biçimde 8x8 etiket ızgarasına çevirir."""
    grid = [[EMPTY] * geometry.GRID for _ in range(geometry.GRID)]
    for square, piece in board.piece_map().items():
        row, col = geometry.square_coords(chess.square_name(square), orientation)
        grid[row][col] = piece.symbol()
    return grid


def mismatches(board: chess.Board, grid: list[list[str]], orientation: str = "white") -> int:
    """Konum ile gözlem arasındaki farklı kare sayısı. '?' olan kareler sayılmaz."""
    total = 0
    for square in chess.SQUARES:
        row, col = geometry.square_coords(chess.square_name(square), orientation)
        observed = grid[row][col]
        if observed in (UNKNOWN, None, ""):
            continue
        piece = board.piece_at(square)
        actual = piece.symbol() if piece is not None else EMPTY
        if observed != actual:
            total += 1
    return total


class MoveInferrer:
    """Geçerli konumu tutan ve yeni gözlemlerden hamle çıkaran sınıf."""

    def __init__(
        self,
        fen: str | None = None,
        board: chess.Board | None = None,
        max_plies: int = 2,
        max_mismatches: int = 0,
    ) -> None:
        if board is not None:
            self.board: chess.Board = board
        elif fen is not None:
            self.board = chess.Board(fen)
        else:
            self.board = chess.Board()
        self.max_plies = max(1, int(max_plies))
        self.max_mismatches = max(0, int(max_mismatches))

    def reset(self, fen: str | None = None) -> None:
        self.board = chess.Board(fen) if fen else chess.Board()

    def accept(self, inference: Inference) -> bool:
        if not inference.confident or not inference.moves:
            return False
        for move in inference.moves:
            self.board.push(move)
        return True

    def infer(self, grid: list[list[str]], orientation: str = "white") -> Inference:
        if not self.board.is_valid():
            return Inference(mismatches=-1)

        fallback: tuple[int, list[tuple[chess.Board, list[chess.Move]]]] | None = None

        for plies in range(1, self.max_plies + 1):
            found: list[tuple[chess.Board, list[chess.Move]]] = []
            best: int | None = None
            for result_board, sequence in self._walk(self.board, [], plies):
                score = mismatches(result_board, grid, orientation)
                if best is None or score < best:
                    best, found = score, [(result_board, sequence)]
                elif score == best:
                    found.append((result_board, sequence))

            if best is None:
                continue
            fallback = (best, found)
            if best <= self.max_mismatches:
                result_board, sequence = found[0]
                return Inference(
                    moves=list(sequence),
                    san=self._san(sequence),
                    mismatches=best,
                    confident=True,
                    ambiguous=len(found) > 1,
                    candidates=len(found),
                )

        if fallback is None:
            return Inference(mismatches=-1)
        best, found = fallback
        _, sequence = found[0]
        return Inference(
            moves=list(sequence),
            san=self._san(sequence),
            mismatches=best,
            confident=False,
            ambiguous=len(found) > 1,
            candidates=len(found),
        )

    def _walk(
        self, board: chess.Board, sequence: list[chess.Move], plies: int
    ) -> Iterator[tuple[chess.Board, list[chess.Move]]]:
        if plies == 0:
            yield board, list(sequence)
            return
        for move in board.legal_moves:
            next_board = board.copy(stack=False)
            next_board.push(move)
            sequence.append(move)
            yield from self._walk(next_board, sequence, plies - 1)
            sequence.pop()

    def _san(self, sequence: list[chess.Move]) -> list[str]:
        board = self.board.copy(stack=False)
        notations = []
        for move in sequence:
            notations.append(board.san(move))
            board.push(move)
        return notations


def format_move_line(fen_before: str, san_moves: list[str]) -> str:
    """Hamleleri '1. e4 e5' biçiminde numaralandırır."""
    if not san_moves:
        return ""
    board = chess.Board(fen_before)
    parts: list[str] = []
    for san in san_moves:
        if board.turn == chess.WHITE:
            parts.append(f"{board.fullmove_number}.")
        elif not parts:
            parts.append(f"{board.fullmove_number}...")
        parts.append(san)
        board.push_san(san)
    return " ".join(parts)
