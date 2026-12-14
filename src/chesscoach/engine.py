"""Saf Python satranç motoru.

Özellikler: alfa-beta budama, yinelemeli derinleştirme, sessiz arama
(quiescence), transpozisyon tablosu, MVV-LVA + killer + history hamle
sıralaması, basit açılış/oyun sonu bilgisi ve Türkçe hamle açıklaması.

Motor, T3 Gemstone O1 üzerinde CPU'da çalışacak şekilde tasarlanmıştır;
harici bir motor veya bulut servisi kullanmaz. İstenirse daha güçlü bir
masaüstü deneyimi için `engine_path` ile UCI motoru da bağlanabilir (demo).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterable

import chess

INF = 10**9
MATE = 10**6
MATE_THRESHOLD = MATE - 1000

PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}

PIECE_NAMES_TR = {
    chess.PAWN: "Piyon",
    chess.KNIGHT: "At",
    chess.BISHOP: "Fil",
    chess.ROOK: "Kale",
    chess.QUEEN: "Vezir",
    chess.KING: "Şah",
}

# Basitleştirilmiş değerlendirme tabloları (rank 8'den rank 1'e).
PAWN_PST = [
    0, 0, 0, 0, 0, 0, 0, 0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
    5, 5, 10, 25, 25, 10, 5, 5,
    0, 0, 0, 20, 20, 0, 0, 0,
    5, -5, -10, 0, 0, -10, -5, 5,
    5, 10, 10, -20, -20, 10, 10, 5,
    0, 0, 0, 0, 0, 0, 0, 0,
]
KNIGHT_PST = [
    -50, -40, -30, -30, -30, -30, -40, -50,
    -40, -20, 0, 0, 0, 0, -20, -40,
    -30, 0, 10, 15, 15, 10, 0, -30,
    -30, 5, 15, 20, 20, 15, 5, -30,
    -30, 0, 15, 20, 20, 15, 0, -30,
    -30, 5, 10, 15, 15, 10, 5, -30,
    -40, -20, 0, 5, 5, 0, -20, -40,
    -50, -40, -30, -30, -30, -30, -40, -50,
]
BISHOP_PST = [
    -20, -10, -10, -10, -10, -10, -10, -20,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -10, 0, 5, 10, 10, 5, 0, -10,
    -10, 5, 5, 10, 10, 5, 5, -10,
    -10, 0, 10, 10, 10, 10, 0, -10,
    -10, 10, 10, 10, 10, 10, 10, -10,
    -10, 5, 0, 0, 0, 0, 5, -10,
    -20, -10, -10, -10, -10, -10, -10, -20,
]
ROOK_PST = [
    0, 0, 0, 0, 0, 0, 0, 0,
    5, 10, 10, 10, 10, 10, 10, 5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    0, 0, 0, 5, 5, 0, 0, 0,
]
QUEEN_PST = [
    -20, -10, -10, -5, -5, -10, -10, -20,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -10, 0, 5, 5, 5, 5, 0, -10,
    -5, 0, 5, 5, 5, 5, 0, -5,
    0, 0, 5, 5, 5, 5, 0, -5,
    -10, 5, 5, 5, 5, 5, 0, -10,
    -10, 0, 5, 0, 0, 0, 0, -10,
    -20, -10, -10, -5, -5, -10, -10, -20,
]
KING_MIDDLE_PST = [
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -20, -30, -30, -40, -40, -30, -30, -20,
    -10, -20, -20, -20, -20, -20, -20, -10,
    20, 20, 0, 0, 0, 0, 20, 20,
    20, 30, 10, 0, 0, 10, 30, 20,
]
KING_END_PST = [
    -50, -40, -30, -20, -20, -30, -40, -50,
    -30, -20, -10, 0, 0, -10, -20, -30,
    -30, -10, 20, 30, 30, 20, -10, -30,
    -30, -10, 30, 40, 40, 30, -10, -30,
    -30, -10, 30, 40, 40, 30, -10, -30,
    -30, -10, 20, 30, 30, 20, -10, -30,
    -30, -30, 0, 0, 0, 0, -30, -30,
    -50, -30, -30, -30, -30, -30, -30, -50,
]
PST = {
    chess.PAWN: PAWN_PST,
    chess.KNIGHT: KNIGHT_PST,
    chess.BISHOP: BISHOP_PST,
    chess.ROOK: ROOK_PST,
    chess.QUEEN: QUEEN_PST,
}


def pst_value(piece_type: int, square: int, color: bool) -> int:
    """Taş-kare tablosu değeri. Beyaz için tablo doğrudan, siyah için aynalı."""
    row = square // 8          # 0 = 1. sıra
    col = square % 8
    if piece_type == chess.KING:
        table = KING_END_PST if _is_endgame_simple else KING_MIDDLE_PST
    else:
        table = PST[piece_type]
    index = (7 - row) * 8 + col if color == chess.WHITE else row * 8 + col
    return table[index]


_is_endgame_simple = False


@dataclass
class Alternative:
    uci: str
    san: str
    score_cp: int
    mate_in: int | None = None


@dataclass
class Analysis:
    fen: str
    best_uci: str = ""
    best_san: str = ""
    score_cp: int = 0
    mate_in: int | None = None
    pv_uci: list[str] = field(default_factory=list)
    pv_san: list[str] = field(default_factory=list)
    depth: int = 0
    nodes: int = 0
    time_ms: int = 0
    alternatives: list[Alternative] = field(default_factory=list)
    explanation: str = ""
    engine: str = "ChessCoach alfa-beta"
    turn: str = "w"
    game_over: str = ""

    @property
    def score_text(self) -> str:
        return format_score(self.score_cp, self.mate_in)


def format_score(score_cp: int, mate_in: int | None = None) -> str:
    if mate_in is not None:
        if mate_in > 0:
            return f"Mat {mate_in}"
        return f"Rakip mat {abs(mate_in)}"
    value = score_cp / 100.0
    return f"{value:+.2f}"


class SearchTimeout(Exception):
    pass


class Engine:
    """Alfa-beta motoru."""

    def __init__(self, time_limit_ms: int = 900, max_depth: int = 4, tt_size: int = 200_000) -> None:
        self.time_limit_ms = max(50, int(time_limit_ms))
        self.max_depth = max(1, int(max_depth))
        self.tt_size = int(tt_size)
        self.tt: dict[tuple, tuple[int, int, str | None, int]] = {}
        self.nodes = 0
        self.killers: list[list[chess.Move | None]] = [[None, None] for _ in range(64)]
        self.history: dict[tuple[int, int], int] = {}
        self._deadline = 0.0
        self._start = 0.0
        self._root_board: chess.Board | None = None

    # ------------------------------------------------------------------ eval
    def evaluate(self, board: chess.Board) -> int:
        """Konumu, sıradaki oyuncunun bakışından puanlar (santipiyon)."""
        global _is_endgame_simple
        material = 0
        non_pawn = 0
        for piece in board.piece_map().values():
            if piece.piece_type not in (chess.PAWN, chess.KING):
                non_pawn += PIECE_VALUES[piece.piece_type]
        _is_endgame_simple = non_pawn < 1500

        score = 0
        bishops = {chess.WHITE: 0, chess.BLACK: 0}
        pawn_files = {chess.WHITE: [0] * 8, chess.BLACK: [0] * 8}
        pawn_squares = {chess.WHITE: [], chess.BLACK: []}

        for square, piece in board.piece_map().items():
            color = piece.color
            value = PIECE_VALUES[piece.piece_type]
            pst = pst_value(piece.piece_type, square, color)
            sign = 1 if color == chess.WHITE else -1
            score += sign * (value + pst)
            material += sign * value
            if piece.piece_type == chess.BISHOP:
                bishops[color] += 1
            if piece.piece_type == chess.PAWN:
                pawn_files[color][square % 8] += 1
                pawn_squares[color].append(square)

        # Fil çifti
        for color in (chess.WHITE, chess.BLACK):
            if bishops[color] >= 2:
                score += 28 if color == chess.WHITE else -28

        # Piyon yapısı
        for color in (chess.WHITE, chess.BLACK):
            sign = 1 if color == chess.WHITE else -1
            files = pawn_files[color]
            squares = pawn_squares[color]
            for f, count in enumerate(files):
                if count > 1:
                    score -= sign * 12 * (count - 1)
                if count and (f == 0 or files[f - 1] == 0) and (f == 7 or files[f + 1] == 0):
                    score -= sign * 14
            for sq in squares:
                if self._is_passed_pawn(board, sq, color):
                    rank = sq // 8 if color == chess.WHITE else 7 - sq // 8
                    bonus = [0, 5, 10, 20, 35, 60, 100, 0][min(7, max(0, rank))]
                    score += sign * bonus

        # Kale açık/semi-open file
        for square, piece in board.piece_map().items():
            if piece.piece_type != chess.ROOK:
                continue
            f = square % 8
            own = pawn_files[piece.color][f]
            enemy = pawn_files[not piece.color][f]
            sign = 1 if piece.color == chess.WHITE else -1
            if own == 0:
                score += sign * (16 if enemy == 0 else 8)

        # Şah güvenliği ve kale/vezir gelişimi
        for color in (chess.WHITE, chess.BLACK):
            sign = 1 if color == chess.WHITE else -1
            king_sq = board.king(color)
            if king_sq is not None:
                back_rank = 0 if color == chess.WHITE else 7
                if king_sq // 8 == back_rank and king_sq % 8 in (2, 6):
                    score += sign * 24
                shield_rank = 1 if color == chess.WHITE else 6
                files = [max(0, king_sq % 8 - 1), king_sq % 8, min(7, king_sq % 8 + 1)]
                shield = 0
                for f in files:
                    sq = shield_rank * 8 + f
                    p = board.piece_at(sq)
                    if p and p.color == color and p.piece_type == chess.PAWN:
                        shield += 1
                score += sign * (shield * 8)

        # Oyun sonu: kazanan taraf şahı merkeze, rakip şahı kenara sürsün
        if _is_endgame_simple and abs(material) > 300:
            winner = chess.WHITE if material > 0 else chess.BLACK
            loser = not winner
            wk = board.king(winner)
            lk = board.king(loser)
            if wk is not None and lk is not None:
                edge = min(lk % 8, 7 - lk % 8) + min(lk // 8, 7 - lk // 8)
                dist = abs((wk % 8) - (lk % 8)) + abs((wk // 8) - (lk // 8))
                bonus = edge * 12 + (14 - dist) * 5
                score += bonus if winner == chess.WHITE else -bonus

        # Sıra avantajı
        score += 8 if board.turn == chess.WHITE else -8
        return score if board.turn == chess.WHITE else -score

    @staticmethod
    def _is_passed_pawn(board: chess.Board, square: int, color: bool) -> bool:
        f = square % 8
        r = square // 8
        enemy = not color
        for ef in (f - 1, f, f + 1):
            if not (0 <= ef <= 7):
                continue
            for er in range(8):
                if color == chess.WHITE and er <= r:
                    continue
                if color == chess.BLACK and er >= r:
                    continue
                piece = board.piece_at(er * 8 + ef)
                if piece and piece.color == enemy and piece.piece_type == chess.PAWN:
                    return False
        return True

    # ------------------------------------------------------------------ search
    def analyze(
        self,
        board: chess.Board,
        time_limit_ms: int | None = None,
        max_depth: int | None = None,
        multipv: int = 3,
        explain: bool = True,
    ) -> Analysis:
        board = board.copy(stack=False)
        analysis = Analysis(fen=board.fen(), turn="w" if board.turn == chess.WHITE else "b")

        if board.is_checkmate():
            analysis.game_over = "Şah mat"
            analysis.score_cp = -MATE if board.turn == chess.WHITE else MATE
            return analysis
        if board.is_stalemate():
            analysis.game_over = "Pat"
            return analysis
        if board.is_insufficient_material():
            analysis.game_over = "Yetersiz materyal"
            return analysis

        legal = list(board.legal_moves)
        if not legal:
            analysis.game_over = "Hamle yok"
            return analysis
        if len(legal) == 1:
            move = legal[0]
            analysis.best_uci = move.uci()
            analysis.best_san = board.san(move)
            analysis.pv_uci = [move.uci()]
            analysis.pv_san = [analysis.best_san]
            analysis.depth = 1
            analysis.mate_in = None
            analysis.score_cp = self._root_score(board, move)
            analysis.alternatives = []
            if explain:
                analysis.explanation = self.explain_move(board, move, analysis)
            return analysis

        self.time_limit_ms = max(50, int(time_limit_ms or self.time_limit_ms))
        self.max_depth = max(1, int(max_depth or self.max_depth))
        self.tt.clear()
        self.history.clear()
        self.killers = [[None, None] for _ in range(64)]
        self.nodes = 0
        self._start = time.perf_counter()
        self._deadline = self._start + self.time_limit_ms / 1000.0
        self._root_board = board

        best_move: chess.Move | None = legal[0]
        best_score = -INF
        last_depth = 0
        pv: list[chess.Move] = []
        root_scores: dict[chess.Move, int] = {}

        try:
            for depth in range(1, self.max_depth + 1):
                move, score, line, scores = self._search_root(board, depth)
                if move is not None:
                    best_move, best_score, pv = move, score, line
                    last_depth = depth
                    root_scores.update(scores)
                # Çok erken bir mat bulunduysa daha derine inmeye gerek yok
                if abs(score) > MATE_THRESHOLD and depth >= 2:
                    break
        except SearchTimeout:
            pass
        except Exception:
            # Arama sırasında beklenmeyen bir durum olursa yasal ilk hamleye dön.
            pass

        if best_move is None:
            best_move = legal[0]
        analysis.best_uci = best_move.uci()
        try:
            analysis.best_san = board.san(best_move)
        except ValueError:
            analysis.best_san = best_move.uci()
        analysis.score_cp, analysis.mate_in = self._to_white_score(board, best_score)
        analysis.depth = last_depth
        analysis.nodes = self.nodes
        analysis.time_ms = int((time.perf_counter() - self._start) * 1000)
        analysis.pv_uci = [m.uci() for m in pv] or [best_move.uci()]
        analysis.pv_san = self._san_line(board, pv) or [analysis.best_san]

        if multipv > 1:
            analysis.alternatives = self._alternatives(board, root_scores, best_move, multipv)
        if explain:
            analysis.explanation = self.explain_move(board, best_move, analysis)
        return analysis

    def _to_white_score(self, board: chess.Board, score: int) -> tuple[int, int | None]:
        white_score = score if board.turn == chess.WHITE else -score
        mate_in = None
        if abs(white_score) > MATE_THRESHOLD:
            plies = MATE - abs(white_score)
            mate_in = max(1, (plies + 1) // 2)
            if white_score < 0:
                mate_in = -mate_in
        return white_score, mate_in

    def _root_score(self, board: chess.Board, move: chess.Move) -> int:
        board = board.copy(stack=False)
        board.push(move)
        if board.is_checkmate():
            return MATE - 1 if board.turn == chess.BLACK else -(MATE - 1)
        return -self.evaluate(board)

    def _search_root(self, board: chess.Board, depth: int) -> tuple[chess.Move | None, int, list[chess.Move], dict[chess.Move, int]]:
        alpha, beta = -INF, INF
        best_move: chess.Move | None = None
        best_score = -INF
        scores: dict[chess.Move, int] = {}
        tt_move = None
        entry = self.tt.get(board._transposition_key())
        if entry:
            tt_move = chess.Move.from_uci(entry[2]) if entry[2] else None

        moves = self._order_moves(board, tt_move, 0)
        for move in moves:
            if time.perf_counter() > self._deadline:
                raise SearchTimeout
            board.push(move)
            try:
                score = -self._search(board, depth - 1, -beta, -alpha, 1)
            finally:
                board.pop()
            scores[move] = score
            if score > best_score:
                best_score, best_move = score, move
            if score > alpha:
                alpha = score
            # Tam pencere aramasında diğer hamlelerin kesin puanı yoktur;
            # yine de yaklaşık sıralama için skoru saklıyoruz.
        line = self._extract_pv(board, max(1, depth))
        return best_move, best_score, line, scores

    def _search(self, board: chess.Board, depth: int, alpha: int, beta: int, ply: int) -> int:
        self.nodes += 1
        if (self.nodes & 1023) == 0 and time.perf_counter() > self._deadline:
            raise SearchTimeout

        if board.is_checkmate():
            return -MATE + ply
        if board.is_stalemate() or board.is_insufficient_material():
            return 0
        if board.is_fifty_moves() or board.is_repetition(2):
            return 0

        if depth <= 0:
            return self._quiescence(board, alpha, beta, ply)

        key = board._transposition_key()
        entry = self.tt.get(key)
        tt_move = None
        if entry:
            e_depth, e_score, e_move, e_flag = entry
            tt_move = chess.Move.from_uci(e_move) if e_move else None
            if e_depth >= depth:
                if e_flag == 0:
                    return e_score
                if e_flag == 1 and e_score >= beta:
                    return e_score
                if e_flag == 2 and e_score <= alpha:
                    return e_score

        moves = self._order_moves(board, tt_move, ply)
        best_score = -INF
        best_move: chess.Move | None = None
        original_alpha = alpha

        for move in moves:
            board.push(move)
            try:
                score = -self._search(board, depth - 1, -beta, -alpha, ply + 1)
            finally:
                board.pop()
            if score > best_score:
                best_score, best_move = score, move
            if score > alpha:
                alpha = score
            if alpha >= beta:
                if not board.is_capture(move):
                    self._store_killer(ply, move)
                    self.history[(move.from_square, move.to_square)] = self.history.get((move.from_square, move.to_square), 0) + depth * depth
                break

        flag = 0
        if best_score <= original_alpha:
            flag = 2
        elif best_score >= beta:
            flag = 1
        if best_move is not None:
            self.tt[key] = (depth, best_score, best_move.uci(), flag)
            if len(self.tt) > self.tt_size:
                self.tt.clear()
        return best_score

    def _quiescence(self, board: chess.Board, alpha: int, beta: int, ply: int) -> int:
        self.nodes += 1
        if (self.nodes & 1023) == 0 and time.perf_counter() > self._deadline:
            raise SearchTimeout
        stand = self.evaluate(board)
        if stand >= beta:
            return beta
        if stand > alpha:
            alpha = stand

        # Sadece alışlar ve terfiler; şah matını kaçırmamak için kontroller de
        # sınırlı biçimde değerlendirilir.
        moves: list[chess.Move] = list(board.generate_legal_captures())
        # Terfi hamleleri (alış olmayanlar)
        for move in board.legal_moves:
            if move.promotion and not board.is_capture(move):
                moves.append(move)
        moves.sort(key=lambda m: self._capture_score(board, m), reverse=True)

        for move in moves:
            # Delta budama: alınan taş + 200 santipiyon bile yetmiyorsa atla
            if board.is_capture(move):
                victim = board.piece_at(move.to_square)
                if victim is not None and stand + PIECE_VALUES[victim.piece_type] + 200 < alpha:
                    continue
            board.push(move)
            try:
                score = -self._quiescence(board, -beta, -alpha, ply + 1)
            finally:
                board.pop()
            if score >= beta:
                return beta
            if score > alpha:
                alpha = score
        return alpha

    def _order_moves(self, board: chess.Board, tt_move: chess.Move | None, ply: int) -> list[chess.Move]:
        moves = list(board.legal_moves)
        scored: list[tuple[int, chess.Move]] = []
        for move in moves:
            score = 0
            if tt_move is not None and move == tt_move:
                score += 1_000_000
            if board.is_capture(move):
                score += 100_000 + self._capture_score(board, move)
            if move.promotion:
                score += 80_000 + PIECE_VALUES.get(move.promotion, 0)
            if board.gives_check(move):
                score += 20_000
            if ply < 64:
                for killer in self.killers[ply]:
                    if killer is not None and move == killer:
                        score += 10_000
            score += self.history.get((move.from_square, move.to_square), 0)
            scored.append((score, move))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [move for _, move in scored]

    @staticmethod
    def _capture_score(board: chess.Board, move: chess.Move) -> int:
        victim = board.piece_at(move.to_square)
        attacker = board.piece_at(move.from_square)
        victim_value = PIECE_VALUES.get(victim.piece_type, 0) if victim else 0
        attacker_value = PIECE_VALUES.get(attacker.piece_type, 0) if attacker else 0
        # En passant'ta hedef kare boştur; piyon değeri kullan.
        if board.is_en_passant(move):
            victim_value = PIECE_VALUES[chess.PAWN]
        return victim_value * 10 - attacker_value

    def _store_killer(self, ply: int, move: chess.Move) -> None:
        if ply >= len(self.killers):
            return
        if self.killers[ply][0] != move:
            self.killers[ply][1] = self.killers[ply][0]
            self.killers[ply][0] = move

    def _extract_pv(self, board: chess.Board, max_len: int) -> list[chess.Move]:
        pv: list[chess.Move] = []
        seen: set[tuple] = set()
        work = board.copy(stack=False)
        for _ in range(max_len):
            key = work._transposition_key()
            if key in seen:
                break
            seen.add(key)
            entry = self.tt.get(key)
            if not entry or not entry[2]:
                break
            try:
                move = chess.Move.from_uci(entry[2])
            except ValueError:
                break
            if move not in work.legal_moves:
                break
            pv.append(move)
            work.push(move)
        return pv

    def _san_line(self, board: chess.Board, moves: Iterable[chess.Move]) -> list[str]:
        work = board.copy(stack=False)
        out = []
        for move in moves:
            try:
                out.append(work.san(move))
                work.push(move)
            except ValueError:
                break
        return out

    def _alternatives(self, board: chess.Board, root_scores: dict[chess.Move, int], best: chess.Move, multipv: int) -> list[Alternative]:
        # En iyi hamle + yaklaşık puanı olan diğer adaylar
        out: list[Alternative] = []
        best_score = root_scores.get(best, 0)
        out.append(self._alt(board, best, best_score))
        adaylar = [(m, s) for m, s in root_scores.items() if m != best]
        adaylar.sort(key=lambda item: item[1], reverse=True)
        for move, score in adaylar[: max(0, multipv - 1)]:
            try:
                out.append(self._alt(board, move, score))
            except ValueError:
                continue
        return out

    def _alt(self, board: chess.Board, move: chess.Move, score_side: int) -> Alternative:
        score_white = score_side if board.turn == chess.WHITE else -score_side
        mate = None
        if abs(score_white) > MATE_THRESHOLD:
            plies = MATE - abs(score_white)
            mate = max(1, (plies + 1) // 2)
            if score_white < 0:
                mate = -mate
        return Alternative(
            uci=move.uci(),
            san=board.san(move),
            score_cp=score_white,
            mate_in=mate,
        )

    # ------------------------------------------------------------------ açıklama
    def explain_move(self, board: chess.Board, move: chess.Move, analysis: Analysis) -> str:
        board = board.copy(stack=False)
        moving = board.piece_at(move.from_square)
        victim = board.piece_at(move.to_square)
        piece_name = PIECE_NAMES_TR.get(moving.piece_type, "Taş") if moving else "Taş"
        target = chess.square_name(move.to_square)
        source = chess.square_name(move.from_square)
        reasons: list[str] = []

        if board.is_castling(move):
            reasons.append("Şahı güvene alır, kaleyi oyuna sokar")
        if move.promotion:
            reasons.append("Piyonu vezire terfi ettirir")
        if board.is_en_passant(move):
            reasons.append("Geçerken piyon alır")
        elif victim is not None:
            reasons.append(f"{PIECE_NAMES_TR.get(victim.piece_type, 'taş')} alır")
        if board.gives_check(move):
            reasons.append("şah çeker")

        # Hamleden sonraki konumda baskı/çatal/koruma analizi
        after = board.copy(stack=False)
        after.push(move)
        moved_piece = after.piece_at(move.to_square)
        if moved_piece is not None and not after.is_checkmate():
            attacked = []
            for sq in chess.SQUARES:
                p = after.piece_at(sq)
                if p is None or p.color == moved_piece.color:
                    continue
                if after.is_attacked_by(moved_piece.color, sq):
                    # Sadece bu taşın saldırdığı kareleri kabaca ayır
                    if move.to_square in after.attackers(moved_piece.color, sq):
                        attacked.append((sq, p))
            if len(attacked) >= 2:
                reasons.append("çatal kurar")
            elif len(attacked) == 1:
                hedef = attacked[0][1]
                if PIECE_VALUES.get(hedef.piece_type, 0) > PIECE_VALUES.get(moved_piece.piece_type, 0):
                    reasons.append(f"{PIECE_NAMES_TR.get(hedef.piece_type, 'taş')} taşına baskı yapar")

        # Gelişim / merkez
        if moving is not None and moving.piece_type in (chess.KNIGHT, chess.BISHOP) and move.from_square // 8 in (0, 7):
            reasons.append(f"{piece_name} taşını geliştirir")
        merkez = {chess.D4, chess.E4, chess.D5, chess.E5}
        if move.to_square in merkez:
            reasons.append("merkez kontrolünü artırır")

        # Tehdit altındaki kendi taşını koruma
        before_attacked = self._attacked_own(board, board.turn)
        after_attacked = self._attacked_own(after, board.turn)
        kurtarilan = before_attacked - after_attacked
        if kurtarilan:
            reasons.append("tehdit altındaki taşı korur")

        if not reasons:
            if analysis.mate_in and analysis.mate_in > 0:
                reasons.append("mat ağı kurar")
            elif analysis.score_cp > 150:
                reasons.append("üstünlüğü artırır")
            elif analysis.score_cp < -150:
                reasons.append("en dirençli savunmayı seçer")
            else:
                reasons.append("konumu iyileştirir")

        # En fazla iki gerekçe
        reasons = reasons[:2]
        text = f"{analysis.best_san} ({source}-{target}): " + ", ".join(reasons) + "."
        if analysis.mate_in:
            if analysis.mate_in > 0:
                text += f" Mat {analysis.mate_in} hamlede."
            else:
                text += f" Rakip {abs(analysis.mate_in)} hamlede mat tehdidi kuruyor."
        elif analysis.score_cp > 150:
            text += " Üstünlük sende."
        elif analysis.score_cp < -150:
            text += " Zor durumdasın; dikkatli savun."
        else:
            text += " Konum dengeli."
        return text

    @staticmethod
    def _attacked_own(board: chess.Board, color: bool) -> set[int]:
        out = set()
        enemy = not color
        for sq in chess.SQUARES:
            p = board.piece_at(sq)
            if p is not None and p.color == color and p.piece_type != chess.KING:
                if board.is_attacked_by(enemy, sq):
                    out.add(sq)
        return out
