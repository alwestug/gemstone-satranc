"""Koç: kameradan gelen kareyi yorumlar, konumu günceller ve hamle önerir.

``Coach`` durum makinesidir; ``CoachWorker`` arka planda kamerayı okur.
Arayüz (Flask) bu sınıfların ürettiği JSON durumunu ve JPEG karelerini sunar.
"""

from __future__ import annotations

import copy
import dataclasses
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import chess
import numpy as np

from . import geometry, recognize
from .capture import FrameSource, open_source
from .config import DEBUG_DIR, MODEL_DIR, TEMPLATES_DIR, Settings, ensure_dirs
from .dsa import load_dsa
from .engine import Alternative, Analysis, Engine
from .render import draw_camera_overlay, to_jpeg
from .tracker import Inference, MoveInferrer

EMPTY = "."
UNKNOWN = "?"


class Coach:
    def __init__(self, settings: Settings, source: FrameSource | None = None) -> None:
        ensure_dirs()
        self.settings = settings
        self.board = chess.Board()
        self.inferrer = MoveInferrer(board=self.board.copy(), max_plies=2)
        self.recognizer = recognize.load_recognizer(settings)
        self.engine = Engine(settings.engine_time_ms, settings.engine_depth)
        # Damıtılmış ağ varsa öneriler ondan gelir; yoksa alfa-beta motoru kullanılır.
        self.dsa = load_dsa(MODEL_DIR)
        self.source: FrameSource = source or open_source(settings)
        self.corners = np.asarray(settings.corners, dtype=np.float32) if settings.ready else None

        self.lock = threading.RLock()
        self.history: list[tuple[str, list[str]]] = []
        self.move_log: list[str] = []
        self.last_frame: np.ndarray | None = None
        self.warped: np.ndarray | None = None
        self.last_recognition: recognize.Recognition | None = None
        self.last_grid: list[list[str]] | None = None
        self._stable_grid: list[list[str]] | None = None
        self._stable_count = 0
        self._accepted_grid: list[list[str]] | None = None
        self.last_move: tuple[str, str] | None = None
        self.analysis: Analysis | None = None
        self._analysis_running = False
        self._analysis_fen = ""
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="chesscoach-engine")
        self._status = "Hazır"
        self._status_code = "ok"
        self._last_error = ""
        self._editing = False
        self._source_open = False
        self._last_capture_error = 0.0
        self._analysis_pending = False
        self.recognize_error = ""

    # ------------------------------------------------------------------ kaynak
    def open_source(self) -> None:
        with self.lock:
            try:
                self.source.close()
            except Exception:
                pass
            self.source = open_source(self.settings)
            self.source.open()
            self._source_open = True
            self._set_status(f"{self.source.describe()} açıldı", "ok")

    def capture(self) -> np.ndarray | None:
        if not self._source_open:
            try:
                self.source.open()
                self._source_open = True
            except Exception as exc:
                self._set_status(f"Kaynak açılamadı: {exc}", "error")
                return None
        try:
            frame = self.source.read()
        except Exception as exc:
            self._source_open = False
            self._set_status(f"Kare okunamadı: {exc}", "error")
            return None
        if frame is None:
            now = time.perf_counter()
            if now - self._last_capture_error > 2.0:
                self._last_capture_error = now
                self._set_status("Kamera karesi gelmiyor; yeniden deneniyor", "warning")
                self._source_open = False
            return None
        return frame

    # ------------------------------------------------------------------ gözlem
    def observe(self, frame: np.ndarray) -> None:
        if frame is None:
            return
        with self.lock:
            self.last_frame = frame.copy()
            if self._editing:
                return

            # Demo modunda tahta doğrudan bilinir; sentetik kare yalnızca gösterim
            # içindir. Böylece kamera/şablon olmadan arayüz ve motor denenebilir.
            if self.settings.source == "demo":
                self._accepted_grid = self._grid_from_board()
                self._stable_grid = self._accepted_grid
                self._set_status(self._turn_status(), "ok")
                self._auto_analyze()
                return

            if self.corners is None:
                found = geometry.find_board_corners(frame)
                if found is None:
                    self._set_status("Tahta bulunamadı. Kalibre edin veya otomatik bulun.", "no_board")
                    return
                self.corners = found
                self.settings.corners = found.tolist()
                self.settings.save()
                self._set_status("Tahta otomatik bulundu", "ok")

            size = self.settings.board_size
            try:
                warped = geometry.warp_board(frame, self.corners, size)
            except Exception as exc:
                self._set_status(f"Tahta hizalanamadı: {exc}", "error")
                return
            self.warped = warped

            try:
                rec = recognize.recognize_board(warped, self.recognizer)
            except Exception as exc:
                self._set_status(f"Tanıma hatası: {exc}", "error")
                self.recognize_error = str(exc)
                return
            self.last_recognition = rec
            grid = rec.labels

            if grid == self._stable_grid:
                self._stable_count += 1
            else:
                self._stable_grid = copy.deepcopy(grid)
                self._stable_count = 1

            if self._stable_count < self.settings.stability_frames:
                return
            if self._accepted_grid is not None and grid == self._accepted_grid:
                return

            inference = self.inferrer.infer(grid, self.settings.orientation)
            if inference.confident:
                self._push_history()
                self.inferrer.accept(inference)
                self.board = self.inferrer.board.copy(stack=False)
                self.move_log.extend(inference.san)
                self._accepted_grid = copy.deepcopy(grid)
                self._set_last_move(inference)
                self.analysis = None
                self._set_status(f"Hamle: {' '.join(inference.san)}", "ok")
                self._auto_analyze()
            else:
                mismatch = inference.mismatches if inference.mismatches >= 0 else "?"
                self._set_status(
                    f"Tanıma belirsiz (uyumsuzluk={mismatch}). Taşları kontrol edin veya FEN girin.",
                    "uncertain",
                )

    # ------------------------------------------------------------------ durum
    def _set_status(self, text: str, code: str = "ok") -> None:
        self._status = text
        self._status_code = code

    def _turn_status(self) -> str:
        if self.board.is_game_over():
            return "Oyun bitti"
        return "Sıra sende" if self.board.turn == self._user_turn_bool() else "Rakip oynuyor"

    def _user_turn_bool(self) -> bool:
        return self.board.turn == (chess.WHITE if self.settings.user_color == "white" else chess.BLACK)

    def set_editing(self, editing: bool) -> None:
        with self.lock:
            self._editing = bool(editing)
            if not editing:
                self._stable_grid = None
                self._stable_count = 0
                self._set_status("Canlı izleme açık", "ok")

    def _grid_from_board(self) -> list[list[str]]:
        return [
            [self.board.piece_at(chess.parse_square(geometry.square_name(r, c, self.settings.orientation))).symbol()
             if self.board.piece_at(chess.parse_square(geometry.square_name(r, c, self.settings.orientation))) else EMPTY
             for c in range(8)]
            for r in range(8)
        ]

    def _push_history(self) -> None:
        self.history.append((self.board.fen(), list(self.move_log)))
        if len(self.history) > 200:
            self.history = self.history[-200:]

    def _set_last_move(self, inference: Inference) -> None:
        if not inference.moves:
            self.last_move = None
            return
        first, last = inference.moves[0], inference.moves[-1]
        self.last_move = (chess.square_name(first.from_square), chess.square_name(last.to_square))

    def _sync_inferrer(self) -> None:
        self.inferrer.board = self.board.copy()
        self._accepted_grid = self._grid_from_board()
        self._stable_grid = None
        self._stable_count = 0

    # ------------------------------------------------------------------ konum
    def set_fen(self, fen: str) -> tuple[bool, str]:
        try:
            board = chess.Board(fen)
            if not board.is_valid():
                return False, "FEN geçersiz (şah sayısı, sıra vb.)"
        except ValueError as exc:
            return False, f"FEN okunamadı: {exc}"
        with self.lock:
            self._push_history()
            self.board = board
            self.move_log = []
            self._sync_inferrer()
            self.analysis = None
            self.last_move = None
            self._set_status(self._turn_status(), "ok")
            self._auto_analyze()
        return True, "Konum güncellendi"

    def reset(self) -> None:
        with self.lock:
            self._push_history()
            self.board = chess.Board()
            self.move_log = []
            self._sync_inferrer()
            self.analysis = None
            self.last_move = None
            self._set_status("Yeni oyun", "ok")
            self._auto_analyze()

    def undo(self) -> tuple[bool, str]:
        with self.lock:
            if not self.history:
                return False, "Geri alınacak hamle yok"
            fen, log = self.history.pop()
            self.board = chess.Board(fen)
            self.move_log = list(log)
            self._sync_inferrer()
            self.analysis = None
            self.last_move = None
            self._set_status("Hamle geri alındı", "ok")
            self._auto_analyze()
            return True, "Geri alındı"

    def apply_uci(self, uci: str) -> tuple[bool, str]:
        try:
            move = chess.Move.from_uci(uci.strip())
        except ValueError:
            return False, "Hamle biçimi geçersiz (ör. e2e4)"
        with self.lock:
            if move not in self.board.legal_moves:
                return False, "Bu hamle yasal değil"
            san = self.board.san(move)
            self._push_history()
            self.board.push(move)
            self.move_log.append(san)
            self._sync_inferrer()
            self.last_move = (chess.square_name(move.from_square), chess.square_name(move.to_square))
            self.analysis = None
            self._set_status(f"Hamle oynandı: {san}", "ok")
            self._auto_analyze()
        return True, "Hamle oynandı"

    def set_user_color(self, color: str) -> None:
        if color not in ("white", "black"):
            return
        with self.lock:
            self.settings.user_color = color
            self.settings.save()
            self.analysis = None
            self._set_status(self._turn_status(), "ok")
            self._auto_analyze()

    def set_orientation(self, orientation: str) -> None:
        if orientation not in ("white", "black"):
            return
        with self.lock:
            self.settings.orientation = orientation
            self.settings.save()
            self._accepted_grid = None
            self._stable_grid = None
            self._stable_count = 0
            self.analysis = None
            self._set_status("Tahta yönü değişti", "ok")

    def set_corners(self, corners) -> tuple[bool, str]:
        try:
            ordered = geometry.order_corners(corners)
        except ValueError as exc:
            return False, str(exc)
        with self.lock:
            self.corners = ordered
            self.settings.corners = ordered.tolist()
            self.settings.save()
            self.warped = None
            self.last_recognition = None
            self._accepted_grid = None
            self._stable_grid = None
            self._stable_count = 0
            self._set_status("Tahta kalibre edildi", "ok")
        return True, "Kalibrasyon kaydedildi"

    def auto_calibrate(self) -> tuple[bool, str]:
        with self.lock:
            frame = None if self.last_frame is None else self.last_frame.copy()
        if frame is None:
            return False, "Kare yok; önce kamerayı başlatın"
        found = geometry.find_board_corners(frame)
        if found is None:
            return False, "Tahta otomatik bulunamadı; elle 4 köşe tıklayın"
        return self.set_corners(found)

    # ------------------------------------------------------------------ şablon
    def collect_template(self, square: str, label: str) -> tuple[bool, str]:
        if label not in recognize.LABEL_TO_FOLDER:
            return False, "Geçersiz taş etiketi"
        with self.lock:
            if self.warped is None:
                return False, "Tahta görüntüsü yok; kamerayı ve kalibrasyonu kontrol edin"
            try:
                row, col = geometry.square_coords(square, self.settings.orientation)
            except ValueError:
                return False, "Geçersiz kare"
            cells = geometry.split_cells(self.warped)
            cell = cells[row][col]
            folder = TEMPLATES_DIR / recognize.label_to_folder(label)
            folder.mkdir(parents=True, exist_ok=True)
            import cv2

            path = folder / f"{int(time.time() * 1000)}_{square}.png"
            cv2.imwrite(str(path), cell)
            self.recognizer = recognize.load_recognizer(self.settings)
            counts = self.template_counts()
            self._set_status(f"{square} -> {label} şablonu kaydedildi", "ok")
            return True, f"Şablon kaydedildi. Toplam {sum(counts.values())} örnek."

    def template_counts(self) -> dict[str, int]:
        if isinstance(self.recognizer, recognize.TemplateBank):
            return self.recognizer.counts()
        counts: dict[str, int] = {}
        for label, folder_name in recognize.LABEL_TO_FOLDER.items():
            folder = TEMPLATES_DIR / folder_name
            counts[label] = len(list(folder.glob("*.png"))) if folder.exists() else 0
        return dict(sorted(counts.items()))

    # ------------------------------------------------------------------ analiz
    def _auto_analyze(self) -> None:
        if not self.settings.auto_advise:
            return
        if self.board.is_game_over():
            self._set_status("Oyun bitti", "game_over")
            return
        if not self._user_turn_bool():
            return
        self.request_analysis()

    def _dsa_analysis(self, board: chess.Board) -> Analysis | None:
        """Damıtılmış ağdan öneri. Ağ yoksa/başarısızsa ``None`` (alfa-beta yedeği)."""
        if self.dsa is None:
            return None
        basla = time.perf_counter()
        en_iyi, cp, adaylar = self.dsa.analyze(board, adet=3)
        if en_iyi is None:
            return None
        gecen = int((time.perf_counter() - basla) * 1000)
        alternatifler = [
            Alternative(uci=hamle.uci(), san=board.san(hamle), score_cp=cp)
            for hamle, _ in adaylar[1:]
            if hamle != en_iyi
        ]
        san = board.san(en_iyi)
        return Analysis(
            fen=board.fen(),
            best_uci=en_iyi.uci(),
            best_san=san,
            score_cp=cp,
            depth=0,
            nodes=0,
            time_ms=gecen,
            alternatives=alternatifler,
            explanation=(
                f"Damıtılmış ağ {san} öneriyor. Bu ağ Stockfish'in derin aramasını "
                f"öğrenci olarak taklit eder; karta gömülü hâli arama yapmadan, tek "
                f"ileri geçişte karar verir."
            ),
            engine="DSA (damıtılmış Stockfish)",
            turn="w" if board.turn == chess.WHITE else "b",
        )

    def request_analysis(self, force: bool = False) -> tuple[bool, str]:
        with self.lock:
            if self.board.is_game_over():
                return False, "Oyun bitti"
            fen = self.board.fen()
            if self._analysis_running:
                if self._analysis_fen != fen:
                    self._analysis_pending = True
                return False, "Analiz zaten çalışıyor"
            if not force and self.analysis is not None and self.analysis.fen == fen:
                return True, "Analiz hazır"
            self._analysis_running = True
            self._analysis_fen = fen
            self._set_status("Analiz ediliyor...", "analysis")
            board_copy = self.board.copy()
            time_ms = self.settings.engine_time_ms
            depth = self.settings.engine_depth

        def is_yap() -> None:
            try:
                sonuc = self._dsa_analysis(board_copy) if self.dsa is not None else None
                result = sonuc or self.engine.analyze(
                    board_copy, time_limit_ms=time_ms, max_depth=depth, multipv=3
                )
            except Exception as exc:  # arama hatası arayüzü kilitlemesin
                with self.lock:
                    self._analysis_running = False
                    self._set_status(f"Analiz hatası: {exc}", "error")
                return
            with self.lock:
                self.analysis = result
                self._analysis_running = False
                if result.game_over:
                    self._set_status(f"Oyun bitti: {result.game_over}", "game_over")
                elif self.board.fen() == result.fen:
                    self._set_status(f"Öneri: {result.best_san} ({result.score_text})", "ok")
                else:
                    self._set_status("Konum değişti; yeni öneri hazırlanıyor", "ok")
                if self._analysis_pending:
                    self._analysis_pending = False
                    self._auto_analyze()

        self._executor.submit(is_yap)
        return True, "Analiz başladı"

    def wait_analysis(self, timeout: float = 5.0) -> Analysis | None:
        bitis = time.perf_counter() + timeout
        while time.perf_counter() < bitis:
            with self.lock:
                if not self._analysis_running:
                    return self.analysis
            time.sleep(0.03)
        return None

    # ------------------------------------------------------------------ demo
    def demo_opponent_move(self) -> tuple[bool, str]:
        with self.lock:
            if self.board.is_game_over():
                return False, "Oyun bitti"
            if self._user_turn_bool():
                return False, "Sıra sende; önce kendi hamleni oyna"
            board_copy = self.board.copy()
        # Rakip için kısa bir arama; olmazsa rastgele yasal hamle
        try:
            result = self.engine.analyze(board_copy, time_limit_ms=350, max_depth=3, multipv=1, explain=False)
            move = chess.Move.from_uci(result.best_uci) if result.best_uci else None
        except Exception:
            move = None
        if move is None or move not in board_copy.legal_moves:
            import random

            move = random.choice(list(board_copy.legal_moves))
        ok, mesaj = self.apply_uci(move.uci())
        if ok:
            return True, f"Rakip oynadı: {move.uci()}"
        return False, mesaj

    def play_recommended(self) -> tuple[bool, str]:
        with self.lock:
            if self.analysis is None or not self.analysis.best_uci:
                return False, "Önce öneri alın"
            if self.analysis.fen != self.board.fen():
                return False, "Öneri eski; yeniden analiz edin"
            uci = self.analysis.best_uci
        return self.apply_uci(uci)

    # ------------------------------------------------------------------ görüntü
    def snapshot_jpeg(self) -> bytes | None:
        with self.lock:
            frame = None if self.last_frame is None else self.last_frame.copy()
        return None if frame is None else to_jpeg(frame)

    def warped_jpeg(self) -> bytes | None:
        with self.lock:
            warped = None if self.warped is None else self.warped.copy()
        return None if warped is None else to_jpeg(warped)

    def annotated_frame(self) -> np.ndarray | None:
        with self.lock:
            frame = None if self.last_frame is None else self.last_frame.copy()
            corners = None if self.corners is None else self.corners.copy()
            analysis = self.analysis
            last_move = self.last_move
            show = self.settings.show_overlay
        if frame is None:
            return None
        if not show or corners is None:
            return frame
        recommendation = None
        label = ""
        if analysis and analysis.best_uci and analysis.fen == self.board.fen():
            try:
                move = chess.Move.from_uci(analysis.best_uci)
                recommendation = (chess.square_name(move.from_square), chess.square_name(move.to_square))
                label = f"Oneri: {analysis.best_san} {analysis.score_text}"
            except ValueError:
                recommendation = None
        return draw_camera_overlay(
            frame,
            corners,
            self.board,
            self.settings.orientation,
            recommendation=recommendation,
            last_move=last_move,
            label=label,
        )

    # ------------------------------------------------------------------ JSON
    def state(self) -> dict[str, Any]:
        with self.lock:
            rec = self.last_recognition
            analysis = self.analysis
            data: dict[str, Any] = {
                "fen": self.board.fen(),
                "turn": "white" if self.board.turn == chess.WHITE else "black",
                "user_color": self.settings.user_color,
                "user_turn": self._user_turn_bool(),
                "status": self._status,
                "status_code": self._status_code,
                "orientation": self.settings.orientation,
                "source": self.settings.source,
                "source_label": self.source.describe(),
                "backend": type(self.recognizer).__name__,
                "advisor": "DSA (damıtılmış Stockfish)" if self.dsa is not None else "alfa-beta",
                "calibration_ready": self.corners is not None,
                "corners": None if self.corners is None else self.corners.tolist(),
                "last_move": list(self.last_move) if self.last_move else None,
                "history_len": len(self.history),
                "game_over": self.board.is_game_over(),
                "check": self.board.is_check(),
                "analysis_running": self._analysis_running,
                "template_counts": self.template_counts(),
                "move_log": list(self.move_log),
                "settings": {
                    "source": self.settings.source,
                    "camera_index": self.settings.camera_index,
                    "screen_monitor": self.settings.screen_monitor,
                    "image_path": self.settings.image_path,
                    "auto_advise": self.settings.auto_advise,
                    "show_overlay": self.settings.show_overlay,
                    "engine_time_ms": self.settings.engine_time_ms,
                    "engine_depth": self.settings.engine_depth,
                    "backend": self.settings.backend,
                    "stability_frames": self.settings.stability_frames,
                    "empty_coverage": self.settings.empty_coverage,
                    "unknown_distance": self.settings.unknown_distance,
                    "train_epochs": self.settings.train_epochs,
                    "train_samples_per_class": self.settings.train_samples_per_class,
                },
                "grid": self._grid_from_board(),
            }
            if rec is not None:
                data["recognition"] = {
                    "grid": rec.labels,
                    "confidence": round(rec.confidence, 3),
                    "unknown_count": rec.unknown_count,
                    "counts": rec.counts,
                }
            if analysis is not None:
                data["analysis"] = {
                    "fen": analysis.fen,
                    "best_uci": analysis.best_uci,
                    "best_san": analysis.best_san,
                    "score_cp": analysis.score_cp,
                    "score_text": analysis.score_text,
                    "mate_in": analysis.mate_in,
                    "pv_san": analysis.pv_san,
                    "depth": analysis.depth,
                    "nodes": analysis.nodes,
                    "time_ms": analysis.time_ms,
                    "explanation": analysis.explanation,
                    "engine": analysis.engine,
                    "game_over": analysis.game_over,
                    "alternatives": [dataclasses.asdict(a) for a in analysis.alternatives],
                }
            return data

    def close(self) -> None:
        try:
            self.source.close()
        except Exception:
            pass
        self._executor.shutdown(wait=False, cancel_futures=True)


class CoachWorker:
    """Arka planda kamerayı okuyup ``Coach.observe`` çağıran iş parçacığı."""

    def __init__(self, coach: Coach, fps: float = 6.0) -> None:
        self.coach = coach
        self.fps = max(1.0, float(fps))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest: np.ndarray | None = None
        self._lock = threading.Lock()

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="chesscoach-camera", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        self.coach.open_source()
        while not self._stop.is_set():
            try:
                frame = self.coach.capture()
                if frame is not None:
                    self.coach.observe(frame)
                    annotated = self.coach.annotated_frame()
                    with self._lock:
                        self._latest = annotated if annotated is not None else frame
            except Exception as exc:
                with self.coach.lock:
                    self.coach._set_status(f"Kamera döngüsü hatası: {exc}", "error")
            self._stop.wait(max(0.05, 1.0 / self.fps))

    def latest_jpeg(self) -> bytes | None:
        with self._lock:
            frame = None if self._latest is None else self._latest.copy()
        if frame is None:
            frame = self.coach.annotated_frame()
        return None if frame is None else to_jpeg(frame)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        self.coach.close()
