"""Yerel web arayüzü ve JSON API.

Masaüstünde ve T3 Gemstone O1 üzerinde aynı arayüz çalışır: kamera sunucu
tarafında okunur, tarayıcıya MJPEG olarak akıtılır; tahta, öneri ve ayarlar
JSON ile paylaşılır. Böylece kart üzerinde grafik kütüphanesi gerekmez.
"""

from __future__ import annotations

import json
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
from flask import Flask, Response, jsonify, request, send_from_directory

from . import recognize
from .coach import Coach, CoachWorker
from .config import DEBUG_DIR, MODEL_DIR, Settings, WEB_DIR, ensure_dirs
from .render import to_jpeg

_APP: Flask | None = None


class TrainingJob:
    def __init__(self) -> None:
        self.running = False
        self.log = ""
        self.result: dict[str, Any] | None = None
        self.error = ""
        self.started = 0.0
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def start(self, coach: Coach, epochs: int, samples: int) -> tuple[bool, str]:
        with self._lock:
            if self.running:
                return False, "Eğitim zaten çalışıyor"
            self.running = True
            self.log = "Hazırlanıyor...\n"
            self.result = None
            self.error = ""
            self.started = time.time()
        self._thread = threading.Thread(target=self._run, args=(coach, epochs, samples), daemon=True)
        self._thread.start()
        return True, "Eğitim başladı"

    def _run(self, coach: Coach, epochs: int, samples: int) -> None:
        try:
            from . import train as train_mod

            def log(msg: str) -> None:
                with self._lock:
                    self.log += msg.rstrip() + "\n"

            result = train_mod.train_model(
                model_dir=MODEL_DIR,
                epochs=epochs,
                samples_per_class=samples,
                log=log,
            )
            with self._lock:
                self.result = result
                self.log += "\nEğitim tamamlandı.\n"
            # Yeni modeli koça yükle
            with coach.lock:
                coach.recognizer = recognize.load_recognizer(coach.settings)
        except Exception as exc:
            with self._lock:
                self.error = f"{exc}"
                self.log += f"\nHATA: {exc}\n" + traceback.format_exc()
        finally:
            with self._lock:
                self.running = False

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "running": self.running,
                "log": self.log[-12000:],
                "result": self.result,
                "error": self.error,
                "started": self.started,
            }


def _placeholder_jpeg(text: str = "Kamera bekleniyor") -> bytes:
    import cv2

    img = np.full((360, 640, 3), 24, dtype=np.uint8)
    cv2.putText(img, text.encode("ascii", "replace").decode("ascii"), (24, 180),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2, cv2.LINE_AA)
    return to_jpeg(img)


def create_app(coach: Coach, worker: CoachWorker, training: TrainingJob | None = None) -> Flask:
    global _APP
    ensure_dirs()
    app = Flask(__name__, static_folder=str(WEB_DIR), static_url_path="/static")
    app.config["JSON_AS_ASCII"] = False
    training = training or TrainingJob()

    def ok(data: dict[str, Any] | None = None, **extra: Any):
        payload = {"ok": True}
        if data:
            payload.update(data)
        payload.update(extra)
        return jsonify(payload)

    def fail(message: str, status: int = 400):
        return jsonify({"ok": False, "error": message}), status

    @app.get("/")
    def index():
        return send_from_directory(WEB_DIR, "index.html")

    @app.get("/api/health")
    def health():
        return ok({"status": "ok", "time": time.time()})

    @app.get("/api/state")
    def state():
        try:
            return jsonify({"ok": True, **coach.state()})
        except Exception as exc:
            return fail(f"Durum okunamadı: {exc}", 500)

    @app.get("/stream.mjpg")
    def stream():
        def generate():
            boundary = b"--frame\r\n"
            while True:
                jpeg = worker.latest_jpeg()
                if jpeg is None:
                    jpeg = _placeholder_jpeg()
                yield boundary + b"Content-Type: image/jpeg\r\nContent-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n"
                time.sleep(0.08)

        return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.get("/api/snapshot")
    def snapshot():
        jpeg = coach.snapshot_jpeg()
        if jpeg is None:
            return fail("Henüz kamera karesi yok", 404)
        return Response(jpeg, mimetype="image/jpeg")

    @app.get("/api/warped")
    def warped():
        jpeg = coach.warped_jpeg()
        if jpeg is None:
            return fail("Tahta görüntüsü yok; kamerayı ve kalibrasyonu kontrol edin", 404)
        return Response(jpeg, mimetype="image/jpeg")

    @app.post("/api/recommend")
    def recommend():
        force = bool((request.get_json(silent=True) or {}).get("force", False))
        ok_, msg = coach.request_analysis(force=force)
        return ok({"message": msg}, started=ok_)

    @app.post("/api/position")
    def position():
        body = request.get_json(silent=True) or {}
        fen = str(body.get("fen", "")).strip()
        if not fen:
            return fail("FEN gerekli")
        ok_, msg = coach.set_fen(fen)
        return (ok({"message": msg}) if ok_ else fail(msg))

    @app.post("/api/move")
    def move():
        body = request.get_json(silent=True) or {}
        uci = str(body.get("uci", "")).strip()
        ok_, msg = coach.apply_uci(uci)
        return (ok({"message": msg}) if ok_ else fail(msg))

    @app.post("/api/reset")
    def reset():
        coach.reset()
        return ok({"message": "Yeni oyun"})

    @app.post("/api/undo")
    def undo():
        ok_, msg = coach.undo()
        return (ok({"message": msg}) if ok_ else fail(msg))

    @app.post("/api/calibrate")
    def calibrate():
        body = request.get_json(silent=True) or {}
        corners = body.get("corners")
        if not isinstance(corners, list) or len(corners) != 4:
            return fail("4 köşe gerekli")
        ok_, msg = coach.set_corners(corners)
        return (ok({"message": msg}) if ok_ else fail(msg))

    @app.post("/api/autocalibrate")
    def autocalibrate():
        ok_, msg = coach.auto_calibrate()
        return (ok({"message": msg}) if ok_ else fail(msg))

    @app.post("/api/orientation")
    def orientation():
        body = request.get_json(silent=True) or {}
        value = str(body.get("orientation", ""))
        if value not in ("white", "black"):
            return fail("orientation 'white' veya 'black' olmalı")
        coach.set_orientation(value)
        return ok({"message": "Yön güncellendi"})

    @app.post("/api/user_color")
    def user_color():
        body = request.get_json(silent=True) or {}
        value = str(body.get("user_color", ""))
        if value not in ("white", "black"):
            return fail("user_color 'white' veya 'black' olmalı")
        coach.set_user_color(value)
        return ok({"message": "Renk güncellendi"})

    @app.post("/api/editing")
    def editing():
        body = request.get_json(silent=True) or {}
        coach.set_editing(bool(body.get("editing", False)))
        return ok({"message": "Düzenleme modu güncellendi"})

    @app.post("/api/template")
    def template():
        body = request.get_json(silent=True) or {}
        square = str(body.get("square", "")).strip().lower()
        label = str(body.get("label", "")).strip()
        ok_, msg = coach.collect_template(square, label)
        return (ok({"message": msg, "counts": coach.template_counts()}) if ok_ else fail(msg))

    @app.get("/api/templates")
    def templates():
        return ok({"counts": coach.template_counts()})

    @app.post("/api/settings")
    def settings():
        body = request.get_json(silent=True) or {}
        allowed = {
            "source", "camera_index", "screen_monitor", "image_path", "orientation",
            "user_color", "backend", "auto_advise", "show_overlay", "stability_frames",
            "engine_time_ms", "engine_depth", "empty_coverage", "unknown_distance",
        }
        values = {k: v for k, v in body.items() if k in allowed}
        if not values:
            return fail("Güncellenecek ayar yok")
        source_changed = "source" in values and values["source"] != coach.settings.source
        backend_changed = "backend" in values and values["backend"] != coach.settings.backend
        coach.settings.update(**values)
        coach.settings.save()
        if "engine_time_ms" in values:
            coach.engine.time_limit_ms = coach.settings.engine_time_ms
        if "engine_depth" in values:
            coach.engine.max_depth = coach.settings.engine_depth
        if "orientation" in values:
            coach.set_orientation(coach.settings.orientation)
        if "user_color" in values:
            coach.set_user_color(coach.settings.user_color)
        if backend_changed:
            with coach.lock:
                coach.recognizer = recognize.load_recognizer(coach.settings)
        if source_changed:
            coach.open_source()
        return ok({"message": "Ayarlar kaydedildi", "settings": coach.state()["settings"]})

    @app.post("/api/source")
    def source():
        body = request.get_json(silent=True) or {}
        values = {k: body[k] for k in ("source", "camera_index", "screen_monitor", "image_path") if k in body}
        if not values:
            return fail("Kaynak ayarı gerekli")
        coach.settings.update(**values)
        coach.settings.save()
        coach.open_source()
        return ok({"message": f"Kaynak: {coach.source.describe()}"})

    @app.post("/api/demo/opponent")
    def demo_opponent():
        ok_, msg = coach.demo_opponent_move()
        return (ok({"message": msg}) if ok_ else fail(msg))

    @app.post("/api/demo/play")
    def demo_play():
        ok_, msg = coach.play_recommended()
        return (ok({"message": msg}) if ok_ else fail(msg))

    @app.post("/api/train")
    def train_start():
        body = request.get_json(silent=True) or {}
        epochs = int(body.get("epochs", coach.settings.train_epochs))
        samples = int(body.get("samples", coach.settings.train_samples_per_class))
        ok_, msg = training.start(coach, max(1, min(60, epochs)), max(20, min(2000, samples)))
        return (ok({"message": msg}) if ok_ else fail(msg))

    @app.get("/api/train/status")
    def train_status():
        return ok({"training": training.status()})

    @app.post("/api/evaluate")
    def evaluate():
        try:
            from . import evaluate as eval_mod
            result = eval_mod.evaluate_test_set()
            return ok({"result": result})
        except Exception as exc:
            return fail(f"Değerlendirme hatası: {exc}", 500)

    @app.errorhandler(404)
    def not_found(_):
        return fail("Bulunamadı", 404)

    @app.errorhandler(500)
    def server_error(exc):
        return fail(f"Sunucu hatası: {exc}", 500)

    _APP = app
    return app


def run_server(coach: Coach, worker: CoachWorker, host: str = "127.0.0.1", port: int = 8765, open_browser: bool = False) -> None:
    app = create_app(coach, worker)
    if open_browser:
        import webbrowser

        threading.Timer(0.8, lambda: webbrowser.open(f"http://{host}:{port}/")).start()
    app.run(host=host, port=port, threaded=True, debug=False, use_reloader=False)
