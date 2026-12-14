"""Komut satırı arayüzü.

Örnekler::

    python -m chesscoach                 # kamerayla başlat, tarayıcıyı aç
    python -m chesscoach demo            # kamerasız demo
    python -m chesscoach selftest        # hızlı iç kontroller
    python -m chesscoach train           # CNN modelini eğit
    python -m chesscoach evaluate        # test setini ölç
    python -m chesscoach collect         # terminalden taş şablonu topla
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def _bootstrap() -> None:
    """Kaynak ağacından ``python -m chesscoach`` çalıştırıldığında yolu düzelt."""
    if __package__ in (None, ""):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _settings_from_args(args) -> "object":
    from .config import Settings

    settings = Settings.load()
    if getattr(args, "source", None):
        settings.source = args.source
    if getattr(args, "camera", None) is not None:
        settings.camera_index = args.camera
    if getattr(args, "monitor", None) is not None:
        settings.screen_monitor = args.monitor
    if getattr(args, "image", None):
        settings.image_path = args.image
        if not getattr(args, "source", None):
            settings.source = "image"
    if getattr(args, "orientation", None):
        settings.orientation = args.orientation
    if getattr(args, "user_color", None):
        settings.user_color = args.user_color
    if getattr(args, "engine_time", None):
        settings.engine_time_ms = args.engine_time
    if getattr(args, "engine_depth", None):
        settings.engine_depth = args.engine_depth
    settings.save()
    return settings


# --------------------------------------------------------------------------- run
def cmd_run(args) -> int:
    from .coach import Coach, CoachWorker
    from .server import run_server

    settings = _settings_from_args(args)
    if args.fen:
        import chess

        try:
            chess.Board(args.fen)
        except ValueError as exc:
            print(f"FEN geçersiz: {exc}")
            return 2

    coach = Coach(settings)
    if args.fen:
        ok, msg = coach.set_fen(args.fen)
        if not ok:
            print(msg)
            return 2
    worker = CoachWorker(coach, fps=args.fps)
    worker.start()
    adres = f"http://{args.host}:{args.port}/"
    print(f"Satranç Koçu çalışıyor: {adres}")
    print(f"Kaynak: {settings.source} · motor: {settings.engine_time_ms} ms / derinlik {settings.engine_depth}")
    print("Kapatmak için Ctrl+C.")
    try:
        run_server(coach, worker, host=args.host, port=args.port, open_browser=args.open)
    except KeyboardInterrupt:
        print("\nKapatılıyor…")
    finally:
        worker.stop()
    return 0


# --------------------------------------------------------------------------- collect
def _pick_corners(frame, message: str = "Tahtanın 4 köşesine tıklayın"):
    """OpenCV penceresinde 4 köşe tıklatır."""
    import cv2

    points: list[tuple[int, int]] = []
    pencere = "Kose secimi"
    cv2.namedWindow(pencere, cv2.WINDOW_NORMAL)

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))

    cv2.setMouseCallback(pencere, on_mouse)
    while True:
        goruntu = frame.copy()
        cv2.putText(goruntu, message, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 120), 2, cv2.LINE_AA)
        cv2.putText(
            goruntu,
            f"{len(points)}/4 - ENTER: kaydet, R: sifirla, Q: iptal",
            (16, 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (230, 230, 230),
            1,
            cv2.LINE_AA,
        )
        for i, (x, y) in enumerate(points, start=1):
            cv2.circle(goruntu, (x, y), 7, (0, 220, 120), -1, cv2.LINE_AA)
            cv2.putText(goruntu, str(i), (x + 9, y - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 120), 2)
        cv2.imshow(pencere, goruntu)
        tus = cv2.waitKey(20) & 0xFF
        if tus in (13, 10) and len(points) == 4:
            break
        if tus in (ord("r"), ord("R")):
            points.clear()
        if tus in (ord("q"), ord("Q"), 27):
            cv2.destroyWindow(pencere)
            return None
    cv2.destroyWindow(pencere)
    return points


def cmd_collect(args) -> int:
    import cv2
    import numpy as np

    from . import geometry
    from .coach import Coach

    settings = _settings_from_args(args)
    coach = Coach(settings)
    try:
        coach.open_source()
    except Exception as exc:
        print(f"Kaynak açılamadı: {exc}")
        return 2

    frame = coach.capture()
    for _ in range(10):
        if frame is not None:
            break
        time.sleep(0.1)
        frame = coach.capture()
    if frame is None:
        print("Kare alınamadı.")
        return 2

    corners = coach.corners
    if corners is None:
        bulunan = geometry.find_board_corners(frame)
        if bulunan is not None:
            print("Tahta otomatik bulundu.")
            corners = bulunan
        else:
            print("Tahta otomatik bulunamadı; 4 köşeye tıklayın.")
            points = _pick_corners(frame)
            if points is None:
                return 1
            corners = geometry.order_corners(points)
        ok, msg = coach.set_corners(corners)
        if not ok:
            print(msg)
            return 2

    # Tek seferlik mod: --square ve --label verilmişse doğrudan kaydet.
    if args.square and args.label:
        warped = geometry.warp_board(frame, corners, settings.board_size)
        cells = geometry.split_cells(warped)
        try:
            row, col = geometry.square_coords(args.square.lower(), settings.orientation)
        except ValueError as exc:
            print(str(exc))
            return 2
        import cv2 as _cv2

        hedef = Path(args.cikti) if args.cikti else None
        if hedef is not None:
            hedef.parent.mkdir(parents=True, exist_ok=True)
            _cv2.imwrite(str(hedef), cells[row][col])
            print(f"Yazıldı: {hedef}")
        else:
            ok, msg = coach.collect_template(args.square, args.label)
            print(msg)
            return 0 if ok else 1
        return 0

    secili = {"square": None, "color": "white", "piece": "P"}
    parcalar = {ord("p"): "P", ord("n"): "N", ord("b"): "B", ord("r"): "R", ord("q"): "Q", ord("k"): "K"}
    pencere = "Sablon toplama"

    def on_mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        size = settings.board_size
        col = min(7, max(0, int(x * 8 / size)))
        row = min(7, max(0, int(y * 8 / size)))
        secili["square"] = geometry.square_name(row, col, settings.orientation)

    cv2.namedWindow(pencere, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(pencere, on_mouse)

    print("Pencere: kareye tıkla · w/b renk · p n b r q k taş · x boş · SPACE kaydet · q çık")
    while True:
        frame = coach.capture()
        if frame is None:
            time.sleep(0.05)
            continue
        warped = geometry.warp_board(frame, corners, settings.board_size)
        goster = warped.copy()
        step = settings.board_size // 8
        for i in range(1, 8):
            cv2.line(goster, (i * step, 0), (i * step, settings.board_size), (60, 60, 60), 1)
            cv2.line(goster, (0, i * step), (settings.board_size, i * step), (60, 60, 60), 1)
        if secili["square"]:
            row, col = geometry.square_coords(secili["square"], settings.orientation)
            x0, y0 = col * step, row * step
            overlay = goster.copy()
            cv2.rectangle(overlay, (x0, y0), (x0 + step, y0 + step), (0, 220, 120), -1)
            cv2.addWeighted(overlay, 0.3, goster, 0.7, 0, goster)
        etiket = f"{'Beyaz' if secili['color'] == 'white' else 'Siyah'} {secili['piece']}"
        if secili["piece"] == ".":
            etiket = "Bos kare"
        cv2.putText(goster, f"Kare: {secili['square'] or '-'}  Tas: {etiket}",
                    (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.imshow(pencere, goster)
        tus = cv2.waitKey(30) & 0xFF
        if tus in (ord("q"), ord("Q"), 27):
            break
        if tus in (ord("w"), ord("W")):
            secili["color"] = "white"
        elif tus in (ord("b"), ord("B")):
            secili["color"] = "black"
        elif tus in (ord("x"), ord("X")):
            secili["piece"] = "."
        elif tus in parcalar:
            secili["piece"] = parcalar[tus]
        elif tus == 32:  # SPACE
            if not secili["square"]:
                print("Önce bir kare seç.")
                continue
            label = secili["piece"]
            if label != "." and secili["color"] == "black":
                label = label.lower()
            ok, msg = coach.collect_template(secili["square"], label)
            print(msg)
            if not ok:
                continue
            counts = coach.template_counts()
            toplam = sum(counts.values())
            print(f"Toplam şablon: {toplam}")

    cv2.destroyAllWindows()
    return 0


# --------------------------------------------------------------------------- train / evaluate
def cmd_train(args) -> int:
    from .train import train_model

    sonuc = train_model(
        epochs=args.epochs,
        samples_per_class=args.samples,
        log=lambda msg: print(msg, flush=True),
    )
    print(json.dumps(sonuc, ensure_ascii=False, indent=2))
    return 0


def cmd_evaluate(args) -> int:
    from .config import TEST_SET_DIR
    from .evaluate import evaluate_and_write

    test_dir = Path(args.test_dir) if args.test_dir else TEST_SET_DIR
    payload = evaluate_and_write(
        test_dir=test_dir,
        output_dir=args.output or test_dir,
        backend=args.backend,
        log=lambda msg: print(msg, flush=True),
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def cmd_make_test_set(args) -> int:
    from . import dataset
    from .config import TEST_SET_DIR

    hedef = Path(args.dir) if args.dir else TEST_SET_DIR
    counts = dataset.generate_classification_dataset(
        hedef, per_class=args.per_class, seed=args.seed, variant="test"
    )
    print(f"Test seti yazıldı: {hedef}")
    print(json.dumps(counts, ensure_ascii=False, indent=2))
    return 0


# --------------------------------------------------------------------------- selftest
def cmd_selftest(args) -> int:
    import numpy as np

    from . import dataset, geometry, recognize, render, tracker
    from .config import Settings

    sonuclar: list[tuple[str, bool, str]] = []

    def kontrol(ad: str):
        def sarmalayici(fonk):
            try:
                detay = fonk() or ""
                sonuclar.append((ad, True, str(detay)))
            except Exception as exc:
                sonuclar.append((ad, False, f"{type(exc).__name__}: {exc}"))
            return fonk

        return sarmalayici

    @kontrol("Geometri: kare adları ve köşe sırası")
    def _():
        for orientation in ("white", "black"):
            for row in range(8):
                for col in range(8):
                    ad = geometry.square_name(row, col, orientation)
                    assert geometry.square_coords(ad, orientation) == (row, col)
        kareler = [[0, 0], [10, 0], [10, 10], [0, 10]]
        sira = geometry.order_corners([kareler[2], kareler[0], kareler[3], kareler[1]])
        assert [tuple(p) for p in sira] == [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
        return "64 kare × 2 yön doğrulandı"

    @kontrol("Motor: başlangıç konumu")
    def _():
        import chess
        from .engine import Engine

        motor = Engine(time_limit_ms=300, max_depth=3)
        sonuc = motor.analyze(chess.Board(), time_limit_ms=300, max_depth=3, multipv=3)
        assert sonuc.best_uci and chess.Move.from_uci(sonuc.best_uci) in chess.Board().legal_moves
        assert sonuc.depth >= 1 and sonuc.explanation and sonuc.alternatives
        return f"{sonuc.best_san} · derinlik {sonuc.depth} · {sonuc.nodes} düğüm"

    @kontrol("Motor: bir hamlede mat")
    def _():
        import chess
        from .engine import Engine

        tahta = chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
        sonuc = Engine(time_limit_ms=800, max_depth=3).analyze(tahta, time_limit_ms=800, max_depth=3)
        assert sonuc.best_san.replace("+", "").replace("#", "") == "Ra8", sonuc.best_san
        assert sonuc.mate_in == 1, sonuc.mate_in
        return f"{sonuc.best_san} · mat {sonuc.mate_in}"

    @kontrol("Hamle çıkarımı: e2e4")
    def _():
        import chess

        tahta = chess.Board()
        tahta.push_uci("e2e4")
        grid = tracker.board_to_grid(tahta, "white")
        sonuc = tracker.MoveInferrer(board=chess.Board()).infer(grid, "white")
        assert sonuc.confident and sonuc.uci == ["e2e4"], sonuc
        return "e2e4 güvenilir çıkarıldı"

    @kontrol("Çizim: 2B tahta PNG")
    def _():
        import chess

        goruntu = render.render_board(chess.Board(), size=320, arrow=("e2", "e4"))
        assert goruntu.shape == (320, 320, 3) and goruntu.dtype == np.uint8
        png = render.render_board_png(chess.Board(), size=320)
        assert png[:4] == b"\x89PNG"
        return f"{len(png)} bayt PNG"

    @kontrol("Tanıma: şablon bankası")
    def _():
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            for i in range(3):
                import cv2

                for label, klasor in (("P", "wP"), ("n", "bN"), (".", "bos")):
                    dizin = Path(tmp) / klasor
                    dizin.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(dizin / f"o{i}.png"), dataset.make_cell(label, 64, seed=i * 31 + 7))
            bank = recognize.TemplateBank(root=Path(tmp), empty_coverage=0.08, unknown_distance=0.5)
            for label, klasor in (("P", "wP"), ("n", "bN")):
                test = dataset.make_cell(label, 64, seed=9001)
                etiket, mesafe = bank.classify(test)
                assert etiket == label, f"{label} -> {etiket}"
        return "wP / bN doğru sınıflandırıldı"

    @kontrol("Tanıma: NumPy CNN modeli")
    def _():
        from .config import MODEL_DIR

        npz = MODEL_DIR / "chess_cnn.npz"
        if not npz.exists():
            return "model yok (atlandı; `python -m chesscoach train` ile üretin)"
        bank = recognize.NumpyCNNBank(npz, MODEL_DIR / "model.json")
        ornek = dataset.make_cell("Q", 64, seed=5)
        etiket, mesafe = bank.classify(ornek)
        assert etiket in recognize.PIECE_LABELS + [recognize.EMPTY], etiket
        return f"örnek -> {etiket} (mesafe {mesafe:.1f})"

    @kontrol("Koç: demo akışı ve öneri")
    def _():
        from .coach import Coach

        settings = Settings()
        settings.source = "demo"
        settings.auto_advise = False
        settings.engine_time_ms = 400
        settings.engine_depth = 3
        coach = Coach(settings)
        try:
            frame = coach.capture()
            assert frame is not None and frame.shape[0] > 0
            coach.observe(frame)
            ok, msg = coach.request_analysis()
            assert ok, msg
            sonuc = coach.wait_analysis(timeout=6.0)
            assert sonuc is not None and sonuc.best_uci
            durum = coach.state()
            assert durum["grid"] and durum["move_log"] == []
            return f"{sonuc.best_san} ({sonuc.score_text})"
        finally:
            coach.close()

    @kontrol("DSA: ONNX ağı ve yasal hamle")
    def _():
        import time

        import chess

        from .config import MODEL_DIR
        from .dsa import load_dsa

        motor = load_dsa(MODEL_DIR)
        if motor is None:
            return "model yok (atlandı; `training/` hattıyla üretin)"
        tahta = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4")
        basla = time.perf_counter()
        hamle, cp, adaylar = motor.analyze(tahta, adet=3)
        gecen = (time.perf_counter() - basla) * 1000.0
        assert hamle is not None and hamle in tahta.legal_moves
        assert adaylar and len(adaylar) <= 3
        return f"{tahta.san(hamle)} · {cp:+d} cp · {gecen:.1f} ms · {motor.provider}"

    @kontrol("Değerlendirme: test seti biçimi")
    def _():
        from .config import TEST_SET_DIR
        from .evaluate import load_test_set

        if not (TEST_SET_DIR / "siniflar.txt").exists():
            return "test-seti yok (atlandı; `make-test-set` ile üretin)"
        classes, samples = load_test_set(TEST_SET_DIR)
        assert classes and samples
        return f"{len(classes)} sınıf · {len(samples)} örnek"

    print("\nSatranç Koçu · iç kontroller")
    print("-" * 62)
    basarisiz = 0
    for ad, ok, detay in sonuclar:
        isaret = "TAMAM" if ok else "HATA "
        if not ok:
            basarisiz += 1
        print(f"[{isaret}] {ad}")
        if detay:
            print(f"         {detay}")
    print("-" * 62)
    print(f"{len(sonuclar) - basarisiz}/{len(sonuclar)} kontrol geçti")
    return 0 if basarisiz == 0 else 1


# --------------------------------------------------------------------------- benchmark
def cmd_benchmark(args) -> int:
    import chess
    import numpy as np

    from . import dataset, recognize
    from .config import MODEL_DIR
    from .engine import Engine

    print("Motor ölçümü (başlangıç konumu)")
    motor = Engine(time_limit_ms=args.time, max_depth=args.depth)
    sonuc = motor.analyze(chess.Board(), time_limit_ms=args.time, max_depth=args.depth)
    nps = sonuc.nodes / max(0.001, sonuc.time_ms / 1000.0)
    print(
        f"  {sonuc.best_san} · derinlik {sonuc.depth} · {sonuc.nodes} düğüm · "
        f"{sonuc.time_ms} ms · {nps:,.0f} düğüm/s"
    )

    print("Tanıma ölçümü (64 kare)")
    tanıyıcı = recognize.load_recognizer(
        type("S", (), {"backend": "auto", "empty_coverage": 0.1, "unknown_distance": 0.42})()
    )
    hücreler = [dataset.make_cell(recognize.PIECE_LABELS[i % 12], 64, seed=i) for i in range(64)]
    # Isınma
    tanıyıcı.classify_batch(hücreler)
    sureler = []
    for _ in range(args.repeat):
        bas = time.perf_counter()
        tanıyıcı.classify_batch(hücreler)
        sureler.append((time.perf_counter() - bas) * 1000.0)
    print(
        f"  {type(tanıyıcı).__name__} · ortalama {np.mean(sureler):.1f} ms "
        f"(en iyi {min(sureler):.1f} ms) · {1000.0 / max(0.001, np.mean(sureler)):.1f} kare/s"
    )
    print(f"  model: {(MODEL_DIR / 'chess_cnn.onnx').exists() and 'ONNX' or ((MODEL_DIR / 'chess_cnn.npz').exists() and 'NumPy' or 'yok')}")
    return 0


# --------------------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chesscoach",
        description="Satranç Koçu — kameradan tahtayı okuyup hamle öneren uçta yapay zekâ uygulaması",
    )
    sub = parser.add_subparsers(dest="command")

    def ortak(p: argparse.ArgumentParser) -> None:
        p.add_argument("--source", choices=["camera", "screen", "demo", "image"], help="görüntü kaynağı")
        p.add_argument("--camera", type=int, help="kamera indeksi")
        p.add_argument("--monitor", type=int, help="ekran numarası")
        p.add_argument("--image", help="sabit görüntü yolu")
        p.add_argument("--orientation", choices=["white", "black"], help="tahta yönü")
        p.add_argument("--user-color", dest="user_color", choices=["white", "black"], help="kullanıcının rengi")
        p.add_argument("--engine-time", dest="engine_time", type=int, help="motor süresi (ms)")
        p.add_argument("--engine-depth", dest="engine_depth", type=int, help="motor derinliği")

    run = sub.add_parser("run", help="web arayüzünü başlat")
    ortak(run)
    run.add_argument("--host", default="127.0.0.1", help="dinlenecek adres (varsayılan 127.0.0.1)")
    run.add_argument("--port", type=int, default=8765, help="port (varsayılan 8765)")
    run.add_argument("--fps", type=float, default=6.0, help="kamera döngüsü")
    run.add_argument("--fen", help="başlangıç FEN'i")
    run.add_argument("--open", action="store_true", default=True, help="tarayıcıyı aç")
    run.add_argument("--no-open", action="store_false", dest="open", help="tarayıcıyı açma")

    demo = sub.add_parser("demo", help="kamerasız demo başlat")
    demo.add_argument("--host", default="127.0.0.1")
    demo.add_argument("--port", type=int, default=8765)
    demo.add_argument("--fps", type=float, default=6.0)
    demo.add_argument("--fen", help="başlangıç FEN'i")
    demo.add_argument("--open", action="store_true", default=True)
    demo.add_argument("--no-open", action="store_false", dest="open")

    collect = sub.add_parser("collect", help="terminalden taş şablonu topla")
    ortak(collect)
    collect.add_argument("--square", help="tek seferlik mod: kare (ör. e4)")
    collect.add_argument("--label", help="tek seferlik mod: taş etiketi (P, n, .)")
    collect.add_argument("--cikti", help="tek seferlik mod: görüntüyü bu dosyaya yaz")

    train = sub.add_parser("train", help="CNN modelini eğit")
    train.add_argument("--epochs", type=int, default=8)
    train.add_argument("--samples", type=int, default=160, help="sınıf başına eğitim örneği")

    evaluate = sub.add_parser("evaluate", help="test setini değerlendir")
    evaluate.add_argument("--test-dir", default=None, help="test seti klasörü")
    evaluate.add_argument("--output", default=None, help="sonuc.json klasörü")
    evaluate.add_argument("--backend", choices=["auto", "template", "cnn"], default="auto")

    test_set = sub.add_parser("make-test-set", help="sentetik test seti üret")
    test_set.add_argument("--per-class", dest="per_class", type=int, default=40)
    test_set.add_argument("--seed", type=int, default=2026)
    test_set.add_argument("--dir", default=None)

    bench = sub.add_parser("benchmark", help="motor ve tanıma hızını ölç")
    bench.add_argument("--time", type=int, default=700)
    bench.add_argument("--depth", type=int, default=4)
    bench.add_argument("--repeat", type=int, default=5)

    sub.add_parser("selftest", help="hızlı iç kontroller")
    sub.add_parser("version", help="sürümü yazdır")

    return parser


def main(argv: list[str] | None = None) -> int:
    _bootstrap()
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0].startswith("-"):
        argv = ["run"] + argv
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        return cmd_run(args)
    if args.command == "demo":
        args.source = "demo"
        args.orientation = None
        args.user_color = None
        args.engine_time = None
        args.engine_depth = None
        args.camera = None
        args.monitor = None
        args.image = None
        return cmd_run(args)
    if args.command == "collect":
        return cmd_collect(args)
    if args.command == "train":
        return cmd_train(args)
    if args.command == "evaluate":
        return cmd_evaluate(args)
    if args.command == "make-test-set":
        return cmd_make_test_set(args)
    if args.command == "benchmark":
        return cmd_benchmark(args)
    if args.command == "selftest":
        return cmd_selftest(args)
    if args.command == "version":
        from . import __version__

        print(f"chesscoach {__version__}")
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
