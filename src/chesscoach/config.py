"""Uygulama ayarları ve klasör yolları.

Ayar dosyası ``data/config.json`` içinde tutulur. Bu dosya makineye özeldir
(kamera indeksi, tahta köşeleri), bu yüzden git'e eklenmez.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any


def _project_root() -> Path:
    """Kaynak ağacından çalışırken proje kökünü bulur."""
    here = Path(__file__).resolve()
    # src/chesscoach/config.py -> proje kökü
    if here.parent.name == "chesscoach" and here.parent.parent.name == "src":
        return here.parents[2]
    # Kurulu paket: yine de kullanıcının çalışma klasörünü tercih et
    return Path.cwd()


PROJECT_ROOT = _project_root()
DATA_DIR = PROJECT_ROOT / "data"
CONFIG_PATH = DATA_DIR / "config.json"
TEMPLATES_DIR = DATA_DIR / "templates"
DEBUG_DIR = DATA_DIR / "debug"
MODEL_DIR = PROJECT_ROOT / "model"
TEST_SET_DIR = PROJECT_ROOT / "test-seti"
DOCS_DIR = PROJECT_ROOT / "docs"
WEB_DIR = Path(__file__).resolve().parent / "web"


@dataclass
class Settings:
    """Kamera, tahta ve motor ayarları."""

    # Girdi
    source: str = "camera"          # camera | screen | demo | image
    camera_index: int = 0
    screen_monitor: int = 1
    image_path: str = ""

    # Tahta
    corners: list[list[float]] | None = None
    orientation: str = "white"      # white | black
    board_size: int = 640

    # Oyun / koç
    user_color: str = "white"       # white | black
    auto_advise: bool = True
    show_overlay: bool = True
    fair_play_ack: bool = False

    # Tanıma
    backend: str = "auto"           # auto | template | cnn
    empty_coverage: float = 0.10
    unknown_distance: float = 0.42
    stability_frames: int = 2
    poll_ms: int = 180

    # Motor
    engine_time_ms: int = 900
    engine_depth: int = 4

    # Eğitim
    train_epochs: int = 8
    train_samples_per_class: int = 220

    def __post_init__(self) -> None:
        if self.source not in ("camera", "screen", "demo", "image"):
            self.source = "camera"
        if self.orientation not in ("white", "black"):
            self.orientation = "white"
        if self.user_color not in ("white", "black"):
            self.user_color = "white"
        if self.backend not in ("auto", "template", "cnn"):
            self.backend = "auto"
        if self.corners is not None:
            if len(self.corners) != 4 or any(len(p) != 2 for p in self.corners):
                self.corners = None
        self.empty_coverage = float(min(0.9, max(0.0, self.empty_coverage)))
        self.unknown_distance = float(min(2.0, max(0.0, self.unknown_distance)))
        self.stability_frames = max(1, int(self.stability_frames))
        self.poll_ms = max(30, int(self.poll_ms))
        self.board_size = max(320, int(self.board_size))
        self.engine_time_ms = max(50, int(self.engine_time_ms))
        self.engine_depth = max(1, min(8, int(self.engine_depth)))

    @property
    def ready(self) -> bool:
        return self.corners is not None and len(self.corners) == 4

    def save(self, path: Path | str = CONFIG_PATH) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path | str = CONFIG_PATH) -> "Settings":
        path = Path(path)
        if not path.exists():
            return cls()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return cls()
        allowed = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in raw.items() if k in allowed})

    def update(self, **values: Any) -> None:
        allowed = {f.name for f in fields(self)}
        for key, value in values.items():
            if key in allowed:
                setattr(self, key, value)
        self.__post_init__()


def ensure_dirs() -> None:
    for dizin in (DATA_DIR, TEMPLATES_DIR, DEBUG_DIR, MODEL_DIR):
        dizin.mkdir(parents=True, exist_ok=True)
    # Data klasörünün git'te kalması için küçük bir açıklama
    readme = DATA_DIR / "README.md"
    if not readme.exists():
        readme.write_text(
            "# data/\n\n"
            "Bu klasör yerel verileri tutar: `config.json` (kamera/tahta ayarları), "
            "`templates/` (toplanan taş görüntüleri) ve `debug/` (test kareleri).\n"
            "Bu dosyalar makineye özeldir ve git'e eklenmez.\n",
            encoding="utf-8",
        )
    (TEMPLATES_DIR / "README.md").write_text(
        "# Taş şablonları\n\n"
        "Her sınıf için bir alt klasör: `wP wN wB wR wQ wK bP bN bB bR bQ bK bos`.\n"
        "Şablonlar arayüzdeki **Taş topla** ekranından veya "
        "`python -m chesscoach collect` komutuyla toplanır.\n",
        encoding="utf-8",
    )


def env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "evet", "yes", "on")
