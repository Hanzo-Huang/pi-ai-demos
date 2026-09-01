from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]


@dataclass(frozen=True)
class Settings:
    model_path: Path = ROOT / "models" / "yolov11n.hef"
    host: str = "0.0.0.0"
    port: int = 8000
    conf_threshold: float = 0.25
    # Twenty frames per second keeps the live overlay responsive while leaving
    # enough CPU headroom for JPEG work and the Python request path.
    target_fps: float = 20.0
    preview_width: int = 1280
    preview_height: int = 720
    jpeg_quality: int = 80
    max_rtsp_sources: int = 4


SETTINGS = Settings()


def get_settings() -> Settings:
    return SETTINGS
