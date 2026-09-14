from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]


@dataclass(frozen=True)
class Settings:
    model_path: Path = ROOT / "models" / "ppe_hailo_model" / "ppe.hef"
    host: str = "0.0.0.0"
    port: int = 8000
    conf_threshold: float = 0.25
    target_fps: float = 12.0
    preview_width: int = 1280
    jpeg_quality: int = 80
    max_rtsp_sources: int = 4


SETTINGS = Settings()


def get_settings() -> Settings:
    return SETTINGS
