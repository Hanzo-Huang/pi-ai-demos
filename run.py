#!/usr/bin/env python3
from __future__ import annotations

import argparse

import uvicorn

from app.config import get_settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the Raspberry Pi Hailo traffic demo.")
    parser.add_argument(
        "--camera-id",
        type=int,
        default=-1,
        help="USB camera index; -1 disables USB camera input (default).",
    )
    args = parser.parse_args()

    # Camera selection remains a CLI option because it identifies hardware;
    # all application/runtime values use the fixed defaults in app/config.py.
    from app import main as app_main

    app_main.camera_id = args.camera_id
    settings = get_settings()
    uvicorn.run(app_main.app, host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
