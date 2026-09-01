#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os

import uvicorn

from app.config import get_settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Start Raspberry Pi Hailo Traffic Analytics.")
    parser.add_argument(
        "--camera-id",
        type=int,
        default=-1,
        help="USB camera index; -1 disables USB camera input (default).",
    )
    parser.add_argument("--host", default=os.getenv("HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "8000")))
    args = parser.parse_args()

    # Camera selection remains a CLI option because it identifies hardware;
    # all application/runtime values use the fixed defaults in app/config.py.
    from app import main as app_main

    app_main.camera_id = args.camera_id
    settings = get_settings()
    uvicorn.run(app_main.app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
