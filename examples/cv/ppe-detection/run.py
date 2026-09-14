#!/usr/bin/env python3
from __future__ import annotations

import argparse

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the Raspberry Pi Hailo PPE area detection demo.")
    parser.add_argument("--camera-id", type=int, default=-1, help="USB camera index; -1 disables it.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    from app import main as app_main

    app_main.camera_id = args.camera_id
    uvicorn.run(app_main.app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
