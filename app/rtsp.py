from __future__ import annotations

from dataclasses import dataclass, field
from threading import Event, Lock, Thread, current_thread
from time import monotonic, sleep
from urllib.parse import urlsplit
from uuid import uuid4

import cv2


def validate_rtsp_source(source: str) -> str:
    source = source.strip()
    parsed = urlsplit(source)
    if parsed.scheme.lower() not in {"rtsp", "rtsps"} or not parsed.hostname:
        raise ValueError("Enter a valid RTSP URL beginning with rtsp:// or rtsps://.")
    return source


@dataclass
class _Capture:
    source: str
    stream_id: str
    stream: cv2.VideoCapture
    frame: object
    lock: Lock = field(default_factory=Lock)
    stopped: Event = field(default_factory=Event)
    reader: Thread | None = None
    failed: bool = False
    last_used: float = field(default_factory=monotonic)


class RtspCapturePool:
    def __init__(self, max_sources: int = 4) -> None:
        self._max_sources = max_sources
        self._captures: dict[str, _Capture] = {}
        self._capture_ids: dict[str, _Capture] = {}
        self._lock = Lock()

    def connect(self, source: str) -> str:
        source = validate_rtsp_source(source)
        for _attempt in range(2):
            capture = self._get_capture(source)
            try:
                self._encode_capture(capture, 80)
                return capture.stream_id
            except ValueError:
                self._discard(source, capture)
        raise ValueError("Could not read a frame from the RTSP source.")

    def read_jpeg_by_id(self, stream_id: str, quality: int = 80, max_side: int | None = None) -> bytes:
        capture = self._capture_by_id(stream_id)
        return self._encode_capture(capture, quality, max_side)

    def read_frame_by_id(self, stream_id: str):
        """Return the latest raw frame for inference without JPEG round-tripping."""
        capture = self._capture_by_id(stream_id)
        with capture.lock:
            if capture.failed or capture.frame is None:
                raise ValueError("Could not read a frame from the RTSP source.")
            capture.last_used = monotonic()
            return capture.frame.copy()

    def iter_mjpeg(self, stream_id: str, quality: int = 68, max_side: int = 1280, fps: float = 20.0):
        period = 1.0 / max(1.0, fps)
        while True:
            try:
                jpeg = self.read_jpeg_by_id(stream_id, quality, max_side)
            except ValueError:
                return
            yield b"--frame\r\nContent-Type: image/jpeg\r\n" + f"Content-Length: {len(jpeg)}\r\n\r\n".encode() + jpeg + b"\r\n"
            sleep(period)

    def close(self) -> None:
        with self._lock:
            captures = list(self._captures.values())
            self._captures.clear()
            self._capture_ids.clear()
        for capture in captures:
            self._stop_capture(capture)

    def _discard(self, source: str, capture: _Capture) -> None:
        with self._lock:
            if self._captures.get(source) is not capture:
                return
            self._captures.pop(source, None)
            self._capture_ids.pop(capture.stream_id, None)
        self._stop_capture(capture)

    def _capture_by_id(self, stream_id: str) -> _Capture:
        with self._lock:
            capture = self._capture_ids.get(stream_id)
        if capture is None:
            raise ValueError("RTSP session is no longer available. Connect again.")
        return capture

    def _get_capture(self, source: str) -> _Capture:
        with self._lock:
            existing = self._captures.get(source)
            if existing is not None:
                return existing
            if len(self._captures) >= self._max_sources:
                oldest_source = min(self._captures, key=lambda item: self._captures[item].last_used)
                old = self._captures.pop(oldest_source)
                self._capture_ids.pop(old.stream_id, None)
                self._stop_capture(old)
            stream = self._open(source)
            ok, frame = stream.read()
            if not ok or frame is None:
                stream.release()
                raise ValueError("Could not read a frame from the RTSP source.")
            capture = _Capture(source, uuid4().hex, stream, frame)
            capture.reader = Thread(target=self._read_frames, args=(capture,), daemon=True, name="rtsp-latest-frame")
            self._captures[source] = capture
            self._capture_ids[capture.stream_id] = capture
            capture.reader.start()
            return capture

    @staticmethod
    def _open(source: str) -> cv2.VideoCapture:
        parameters: list[int] = []
        for name in ("CAP_PROP_OPEN_TIMEOUT_MSEC", "CAP_PROP_READ_TIMEOUT_MSEC"):
            option = getattr(cv2, name, None)
            if option is not None:
                parameters.extend((option, 5000))
        try:
            stream = cv2.VideoCapture(source, cv2.CAP_FFMPEG, parameters)
        except (TypeError, cv2.error):
            stream = cv2.VideoCapture(source)
        stream.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not stream.isOpened():
            stream.release()
            raise ValueError("Could not connect to the RTSP source.")
        return stream

    @staticmethod
    def _read_frames(capture: _Capture) -> None:
        while not capture.stopped.is_set():
            ok, frame = capture.stream.read()
            with capture.lock:
                if not ok or frame is None:
                    capture.failed = True
                    return
                capture.frame = frame

    @staticmethod
    def _encode_capture(capture: _Capture, quality: int, max_side: int | None = None) -> bytes:
        with capture.lock:
            if capture.failed or capture.frame is None:
                raise ValueError("Could not read a frame from the RTSP source.")
            frame = capture.frame.copy()
            capture.last_used = monotonic()
        if max_side:
            height, width = frame.shape[:2]
            if max(height, width) > max_side:
                scale = max_side / max(height, width)
                frame = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_AREA)
        ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise ValueError("Could not encode the RTSP frame.")
        return buffer.tobytes()

    @staticmethod
    def _stop_capture(capture: _Capture) -> None:
        capture.stopped.set()
        capture.stream.release()
        if capture.reader and capture.reader is not current_thread():
            capture.reader.join(timeout=0.2)
