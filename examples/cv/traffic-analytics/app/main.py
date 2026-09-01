from __future__ import annotations

import json
import threading
import time
import uuid
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.config import get_settings
from app.hailo_detector import DetectorError, HailoTrafficDetector
from app.rtsp import RtspCapturePool
from app.traffic_analyzer import TrafficAnalyzer, parse_geometry


settings = get_settings()
app_dir = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(app_dir / "templates"))
app = FastAPI(title="Raspberry Pi Hailo Traffic Analytics")
app.mount("/static", StaticFiles(directory=str(app_dir / "static")), name="static")

rtsp_pool = RtspCapturePool(settings.max_rtsp_sources)
analyzers: dict[str, TrafficAnalyzer] = {}
analyzer_last_used: dict[str, float] = {}
analyzers_lock = threading.Lock()
inference_lock = threading.Lock()
camera_lock = threading.Lock()
camera_init_lock = threading.Lock()
camera_capture: cv2.VideoCapture | None = None
camera_frame: np.ndarray | None = None
camera_last_frame_at = 0.0
camera_thread: threading.Thread | None = None
camera_stop = threading.Event()
camera_id = -1


@lru_cache(maxsize=1)
def get_detector() -> HailoTrafficDetector:
    return HailoTrafficDetector(settings.model_path, settings.conf_threshold)


def get_analyzer(session_id: str) -> TrafficAnalyzer:
    safe_id = session_id.strip()[:120] or uuid.uuid4().hex
    with analyzers_lock:
        analyzer_last_used[safe_id] = time.monotonic()
        analyzer = analyzers.setdefault(safe_id, TrafficAnalyzer())
        if len(analyzers) > 64:
            oldest = min((key for key in analyzers if key != safe_id), key=analyzer_last_used.get, default=None)
            if oldest is not None:
                analyzers.pop(oldest, None)
                analyzer_last_used.pop(oldest, None)
        return analyzer


def _read_camera() -> None:
    global camera_frame, camera_last_frame_at
    while not camera_stop.is_set() and camera_capture is not None:
        ok, frame = camera_capture.read()
        with camera_lock:
            if ok and frame is not None:
                camera_frame = frame
                camera_last_frame_at = time.monotonic()
        if not ok:
            time.sleep(0.05)


def _ensure_camera() -> None:
    global camera_capture, camera_frame, camera_last_frame_at, camera_thread
    if camera_id < 0:
        raise ValueError("USB camera is disabled. Restart with --camera-id 0.")
    with camera_init_lock:
        if camera_capture is not None:
            return
        capture = cv2.VideoCapture(camera_id)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not capture.isOpened():
            capture.release()
            raise ValueError(f"Could not open USB camera {camera_id}.")
        ok, first_frame = capture.read()
        if not ok or first_frame is None:
            capture.release()
            raise ValueError(f"USB camera {camera_id} did not produce a frame.")
        camera_capture = capture
        with camera_lock:
            camera_frame = first_frame
            camera_last_frame_at = time.monotonic()
        camera_thread = threading.Thread(target=_read_camera, daemon=True, name="usb-camera-latest-frame")
        camera_thread.start()


@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"model_path": settings.model_path, "conf": settings.conf_threshold, "target_fps": settings.target_fps},
    )


@app.get("/api/health")
def health() -> dict[str, object]:
    try:
        import hailo_platform  # noqa: F401
        hailo_import = True
    except ImportError:
        hailo_import = False
    return {
        "status": "ok",
        "model_path": str(settings.model_path),
        "model_exists": settings.model_path.exists(),
        "hailo_platform_importable": hailo_import,
        "input_size": [640, 640],
    }


@app.post("/api/reset")
def reset(session_id: str = Form(...)) -> dict[str, str]:
    get_analyzer(session_id).reset()
    return {"status": "ok"}


@app.post("/api/rtsp-connect")
def rtsp_connect(source: str = Form(...)) -> dict[str, str]:
    try:
        stream_id = rtsp_pool.connect(source)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"stream_id": stream_id}


@app.get("/api/rtsp-frame/{stream_id}")
def rtsp_frame(stream_id: str) -> Response:
    try:
        jpeg = rtsp_pool.read_jpeg_by_id(stream_id, settings.jpeg_quality, max(settings.preview_width, 640))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/rtsp-stream/{stream_id}")
def rtsp_stream(stream_id: str) -> StreamingResponse:
    try:
        rtsp_pool.read_jpeg_by_id(stream_id, settings.jpeg_quality, settings.preview_width or None)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return StreamingResponse(
        rtsp_pool.iter_mjpeg(
            stream_id,
            settings.jpeg_quality,
            settings.preview_width or 1280,
            settings.target_fps,
        ),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/camera-frame")
def camera_frame_response() -> Response:
    try:
        frame = _latest_camera_frame()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, settings.jpeg_quality])
    if not ok:
        raise HTTPException(status_code=500, detail="Could not encode the USB camera frame.")
    return Response(buffer.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/camera-stream")
def camera_stream() -> StreamingResponse:
    try:
        _ensure_camera()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return StreamingResponse(_iter_camera_mjpeg(), media_type="multipart/x-mixed-replace; boundary=frame")


def _iter_camera_mjpeg():
    period = 1.0 / max(1.0, settings.target_fps)
    while True:
        started = time.monotonic()
        try:
            frame = _latest_camera_frame()
        except ValueError:
            return
        height, width = frame.shape[:2]
        if max(height, width) > settings.preview_width:
            scale = settings.preview_width / max(height, width)
            frame = cv2.resize(
                frame,
                (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
        ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, settings.jpeg_quality])
        if not ok:
            return
        yield b"--frame\r\nContent-Type: image/jpeg\r\n" + f"Content-Length: {len(buffer)}\r\n\r\n".encode() + buffer.tobytes() + b"\r\n"
        delay = period - (time.monotonic() - started)
        if delay > 0:
            time.sleep(delay)


def _latest_camera_frame() -> np.ndarray:
    _ensure_camera()
    with camera_lock:
        frame = None if camera_frame is None else camera_frame.copy()
        frame_age = time.monotonic() - camera_last_frame_at
    if frame is None or frame_age > 3.0:
        raise ValueError("USB camera has not produced a recent frame.")
    return frame


def _parse_analysis_options(features: str, areas: str, line: str):
    feature_payload = json.loads(features)
    if not isinstance(feature_payload, list):
        raise ValueError("Features must be a JSON list.")
    enabled = {name for name in feature_payload if name in {"area", "track", "line"}}
    if not enabled:
        raise ValueError("Enable at least one traffic feature.")
    count_areas, line_points = parse_geometry(areas, line)
    if "area" in enabled and not count_areas:
        raise ValueError("Save at least one traffic count area.")
    if "line" in enabled and len(line_points) != 2:
        raise ValueError("Draw a line with two points.")
    return enabled, count_areas, line_points


def _analyze_image(
    image: np.ndarray,
    session_id: str,
    features: str,
    areas: str,
    line: str,
    conf_threshold: float | None,
) -> dict[str, object]:
    enabled, count_areas, line_points = _parse_analysis_options(features, areas, line)
    if image.shape[0] * image.shape[1] > 3840 * 2160:
        raise ValueError("Frame resolution is larger than 3840×2160.")
    threshold = settings.conf_threshold if conf_threshold is None else max(0.05, min(0.95, float(conf_threshold)))
    with inference_lock:
        detector = get_detector()
        detector.set_threshold(threshold)
        detections = detector.predict(image)
    result = get_analyzer(session_id).process(
        detections,
        enabled,
        count_areas,
        line_points,
        image.shape[1],
        image.shape[0],
    )
    return {
        "width": image.shape[1],
        "height": image.shape[0],
        "detections": serialize_detections(result, enabled, image.shape[1], image.shape[0]),
        "area_count": result.area_count,
        "area_counts": [
            {"id": item.id, "name": item.name, "count": item.count, "by_class": item.by_class}
            for item in result.area_counts
        ],
        "area_by_class": result.area_by_class,
        "line_count": {
            "total": result.line_total,
            "forward": result.line_forward,
            "reverse": result.line_reverse,
        },
    }


@app.post("/api/detect-frame")
def detect_frame(
    frame: UploadFile = File(...),
    session_id: str = Form(...),
    features: str = Form(...),
    areas: str = Form(default="[]"),
    area: str | None = Form(default=None),
    line: str = Form(default="[]"),
    conf_threshold: float | None = Form(default=None),
) -> dict[str, object]:
    try:
        content = frame.file.read()
        if len(content) > 20 * 1024 * 1024:
            raise ValueError("Frame is larger than 20 MB.")
        image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Could not decode the image frame.")
        geometry = area if area and areas.strip() == "[]" else areas
        return _analyze_image(image, session_id, features, geometry, line, conf_threshold)
    except DetectorError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Detection failed: {exc}") from exc


@app.post("/api/detect-source-frame")
def detect_source_frame(
    source_type: str = Form(...),
    session_id: str = Form(...),
    features: str = Form(...),
    areas: str = Form(default="[]"),
    area: str | None = Form(default=None),
    line: str = Form(default="[]"),
    stream_id: str | None = Form(default=None),
    conf_threshold: float | None = Form(default=None),
) -> dict[str, object]:
    try:
        if source_type == "rtsp":
            if not stream_id:
                raise ValueError("RTSP stream ID is required.")
            image = rtsp_pool.read_frame_by_id(stream_id)
        elif source_type == "camera":
            image = _latest_camera_frame()
        else:
            raise ValueError("Source type must be rtsp or camera.")
        geometry = area if area and areas.strip() == "[]" else areas
        return _analyze_image(image, session_id, features, geometry, line, conf_threshold)
    except DetectorError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Detection failed: {exc}") from exc


def serialize_detections(result, enabled: set[str], width: int, height: int) -> list[dict[str, object]]:
    payload = []
    for item in result.tracked:
        x1, y1, x2, y2 = item.detection.xyxy
        payload.append({
            "xyxy": [x1 / width, y1 / height, x2 / width, y2 / height],
            "score": item.detection.score,
            "label": item.detection.label,
            "track_id": item.track_id if "track" in enabled or "line" in enabled else None,
            "trail": [[x / width, y / height] for x, y in item.trail] if "track" in enabled else [],
        })
    return payload


@app.on_event("shutdown")
def shutdown() -> None:
    rtsp_pool.close()
    camera_stop.set()
    if camera_capture is not None:
        camera_capture.release()
    if get_detector.cache_info().currsize:
        get_detector().release()
