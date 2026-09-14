from __future__ import annotations

import json
import threading
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.config import get_settings
from app.detector import DetectorError, HailoPpeDetector
from app.ppe_analyzer import analyze_ppe, parse_area
from app.rtsp import RtspCapturePool


settings = get_settings()
app_dir = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(app_dir / "templates"))
app = FastAPI(title="Raspberry Pi Hailo PPE Area Detection")
app.mount("/static", StaticFiles(directory=str(app_dir / "static")), name="static")
inference_lock = threading.Lock()
rtsp_pool = RtspCapturePool(settings.max_rtsp_sources)
camera_lock = threading.Lock()
camera_capture: cv2.VideoCapture | None = None
camera_frame: np.ndarray | None = None
camera_frame_at = 0.0
camera_id = -1


@lru_cache(maxsize=1)
def get_detector() -> HailoPpeDetector:
    return HailoPpeDetector(settings.model_path, settings.conf_threshold)


def _open_camera() -> None:
    global camera_capture, camera_frame, camera_frame_at
    if camera_id < 0:
        raise ValueError("USB camera is disabled. Restart with --camera-id 0.")
    if camera_capture is not None:
        return
    capture = cv2.VideoCapture(camera_id)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"Could not open USB camera {camera_id}.")
    camera_capture = capture

    def read_latest() -> None:
        global camera_frame, camera_frame_at
        while camera_capture is capture:
            ok, frame = capture.read()
            if ok and frame is not None:
                with camera_lock:
                    camera_frame, camera_frame_at = frame, time.monotonic()
            else:
                time.sleep(0.05)

    threading.Thread(target=read_latest, daemon=True, name="ppe-usb-camera").start()
    deadline = time.monotonic() + 2
    while camera_frame is None and time.monotonic() < deadline:
        time.sleep(0.02)
    if camera_frame is None:
        camera_capture = None
        capture.release()
        raise ValueError(f"USB camera {camera_id} did not produce a frame.")


def _latest_camera_frame() -> np.ndarray:
    _open_camera()
    with camera_lock:
        frame = None if camera_frame is None else camera_frame.copy()
        age = time.monotonic() - camera_frame_at
    if frame is None or age > 3:
        raise ValueError("USB camera has not produced a recent frame.")
    return frame


@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request=request, name="index.html", context={"model_path": settings.model_path})


@app.get("/api/health")
def health() -> dict[str, object]:
    try:
        import hailo_platform  # noqa: F401
        importable = True
    except ImportError:
        importable = False
    return {"status": "ok", "model_exists": settings.model_path.exists(), "hailo_platform_importable": importable}


@app.post("/api/rtsp-connect")
def rtsp_connect(source: str = Form(...)) -> dict[str, str]:
    try:
        return {"stream_id": rtsp_pool.connect(source)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/rtsp-frame/{stream_id}")
def rtsp_frame(stream_id: str) -> Response:
    try:
        jpeg = rtsp_pool.read_jpeg_by_id(stream_id, settings.jpeg_quality, settings.preview_width)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/rtsp-stream/{stream_id}")
def rtsp_stream(stream_id: str) -> StreamingResponse:
    try:
        rtsp_pool.read_jpeg_by_id(stream_id, settings.jpeg_quality, settings.preview_width)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return StreamingResponse(
        rtsp_pool.iter_mjpeg(stream_id, settings.jpeg_quality, settings.preview_width, settings.target_fps),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


def _analyze(image: np.ndarray, area_json: str, required_json: str, threshold: float | None) -> dict[str, object]:
    if image.shape[0] * image.shape[1] > 3840 * 2160:
        raise ValueError("Frame resolution is larger than 3840×2160.")
    area = parse_area(json.loads(area_json))
    required = json.loads(required_json)
    if not isinstance(required, list):
        raise ValueError("Required PPE must be a JSON list.")
    confidence = settings.conf_threshold if threshold is None else min(0.95, max(0.05, threshold))
    with inference_lock:
        detections = get_detector().predict(image, confidence)
    people = analyze_ppe(detections, area, required, image.shape[1], image.shape[0])
    serialized_people = []
    for person in people:
        x1, y1, x2, y2 = person.detection.xyxy
        status = "outside" if not person.in_area else "compliant" if person.compliant else "violation"
        serialized_people.append({
            "xyxy": [x1 / image.shape[1], y1 / image.shape[0], x2 / image.shape[1], y2 / image.shape[0]],
            "score": person.detection.score,
            "status": status,
            "present": person.present,
            "missing": person.missing,
        })
    equipment = []
    for item in detections:
        if item.label == "Person":
            continue
        x1, y1, x2, y2 = item.xyxy
        equipment.append({
            "xyxy": [x1 / image.shape[1], y1 / image.shape[0], x2 / image.shape[1], y2 / image.shape[0]],
            "score": item.score,
            "label": item.label,
        })
    in_area = [person for person in people if person.in_area]
    return {
        "width": image.shape[1], "height": image.shape[0], "people": serialized_people, "equipment": equipment,
        "summary": {
            "people": len(people), "in_area": len(in_area),
            "compliant": sum(person.compliant is True for person in in_area),
            "violations": sum(person.compliant is False for person in in_area),
            "outside": sum(not person.in_area for person in people),
        },
    }


@app.post("/api/detect-frame")
def detect_frame(
    frame: UploadFile = File(...), area: str = Form(...), required: str = Form(...),
    conf_threshold: float | None = Form(default=None),
) -> dict[str, object]:
    try:
        content = frame.file.read()
        if len(content) > 20 * 1024 * 1024:
            raise ValueError("Frame is larger than 20 MB.")
        image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Could not decode the image frame.")
        return _analyze(image, area, required, conf_threshold)
    except DetectorError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/detect-camera-frame")
def detect_camera_frame(
    area: str = Form(...), required: str = Form(...), conf_threshold: float | None = Form(default=None),
) -> dict[str, object]:
    try:
        return _analyze(_latest_camera_frame(), area, required, conf_threshold)
    except DetectorError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/detect-rtsp-frame")
def detect_rtsp_frame(
    stream_id: str = Form(...), area: str = Form(...), required: str = Form(...),
    conf_threshold: float | None = Form(default=None),
) -> dict[str, object]:
    try:
        return _analyze(rtsp_pool.read_frame_by_id(stream_id), area, required, conf_threshold)
    except DetectorError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/camera-stream")
def camera_stream() -> StreamingResponse:
    try:
        _open_camera()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    def frames():
        period = 1 / max(1.0, settings.target_fps)
        while True:
            started = time.monotonic()
            try:
                frame = _latest_camera_frame()
            except ValueError:
                return
            height, width = frame.shape[:2]
            if max(height, width) > settings.preview_width:
                scale = settings.preview_width / max(height, width)
                frame = cv2.resize(frame, (round(width * scale), round(height * scale)))
            ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, settings.jpeg_quality])
            if not ok:
                return
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + encoded.tobytes() + b"\r\n"
            time.sleep(max(0, period - (time.monotonic() - started)))

    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.on_event("shutdown")
def shutdown() -> None:
    global camera_capture
    rtsp_pool.close()
    if camera_capture is not None:
        camera_capture.release()
        camera_capture = None
    if get_detector.cache_info().currsize:
        get_detector().release()
