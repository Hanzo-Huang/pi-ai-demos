# Traffic Analytics

This demo combines three traffic features in one web application:

- **Traffic count for areas**: counts vehicles whose center point is inside each saved, user-drawn polygon.
- **Traffic track**: assigns stable IDs and draws recent motion trails.
- **Traffic line count**: counts each tracked vehicle once when it crosses a user-drawn line, with direction totals.

Each feature can be enabled or disabled independently. At least one feature must be enabled. The demo accepts uploaded images and videos, a USB camera, and RTSP/RTSPS sources.

The Hailo integration follows Seeed's [reComputer-R20-CV YOLOv11 example](https://github.com/Seeed-Projects/reComputer-R20-CV/tree/main/src/rpi5_hailo8_yolov11): a YOLOv11 `.hef` with built-in NMS, a long-lived `HailoInfer` pipeline, and a 640×640 letterbox input.

## Hardware and environment

On Raspberry Pi OS Bookworm with the Hailo device installed:

```bash
sudo apt update
sudo apt install hailo-all
sudo reboot
hailortcli fw-control identify
ls /dev/hailo0
```

The Python `hailort` wheel must match the HailoRT driver major/minor version,
Python ABI, and CPU architecture. The bundled wheel requires HailoRT 4.23 and
CPython 3.12 on 64-bit Linux ARM. The recommended setup uses Miniforge to create
a dedicated Python 3.12 environment; follow the repository-level README.

If Python 3.12 is already installed, a standard virtual environment also works:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install runtime/wheels/hailort-4.23.0-cp312-cp312-linux_aarch64.whl
```

If the Pi does not have HailoRT 4.23, install a wheel that matches its driver
instead. See the repository-level README for the Miniforge installation,
version checks, and environment verification.

## Model

The repository includes `models/yolov11n.hef`, the reference model used by the
demo. Other model artifacts are ignored so they are not committed accidentally.
The demo intentionally uses the nano model for the best real-time performance.

## Project structure

```text
app/                 FastAPI application, traffic logic, and web assets
model/README.md      Demo-specific model reference
run.py               Command-line application entry point
```

The included HailoRT wheel targets CPython 3.12 on 64-bit Linux ARM. It must match
the HailoRT driver installed on the target device.

## Run

From the repository root, start in web-only mode so the browser can select a
file or RTSP source:

```bash
source .venv/bin/activate
python examples/cv/traffic-analytics/run.py --camera-id -1
```

It can also be started from this demo directory with `python run.py`.

Open `http://<pi-ip>:8000`. Choose an image/video or enter an RTSP URL, select at least one traffic feature, save one or more areas and draw the line when enabled, then click **Analyze image** or **Start analysis**.

From another terminal, `curl http://127.0.0.1:8000/api/health` should report
`"model_exists":true` and `"hailo_platform_importable":true`.

## Using the dashboard

1. Choose an uploaded image/video, the configured USB camera, or an RTSP camera.
2. Enable one or more analytics. The dashboard prevents all three from being disabled at once.
3. A new source starts with one blank area draft. Place at least three corners (or choose **Full frame**), then click **Save**. Corners can be dragged while the area is being edited.
4. Use **Add area** for another named area. Save the current draft before adding or editing another area.
5. If line counting is enabled, click **Draw** and place the two line endpoints.
6. Click **Analyze image** for a still image or **Start analysis** for video/camera input.
7. **Reset counts** clears tracking IDs and accumulated line totals without changing the source or saved guides.

The A and B labels beside the crossing line define direction: A→B and B→A totals are shown separately. Changing a guide resets tracking state so movement against the old guide cannot affect the new count.

To start with a USB camera:

```bash
python examples/cv/traffic-analytics/run.py --camera-id 0
```

Local videos are selected with **Choose image or video** in the web UI.

Runtime defaults are defined in `app/config.py`: `models/yolov11n.hef`, host
`0.0.0.0`, port `8000`, confidence `0.25`, target `20 FPS`, 1280×720 preview,
JPEG quality `80`, and up to four RTSP sources. The `--host` and `--port`
options override the network defaults.

## Counting behavior

Area count is reported for every saved polygon; the total is the sum of those area counts. Overlapping areas therefore count a vehicle once in each matching area, matching the RK3576 traffic analytics behavior. Tracking uses global motion-aware assignment, a bounded 12-point trail, and a short source-time timeout for missed detections. Large jumps clear the old trail before drawing the new position, preventing long false “spider wire” trails. Line count increments once per track on the first side change across the line; the API reports total, A→B, and B→A counts.

RTSP capture uses a latest-frame reader so a slow browser does not build an unbounded frame queue. The browser performs the same Hailo detection request loop for local videos and RTSP frames.

## Performance notes

- The Hailo network, activation context, and inference streams are created once and reused for every frame.
- Live processing is back-pressured: the browser starts the next request only after the previous one finishes, so frames cannot accumulate in memory. During analysis, the browser displays the exact frame submitted for inference and places that response's detections on it, preventing boxes from appearing on a newer preview frame than the one Hailo analyzed.
- RTSP and USB live previews use a continuous, throttled MJPEG stream; detection requests independently read only the newest raw frame, so preview playback does not wait for inference.
- RTSP and USB inference reads the latest raw server-side frame. It does not download and re-upload the preview JPEG for inference.
- Browser-uploaded video frames are resized to at most 1280 pixels on the longest side before transfer.
- Tracking and counting run only over detected vehicles and are lightweight compared with inference and video encoding.
- One Hailo inference runs at a time. This is reliable for the single-device demo, but multiple simultaneous users share its throughput.
