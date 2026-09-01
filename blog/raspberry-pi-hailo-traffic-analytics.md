---
slug: raspberry-pi-hailo-traffic-analytics
title: Building Real-Time Traffic Analytics on Raspberry Pi 5 with Hailo-8
summary: >-
  Build a real-time traffic analytics application on Raspberry Pi 5 with Hailo-8.
  Count vehicles inside multiple areas, track movement with stable IDs and trails,
  and measure directional line crossings from one local vision pipeline.
author: Hanzo Huang
publishedAt: "2026-09-01"
updatedAt: "2026-09-01"
devices:
  - recomputer-r20
tags:
  - Computer Vision
  - Edge AI
  - Hailo
  - Raspberry Pi
keywords:
  - raspberry pi 5 traffic analytics
  - hailo-8
  - hailort
  - vehicle counting
  - vehicle tracking
  - line crossing
  - traffic monitoring
  - yolov11
  - edge ai
  - reComputer R20
featured: true
sourceUrl: https://github.com/Hanzo-Huang/pi-ai-demos
sourceLabel: Github
cover:
  type: jpg
  url: https://files.seeedstudio.com/reComputer_AI_Lab/Project/pi_hailo_traffic/cover.jpg
---

# Building Real-Time Traffic Analytics on Raspberry Pi 5 with Hailo-8

Object detection becomes much more useful when it can answer operational
questions. How many vehicles are inside a loading zone? Which path did a vehicle
take? How many vehicles crossed a checkpoint, and in which direction?

This project turns a Raspberry Pi 5 and Hailo-8 accelerator into a local traffic
analytics system. A browser dashboard lets the user draw counting areas and a
crossing line directly over an image, video, USB camera, or RTSP stream.

The application provides three independently selectable functions:

- Vehicle counting inside one or more user-defined areas
- Vehicle tracking with stable IDs and short movement trails
- Directional line-crossing counts

The dashboard lets the user enable any selection of these functions. Every
enabled function reuses the result of one YOLOv11 inference instead of running
the model again.

## 1. Traffic Analytics Functions

Traffic Analytics runs as a local web application. The left side of the dashboard
controls the source, enabled analytics, counting guides, and confidence level.
The main viewer displays detections, tracks, areas, and live totals.

Area counting, vehicle tracking, and line crossing are available as independent
controls in the same application. At least one function must remain enabled.

<!-- GIF PLACEHOLDER: upload the traffic overview GIF and uncomment.
![Traffic Analytics dashboard overview](https://files.seeedstudio.com/reComputer_AI_Lab/Project/pi_hailo_traffic/traffic-overview.gif)
-->

### Area counting

Area counting measures how many detected vehicles have their center point inside
each saved polygon. A new source starts with an empty area draft. Add at least
three corners, or choose **Full frame**, then save the area.

Several named areas can be created for one scene, for example:

- Main road
- Entrance lane
- Parking zone
- Loading area

The dashboard reports a count and class breakdown for every saved area. The total
is the sum of the individual area counts. If two areas overlap, a vehicle inside
both is counted once in each area.

<!-- GIF PLACEHOLDER: upload the area-counting GIF and uncomment.
![Vehicle counting inside user-defined areas](https://files.seeedstudio.com/reComputer_AI_Lab/Project/pi_hailo_traffic/traffic-area-count.gif)
-->

### Vehicle tracking

Tracking assigns a stable ID to each vehicle and records a short trail of recent
positions. Motion-aware global assignment helps preserve identities as vehicles
move through the scene.

The tracker is intentionally bounded for a live edge application:

- Each trail contains at most 12 points.
- Tracks expire after a short source-time gap.
- A large position jump clears the previous trail.
- Only current vehicle detections are returned to the overlay.

These rules prevent stale tracks and incorrect matches from drawing long
cross-frame lines across the image.

<!-- GIF PLACEHOLDER: upload the tracking GIF and uncomment.
![Vehicle tracking with IDs and movement trails](https://files.seeedstudio.com/reComputer_AI_Lab/Project/pi_hailo_traffic/traffic-tracking.gif)
-->

### Directional line crossing

Line counting uses a two-point line drawn by the user. The endpoints are labeled
A and B, and the dashboard reports:

- Total crossings
- A→B crossings
- B→A crossings

A vehicle is counted when its tracked path changes sides and intersects the
finite line segment. Each track can increment the line count only once, which
prevents a vehicle moving near the line from being counted repeatedly.

<!-- GIF PLACEHOLDER: upload the line-crossing GIF and uncomment.
![Directional vehicle line-crossing count](https://files.seeedstudio.com/reComputer_AI_Lab/Project/pi_hailo_traffic/traffic-line-crossing.gif)
-->

### Using the functions together

Area counting, tracking, and line crossing can all be enabled at the same time.
A single YOLOv11 inference produces the vehicle detections, and the traffic
analyzer applies every enabled function to that shared result.

Together, the functions can answer several questions from one camera:

- How many vehicles are currently inside each operational zone?
- What route is each tracked vehicle taking?
- How many vehicles passed the checkpoint?
- In which direction did each crossing occur?

To use all three functions:

1. Choose an image, video, USB camera, or RTSP source.
2. Enable **Area count**, **Vehicle track**, and **Line count**.
3. Add at least three points to the first area and select **Save**.
4. Add and save more named areas if required.
5. Select **Draw** and place the two crossing-line endpoints.
6. Select **Analyze image** for an image or **Start analysis** for video.

Changing a saved guide resets the tracking state. This prevents movement
observed against an old area or line from affecting counts for a new guide.

<!-- GIF PLACEHOLDER: upload the all-functions GIF and uncomment.
![Area count, tracking, and line-crossing analytics](https://files.seeedstudio.com/reComputer_AI_Lab/Project/pi_hailo_traffic/traffic-all-functions.gif)
-->

## 2. How Traffic Analytics Works

The application separates source capture, Hailo inference, traffic analysis, and
browser rendering.

```text
Uploaded image/video      USB camera       RTSP/RTSPS camera
         │                     │                   │
         │ browser frame       └──── latest-frame capture ────┐
         ▼                                                     ▼
                          FastAPI backend
                                 │
                                 ▼
                     640×640 letterbox input
                                 │
                                 ▼
                     Persistent HailoRT pipeline
                                 │
                                 ▼
                       YOLOv11n HEF on Hailo-8
                                 │
                                 ▼
                   Vehicle detections and classes
                                 │
              ┌──────────────────┼──────────────────┐
              ▼                  ▼                  ▼
        Area counting      Vehicle tracking     Line crossing
              │                  │                  │
              └──────────────────┼──────────────────┘
                                 ▼
                     JSON results and overlay
                                 │
                                 ▼
                         Browser dashboard
```

### One long-lived Hailo pipeline

The HEF, Hailo network group, activation context, and inference streams are
created once and reused for every frame. This avoids repeatedly loading the
model and keeps the live request path lightweight.

The model uses a 640×640 letterbox input with built-in per-class NMS. Detection
coordinates are mapped back to the original frame before traffic analysis.

### One inference for all enabled analytics

Area counting, tracking, and line crossing are post-processing operations over
the same vehicle detections. Enabling another traffic function therefore does
not require another neural-network inference for the frame.

### Latest-frame live sources

USB and RTSP readers retain only their newest raw frame. If inference or the
browser temporarily runs slower than the camera, old frames are discarded rather
than forming an increasingly delayed queue.

Browser-uploaded videos use back-pressure: the next detection request starts
only after the previous response returns. The overlay is placed over the exact
frame submitted for inference so boxes do not appear on a newer frame.

## 3. Setup Guide

### Requirements

- A Raspberry Pi 5 or reComputer R20 running 64-bit Raspberry Pi OS Bookworm
- A Hailo-8 accelerator recognized as `/dev/hailo0`
- HailoRT driver and firmware compatible with the included HEF model
- Internet access for the initial package installation
- An image, video, USB camera, or RTSP camera for testing

Install the Hailo software:

```bash
sudo apt update
sudo apt install hailo-all
sudo reboot
```

After the system restarts, verify the architecture and accelerator:

```bash
uname -m
hailortcli fw-control identify
ls /dev/hailo0
```

`uname -m` must report `aarch64`.

Clone the project:

```bash
git clone https://github.com/Hanzo-Huang/pi-ai-demos.git
cd pi-ai-demos
```

### Install Miniforge and Python 3.12

The included HailoRT wheel targets CPython 3.12, Linux ARM64, and HailoRT 4.23.
Miniforge provides the required Python version without replacing Raspberry Pi
OS's system Python:

```bash
sudo apt install curl
curl -L -O https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-aarch64.sh
bash Miniforge3-Linux-aarch64.sh
```

Allow the installer to initialize the shell, then close and reopen the terminal.
Create a dedicated environment from the project directory:

```bash
conda config --set auto_activate_base false
conda create --name pi-hailo python=3.12 pip -y
conda activate pi-hailo
python --version
python -m pip install -r requirements.txt
python -m pip install runtime/wheels/hailort-4.23.0-cp312-cp312-linux_aarch64.whl
```

`python --version` must report Python 3.12.x. If the installed driver is not
HailoRT 4.23, install a HailoRT Python wheel that matches the driver instead of
the included wheel.

Verify the Python environment:

```bash
python -c "import cv2, fastapi, hailo_platform, numpy; print('Python dependencies: OK')"
```

### Start Traffic Analytics

Start in web-only mode so the browser can select an uploaded file or RTSP source:

```bash
python examples/cv/traffic-analytics/run.py --camera-id -1
```

Open `http://PI_IP_ADDRESS:8000` from a computer on the same network.

To expose the first USB camera in the source panel, start with:

```bash
python examples/cv/traffic-analytics/run.py --camera-id 0
```

The network address can be changed with `--host` and `--port`:

```bash
python examples/cv/traffic-analytics/run.py --host 0.0.0.0 --port 8001
```

## 4. Using the Dashboard

The normal workflow is:

1. Select an uploaded image/video, configured USB camera, or RTSP camera.
2. Enable one or more traffic analytics.
3. Draw and save any required counting areas.
4. Draw the crossing line if line counting is enabled.
5. Start analysis.
6. Select **Reset counts** when a new measurement period should begin.

### Drawing counting areas

A new source starts with one blank area draft. Click the preview to add corners,
or choose **Full frame**. Corners can be dragged while the area is being edited.
Save the current draft before adding or editing another area.

### Drawing the crossing line

Enable line counting, select **Draw**, and place two endpoints over the preview.
The A and B labels establish the direction names used by the totals.

### Resetting analytics

**Reset counts** clears tracking IDs, trails, and accumulated line totals without
changing the selected source or saved guides.

## 5. Working with Traffic Sources

### Uploaded images and videos

Use **Choose image or video** in the dashboard. Images are analyzed once. Local
video plays in the browser, which submits frames to the detection endpoint.

Browser-uploaded video frames are resized to at most 1280 pixels on their longest
side before transfer to reduce network and encoding overhead.

### USB camera

USB input is available only when the application starts with a non-negative
camera index:

```bash
python examples/cv/traffic-analytics/run.py --camera-id 0
```

Use another integer for a different `/dev/video*` device.

### RTSP camera

Enter the complete `rtsp://` or `rtsps://` URL and select **Connect**. Preview
and inference read the latest server-side frame independently, so the application
does not download and re-upload its own MJPEG preview for inference.

Up to four RTSP sources are retained. When the limit is reached, the least
recently used source is closed.

## 6. Counting and Tracking Behavior

Traffic Analytics applies the following rules:

| Function | Behavior |
| --- | --- |
| Area count | Counts a vehicle when its center is inside a saved polygon |
| Multiple areas | Evaluates each area independently, including overlaps |
| Tracking | Uses motion-aware global assignment and bounded trails |
| Line count | Counts a track once when its path crosses the finite line segment |
| Direction | Reports separate A→B and B→A totals |
| Guide changes | Reset tracking state to prevent old movement affecting new guides |

The detected traffic classes are bicycle, car, motorcycle, bus, and truck. Area
results include both the total and a breakdown by detected class.

## 7. Health Checks and Troubleshooting

After starting Traffic Analytics, check the backend from another terminal:

```bash
curl http://127.0.0.1:8000/api/health
```

The response should include:

```json
{
  "status": "ok",
  "model_exists": true,
  "hailo_platform_importable": true,
  "input_size": [640, 640]
}
```

If `model_exists` is false, confirm that this file exists:

```text
models/yolov11n.hef
```

If `hailo_platform_importable` is false, verify that the HailoRT wheel matches:

- The installed HailoRT driver version
- The Python ABI, such as `cp312` for Python 3.12
- The `linux_aarch64` platform

Check the physical device again:

```bash
hailortcli fw-control identify
ls -l /dev/hailo0
```

If the USB camera is unavailable, confirm the application was started with
`--camera-id 0` and check whether another process is using the device.

## 8. Performance Design

The application uses several techniques to keep live traffic analysis responsive:

- The Hailo network and streams remain open between frames.
- Only one Hailo inference runs at a time.
- Live sources keep only their newest frame.
- Browser inference requests are back-pressured.
- Uploaded video frames are resized before transfer.
- Tracking and counting operate only over detected vehicles.
- Trails, sources, sessions, and tracking histories are bounded.

Multiple simultaneous users share the throughput of the same Hailo device. The
current design prioritizes a reliable single-device demonstration rather than
parallel inference across users.

## 9. Possible Improvements

Traffic Analytics can be extended beyond the current dashboard. Useful next steps
include:

- Saving counts and crossing events in a time-series database
- Publishing events through MQTT
- Recording snapshots or short clips when a crossing occurs
- Estimating vehicle speed after camera calibration
- Measuring dwell time inside an area
- Adding parking occupancy and congestion alerts
- Supporting multiple cameras in one dashboard
- Adding authentication for deployments outside a trusted LAN
- Benchmarking FPS, latency, and CPU use across input resolutions
- Packaging the application as a managed service or container

## Conclusion

This project demonstrates how one Hailo-accelerated object detector can support
several traffic analytics functions on a Raspberry Pi 5. Area counting, tracking,
and directional line crossing reuse the same detections, allowing the dashboard
to answer several operational questions without repeating neural-network
inference.

The result is a private, configurable traffic monitoring application that runs
at the edge and works with files, USB cameras, and network video streams. It also
provides a practical foundation for event recording, occupancy monitoring,
speed estimation, and other traffic-management functions.
