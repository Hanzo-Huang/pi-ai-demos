# PPE Area Detection

A standalone Raspberry Pi 5 + Hailo-8 web demo that checks personal protective
equipment only for people inside a user-drawn polygon. People outside the area
are shown in gray and are explicitly excluded from compliant/violation totals.

The dashboard supports uploaded images, browser-played videos, a USB camera,
and RTSP/RTSPS network cameras. For each source, select **Edit area**, draw a
polygon with at least three points (or select **Full frame**), then select
**Save area**. Choose the required equipment: hardhat, safety vest, and/or mask.
The canvas cannot be changed outside edit mode, and analysis always uses the
last saved polygon.

## Dataset

Dataset reference: [Construction Site Safety Image Dataset Roboflow on Kaggle](https://www.kaggle.com/datasets/snehilsanyal/construction-site-safety-image-dataset-roboflow).

Download the images and annotations from the dataset page for training or
evaluation. The dataset is not bundled with this repository; the demo runs with
the included Hailo model and your uploaded images, videos, or camera streams.

## Compliance behavior

- A person's bottom-center (ground) point determines whether they are in the area.
- PPE detections are associated with a person when their center lies within that
  person's bounding box, with a small margin for imperfect boxes. Each label is
  assigned to only one person, using the closest expected head/torso location
  when people overlap.
- Positive and negative model labels are paired. For example, `Hardhat` passes
  the hardhat rule while `NO-Hardhat` fails it. If conflicting labels occur, the
  higher-confidence label wins.
- A required item with no matching positive detection is treated as missing.
- A person outside the polygon has no compliance state and never raises a violation.

## Run

From the repository root:

```bash
source .venv/bin/activate
python examples/cv/ppe-detection/run.py --camera-id -1
```

Open `http://<pi-ip>:8000`. Use `--camera-id 0` to enable the first USB camera.
The default model is `models/ppe_hailo_model/ppe.hef`.

For a network camera, enter its full `rtsp://` or `rtsps://` URL in the source
panel and select **Connect RTSP**. The server opens the camera, maintains only
its newest raw frame, and uses that frame independently for preview and Hailo
inference. Up to four RTSP sources are retained; the least recently used source
is closed when the limit is reached.

Install the shared dependencies from the repository root with
`python -m pip install -r requirements.txt`, then install the HailoRT wheel
matching the driver, Python ABI, and architecture on the Raspberry Pi. The
included wheel requires HailoRT 4.23 and CPython 3.12 on 64-bit Linux ARM; see the
repository-level README for the recommended Miniforge installation and exact
verification commands. From this demo directory, use `python run.py`.

After starting the server, run
`curl http://127.0.0.1:8000/api/health` from another terminal. It should report
`"model_exists":true` and `"hailo_platform_importable":true` before analysis.

Run the dependency-free rule tests with:

```bash
python -m unittest discover examples/cv/ppe-detection/tests -v
```

## Structure

```text
app/                 FastAPI backend, Hailo detector, PPE rules, and web assets
model/README.md      Demo-specific model reference
tests/               PPE area and compliance unit tests
run.py               Standalone entry point
```
