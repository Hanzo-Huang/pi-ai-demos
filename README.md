# Raspberry Pi 5 Hailo AI Demos

A collection of independently runnable computer-vision demos for Raspberry Pi 5
with Hailo-8 acceleration, organized like the RK3576 AI demos repository.

## Demos

- [Traffic Analytics](examples/cv/traffic-analytics/README.md) — combine
  vehicle area counts, tracks, and line-crossing totals.
- [PPE area detection](examples/cv/ppe-detection/README.md) — enforce selected
  protective equipment requirements only inside a user-drawn area.

## Repository structure

```text
examples/cv/                 Independently runnable computer-vision demos
models/                      Shared HEF models and model metadata
runtime/wheels/              HailoRT Python wheel supplied with the repository
requirements.txt             Shared Python dependencies
```

Every demo contains its own `app/`, `run.py`, `README.md`, and demo-level model
notes. Model binaries are stored once in the repository-level `models/` folder.

## Environment setup

On Raspberry Pi OS Bookworm with the Hailo device installed:

```bash
sudo apt update
sudo apt install hailo-all
sudo reboot
hailortcli fw-control identify
ls /dev/hailo0
```

First confirm that the Pi is running a 64-bit ARM operating system:

```bash
uname -m
```

The command must print `aarch64`. The bundled HailoRT wheel is for
**CPython 3.12**, **64-bit Linux ARM**, and **HailoRT 4.23**.

### Recommended: Python 3.12 with Miniforge

[Miniforge](https://github.com/conda-forge/miniforge) provides a native Linux
`aarch64` installer and lets the project use Python 3.12 without replacing
Raspberry Pi OS's system Python. Download and run the official installer:

```bash
sudo apt install curl
curl -L -O https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-aarch64.sh
bash Miniforge3-Linux-aarch64.sh
```

Accept the default installation location and allow the installer to initialize
the current shell. Then close and reopen the terminal. Create a dedicated
environment from the repository root:

```bash
conda config --set auto_activate_base false
conda create --name pi-hailo python=3.12 pip -y
conda activate pi-hailo
python --version
python -m pip install -r requirements.txt
python -m pip install runtime/wheels/hailort-4.23.0-cp312-cp312-linux_aarch64.whl
```

`python --version` must report Python 3.12.x. Activate this environment with
`conda activate pi-hailo` whenever opening a new terminal for the demos.

### Alternative: Python 3.12 already installed

If `python3.12` is already available and the installed driver is HailoRT 4.23,
use a standard virtual environment instead:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install runtime/wheels/hailort-4.23.0-cp312-cp312-linux_aarch64.whl
```

If the installed driver is not HailoRT 4.23, install a Python wheel with the
same HailoRT version instead of the included wheel. Likewise, a different
Python version requires the matching `cpXXX` wheel tag. Matching wheels are
available from the Hailo Developer Zone.

Confirm the environment before starting a demo:

```bash
python -c "import cv2, fastapi, hailo_platform, numpy; print('Python dependencies: OK')"
hailortcli fw-control identify
```

## Run a demo

With the Conda or virtual environment active, launch one demo from the
repository root:

```bash
python examples/cv/traffic-analytics/run.py
```

Or stop it with `Ctrl+C` and launch the PPE demo:

```bash
python examples/cv/ppe-detection/run.py
```

Open `http://<pi-ip>:8000`. Pass `--camera-id 0` to enable the first USB camera.
Use `--port 8001` if you intentionally run the other demo at the same time.

Before using the dashboard, check the backend from another terminal:

```bash
curl http://127.0.0.1:8000/api/health
```

The response should report `"model_exists":true` and
`"hailo_platform_importable":true`. Each demo README documents its UI,
behavior, and additional options. Model details are in
[`models/README.md`](models/README.md).
