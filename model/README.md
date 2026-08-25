# YOLOv11 Hailo model

The traffic demo expects a YOLOv11 Hailo Executable Format model with built-in
NMS. The required `yolov11n.hef` is tracked in this directory; other model
artifacts are ignored by default.

The model path is fixed to `model/yolov11n.hef` in `app/config.py`. Do not mix a HEF and HailoRT versions that are incompatible with the host firmware.
