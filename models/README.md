# Hailo models

Model binaries are stored once at repository level and referenced by the
independent demos:

- `yolov11n.hef` — YOLOv11 traffic model with built-in NMS.
- `ppe_hailo_model/ppe.hef` — Ultralytics PPE model with built-in NMS.
- `ppe_hailo_model/metadata.yaml` — PPE class names and export metadata.
- `ppe_hailo_model/nms_config.json` — PPE NMS export configuration.

Do not mix HEFs and HailoRT versions that are incompatible with the host
firmware.
