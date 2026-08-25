from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from py_utils.coco_utils import COCOTestHelper

try:
    from py_utils.hailo_executor import HailoInfer
except ImportError:  # The web UI can still start and report the missing Hailo wheel.
    HailoInfer = None


COCO_CLASSES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
)
VEHICLE_CLASS_IDS = frozenset({1, 2, 3, 5, 7})


@dataclass(frozen=True)
class Detection:
    xyxy: tuple[float, float, float, float]
    score: float
    class_id: int

    @property
    def label(self) -> str:
        return COCO_CLASSES[self.class_id] if 0 <= self.class_id < len(COCO_CLASSES) else f"class-{self.class_id}"


class DetectorError(RuntimeError):
    pass


class HailoTrafficDetector:
    def __init__(self, model_path: Path, conf_threshold: float):
        if not model_path.exists():
            raise DetectorError(f"Model file does not exist: {model_path}. Run ./scripts/download_model.sh")
        if HailoInfer is None:
            raise DetectorError("hailo_platform is not installed. Install the HailoRT wheel matching the host driver.")
        try:
            self.infer = HailoInfer(str(model_path))
        except Exception as exc:
            message = str(exc)
            if "HAILO_OUT_OF_PHYSICAL_DEVICES" in message:
                message = (
                    "HailoRT cannot find a usable physical Hailo device. "
                    "Check the PCIe driver, firmware, /dev/hailo0, and "
                    "hailortcli fw-control identify; another process may also be using it."
                )
            raise DetectorError(f"Could not initialize HailoRT: {message}") from exc
        self.conf_threshold = conf_threshold
        self.helper = COCOTestHelper()
        self.input_h = int(self.infer.input_h)
        self.input_w = int(self.infer.input_w)

    def set_threshold(self, value: float) -> None:
        self.conf_threshold = max(0.01, min(0.99, float(value)))

    def predict(self, frame: np.ndarray) -> list[Detection]:
        self.helper.letter_box_info_list.clear()
        image = self.helper.letter_box(frame, (self.input_h, self.input_w))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        outputs = self.infer.run(image)
        boxes, classes, scores = post_process_hailo(outputs, self.conf_threshold, self.input_h, self.input_w)
        if boxes is None:
            return []
        boxes = self.helper.get_real_box(boxes)
        return [
            Detection(tuple(float(value) for value in box), float(score), int(class_id))
            for box, class_id, score in zip(boxes, classes, scores, strict=False)
            if int(class_id) in VEHICLE_CLASS_IDS
        ]

    def release(self) -> None:
        self.infer.release()


def post_process_hailo(output, obj_threshold: float, input_h: int, input_w: int):
    """Decode the built-in-NMS output layout used by the R20-CV YOLOv11 HEF."""
    if output is None:
        return None, None, None
    raw = list(output.values())[0] if isinstance(output, dict) else output
    per_class = raw[0]
    boxes: list[list[float]] = []
    classes: list[int] = []
    scores: list[float] = []
    for class_id, detections in enumerate(per_class):
        if detections is None or len(detections) == 0:
            continue
        for row in detections:
            ymin, xmin, ymax, xmax, score = (float(value) for value in row[:5])
            if score < obj_threshold:
                continue
            boxes.append([xmin * input_w, ymin * input_h, xmax * input_w, ymax * input_h])
            classes.append(class_id)
            scores.append(score)
    if not boxes:
        return None, None, None
    return np.asarray(boxes, dtype=np.float32), np.asarray(classes), np.asarray(scores, dtype=np.float32)
