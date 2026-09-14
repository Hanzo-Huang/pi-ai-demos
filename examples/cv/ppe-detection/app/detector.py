from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app.coco_utils import COCOTestHelper

try:
    from app.hailo_executor import HailoInfer
except ImportError:
    HailoInfer = None


PPE_CLASSES = (
    "Hardhat",
    "Mask",
    "NO-Hardhat",
    "NO-Mask",
    "NO-Safety Vest",
    "Person",
    "Safety Cone",
    "Safety Vest",
    "machinery",
    "vehicle",
)


@dataclass(frozen=True)
class Detection:
    xyxy: tuple[float, float, float, float]
    score: float
    class_id: int

    @property
    def label(self) -> str:
        return PPE_CLASSES[self.class_id] if 0 <= self.class_id < len(PPE_CLASSES) else f"class-{self.class_id}"


class DetectorError(RuntimeError):
    pass


class HailoPpeDetector:
    def __init__(self, model_path: Path, conf_threshold: float):
        if not model_path.exists():
            raise DetectorError(f"PPE model does not exist: {model_path}")
        if HailoInfer is None:
            raise DetectorError("hailo_platform is not installed. Install the HailoRT wheel matching the host driver.")
        try:
            self.infer = HailoInfer(str(model_path))
        except Exception as exc:
            message = str(exc)
            if "HAILO_OUT_OF_PHYSICAL_DEVICES" in message:
                message = "No usable Hailo device was found. Check /dev/hailo0 and the HailoRT driver/firmware."
            raise DetectorError(f"Could not initialize HailoRT: {message}") from exc
        self.conf_threshold = conf_threshold
        self.helper = COCOTestHelper()
        self.input_h = int(self.infer.input_h)
        self.input_w = int(self.infer.input_w)

    def predict(self, frame: np.ndarray, threshold: float | None = None) -> list[Detection]:
        self.helper.letter_box_info_list.clear()
        image = self.helper.letter_box(frame, (self.input_h, self.input_w))
        outputs = self.infer.run(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        boxes, classes, scores = post_process_hailo(
            outputs,
            self.conf_threshold if threshold is None else threshold,
            self.input_h,
            self.input_w,
        )
        if boxes is None:
            return []
        boxes = self.helper.get_real_box(boxes)
        return [
            Detection(tuple(float(value) for value in box), float(score), int(class_id))
            for box, class_id, score in zip(boxes, classes, scores, strict=False)
        ]

    def release(self) -> None:
        self.infer.release()


def post_process_hailo(output, threshold: float, input_h: int, input_w: int):
    """Decode the Ultralytics Hailo export's built-in per-class NMS output."""
    if output is None:
        return None, None, None
    raw = list(output.values())[0] if isinstance(output, dict) else output
    per_class = raw[0]
    boxes: list[list[float]] = []
    classes: list[int] = []
    scores: list[float] = []
    for class_id, detections in enumerate(per_class):
        if detections is None:
            continue
        for row in detections:
            ymin, xmin, ymax, xmax, score = (float(value) for value in row[:5])
            if score < threshold:
                continue
            boxes.append([xmin * input_w, ymin * input_h, xmax * input_w, ymax * input_h])
            classes.append(class_id)
            scores.append(score)
    if not boxes:
        return None, None, None
    return np.asarray(boxes, np.float32), np.asarray(classes), np.asarray(scores, np.float32)
