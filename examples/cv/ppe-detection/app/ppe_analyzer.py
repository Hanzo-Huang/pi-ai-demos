from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np


PPE_RULES = {
    "Hardhat": ("Hardhat", "NO-Hardhat"),
    "Mask": ("Mask", "NO-Mask"),
    "Safety Vest": ("Safety Vest", "NO-Safety Vest"),
}


class DetectionLike(Protocol):
    xyxy: tuple[float, float, float, float]
    score: float

    @property
    def label(self) -> str: ...


@dataclass(frozen=True)
class PersonResult:
    detection: DetectionLike
    in_area: bool
    compliant: bool | None
    present: tuple[str, ...]
    missing: tuple[str, ...]


def parse_area(payload: object) -> list[tuple[float, float]]:
    if not isinstance(payload, list):
        raise ValueError("Detection area must be a JSON list.")
    points: list[tuple[float, float]] = []
    for item in payload:
        if not isinstance(item, dict):
            raise ValueError("Each area point must contain x and y.")
        points.append((min(1.0, max(0.0, float(item["x"]))), min(1.0, max(0.0, float(item["y"])))))
    if len(points) < 3:
        raise ValueError("Draw a detection area with at least three points.")
    return points


def point_in_area(point: tuple[float, float], area: list[tuple[float, float]]) -> bool:
    polygon = np.asarray(area, dtype=np.float32)
    return cv2.pointPolygonTest(polygon, point, False) >= 0


def _belongs_to_person(item: DetectionLike, person: DetectionLike) -> bool:
    """Associate an equipment label using its center and a modest person-box margin."""
    px1, py1, px2, py2 = person.xyxy
    ix1, iy1, ix2, iy2 = item.xyxy
    cx, cy = (ix1 + ix2) / 2, (iy1 + iy2) / 2
    margin_x = (px2 - px1) * 0.12
    margin_y = (py2 - py1) * 0.05
    return px1 - margin_x <= cx <= px2 + margin_x and py1 - margin_y <= cy <= py2 + margin_y


def _association_cost(item: DetectionLike, person: DetectionLike) -> float:
    """Prefer the expected head/torso location when person boxes overlap."""
    px1, py1, px2, py2 = person.xyxy
    ix1, iy1, ix2, iy2 = item.xyxy
    width, height = max(1.0, px2 - px1), max(1.0, py2 - py1)
    item_x, item_y = (ix1 + ix2) / 2, (iy1 + iy2) / 2
    target_y_ratio = 0.55 if item.label in {"Safety Vest", "NO-Safety Vest"} else 0.18
    target_x, target_y = (px1 + px2) / 2, py1 + height * target_y_ratio
    return ((item_x - target_x) / width) ** 2 + ((item_y - target_y) / height) ** 2


def analyze_ppe(
    detections: list[DetectionLike],
    area: list[tuple[float, float]],
    required: list[str],
    width: int,
    height: int,
) -> list[PersonResult]:
    required_items = [name for name in required if name in PPE_RULES]
    if not required_items:
        raise ValueError("Select at least one required PPE item.")
    people = [item for item in detections if item.label == "Person"]
    equipment = [item for item in detections if item.label != "Person"]
    assigned: list[list[DetectionLike]] = [[] for _person in people]
    for item in equipment:
        candidates = [index for index, person in enumerate(people) if _belongs_to_person(item, person)]
        if candidates:
            owner = min(candidates, key=lambda index: _association_cost(item, people[index]))
            assigned[owner].append(item)
    results: list[PersonResult] = []
    for person_index, person in enumerate(people):
        x1, _y1, x2, y2 = person.xyxy
        ground_point = (((x1 + x2) / 2) / width, y2 / height)
        in_area = point_in_area(ground_point, area)
        present: list[str] = []
        missing: list[str] = []
        associated = assigned[person_index]
        for name in required_items:
            positive, negative = PPE_RULES[name]
            positive_score = max((item.score for item in associated if item.label == positive), default=-1.0)
            negative_score = max((item.score for item in associated if item.label == negative), default=-1.0)
            if positive_score >= negative_score and positive_score >= 0:
                present.append(name)
            else:
                missing.append(name)
        results.append(
            PersonResult(
                detection=person,
                in_area=in_area,
                compliant=(not missing) if in_area else None,
                present=tuple(present),
                missing=tuple(missing),
            )
        )
    return results
