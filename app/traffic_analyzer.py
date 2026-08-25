from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass
from threading import Lock
from time import monotonic
from typing import Any, Protocol


class DetectionLike(Protocol):
    xyxy: tuple[float, float, float, float]
    score: float
    class_id: int

    @property
    def label(self) -> str: ...


@dataclass
class TrackedDetection:
    detection: DetectionLike
    track_id: int
    trail: list[tuple[float, float]]


@dataclass(frozen=True)
class CountArea:
    id: str
    name: str
    polygon: list[tuple[float, float]]


@dataclass(frozen=True)
class AreaCount:
    id: str
    name: str
    count: int
    by_class: dict[str, int]


@dataclass
class _Track:
    track_id: int
    detection: DetectionLike
    trail: deque[tuple[float, float]]
    missed: float = 0.0
    hits: int = 1
    velocity: tuple[float, float] = (0.0, 0.0)
    previous_side: float | None = None
    previous_side_point: tuple[float, float] | None = None
    line_counted: bool = False


def _iou(first: DetectionLike, second: DetectionLike) -> float:
    ax1, ay1, ax2, ay2 = first.xyxy
    bx1, by1, bx2, by2 = second.xyxy
    ix1, iy1, ix2, iy2 = max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    first_area = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    second_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return intersection / max(first_area + second_area - intersection, 1e-6)


def _center(detection: DetectionLike) -> tuple[float, float]:
    x1, y1, x2, y2 = detection.xyxy
    return (x1 + x2) / 2, (y1 + y2) / 2


def _predicted_center(track: _Track, frame_steps: float) -> tuple[float, float]:
    x1, y1, x2, y2 = track.detection.xyxy
    current = ((x1 + x2) / 2, (y1 + y2) / 2)
    steps = min(track.missed + max(1.0, frame_steps), 6.0)
    return current[0] + track.velocity[0] * steps, current[1] + track.velocity[1] * steps


def _match_score(track: _Track, detection: DetectionLike, frame_diagonal: float, frame_steps: float) -> float | None:
    predicted = _predicted_center(track, frame_steps)
    observed = _center(detection)
    distance = math.dist(predicted, observed)
    x1, y1, x2, y2 = track.detection.xyxy
    object_diagonal = max(1.0, math.hypot(x2 - x1, y2 - y1))
    speed = math.hypot(*track.velocity)
    gate = max(
        42.0,
        object_diagonal * 2.2,
        frame_diagonal * 0.045,
        speed * max(1.0, frame_steps) * 1.8 + object_diagonal,
    )
    gate *= 1.0 + min(track.missed, 4.0) * 0.15
    overlap = _iou(track.detection, detection)
    if distance > gate and overlap < 0.01:
        return None

    distance_score = max(0.0, 1.0 - distance / gate)
    size_x = max(1.0, x2 - x1)
    size_y = max(1.0, y2 - y1)
    dx1, dy1, dx2, dy2 = detection.xyxy
    size_ratio = min(size_x / max(1.0, dx2 - dx1), (dx2 - dx1) / size_x)
    size_ratio *= min(size_y / max(1.0, dy2 - dy1), (dy2 - dy1) / size_y)
    class_score = 0.08 if track.detection.class_id == detection.class_id else -0.08
    return distance_score * 0.52 + overlap * 0.35 + size_ratio * 0.05 + class_score


def _hungarian(costs: list[list[float]]) -> list[tuple[int, int]]:
    """Return a minimum-cost assignment for a small rectangular matrix."""
    if not costs or not costs[0]:
        return []
    transposed = len(costs) > len(costs[0])
    matrix = [list(row) for row in zip(*costs)] if transposed else costs
    rows, columns = len(matrix), len(matrix[0])
    u = [0.0] * (rows + 1)
    v = [0.0] * (columns + 1)
    p = [0] * (columns + 1)
    way = [0] * (columns + 1)
    for row in range(1, rows + 1):
        p[0] = row
        column0 = 0
        minimum = [float("inf")] * (columns + 1)
        used = [False] * (columns + 1)
        while True:
            used[column0] = True
            row0 = p[column0]
            delta = float("inf")
            column1 = 0
            for column in range(1, columns + 1):
                if used[column]:
                    continue
                current = matrix[row0 - 1][column - 1] - u[row0] - v[column]
                if current < minimum[column]:
                    minimum[column] = current
                    way[column] = column0
                if minimum[column] < delta:
                    delta = minimum[column]
                    column1 = column
            for column in range(columns + 1):
                if used[column]:
                    u[p[column]] += delta
                    v[column] -= delta
                else:
                    minimum[column] -= delta
            column0 = column1
            if p[column0] == 0:
                break
        while True:
            column1 = way[column0]
            p[column0] = p[column1]
            column0 = column1
            if column0 == 0:
                break
    matches = [(p[column] - 1, column - 1) for column in range(1, columns + 1) if p[column]]
    if transposed:
        return [(column, row) for row, column in matches]
    return matches


class VehicleTracker:
    """A compact motion tracker with clean, bounded trails.

    Assignment is global rather than greedy, and a track is removed after a
    short source-time gap. This prevents stale tracks and bad matches from
    drawing long cross-frame "spider wire" trails.
    """

    def __init__(self, max_missed: float = 12.0) -> None:
        self.max_missed = max_missed
        self._next_id = 1
        self.tracks: list[_Track] = []
        self.line_total = 0
        self.line_forward = 0
        self.line_reverse = 0

    def reset(self) -> None:
        self._next_id = 1
        self.tracks.clear()
        self.line_total = self.line_forward = self.line_reverse = 0

    def update(
        self,
        detections: list[DetectionLike],
        line: list[tuple[float, float]] | None,
        width: int,
        height: int,
        frame_steps: float = 1.0,
    ) -> list[TrackedDetection]:
        if not line:
            for track in self.tracks:
                track.previous_side = None
                track.previous_side_point = None
                track.line_counted = False
        candidates = [item for item in detections if item.score >= 0.05]
        frame_diagonal = math.hypot(width, height)
        costs: list[list[float]] = []
        scores: dict[tuple[int, int], float] = {}
        for track in self.tracks:
            row: list[float] = []
            for detection in candidates:
                score = _match_score(track, detection, frame_diagonal, frame_steps)
                scores[(len(costs), len(row))] = score if score is not None else -1.0
                row.append(1.0 - score if score is not None else 1000.0)
            costs.append(row)

        matched: dict[int, DetectionLike] = {}
        used_detections: set[int] = set()
        for track_index, detection_index in _hungarian(costs):
            score = scores.get((track_index, detection_index), -1.0)
            if score < 0.18:
                continue
            matched[track_index] = candidates[detection_index]
            used_detections.add(detection_index)

        for index, track in enumerate(self.tracks):
            detection = matched.get(index)
            if detection is None:
                track.missed += max(1.0, frame_steps)
                continue
            previous_center = track.trail[-1]
            current_center = _center(detection)
            observed_steps = max(1.0, track.missed + frame_steps)
            measured_velocity = (
                (current_center[0] - previous_center[0]) / observed_steps,
                (current_center[1] - previous_center[1]) / observed_steps,
            )
            track.detection = detection
            track.velocity = (
                track.velocity[0] * 0.70 + measured_velocity[0] * 0.30,
                track.velocity[1] * 0.70 + measured_velocity[1] * 0.30,
            )
            if track.missed > 2.5 or math.dist(previous_center, current_center) > max(96.0, frame_diagonal * 0.16):
                track.trail.clear()
            track.missed = 0
            track.hits += 1
            track.trail.append(current_center)
            self._check_line(track, current_center, line, width, height)

        for detection_index, detection in enumerate(candidates):
            if detection_index in used_detections:
                continue
            center = _center(detection)
            track = _Track(self._next_id, detection, deque([center], maxlen=12))
            track.previous_side = _line_side(center, line, width, height) if line else None
            track.previous_side_point = center if track.previous_side is not None else None
            self.tracks.append(track)
            self._next_id += 1

        self.tracks = [track for track in self.tracks if track.missed <= self.max_missed]
        return [
            TrackedDetection(track.detection, track.track_id, list(track.trail))
            for track in self.tracks
            if track.missed == 0
        ]

    def _check_line(
        self,
        track: _Track,
        current_center: tuple[float, float],
        line: list[tuple[float, float]] | None,
        width: int,
        height: int,
    ) -> None:
        if not line or track.line_counted:
            return
        current_side = _line_side(current_center, line, width, height)
        previous_side = track.previous_side
        dead_zone = max(2.0, math.hypot(width, height) * 0.003)
        if current_side is None or abs(current_side) <= dead_zone:
            return
        if previous_side is None or abs(previous_side) <= dead_zone:
            track.previous_side = current_side
            track.previous_side_point = current_center
            return
        if previous_side * current_side >= 0:
            track.previous_side = current_side
            track.previous_side_point = current_center
            return

        line_start, line_end = _line_pixels(line, width, height)
        if track.previous_side_point is None or not _segments_intersect(track.previous_side_point, current_center, line_start, line_end):
            track.previous_side = current_side
            track.previous_side_point = current_center
            return

        track.previous_side = current_side
        track.previous_side_point = current_center
        track.line_counted = True
        self.line_total += 1
        if previous_side < 0 < current_side:
            self.line_forward += 1
        else:
            self.line_reverse += 1


def _line_pixels(line: list[tuple[float, float]], width: int, height: int):
    return (line[0][0] * width, line[0][1] * height), (line[1][0] * width, line[1][1] * height)


def _line_side(
    point: tuple[float, float],
    line: list[tuple[float, float]],
    width: int,
    height: int,
) -> float | None:
    if len(line) != 2:
        return None
    (ax, ay), (bx, by) = _line_pixels(line, width, height)
    length = math.hypot(bx - ax, by - ay)
    if length < 1e-6:
        return None
    px, py = point
    return ((bx - ax) * (py - ay) - (by - ay) * (px - ax)) / length


def _orientation(a, b, c) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _segments_intersect(a, b, c, d) -> bool:
    epsilon = 1e-6
    ab_c, ab_d = _orientation(a, b, c), _orientation(a, b, d)
    cd_a, cd_b = _orientation(c, d, a), _orientation(c, d, b)
    return ab_c * ab_d <= epsilon and cd_a * cd_b <= epsilon


def _parse_points(value: Any, exact: int | None = None, minimum: int | None = None) -> list[tuple[float, float]]:
    if not isinstance(value, list):
        return []
    if exact is not None and len(value) != exact:
        return []
    if minimum is not None and len(value) < minimum:
        return []
    points: list[tuple[float, float]] = []
    for item in value:
        if not isinstance(item, dict):
            return []
        try:
            x = max(0.0, min(1.0, float(item["x"])))
            y = max(0.0, min(1.0, float(item["y"])))
        except (KeyError, TypeError, ValueError):
            return []
        if not math.isfinite(x) or not math.isfinite(y):
            return []
        points.append((x, y))
    return points


def parse_geometry(areas_json: str | None, line_json: str | None):
    try:
        area_payload = [] if not areas_json else json.loads(areas_json)
        line_payload = [] if not line_json else json.loads(line_json)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Area and line geometry must be valid JSON.") from exc
    areas: list[CountArea] = []
    if isinstance(area_payload, list) and area_payload and all(isinstance(item, dict) and "x" in item and "y" in item for item in area_payload):
        # Backward compatibility with the original single-polygon client.
        polygon = _parse_points(area_payload, minimum=3)
        if polygon:
            areas.append(CountArea("area-1", "Area 1", polygon))
    elif isinstance(area_payload, list):
        seen_ids: set[str] = set()
        for index, item in enumerate(area_payload, start=1):
            if not isinstance(item, dict):
                raise ValueError(f"Area {index} is not valid.")
            name = str(item.get("name") or f"Area {index}").strip()[:80] or f"Area {index}"
            area_id = str(item.get("id") or f"area-{index}").strip()[:120] or f"area-{index}"
            if area_id in seen_ids:
                raise ValueError(f"{name} has a duplicate ID.")
            polygon = _parse_points(item.get("points"), minimum=3)
            if not polygon or _polygon_area(polygon) < 1e-5:
                raise ValueError(f"{name} needs at least 3 valid points.")
            seen_ids.add(area_id)
            areas.append(CountArea(area_id, name, polygon))
    else:
        raise ValueError("Traffic count areas must be a JSON list.")

    if isinstance(line_payload, dict):
        line_payload = line_payload.get("points", [])
    line = _parse_points(line_payload, exact=2)
    if line and math.dist(line[0], line[1]) < 0.005:
        line = []
    return areas, line


def _polygon_area(polygon: list[tuple[float, float]]) -> float:
    return abs(sum(
        x1 * y2 - x2 * y1
        for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1])
    )) / 2


def point_in_area(point: tuple[float, float], polygon: list[tuple[float, float]]) -> bool:
    """Ray-casting point-in-polygon with boundary points treated as inside."""
    if len(polygon) < 3:
        return False
    px, py = point
    inside = False
    previous = polygon[-1]
    for current in polygon:
        x1, y1 = previous
        x2, y2 = current
        cross = _orientation(previous, current, point)
        if abs(cross) < 1e-9 and min(x1, x2) - 1e-9 <= px <= max(x1, x2) + 1e-9 and min(y1, y2) - 1e-9 <= py <= max(y1, y2) + 1e-9:
            return True
        if (y1 > py) != (y2 > py):
            intersection_x = (x2 - x1) * (py - y1) / (y2 - y1) + x1
            if px < intersection_x:
                inside = not inside
        previous = current
    return inside


@dataclass
class AnalysisResult:
    tracked: list[TrackedDetection]
    area_count: int
    area_counts: list[AreaCount]
    area_by_class: dict[str, int]
    line_total: int
    line_forward: int
    line_reverse: int


class TrafficAnalyzer:
    def __init__(self) -> None:
        self.tracker = VehicleTracker()
        self._lock = Lock()
        self._last_update_at: float | None = None

    def reset(self) -> None:
        with self._lock:
            self.tracker.reset()
            self._last_update_at = None

    def process(
        self,
        detections: list[DetectionLike],
        features: set[str],
        areas: list[CountArea],
        line: list[tuple[float, float]],
        width: int,
        height: int,
    ) -> AnalysisResult:
        with self._lock:
            now = monotonic()
            frame_steps = 1.0 if self._last_update_at is None else max(0.5, min((now - self._last_update_at) * 15.0, 8.0))
            self._last_update_at = now
            tracked = self.tracker.update(
                detections,
                line if "line" in features else None,
                width,
                height,
                frame_steps,
            )
            area_by_class: dict[str, int] = {}
            area_count = 0
            area_counts: list[AreaCount] = []
            if "area" in features and areas:
                for area in areas:
                    count = 0
                    by_class: dict[str, int] = {}
                    for item in detections:
                        x1, y1, x2, y2 = item.xyxy
                        center = ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height))
                        if not point_in_area(center, area.polygon):
                            continue
                        count += 1
                        by_class[item.label] = by_class.get(item.label, 0) + 1
                        area_by_class[item.label] = area_by_class.get(item.label, 0) + 1
                    area_count += count
                    area_counts.append(AreaCount(area.id, area.name, count, by_class))
            return AnalysisResult(
                tracked=tracked,
                area_count=area_count,
                area_counts=area_counts,
                area_by_class=area_by_class,
                line_total=self.tracker.line_total if "line" in features else 0,
                line_forward=self.tracker.line_forward if "line" in features else 0,
                line_reverse=self.tracker.line_reverse if "line" in features else 0,
            )
