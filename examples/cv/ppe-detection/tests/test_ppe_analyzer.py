from dataclasses import dataclass
import sys
import unittest
from pathlib import Path


DEMO_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEMO_DIR))

from app.ppe_analyzer import analyze_ppe, parse_area, point_in_area


@dataclass(frozen=True)
class Detection:
    label: str
    xyxy: tuple[float, float, float, float]
    score: float = 0.9


AREA = [(0.1, 0.1), (0.8, 0.1), (0.8, 0.9), (0.1, 0.9)]


class PpeAnalyzerTests(unittest.TestCase):
    def test_area_uses_person_ground_point(self) -> None:
        self.assertTrue(point_in_area((0.5, 0.9), AREA))
        self.assertFalse(point_in_area((0.9, 0.5), AREA))

    def test_person_inside_area_is_compliant_when_required_items_match(self) -> None:
        detections = [
            Detection("Person", (100, 50, 300, 450)),
            Detection("Hardhat", (155, 55, 235, 130)),
            Detection("Safety Vest", (140, 170, 265, 340)),
        ]
        result = analyze_ppe(detections, AREA, ["Hardhat", "Safety Vest"], 500, 500)[0]
        self.assertTrue(result.in_area)
        self.assertTrue(result.compliant)
        self.assertEqual(result.missing, ())

    def test_negative_label_marks_violation(self) -> None:
        detections = [
            Detection("Person", (100, 50, 300, 450)),
            Detection("NO-Hardhat", (155, 55, 235, 130)),
            Detection("Safety Vest", (140, 170, 265, 340)),
        ]
        result = analyze_ppe(detections, AREA, ["Hardhat", "Safety Vest"], 500, 500)[0]
        self.assertFalse(result.compliant)
        self.assertEqual(result.missing, ("Hardhat",))

    def test_person_outside_area_has_no_compliance_status(self) -> None:
        detections = [Detection("Person", (410, 50, 490, 300)), Detection("NO-Hardhat", (425, 55, 470, 100))]
        result = analyze_ppe(detections, AREA, ["Hardhat"], 500, 500)[0]
        self.assertFalse(result.in_area)
        self.assertIsNone(result.compliant)

    def test_stronger_positive_wins_conflicting_model_labels(self) -> None:
        detections = [
            Detection("Person", (100, 50, 300, 450)),
            Detection("Hardhat", (155, 55, 235, 130), 0.91),
            Detection("NO-Hardhat", (155, 55, 235, 130), 0.60),
        ]
        self.assertTrue(analyze_ppe(detections, AREA, ["Hardhat"], 500, 500)[0].compliant)

    def test_one_hardhat_is_not_shared_by_overlapping_people(self) -> None:
        detections = [
            Detection("Person", (80, 50, 280, 450)),
            Detection("Person", (180, 50, 380, 450)),
            Detection("Hardhat", (105, 55, 175, 125)),
        ]
        results = analyze_ppe(detections, AREA, ["Hardhat"], 500, 500)
        self.assertEqual(sum(result.compliant is True for result in results), 1)
        self.assertEqual(sum(result.compliant is False for result in results), 1)

    def test_invalid_area_and_empty_requirements_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_area([{"x": 0, "y": 0}, {"x": 1, "y": 1}])
        with self.assertRaises(ValueError):
            analyze_ppe([], AREA, [], 500, 500)


if __name__ == "__main__":
    unittest.main()
