import sys
import unittest
from pathlib import Path


DEMO_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEMO_DIR))

from app.rtsp import RtspCapturePool, validate_rtsp_source


class RtspTests(unittest.TestCase):
    def test_accepts_rtsp_and_rtsps_urls(self) -> None:
        self.assertEqual(validate_rtsp_source(" rtsp://camera.local/stream "), "rtsp://camera.local/stream")
        self.assertEqual(validate_rtsp_source("rtsps://user:pass@10.0.0.2:7441/live"), "rtsps://user:pass@10.0.0.2:7441/live")

    def test_rejects_non_rtsp_or_incomplete_urls(self) -> None:
        for source in ("", "camera.local/stream", "https://camera.local/stream", "rtsp:///stream"):
            with self.subTest(source=source), self.assertRaises(ValueError):
                validate_rtsp_source(source)

    def test_unknown_stream_id_is_rejected(self) -> None:
        pool = RtspCapturePool()
        with self.assertRaisesRegex(ValueError, "no longer available"):
            pool.read_frame_by_id("unknown")


if __name__ == "__main__":
    unittest.main()
