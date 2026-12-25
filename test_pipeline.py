import unittest
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory

from main import bounds, smooth, LABELS
from fetch_models import verify


class PipelineTests(unittest.TestCase):
    def test_label_order(self):
        self.assertEqual(LABELS[0], "angry")
        self.assertEqual(LABELS[3:5], ("happy", "neutral"))
        self.assertEqual(LABELS[6], "surprised")

    def test_no_majority(self):
        history = deque(maxlen=5)
        for name in ("happy", "happy", "sad", "sad"):
            smooth(history, name, 60)
        self.assertEqual(smooth(history, "neutral", 48), ("neutral", 48))

    def test_recent_scores_only(self):
        history = deque(maxlen=5)
        for name, value in zip("aaaaababab", range(10, 110, 10)):
            result = smooth(history, name, value)
        self.assertEqual(result, ("b", 80.0))

    def test_clip_edges(self):
        self.assertEqual(bounds([0, 0, 50, 50], 100, 100), (0, 0, 60, 60))
        self.assertEqual(bounds([50, 50, 50, 50], 100, 100), (40, 40, 100, 100))

    def test_small_crop(self):
        self.assertIsNone(bounds([1, 1, 15, 15], 640, 480))

    def test_reject_invalid_file(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "sample.onnx"
            path.write_bytes(b"Not a model")
            with self.assertRaises(ValueError):
                verify(path, "0" * 64)


if __name__ == "__main__":
    unittest.main()
