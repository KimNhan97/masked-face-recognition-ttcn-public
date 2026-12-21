from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blacklist_classifier import BlacklistClassifier


class TestBlacklistClassifier(unittest.TestCase):
    def test_blacklist_classifier_matches_reference_image(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            reference = np.zeros((80, 80, 3), dtype=np.uint8)
            cv2.rectangle(reference, (20, 20), (60, 60), (255, 255, 255), -1)
            ref_path = tmp_path / "person_a.jpg"
            cv2.imwrite(str(ref_path), reference)

            classifier = BlacklistClassifier(blacklist_dir=tmp_path, similarity_threshold=0.92)
            self.assertEqual(classifier.classify_image(reference), "blacklist")
