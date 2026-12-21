import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import yaml

import face_detect_demo
import run_pipeline_demo
from face_detection_config import FaceDetectionConfig


class LocalMedia(unittest.TestCase):
    def setUp(self):
        console = patch("builtins.print")
        console.start()
        self.addCleanup(console.stop)
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.frame = np.zeros((64, 80, 3), dtype=np.uint8)
        self.gallery = self.root / "references"
        self.gallery.mkdir()
        (self.root / "detector.pt").touch()
        self.config = self.root / "demo.yaml"
        self.data = dict(source="sample.png", model="detector.pt",
                         blacklist_dir="references", output_dir="out")
        cv2.imwrite(str(self.root / "sample.png"), self.frame)

    def configure(self):
        self.config.write_text(yaml.safe_dump(self.data), encoding="utf-8")
        return FaceDetectionConfig(self.config)

    def video(self):
        self.data["source"] = "sample.avi"
        writer = cv2.VideoWriter(str(self.root / self.data["source"]),
                                 cv2.VideoWriter_fourcc(*"MJPG"), 5, (80, 64))
        self.assertTrue(writer.isOpened())
        for _ in range(4):
            writer.write(self.frame)
        writer.release()

    def fake_boxes(self, yolo):
        boxes = yolo.return_value.return_value.__getitem__.return_value.boxes
        boxes.xyxy.cpu.return_value.numpy.return_value = np.array([[2, 2, 49, 50]])
        boxes.conf.cpu.return_value.numpy.return_value = np.array([0.85])

    @patch("face_detector.YOLO")
    def test_image_entry_writes_crop_and_report(self, yolo):
        self.fake_boxes(yolo)
        self.configure()
        face_detect_demo.main(["--config", str(self.config)])
        reports = list((self.root / "out").glob("*.json"))
        self.assertEqual(len(reports), 1)
        report = json.loads(reports[0].read_text())
        self.assertEqual(report["source"], "sample.png")
        self.assertEqual(len(report["results"]), 1)
        self.assertTrue(any((self.root / "out").rglob("*.jpg")))

    @patch("face_detector.YOLO")
    def test_sampled_video_entry_counts_frames_and_rows(self, yolo):
        self.fake_boxes(yolo)
        self.video()
        self.configure()
        run_pipeline_demo.main(["--config", str(self.config), "--samples", "3"])
        out = self.root / "out"
        self.assertEqual(json.loads((out / "frames.json").read_text())["read"], [0, 1, 3])
        with (out / "detections.csv").open() as file:
            rows = list(csv.DictReader(file))
        self.assertEqual([r["frame_index"] for r in rows], ["0", "1", "3"])
        self.assertEqual(json.loads((out / "summary.json").read_text())["faces_detected"], 3)

    @patch("face_detector.YOLO")
    def test_sequential_video_entry(self, yolo):
        self.fake_boxes(yolo)
        self.video()
        self.configure()
        face_detect_demo.main(["--config", str(self.config)])
        report = next((self.root / "out").glob("*.json"))
        self.assertEqual(len(json.loads(report.read_text())["results"]), 4)

    @patch("run_pipeline_demo.cv2.VideoCapture")
    def test_seek_and_decode_failures(self, capture):
        self.video()
        cap = capture.return_value
        cap.get.return_value = 4
        cap.set.side_effect = [True, False, True, True]
        cap.read.side_effect = [(True, self.frame), (False, None), (True, self.frame)]
        detector = MagicMock()
        detector._detect_frame.return_value = []
        detector.blacklist_classifier.similarity_threshold = 0.55
        summary = run_pipeline_demo.run_video_eval(self.configure(), 4, detector)
        self.assertEqual((summary["frames_requested"], summary["frames_sampled"]), (4, 2))
        self.assertEqual(summary["faces_detected"], 0)
        cap.release.assert_called_once()

    def test_only_local_supported_media(self):
        for value in (0, "0", "file://elsewhere/example.jpg", "sample.m3u8", "//share/sample.avi"):
            self.data["source"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.configure()

    def test_missing_resources(self):
        for field, name in (("model", "absent.pt"), ("source", "absent.jpg"),
                            ("blacklist_dir", "missing"), ("recognition_weights", "missing.pth")):
            with self.subTest(field=field), patch.dict(self.data, {field: name}):
                with self.assertRaises((FileNotFoundError, NotADirectoryError)):
                    self.configure()

    def test_media_type_mismatch(self):
        self.data["source_type"] = "video"
        with self.assertRaises(ValueError):
            self.configure()

    def test_invalid_yaml(self):
        for raw in ("[", "[]", ""):
            self.config.write_text(raw)
            with self.assertRaises(ValueError):
                FaceDetectionConfig(self.config)
