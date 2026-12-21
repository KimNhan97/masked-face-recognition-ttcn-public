from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import face_recognition
import numpy as np

from blacklist_classifier import BlacklistClassifier

from face_detection_config import FaceDetectionConfig

from ultralytics import YOLO


@dataclass
class FaceDetectionResult:
    crop_image: np.ndarray
    bbox: tuple[int, int, int, int]
    source_type: str
    index: int
    frame_index: int | None = None
    source_path: Path | None = None
    save_path: Path | None = None
    original_save_path: Path | None = None
    mask_status: str | None = None
    blacklist_status: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class FaceDetector:
    def __init__(self, config: FaceDetectionConfig) -> None:
        self.config = config
        self.model_path = config.model_path
        self.source = config.source
        self.source_type = config.source_type
        self.output_dir = config.output_dir
        self.conf = config.conf
        self.imgsz = config.imgsz
        self.min_size = config.min_size
        self.model = YOLO(str(self.model_path))
        self.results: list[FaceDetectionResult] = []
        self.last_report_path: Path | None = None
        self.blacklist_classifier = BlacklistClassifier(
            blacklist_dir=config.blacklist_dir,
            similarity_threshold=config.recognition_threshold,
            backend=config.recognition_backend,
            weights_path=config.weights_path,
        )

    def detect(self) -> list[FaceDetectionResult]:
        self.results = []
        if self.source_type == "image":
            self._detect_from_image()
        else:
            self._detect_from_video()
        return self.results

    def get_result(self, index: int) -> FaceDetectionResult | None:
        if 0 <= index < len(self.results):
            return self.results[index]
        return None

    def get_results(self) -> list[FaceDetectionResult]:
        return list(self.results)

    def run(self, output_dir: str | os.PathLike[str] | None = None, report_path: str | os.PathLike[str] | None = None) -> tuple[list[FaceDetectionResult], list[Path]]:
        self.detect()
        saved_paths = self.save_results(output_dir)
        self.last_report_path = self.save_results_report(report_path)
        return self.get_results(), saved_paths

    def save_results(self, output_dir: str | os.PathLike[str] | None = None) -> list[Path]:
        save_dir = Path(output_dir or self.output_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        saved_paths: list[Path] = []
        for idx, result in enumerate(self.results, start=1):
            file_name = self._build_file_name(result, idx)
            save_path = save_dir / file_name
            cv2.imwrite(str(save_path), result.crop_image)
            result.save_path = save_path
            saved_paths.append(save_path)
        return saved_paths

    def save_results_report(self, report_path: str | os.PathLike[str] | None = None) -> Path:
        save_path = Path(report_path or (self.output_dir / "face_detection_results.json"))
        save_path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "source": self.source.name,
            "source_type": self.source_type,
            "total_results": len(self.results),
            "results": [
                {
                    "index": result.index,
                    "bbox": list(result.bbox),
                    "frame_index": result.frame_index,
                    "source_type": result.source_type,
                    "save_path": str(result.save_path) if result.save_path is not None else None,
                    "original_save_path": str(result.original_save_path) if result.original_save_path is not None else None,
                    "mask_status": result.mask_status,
                    "blacklist_status": result.blacklist_status,
                    "metadata": result.metadata,
                }
                for result in self.results
            ],
        }

        save_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        self.last_report_path = save_path
        return save_path

    def _detect_from_image(self) -> None:
        image = cv2.imread(str(self.source))
        if image is None:
            raise FileNotFoundError(f"Cannot read image: {self.source}")

        self.results.extend(self._detect_frame(image, frame_index=None, source_type="image"))

    def _detect_from_video(self) -> None:
        cap = cv2.VideoCapture(str(self.source))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {self.source}")

        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame_idx += 1
            self.results.extend(self._detect_frame(frame, frame_index=frame_idx, source_type="video"))

        cap.release()

    def _detect_frame(self, frame: np.ndarray, frame_index: int | None = None, source_type: str | None = None) -> list[FaceDetectionResult]:
        results = self.model(frame, conf=self.conf, imgsz=self.imgsz, stream=False, verbose=False)[0]
        boxes = results.boxes.xyxy.cpu().numpy()
        confs = results.boxes.conf.cpu().numpy() if results.boxes.conf is not None else []
        fh, fw = frame.shape[:2]
        detections: list[FaceDetectionResult] = []

        for idx, box in enumerate(boxes):
            x1, y1, x2, y2 = map(int, box[:4])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(fw, x2), min(fh, y2)
            face_crop = frame[y1:y2, x1:x2]
            if face_crop.size == 0:
                continue

            h, w = face_crop.shape[:2]
            if w < self.min_size or h < self.min_size:
                continue

            mask_status = self._detect_mask_status(face_crop)
            blacklist_status, matched_id, match_score = self.blacklist_classifier.identify_image(face_crop)
            det_conf = float(confs[idx]) if idx < len(confs) else None

            detections.append(
                FaceDetectionResult(
                    crop_image=face_crop,
                    bbox=(x1, y1, x2, y2),
                    source_type=source_type or self.source_type,
                    index=len(self.results) + len(detections) + 1,
                    frame_index=frame_index,
                    source_path=self.source,
                    mask_status=mask_status,
                    blacklist_status=blacklist_status,
                    metadata={
                        "confidence": round(det_conf, 4) if det_conf is not None else None,
                        "mask_status": mask_status,
                        "blacklist_status": blacklist_status,
                        "matched_identity": matched_id,
                        "match_score": round(match_score, 4) if match_score is not None else None,
                        "recognition_backend": self.blacklist_classifier.backend,
                    },
                )
            )

        return detections

    def _detect_mask_status(self, face_crop: np.ndarray) -> str:
        if face_crop is None or face_crop.size == 0:
            return "unknown"

        h, w = face_crop.shape[:2]
        if h < 20 or w < 20:
            return "unknown"

        lower_face = face_crop[int(h * 0.35) : int(h * 0.85), int(w * 0.15) : int(w * 0.85)]
        if lower_face.size == 0:
            lower_face = face_crop

        try:
            rgb_crop = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
            landmarks_list = face_recognition.face_landmarks(rgb_crop)
            if landmarks_list:
                landmarks = landmarks_list[0]
                has_mouth = bool(landmarks.get("top_lip") or landmarks.get("bottom_lip") or landmarks.get("mouth"))
                has_nose = bool(landmarks.get("nose_bridge") or landmarks.get("nose_tip"))
                if has_mouth or has_nose:
                    return "no_mask"
                return "mask"
        except Exception:
            pass

        try:
            ycrcb = cv2.cvtColor(lower_face, cv2.COLOR_BGR2YCrCb)
        except cv2.error:
            return "unknown"

        cr = ycrcb[:, :, 1]
        cb = ycrcb[:, :, 2]
        skin_mask = ((cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127))
        skin_ratio = float(np.count_nonzero(skin_mask)) / float(skin_mask.size)

        if skin_ratio < self.config.mask_threshold:
            return "mask"
        if skin_ratio > 0.3:
            return "no_mask"
        return "unknown"

    def _build_file_name(self, result: FaceDetectionResult, idx: int) -> str:
        if result.source_type == "video" and result.frame_index is not None:
            return f"frame_{result.frame_index:05d}_face_{idx:02d}.jpg"
        return f"face_{idx:02d}.jpg"
