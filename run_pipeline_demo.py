from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")

import cv2
import psutil

from face_detection_config import FaceDetectionConfig
from face_detector import FaceDetector


def run_video_eval(cfg: FaceDetectionConfig, sample_count: int = 15,
                   detector: FaceDetector | None = None) -> dict[str, Any]:
    """Sample distinct positions and record only frames successfully decoded."""
    if cfg.source_type != "video" or sample_count <= 0:
        raise ValueError("Expected a local video and a positive sample count")
    detector = detector if detector is not None else FaceDetector(cfg)
    video_path = cfg.source
    out_dir = cfg.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0 or sample_count <= 0:
        cap.release()
        raise ValueError("Expected positive frame and sample counts")
    indices = sorted(set(int(i * (total_frames - 1) / max(1, sample_count - 1)) for i in range(sample_count)))
    proc = psutil.Process(os.getpid())
    proc.cpu_percent(interval=None)
    t_start = time.perf_counter()

    records: list[dict[str, Any]] = []
    sampled = []
    try:
        for fi in indices:
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, fi):
                continue
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            sampled.append(fi)
            dets = detector._detect_frame(frame, frame_index=fi, source_type="video")
            for d in dets:
                records.append({
                    "frame_index": fi,
                    "bbox": str(d.bbox),
                    "det_conf": d.metadata.get("confidence"),
                    "mask_status": d.mask_status,
                    "blacklist_status": d.blacklist_status,
                    "matched_identity": d.metadata.get("matched_identity"),
                    "match_score": d.metadata.get("match_score"),
                })

    finally:
        cap.release()
    elapsed = time.perf_counter() - t_start
    cpu_pct = proc.cpu_percent(interval=None)
    rss_mb = proc.memory_info().rss / (1024 * 1024)
    (out_dir / "frames.json").write_text(
        json.dumps({"requested": indices, "read": sampled}), encoding="utf-8")
    fields = ["frame_index", "bbox", "det_conf", "mask_status", "blacklist_status",
              "matched_identity", "match_score"]
    with (out_dir / "detections.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    summary = {
        "backend": cfg.recognition_backend,
        "threshold": detector.blacklist_classifier.similarity_threshold,
        "frames_requested": len(indices), "frames_sampled": len(sampled),
        "faces_detected": len(records),
        "blacklist_hits": sum(row["blacklist_status"] == "blacklist" for row in records),
        "elapsed_sec": elapsed, "pipeline_fps": len(sampled) / elapsed if elapsed else 0,
        "rss_mib": rss_mb, "cpu_pct": cpu_pct,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="Sample frames from a local video")
    parser.add_argument("--config", default="face_detect_config.yaml")
    parser.add_argument("--samples", type=int, default=15)
    args = parser.parse_args(argv)
    print(json.dumps(run_video_eval(FaceDetectionConfig(args.config), args.samples), indent=2))


if __name__ == "__main__":
    main()
