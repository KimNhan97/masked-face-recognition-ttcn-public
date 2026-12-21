from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


def read_yaml(path: Path) -> dict[str, Any]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError:
        raise ValueError("Invalid YAML configuration") from None
    if not isinstance(data, dict):
        raise ValueError("Expected a YAML mapping")
    return data


class FaceDetectionConfig:
    def __init__(self, config_path: str | os.PathLike[str] | dict[str, Any] | None = None) -> None:
        if isinstance(config_path, dict):
            self.config_path = Path.cwd() / "face_detect_config.yaml"
            self.data = config_path
        else:
            self.config_path = Path(config_path or "face_detect_config.yaml")
            self.data = self._load_config()
        self._validate()

    def _load_config(self) -> dict[str, Any]:
        if not self.config_path.is_absolute():
            self.config_path = (Path.cwd() / self.config_path).resolve()
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file not found: {self.config_path}")

        return read_yaml(self.config_path)

    @property
    def model_path(self) -> Path:
        return self._resolve_path(self.data.get("model") or "yolov11n-face.pt")

    @property
    def source(self) -> Path:
        return self._resolve_path(self.data.get("source"))

    @property
    def source_type(self) -> str:
        suffix = self.source.suffix.lower()
        if suffix in {".avi", ".mp4", ".mov", ".mkv", ".webm"}:
            return "video"
        if suffix in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            return "image"
        raise ValueError("Unsupported local media format")

    @property
    def output_dir(self) -> Path:
        return self._resolve_path(self.data.get("output_dir", "runs/face_demo"))

    @property
    def conf(self) -> float:
        return float(self.data.get("conf", 0.25))

    @property
    def imgsz(self) -> int:
        return int(self.data.get("imgsz", 640))

    @property
    def min_size(self) -> int:
        return int(self.data.get("min_size", 30))

    @property
    def mask_threshold(self) -> float:
        return float(self.data.get("mask_threshold", 0.15))

    @property
    def recognition_backend(self) -> str:
        return str(self.data.get("recognition_backend", "dlib")).strip().lower()

    @property
    def recognition_threshold(self) -> float | None:
        val = self.data.get("recognition_threshold")
        return None if val is None else float(val)

    @property
    def blacklist_dir(self) -> Path:
        return self._resolve_path(self.data.get("blacklist_dir", "references"))

    @property
    def weights_path(self) -> Path | None:
        value = self.data.get("recognition_weights")
        return self._resolve_path(value) if value else None

    def _validate(self) -> None:
        if self.data.get("source_type", self.source_type) != self.source_type:
            raise ValueError("Source format and source_type disagree")
        for path in (self.model_path, self.source, self.weights_path):
            if path is not None and not path.is_file():
                raise FileNotFoundError(path)
        if not self.blacklist_dir.is_dir():
            raise NotADirectoryError(self.blacklist_dir)
        if not 0 <= self.conf <= 1 or min(self.imgsz, self.min_size) <= 0:
            raise ValueError("Invalid detection settings")

    def _resolve_path(self, value: str | os.PathLike[str] | None) -> Path:
        if not value or not isinstance(value, (str, os.PathLike)):
            raise ValueError("Expected a local filesystem path")
        name = os.fspath(value)
        if "://" in name or name.replace(chr(92), "/").startswith("//"):
            raise ValueError("Expected a local filesystem path")
        return (self.config_path.parent / name).resolve()
