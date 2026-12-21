from __future__ import annotations

import builtins
import importlib.util
import math
import os
import sys
from pathlib import Path
from typing import Any

import cv2
import face_recognition
import numpy as np
import torch
import torch.nn as nn


class BlacklistClassifier:
    """Watchlist face classifier supporting dlib (128-D) and masked-face PyTorch backbones (512-D)."""

    SUPPORTED_BACKENDS = ("dlib", "kd_maskinv", "focusface", "elasticface")

    def __init__(
        self,
        blacklist_dir: str | os.PathLike[str] | None = None,
        similarity_threshold: float | None = None,
        model_name: str = "hog",
        backend: str = "dlib",
        weights_path: str | os.PathLike[str] | None = None,
        device: str | None = None,
    ) -> None:
        self.backend = backend.lower().strip()
        if self.backend not in self.SUPPORTED_BACKENDS:
            raise ValueError(f"Unsupported backend '{backend}'. Expected one of {self.SUPPORTED_BACKENDS}")

        self.model_name = model_name
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        # For dlib, similarity_threshold is an L2 distance upper bound (<= 0.55).
        # For 512-D cosine backbones, similarity_threshold is a cosine similarity lower bound (>= 0.35).
        if similarity_threshold is None:
            self.similarity_threshold = 0.55 if self.backend == "dlib" else 0.35
        else:
            self.similarity_threshold = float(similarity_threshold)

        self.blacklist_dir = Path(blacklist_dir or "references").resolve()
        if not self.blacklist_dir.is_dir():
            raise NotADirectoryError(self.blacklist_dir)
        self._torch_model: Any = None
        if self.backend != "dlib":
            self._torch_model = self._load_torch_backend(weights_path)

        self._templates: list[tuple[str, np.ndarray | None, np.ndarray]] = []
        self._load_templates()

    def _load_iresnet100_from_repo(self, repo_dir: Path, alias: str) -> Any:
        saved_path = list(sys.path)
        saved_utils = sys.modules.pop("utils", None)
        try:
            sys.path.insert(0, str(repo_dir))
            spec = importlib.util.spec_from_file_location(alias, repo_dir / "backbones" / "iresnet.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod.iresnet100
        finally:
            sys.path = saved_path
            if saved_utils is not None:
                sys.modules["utils"] = saved_utils
            else:
                sys.modules.pop("utils", None)

    def _load_torch_backend(self, weights_path: str | os.PathLike[str] | None = None) -> nn.Module:
        root = Path(__file__).resolve().parent
        if self.backend == "kd_maskinv":
            kd_dir = root / "masked-face-recognition-kd"
            iresnet_cls = self._load_iresnet100_from_repo(kd_dir, "kd_iresnet_runtime")
            ckpt = Path(weights_path) if weights_path else (kd_dir / "weights" / "MaskInvHG_backbone.pth")
            if not ckpt.exists():
                raise FileNotFoundError(f"Missing weights file: {ckpt}")
            net = iresnet_cls(num_features=512)
            net.load_state_dict(torch.load(ckpt, map_location=self.device, weights_only=True))
            net.to(self.device).eval()
            return net

        if self.backend == "elasticface":
            ef_dir = root / "ElasticFace"
            iresnet_cls = self._load_iresnet100_from_repo(ef_dir, "ef_iresnet_runtime")
            ckpt = Path(weights_path) if weights_path else (ef_dir / "weights" / "ElasticFaceArcAug_backbone.pth")
            if not ckpt.exists():
                raise FileNotFoundError(f"Missing weights file: {ckpt}")
            net = iresnet_cls(num_features=512)
            net.load_state_dict(torch.load(ckpt, map_location=self.device, weights_only=True))
            net.to(self.device).eval()
            return net

        ff_dir = root / "FocusFace"
        builtins.math = math
        builtins.torch = torch
        builtins.nn = nn
        builtins.Parameter = nn.Parameter
        spec = importlib.util.spec_from_file_location("focusface_model_runtime", ff_dir / "model.py")
        if str(ff_dir) not in sys.path:
            sys.path.insert(0, str(ff_dir))
        ff_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ff_mod)

        ckpt = Path(weights_path) if weights_path else (ff_dir / "weights" / "focus_face_w_pretrained.mdl")
        if not ckpt.exists():
            raise FileNotFoundError(f"Missing weights file: {ckpt}")
        net = ff_mod.FocusFace(identities=85742)
        net.load_state_dict(torch.load(ckpt, map_location=self.device, weights_only=True))
        net.to(self.device).eval()
        return net

    def extract_embedding(self, bgr_image: np.ndarray, allow_full_crop_fallback: bool = True) -> np.ndarray | None:
        """Extract a face embedding from a BGR image (128-D for dlib, L2-normalized 512-D for PyTorch)."""
        if bgr_image is None or bgr_image.size == 0:
            return None

        rgb_img = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        if self.backend == "dlib":
            encodings = face_recognition.face_encodings(rgb_img, num_jitters=1)
            if not encodings and allow_full_crop_fallback:
                h, w, _ = rgb_img.shape
                encodings = face_recognition.face_encodings(rgb_img, known_face_locations=[(0, w, h, 0)])
            return np.asarray(encodings[0], dtype=np.float32) if encodings else None

        resized = cv2.resize(rgb_img, (112, 112), interpolation=cv2.INTER_LINEAR)
        arr = (resized.astype(np.float32) / 255.0 - 0.5) / 0.5
        tensor = torch.from_numpy(np.transpose(arr, (2, 0, 1))).unsqueeze(0).to(self.device)
        with torch.no_grad():
            if self.backend == "focusface":
                _, feat, _, _ = self._torch_model(tensor, inference=True)
            else:
                feat = self._torch_model(tensor)
        vec = feat.detach().cpu().numpy().flatten().astype(np.float32)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-12 else None

    def _crop_template_face(self, bgr_image: np.ndarray) -> np.ndarray:
        """Crop the primary face when a template image contains full-scene background."""
        rgb_img = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        locs = face_recognition.face_locations(rgb_img)
        if locs:
            # Pick the largest detected face box (top, right, bottom, left)
            top, right, bottom, left = max(locs, key=lambda b: (b[2] - b[0]) * (b[1] - b[3]))
            h, w = bgr_image.shape[:2]
            top = max(0, top)
            left = max(0, left)
            bottom = min(h, bottom)
            right = min(w, right)
            if bottom > top and right > left:
                return bgr_image[top:bottom, left:right]
        return bgr_image

    def _load_templates(self) -> None:
        if not self.blacklist_dir.exists():
            return

        supported_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

        for image_path in sorted(self.blacklist_dir.iterdir()):
            if not image_path.is_file() or image_path.suffix.lower() not in supported_suffixes:
                continue

            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                continue

            face_crop = self._crop_template_face(image)
            rgb_img = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
            template_encoding = self.extract_embedding(face_crop, allow_full_crop_fallback=True)
            if template_encoding is not None:
                self._templates.append((image_path.stem, template_encoding, rgb_img))



    def identify_image(self, image: np.ndarray) -> tuple[str, str | None, float | None]:
        """Return (status, matched_identity, score) where score is L2 distance (dlib) or cosine similarity (512-D)."""
        if image is None or not self._templates:
            return "non_blacklist", None, None

        target_encoding = self.extract_embedding(image, allow_full_crop_fallback=True)
        if target_encoding is not None:
            best_name: str | None = None
            best_score: float | None = None
            for name, template_encoding, _ in self._templates:
                if template_encoding is None:
                    continue
                if self.backend == "dlib":
                    dist = float(face_recognition.face_distance([template_encoding], target_encoding)[0])
                    if best_score is None or dist < best_score:
                        best_score = dist
                        best_name = name
                else:
                    sim = float(np.dot(template_encoding, target_encoding))
                    if best_score is None or sim > best_score:
                        best_score = sim
                        best_name = name

            if best_score is not None:
                matched = (
                    best_score <= self.similarity_threshold
                    if self.backend == "dlib"
                    else best_score >= self.similarity_threshold
                )
                if matched:
                    return "blacklist", best_name, best_score
                return "non_blacklist", best_name, best_score

        # A histogram is not evidence of identity. Fail closed without embeddings.
        return "non_blacklist", None, None

    def classify_image(self, image: np.ndarray) -> str:
        status, _, _ = self.identify_image(image)
        return status

    def classify_path(self, image_path: str | os.PathLike[str]) -> str:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        return self.classify_image(image)

    def save_blacklist_template(self, image: np.ndarray, name: str) -> Path:
        out_path = self.blacklist_dir / f"{name}.jpg"
        cv2.imwrite(str(out_path), image)

        rgb_img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        template_encoding = self.extract_embedding(image, allow_full_crop_fallback=True)
        self._templates.append((name, template_encoding, rgb_img))
        return out_path

    def is_blacklist(self, image: np.ndarray) -> bool:
        return self.classify_image(image) == "blacklist"
