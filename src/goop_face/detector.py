"""Client-side face detection and alignment.

This module runs locally and returns detected/aligned face crops to the
caller. It does not perform network I/O itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class DetectedFace:
    """A detected face with bounding box and landmarks."""

    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2
    confidence: float
    landmarks: np.ndarray | None
    aligned: np.ndarray  # 112x112 aligned face crop


class FaceDetector:
    """Face detection and alignment using InsightFace.

    Detection and alignment happen client-side. This class returns bounding
    boxes and aligned crops to the caller; whether image data is later sent
    elsewhere depends on the calling code.
    """

    def __init__(self, min_face_size: int = 30, det_thresh: float = 0.5):
        self._min_face_size = min_face_size
        self._det_thresh = det_thresh
        self._app = None

    def _ensure_model(self):
        if self._app is not None:
            return
        from insightface.app import FaceAnalysis

        self._app = FaceAnalysis(
            name="buffalo_sc",
            allowed_modules=["detection"],
            providers=["CPUExecutionProvider"],
        )
        self._app.prepare(ctx_id=-1, det_size=(640, 640), det_thresh=self._det_thresh)

    def detect(self, image_path: str | Path) -> list[DetectedFace]:
        """Detect faces in an image.

        Args:
            image_path: Path to the image file.

        Returns:
            List of detected faces with bounding boxes and aligned crops.
        """
        self._ensure_model()
        assert self._app is not None
        img = np.array(Image.open(image_path).convert("RGB"))
        faces = self._app.get(img)

        results = []
        for face in faces:
            raw = [int(v) for v in face.bbox]
            x1, y1, x2, y2 = raw[0], raw[1], raw[2], raw[3]
            if (x2 - x1) < self._min_face_size or (y2 - y1) < self._min_face_size:
                continue

            # Crop and resize to 112x112 for the backend
            crop = img[y1:y2, x1:x2]
            aligned = np.array(Image.fromarray(crop).resize((112, 112), Image.Resampling.LANCZOS))

            results.append(
                DetectedFace(
                    bbox=(x1, y1, x2, y2),
                    confidence=float(face.det_score),
                    landmarks=getattr(face, "landmark_2d_106", None),
                    aligned=aligned,
                )
            )

        return results

    def has_face(self, image_path: str | Path) -> bool:
        """Quick check: does the image contain at least one face?"""
        return len(self.detect(image_path)) > 0
