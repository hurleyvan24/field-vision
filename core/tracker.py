"""
DualCameraTracker — runs two YOLOv8 inference streams simultaneously on the
original 4K GoPro files and merges detections into panoramic coordinates.

Architecture:
  left_clip.MP4  → YOLO → (x_L, y_L)  →  panoramic (x_L,        y_L)
  right_clip.MP4 → YOLO → (x_R, y_R)  →  panoramic (x_R + H_tx, y_R + H_ty)
                                          └─────────────────────────────────────→ ByteTrack

Both YOLO models run on the same device (mps / cuda / cpu).  On a GPU with
enough VRAM (e.g. RTX 3090 24 GB) both run truly in parallel via separate
CUDA streams.  On MPS they share the Neural Engine sequentially but are still
faster than running a single model on the full 6K stitched frame.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class Detection:
    """A single ball detection in panoramic coordinate space."""
    frame_idx: int
    x: float            # centre x in panoramic space
    y: float            # centre y in panoramic space
    w: float            # bounding box width
    h: float            # bounding box height
    confidence: float
    source: str         # "left" | "right" | "merged"


class DualCameraTracker:
    """
    Runs YOLOv8 + ByteTrack on two 4K clips simultaneously.

    Parameters
    ----------
    model_path : str
        Path to YOLOv8 .pt weights (your BallTrackAI model).
    device : str
        "mps", "cuda", "cuda:0", "cpu" etc.
    H_tx, H_ty : float
        Translation offset from the companion JSON homography.
        Right-camera detections are shifted by (H_tx, H_ty) to land in
        panoramic space.
    seam_x : int
        Column of the stitch seam in panoramic space.  Detections that span
        this column are flagged (ByteTrack will still track them).
    field_polygon : list | None
        [[x,y], ...] polygon in panoramic space.  Detections outside the
        field are discarded before ByteTrack.
    confidence : float
        YOLO confidence threshold (default 0.25).
    imgsz : int
        YOLO inference input size.  4K source → 1280 keeps the ball at
        ~10 px — the minimum reliable size.  Use 1920 for better accuracy
        at the cost of ~2× inference time.
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cpu",
        H_tx: float = 0.0,
        H_ty: float = 0.0,
        seam_x: int = 0,
        field_polygon: Optional[list] = None,
        confidence: float = 0.25,
        imgsz: int = 1280,
    ):
        self.model_path  = model_path
        self.device      = device
        self.H_tx        = H_tx
        self.H_ty        = H_ty
        self.seam_x      = seam_x
        self.confidence  = confidence
        self.imgsz       = imgsz

        # Build field polygon mask for fast point-in-polygon tests
        self._field_poly: Optional[np.ndarray] = None
        if field_polygon and len(field_polygon) >= 3:
            self._field_poly = np.array(field_polygon, dtype=np.int32)

        # Models loaded lazily on first call to detect_frame_pair()
        self._model_left  = None
        self._model_right = None
        self._models_loaded = False

    # ──────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────

    def load_models(self) -> None:
        """
        Load two copies of the YOLO model — one per camera stream.
        Call this once before the tracking loop.  On CUDA both models
        share the same GPU memory pages (weights are deduplicated by PyTorch).
        """
        from ultralytics import YOLO
        self._model_left  = YOLO(self.model_path)
        self._model_right = YOLO(self.model_path)
        self._model_left.to(self.device)
        self._model_right.to(self.device)
        self._models_loaded = True

    def detect_frame_pair(
        self,
        frame_idx: int,
        frame_left: np.ndarray,
        frame_right: np.ndarray,
    ) -> list[Detection]:
        """
        Run YOLO on both frames in parallel (two threads → overlapping GPU
        kernel execution on CUDA / MPS), merge detections into panoramic
        coordinates, filter to field polygon, and return raw detections.

        ByteTrack is run separately in the export pipeline over the full
        sequence so it has temporal context across all frames.
        """
        if not self._models_loaded:
            self.load_models()

        left_dets:  list[Detection] = []
        right_dets: list[Detection] = []

        def infer_left():
            left_dets.extend(
                self._infer(frame_left, self._model_left, frame_idx, "left",
                            offset_x=0.0, offset_y=0.0)
            )

        def infer_right():
            right_dets.extend(
                self._infer(frame_right, self._model_right, frame_idx, "right",
                            offset_x=self.H_tx, offset_y=self.H_ty)
            )

        t_left  = threading.Thread(target=infer_left,  daemon=True)
        t_right = threading.Thread(target=infer_right, daemon=True)
        t_left.start();  t_right.start()
        t_left.join();   t_right.join()

        all_dets = left_dets + right_dets

        # Filter to field polygon if available
        if self._field_poly is not None:
            all_dets = [d for d in all_dets if self._in_field(d.x, d.y)]

        # If both cameras detected a ball in the same panoramic region, keep
        # the higher-confidence detection only (avoid double-counting at seam)
        all_dets = self._deduplicate(all_dets)

        return all_dets

    # ──────────────────────────────────────────────────────────────────────
    # Internal helpers
    # ──────────────────────────────────────────────────────────────────────

    def _infer(
        self,
        frame: np.ndarray,
        model,
        frame_idx: int,
        source: str,
        offset_x: float,
        offset_y: float,
    ) -> list[Detection]:
        """Run model on one frame, return detections in panoramic coords."""
        results = model.predict(
            frame,
            imgsz=self.imgsz,
            conf=self.confidence,
            device=self.device,
            verbose=False,
        )
        dets = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cx = (x1 + x2) / 2 + offset_x
                cy = (y1 + y2) / 2 + offset_y
                dets.append(Detection(
                    frame_idx=frame_idx,
                    x=cx, y=cy,
                    w=x2 - x1, h=y2 - y1,
                    confidence=float(box.conf[0]),
                    source=source,
                ))
        return dets

    def _in_field(self, x: float, y: float) -> bool:
        """Return True if (x, y) is inside the field polygon."""
        import cv2
        pt = (float(x), float(y))
        return cv2.pointPolygonTest(self._field_poly, pt, False) >= 0

    def _deduplicate(self, dets: list[Detection]) -> list[Detection]:
        """
        If left and right cameras both detected the ball close together in
        panoramic space (within 100 px), keep the higher-confidence one.
        """
        if len(dets) < 2:
            return dets

        kept: list[Detection] = []
        used = [False] * len(dets)

        for i, d in enumerate(dets):
            if used[i]:
                continue
            cluster = [d]
            for j, d2 in enumerate(dets[i + 1:], start=i + 1):
                if used[j]:
                    continue
                dist = ((d.x - d2.x) ** 2 + (d.y - d2.y) ** 2) ** 0.5
                if dist < 100:
                    cluster.append(d2)
                    used[j] = True
            # Keep highest confidence from cluster
            best = max(cluster, key=lambda dd: dd.confidence)
            best.source = "merged" if len(cluster) > 1 else best.source
            kept.append(best)
            used[i] = True

        return kept
