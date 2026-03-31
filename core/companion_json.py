"""
Load and validate the companion JSON produced by gopro-stitch.

The JSON is the handshake between gopro-stitch and field-vision.
Everything field-vision needs to track the ball is in this file.
"""

from __future__ import annotations

import json
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class CompanionProject:
    """Parsed companion JSON from gopro-stitch."""

    # Raw dict (for any extra fields we don't explicitly parse)
    raw: dict

    # Source JSON path
    json_path: str

    # Video files
    left_video_path: str
    right_video_path: str

    # Timing
    fps: float
    total_frames: int
    frame_offset_frames: int    # right clip is this many frames ahead of left

    # Homography (3×3 numpy array) — maps right-camera px to panoramic canvas px
    homography: np.ndarray

    # Derived from homography
    tx: float   # H[0,2] — horizontal offset of right camera in panoramic space
    ty: float   # H[1,2] — vertical offset of right camera in panoramic space

    # Canvas / video dimensions
    canvas_width: int
    canvas_height: int
    video_width: int
    video_height: int
    crop_offset_x: int
    crop_offset_y: int

    # Seam x in video space — don't split detections across this column
    seam_x: int

    # Field polygon in video space [[x,y], ...] — YOLO restricted to this region
    field_polygon: Optional[list] = None

    # Compute device preferred by the stitching machine (may differ on this machine)
    compute_device: str = "cpu"

    # Side-car files (relative to JSON, may not exist)
    motion_csv: Optional[str] = None
    heatmap_png: Optional[str] = None

    # Camera / calibration info
    camera_profile: Optional[str] = None

    @property
    def json_dir(self) -> Path:
        return Path(self.json_path).parent

    @property
    def motion_csv_path(self) -> Optional[Path]:
        if self.motion_csv:
            return self.json_dir / self.motion_csv
        return None

    @property
    def heatmap_png_path(self) -> Optional[Path]:
        if self.heatmap_png:
            return self.json_dir / self.heatmap_png
        return None

    def missing_files(self) -> list[str]:
        """Return list of required files that don't exist on this machine."""
        missing = []
        for path in [self.left_video_path, self.right_video_path]:
            if path and not Path(path).exists():
                missing.append(path)
        return missing

    def resolve_video_paths(self, search_dir: Optional[str] = None) -> bool:
        """
        Try to find video files relative to the JSON directory or search_dir.
        Returns True if both files are now resolvable.
        """
        search_roots = [self.json_dir]
        if search_dir:
            search_roots.insert(0, Path(search_dir))

        for attr in ("left_video_path", "right_video_path"):
            current = Path(getattr(self, attr))
            if current.exists():
                continue
            # Try just the filename in each search root
            for root in search_roots:
                candidate = root / current.name
                if candidate.exists():
                    setattr(self, attr, str(candidate))
                    break

        return not self.missing_files()


def load_companion_json(json_path: str) -> CompanionProject:
    """
    Parse a gopro-stitch companion JSON file.
    Raises ValueError with a descriptive message if required fields are missing.
    """
    path = Path(json_path)
    if not path.exists():
        raise FileNotFoundError(f"Companion JSON not found: {json_path}")

    with open(path) as f:
        raw = json.load(f)

    def req(key: str):
        if key not in raw:
            raise ValueError(
                f"Companion JSON is missing required field '{key}'.\n"
                f"Re-export from gopro-stitch to regenerate the JSON."
            )
        return raw[key]

    H = np.array(req("homography"), dtype=np.float64)
    if H.shape != (3, 3):
        raise ValueError(f"homography must be 3×3, got {H.shape}")

    return CompanionProject(
        raw=raw,
        json_path=str(path.resolve()),
        left_video_path=req("left_video_path"),
        right_video_path=req("right_video_path"),
        fps=float(req("fps")),
        total_frames=int(raw.get("total_frames", 0)),
        frame_offset_frames=int(raw.get("frame_offset_frames", 0)),
        homography=H,
        tx=float(H[0, 2]),
        ty=float(H[1, 2]),
        canvas_width=int(raw.get("canvas_width",  raw.get("video_width",  3840))),
        canvas_height=int(raw.get("canvas_height", raw.get("video_height", 2160))),
        video_width=int(raw.get("video_width",   req("canvas_width"))),
        video_height=int(raw.get("video_height", req("canvas_height"))),
        crop_offset_x=int(raw.get("crop_offset_x", 0)),
        crop_offset_y=int(raw.get("crop_offset_y", 0)),
        seam_x=int(raw.get("seam_x", raw.get("video_width", 3840) // 2)),
        field_polygon=raw.get("field_polygon"),
        compute_device=raw.get("compute_device", "cpu"),
        motion_csv=raw.get("motion_csv"),
        heatmap_png=raw.get("heatmap_png"),
        camera_profile=raw.get("camera_profile"),
    )
