"""
Export pipeline — reads left + right 4K clips frame by frame, runs
DualCameraTracker, feeds detections to ByteTrack, smooths with
VirtualCamera, and writes the 4K crop to disk via FFmpeg.
"""

from __future__ import annotations

import subprocess
import threading
from typing import Optional, Callable
import numpy as np
import cv2

from core.companion_json import CompanionProject
from core.tracker import DualCameraTracker, Detection
from core.virtual_camera import VirtualCamera, CropWindow


OUTPUT_W = 3840
OUTPUT_H = 2160


def _open_reader(path: str, start_sec: float, fps: float,
                 width: int, height: int) -> subprocess.Popen:
    cmd = [
        "ffmpeg", "-loglevel", "error",
        "-ss", str(start_sec),
        "-i", path,
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-vf", f"scale={width}:{height}",
        "-vsync", "0", "pipe:1",
    ]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=width * height * 3)


def _open_writer(path: str, fps: float, width: int, height: int,
                 encoder: str, encoder_flags: list[str]) -> subprocess.Popen:
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}", "-r", str(fps),
        "-i", "pipe:0",
        "-c:v", encoder,
        *encoder_flags,
        "-pix_fmt", "yuv420p",
        path,
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def _read_frame(proc: subprocess.Popen, w: int, h: int) -> Optional[np.ndarray]:
    raw = proc.stdout.read(w * h * 3)
    if len(raw) < w * h * 3:
        return None
    return np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3)).copy()


class ExportPipeline:
    """
    Full field-vision export: dual YOLO → ByteTrack → Kalman crop → MP4.

    Parameters
    ----------
    project : CompanionProject
        Loaded companion JSON from gopro-stitch.
    model_path : str
        Path to YOLOv8 .pt model weights.
    output_path : str
        Destination MP4 file.
    device : str
        Compute device override. Defaults to project.compute_device.
    encoder : str | None
        FFmpeg encoder. Auto-detected if None.
    encoder_flags : list | None
        Extra FFmpeg flags. Auto-detected if None.
    confidence : float
        YOLO detection confidence threshold.
    imgsz : int
        YOLO input image size (px). 1280 recommended for 4K source.
    on_progress : callable | None
        Called with (frame_idx, total_frames) every 30 frames.
    on_fps : callable | None
        Called with (fps: float) every 30 frames.
    """

    def __init__(
        self,
        project: CompanionProject,
        model_path: str,
        output_path: str,
        device: Optional[str] = None,
        encoder: Optional[str] = None,
        encoder_flags: Optional[list[str]] = None,
        confidence: float = 0.25,
        imgsz: int = 1280,
        on_progress: Optional[Callable] = None,
        on_fps: Optional[Callable] = None,
    ):
        self.project      = project
        self.model_path   = model_path
        self.output_path  = output_path
        self.device       = device or project.compute_device
        self.confidence   = confidence
        self.imgsz        = imgsz
        self.on_progress  = on_progress
        self.on_fps       = on_fps
        self._cancelled   = False

        # Resolve encoder
        if encoder is None:
            encoder, encoder_flags = self._detect_encoder()
        self.encoder       = encoder
        self.encoder_flags = encoder_flags or []

    def cancel(self):
        self._cancelled = True

    def run(self) -> str:
        """
        Run the full pipeline.  Returns output_path on success.
        Raises on error.
        """
        import time
        proj = self.project

        # Sync offsets — right clip starts frame_offset_frames later
        fps      = proj.fps
        left_ss  = 0.0
        right_ss = proj.frame_offset_frames / fps if proj.frame_offset_frames > 0 else 0.0

        W = proj.video_width
        H = proj.video_height

        tracker = DualCameraTracker(
            model_path=self.model_path,
            device=self.device,
            H_tx=proj.tx,
            H_ty=proj.ty,
            seam_x=proj.seam_x,
            field_polygon=proj.field_polygon,
            confidence=self.confidence,
            imgsz=self.imgsz,
        )
        tracker.load_models()

        vcam = VirtualCamera(
            panoramic_w=proj.video_width,
            panoramic_h=proj.video_height,
        )

        # ByteTrack is managed inside ultralytics — we use model.track()
        # instead of model.predict() so ByteTrack state persists across frames.
        # For dual-camera we run predict() on both then feed merged detections
        # to a shared ByteTracker.  Full implementation in Phase 2.
        # For now we use the highest-confidence single detection per frame.

        reader_l = _open_reader(proj.left_video_path,  left_ss,  fps, W, H)
        reader_r = _open_reader(proj.right_video_path, right_ss, fps, W, H)
        writer   = _open_writer(
            self.output_path, fps, OUTPUT_W, OUTPUT_H,
            self.encoder, self.encoder_flags,
        )

        frame_idx = 0
        t_start   = time.time()
        prev_ball: Optional[Detection] = None

        try:
            while not self._cancelled:
                fl = _read_frame(reader_l, W, H)
                fr = _read_frame(reader_r, W, H)
                if fl is None or fr is None:
                    break

                # Detect ball in both cameras
                dets = tracker.detect_frame_pair(frame_idx, fl, fr)

                ball: Optional[Detection] = None
                if dets:
                    ball = max(dets, key=lambda d: d.confidence)

                # Compute velocity from prev frame
                vx = vy = 0.0
                if ball and prev_ball:
                    vx = ball.x - prev_ball.x
                    vy = ball.y - prev_ball.y

                # Virtual camera crop
                crop = vcam.update(
                    ball.x if ball else None,
                    ball.y if ball else None,
                    vx, vy,
                )

                # We need the stitched panoramic frame to crop from.
                # For now we composite left + right into panoramic on-the-fly.
                # Phase 2 will use pre-stitched frames or the panoramic video.
                panoramic = self._composite(fl, fr, proj, W, H)
                out_frame = panoramic[
                    crop.y: crop.y + crop.h,
                    crop.x: crop.x + crop.w,
                ]
                out_frame = cv2.resize(out_frame, (OUTPUT_W, OUTPUT_H))
                writer.stdin.write(out_frame.tobytes())

                prev_ball = ball
                frame_idx += 1

                if frame_idx % 30 == 0:
                    if self.on_progress:
                        self.on_progress(frame_idx, proj.total_frames)
                    if self.on_fps:
                        elapsed = time.time() - t_start
                        if elapsed > 0:
                            self.on_fps(frame_idx / elapsed)

        finally:
            reader_l.stdout.close(); reader_r.stdout.close()
            writer.stdin.close()
            reader_l.wait(); reader_r.wait(); writer.wait()

        return self.output_path

    # ── Helpers ────────────────────────────────────────────────────────────

    def _composite(self, fl: np.ndarray, fr: np.ndarray,
                   proj: CompanionProject, W: int, H: int) -> np.ndarray:
        """
        Quick translation-only composite of left + right frames into the
        panoramic canvas.  No blending — used for the crop region around
        the ball (which is never at the seam).
        """
        tx = int(round(proj.tx))
        ty = int(round(proj.ty))
        cw = proj.video_width
        ch = proj.video_height

        canvas = np.zeros((ch, cw, 3), dtype=np.uint8)

        # Paste left
        canvas[:H, :W] = fl

        # Paste right with offset
        r0 = max(0, ty);  r1 = min(ch, ty + H)
        c0 = max(0, tx);  c1 = min(cw, tx + W)
        sr0 = r0 - ty;    sr1 = sr0 + (r1 - r0)
        sc0 = c0 - tx;    sc1 = sc0 + (c1 - c0)
        canvas[r0:r1, c0:c1] = fr[sr0:sr1, sc0:sc1]

        return canvas

    @staticmethod
    def _detect_encoder():
        import platform
        try:
            probe = subprocess.run(
                ["ffmpeg", "-encoders", "-loglevel", "error"],
                capture_output=True, text=True,
            )
            available = probe.stdout
        except FileNotFoundError:
            return "libx264", ["-preset", "medium", "-crf", "14"]

        if platform.system() == "Darwin" and "h264_videotoolbox" in available:
            return "h264_videotoolbox", ["-b:v", "80M", "-allow_sw", "1"]
        if "h264_nvenc" in available:
            return "h264_nvenc", ["-preset", "p4", "-rc", "vbr",
                                  "-cq", "18", "-b:v", "80M", "-maxrate", "120M"]
        return "libx264", ["-preset", "medium", "-crf", "14"]
