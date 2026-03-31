"""
Virtual camera — converts raw ball detections into a smooth pan+zoom
crop window using a Kalman filter.

The Kalman filter predicts ball position so the virtual camera LEADS
the ball rather than chasing it — the same behaviour as a broadcast
camera operator.

State vector: [x, y, vx, vy]   (position + velocity in panoramic px)
Output:       (crop_x, crop_y, crop_w, crop_h)  — ready for cv2 crop
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np


# ── Crop window constraints ────────────────────────────────────────────────
OUTPUT_W = 3840   # final output width  (4K)
OUTPUT_H = 2160   # final output height (4K)

MIN_CROP_W = 2560   # zoom in  — close play / slow possession
MAX_CROP_W = 3840   # zoom out — long kick / ball in flight

# How quickly the crop window changes size (lower = smoother zoom)
ZOOM_SMOOTHING = 0.05

# Ball velocity (px/frame) above which we start zooming out
VELOCITY_ZOOM_THRESHOLD = 15.0
VELOCITY_ZOOM_MAX       = 60.0   # full zoom-out at this velocity


@dataclass
class CropWindow:
    x: int      # top-left x in panoramic space
    y: int      # top-left y in panoramic space
    w: int      # width  (always OUTPUT_W aspect-ratio-correct)
    h: int      # height (always OUTPUT_H aspect-ratio-correct)


class VirtualCamera:
    """
    Kalman-smoothed virtual camera that follows the ball.

    Parameters
    ----------
    panoramic_w, panoramic_h : int
        Full panoramic canvas dimensions.
    output_w, output_h : int
        Desired output resolution (default 3840×2160).
    process_noise : float
        Kalman process noise — higher = more responsive, less smooth.
    measurement_noise : float
        Kalman measurement noise — higher = smoother but more lag.
    """

    def __init__(
        self,
        panoramic_w: int,
        panoramic_h: int,
        output_w: int = OUTPUT_W,
        output_h: int = OUTPUT_H,
        process_noise: float = 1.0,
        measurement_noise: float = 10.0,
    ):
        self.pan_w = panoramic_w
        self.pan_h = panoramic_h
        self.out_w = output_w
        self.out_h = output_h

        # ── Kalman filter (filterpy) ───────────────────────────────────
        try:
            from filterpy.kalman import KalmanFilter
            kf = KalmanFilter(dim_x=4, dim_z=2)

            # State transition: constant velocity model
            kf.F = np.array([
                [1, 0, 1, 0],   # x  = x  + vx
                [0, 1, 0, 1],   # y  = y  + vy
                [0, 0, 1, 0],   # vx = vx
                [0, 0, 0, 1],   # vy = vy
            ], dtype=np.float32)

            # Measurement matrix — we observe (x, y) only
            kf.H = np.array([
                [1, 0, 0, 0],
                [0, 1, 0, 0],
            ], dtype=np.float32)

            kf.R *= measurement_noise   # measurement uncertainty
            kf.Q *= process_noise       # process uncertainty
            kf.P *= 100.0               # initial uncertainty

            self._kf = kf
        except ImportError:
            # filterpy not installed — fall back to simple exponential smoothing
            self._kf = None

        # State
        self._initialized = False
        self._last_x = panoramic_w / 2.0
        self._last_y = panoramic_h / 2.0
        self._smooth_crop_w = float(MAX_CROP_W)   # current crop width (smoothed)

        # Simple EMA fallback state
        self._ema_x = panoramic_w / 2.0
        self._ema_y = panoramic_h / 2.0
        self._ema_alpha = 0.15   # 0=very smooth/laggy, 1=instant

    # ──────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────

    def update(self, ball_x: Optional[float], ball_y: Optional[float],
               ball_vx: float = 0.0, ball_vy: float = 0.0) -> CropWindow:
        """
        Feed one frame's ball position (or None if ball not detected) and
        return the crop window for that frame.
        """
        if ball_x is not None and ball_y is not None:
            smooth_x, smooth_y = self._observe(ball_x, ball_y)
        else:
            # No detection — predict forward from last known state
            smooth_x, smooth_y = self._predict()

        # Compute ball speed → target crop width
        speed = (ball_vx ** 2 + ball_vy ** 2) ** 0.5
        target_w = self._speed_to_crop_w(speed)

        # Smooth the crop width change
        self._smooth_crop_w += ZOOM_SMOOTHING * (target_w - self._smooth_crop_w)
        crop_w = int(round(self._smooth_crop_w))
        crop_h = int(round(crop_w * self.out_h / self.out_w))

        # Centre the crop window on the smoothed ball position
        cx = int(round(smooth_x - crop_w / 2))
        cy = int(round(smooth_y - crop_h / 2))

        # Clamp to panoramic bounds
        cx = max(0, min(cx, self.pan_w - crop_w))
        cy = max(0, min(cy, self.pan_h - crop_h))

        return CropWindow(x=cx, y=cy, w=crop_w, h=crop_h)

    def reset(self, x: float, y: float) -> None:
        """Jump the camera to (x, y) immediately — use at clip start."""
        self._initialized = False
        self._ema_x = x
        self._ema_y = y
        self._last_x = x
        self._last_y = y
        self._smooth_crop_w = float(MAX_CROP_W)

    # ──────────────────────────────────────────────────────────────────────
    # Kalman / EMA internals
    # ──────────────────────────────────────────────────────────────────────

    def _observe(self, x: float, y: float):
        if self._kf is not None:
            if not self._initialized:
                self._kf.x = np.array([[x], [y], [0.], [0.]], dtype=np.float32)
                self._initialized = True
            self._kf.predict()
            self._kf.update(np.array([[x], [y]], dtype=np.float32))
            sx, sy = float(self._kf.x[0]), float(self._kf.x[1])
        else:
            # EMA fallback
            a = self._ema_alpha
            self._ema_x = a * x + (1 - a) * self._ema_x
            self._ema_y = a * y + (1 - a) * self._ema_y
            sx, sy = self._ema_x, self._ema_y

        self._last_x, self._last_y = sx, sy
        return sx, sy

    def _predict(self):
        if self._kf is not None and self._initialized:
            self._kf.predict()
            return float(self._kf.x[0]), float(self._kf.x[1])
        return self._last_x, self._last_y

    def _speed_to_crop_w(self, speed: float) -> float:
        """Map ball speed (px/frame) → crop window width."""
        if speed <= VELOCITY_ZOOM_THRESHOLD:
            return float(MIN_CROP_W)
        t = min((speed - VELOCITY_ZOOM_THRESHOLD) /
                (VELOCITY_ZOOM_MAX - VELOCITY_ZOOM_THRESHOLD), 1.0)
        return MIN_CROP_W + t * (MAX_CROP_W - MIN_CROP_W)
