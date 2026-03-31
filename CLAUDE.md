# field-vision — Claude Code Context

## Project Goal

Combined pipeline that takes the output of **gopro-stitch** (companion JSON +
original GoPro clips) and produces a broadcast-quality 4K virtual camera video
that follows the soccer ball across the full panoramic field.

---

## How It Relates to the Other Repos

```
hurleyvan24/gopro-stitch    ← Step 1: stitch two GoPro clips → panoramic + companion JSON
hurleyvan24/BallTrackAI     ← Reference: YOLO + ByteTrack implementation (Windows/CUDA)
hurleyvan24/field-vision    ← Step 2 (this repo): dual-YOLO tracking → 4K virtual camera
```

**field-vision reads the companion JSON produced by gopro-stitch.**
That JSON contains everything needed:
- `left_video_path` / `right_video_path` — original 4K GoPro files
- `homography` — 3×3 matrix mapping right-camera pixel coords to panoramic coords
- `fps` / `frame_offset_frames` — sync offset between clips
- `seam_x` — x-coordinate of the seam in panoramic space
- `field_polygon` — green field boundary in panoramic coords
- `compute_device` — mps / cuda / cpu selected during stitching
- `motion_csv` — per-frame motion energy + ball candidates (optional)

---

## Hardware Context

| Machine | GPU | YOLO device | FFmpeg encoder |
|---|---|---|---|
| MacBook / Mac Mini M4 Pro | Apple MPS | `mps` | `h264_videotoolbox` |
| Windows 11 RTX 3090 | NVIDIA CUDA | `cuda` | `h264_nvenc` |

The app auto-detects which device is available.  The companion JSON also
records the `compute_device` used during stitching — field-vision reads this
as the default but lets the user override it.

---

## Architecture: Dual-Camera YOLO

Instead of running YOLO on the large stitched panoramic, field-vision runs
**two YOLO inference streams simultaneously** on the original 4K files:

```
left_clip.MP4  (3840×2160) ──→ YOLOv8  (device) ──→ ball (x_L, y_L)
                                                             │
                                                             ▼  x_pan = x_L
                                                       merge in
                                                       panoramic space ──→ ByteTrack ──→ Kalman ──→ 4K crop
                                                             ▲
right_clip.MP4 (3840×2160) ──→ YOLOv8  (device) ──→ ball (x_R, y_R)
                                                             │
                                                             ▼  x_pan = x_R + H[0,2]
```

**Why this is better than running YOLO on the 6000px panoramic:**
- Ball is 10–20 px in each 4K frame — well within YOLO's reliable range
- No downscaling penalty
- Two parallel GPU streams — RTX 3090 handles both trivially (24 GB VRAM)
- When ball crosses the seam, one camera loses it as the other picks it up;
  ByteTrack bridges the gap in merged panoramic coordinate space

**Coordinate transform (translation-only homography):**
```python
# Left camera — no transform needed (left camera is the canvas origin)
x_pan = x_left
y_pan = y_left

# Right camera — apply homography translation
x_pan = x_right + H[0][2]   # H[0][2] ≈ 2269 px (depends on camera overlap)
y_pan = y_right + H[1][2]   # H[1][2] ≈ -8 px   (vertical mount offset)
```

---

## Virtual Camera (Phase 2)

Once ByteTrack gives a smooth ball trajectory in panoramic space, a Kalman
filter converts raw coordinates into a smooth pan+zoom crop window:

- **Pan**: crop window x-center follows the ball (Kalman-smoothed)
- **Zoom**: crop window width expands when ball velocity is high (ball was kicked)
  and contracts during slow play — always clamped to [2560, 3840] px wide
- **Output**: 3840×2160 crop of the panoramic canvas, rendered frame-by-frame

The virtual camera is the same concept as broadcast camera operators —
it leads the ball rather than chasing it (predictive, not reactive).

---

## Project Structure

```
field-vision/
├── CLAUDE.md                ← this file
├── README.md
├── requirements.txt
├── run_app.py               ← entry point: python3 run_app.py
├── core/
│   ├── companion_json.py    ← load + validate gopro-stitch companion JSON
│   ├── tracker.py           ← DualCameraTracker: parallel YOLO + coord transform
│   ├── virtual_camera.py    ← Kalman smoother + crop window logic
│   └── export.py            ← FFmpeg pipe: write 4K crop frames to MP4
├── gui/
│   ├── main_window.py       ← single-window app with sidebar nav
│   ├── device_settings.py   ← compute device detection + QSettings persistence
│   └── pages/
│       ├── load_project.py  ← drag-drop companion JSON, validate paths
│       ├── tracker_config.py← YOLO model path, confidence, field boundary preview
│       ├── preview.py       ← scrub timeline, see ball tracking overlay live
│       └── export.py        ← output path, encoder, virtual camera params
└── data/
    └── .gitkeep
```

---

## Environment Setup

### Mac Mini M4 Pro
```bash
python3 -m venv fv_env
source fv_env/bin/activate
pip install torch torchvision torchaudio
pip install ultralytics          # YOLOv8 / ByteTrack
pip install opencv-python numpy PyQt6
pip install filterpy             # Kalman filter
```

### Windows RTX 3090
```bash
python -m venv fv_env
fv_env\Scripts\activate
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install ultralytics opencv-python numpy PyQt6 filterpy
```

---

## Key Design Decisions

- **Reads companion JSON** — no re-stitching required; gopro-stitch and field-vision
  are independent tools connected only by the JSON handshake
- **Dual YOLO on original 4K files** — better ball resolution than running YOLO
  on the downscaled panoramic
- **ByteTrack** — same tracker as BallTrackAI; single fast object tracking
- **Kalman filter** — predictive pan+zoom; camera leads the ball
- **filterpy** — lightweight Kalman implementation, no heavy dependencies
- **Translation-only homography** — H[0][2] and H[1][2] are the only values needed
  to map right-camera detections to panoramic space; full 3×3 matrix stored in
  JSON for completeness
