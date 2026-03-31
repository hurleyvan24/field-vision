"""
Device detection and persistent settings.

Detects available compute devices (cpu / mps / cuda) and persists the
user's choice with QSettings so it survives app restarts.

The selected device is written into the companion JSON so BallTrackAI
on any machine automatically uses the right device without reconfiguration.
"""

from __future__ import annotations
from PyQt6.QtCore import QSettings

APP_ORG  = "GoPro"
APP_NAME = "PanoramicStitcher"


def detect_available_devices() -> list[tuple[str, str]]:
    """
    Return list of (device_id, display_label) for devices available on
    this machine.  Order: MPS → CUDA (all GPUs) → CPU.
    """
    devices: list[tuple[str, str]] = []

    try:
        import torch
        # Apple Silicon MPS
        if torch.backends.mps.is_available():
            devices.append(("mps", "Apple MPS  (M-series GPU)"))

        # NVIDIA CUDA — list each GPU individually
        if torch.cuda.is_available():
            count = torch.cuda.device_count()
            for i in range(count):
                name = torch.cuda.get_device_name(i)
                vram = torch.cuda.get_device_properties(i).total_memory // (1024 ** 3)
                label = f"cuda:{i}  {name}  ({vram} GB)"
                devices.append((f"cuda:{i}" if count > 1 else "cuda", label))
    except ImportError:
        pass   # torch not installed — CPU only

    devices.append(("cpu", "CPU  (no GPU acceleration)"))
    return devices


def best_default_device(devices: list[tuple[str, str]]) -> str:
    """Return the best available device id (first non-CPU option, else cpu)."""
    for dev_id, _ in devices:
        if dev_id != "cpu":
            return dev_id
    return "cpu"


def load_device_setting() -> str:
    """Load persisted device from QSettings, or return empty string if unset."""
    qs = QSettings(APP_ORG, APP_NAME)
    return qs.value("compute_device", "", type=str)


def save_device_setting(device_id: str) -> None:
    """Persist the selected device id."""
    qs = QSettings(APP_ORG, APP_NAME)
    qs.setValue("compute_device", device_id)
