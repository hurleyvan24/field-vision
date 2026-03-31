"""
Main application window for field-vision.

Single-window layout:
  - Left sidebar (180 px) with 4 nav buttons
  - Right QStackedWidget with one page per nav item
  - Top title bar
  - Bottom status bar with clickable compute-device badge
  - Settings menu → Compute Device… dialog
"""

from __future__ import annotations

import dataclasses
from typing import Optional

from PyQt6.QtCore import Qt, QSettings
from PyQt6.QtGui import QAction, QFont
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from gui.device_settings import (
    APP_ORG,
    best_default_device,
    detect_available_devices,
    load_device_setting,
    save_device_setting,
)

APP_NAME = "field-vision"

# ---------------------------------------------------------------------------
# PipelineState
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class PipelineState:
    """Shared mutable state passed to every page."""
    project: Optional[object] = None   # CompanionProject | None
    model_path: str = ""
    device: str = "cpu"
    output_path: str = ""
    confidence: float = 0.25
    imgsz: int = 1280


# ---------------------------------------------------------------------------
# DeviceDialog
# ---------------------------------------------------------------------------

class DeviceDialog(QDialog):
    """Modal dialog for selecting the compute device."""

    def __init__(self, current_device: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Compute Device")
        self.setMinimumWidth(360)
        self.setModal(True)

        self._devices = detect_available_devices()

        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.setContentsMargins(16, 16, 16, 16)

        layout.addWidget(QLabel("Select compute device for inference:"))

        self._combo = QComboBox()
        for dev_id, label in self._devices:
            self._combo.addItem(label, userData=dev_id)

        # Pre-select current device
        for i, (dev_id, _) in enumerate(self._devices):
            if dev_id == current_device:
                self._combo.setCurrentIndex(i)
                break

        layout.addWidget(self._combo)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def selected_device(self) -> str:
        return self._combo.currentData()


# ---------------------------------------------------------------------------
# Sidebar button
# ---------------------------------------------------------------------------

_SIDEBAR_ACTIVE_STYLE = """
    QPushButton {
        background-color: #2196F3;
        color: white;
        border: none;
        border-radius: 4px;
        padding: 10px 12px;
        text-align: left;
        font-size: 13px;
    }
"""

_SIDEBAR_INACTIVE_STYLE = """
    QPushButton {
        background-color: transparent;
        color: #aaaaaa;
        border: none;
        border-radius: 4px;
        padding: 10px 12px;
        text-align: left;
        font-size: 13px;
    }
    QPushButton:hover {
        background-color: #3a3a3a;
        color: #ffffff;
    }
"""


# ---------------------------------------------------------------------------
# MainWindow
# ---------------------------------------------------------------------------

class MainWindow(QMainWindow):

    NAV_LABELS = [
        "📂 Load Project",
        "⚙️ Tracker Config",
        "👁 Preview",
        "📤 Export",
    ]

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1100, 720)

        self.state = PipelineState()

        # Restore or pick best device
        saved = load_device_setting()
        if saved:
            self.state.device = saved
        else:
            devices = detect_available_devices()
            self.state.device = best_default_device(devices)

        self._build_ui()
        self._build_menu()
        self.navigate_to(0)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)

        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # ---- Title bar ------------------------------------------------
        title_bar = QWidget()
        title_bar.setFixedHeight(44)
        title_bar.setStyleSheet("background-color: #1e1e1e;")
        title_layout = QHBoxLayout(title_bar)
        title_layout.setContentsMargins(16, 0, 16, 0)

        title_label = QLabel(APP_NAME)
        title_label.setStyleSheet("color: white; font-size: 16px; font-weight: bold;")
        title_layout.addWidget(title_label)
        title_layout.addStretch()

        root_layout.addWidget(title_bar)

        # ---- Body (sidebar + stack) -----------------------------------
        body = QWidget()
        body_layout = QHBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(0)

        # Sidebar
        sidebar = QWidget()
        sidebar.setFixedWidth(180)
        sidebar.setStyleSheet("background-color: #2b2b2b;")
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(8, 16, 8, 16)
        sidebar_layout.setSpacing(4)

        self._nav_buttons: list[QPushButton] = []
        for idx, label in enumerate(self.NAV_LABELS):
            btn = QPushButton(label)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setStyleSheet(_SIDEBAR_INACTIVE_STYLE)
            btn.clicked.connect(lambda _checked, i=idx: self.navigate_to(i))
            sidebar_layout.addWidget(btn)
            self._nav_buttons.append(btn)

        sidebar_layout.addStretch()
        body_layout.addWidget(sidebar)

        # Stacked pages
        self._stack = QStackedWidget()
        self._stack.setStyleSheet("background-color: #f5f5f5;")
        body_layout.addWidget(self._stack, stretch=1)

        # Import pages lazily to avoid circular imports at module level
        from gui.pages.load_project import LoadProjectPage
        from gui.pages.tracker_config import TrackerConfigPage

        self._load_project_page = LoadProjectPage(self.state, self)
        self._tracker_config_page = TrackerConfigPage(self.state, self)
        self._preview_page = _PlaceholderPage("👁  Preview", "Coming soon — preview panel")
        self._export_page = _PlaceholderPage("📤  Export", "Coming soon — export options")

        self._stack.addWidget(self._load_project_page)      # index 0
        self._stack.addWidget(self._tracker_config_page)    # index 1
        self._stack.addWidget(self._preview_page)           # index 2
        self._stack.addWidget(self._export_page)            # index 3

        root_layout.addWidget(body, stretch=1)

        # ---- Status bar -----------------------------------------------
        self._status_bar = QStatusBar()
        self._status_bar.setStyleSheet(
            "QStatusBar { background-color: #1e1e1e; color: #cccccc; font-size: 12px; }"
        )
        self.setStatusBar(self._status_bar)

        self._device_badge = QPushButton()
        self._device_badge.setCursor(Qt.CursorShape.PointingHandCursor)
        self._device_badge.setFlat(True)
        self._device_badge.clicked.connect(self._open_device_dialog)
        self._status_bar.addPermanentWidget(self._device_badge)

        self._refresh_device_badge()

    def _build_menu(self) -> None:
        menu_bar = self.menuBar()
        menu_bar.setStyleSheet(
            "QMenuBar { background-color: #1e1e1e; color: #cccccc; }"
            "QMenuBar::item:selected { background-color: #3a3a3a; }"
            "QMenu { background-color: #2b2b2b; color: #cccccc; }"
            "QMenu::item:selected { background-color: #2196F3; }"
        )

        settings_menu = menu_bar.addMenu("Settings")
        device_action = QAction("Compute Device…", self)
        device_action.triggered.connect(self._open_device_dialog)
        settings_menu.addAction(device_action)

    # ------------------------------------------------------------------
    # Navigation
    # ------------------------------------------------------------------

    def navigate_to(self, page_idx: int) -> None:
        """Switch the visible page and update the sidebar highlight."""
        self._stack.setCurrentIndex(page_idx)
        for i, btn in enumerate(self._nav_buttons):
            btn.setStyleSheet(
                _SIDEBAR_ACTIVE_STYLE if i == page_idx else _SIDEBAR_INACTIVE_STYLE
            )
        # Notify page it is being shown (if it implements on_enter)
        page = self._stack.currentWidget()
        if hasattr(page, "on_enter"):
            page.on_enter()

    # ------------------------------------------------------------------
    # Status bar helpers
    # ------------------------------------------------------------------

    def set_status(self, text: str) -> None:
        """Update the left-side status bar message."""
        self._status_bar.showMessage(text)

    def _refresh_device_badge(self) -> None:
        device = self.state.device
        if device == "mps":
            icon, color = "🍎 MPS", "#7b2ff7"
        elif device.startswith("cuda"):
            icon, color = "⚡ CUDA", "#e65100"
        else:
            icon, color = "💻 CPU", "#555555"

        self._device_badge.setText(f"  {icon}  ")
        self._device_badge.setStyleSheet(
            f"QPushButton {{ background-color: {color}; color: white; "
            f"border-radius: 3px; font-size: 11px; padding: 2px 6px; }}"
            f"QPushButton:hover {{ opacity: 0.85; }}"
        )

    # ------------------------------------------------------------------
    # Device dialog
    # ------------------------------------------------------------------

    def _open_device_dialog(self) -> None:
        dlg = DeviceDialog(self.state.device, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            chosen = dlg.selected_device()
            self.state.device = chosen
            save_device_setting(chosen)
            self._refresh_device_badge()
            self.set_status(f"Compute device set to: {chosen}")


# ---------------------------------------------------------------------------
# Placeholder page (for Preview and Export until implemented)
# ---------------------------------------------------------------------------

class _PlaceholderPage(QWidget):
    def __init__(self, title: str, subtitle: str) -> None:
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        lbl_title = QLabel(title)
        lbl_title.setStyleSheet("font-size: 24px; color: #333333;")
        lbl_title.setAlignment(Qt.AlignmentFlag.AlignCenter)

        lbl_sub = QLabel(subtitle)
        lbl_sub.setStyleSheet("font-size: 14px; color: #888888;")
        lbl_sub.setAlignment(Qt.AlignmentFlag.AlignCenter)

        layout.addWidget(lbl_title)
        layout.addSpacing(8)
        layout.addWidget(lbl_sub)
