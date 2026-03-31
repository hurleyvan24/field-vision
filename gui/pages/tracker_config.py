"""
Tracker Config page.

Lets the user configure the YOLO tracker before running:
  - Model .pt file path
  - Confidence threshold
  - Inference image size
  - Compute device override
  - Displays field polygon and seam_x info from the companion JSON
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QSpacerItem,
    QVBoxLayout,
    QWidget,
)

from gui.device_settings import detect_available_devices

if TYPE_CHECKING:
    from gui.main_window import MainWindow, PipelineState


# ---------------------------------------------------------------------------
# TrackerConfigPage
# ---------------------------------------------------------------------------

class TrackerConfigPage(QWidget):

    def __init__(self, state: "PipelineState", main_window: "MainWindow") -> None:
        super().__init__()
        self._state = state
        self._main_window = main_window

        self._build_ui()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(32, 32, 32, 32)
        outer.setSpacing(20)

        # Page title
        title = QLabel("Tracker Config")
        title.setStyleSheet("font-size: 20px; font-weight: bold; color: #222222;")
        outer.addWidget(title)

        # Card frame
        card = QFrame()
        card.setStyleSheet(
            "QFrame {"
            "  background-color: #ffffff;"
            "  border: 1px solid #dddddd;"
            "  border-radius: 6px;"
            "}"
        )
        card_layout = QFormLayout(card)
        card_layout.setContentsMargins(20, 16, 20, 16)
        card_layout.setVerticalSpacing(14)
        card_layout.setHorizontalSpacing(16)
        card_layout.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        # ---- Model path -----------------------------------------------
        model_row = QHBoxLayout()
        model_row.setSpacing(8)

        self._model_edit = QLineEdit()
        self._model_edit.setPlaceholderText("Path to .pt model file…")
        self._model_edit.setStyleSheet(_input_style())
        self._model_edit.textChanged.connect(self._on_model_path_changed)

        browse_btn = QPushButton("Browse…")
        browse_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        browse_btn.setStyleSheet(_browse_btn_style())
        browse_btn.clicked.connect(self._browse_model)

        model_row.addWidget(self._model_edit, stretch=1)
        model_row.addWidget(browse_btn)

        card_layout.addRow(_label("Model path"), model_row)

        # ---- Confidence -----------------------------------------------
        self._conf_spin = QDoubleSpinBox()
        self._conf_spin.setRange(0.01, 0.99)
        self._conf_spin.setSingleStep(0.05)
        self._conf_spin.setDecimals(2)
        self._conf_spin.setValue(0.25)
        self._conf_spin.setFixedWidth(100)
        self._conf_spin.setStyleSheet(_input_style())
        card_layout.addRow(_label("Confidence threshold"), self._conf_spin)

        # ---- imgsz ----------------------------------------------------
        imgsz_row = QHBoxLayout()
        imgsz_row.setSpacing(10)

        self._imgsz_combo = QComboBox()
        for size in (640, 1280, 1920):
            self._imgsz_combo.addItem(str(size), userData=size)
        self._imgsz_combo.setCurrentIndex(1)   # default 1280
        self._imgsz_combo.setFixedWidth(100)
        self._imgsz_combo.setStyleSheet(_input_style())

        imgsz_note = QLabel("higher = better detection, slower")
        imgsz_note.setStyleSheet("color: #888888; font-size: 12px;")

        imgsz_row.addWidget(self._imgsz_combo)
        imgsz_row.addWidget(imgsz_note)
        imgsz_row.addStretch()

        card_layout.addRow(_label("YOLO imgsz"), imgsz_row)

        # ---- Device override -----------------------------------------
        self._device_combo = QComboBox()
        self._device_combo.setFixedWidth(280)
        self._device_combo.setStyleSheet(_input_style())
        self._populate_devices()
        card_layout.addRow(_label("Device override"), self._device_combo)

        # ---- Field polygon -------------------------------------------
        self._polygon_label = QLabel("—")
        self._polygon_label.setStyleSheet("font-size: 13px;")
        card_layout.addRow(_label("Field polygon"), self._polygon_label)

        # ---- Seam x --------------------------------------------------
        self._seam_label = QLabel("—")
        self._seam_label.setStyleSheet("font-size: 13px;")
        card_layout.addRow(_label("Seam x"), self._seam_label)

        outer.addWidget(card)
        outer.addStretch()

        # ---- Bottom action bar ----------------------------------------
        action_bar = QHBoxLayout()
        action_bar.addStretch()

        self._save_btn = QPushButton("Save && Continue →")
        self._save_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._save_btn.setMinimumWidth(160)
        self._save_btn.setStyleSheet(
            "QPushButton {"
            "  background-color: #2196F3;"
            "  color: white;"
            "  border: none;"
            "  border-radius: 4px;"
            "  padding: 9px 20px;"
            "  font-size: 14px;"
            "}"
            "QPushButton:hover { background-color: #1976D2; }"
        )
        self._save_btn.clicked.connect(self._save_and_continue)
        action_bar.addWidget(self._save_btn)

        outer.addLayout(action_bar)

    # ------------------------------------------------------------------
    # Device combo helpers
    # ------------------------------------------------------------------

    def _populate_devices(self) -> None:
        self._device_combo.clear()
        self._devices = detect_available_devices()
        for dev_id, label in self._devices:
            self._device_combo.addItem(label, userData=dev_id)

    def _select_device(self, device_id: str) -> None:
        for i, (dev_id, _) in enumerate(self._devices):
            if dev_id == device_id:
                self._device_combo.setCurrentIndex(i)
                return

    # ------------------------------------------------------------------
    # on_enter — called by MainWindow.navigate_to
    # ------------------------------------------------------------------

    def on_enter(self) -> None:
        """Populate fields from state.project when the page becomes visible."""
        project = self._state.project

        # Model path
        if self._state.model_path:
            self._model_edit.setText(self._state.model_path)

        # Confidence & imgsz from state
        self._conf_spin.setValue(self._state.confidence)

        for i in range(self._imgsz_combo.count()):
            if self._imgsz_combo.itemData(i) == self._state.imgsz:
                self._imgsz_combo.setCurrentIndex(i)
                break

        # Device — prefer companion JSON's device, then state.device
        target_device = self._state.device
        if project and project.compute_device:
            target_device = project.compute_device
        self._select_device(target_device)

        # Field polygon
        if project and project.field_polygon:
            n = len(project.field_polygon)
            self._polygon_label.setText(f"✓ From companion JSON ({n} points)")
            self._polygon_label.setStyleSheet("color: #2e7d32; font-size: 13px;")
        else:
            self._polygon_label.setText(
                "⚠  Not available — field boundary not enforced"
            )
            self._polygon_label.setStyleSheet("color: #e65100; font-size: 13px;")

        # Seam x
        if project and project.seam_x is not None:
            self._seam_label.setText(
                f"{project.seam_x} px  "
                "(Detections within 50 px of seam are flagged)"
            )
            self._seam_label.setStyleSheet("color: #444444; font-size: 13px;")
        else:
            self._seam_label.setText("—")
            self._seam_label.setStyleSheet("color: #888888; font-size: 13px;")

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _browse_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select YOLO model", "", "PyTorch model (*.pt)"
        )
        if path:
            self._model_edit.setText(path)

    def _on_model_path_changed(self, text: str) -> None:
        self._state.model_path = text

    def _save_and_continue(self) -> None:
        self._state.model_path = self._model_edit.text().strip()
        self._state.confidence = self._conf_spin.value()
        self._state.imgsz = self._imgsz_combo.currentData()
        self._state.device = self._device_combo.currentData()

        self._main_window.set_status(
            f"Tracker config saved — model: {Path(self._state.model_path).name if self._state.model_path else '(none)'}, "
            f"conf: {self._state.confidence:.2f}, imgsz: {self._state.imgsz}, device: {self._state.device}"
        )
        self._main_window.navigate_to(2)


# ---------------------------------------------------------------------------
# Style helpers
# ---------------------------------------------------------------------------

def _label(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setStyleSheet("font-size: 13px; color: #444444;")
    return lbl


def _input_style() -> str:
    return (
        "QLineEdit, QDoubleSpinBox, QComboBox {"
        "  border: 1px solid #cccccc;"
        "  border-radius: 3px;"
        "  padding: 4px 6px;"
        "  font-size: 13px;"
        "  background-color: #fafafa;"
        "}"
        "QLineEdit:focus, QDoubleSpinBox:focus, QComboBox:focus {"
        "  border-color: #2196F3;"
        "}"
    )


def _browse_btn_style() -> str:
    return (
        "QPushButton {"
        "  background-color: #ffffff;"
        "  border: 1px solid #cccccc;"
        "  border-radius: 3px;"
        "  padding: 5px 12px;"
        "  font-size: 13px;"
        "}"
        "QPushButton:hover { background-color: #f0f0f0; }"
    )
