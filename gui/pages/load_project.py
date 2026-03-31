"""
Load Project page.

Accepts a companion JSON via drag-and-drop or file browser, displays a
summary card, checks whether the referenced video files exist on this
machine, and allows the user to re-resolve paths if they don't.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

from PyQt6.QtCore import Qt, QMimeData
from PyQt6.QtGui import QDragEnterEvent, QDropEvent
from PyQt6.QtWidgets import (
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from core.companion_json import load_companion_json, CompanionProject

if TYPE_CHECKING:
    from gui.main_window import MainWindow, PipelineState


# ---------------------------------------------------------------------------
# Drop zone widget
# ---------------------------------------------------------------------------

class _DropZone(QFrame):
    """Dashed-border drag-and-drop target for .json files."""

    def __init__(self, parent: "LoadProjectPage") -> None:
        super().__init__(parent)
        self._page = parent

        self.setAcceptDrops(True)
        self.setMinimumHeight(140)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setStyleSheet(
            "QFrame {"
            "  border: 2px dashed #aaaaaa;"
            "  border-radius: 8px;"
            "  background-color: #ffffff;"
            "}"
            "QFrame:hover {"
            "  border-color: #2196F3;"
            "  background-color: #f0f7ff;"
            "}"
        )
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.setSpacing(8)

        icon = QLabel("📂")
        icon.setStyleSheet("font-size: 36px; border: none;")
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)

        text = QLabel("Drop companion JSON here or click to browse")
        text.setStyleSheet("font-size: 14px; color: #666666; border: none;")
        text.setAlignment(Qt.AlignmentFlag.AlignCenter)

        layout.addWidget(icon)
        layout.addWidget(text)

    def mousePressEvent(self, event) -> None:  # type: ignore[override]
        self._page._browse_json()

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        mime: QMimeData = event.mimeData()
        if mime.hasUrls():
            urls = mime.urls()
            if urls and urls[0].toLocalFile().lower().endswith(".json"):
                event.acceptProposedAction()
                return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        urls = event.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            self._page._load_json(path)


# ---------------------------------------------------------------------------
# Summary card
# ---------------------------------------------------------------------------

class _SummaryCard(QFrame):
    """Shows companion JSON metadata and video-file existence checks."""

    def __init__(self) -> None:
        super().__init__()
        self.setStyleSheet(
            "QFrame {"
            "  background-color: #ffffff;"
            "  border: 1px solid #dddddd;"
            "  border-radius: 6px;"
            "}"
        )
        self._layout = QGridLayout(self)
        self._layout.setContentsMargins(16, 12, 16, 12)
        self._layout.setHorizontalSpacing(12)
        self._layout.setVerticalSpacing(6)
        self._rows: list[tuple[QLabel, QLabel]] = []

    def populate(self, project: CompanionProject) -> None:
        # Clear existing rows
        for lbl_k, lbl_v in self._rows:
            lbl_k.deleteLater()
            lbl_v.deleteLater()
        self._rows.clear()

        def _exists_icon(path: str) -> str:
            return "✅" if path and os.path.isfile(path) else "❌"

        fields = [
            ("left_video", f"{_exists_icon(project.left_video_path)}  {project.left_video_path}"),
            ("right_video", f"{_exists_icon(project.right_video_path)}  {project.right_video_path}"),
            ("fps", str(project.fps)),
            ("canvas_size", f"{project.canvas_width} × {project.canvas_height} px"),
            ("seam_x", str(project.seam_x)),
            ("field_polygon", "Yes" if project.field_polygon else "No"),
            ("compute_device", project.compute_device or "—"),
            ("motion_csv", "Yes" if project.motion_csv else "No"),
        ]

        for row_idx, (key, value) in enumerate(fields):
            lbl_key = QLabel(key)
            lbl_key.setStyleSheet(
                "font-weight: bold; color: #444444; font-size: 12px; border: none;"
            )
            lbl_val = QLabel(value)
            lbl_val.setWordWrap(True)
            lbl_val.setStyleSheet("color: #222222; font-size: 12px; border: none;")

            self._layout.addWidget(lbl_key, row_idx, 0, Qt.AlignmentFlag.AlignTop)
            self._layout.addWidget(lbl_val, row_idx, 1, Qt.AlignmentFlag.AlignTop)
            self._rows.append((lbl_key, lbl_val))

        self._layout.setColumnStretch(1, 1)


# ---------------------------------------------------------------------------
# LoadProjectPage
# ---------------------------------------------------------------------------

class LoadProjectPage(QWidget):

    def __init__(self, state: "PipelineState", main_window: "MainWindow") -> None:
        super().__init__()
        self._state = state
        self._main_window = main_window
        self._project: CompanionProject | None = None

        self._build_ui()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(32, 32, 32, 32)
        outer.setSpacing(20)

        # Page title
        title = QLabel("Load Project")
        title.setStyleSheet("font-size: 20px; font-weight: bold; color: #222222;")
        outer.addWidget(title)

        # Drop zone
        self._drop_zone = _DropZone(self)
        outer.addWidget(self._drop_zone)

        # Summary card (hidden until a project is loaded)
        self._summary_card = _SummaryCard()
        self._summary_card.hide()
        outer.addWidget(self._summary_card)

        # "Browse for videos" button (shown when videos are missing)
        self._browse_videos_btn = QPushButton("Browse for videos…")
        self._browse_videos_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._browse_videos_btn.setStyleSheet(
            "QPushButton {"
            "  background-color: #ffffff;"
            "  border: 1px solid #2196F3;"
            "  color: #2196F3;"
            "  border-radius: 4px;"
            "  padding: 7px 14px;"
            "  font-size: 13px;"
            "}"
            "QPushButton:hover { background-color: #e3f2fd; }"
        )
        self._browse_videos_btn.clicked.connect(self._browse_videos)
        self._browse_videos_btn.hide()
        outer.addWidget(self._browse_videos_btn)

        outer.addStretch()

        # Bottom action bar
        action_bar = QHBoxLayout()
        action_bar.addStretch()

        self._continue_btn = QPushButton("Continue →")
        self._continue_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._continue_btn.setEnabled(False)
        self._continue_btn.setMinimumWidth(140)
        self._continue_btn.setStyleSheet(
            "QPushButton {"
            "  background-color: #2196F3;"
            "  color: white;"
            "  border: none;"
            "  border-radius: 4px;"
            "  padding: 9px 20px;"
            "  font-size: 14px;"
            "}"
            "QPushButton:disabled {"
            "  background-color: #cccccc;"
            "  color: #888888;"
            "}"
            "QPushButton:hover:enabled { background-color: #1976D2; }"
        )
        self._continue_btn.clicked.connect(lambda: self._main_window.navigate_to(1))
        action_bar.addWidget(self._continue_btn)

        outer.addLayout(action_bar)

    # ------------------------------------------------------------------
    # Slots / helpers
    # ------------------------------------------------------------------

    def _browse_json(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Companion JSON", "", "JSON files (*.json)"
        )
        if path:
            self._load_json(path)

    def _load_json(self, path: str) -> None:
        try:
            project = load_companion_json(path)
        except Exception as exc:
            QMessageBox.critical(self, "Load Error", f"Could not load JSON:\n{exc}")
            return
        self._project = project
        self.on_load_success(project)

    def on_load_success(self, project: CompanionProject) -> None:
        """Called when a valid CompanionProject has been parsed."""
        self._state.project = project
        if project.compute_device:
            self._state.device = project.compute_device

        self._summary_card.populate(project)
        self._summary_card.show()

        videos_ok = (
            os.path.isfile(project.left_video_path)
            and os.path.isfile(project.right_video_path)
        )

        self._browse_videos_btn.setVisible(not videos_ok)
        self._continue_btn.setEnabled(videos_ok)

        self._main_window.set_status(f"Project loaded: {Path(project.left_video_path).stem} / {Path(project.right_video_path).stem}")

    def _browse_videos(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "Select folder containing video files"
        )
        if not folder or self._project is None:
            return
        try:
            self._project.resolve_video_paths(folder)
        except Exception as exc:
            QMessageBox.warning(self, "Resolve Error", str(exc))
            return
        # Refresh the card after resolving
        self.on_load_success(self._project)
