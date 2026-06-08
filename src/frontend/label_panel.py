"""Right-panel label browser with per-label checkboxes."""

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QCheckBox, QScrollArea, QSizePolicy,
)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QFont

_PANEL_BG = "#1e1e28"
_INPUT_BG = "#2a2a38"
_BORDER   = "#3a3a50"
_TEXT     = "#d8d8e8"
_MUTED    = "#888899"
_ACCENT   = "#3a7bd5"


class LabelPanel(QWidget):
    """Scrollable list of per-label checkboxes for the right panel."""

    visibility_changed = pyqtSignal(int, bool)  # (label_integer, is_visible)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumWidth(260)
        self.setStyleSheet(f"background: {_PANEL_BG};")
        self._checkboxes: dict[int, QCheckBox] = {}
        self._build_ui()

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # ── Header ────────────────────────────────────────────────────
        header = QWidget()
        header.setFixedHeight(36)
        header.setStyleSheet(
            f"background: {_PANEL_BG}; border-bottom: 1px solid {_BORDER};"
        )
        h_lay = QHBoxLayout(header)
        h_lay.setContentsMargins(12, 6, 12, 6)
        title = QLabel("Labels")
        title.setFont(QFont("Segoe UI", 11, QFont.Weight.Bold))
        title.setStyleSheet(f"color: {_TEXT}; background: transparent;")
        h_lay.addWidget(title)
        outer.addWidget(header)

        # ── Select / Deselect buttons ─────────────────────────────────
        btn_bar = QWidget()
        btn_bar.setStyleSheet(f"background: {_PANEL_BG};")
        btn_lay = QHBoxLayout(btn_bar)
        btn_lay.setContentsMargins(8, 6, 8, 4)
        btn_lay.setSpacing(6)

        _btn_style = (
            f"QPushButton {{ background: {_INPUT_BG}; color: {_TEXT}; "
            f"border: 1px solid {_BORDER}; border-radius: 3px; "
            f"font-size: 10px; padding: 2px 6px; }}"
            f"QPushButton:hover {{ background: {_BORDER}; }}"
            f"QPushButton:pressed {{ background: #1a1a28; }}"
            f"QPushButton:disabled {{ color: #555566; background: #222230; "
            f"border-color: #2a2a3a; }}"
        )
        self._select_all_btn   = QPushButton("Select All")
        self._deselect_all_btn = QPushButton("Deselect All")
        for btn in (self._select_all_btn, self._deselect_all_btn):
            btn.setFixedHeight(24)
            btn.setStyleSheet(_btn_style)
            btn.setEnabled(False)

        self._select_all_btn.clicked.connect(self._select_all)
        self._deselect_all_btn.clicked.connect(self._deselect_all)
        btn_lay.addWidget(self._select_all_btn)
        btn_lay.addWidget(self._deselect_all_btn)
        outer.addWidget(btn_bar)

        # ── Scroll area ───────────────────────────────────────────────
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self._scroll.setStyleSheet(
            f"QScrollArea {{ border: none; background: {_PANEL_BG}; }}"
            "QScrollBar:vertical { background: #252530; width: 6px; border: none; }"
            "QScrollBar::handle:vertical { background: #444458; border-radius: 3px;"
            " min-height: 20px; }"
        )

        self._content = QWidget()
        self._content.setStyleSheet(f"background: {_PANEL_BG};")
        self._content_lay = QVBoxLayout(self._content)
        self._content_lay.setContentsMargins(8, 4, 8, 4)
        self._content_lay.setSpacing(2)

        self._add_placeholder()

        self._scroll.setWidget(self._content)
        outer.addWidget(self._scroll, 1)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def populate(self, labels: list, lut: dict) -> None:
        """Rebuild the checkbox list for *labels* using *lut* for names."""
        self._clear_content()

        if not labels:
            self._add_placeholder()
            return

        for label in sorted(labels):
            name = lut.get(label)
            display = f"{label} — {name}" if name else str(label)
            cb = QCheckBox(display)
            cb.setChecked(True)
            cb.setStyleSheet(
                f"QCheckBox {{ color: {_TEXT}; spacing: 6px; padding: 2px 4px;"
                f" font-size: 11px; background: transparent; }}"
                f"QCheckBox::indicator {{ width: 13px; height: 13px;"
                f" border: 1px solid {_BORDER}; border-radius: 3px;"
                f" background: {_INPUT_BG}; }}"
                f"QCheckBox::indicator:checked {{ background: {_ACCENT};"
                f" border-color: {_ACCENT}; }}"
                f"QCheckBox:hover {{ background: #252530; border-radius: 3px; }}"
            )
            cb.stateChanged.connect(
                lambda state, lbl=label: self.visibility_changed.emit(lbl, state != 0)
            )
            self._content_lay.addWidget(cb)
            self._checkboxes[label] = cb

        self._content_lay.addStretch()
        self._select_all_btn.setEnabled(True)
        self._deselect_all_btn.setEnabled(True)

    def clear(self) -> None:
        """Empty the panel and show the placeholder message."""
        self._clear_content()
        self._add_placeholder()

    def get_checked_labels(self) -> list:
        """Return sorted list of integer labels whose checkboxes are checked."""
        return sorted(
            label for label, cb in self._checkboxes.items() if cb.isChecked()
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _clear_content(self) -> None:
        self._checkboxes.clear()
        while self._content_lay.count():
            item = self._content_lay.takeAt(0)
            w = item.widget()
            if w:
                w.deleteLater()
        self._select_all_btn.setEnabled(False)
        self._deselect_all_btn.setEnabled(False)

    def _add_placeholder(self) -> None:
        ph = QLabel("Load a file to see labels")
        ph.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ph.setStyleSheet(
            f"color: {_MUTED}; font-size: 11px; background: transparent;"
        )
        ph.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self._content_lay.addWidget(ph)
        self._content_lay.addStretch()

    def select_all(self, silent: bool = False) -> None:
        """Check all checkboxes. silent=True suppresses visibility_changed signals."""
        for cb in self._checkboxes.values():
            if silent:
                cb.blockSignals(True)
                cb.setChecked(True)
                cb.blockSignals(False)
            else:
                cb.setChecked(True)

    def deselect_all(self, silent: bool = False) -> None:
        """Uncheck all checkboxes. silent=True suppresses visibility_changed signals."""
        for cb in self._checkboxes.values():
            if silent:
                cb.blockSignals(True)
                cb.setChecked(False)
                cb.blockSignals(False)
            else:
                cb.setChecked(False)

    def highlight_single(self, label: int) -> None:
        """Check only *label*, uncheck all others, without emitting visibility_changed."""
        for lbl, cb in self._checkboxes.items():
            cb.blockSignals(True)
            cb.setChecked(lbl == label)
            cb.blockSignals(False)

    def get_visibility_states(self) -> dict:
        """Return {label: is_checked} for every label currently in the panel."""
        return {lbl: cb.isChecked() for lbl, cb in self._checkboxes.items()}

    def _select_all(self) -> None:
        self.select_all()

    def _deselect_all(self) -> None:
        self.deselect_all()
