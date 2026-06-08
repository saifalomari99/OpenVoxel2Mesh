from PyQt6.QtWidgets import (
    QWidget, QScrollArea, QVBoxLayout, QHBoxLayout, QFormLayout,
    QLabel, QPushButton, QCheckBox, QSpinBox, QDoubleSpinBox,
    QLineEdit, QFrame, QFileDialog, QSizePolicy, QGroupBox,
    QRadioButton, QButtonGroup, QComboBox,
)
from PyQt6.QtCore import Qt, pyqtSignal, QThread
from PyQt6.QtGui import QFont


# ── Style constants ────────────────────────────────────────────────────────────

_PANEL_BG   = "#1e1e28"
_SECTION_BG = "#25252f"
_INPUT_BG   = "#2a2a38"
_BORDER     = "#3a3a50"
_TEXT       = "#d8d8e8"
_MUTED      = "#888899"
_ACCENT     = "#3a7bd5"
_ACCENT_H   = "#4a8be5"
_ACCENT_P   = "#2a6bc5"
_RUN_BG     = "#1e5fa0"
_RUN_H      = "#2a70b8"
_RUN_P      = "#154a80"
_RUN_DIS    = "#334"

_COMMON_WIDGET_STYLE = f"""
    QCheckBox {{ color: {_TEXT}; spacing: 6px; }}
    QCheckBox::indicator {{
        width: 14px; height: 14px;
        border: 1px solid {_BORDER}; border-radius: 3px;
        background: {_INPUT_BG};
    }}
    QCheckBox::indicator:checked {{
        background: {_ACCENT}; border-color: {_ACCENT};
    }}
    QCheckBox:disabled {{ color: #555566; }}
    QCheckBox::indicator:disabled {{ background: #222230; border-color: #333344; }}

    QRadioButton {{ color: {_TEXT}; spacing: 6px; }}
    QRadioButton::indicator {{
        width: 14px; height: 14px;
        border: 1px solid {_BORDER}; border-radius: 7px;
        background: {_INPUT_BG};
    }}
    QRadioButton::indicator:checked {{
        background: {_ACCENT}; border-color: {_ACCENT};
    }}
    QRadioButton:disabled {{ color: #555566; }}
    QRadioButton::indicator:disabled {{ background: #222230; border-color: #333344; }}

    QSpinBox, QDoubleSpinBox {{
        background: {_INPUT_BG}; color: {_TEXT};
        border: 1px solid {_BORDER}; border-radius: 4px;
        padding: 3px 6px; min-height: 22px;
    }}
    QSpinBox:disabled, QDoubleSpinBox:disabled {{
        color: #555566; background: #222230;
    }}
    QSpinBox::up-button, QSpinBox::down-button,
    QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{
        background: {_BORDER}; width: 16px; border: none;
    }}

    QLineEdit {{
        background: {_INPUT_BG}; color: {_TEXT};
        border: 1px solid {_BORDER}; border-radius: 4px;
        padding: 3px 6px; min-height: 22px;
    }}
    QLineEdit:disabled {{ color: #555566; background: #222230; }}

    QLabel {{ color: {_TEXT}; }}
    QLabel:disabled {{ color: #555566; }}

    QComboBox {{
        background: {_INPUT_BG}; color: {_TEXT};
        border: 1px solid {_BORDER}; border-radius: 4px;
        padding: 3px 6px; min-height: 22px;
    }}
    QComboBox:disabled {{ color: #555566; background: #222230; }}
    QComboBox::drop-down {{ background: {_BORDER}; border: none; width: 20px; }}
    QComboBox QAbstractItemView {{
        background: {_INPUT_BG}; color: {_TEXT};
        border: 1px solid {_BORDER};
        selection-background-color: {_ACCENT};
    }}
"""


def _section(title: str) -> QWidget:
    """Labelled section header with divider."""
    w = QWidget()
    lay = QVBoxLayout(w)
    lay.setContentsMargins(0, 10, 0, 2)
    lay.setSpacing(2)
    lbl = QLabel(title)
    lbl.setStyleSheet(f"color: {_MUTED}; font-size: 10px; font-weight: bold; letter-spacing: 1px;")
    lay.addWidget(lbl)
    line = QFrame()
    line.setFrameShape(QFrame.Shape.HLine)
    line.setStyleSheet(f"color: {_BORDER};")
    line.setFixedHeight(1)
    lay.addWidget(line)
    return w


def _form_label(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setStyleSheet(f"color: {_MUTED}; font-size: 11px;")
    return lbl


# ---------------------------------------------------------------------------
# Background worker: scans a NIfTI file to count unique labels.
# ---------------------------------------------------------------------------

class LabelScanWorker(QThread):
    """Reads a NIfTI file in a background thread and emits the label count."""

    scan_complete = pyqtSignal(int, list)   # (count, sorted_label_list)
    scan_error    = pyqtSignal(str)

    def __init__(self, file_path: str, parent=None) -> None:
        super().__init__(parent)
        self._file_path = file_path

    def run(self) -> None:
        try:
            import nibabel as nib
            import numpy as np

            img    = nib.load(self._file_path)
            data   = img.get_fdata()
            unique = np.unique(data.astype(int))
            labels = sorted(int(v) for v in unique if v != 0)
            self.scan_complete.emit(len(labels), labels)
        except Exception as exc:
            self.scan_error.emit(str(exc))


# ---------------------------------------------------------------------------

class ParamPanel(QWidget):
    """Left-panel parameter form."""

    run_clicked  = pyqtSignal(dict)
    labels_ready = pyqtSignal(str, list)   # (filepath, sorted_label_list)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setFixedWidth(300)
        self.setStyleSheet(f"background: {_PANEL_BG};")

        self._scan_worker: LabelScanWorker | None = None
        self._detected_labels: list = []

        self._build_ui()
        self._connect_signals()
        self._enforce_mutual_exclusion()

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Scrollable area
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet(
            f"QScrollArea {{ border: none; background: {_PANEL_BG}; }}"
            "QScrollBar:vertical { background: #252530; width: 6px; border: none; }"
            "QScrollBar::handle:vertical { background: #444458; border-radius: 3px; min-height: 20px; }"
        )

        content = QWidget()
        content.setStyleSheet(_COMMON_WIDGET_STYLE + f"QWidget {{ background: {_PANEL_BG}; }}")
        lay = QVBoxLayout(content)
        lay.setContentsMargins(12, 8, 12, 8)
        lay.setSpacing(4)

        # Title
        title = QLabel("Parameters")
        title.setFont(QFont("Segoe UI", 11, QFont.Weight.Bold))
        title.setStyleSheet(f"color: {_TEXT}; padding-bottom: 2px;")
        lay.addWidget(title)

        # ── INPUT ─────────────────────────────────────────────────────
        lay.addWidget(_section("INPUT"))

        file_row = QHBoxLayout()
        file_row.setSpacing(4)
        self.input_path = QLineEdit()
        self.input_path.setPlaceholderText("No file selected…")
        self.input_path.setReadOnly(True)
        self.browse_btn = QPushButton("Browse")
        self.browse_btn.setFixedWidth(64)
        self.browse_btn.setStyleSheet(
            f"QPushButton {{ background: {_INPUT_BG}; color: {_TEXT}; border: 1px solid {_BORDER};"
            f"  border-radius: 4px; padding: 3px 6px; }}"
            f"QPushButton:hover {{ background: {_BORDER}; }}"
            f"QPushButton:pressed {{ background: #1a1a28; }}"
        )
        self.browse_btn.clicked.connect(self._browse_file)
        file_row.addWidget(self.input_path)
        file_row.addWidget(self.browse_btn)
        lay.addLayout(file_row)

        # Label count (updated asynchronously after a file is selected)
        self._label_count_lbl = QLabel("Labels found: —")
        self._label_count_lbl.setStyleSheet(
            f"color: {_MUTED}; font-size: 10px; padding-left: 2px;"
        )
        lay.addWidget(self._label_count_lbl)

        # Label picker (Single mode only) — populated from file scan
        self._label_num_lbl = _form_label("Label  (single mode)")
        lay.addWidget(self._label_num_lbl)
        self.label_spin = QComboBox()
        self.label_spin.setPlaceholderText("— load a file to see labels —")
        self.label_spin.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        lay.addWidget(self.label_spin)

        # Mode toggle (Single label / All labels)
        mode_row = QHBoxLayout()
        mode_row.setSpacing(12)
        self._single_rb = QRadioButton("Single label")
        self._single_rb.setChecked(True)
        self._all_rb    = QRadioButton("All labels")
        self._mode_group = QButtonGroup(self)
        self._mode_group.addButton(self._single_rb, 0)
        self._mode_group.addButton(self._all_rb,    1)
        mode_row.addWidget(self._single_rb)
        mode_row.addWidget(self._all_rb)
        mode_row.addStretch()
        lay.addLayout(mode_row)

        # ── PIPELINE TOGGLES ──────────────────────────────────────────
        lay.addWidget(_section("PIPELINE TOGGLES"))

        self.use_sdf_cb = QCheckBox("Use SDF  (default path)")
        self.use_sdf_cb.setChecked(True)
        lay.addWidget(self.use_sdf_cb)

        self.no_sdf_cb = QCheckBox("No SDF  /  binary marching cubes")
        lay.addWidget(self.no_sdf_cb)

        self.anti_alias_cb = QCheckBox("Anti-Alias mode")
        lay.addWidget(self.anti_alias_cb)

        # AA sigma (shown only when Anti-Alias is ON)
        aa_row = QHBoxLayout()
        self._aa_sigma_lbl = _form_label("    AA Sigma")
        self.aa_sigma_spin = QDoubleSpinBox()
        self.aa_sigma_spin.setRange(0.01, 20.0)
        self.aa_sigma_spin.setValue(1.0)
        self.aa_sigma_spin.setSingleStep(0.1)
        self.aa_sigma_spin.setDecimals(2)
        self.aa_sigma_spin.setFixedWidth(80)
        aa_row.addWidget(self._aa_sigma_lbl)
        aa_row.addStretch()
        aa_row.addWidget(self.aa_sigma_spin)
        lay.addLayout(aa_row)

        # SDF smoothing sigma
        sdf_sig_row = QHBoxLayout()
        sdf_sig_row.addWidget(_form_label("SDF Smoothing Sigma"))
        self.sdf_sigma_spin = QDoubleSpinBox()
        self.sdf_sigma_spin.setRange(0.0, 20.0)
        self.sdf_sigma_spin.setValue(0.0)
        self.sdf_sigma_spin.setSingleStep(0.1)
        self.sdf_sigma_spin.setDecimals(2)
        self.sdf_sigma_spin.setSpecialValueText("disabled")
        self.sdf_sigma_spin.setFixedWidth(80)
        sdf_sig_row.addStretch()
        sdf_sig_row.addWidget(self.sdf_sigma_spin)
        lay.addLayout(sdf_sig_row)

        # ── MASK CLEANING ─────────────────────────────────────────────
        lay.addWidget(_section("MASK CLEANING"))

        self.strong_clean_cb = QCheckBox("Strong Clean  (morphological 3×3×3)")
        lay.addWidget(self.strong_clean_cb)

        # ── MESH SMOOTHING ────────────────────────────────────────────
        lay.addWidget(_section("MESH SMOOTHING"))

        self.taubin_cb = QCheckBox("Taubin Smoothing")
        lay.addWidget(self.taubin_cb)

        taubin_iter_row = QHBoxLayout()
        self._taubin_iter_lbl = _form_label("    Iterations")
        self.taubin_iter_spin = QSpinBox()
        self.taubin_iter_spin.setRange(1, 9999)
        self.taubin_iter_spin.setValue(10)
        self.taubin_iter_spin.setFixedWidth(80)
        taubin_iter_row.addWidget(self._taubin_iter_lbl)
        taubin_iter_row.addStretch()
        taubin_iter_row.addWidget(self.taubin_iter_spin)
        lay.addLayout(taubin_iter_row)

        taubin_lambda_row = QHBoxLayout()
        self._taubin_lambda_lbl = _form_label("    Lambda  λ")
        self.taubin_lambda_spin = QDoubleSpinBox()
        self.taubin_lambda_spin.setRange(0.01, 0.99)
        self.taubin_lambda_spin.setValue(0.5)
        self.taubin_lambda_spin.setSingleStep(0.05)
        self.taubin_lambda_spin.setDecimals(2)
        self.taubin_lambda_spin.setFixedWidth(80)
        taubin_lambda_row.addWidget(self._taubin_lambda_lbl)
        taubin_lambda_row.addStretch()
        taubin_lambda_row.addWidget(self.taubin_lambda_spin)
        lay.addLayout(taubin_lambda_row)

        taubin_nu_row = QHBoxLayout()
        self._taubin_nu_lbl = _form_label("    Nu  ν")
        self.taubin_nu_spin = QDoubleSpinBox()
        self.taubin_nu_spin.setRange(0.01, 0.99)
        self.taubin_nu_spin.setValue(0.5)
        self.taubin_nu_spin.setSingleStep(0.05)
        self.taubin_nu_spin.setDecimals(2)
        self.taubin_nu_spin.setFixedWidth(80)
        taubin_nu_row.addWidget(self._taubin_nu_lbl)
        taubin_nu_row.addStretch()
        taubin_nu_row.addWidget(self.taubin_nu_spin)
        lay.addLayout(taubin_nu_row)

        # ── SYNTHETIC MODE ────────────────────────────────────────────
        lay.addWidget(_section("SYNTHETIC MODE"))

        self.synthetic_cb = QCheckBox("Synthetic sphere test  (no file needed)")
        lay.addWidget(self.synthetic_cb)

        lay.addStretch()
        scroll.setWidget(content)
        outer.addWidget(scroll, 1)

        # ── RUN BUTTON ────────────────────────────────────────────────
        run_container = QWidget()
        run_container.setFixedHeight(60)
        run_container.setStyleSheet(f"background: {_PANEL_BG}; border-top: 1px solid {_BORDER};")
        rc_lay = QVBoxLayout(run_container)
        rc_lay.setContentsMargins(12, 8, 12, 8)

        self.run_btn = QPushButton("Run Pipeline")
        self.run_btn.setFixedHeight(38)
        self.run_btn.setFont(QFont("Segoe UI", 11, QFont.Weight.Bold))
        self.run_btn.setStyleSheet(
            f"QPushButton {{ background: {_RUN_BG}; color: #ffffff; border: none;"
            f"  border-radius: 6px; letter-spacing: 0.5px; }}"
            f"QPushButton:hover {{ background: {_RUN_H}; }}"
            f"QPushButton:pressed {{ background: {_RUN_P}; }}"
            f"QPushButton:disabled {{ background: {_RUN_DIS}; color: #555; }}"
        )
        self.run_btn.clicked.connect(self._on_run)
        rc_lay.addWidget(self.run_btn)

        outer.addWidget(run_container)

    # ------------------------------------------------------------------
    # Signal wiring
    # ------------------------------------------------------------------

    def _connect_signals(self) -> None:
        self.anti_alias_cb.toggled.connect(self._enforce_mutual_exclusion)
        self.no_sdf_cb.toggled.connect(self._enforce_mutual_exclusion)
        self.use_sdf_cb.toggled.connect(self._enforce_mutual_exclusion)
        self.taubin_cb.toggled.connect(self._enforce_mutual_exclusion)
        self.synthetic_cb.toggled.connect(self._enforce_mutual_exclusion)
        self._single_rb.toggled.connect(self._enforce_mutual_exclusion)
        self._all_rb.toggled.connect(self._enforce_mutual_exclusion)

        # Trigger label scan whenever the input path changes.
        self.input_path.textChanged.connect(self._start_label_scan)

    def _enforce_mutual_exclusion(self) -> None:
        aa_on      = self.anti_alias_cb.isChecked()
        no_sdf_on  = self.no_sdf_cb.isChecked()
        taubin_on  = self.taubin_cb.isChecked()
        synth_on   = self.synthetic_cb.isChecked()
        all_on     = self._all_rb.isChecked()

        # Anti-alias → force Use SDF off, disable SDF sigma
        if aa_on:
            self.use_sdf_cb.blockSignals(True)
            self.use_sdf_cb.setChecked(False)
            self.use_sdf_cb.blockSignals(False)
            self.no_sdf_cb.blockSignals(True)
            self.no_sdf_cb.setChecked(False)
            self.no_sdf_cb.blockSignals(False)

        # No-SDF → force Use SDF off
        if no_sdf_on and not aa_on:
            self.use_sdf_cb.blockSignals(True)
            self.use_sdf_cb.setChecked(False)
            self.use_sdf_cb.blockSignals(False)

        # Use SDF → clear the ablation checkboxes
        if self.use_sdf_cb.isChecked():
            self.no_sdf_cb.blockSignals(True)
            self.no_sdf_cb.setChecked(False)
            self.no_sdf_cb.blockSignals(False)
            self.anti_alias_cb.blockSignals(True)
            self.anti_alias_cb.setChecked(False)
            self.anti_alias_cb.blockSignals(False)

        # AA sigma: visible & enabled only when anti-alias is ON
        self._aa_sigma_lbl.setEnabled(aa_on)
        self.aa_sigma_spin.setEnabled(aa_on)

        # SDF sigma: disabled when anti-alias is ON
        self.sdf_sigma_spin.setEnabled(not aa_on)

        # Taubin sub-fields
        self._taubin_iter_lbl.setEnabled(taubin_on)
        self.taubin_iter_spin.setEnabled(taubin_on)
        self._taubin_lambda_lbl.setEnabled(taubin_on)
        self.taubin_lambda_spin.setEnabled(taubin_on)
        self._taubin_nu_lbl.setEnabled(taubin_on)
        self.taubin_nu_spin.setEnabled(taubin_on)

        # Synthetic mode → disable file/label/mode widgets
        self.input_path.setEnabled(not synth_on)
        self.browse_btn.setEnabled(not synth_on)
        self._single_rb.setEnabled(not synth_on)
        self._all_rb.setEnabled(not synth_on)

        # Label spinner: enabled only in Single mode (and not synthetic)
        label_active = not synth_on and not all_on
        self._label_num_lbl.setEnabled(label_active)
        self.label_spin.setEnabled(label_active)

    # ------------------------------------------------------------------
    # Label scanning
    # ------------------------------------------------------------------

    def _start_label_scan(self, path: str) -> None:
        path = path.strip()
        if not path:
            self._label_count_lbl.setText("Labels found: —")
            self._detected_labels = []
            self.label_spin.clear()
            return

        self._label_count_lbl.setText("Labels found: scanning…")

        if self._scan_worker and self._scan_worker.isRunning():
            self._scan_worker.scan_complete.disconnect()
            self._scan_worker.scan_error.disconnect()
            self._scan_worker.quit()

        self._scan_worker = LabelScanWorker(path, parent=self)
        self._scan_worker.scan_complete.connect(self._on_scan_complete)
        self._scan_worker.scan_error.connect(self._on_scan_error)
        self._scan_worker.start()

    def _on_scan_complete(self, count: int, labels: list) -> None:
        self._detected_labels = labels
        self._label_count_lbl.setText(f"Labels found: {count}")

        # Populate the label combobox with "ID — Name" entries.
        filepath = self.input_path.text().strip()
        try:
            from label_lut import get_lut_for_file
            lut = get_lut_for_file(filepath)
        except ImportError:
            lut = {}

        self.label_spin.blockSignals(True)
        self.label_spin.clear()
        for label in labels:
            name = lut.get(label)
            display = f"{label} — {name}" if name else str(label)
            self.label_spin.addItem(display, userData=label)
        self.label_spin.blockSignals(False)

        self.labels_ready.emit(filepath, labels)

    def _on_scan_error(self, msg: str) -> None:
        self._detected_labels = []
        self._label_count_lbl.setText("Labels found: error")
        self.label_spin.clear()
        self.labels_ready.emit("", [])

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _browse_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select NIfTI segmentation mask",
            "",
            "NIfTI / MGZ files (*.nii *.nii.gz *.mgz);;All files (*)",
        )
        if path:
            self.input_path.setText(path)
            # textChanged signal fires automatically → triggers _start_label_scan

    def _on_run(self) -> None:
        self.run_clicked.emit(self.get_params())

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------

    def get_params(self) -> dict:
        aa_on     = self.anti_alias_cb.isChecked()
        no_sdf_on = self.no_sdf_cb.isChecked()
        use_sdf   = self.use_sdf_cb.isChecked() and not no_sdf_on and not aa_on

        sdf_sigma_val = self.sdf_sigma_spin.value()
        sdf_sigma = None if (sdf_sigma_val == 0.0 or aa_on) else sdf_sigma_val

        taubin_on = self.taubin_cb.isChecked()

        label_data = self.label_spin.currentData()

        return {
            "input_path":          self.input_path.text().strip(),
            "label":               int(label_data) if label_data is not None else 0,
            "synthetic":           self.synthetic_cb.isChecked(),
            "use_sdf":             use_sdf,
            "no_sdf":              no_sdf_on,
            "anti_alias":          aa_on,
            "aa_sigma":            self.aa_sigma_spin.value(),
            "sdf_smoothing_sigma": sdf_sigma,
            "use_strong_clean":    self.strong_clean_cb.isChecked(),
            "taubin_iterations":   self.taubin_iter_spin.value() if taubin_on else None,
            "taubin_lambda":       self.taubin_lambda_spin.value(),
            "taubin_nu":           self.taubin_nu_spin.value(),
            # New keys — "all_labels" or "single_label"
            "mode":                "all_labels" if self._all_rb.isChecked() else "single_label",
            "detected_labels":     list(self._detected_labels),
        }

    def set_running(self, running: bool) -> None:
        self.run_btn.setEnabled(not running)
        self.run_btn.setText("Running…" if running else "Run Pipeline")
        self.browse_btn.setEnabled(not running)
        self._single_rb.setEnabled(not running)
        self._all_rb.setEnabled(not running)
