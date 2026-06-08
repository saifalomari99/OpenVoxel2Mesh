"""MainWindow: assembles the three-region layout."""

import sys
from pathlib import Path

from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QHBoxLayout, QSplitter, QStatusBar, QLabel,
)
from PyQt6.QtCore import Qt, pyqtSlot, QThread

from .param_panel         import ParamPanel
from .viewport_3d         import Viewport3D
from .log_panel           import LogPanel
from .pipeline_worker     import PipelineWorker
from .all_labels_worker   import AllLabelsPipelineWorker
from .label_panel         import LabelPanel

# Project root so that outputs/ resolves correctly regardless of cwd
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_OUTPUT_DIR   = str(_PROJECT_ROOT / "outputs")


class MainWindow(QMainWindow):

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("OpenVoxel2Mesh v2.7.1")
        self.setMinimumSize(1100, 700)
        self.resize(1560, 800)

        self._worker:             QThread | None = None
        self._last_single_label:  int | None = None
        self._build_ui()
        self._build_status_bar()

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        central = QWidget()
        central.setStyleSheet("background: #16161e;")
        self.setCentralWidget(central)

        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # Left panel (fixed width, no splitter involvement)
        self._params = ParamPanel()
        self._params.run_clicked.connect(self._on_run)
        root_layout.addWidget(self._params)

        # Vertical separator between left panel and centre
        sep = QWidget()
        sep.setFixedWidth(1)
        sep.setStyleSheet("background: #2e2e40;")
        root_layout.addWidget(sep)

        # Centre: viewport + log in a vertical QSplitter
        self._vsplit = QSplitter(Qt.Orientation.Vertical)
        self._vsplit.setStyleSheet(
            "QSplitter::handle { background: #2e2e40; height: 3px; }"
        )

        self._viewport = Viewport3D()
        self._viewport.setStyleSheet("background: #1c1c24;")

        self._log = LogPanel()
        self._log.setMinimumHeight(80)

        self._vsplit.addWidget(self._viewport)
        self._vsplit.addWidget(self._log)
        self._vsplit.setSizes([550, 160])
        self._vsplit.setCollapsible(0, False)

        # Right: label panel
        self._label_panel = LabelPanel()

        # Horizontal splitter: (viewport+log) | label-panel
        self._hsplit = QSplitter(Qt.Orientation.Horizontal)
        self._hsplit.setStyleSheet(
            "QSplitter::handle { background: #2e2e40; width: 3px; }"
        )
        self._hsplit.addWidget(self._vsplit)
        self._hsplit.addWidget(self._label_panel)
        self._hsplit.setSizes([1260, 260])
        self._hsplit.setCollapsible(0, False)
        self._hsplit.setCollapsible(1, False)

        root_layout.addWidget(self._hsplit, 1)

        # ── Signal wiring ──────────────────────────────────────────────

        # Label-panel population / clearing
        self._params.labels_ready.connect(self._on_labels_ready)
        self._params.input_path.textChanged.connect(
            lambda p: self._label_panel.clear() if not p.strip() else None
        )
        self._params.synthetic_cb.toggled.connect(
            lambda on: self._label_panel.clear() if on else None
        )

        # Real-time mesh visibility — only active when in all-labels mode
        self._label_panel.visibility_changed.connect(self._on_visibility_changed)

        # Switching back to "All labels" resets checkboxes silently
        self._params._all_rb.toggled.connect(self._on_mode_switch_to_all)

    def _build_status_bar(self) -> None:
        sb = QStatusBar()
        sb.setStyleSheet(
            "QStatusBar { background: #12121a; color: #666677; font-size: 10px; }"
            "QStatusBar::item { border: none; }"
        )
        self.setStatusBar(sb)
        self._status_lbl = QLabel("Ready")
        self._status_lbl.setStyleSheet("color: #666677;")
        sb.addWidget(self._status_lbl)

        version_lbl = QLabel("OpenVoxel2Mesh  v2.7.1")
        version_lbl.setStyleSheet("color: #444455; padding-right: 8px;")
        sb.addPermanentWidget(version_lbl)

    # ------------------------------------------------------------------
    # Label-panel wiring
    # ------------------------------------------------------------------

    @pyqtSlot(str, list)
    def _on_labels_ready(self, filepath: str, labels: list) -> None:
        if not filepath or not labels:
            self._label_panel.clear()
            return
        try:
            from label_lut import get_lut_for_file
            lut = get_lut_for_file(filepath)
        except ImportError:
            lut = {}
        self._label_panel.populate(labels, lut)

    @pyqtSlot(int, bool)
    def _on_visibility_changed(self, label: int, visible: bool) -> None:
        """Relay checkbox toggle to viewport — only acts in all-labels mode."""
        if self._params._all_rb.isChecked():
            self._viewport.set_mesh_visibility(label, visible)

    @pyqtSlot(bool)
    def _on_mode_switch_to_all(self, checked: bool) -> None:
        """Reset all checkboxes silently when the user switches to all-labels mode."""
        if checked:
            self._label_panel.select_all(silent=True)

    # ------------------------------------------------------------------
    # Pipeline dispatch
    # ------------------------------------------------------------------

    @pyqtSlot(dict)
    def _on_run(self, params: dict) -> None:
        if self._worker and self._worker.isRunning():
            return

        self._params.set_running(True)
        self._status_lbl.setText("Running pipeline…")
        self._log.clear()
        self._log.append("─── Pipeline started ───\n")

        if params.get("mode") == "all_labels":
            # Always process ALL labels — checkboxes control post-load visibility only.
            self._worker = AllLabelsPipelineWorker(
                params, output_dir=_OUTPUT_DIR, parent=self
            )
            self._worker.output.connect(self._on_output)
            self._worker.finished_all.connect(self._on_finished_all)
            self._worker.error.connect(self._on_error)
        else:
            self._last_single_label = params.get("label")
            self._worker = PipelineWorker(params, output_dir=_OUTPUT_DIR, parent=self)
            self._worker.output.connect(self._on_output)
            self._worker.finished.connect(self._on_finished)
            self._worker.error.connect(self._on_error)

        self._worker.start()

    # ------------------------------------------------------------------
    # Common slots
    # ------------------------------------------------------------------

    @pyqtSlot(str)
    def _on_output(self, text: str) -> None:
        self._log.append(text)

    @pyqtSlot(str)
    def _on_error(self, msg: str) -> None:
        self._params.set_running(False)
        self._status_lbl.setText("Pipeline failed  —  see log")
        self._log.append(f"\n[ERROR]\n{msg}\n")

    # ------------------------------------------------------------------
    # Single-label finish
    # ------------------------------------------------------------------

    @pyqtSlot(str)
    def _on_finished(self, ply_path: str) -> None:
        self._params.set_running(False)
        self._status_lbl.setText(f"Done  —  {ply_path}")
        self._log.append("\n─── Pipeline finished ───\n")
        self._load_mesh(ply_path)
        # Highlight just the active label in the right panel (display-only, no signals)
        if self._last_single_label is not None:
            self._label_panel.highlight_single(self._last_single_label)

    # ------------------------------------------------------------------
    # All-labels finish
    # ------------------------------------------------------------------

    @pyqtSlot(list)
    def _on_finished_all(self, ply_paths: list) -> None:
        self._params.set_running(False)
        n = len(ply_paths)
        self._log.append(f"\n─── All labels finished  ({n} mesh(es)) ───\n")

        if not ply_paths:
            self._status_lbl.setText("Done  —  no meshes generated")
            return

        self._log.append(f"[3D Viewer] Loading {n} mesh(es) in anatomical positions…\n")
        try:
            loaded = self._viewport.load_all_meshes(ply_paths)
            self._status_lbl.setText(f"Done  —  {loaded} mesh(es) displayed")
            self._log.append(f"[3D Viewer] {loaded} mesh(es) loaded.\n")

            # Apply initial visibility from the current checkbox states.
            # All checkboxes default to checked, so this is a no-op unless the
            # user changed them before hitting Run.
            for label, visible in self._label_panel.get_visibility_states().items():
                self._viewport.set_mesh_visibility(label, visible)

        except Exception as exc:
            self._status_lbl.setText("Done  —  viewer error (see log)")
            self._log.append(f"[GUI] Failed to load meshes into viewport: {exc}\n")

    # ------------------------------------------------------------------
    # Mesh loading
    # ------------------------------------------------------------------

    def _load_mesh(self, ply_path: str) -> None:
        path = Path(ply_path)
        if not path.exists():
            self._log.append(f"[GUI] Output file not found: {ply_path}\n")
            return
        try:
            import trimesh
            mesh = trimesh.load(str(path), force="mesh")
            n_v = len(mesh.vertices)
            n_f = len(mesh.faces)
            self._log.append(
                f"\n[3D Viewer] Loaded mesh  —  {n_v:,} vertices  /  {n_f:,} faces\n"
            )
            self._viewport.load_mesh(str(path))
        except Exception as exc:
            self._log.append(f"[GUI] Failed to load mesh for viewer: {exc}\n")
