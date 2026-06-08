"""QThread worker that runs the Voxel2Mesh pipeline for all labels in parallel."""

import os
import sys
import traceback
import concurrent.futures
from pathlib import Path

from PyQt6.QtCore import QThread, pyqtSignal

# Ensure src/ is importable (mirrors the pattern in pipeline_worker.py).
_SRC_DIR = str(Path(__file__).resolve().parents[2] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)


class AllLabelsPipelineWorker(QThread):
    """Runs the pipeline in parallel for a set of labels.

    When params contains a non-empty "checked_labels" list, only those labels
    are processed.  If "checked_labels" is absent or empty the worker falls
    back to scanning every non-zero label in the file.

    Signals
    -------
    output(str)          Live progress messages streamed to the log panel.
    finished_all(list)   Absolute .ply paths for every successfully built mesh.
    error(str)           Full traceback if an unhandled exception occurred.
    """

    output       = pyqtSignal(str)
    finished_all = pyqtSignal(list)
    error        = pyqtSignal(str)

    def __init__(self, params: dict, output_dir: str, parent=None) -> None:
        super().__init__(parent)
        self._params     = params
        self._output_dir = output_dir

    # ------------------------------------------------------------------

    def run(self) -> None:
        try:
            self._execute()
        except Exception:
            self.error.emit(traceback.format_exc())

    def _execute(self) -> None:
        from parallel_runner import (
            get_unique_labels,
            _run_one_label,
            _ensure_src_importable,
        )

        p          = self._params
        input_path = p.get("input_path", "").strip()
        if not input_path:
            raise ValueError("No input file selected.")

        # ── Determine label list ──────────────────────────────────────
        checked = p.get("checked_labels")
        if checked:
            labels = sorted(int(l) for l in checked)
            self.output.emit(
                f"Processing {len(labels)} checked label(s): {labels}\n"
            )
        else:
            self.output.emit(f"Scanning labels in {input_path}…\n")
            labels = get_unique_labels(input_path)
            if not labels:
                self.output.emit("No non-zero labels found in the volume.\n")
                self.finished_all.emit([])
                return
            self.output.emit(f"Found {len(labels)} label(s): {labels}\n")

        n = len(labels)
        if n == 0:
            self.output.emit("No labels selected.\n")
            self.finished_all.emit([])
            return

        n_workers = min(n, os.cpu_count() or 1)
        self.output.emit(
            f"Starting parallel pipeline  ({n} labels, "
            f"up to {n_workers} workers)…\n\n"
        )

        # ── Build pipeline kwargs (mirrors parallel_runner.run_all_labels) ──
        use_sdf   = p.get("use_sdf", True)
        sdf_sigma = p.get("sdf_smoothing_sigma")
        taubin_it = p.get("taubin_iterations")

        path_kwargs = dict(
            use_sdf             = use_sdf,
            sdf_smoothing_sigma = sdf_sigma,
            taubin_iterations   = taubin_it,
            upsample_sdf        = False,
            remesh_points       = None,
        )
        pipeline_kwargs = dict(
            use_sdf             = use_sdf,
            sdf_smoothing_sigma = sdf_sigma,
            anti_alias          = p.get("anti_alias", False),
            aa_sigma            = p.get("aa_sigma", 1.0),
            use_strong_clean    = p.get("use_strong_clean", False),
            taubin_iterations   = taubin_it,
            taubin_lambda       = p.get("taubin_lambda", 0.5),
            taubin_nu           = p.get("taubin_nu", 0.5),
            upsample_sdf        = False,
            remesh_points       = None,
            view                = False,
        )

        _ensure_src_importable()

        tasks = [
            {
                "label":           label,
                "input_path":      str(input_path),
                "output_dir":      str(self._output_dir),
                "pipeline_kwargs": pipeline_kwargs,
                "path_kwargs":     path_kwargs,
                "src_dir":         _SRC_DIR,
            }
            for label in labels
        ]

        # ── Run in parallel ───────────────────────────────────────────
        results = []
        done    = 0

        with concurrent.futures.ProcessPoolExecutor(
            max_workers=n_workers
        ) as executor:
            future_map = {
                executor.submit(_run_one_label, t): t["label"] for t in tasks
            }

            for future in concurrent.futures.as_completed(future_map):
                lab = future_map[future]
                done += 1
                error_msg = None
                ply_path  = None
                try:
                    _, ply_path = future.result()
                except Exception as exc:
                    error_msg = str(exc)

                results.append((lab, ply_path))
                if error_msg:
                    self.output.emit(
                        f"  [ERROR] Label {lab} failed: {error_msg}\n"
                    )
                else:
                    self.output.emit(f"  Label {lab} done  ({done}/{n})\n")

        ply_paths = [path for _, path in results if path is not None]
        n_ok  = len(ply_paths)
        n_err = len(results) - n_ok
        self.output.emit(
            f"\nAll labels processed:  {n_ok} succeeded"
            + (f",  {n_err} failed" if n_err else "")
            + "\n"
        )

        self.finished_all.emit(ply_paths)
