"""QThread worker that runs the Voxel2Mesh pipeline without blocking the GUI."""

import sys
import traceback
from pathlib import Path
from typing import Any

from PyQt6.QtCore import QThread, pyqtSignal

from .stream_redirector import StreamRedirector, StreamContext

# Ensure src/ is in sys.path so the existing script-style imports work.
_SRC_DIR = str(Path(__file__).resolve().parents[2] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)


class PipelineWorker(QThread):
    """Runs run_pipeline() in a background thread.

    Signals
    -------
    output(str)         Live text from stdout/stderr.
    finished(str)       Absolute path to the saved .ply file.
    error(str)          Error message if the pipeline raised an exception.
    """

    output   = pyqtSignal(str)
    finished = pyqtSignal(str)
    error    = pyqtSignal(str)

    def __init__(self, params: dict, output_dir: str = "outputs", parent=None) -> None:
        super().__init__(parent)
        self._params     = params
        self._output_dir = output_dir

    def run(self) -> None:
        redirector = StreamRedirector()
        redirector.text_written.connect(self.output)

        with StreamContext(redirector):
            try:
                self._execute()
            except Exception:
                msg = traceback.format_exc()
                self.error.emit(msg)

    # ------------------------------------------------------------------

    def _execute(self) -> None:
        # Late imports – src/ must already be in sys.path
        import main as pipeline_main
        from io_utils import load_nifti_mask, select_label

        p = self._params

        # Resolve path_kwargs and pipeline_kwargs (mirrors src/main.py CLI logic)
        use_sdf    = p["use_sdf"]
        sdf_sigma  = p["sdf_smoothing_sigma"]
        taubin_it  = p["taubin_iterations"]
        output_dir = self._output_dir

        path_kwargs = dict(
            use_sdf              = use_sdf,
            sdf_smoothing_sigma  = sdf_sigma,
            taubin_iterations    = taubin_it,
            upsample_sdf         = False,
            remesh_points        = None,
        )

        pipeline_kwargs = dict(
            use_sdf              = use_sdf,
            sdf_smoothing_sigma  = sdf_sigma,
            anti_alias           = p["anti_alias"],
            aa_sigma             = p["aa_sigma"],
            use_strong_clean     = p["use_strong_clean"],
            taubin_iterations    = taubin_it,
            taubin_lambda        = p["taubin_lambda"],
            taubin_nu            = p["taubin_nu"],
            upsample_sdf         = False,
            remesh_points        = None,
            view                 = False,
        )

        if p["synthetic"]:
            print("Running synthetic sphere test…")
            binary_mask = pipeline_main.create_synthetic_sphere()
            output_path = pipeline_main.build_output_path(
                "synthetic", output_dir, p["label"], **path_kwargs
            )
        else:
            input_path = p["input_path"]
            if not input_path:
                raise ValueError("No input file selected.")
            print(f"Loading mask: {input_path}")
            mask_data, spacing = load_nifti_mask(input_path)
            pipeline_kwargs["spacing"] = spacing

            input_stem = Path(input_path).name.split(".")[0]
            output_path = pipeline_main.build_output_path(
                input_stem, output_dir, p["label"], **path_kwargs
            )

            print(f"Selecting label: {p['label']}")
            binary_mask = select_label(mask_data, p["label"])

        pipeline_main.run_pipeline(binary_mask, output_path, **pipeline_kwargs)

        abs_path = str(Path(output_path).resolve())
        print(f"\nMesh saved → {abs_path}")
        self.finished.emit(abs_path)
