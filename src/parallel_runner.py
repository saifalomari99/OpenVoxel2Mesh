"""Parallel Voxel2Mesh pipeline: process all non-zero labels concurrently.

Uses ProcessPoolExecutor so CPU-bound work runs on separate cores.

Public API
----------
get_unique_labels(nifti_path)           → sorted list of int labels
run_all_labels(input_path, output_dir,  → list of (label, ply_path|None)
               pipeline_params,
               on_progress=None)
"""

import os
import sys
import concurrent.futures
from pathlib import Path

# Directory that contains this file — used to make src/ importable in workers.
_SRC_DIR = str(Path(__file__).resolve().parent)


def _ensure_src_importable() -> None:
    """Add src/ to PYTHONPATH so spawned worker processes can import pipeline modules."""
    existing = os.environ.get("PYTHONPATH", "")
    parts = [p for p in existing.split(os.pathsep) if p]
    if _SRC_DIR not in parts:
        parts.insert(0, _SRC_DIR)
        os.environ["PYTHONPATH"] = os.pathsep.join(parts)


def get_unique_labels(nifti_path: str) -> list:
    """Return a sorted list of every unique non-zero integer label in the volume."""
    import nibabel as nib
    import numpy as np

    img  = nib.load(str(nifti_path))
    data = img.get_fdata()
    unique = np.unique(data.astype(int))
    return sorted(int(v) for v in unique if v != 0)


# ---------------------------------------------------------------------------
# Worker function — must be a top-level callable so ProcessPoolExecutor can
# pickle it by reference (module + qualname).
# ---------------------------------------------------------------------------

def _run_one_label(task: dict):
    """Execute the full pipeline for one label in a worker process.

    task keys
    ---------
    src_dir        Path to src/ — added to sys.path so pipeline modules import.
    input_path     NIfTI file.
    output_dir     Root output directory.
    label          Integer label to process.
    pipeline_kwargs  Forwarded verbatim to run_pipeline().
    path_kwargs    Forwarded verbatim to build_output_path().

    Returns
    -------
    (label: int, ply_path: str)
    """
    src_dir = task["src_dir"]
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    import main as pipeline_main
    from io_utils import load_nifti_mask, select_label

    label       = task["label"]
    input_path  = task["input_path"]
    output_dir  = task["output_dir"]
    p_kw        = task["pipeline_kwargs"]
    path_kw     = task["path_kwargs"]

    mask_data, spacing = load_nifti_mask(input_path)
    input_stem  = Path(input_path).name.split(".")[0]
    output_path = pipeline_main.build_output_path(input_stem, output_dir, label, **path_kw)

    binary_mask = select_label(mask_data, label)
    pipeline_main.run_pipeline(binary_mask, output_path, spacing=spacing, **p_kw)

    return label, str(Path(output_path).resolve())


# ---------------------------------------------------------------------------

def run_all_labels(
    input_path,
    output_dir,
    pipeline_params: dict,
    on_progress=None,
) -> list:
    """Run the pipeline in parallel for every non-zero label detected in the volume.

    Parameters
    ----------
    input_path      Path to the NIfTI segmentation mask.
    output_dir      Root directory for output meshes.
    pipeline_params Dict with the same keys as ParamPanel.get_params().
    on_progress     Optional callable: on_progress(label, done, total, error_msg)
                    called in the calling thread after each label finishes.

    Returns
    -------
    List of (label, ply_path_or_None) pairs sorted by completion order.
    """
    # Must be set before creating the executor so worker processes inherit it.
    _ensure_src_importable()

    labels = get_unique_labels(input_path)
    total  = len(labels)
    if total == 0:
        return []

    use_sdf   = pipeline_params.get("use_sdf", True)
    sdf_sigma = pipeline_params.get("sdf_smoothing_sigma")
    taubin_it = pipeline_params.get("taubin_iterations")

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
        anti_alias          = pipeline_params.get("anti_alias", False),
        aa_sigma            = pipeline_params.get("aa_sigma", 1.0),
        use_strong_clean    = pipeline_params.get("use_strong_clean", False),
        taubin_iterations   = taubin_it,
        taubin_lambda       = pipeline_params.get("taubin_lambda", 0.5),
        taubin_nu           = pipeline_params.get("taubin_nu", 0.5),
        upsample_sdf        = False,
        remesh_points       = None,
        view                = False,
    )

    n_workers = min(total, os.cpu_count() or 1)
    tasks = [
        {
            "label":           label,
            "input_path":      str(input_path),
            "output_dir":      str(output_dir),
            "pipeline_kwargs": pipeline_kwargs,
            "path_kwargs":     path_kwargs,
            "src_dir":         _SRC_DIR,
        }
        for label in labels
    ]

    results = []
    done    = 0

    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as executor:
        future_map = {executor.submit(_run_one_label, t): t["label"] for t in tasks}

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
            if on_progress:
                on_progress(lab, done, total, error_msg)

    return results
