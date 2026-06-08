import argparse
import re
from pathlib import Path

import numpy as np

from io_utils import load_nifti_mask, save_mesh, select_label
from mask_cleaning import clean_mask, strong_clean
from mesh_generation import mask_to_mesh
from mesh_metrics import print_mesh_statistics
from mesh_remeshing import remesh_uniform
from mesh_smoothing import taubin_smooth
from sdf import mask_to_mesh_sdf, mask_to_mesh_sdf_upsampled
from anti_alias import mask_to_mesh_aa
from sdf import mask_to_mesh_sdf

# Maps a compiled regex to an output subdirectory name and a filename-stem builder.
# The regex must capture whatever is needed by the stem lambda (e.g. subject number).
# Add a new entry here when a new dataset is introduced.
DATASET_REGISTRY = {
    "OASIS-TRT-20_DKT31_CMA": {
        "pattern": re.compile(r"OASIS-TRT-20-(\d+)_DKT31_CMA_labels"),
        "subdir": "OASIS-TRT-20_DKT31_CMA",
        "stem": lambda m, label, method: f"sub-{int(m.group(1)):02d}_label-{label}_{method}",
    },
}


def _method_tag(use_sdf, sdf_smoothing_sigma, taubin_iterations=None, upsample_sdf=False, remesh_points=None):
    parts = ["binary"] if not use_sdf else (
        ["sdf"] if sdf_smoothing_sigma is None else [f"sdf-s{sdf_smoothing_sigma:g}"]
    )
    if use_sdf and upsample_sdf:
        parts.append("up2")
    if taubin_iterations is not None:
        parts.append(f"taubin{taubin_iterations}")
    if remesh_points is not None:
        parts.append(f"remesh{remesh_points}")
    return "-".join(parts)


def build_output_path(input_stem, output_dir, label, use_sdf, sdf_smoothing_sigma, taubin_iterations=None, upsample_sdf=False, remesh_points=None):
    """Map an input filename stem to a structured output .ply path.

    Known datasets land in a dedicated subdirectory with a structured name.
    Unknown inputs go directly into output_dir with a sanitized prefix.
    """
    method = _method_tag(use_sdf, sdf_smoothing_sigma, taubin_iterations, upsample_sdf=upsample_sdf, remesh_points=remesh_points)
    base = Path(output_dir)

    for info in DATASET_REGISTRY.values():
        m = info["pattern"].search(input_stem)
        if m:
            filename = info["stem"](m, label, method) + ".ply"
            return base / info["subdir"] / filename

    # Unknown dataset: keep only safe filename characters, cap at 16 chars.
    prefix = re.sub(r"[^A-Za-z0-9_-]", "_", input_stem)[:16].rstrip("_-")
    return base / f"{prefix}_label-{label}_{method}.ply"


def create_synthetic_sphere(shape=(64, 64, 64), radius=20):
    """Create a simple 3D binary sphere mask for testing the full pipeline."""
    center = np.array(shape) / 2.0

    # Build x, y, z coordinate grids for every voxel in the volume.
    z, y, x = np.indices(shape)
    coordinates = np.stack((z, y, x), axis=-1)

    # Compute each voxel's distance from the center and keep voxels inside the radius.
    distances = np.linalg.norm(coordinates - center, axis=-1)
    sphere_mask = distances <= radius

    return sphere_mask


def run_pipeline(
    binary_mask,
    output_path,
    spacing=(1.0, 1.0, 1.0),
    use_sdf=True,
    sdf_smoothing_sigma=None,
    anti_alias=False,
    aa_sigma=1.0,
    use_strong_clean=False,
    taubin_iterations=None,
    taubin_lambda=0.5,
    taubin_nu=0.5,
    upsample_sdf=False,
    remesh_points=None,
    view=False,
):
    """Clean a binary mask, generate a mesh, save it, and print statistics.

    use_sdf=True  → mask → SDF → optional Gaussian smoothing → marching cubes at level=0
    anti_alias    → mask → float → Gaussian smoothing → marching cubes at level=0.5
    both False    → mask → marching cubes at level=0.5 (baseline for ablation)
    use_strong_clean: apply morphological closing + opening after standard cleaning.
    taubin_iterations: number of Taubin passes; None disables Taubin smoothing.
    upsample_sdf: trilinearly upsample the SDF to 2× before marching cubes (SDF path only).
    remesh_points: target vertex count for uniform remeshing after MC (and after Taubin if set).
    """
    print("Cleaning mask...")
    cleaned_mask = clean_mask(binary_mask)

    if use_sdf:
        if upsample_sdf:
            label = "upsampled-SDF" if sdf_smoothing_sigma is None else f"upsampled-smoothed-SDF (σ={sdf_smoothing_sigma})"
            print(f"Generating mesh via {label} + marching cubes...")
            mesh = mask_to_mesh_sdf_upsampled(cleaned_mask, spacing=spacing, smoothing_sigma=sdf_smoothing_sigma)
        else:
            label = "SDF" if sdf_smoothing_sigma is None else f"smoothed-SDF (σ={sdf_smoothing_sigma})"
            print(f"Generating mesh via {label} + marching cubes...")
            mesh = mask_to_mesh_sdf(cleaned_mask, spacing=spacing, smoothing_sigma=sdf_smoothing_sigma)
    else:
        print("Generating mesh with binary marching cubes (baseline)...")
        mesh = mask_to_mesh(cleaned_mask, spacing=spacing)

    if taubin_iterations is not None:
        print(f"Applying Taubin smoothing (λ={taubin_lambda}, ν={taubin_nu}, {taubin_iterations} iterations)...")
        mesh = taubin_smooth(mesh, lamb=taubin_lambda, nu=taubin_nu, iterations=taubin_iterations)

    if remesh_points is not None:
        print(f"Remeshing to ~{remesh_points} vertices (uniform clustering)...")
        mesh = remesh_uniform(mesh, n_points=remesh_points)

    save_mesh(mesh, output_path)
    print_mesh_statistics(mesh)

    if view:
        mesh.show()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Template-free MRI segmentation mask to mesh pipeline."
    )

    parser.add_argument(
        "--input",
        type=str,
        help="Path to an input .nii, .nii.gz, or .mgz segmentation mask.",
    )
    parser.add_argument(
        "--label",
        type=int,
        default=1,
        help="Segmentation label to convert into a mesh. Default: 1.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory where output meshes are saved. Filenames are generated automatically. Default: outputs/.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate and mesh a synthetic 3D sphere instead of loading a file.",
    )
    parser.add_argument(
        "--no-sdf",
        action="store_true",
        help="Skip the SDF stage and run binary marching cubes directly (ablation baseline).",
    )
    parser.add_argument(
        "--view",
        action="store_true",
        help="Open an interactive trimesh viewer after saving the mesh.",
    )
    parser.add_argument(
        "--strong-clean",
        action="store_true",
        help="Apply morphological closing + opening (3x3x3 kernel) after standard mask cleaning.",
    )
    parser.add_argument(
        "--anti-alias",
        action="store_true",
        help="Use Gaussian-smoothed occupancy instead of SDF (ablation: smoothed occupancy vs. SDF).",
    )
    parser.add_argument(
        "--aa-sigma",
        type=float,
        default=1.0,
        metavar="SIGMA",
        help="Gaussian sigma for anti-aliased mask smoothing (voxel units). Default: 1.0.",
    )
    parser.add_argument(
        "--sdf-smoothing-sigma",
        type=float,
        default=None,
        metavar="SIGMA",
        help="Gaussian smoothing sigma (voxel units) applied to the SDF before marching cubes.",
    )
    parser.add_argument(
        "--taubin-iterations",
        type=int,
        default=None,
        metavar="N",
        help="Enable Taubin mesh smoothing and run N lambda+nu pass pairs.",
    )
    parser.add_argument(
        "--taubin-lambda",
        type=float,
        default=0.5,
        metavar="LAMBDA",
        help="Taubin shrinkage factor (0 < lambda < 1). Default: 0.5.",
    )
    parser.add_argument(
        "--taubin-nu",
        type=float,
        default=0.5,
        metavar="NU",
        help="Taubin dilation factor (0 < nu < 1). Default: 0.5.",
    )
    parser.add_argument(
        "--upsample-sdf",
        action="store_true",
        help=(
            "Trilinearly upsample the SDF to 2× resolution before marching cubes "
            "(SDF path only). MC has 8× more cube-edge midpoints to locate the zero "
            "crossing, reducing staircase artefacts. Output tag: sdf-up2."
        ),
    )
    parser.add_argument(
        "--remesh-points",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Uniformly remesh the surface to approximately N vertices after marching "
            "cubes (and after Taubin smoothing if enabled). Uses pyacvd clustering-based "
            "remeshing to replace MC's irregular triangles with a near-isotropic "
            "tessellation. Recommended starting value: 5000–15000. Output tag: remesh{N}."
        ),
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if args.anti_alias and args.sdf_smoothing_sigma is not None:
        raise ValueError("--anti-alias and --sdf-smoothing-sigma are mutually exclusive.")

    use_sdf = not args.no_sdf and not args.anti_alias
    pipeline_kwargs = dict(
        use_sdf=use_sdf,
        sdf_smoothing_sigma=args.sdf_smoothing_sigma,
        anti_alias=args.anti_alias,
        aa_sigma=args.aa_sigma,
        use_strong_clean=args.strong_clean,
        taubin_iterations=args.taubin_iterations,
        taubin_lambda=args.taubin_lambda,
        taubin_nu=args.taubin_nu,
        upsample_sdf=args.upsample_sdf,
        remesh_points=args.remesh_points,
        view=args.view,
    )
    path_kwargs = dict(
        use_sdf=use_sdf,
        sdf_smoothing_sigma=args.sdf_smoothing_sigma,
        taubin_iterations=args.taubin_iterations,
        upsample_sdf=args.upsample_sdf,
        remesh_points=args.remesh_points,
    )

    if args.synthetic:
        print("Running synthetic sphere test...")
        binary_mask = create_synthetic_sphere()
        output_path = build_output_path("synthetic", args.output_dir, args.label, **path_kwargs)
        run_pipeline(binary_mask, output_path, **pipeline_kwargs)
        return

    if args.input is None:
        raise ValueError("Please provide --input, or use --synthetic for test mode.")

    print(f"Loading mask: {args.input}")
    mask_data, spacing = load_nifti_mask(args.input)

    input_stem = Path(args.input).name.split(".")[0]
    output_path = build_output_path(input_stem, args.output_dir, args.label, **path_kwargs)

    print(f"Selecting label: {args.label}")
    binary_mask = select_label(mask_data, args.label)

    run_pipeline(binary_mask, output_path, spacing=spacing, **pipeline_kwargs)


    # TODO: Add ablation study experiments.


if __name__ == "__main__":
    main()
