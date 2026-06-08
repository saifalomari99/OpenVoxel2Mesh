#!/usr/bin/env python3
"""
Shrinkage analysis: compare surface area and volume across pipeline configurations.

For each configuration the mesh is generated once and cached to disk.
Re-running the script loads the cached files instead of regenerating.

Run from the project root:

    # Synthetic sphere (default)
    python src/tests/shrinkage_table.py

    # Real NIfTI
    python src/tests/shrinkage_table.py --input data/OASIS-TRT-20-1_DKT31_CMA_labels.nii --label 6
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import trimesh

from io_utils import load_nifti_mask, save_mesh, select_label
from main import create_synthetic_sphere
from mask_cleaning import clean_mask
from mesh_generation import mask_to_mesh
from mesh_smoothing import taubin_smooth
from sdf import mask_to_mesh_sdf

PROJECT_ROOT = Path(__file__).parent.parent.parent

# Taubin iteration counts to sweep.
TAUBIN_RANGE = [5, 10, 20, 50]

# SDF Gaussian sigma values to sweep (None = SDF without Gaussian smoothing).
SDF_SIGMAS = [None, 0.5, 1.0]


# ---------------------------------------------------------------------------
# Config → file path and display label
# ---------------------------------------------------------------------------

def _config_path(output_dir, use_sdf, sdf_sigma, taubin_iters):
    parts = []
    if not use_sdf:
        parts.append("binary")
    else:
        parts.append("sdf")
        if sdf_sigma is not None:
            parts.append(f"s{sdf_sigma:g}")
    if taubin_iters is not None:
        parts.append(f"taubin{taubin_iters}")
    return Path(output_dir) / ("-".join(parts) + ".ply")


def _config_label(use_sdf, sdf_sigma, taubin_iters):
    if not use_sdf:
        base = "binary"
    elif sdf_sigma is None:
        base = "sdf"
    else:
        base = f"sdf (σ={sdf_sigma})"
    return base if taubin_iters is None else f"{base} + taubin n={taubin_iters}"


# ---------------------------------------------------------------------------
# Mesh generation and caching
# ---------------------------------------------------------------------------

def _build_mesh(mask, spacing, use_sdf, sdf_sigma, taubin_iters):
    cleaned = clean_mask(mask)
    if use_sdf:
        mesh = mask_to_mesh_sdf(cleaned, spacing=spacing, smoothing_sigma=sdf_sigma)
    else:
        mesh = mask_to_mesh(cleaned, spacing=spacing)
    if taubin_iters is not None:
        mesh = taubin_smooth(mesh, iterations=taubin_iters)
    return mesh


def get_or_generate(mask, spacing, output_dir, use_sdf, sdf_sigma, taubin_iters):
    path = _config_path(output_dir, use_sdf, sdf_sigma, taubin_iters)
    if path.exists():
        return trimesh.load(str(path), force="mesh")
    print(f"  generating {path.name} ...")
    mesh = _build_mesh(mask, spacing, use_sdf, sdf_sigma, taubin_iters)
    save_mesh(mesh, path)
    return mesh


# ---------------------------------------------------------------------------
# Table formatting
# ---------------------------------------------------------------------------

def _print_section(title, rows, baseline_area, baseline_vol):
    label_w = max(len(r["label"]) for r in rows) + 2
    col_w = {"area": 10, "da": 8, "vol": 10, "dv": 8, "wt": 10}

    header = (
        f"{'Method':<{label_w}}"
        f"  {'Area':>{col_w['area']}}"
        f"  {'Δ Area':>{col_w['da']}}"
        f"  {'Volume':>{col_w['vol']}}"
        f"  {'Δ Vol':>{col_w['dv']}}"
        f"  {'Watertight':>{col_w['wt']}}"
    )
    sep = "─" * len(header)

    print(f"\n{title}")
    print(header)
    print(sep)
    for r in rows:
        da = 100 * (r["area"] - baseline_area) / baseline_area
        dv = 100 * (r["vol"]  - baseline_vol)  / baseline_vol
        print(
            f"{r['label']:<{label_w}}"
            f"  {r['area']:>{col_w['area']}.2f}"
            f"  {da:>+{col_w['da']}.2f}%"
            f"  {r['vol']:>{col_w['vol']}.2f}"
            f"  {dv:>+{col_w['dv']}.2f}%"
            f"  {'yes' if r['watertight'] else 'no':>{col_w['wt']}}"
        )
    print(sep)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Shrinkage analysis across pipeline configurations."
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to a .nii / .nii.gz segmentation mask. Omit to use a synthetic sphere.",
    )
    parser.add_argument(
        "--label",
        type=int,
        default=1,
        help="Segmentation label to extract. Default: 1.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for cached meshes. Defaults to outputs/shrinkage_test/<source>/.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.input is not None:
        input_path = Path(args.input)
        if not input_path.exists():
            print(f"error: file not found: {input_path}", file=sys.stderr)
            sys.exit(1)
        print(f"Loading mask: {input_path}  (label {args.label})")
        mask_data, spacing = load_nifti_mask(str(input_path))
        mask = select_label(mask_data, args.label)
        source_tag = f"{input_path.name.split('.')[0]}_label{args.label}"
    else:
        print("Preparing synthetic sphere mask...")
        mask = create_synthetic_sphere()
        spacing = (1.0, 1.0, 1.0)
        source_tag = "synthetic"

    output_dir = Path(args.output_dir) if args.output_dir else (
        PROJECT_ROOT / "outputs" / "shrinkage_test" / source_tag
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Cache directory: {output_dir}")

    sections = [
        ("No post-processing", [
            (False, None, None),  # binary baseline
            (True,  None, None),  # sdf, no Gaussian
            (True,  0.5,  None),  # sdf σ=0.5
            (True,  1.0,  None),  # sdf σ=1.0
        ]),
        ("Binary + Taubin only", [
            (False, None, n) for n in TAUBIN_RANGE
        ]),
        ("SDF + Taubin", [
            (True, sigma, n)
            for sigma in SDF_SIGMAS
            for n in TAUBIN_RANGE
        ]),
    ]

    print("Loading / generating meshes...")
    all_configs = [cfg for _, cfgs in sections for cfg in cfgs]
    meshes = {}
    for cfg in all_configs:
        meshes[cfg] = get_or_generate(mask, spacing, output_dir, *cfg)

    baseline = meshes[(False, None, None)]
    baseline_area = baseline.area
    baseline_vol  = abs(baseline.volume)

    print(f"\nReference (binary baseline): area={baseline_area:.2f}  volume={baseline_vol:.2f}")
    if args.input:
        print(f"Spacing: {spacing[0]:.3f} x {spacing[1]:.3f} x {spacing[2]:.3f} mm  →  units are mm / mm³")

    for title, cfgs in sections:
        rows = [
            {
                "label":      _config_label(*cfg),
                "area":       meshes[cfg].area,
                "vol":        abs(meshes[cfg].volume),
                "watertight": meshes[cfg].is_watertight,
            }
            for cfg in cfgs
        ]
        _print_section(title, rows, baseline_area, baseline_vol)


if __name__ == "__main__":
    main()
