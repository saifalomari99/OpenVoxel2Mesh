#!/usr/bin/env python3
"""
View all label meshes from a Voxel2Mesh run assembled in anatomical position.

Each mesh is displayed using its raw vertex coordinates — no translation or
grid offset — so all structures assemble into a complete colourised brain atlas.

Usage
-----
Explicit paths:
    python src/utils/view_all_meshes.py file1.ply file2.ply ...

Auto-discover from output directory:
    python src/utils/view_all_meshes.py --input data/brain.nii --output-dir outputs

Options
-------
    --input PATH        Original NIfTI file — auto-discovers .ply files from --output-dir.
    --output-dir DIR    Directory to search when --input is given (default: outputs).
    --max-faces N       Per-mesh face cap for the in-memory preview (default: 5000).
"""

import argparse
import colorsys
import re
import sys
from pathlib import Path

import numpy as np
import trimesh


# ---------------------------------------------------------------------------
# Color generation
# ---------------------------------------------------------------------------

def _distinct_colors(n: int) -> list:
    """Return N visually distinct RGBA colors distributed across the HSV hue wheel."""
    colors = []
    for i in range(n):
        hue = i / max(n, 1)
        r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 0.95)
        colors.append([int(r * 255), int(g * 255), int(b * 255), 220])
    return colors


# ---------------------------------------------------------------------------
# Decimation (in-memory only — source files are never touched)
# ---------------------------------------------------------------------------

def _decimate(mesh: trimesh.Trimesh, max_faces: int) -> trimesh.Trimesh:
    """Return a copy of mesh with at most max_faces faces (in-memory only).

    Tries trimesh's quadric decimation first (requires fast_simplification),
    then falls back to pyvista's decimate filter (already a project dependency).
    Source files are never touched.
    """
    if len(mesh.faces) <= max_faces:
        return mesh.copy()

    # Attempt 1: trimesh built-in (needs fast_simplification package).
    try:
        return mesh.simplify_quadric_decimation(max_faces)
    except Exception:
        pass

    # Attempt 2: pyvista decimate (vtkDecimatePro, no extra deps needed).
    try:
        import pyvista as pv

        faces_pv = np.column_stack(
            [np.full(len(mesh.faces), 3, dtype=np.int32), mesh.faces]
        ).ravel()
        pv_mesh  = pv.PolyData(mesh.vertices.astype(float), faces_pv)
        ratio    = max(0.0, 1.0 - max_faces / len(mesh.faces))
        dec      = pv_mesh.decimate(ratio)

        pts   = np.asarray(dec.points)
        fdata = dec.faces.reshape(-1, 4)[:, 1:]   # strip leading "3" counts
        return trimesh.Trimesh(vertices=pts, faces=fdata, process=False)
    except Exception:
        pass

    # Last resort: return unmodified copy.
    return mesh.copy()


# ---------------------------------------------------------------------------
# Statistics table
# ---------------------------------------------------------------------------

def _print_table(entries: list) -> None:
    header = f"\n{'Label':>8}  {'Vertices':>10}  {'Faces':>10}  {'Area (mm²)':>12}  Watertight"
    sep    = "-" * (len(header) - 1)
    print(header)
    print(sep)
    for label, mesh in entries:
        wt = "yes" if mesh.is_watertight else "no"
        print(
            f"{str(label):>8}  {len(mesh.vertices):>10,}  {len(mesh.faces):>10,}"
            f"  {mesh.area:>12.2f}  {wt}"
        )
    print()


# ---------------------------------------------------------------------------
# Label extraction from filename
# ---------------------------------------------------------------------------

def _label_from_path(path: Path):
    """Extract integer label from filename (e.g. sub-01_label-6_sdf.ply → 6)."""
    m = re.search(r"label-(\d+)", path.stem)
    return int(m.group(1)) if m else path.stem


# ---------------------------------------------------------------------------
# Pyvista viewer — anatomical positioning (no offset)
# ---------------------------------------------------------------------------

def _show_with_pyvista(entries: list, colors: list) -> None:
    """Open a pyvista window showing all meshes in their anatomical positions.

    Raw vertex coordinates are used — no translation or grid offset — so all
    label meshes assemble into a complete colourised brain atlas.
    """
    import pyvista as pv

    plotter = pv.Plotter(window_size=[1400, 900])

    # Key light (upper-right-front) + fill light (lower-left-back)
    plotter.add_light(
        pv.Light(position=(1, 1, 1), light_type="scene light", intensity=0.8)
    )
    plotter.add_light(
        pv.Light(position=(-1, -0.5, -1), light_type="scene light", intensity=0.3)
    )

    legend_entries = []

    for idx, (label, mesh) in enumerate(entries):
        # No offset: use raw vertices so structures sit in anatomical position.
        faces_flat = np.column_stack(
            [np.full(len(mesh.faces), 3, dtype=np.int32), mesh.faces]
        ).ravel()
        pv_mesh = pv.PolyData(mesh.vertices.astype(float), faces_flat)

        r, g, b, _ = colors[idx % len(colors)]
        color_hex  = f"#{r:02x}{g:02x}{b:02x}"
        label_str  = f"Label {label}"

        plotter.add_mesh(
            pv_mesh,
            color=color_hex,
            label=label_str,
            smooth_shading=True,
            pbr=False,
            ambient=0.3,
            diffuse=0.7,
            specular=0.2,
            specular_power=15,
        )
        legend_entries.append([label_str, color_hex])

    plotter.add_legend(legend_entries)
    plotter.show(title="Voxel2Mesh — All Labels")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="View all label meshes assembled in anatomical position."
    )
    parser.add_argument(
        "meshes",
        nargs="*",
        metavar="FILE",
        help=".ply file(s) to display.",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Original NIfTI file — auto-discovers output .ply files from --output-dir.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory to search for .ply files when --input is given (default: outputs).",
    )
    parser.add_argument(
        "--max-faces",
        type=int,
        default=5000,
        metavar="N",
        help="Max faces per mesh in the preview (decimated in-memory; default: 5000).",
    )
    args = parser.parse_args()

    # ── Collect paths ──────────────────────────────────────────────────
    ply_paths = [Path(p) for p in args.meshes]

    if not ply_paths and args.input:
        ply_paths = sorted(Path(args.output_dir).rglob("*.ply"))
        if not ply_paths:
            print(
                f"error: no .ply files found under {args.output_dir!r}", file=sys.stderr
            )
            sys.exit(1)

    if not ply_paths:
        print(
            "error: provide .ply file arguments, or use --input with --output-dir",
            file=sys.stderr,
        )
        sys.exit(1)

    # ── Load meshes ────────────────────────────────────────────────────
    entries = []
    for path in ply_paths:
        if not path.exists():
            print(f"warning: file not found, skipping: {path}", file=sys.stderr)
            continue
        try:
            mesh  = trimesh.load(str(path), force="mesh")
            label = _label_from_path(path)
            entries.append((label, mesh))
        except Exception as exc:
            print(f"warning: failed to load {path}: {exc}", file=sys.stderr)

    if not entries:
        print("error: no meshes could be loaded", file=sys.stderr)
        sys.exit(1)

    n      = len(entries)
    colors = _distinct_colors(n)

    # ── Color legend (stdout) ──────────────────────────────────────────
    print(f"\nLoaded {n} mesh(es)  (preview decimated to ≤{args.max_faces} faces each)")
    for idx, (label, _) in enumerate(entries):
        r, g, b, _ = colors[idx % len(colors)]
        print(f"  Label {label:<6}  →  RGB({r:3d}, {g:3d}, {b:3d})")

    # ── Full-resolution stats table ────────────────────────────────────
    _print_table(entries)

    # ── Decimate in-memory for fast viewer ────────────────────────────
    preview = [(label, _decimate(mesh, args.max_faces)) for label, mesh in entries]

    # ── Open pyvista viewer ────────────────────────────────────────────
    _show_with_pyvista(preview, colors)


if __name__ == "__main__":
    main()
