#!/usr/bin/env python3
"""
View one or more meshes in the trimesh interactive viewer.

Single mesh:
    python src/utils/view_mesh.py outputs/OASIS-TRT-20_DKT31_CMA/sub-01_label-6_sdf.ply

Multiple meshes (laid out side-by-side, shared camera — rotate together):
    python src/utils/view_mesh.py mesh_a.ply mesh_b.ply mesh_c.ply

Options:
    --axis {x,y,z}   Layout axis (default: x)
    --gap FLOAT      Fractional gap between meshes, e.g. 0.1 = 10% of each mesh's extent (default: 0.15)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import trimesh

# Visually distinct RGBA colors cycled across meshes.
_COLORS = [
    [102, 194, 165, 220],  # teal
    [252, 141,  98, 220],  # orange
    [141, 160, 203, 220],  # lavender
    [231, 138, 195, 220],  # pink
    [166, 216,  84, 220],  # green
    [255, 217,  47, 220],  # yellow
]

_AXIS = {"x": 0, "y": 1, "z": 2}


def _print_stats(label, mesh):
    print(f"\n{label}")
    print(f"  vertices:   {len(mesh.vertices)}")
    print(f"  faces:      {len(mesh.faces)}")
    print(f"  area:       {mesh.area:.2f}")
    print(f"  volume:     {mesh.volume:.2f}")
    print(f"  watertight: {mesh.is_watertight}")


def _build_scene(meshes, axis, gap):
    """Place meshes side-by-side along `axis`, centered at their own centroids."""
    ax = _AXIS[axis]
    scene = trimesh.Scene()
    cursor = 0.0

    for i, mesh in enumerate(meshes):
        colored = mesh.copy()
        colored.visual.vertex_colors = _COLORS[i % len(_COLORS)]

        extent = colored.extents[ax]
        half = extent / 2.0

        # Translate: center the mesh at origin, then shift to layout position.
        T = np.eye(4)
        T[:3, 3] = -colored.centroid
        T[ax, 3] += cursor + half

        scene.add_geometry(colored, transform=T)
        cursor += extent * (1.0 + gap)

    return scene


def main():
    parser = argparse.ArgumentParser(
        description="View one or more meshes in the trimesh viewer."
    )
    parser.add_argument(
        "meshes",
        nargs="+",
        metavar="FILE",
        help="Mesh file(s) to display (.ply, .obj, .stl, ...).",
    )
    parser.add_argument(
        "--axis",
        choices=["x", "y", "z"],
        default="x",
        help="Axis along which to lay out multiple meshes (default: x).",
    )
    parser.add_argument(
        "--gap",
        type=float,
        default=0.15,
        metavar="FLOAT",
        help="Fractional gap between meshes as a fraction of each mesh's extent (default: 0.15).",
    )
    args = parser.parse_args()

    meshes = []
    for path_str in args.meshes:
        path = Path(path_str)
        if not path.exists():
            print(f"error: file not found: {path}", file=sys.stderr)
            sys.exit(1)
        meshes.append((path, trimesh.load(str(path), force="mesh")))

    for path, mesh in meshes:
        _print_stats(path.name, mesh)

    if len(meshes) == 1:
        meshes[0][1].show()
    else:
        scene = _build_scene([m for _, m in meshes], axis=args.axis, gap=args.gap)
        scene.show()


if __name__ == "__main__":
    main()
