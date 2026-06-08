import numpy as np
import trimesh
from skimage import measure


def mask_to_mesh(binary_mask, spacing=(1.0, 1.0, 1.0)):
    """Convert a cleaned binary mask into a triangular surface mesh."""
    if not np.any(binary_mask):
        raise ValueError("Cannot generate a mesh from an empty mask.")

    # Marching cubes extracts the surface at the boundary between 0 and 1.
    vertices, faces, _normals, _values = measure.marching_cubes(
        binary_mask.astype(float),
        level=0.5,
        spacing=spacing,
    )

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
    mesh.fix_normals()

    # A watertight mesh can report negative volume if its faces point inward.
    # Flip it so the printed volume is easier to interpret.
    if mesh.is_watertight and mesh.volume < 0:
        mesh.invert()

    # TODO: Add signed distance function step.
    # TODO: Add mesh smoothing step.
    # TODO: Add mesh remeshing step.

    return mesh
