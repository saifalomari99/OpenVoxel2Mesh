import numpy as np
from scipy import ndimage
from skimage import measure
import trimesh


def mask_to_mesh_aa(mask, spacing=(1.0, 1.0, 1.0), sigma=1.0):
    """Convert a binary mask to a mesh via Gaussian-smoothed occupancy.

    mask → float → gaussian_filter(sigma) → marching cubes at level=0.5.
    """
    smooth = ndimage.gaussian_filter(mask.astype(float), sigma=sigma)

    if not np.any(smooth > 0.5) or not np.any(smooth < 0.5):
        raise ValueError("Smoothed mask has no 0.5-crossing; sigma may be too large or mask empty.")

    vertices, faces, _normals, _values = measure.marching_cubes(
        smooth,
        level=0.5,
        spacing=spacing,
    )

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
    mesh.fix_normals()
    if mesh.is_watertight and mesh.volume < 0:
        mesh.invert()

    return mesh
