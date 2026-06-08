import numpy as np
from scipy import ndimage
from skimage import measure
import trimesh


def mask_to_sdf(mask, voxel_size=(1.0, 1.0, 1.0)):
    """Convert a binary mask to a signed distance field.

    Sign convention: positive outside, negative inside, zero at boundary.
    voxel_size controls physical spacing along each axis for anisotropic volumes.
    """
    voxel_size = tuple(voxel_size)
    # distance_transform_edt gives each *foreground* voxel its distance to the nearest background.
    # edt(~mask): outside voxels are foreground → each gets its distance to nearest inside voxel.
    exterior_dist = ndimage.distance_transform_edt(~mask, sampling=voxel_size)
    # edt(mask):  inside voxels are foreground → each gets its distance to nearest outside voxel.
    interior_dist = ndimage.distance_transform_edt(mask, sampling=voxel_size)
    # exterior_dist > 0 for outside, 0 inside  →  +exterior_dist keeps outside positive.
    # interior_dist > 0 for inside,  0 outside →  -interior_dist keeps inside negative.
    return exterior_dist - interior_dist


def sdf_to_mesh(sdf, spacing=(1.0, 1.0, 1.0), smoothing_sigma=None):
    """Run marching cubes at level=0 on an SDF with optional prior Gaussian smoothing.

    smoothing_sigma is in voxel units. Pass None to skip smoothing.
    """
    field = sdf
    if smoothing_sigma is not None:
        field = ndimage.gaussian_filter(sdf, sigma=smoothing_sigma)

    if not np.any(field < 0):
        raise ValueError("SDF has no negative region; the mask may be empty or invalid.")

    vertices, faces, _normals, _values = measure.marching_cubes(
        field,
        level=0.0,
        spacing=spacing,
    )

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
    mesh.fix_normals()
    if mesh.is_watertight and mesh.volume < 0:
        mesh.invert()

    return mesh


def mask_to_mesh_sdf(mask, spacing=(1.0, 1.0, 1.0), smoothing_sigma=None):
    """mask → SDF → optional Gaussian smoothing → mesh."""
    sdf = mask_to_sdf(mask, voxel_size=spacing)
    return sdf_to_mesh(sdf, spacing=spacing, smoothing_sigma=smoothing_sigma)



def upsample_sdf(sdf, spacing, zoom_factor=2):
    """Trilinearly upsample an SDF and return (upsampled_field, new_spacing).
    """
    upsampled = ndimage.zoom(sdf, zoom=zoom_factor, order=1)
    new_spacing = tuple(s / zoom_factor for s in spacing)
    return upsampled, new_spacing


def mask_to_mesh_sdf_upsampled(mask, spacing=(1.0, 1.0, 1.0), smoothing_sigma=None, zoom_factor=2):
    """mask → SDF → optional Gaussian smoothing (native res) → trilinear upsample → marching cubes.
    """
    sdf = mask_to_sdf(mask, voxel_size=spacing)
    field = ndimage.gaussian_filter(sdf, sigma=smoothing_sigma) if smoothing_sigma is not None else sdf
    upsampled_field, mc_spacing = upsample_sdf(field, spacing, zoom_factor=zoom_factor)
    return sdf_to_mesh(upsampled_field, spacing=mc_spacing, smoothing_sigma=None)
