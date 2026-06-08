from pathlib import Path

import nibabel as nib
import numpy as np


def load_nifti_mask(input_path):
    """Load a 3D NIfTI segmentation mask and return image data plus voxel spacing."""
    path = Path(input_path)

    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    # Nibabel reads .nii, .nii.gz, and .mgz medical image files.
    image = nib.load(str(path))
    data = image.get_fdata()

    if data.ndim != 3:
        raise ValueError(f"Expected a 3D mask, but got data with shape {data.shape}")

    # Header zooms store the physical voxel size along each axis.
    spacing = image.header.get_zooms()[:3]

    return data, spacing


def select_label(mask_data, label):
    """Convert one integer label from a segmentation mask into a binary mask."""
    # Segmentation masks often load as floating-point arrays, so compare to the
    # requested label and store the result as a compact boolean array.
    return np.asarray(mask_data == label, dtype=bool)


def save_mesh(mesh, output_path):
    """Save a trimesh mesh to disk."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    mesh.export(str(path))
    print(f"Saved mesh to: {path}")
