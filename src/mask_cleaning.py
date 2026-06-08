import numpy as np
from scipy import ndimage


def keep_largest_connected_component(binary_mask):
    """Keep only the largest connected foreground component in a 3D binary mask."""
    # Label each connected foreground region.
    labeled_mask, num_components = ndimage.label(binary_mask)

    if num_components == 0:
        raise ValueError("The selected label produced an empty mask.")

    # Count the number of voxels in each connected component.
    component_sizes = np.bincount(labeled_mask.ravel())
    component_sizes[0] = 0  # Ignore background.

    largest_label = component_sizes.argmax()
    return labeled_mask == largest_label


def fill_internal_holes(binary_mask):
    """Fill holes inside a 3D binary mask."""
    # binary_fill_holes treats background regions fully enclosed by foreground
    # as holes and changes them to foreground.
    return ndimage.binary_fill_holes(binary_mask)


def strong_clean(binary_mask):
    """Morphological closing then opening with a 3x3x3 kernel.

    Closing fills narrow gaps and small holes; opening removes thin
    protrusions and small noise islands.
    """
    struct = np.ones((3, 3, 3), dtype=bool)
    closed = ndimage.binary_closing(binary_mask, structure=struct)
    opened = ndimage.binary_opening(closed, structure=struct)
    return opened


def clean_mask(binary_mask):
    """Run the Version 1 mask cleaning steps."""
    largest_component = keep_largest_connected_component(binary_mask)
    filled_mask = fill_internal_holes(largest_component)
    return filled_mask.astype(bool)
