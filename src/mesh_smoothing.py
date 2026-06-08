import trimesh
import trimesh.smoothing


def taubin_smooth(mesh, lamb=0.5, nu=0.5, iterations=10):
    """Apply Taubin smoothing to a mesh and return the result.

    Taubin smoothing alternates a shrinkage step (lambda) with a dilation step
    (nu) to reduce staircase artifacts without the volume loss of plain
    Laplacian smoothing.

    Parameters
    ----------
    lamb : float
        Shrinkage factor per positive step (0 < lamb < 1).
    nu : float
        Dilation factor per negative step (0 < nu < 1).
        For stability: 0 < 1/lamb - 1/nu < 0.1.
    iterations : int
        Number of lambda+nu pass pairs to run.
    """
    smoothed = mesh.copy()
    trimesh.smoothing.filter_taubin(smoothed, lamb=lamb, nu=nu, iterations=iterations)
    return smoothed
