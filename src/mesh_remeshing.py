import numpy as np
import pyacvd
import pyvista as pv
import trimesh


def _trimesh_to_pyvista(mesh):
    """Convert a trimesh.Trimesh to a pyvista.PolyData"""
    # pyvista face array: [3, v0, v1, v2, 3, v3, v4, v5, ...]
    faces = np.hstack([np.full((len(mesh.faces), 1), 3, dtype=np.int_), mesh.faces])
    return pv.PolyData(mesh.vertices, faces)


def _pyvista_to_trimesh(pv_mesh):
    """Convert a pyvista.PolyData (all-triangle) back to a trimesh.Trimesh"""
    # pyvista stores faces as a flat array: [3, v0, v1, v2, 3, ...]
    faces = pv_mesh.faces.reshape(-1, 4)[:, 1:]
    return trimesh.Trimesh(
        vertices=np.asarray(pv_mesh.points),
        faces=faces,
        process=True,
    )


def remesh_uniform(mesh, n_points):
    """Uniformly remesh a trimesh surface to approximately n_points vertices.

    Uses pyacvd clustering-based remeshing
    Parameters
    ----------
    mesh : trimesh.Trimesh
        Input surface (typically the direct output of marching cubes).
    n_points : int
        Target vertex count for the remeshed surface.

    Returns
    -------
    trimesh.Trimesh
        Remeshed surface with approximately n_points vertices and ~2×n_points
        faces (each interior vertex has ~6 neighbours in an isotropic mesh).
    """
    pv_mesh = _trimesh_to_pyvista(mesh)

    if n_points > pv_mesh.n_points:
        print(
            f"  [remesh] Warning: requested {n_points} vertices but mesh only has "
            f"{pv_mesh.n_points}. Clamping to {pv_mesh.n_points}. "
            f"Use --upsample-sdf to get a denser input mesh before remeshing."
        )
        n_points = pv_mesh.n_points

    clus = pyacvd.Clustering(pv_mesh)
    clus.cluster(n_points)
    remeshed_pv = clus.create_mesh()

    result = _pyvista_to_trimesh(remeshed_pv)
    result.fix_normals()
    if result.is_watertight and result.volume < 0:
        result.invert()

    return result
