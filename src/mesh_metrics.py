def print_mesh_statistics(mesh):
    """Print basic mesh statistics for quick inspection."""
    print("\nMesh statistics")
    print("---------------")
    print(f"Vertices: {len(mesh.vertices)}")
    print(f"Faces: {len(mesh.faces)}")
    print(f"Surface area: {mesh.area:.4f}")
    print(f"Volume: {mesh.volume:.4f}")
    print(f"Watertight: {mesh.is_watertight}")
