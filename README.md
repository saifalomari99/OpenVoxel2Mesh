# OpenVoxel2Mesh

**Template-free MRI segmentation to 3D surface mesh pipeline**

OpenVoxel2Mesh converts 3D MRI segmentation masks (`.nii`, `.nii.gz`, `.mgz`) into smooth, watertight triangular surface meshes — no anatomical templates required. It supports multiple mesh generation paths, optional smoothing and remeshing, and ships with a desktop GUI and a CLI.

Developed as a course project for ECE 278A — Digital Image Processing at the **University of California, Santa Barbara**.

**Team:** Saif Alomari · Rohan Koshy · Zeiler Randall-Reed · Wenhui Xi

![OpenVoxel2Mesh — reconstructed brain surface meshes](figures/brain_image_3D.png)

---

## Table of Contents

- [Features](#features)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Pipeline Options](#pipeline-options)
- [GUI](#gui)
- [Viewing Meshes](#viewing-meshes)
- [Output Naming](#output-naming)
- [Project Structure](#project-structure)

---

## Features

- Load `.nii`, `.nii.gz`, and `.mgz` segmentation masks
- Extract any integer label as a binary mask
- Three surface extraction paths: SDF (default), anti-alias occupancy, and binary marching cubes
- Optional Gaussian SDF smoothing, Taubin mesh smoothing, SDF upsampling (2×), and uniform remeshing
- Mesh quality metrics: vertex/face count, surface area, volume, watertightness
- Desktop GUI (PyQt6 + pyvistaqt) with embedded 3D viewport and label panel
- All-labels mode: process every label in parallel and view them assembled in anatomical position
- Automatic output naming — all pipeline variants coexist in the same directory

---

## Requirements

- Python 3.9 or later

---

## Installation

### 1. Get the code

**Option A — Git:**
```bash
git clone https://github.com/saifalomari99/OpenVoxel2Mesh.git
cd OpenVoxel2Mesh
```

**Option B — ZIP download:**
Click **Code → Download ZIP** on the [GitHub page](https://github.com/saifalomari99/OpenVoxel2Mesh), extract it, and open a terminal in the extracted folder.

### 2. Create a virtual environment

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate

# Windows
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. (Optional) Install GUI dependencies

If PyQt6 was not installed in step 3, install it manually:

```bash
pip install PyQt6
```

---

## Quick Start

### Run the CLI on a segmentation mask

```bash
python src/main.py --input data/your_mask.nii --label 17 --output-dir outputs
```

This runs the default SDF pipeline on label 17 and saves the mesh to `outputs/`.

### Smoke test with a synthetic sphere

```bash
python src/main.py --synthetic --output-dir outputs
```

### Launch the GUI

```bash
python run_gui.py
```

---

## Pipeline Options

All flags are optional. The default path is SDF → marching cubes.

![Pipeline overview](figures/pipeline_oberview.png)

| Flag | Default | Description |
|---|---|---|
| `--input PATH` | — | Input `.nii`, `.nii.gz`, or `.mgz` segmentation mask |
| `--label N` | `1` | Integer label to extract |
| `--output-dir DIR` | `outputs` | Output directory (filenames are auto-generated) |
| `--synthetic` | off | Use a synthetic sphere for testing |
| `--no-sdf` | off | Binary marching cubes baseline (skip SDF) |
| `--sdf-smoothing-sigma SIGMA` | off | Gaussian smoothing applied to the SDF before marching cubes (voxel units) |
| `--upsample-sdf` | off | Trilinearly upsample the SDF to 2× resolution before marching cubes |
| `--anti-alias` | off | Gaussian-smoothed occupancy path instead of SDF |
| `--aa-sigma SIGMA` | `1.0` | Gaussian sigma for anti-alias path (voxel units) |
| `--strong-clean` | off | Morphological closing + opening (3×3×3 kernel) after standard mask cleaning |
| `--taubin-iterations N` | off | Taubin mesh smoothing with N iteration pairs |
| `--taubin-lambda LAMBDA` | `0.5` | Taubin shrinkage factor |
| `--taubin-nu NU` | `0.5` | Taubin dilation factor |
| `--remesh-points N` | off | Uniformly remesh to ~N vertices after marching cubes |
| `--view` | off | Open interactive viewer after saving |

### Example commands

```bash
# Binary baseline (ablation)
python src/main.py --input data/mask.nii --label 17 --output-dir outputs --no-sdf

# SDF with Gaussian smoothing
python src/main.py --input data/mask.nii --label 17 --output-dir outputs --sdf-smoothing-sigma 1.5

# High-quality path: SDF upsampling + uniform remeshing
python src/main.py --input data/mask.nii --label 17 --output-dir outputs --upsample-sdf --remesh-points 5000

# Anti-alias occupancy path
python src/main.py --input data/mask.nii --label 17 --output-dir outputs --anti-alias --aa-sigma 1.0

# With Taubin mesh smoothing
python src/main.py --input data/mask.nii --label 17 --output-dir outputs --taubin-iterations 10
```

> **Note:** `--anti-alias` and `--sdf-smoothing-sigma` are mutually exclusive.
> If you use `--remesh-points N` without `--upsample-sdf` and the mesh has fewer than N vertices, the remesher clamps to the available count. Use `--upsample-sdf` first to produce a denser mesh.

---

## GUI

Launch the GUI with:

```bash
python run_gui.py
```

### Layout

| Region | Description |
|---|---|
| **Left panel** | Scrollable parameter form — input file, label, pipeline toggles, cleaning and smoothing options, Run button |
| **Center — 3D Viewport** | Embedded pyvistaqt/VTK viewer; renders the output mesh automatically after each run |
| **Right — Label panel** | Lists all labels found in the file with anatomical names (FreeSurfer/OASIS DKT31 CMA); checkboxes toggle mesh visibility in the viewport |
| **Bottom — Log panel** | Streams pipeline output in real time; has a Clear button |

![OpenVoxel2Mesh GUI](figures/GUI_viewer.png)

### All-labels mode

Select **All labels** in the GUI to process every non-zero label in the file concurrently. Progress streams to the log panel as each label finishes, and all meshes are displayed assembled in anatomical position when complete. Worker count is capped at `min(num_labels, cpu_count)`.

---

## Viewing Meshes

```bash
# Single mesh
python src/utils/view_mesh.py outputs/sub-01_label-17_sdf.ply

# Multiple meshes side by side (shared camera)
python src/utils/view_mesh.py mesh_a.ply mesh_b.ply mesh_c.ply

# Stack vertically
python src/utils/view_mesh.py mesh_a.ply mesh_b.ply --axis y

# All labels assembled in anatomical position
python src/utils/view_all_meshes.py --input data/mask.nii --output-dir outputs
```

Generated `.ply` files can also be opened in MeshLab, Blender, or Windows 3D Viewer.

---

## Output Naming

Filenames encode the input subject, label, and all active pipeline options so that every variant coexists in the same directory.

| Method | Example output |
|---|---|
| SDF (default) | `sub-01_label-17_sdf.ply` |
| Binary baseline | `sub-01_label-17_binary.ply` |
| SDF + σ=1.5 smoothing | `sub-01_label-17_sdf-s1.5.ply` |
| SDF + upsample | `sub-01_label-17_sdf-up2.ply` |
| SDF + upsample + remesh 5000 | `sub-01_label-17_sdf-up2-remesh5000.ply` |
| SDF + Taubin n=10 | `sub-01_label-17_sdf-taubin10.ply` |
| SDF + strong clean | `sub-01_label-17_sdf-sc.ply` |
| Anti-alias σ=1.0 | `sub-01_label-17_aa-s1.ply` |

OASIS-TRT-20 DKT31 CMA files are automatically recognized and their outputs are placed in `outputs/OASIS-TRT-20_DKT31_CMA/`. Unknown datasets fall back to a sanitized filename prefix.

---

## Project Structure

```text
OpenVoxel2Mesh/
├── README.md
├── requirements.txt
├── run_gui.py
├── data/                       ← place input segmentation masks here
├── outputs/                    ← generated meshes (gitignored)
└── src/
    ├── main.py                 orchestrator and CLI
    ├── io_utils.py             NIfTI / MGZ loading, label selection, mesh saving
    ├── mask_cleaning.py        connected component selection, hole filling, strong clean
    ├── mesh_generation.py      binary marching cubes path
    ├── sdf.py                  SDF generation, smoothing, upsampling, marching cubes
    ├── anti_alias.py           Gaussian-smoothed occupancy marching cubes
    ├── mesh_smoothing.py       Taubin mesh smoothing
    ├── mesh_remeshing.py       uniform remeshing via pyacvd
    ├── mesh_metrics.py         mesh statistics
    ├── label_lut.py            FreeSurfer and OASIS DKT31 CMA label lookup tables
    ├── parallel_runner.py      multi-label parallel pipeline execution
    └── utils/
        ├── view_mesh.py        single or multi-mesh viewer
        └── view_all_meshes.py  all-labels anatomical viewer
```

---

## Dependencies

| Package | Purpose |
|---|---|
| nibabel | NIfTI and MGZ file I/O |
| numpy | Array operations |
| scipy | Distance transforms, Gaussian filtering, morphological ops |
| scikit-image | Marching cubes surface extraction |
| trimesh | Mesh representation, export, smoothing |
| pillow | Image support used by trimesh |
| pyvista | Mesh processing and 3D visualization |
| pyacvd | Uniform remeshing via clustering |
| PyQt6 | Desktop GUI framework |