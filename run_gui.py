"""Launch the Voxel2Mesh v2.7.0 desktop GUI.

Usage:
    python run_gui.py
"""

import sys
from pathlib import Path

# Add src/ to sys.path so the existing script-style imports in src/main.py
# (e.g. `from io_utils import ...`) continue to work without modification.
_SRC_DIR = str(Path(__file__).resolve().parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from src.frontend.app import launch

if __name__ == "__main__":
    launch()
