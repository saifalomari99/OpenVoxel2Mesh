"""Entry point for the Voxel2Mesh v2.7.0 GUI."""

import sys
from pathlib import Path

# Ensure src/ is on sys.path before any pipeline imports are triggered.
_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)


def launch() -> None:
    from PyQt6.QtWidgets import QApplication
    from PyQt6.QtGui import QSurfaceFormat, QIcon

    # Request an OpenGL compatibility profile so the fixed-function pipeline
    # (glLightfv, glColorMaterial, etc.) is available on all drivers.
    fmt = QSurfaceFormat()
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CompatibilityProfile)
    fmt.setDepthBufferSize(24)
    fmt.setSamples(4)
    QSurfaceFormat.setDefaultFormat(fmt)

    app = QApplication(sys.argv)
    app.setApplicationName("OpenVoxel2Mesh")
    app.setApplicationVersion("2.7.1")
    app.setStyle("Fusion")

    # Global dark palette via stylesheet
    app.setStyleSheet("""
        QMainWindow, QWidget { background-color: #1e1e28; color: #d8d8e8; }
        QToolTip { background: #2a2a38; color: #d8d8e8; border: 1px solid #3a3a50; }
    """)

    from .main_window import MainWindow

    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    launch()
