"""
Inline 3D mesh viewport.

Two rendering modes are supported, selected by which public method is called:

single-mesh (load_mesh)
    Launches ``src/utils/view_mesh.py <path>`` as a subprocess.  The subprocess
    runs the trimesh SceneViewer; its pyglet window is reparented into a
    _NativeHost widget via Win32 SetParent.

all-labels (load_all_meshes)
    Creates a pyvistaqt.QtInteractor widget embedded directly as a Qt child
    (no subprocess).  All meshes are added in their raw anatomical coordinates
    so the structures assemble into a full colorised brain atlas.

Strategy for single-mesh embedding
-----------------------------------
1. Launch ``src/utils/view_mesh.py <path>`` as a subprocess.
2. Poll every 150 ms until the subprocess's pyglet window appears (detected
   via Win32 EnumWindows filtered by process-ID).
3. Reparent the pyglet window as a native child of a _NativeHost widget.
   _NativeHost carries WA_PaintOnScreen=True, bypassing Qt's QBackingStore
   blit so the native child window's pixels show through directly.
4. A repeating 100 ms poke timer posts synthetic WM_MOUSEMOVE messages for
   5 seconds to wake pyglet's render loop.
5. resizeEvent keeps the embedded window sized to fill the host widget.
"""

from __future__ import annotations

import colorsys
import re
import sys
import subprocess
from pathlib import Path

import numpy as np
import pyvista as pv
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (
    QLabel, QSizePolicy, QStackedWidget, QVBoxLayout, QWidget,
)

# ---------------------------------------------------------------------------
# Win32 helpers  (Windows only)
# ---------------------------------------------------------------------------

if sys.platform == "win32":
    import ctypes
    import ctypes.wintypes as _wt

    _u32 = ctypes.windll.user32

    _GWL_STYLE     = -16
    _WS_CAPTION    = 0x00C00000
    _WS_THICKFRAME = 0x00040000
    _WS_MINIMIZEBOX= 0x00020000
    _WS_MAXIMIZEBOX= 0x00010000
    _WS_SYSMENU    = 0x00080000
    _WS_CHILD      = 0x40000000
    _WM_MOUSEMOVE  = 0x0200

    _WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, _wt.HWND, _wt.LPARAM)

    def _hwnd_for_pid(pid: int) -> int | None:
        """Return the first visible top-level HWND owned by *pid*, or None."""
        found: list[int] = []

        @_WNDENUMPROC
        def _cb(hwnd: int, _: int) -> bool:
            if _u32.IsWindowVisible(hwnd):
                out = _wt.DWORD()
                _u32.GetWindowThreadProcessId(hwnd, ctypes.byref(out))
                if out.value == pid:
                    found.append(hwnd)
            return True

        _u32.EnumWindows(_cb, 0)
        return found[0] if found else None

    def _strip_decorations(hwnd: int) -> None:
        style = _u32.GetWindowLongW(hwnd, _GWL_STYLE)
        style &= ~(
            _WS_CAPTION | _WS_THICKFRAME |
            _WS_MINIMIZEBOX | _WS_MAXIMIZEBOX | _WS_SYSMENU
        )
        style |= _WS_CHILD
        _u32.SetWindowLongW(hwnd, _GWL_STYLE, style)

    def _resize_child(hwnd: int, w: int, h: int) -> None:
        _u32.MoveWindow(hwnd, 0, 0, max(w, 1), max(h, 1), True)
        _u32.ShowWindow(hwnd, 1)   # SW_SHOWNORMAL

    def _poke(hwnd: int, cx: int, cy: int) -> None:
        """Post WM_MOUSEMOVE to wake pyglet's render loop."""
        lparam = ctypes.c_long((cy << 16) | (cx & 0xFFFF)).value
        _u32.SetFocus(hwnd)
        _u32.PostMessageW(hwnd, _WM_MOUSEMOVE, 0, lparam)

    _WIN32 = True

    class _NativeHost(QWidget):
        def __init__(self, parent: QWidget | None = None) -> None:
            super().__init__(parent)
            self.setAttribute(Qt.WidgetAttribute.WA_PaintOnScreen, True)
            self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
            self.setAttribute(Qt.WidgetAttribute.WA_NativeWindow, True)
            self.setSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
            )

        def paintEngine(self):          # noqa: N802
            return None

else:
    _WIN32 = False


# ---------------------------------------------------------------------------
# View-mesh script path
# ---------------------------------------------------------------------------

_VIEW_SCRIPT = str(
    Path(__file__).resolve().parents[2] / "src" / "utils" / "view_mesh.py"
)

_POLL_INTERVAL_MS = 150
_POLL_TIMEOUT_MS  = 30_000
_POKE_INTERVAL_MS = 100
_POKE_DURATION_MS = 5_000


# ---------------------------------------------------------------------------
# Color helper (shared between load_all_meshes and view_all_meshes.py)
# ---------------------------------------------------------------------------

def _hsv_hex(index: int, total: int) -> str:
    """Return a hex color string for *index* of *total* using the HSV hue wheel."""
    hue = index / max(total, 1)
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 0.95)
    return f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"


# ---------------------------------------------------------------------------
# Viewport widget
# ---------------------------------------------------------------------------

class Viewport3D(QWidget):
    """3-D mesh viewport — embeds either a trimesh or a pyvistaqt renderer."""

    # Stack page indices
    _PAGE_PLACEHOLDER = 0
    _PAGE_NATIVE      = 1   # trimesh/pyglet embedded window (single mesh)
    _PAGE_PYVISTA     = 2   # pyvistaqt QtInteractor (all labels)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(400, 300)

        self._proc:        subprocess.Popen | None = None
        self._hwnd:        int | None = None
        self._host:        "_NativeHost | None" = None
        self._poll_ms:     int = 0
        self._poke_count:  int = 0
        self._pv_plotter   = None   # pyvistaqt.QtInteractor, created lazily
        self._mesh_actors: dict[int, object] = {}   # label → vtkActor

        # Poll timer — searches for the subprocess window.
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(_POLL_INTERVAL_MS)
        self._poll_timer.timeout.connect(self._poll)

        # Poke timer — wakes pyglet's render loop after embedding.
        self._poke_timer = QTimer(self)
        self._poke_timer.setInterval(_POKE_INTERVAL_MS)
        self._poke_timer.timeout.connect(self._wake_viewer)

        # ── Layout: stacked (placeholder | native host | pyvista) ─────────
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self._stack = QStackedWidget()
        outer.addWidget(self._stack)

        # Page 0 — placeholder
        self._placeholder = QLabel("No mesh loaded")
        self._placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._placeholder.setStyleSheet("color: #555566; font-size: 14px;")
        self._placeholder.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self._stack.addWidget(self._placeholder)   # index 0

        # Page 1 (native host) and Page 2 (pyvistaqt) are added lazily.

    # ── Public API ────────────────────────────────────────────────────────

    def load_mesh(self, path: str) -> None:
        """Launch the trimesh viewer for *path* and embed it in this panel."""
        self._cleanup()

        if not _WIN32:
            self._placeholder.setText(
                f"3-D viewer embedding requires Windows.\n"
                f"Run:  python src/utils/view_mesh.py  {path}"
            )
            self._stack.setCurrentIndex(self._PAGE_PLACEHOLDER)
            return

        self._placeholder.setText("Loading 3D viewer…")
        self._stack.setCurrentIndex(self._PAGE_PLACEHOLDER)

        si = subprocess.STARTUPINFO()
        si.dwFlags      |= subprocess.STARTF_USESHOWWINDOW
        si.wShowWindow   = 0

        self._proc = subprocess.Popen(
            [sys.executable, _VIEW_SCRIPT, path],
            startupinfo=si,
        )
        self._poll_ms = 0
        self._poll_timer.start()

    def load_all_meshes(self, ply_paths: list) -> None:
        """Display all meshes in anatomical positions inside the pyvistaqt widget.

        Each mesh is loaded from its .ply file, converted to pyvista.PolyData,
        and added to an embedded QtInteractor using its raw vertex coordinates —
        no translation or grid offset.  The structures naturally assemble into
        a complete colourised brain atlas.
        """
        from pyvistaqt import QtInteractor
        import trimesh

        self._cleanup()

        if not ply_paths:
            self._placeholder.setText("No meshes to display.")
            self._stack.setCurrentIndex(self._PAGE_PLACEHOLDER)
            return

        # Lazy-create the pyvistaqt QtInteractor widget.
        if self._pv_plotter is None:
            self._pv_plotter = QtInteractor(parent=self)
            self._stack.addWidget(self._pv_plotter)   # index 2

        self._pv_plotter.clear()
        self._mesh_actors.clear()

        # Key light (upper-right-front) + fill light (lower-left-back)
        self._pv_plotter.add_light(
            pv.Light(position=(1, 1, 1), light_type="scene light", intensity=0.8)
        )
        self._pv_plotter.add_light(
            pv.Light(position=(-1, -0.5, -1), light_type="scene light", intensity=0.3)
        )

        n = len(ply_paths)
        loaded = 0

        for i, ply_path in enumerate(ply_paths):
            label = self._label_from_path(ply_path)
            try:
                mesh = trimesh.load(str(ply_path), force="mesh")
                faces_flat = np.column_stack(
                    [np.full(len(mesh.faces), 3, dtype=np.int32), mesh.faces]
                ).ravel()
                pv_mesh = pv.PolyData(mesh.vertices.astype(float), faces_flat)
                actor = self._pv_plotter.add_mesh(
                    pv_mesh,
                    color=_hsv_hex(i, n),
                    smooth_shading=True,
                    pbr=False,
                    ambient=0.3,
                    diffuse=0.7,
                    specular=0.2,
                    specular_power=15,
                    opacity=1.0,
                )
                if label is not None and actor is not None:
                    self._mesh_actors[label] = actor
                loaded += 1
            except Exception:
                pass

        self._pv_plotter.reset_camera()
        self._stack.setCurrentWidget(self._pv_plotter)

        return loaded

    def set_mesh_visibility(self, label: int, visible: bool) -> None:
        """Show or hide the actor for *label* without reloading anything.

        Safe to call when no all-labels run has been performed — does nothing.
        """
        actor = self._mesh_actors.get(label)
        if actor is None or self._pv_plotter is None:
            return
        try:
            actor.SetVisibility(int(visible))
            self._pv_plotter.render()
        except Exception:
            pass

    def clear_mesh(self) -> None:
        self._cleanup()
        self._mesh_actors.clear()
        self._placeholder.setText("No mesh loaded")
        self._stack.setCurrentIndex(self._PAGE_PLACEHOLDER)

    @staticmethod
    def _label_from_path(ply_path: str) -> int | None:
        """Extract the label integer from a PLY filename like sub-01_label-17_sdf.ply."""
        m = re.search(r'label-(\d+)', Path(ply_path).name)
        return int(m.group(1)) if m else None

    # ── Qt events ─────────────────────────────────────────────────────────

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if _WIN32 and self._hwnd is not None and self._host is not None:
            r = self._host.rect()
            _resize_child(self._hwnd, r.width(), r.height())

    def closeEvent(self, event) -> None:
        self._cleanup()
        super().closeEvent(event)

    # ── Poll ──────────────────────────────────────────────────────────────

    def _poll(self) -> None:
        if self._proc is None or self._proc.poll() is not None:
            self._poll_timer.stop()
            self._placeholder.setText("Viewer exited unexpectedly.")
            return

        hwnd = _hwnd_for_pid(self._proc.pid)
        if hwnd is None:
            self._poll_ms += _POLL_INTERVAL_MS
            if self._poll_ms >= _POLL_TIMEOUT_MS:
                self._poll_timer.stop()
                self._placeholder.setText("Timed out waiting for viewer.")
            return

        self._poll_timer.stop()
        self._embed(hwnd)

    # ── Embed ─────────────────────────────────────────────────────────────

    def _embed(self, hwnd: int) -> None:
        self._hwnd = hwnd
        _strip_decorations(hwnd)

        if self._host is None:
            self._host = _NativeHost(self._stack)
            self._stack.addWidget(self._host)   # index 1

        host_hwnd = int(self._host.winId())
        _u32.SetParent(hwnd, host_hwnd)

        self._stack.setCurrentWidget(self._host)

        r = self._host.rect()
        _resize_child(hwnd, r.width(), r.height())

        self._poke_count = 0
        self._poke_timer.start()

    # ── Poke ──────────────────────────────────────────────────────────────

    def _wake_viewer(self) -> None:
        self._poke_count += 1
        if self._hwnd is None or self._poke_count * _POKE_INTERVAL_MS > _POKE_DURATION_MS:
            self._poke_timer.stop()
            return

        host = self._host
        if host is not None:
            r = host.rect()
            cx = max(r.width()  // 2, 1)
            cy = max(r.height() // 2, 1)
        else:
            r = self.rect()
            cx = max(r.width()  // 2, 1)
            cy = max(r.height() // 2, 1)

        _poke(self._hwnd, cx, cy)

    # ── Cleanup ───────────────────────────────────────────────────────────

    def _cleanup(self) -> None:
        self._poll_timer.stop()
        self._poke_timer.stop()
        self._poke_count = 0

        if _WIN32 and self._hwnd is not None:
            try:
                _u32.SetParent(self._hwnd, 0)
            except Exception:
                pass
        self._hwnd = None

        if self._proc is not None:
            try:
                self._proc.terminate()
            except Exception:
                pass
            self._proc = None
