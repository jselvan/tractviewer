"""
Cleaned PyQt5 + PyOpenGL NIfTI viewer
- fixes: VAO/VBO setup order, safe normalization, proper uniform matrix upload, shader fixes,
  viewport handling, depth test, robust glGen* return handling, guarded max==0, reshape of texture data
- identifies common pitfalls in comments below
"""

import sys

from PyQt5.QtWidgets import QApplication, QOpenGLWidget, QAction, QMainWindow
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QWheelEvent, QMouseEvent
from OpenGL.GL import (glClearColor, glViewport)
import numpy as np

from tractviewer.util.load_nifti import load_nifti
from tractviewer.nodes import SliceNode
from tractviewer.util.vectors import VIEW_AXES

def pretty_format_vector(v):
    return tuple(map(float, np.round(v, 2)))

def replace_component_along(A, B, C):
    A = np.array(A, dtype=float)
    B = np.array(B, dtype=float)
    C = np.array(C, dtype=float)
    return A + (np.dot(C - A, B) / np.dot(B, B)) * B

def screen_to_ndc_affine(w, h):
    aff = np.diag(np.array([2.0/w, -2.0/h, 0.0, 1.0], dtype=np.float32))
    aff[0, 3] = -1.0  # translate x to [-1, 1]
    aff[1, 3] = 1.0  # translate y to [-1, 1]
    return aff
class GLWidget(QOpenGLWidget):
    mouse_position_updated = pyqtSignal(tuple)
    mark_mouse_position = pyqtSignal(int)
    mouse_position_marked = pyqtSignal(tuple)
    def __init__(self, data, affine, view='coronal', parent=None):
        # fmt = QSurfaceFormat()
        # fmt.setVersion(3, 3)
        # fmt.setProfile(QSurfaceFormat.CoreProfile)
        # fmt.setSamples(4)
        # QSurfaceFormat.setDefaultFormat(fmt)

        super().__init__(parent)
        self.setMouseTracking(True)

        self.slice = SliceNode(data, affine)

        self._last_mouse_pos = None
        self._can_draw = False

        # self.set_pointer_to_image_center()
        self.set_pointer(np.array([0.0, 0.0, 0.0], dtype=np.float32))
        self.set_view(view)
        self.mark_mouse_position.connect(self.mark_mouse_position_handler)
        self.marking = False

        # add a keyboard shortcut to toggle marking
        self.setFocusPolicy(Qt.StrongFocus)
        action = QAction("Toggle Marking", self, shortcut="M", triggered=self.mark_mouse_position_handler)
        action.setShortcutContext(Qt.WidgetShortcut)
        action.setStatusTip("Toggle marking mouse position")
        self.addAction(action)

        action_cycle_view = QAction("Cycle View", self, shortcut="V", triggered=self.cycle_view)
        action_cycle_view.setShortcutContext(Qt.WidgetShortcut)
        action_cycle_view.setStatusTip("Cycle through views")
        self.addAction(action_cycle_view)

        action_change_interpmethod = QAction("Change Interpolation Method", self, shortcut="I", triggered=self.change_interpmethod)
        action_change_interpmethod.setShortcutContext(Qt.WidgetShortcut)
        action_change_interpmethod.setStatusTip("Change interpolation method")
        self.addAction(action_change_interpmethod)

    def change_interpmethod(self):
        """
        Change the interpolation method between linear and tricubic.
        """
        self.slice.set_interpolation_method(1 - self.slice.uniforms['interpmethod'])
        self.update()

    def mark_mouse_position_handler(self, state):
        self.marking = not self.marking
        print(f"Marking state: {self.marking}")
        self.setCursor(Qt.CrossCursor if self.marking else Qt.ArrowCursor)
    
    def cycle_view(self):
        views = list(VIEW_AXES.keys())
        current_index = views.index(self.view)
        next_index = (current_index + 1) % len(views)
        self.set_view(views[next_index])
        self.update()

    def set_view(self, view):
        self.view = view
        if view not in VIEW_AXES:
            raise ValueError(f"Unknown view: {view}")
        self.normal_vector = VIEW_AXES[view]['normal']
        self.up_vector = VIEW_AXES[view]['up']
        self.right_vector = VIEW_AXES[view]['right']
        self.slice.set_view(view)

    def set_pointer(self, pointer):
        """
        Set the pointer position in world coordinates.
        """
        self.pointer = np.array(pointer, dtype=np.float32)
        self.slice.set_pointer(self.pointer)
        if self._can_draw:
            self.update()

    def initializeGL(self):
        self.slice.initialize(self.width(), self.height())
        self._can_draw = True

    def paintGL(self):
        glClearColor(0.0, 0.0, 0.0, 1.0)
        self.slice.draw()

    def resizeGL(self, w: int, h: int):
        glViewport(0, 0, w, h)
        self.slice.resize(w, h)
        self.viewport_width = w
        self.viewport_height = h

    def wheelEvent(self, a0: QWheelEvent | None) -> None:
        assert a0 is not None, "QWheelEvent cannot be None"
        dy = -np.sign(a0.angleDelta().y())
        dx = -np.sign(a0.angleDelta().x())
        pos = a0.x(), a0.y()
        if a0.modifiers() & Qt.ControlModifier: #type: ignore
            self.slice.update_view_params(zf=1.1 ** dy)
            self.update()
        elif a0.modifiers() & Qt.ShiftModifier: #type: ignore
            self.slice.change_brightness(dy * 10.0)
            self.update()
        elif a0.modifiers() & Qt.AltModifier: #type: ignore
            # the alt key simulates horizontal scroll
            self.slice.change_contrast(dx * 10.0)
            self.update()
        else:
            stepsize = .5 # step in .5mm steps
            self.set_pointer(self.pointer + dy * self.normal_vector * stepsize)
            world_pos = self.get_world_position(pos)
            self.mouse_position_updated.emit(pretty_format_vector(world_pos))

    def mousePressEvent(self, a0: QMouseEvent | None) -> None:
        assert a0 is not None, "QMouseEvent cannot be None"
        pos = (a0.x(), a0.y())
        if a0.button() == Qt.RightButton: # type: ignore
            self._last_mouse_pos = pos
        elif a0.button() == Qt.LeftButton: # type: ignore
            if self.marking:
                self.mark_mouse_position.emit(1)  # toggle marking state
                world_pos = self.get_world_position(pos)
                self.mouse_position_marked.emit(pretty_format_vector(world_pos))

    def mouseReleaseEvent(self, a0: QMouseEvent | None) -> None:
        assert a0 is not None, "QMouseEvent cannot be None"
        if a0.button() == Qt.RightButton: # type: ignore
            self._last_mouse_pos = None

    def mouseMoveEvent(self, a0: QMouseEvent | None) -> None:
        assert a0 is not None, "QMouseEvent cannot be None"
        pos = (a0.x(), a0.y())
        world_pos = self.get_world_position(pos)
        self.mouse_position_updated.emit(pretty_format_vector(world_pos))
        if self._last_mouse_pos is not None:
            dx = pos[0] - self._last_mouse_pos[0]
            dy = pos[1] - self._last_mouse_pos[1]
            self._last_mouse_pos = pos
            self.slice.update_view_params(dx=dx, dy=-dy, scale_by_zoom=True)
            self.update()
        if a0.button() == Qt.LeftButton and a0.modifiers() & Qt.ShiftModifier:  # type: ignore
            self.set_pointer(world_pos)

    def get_world_position(self, pos):
        mvp = self.slice.get_mvp()
        ndc = screen_to_ndc_affine(self.viewport_width, self.viewport_height) @ np.array([pos[0], pos[1], 0.0, 1.0])
        quad_pos = np.linalg.inv(mvp) @ ndc
        # the value along the normal vector needs to be set to the pointer position
        worldpos = replace_component_along(quad_pos[:3], self.normal_vector, self.pointer)
        return worldpos

def main():
    app = QApplication(sys.argv)
    data, affine = load_nifti()
    main = QMainWindow()
    main.setWindowTitle("NIfTI Viewer")
    widget = GLWidget(data, affine)
    main.setCentralWidget(widget)
    status_bar = main.statusBar()
    assert status_bar is not None, "Status bar cannot be None"
    widget.mouse_position_updated.connect(lambda pos: status_bar.showMessage(f"Mouse Position: {pos}"))
    widget.mouse_position_marked.connect(lambda pos: print(f"Mouse position marked at: {pos}"))
    main.resize(800,800)
    main.show()
    # win.resize(800, 800)
    # win.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()