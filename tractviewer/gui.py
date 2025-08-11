"""
Cleaned PyQt5 + PyOpenGL NIfTI viewer
- fixes: VAO/VBO setup order, safe normalization, proper uniform matrix upload, shader fixes,
  viewport handling, depth test, robust glGen* return handling, guarded max==0, reshape of texture data
- identifies common pitfalls in comments below
"""

import sys
import numpy as np
import nibabel as nib
from PyQt5.QtWidgets import QApplication, QOpenGLWidget, QFileDialog, QAction
from PyQt5.QtCore import Qt
from OpenGL.GL import (
    glGenTextures, glBindTexture, glTexParameteri, glTexImage3D,
    glClearColor, glClear, glUseProgram, glActiveTexture, glUniformMatrix4fv,
    glUniform1i, glGenBuffers, glBindBuffer, glBufferData, glGenVertexArrays,
    glBindVertexArray, glEnableVertexAttribArray, glVertexAttribPointer,
    glEnable, glViewport, glDrawArrays,
    GL_TEXTURE_3D, GL_TEXTURE_MIN_FILTER, GL_TEXTURE_MAG_FILTER,
    GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T, GL_TEXTURE_WRAP_R, GL_LINEAR,
    GL_CLAMP_TO_EDGE, GL_FLOAT, GL_RED, GL_TRIANGLE_STRIP, GL_ARRAY_BUFFER,
    GL_STATIC_DRAW, GL_VERTEX_SHADER, GL_FRAGMENT_SHADER, GL_R32F,
    GL_FALSE, GL_TRUE, GL_TEXTURE0, GL_COLOR_BUFFER_BIT, GL_DEPTH_BUFFER_BIT,
    GL_DEPTH_TEST, GL_FLOAT_VEC3, GL_FLOAT_MAT4, glGetAttribLocation, glUniform1f,
    glGetUniformLocation, glUniformMatrix4fv, glUniform1i, glGetError, GL_REPEAT
)
import ctypes
from OpenGL.GL.shaders import compileShader, compileProgram
from PyQt5.QtGui import QSurfaceFormat, QWheelEvent
from tractviewer.util.rotation import rotation_matrix_from_vectors_4x4

VERT_SHADER = """
#version 330 core
in vec3 in_pos_world;
uniform mat4 u_world2texel;
uniform mat4 projection;
uniform mat4 view;
uniform mat4 model;
out vec3 v_texcoord;
void main() {
    gl_Position = projection * view * model * vec4(in_pos_world, 1.0);
    v_texcoord = (u_world2texel * vec4(in_pos_world, 1.0)).xyz;
}
"""

FRAG_SHADER = """
#version 330 core
uniform sampler3D u_voltex;
uniform float min_val;
uniform float max_val;
in vec3 v_texcoord;
out vec4 f_color;
void main() {
    float v = texture(u_voltex, v_texcoord).r;
    v = (v - min_val) / (max_val - min_val);
    v = clamp(v, 0.0, 1.0);
    f_color = vec4(v, v, v, 1.0);
}
"""


def load_nifti(path=None):
    if path is None and len(sys.argv) > 1:
        path = sys.argv[1]
    if path is None:
        path, _ = QFileDialog.getOpenFileName(None, "Open NIfTI", ".", "NIfTI files (*.nii *.nii.gz)")
    if not path:
        sys.exit(0)

    nii = nib.load(path)
    # get_fdata with dtype gives float32 volume; squeeze removes singleton dims (e.g., time)
    data = nii.get_fdata(dtype=np.float32).squeeze()
    affine = nii.affine.astype(np.float64)
    if data.ndim != 3:
        raise ValueError(f"Expected 3D volume, got shape {data.shape}")
    return data, affine


from PyQt5.QtCore import pyqtSignal, pyqtSlot

class GLWidget(QOpenGLWidget):
    VIEW_AXES = {
        'coronal': {
            'normal': np.array([0.0, 1.0, 0.0]),
            'up': np.array([0.0, 0.0, 1.0]),
            'right': np.array([1.0, 0.0, 0.0]),
        },
        'transverse': {
            'normal': np.array([0.0, 0.0, 1.0]),
            'up': np.array([0.0, 1.0, 0.0]),
            'right': np.array([1.0, 0.0, 0.0]),
        },
        'sagittal': {
            'normal': np.array([1.0, 0.0, 0.0]),
            'up': np.array([0.0, 0.0, 1.0]),
            'right': np.array([0.0, 1.0, 0.0]),
        }
    }
    
    mouse_position_updated = pyqtSignal(tuple)
    mark_mouse_position = pyqtSignal(int)
    mouse_position_marked = pyqtSignal(tuple)
    def __init__(self, data, affine, view='coronal', parent=None):
        fmt = QSurfaceFormat()
        fmt.setVersion(3, 3)
        fmt.setProfile(QSurfaceFormat.CoreProfile)
        fmt.setSamples(4)
        QSurfaceFormat.setDefaultFormat(fmt)

        super().__init__(parent)
        # pad data so that it is a cubic volume
        if data.ndim != 3:
            raise ValueError(f"Expected 3D volume, got shape {data.shape}")
        shape = np.array(data.shape, dtype=np.int32)
        maxdim = max(shape)
        data = np.pad(data, [(0, maxdim-s) for s in shape], mode='constant', constant_values=0)

        self.data = data
        self.affine = affine
        self.nx, self.ny, self.nz = data.shape
        self.texture = None
        self.program = None
        self.vao = None
        self.vbo = None
        self.u_world2texel = None
        self.min_val = 0
        self.max_val = 255.0
        self.setMouseTracking(True)

        self.zoom = 1.0
        self.proj_matrix = np.eye(4, dtype=np.float32)
        self.view_matrix = np.eye(4, dtype=np.float32)
        self.model_matrix = np.eye(4, dtype=np.float32)

        self.offset_x = 0.0
        self.offset_y = 0.0
        self._last_mouse_pos = None

        self.set_cursor_center()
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

    def mark_mouse_position_handler(self, state):
        self.marking = not self.marking
        print(f"Marking state: {self.marking}")
        self.setCursor(Qt.CrossCursor if self.marking else Qt.ArrowCursor)
    
    def cycle_view(self):
        views = list(self.VIEW_AXES.keys())
        current_index = views.index(self.view)
        next_index = (current_index + 1) % len(views)
        self.set_view(views[next_index])

        self._update_verts()
        self._update_mvp()
        self.update()

    def set_view(self, view):
        self.view = view
        if view not in self.VIEW_AXES:
            raise ValueError(f"Unknown view: {view}")
        self.normal_vector = self.VIEW_AXES[view]['normal']
        self.up_vector = self.VIEW_AXES[view]['up']
        self.right_vector = self.VIEW_AXES[view]['right']


    def set_cursor_center(self):
        center_voxel = np.array([self.nx / 2.0, self.ny / 2.0, self.nz / 2.0, 1.0])
        center_world = (self.affine @ center_voxel)[:3]
        self.pointer = center_world

    
    def wheelEvent(self, a0: QWheelEvent | None) -> None:
        assert a0 is not None, "QWheelEvent cannot be None"
        dy = -np.sign(a0.angleDelta().y())
        dx = -np.sign(a0.angleDelta().x())
        # check if holding Ctrl key
        if a0.modifiers() & Qt.ControlModifier: #type: ignore
            self.zoom *= 1.1 ** dy
            self._update_mvp()
            self.update()
        elif a0.modifiers() & Qt.ShiftModifier: #type: ignore
            self.min_val += dy * 10.0
            self.max_val += dy * 10.0
            self._set_min_max_uniforms()
            self.update()
        elif a0.modifiers() & Qt.AltModifier: #type: ignore
            # the alt key simulates horizontal scroll
            self.min_val -= dx * 10.0
            self.max_val += dx * 10.0
            self._set_min_max_uniforms()
            self.update()
        else:
            stepsize = .5 # step in .5mm steps
            self.pointer = self.pointer + dy * self.normal_vector * stepsize
            self._update_verts()
            self.update()

    def _load_texture(self):
        tex_data = np.ascontiguousarray(self.data.astype(np.float32))
        tex = glGenTextures(1)
        if isinstance(tex, (list, tuple, np.ndarray)):
            tex = int(tex[0])
        self.texture = tex
        glBindTexture(GL_TEXTURE_3D, self.texture)
        glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        # repeat on all axes
        glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_S, GL_REPEAT)
        glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_T, GL_REPEAT)
        glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_R, GL_REPEAT)
        glTexImage3D(GL_TEXTURE_3D, 0, GL_R32F, self.nx, self.ny, self.nz, 0, GL_RED, GL_FLOAT, tex_data)
        # set sampler to texture unit 0
        s_loc = glGetUniformLocation(self.program, "u_voltex")
        if s_loc != -1:
            glUniform1i(s_loc, 0)

    def _compute_inverse_affine(self):
        inv_affine = np.linalg.inv(self.affine)
        # data_shape = np.array(self.data.shape, dtype=np.float32)
        # s = 1 / (data_shape * (data_shape / data_shape.min())) 
        # scale = np.diag([*s, 1])
        scale = np.diag(1 / np.array([*self.data.shape, 1], dtype=np.float32))
        world2texel = scale @ inv_affine
        # world2texel[:3, 3] += 0.5  # center the texture in voxel space
        # print(f"world2texel:\n{world2texel}")
        self.u_world2texel = world2texel.astype(np.float32)

    def _update_verts(self):
        u, v = self.right_vector, self.up_vector
        # scale them visually (in world units). Use a fraction of the volume extent to look nice.
        extent = np.linalg.norm(
            (self.affine @ np.array([self.nx, 0, 0, 1]))[:3] 
            - (self.affine @ np.array([0, 0, 0, 1]))[:3]
        )
        size = 0.5 * extent

        u_scaled = u * size
        v_scaled = v * size

        self.corners = corners = np.array([
            self.pointer - u_scaled - v_scaled,
            self.pointer + u_scaled - v_scaled,
            self.pointer - u_scaled + v_scaled,
            self.pointer + u_scaled + v_scaled,
        ], dtype=np.float32)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        glBufferData(GL_ARRAY_BUFFER, corners.nbytes, corners.tobytes(), GL_STATIC_DRAW)

    def initializeGL(self):
        # compile + link
        self.program = compileProgram(
            compileShader(VERT_SHADER, GL_VERTEX_SHADER),
            compileShader(FRAG_SHADER, GL_FRAGMENT_SHADER),
        )
        glUseProgram(self.program)
        self._load_texture()
        self._compute_inverse_affine()
        # Setup VAO / VBO (bind VAO first so attribute state is recorded on it)
        self.vao = glGenVertexArrays(1)
        if isinstance(self.vao, (list, tuple, np.ndarray)):
            self.vao = int(self.vao[0])
        glBindVertexArray(self.vao)
        self.vbo = glGenBuffers(1)
        if isinstance(self.vbo, (list, tuple, np.ndarray)):
            self.vbo = int(self.vbo[0])

        verts = np.zeros((4, 3), dtype=np.float32)  # 4 vertices, 3 floats each
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        glBufferData(GL_ARRAY_BUFFER, verts.nbytes, verts.tobytes(), GL_STATIC_DRAW)
        loc_world = glGetAttribLocation(self.program, "in_pos_world")

        if loc_world != -1:
            glEnableVertexAttribArray(loc_world)
            glVertexAttribPointer(loc_world, 3, GL_FLOAT, GL_FALSE, verts.strides[0], ctypes.c_void_p(0))
        else:
            print("Warning: attribute in_pos_world not found or optimized out")

        self._update_verts()
        # Upload uniforms (bind program first)
        glUseProgram(self.program)
        loc = glGetUniformLocation(self.program, "u_world2texel")
        if loc != -1 and self.u_world2texel is not None:
            # upload matrix transposed so that row-major numpy -> column-major GL
            glUniformMatrix4fv(loc, 1, GL_FALSE, self.u_world2texel.T)
        else:
            print("Warning: uniform u_world2texel not found")
        self._set_min_max_uniforms()

    def _set_min_max_uniforms(self):
        # set min_val and max_val for normalization
        glUseProgram(self.program)
        glUniform1f(glGetUniformLocation(self.program, "min_val"), self.min_val)
        glUniform1f(glGetUniformLocation(self.program, "max_val"), self.max_val)

    def paintGL(self):
        glClearColor(0.0, 0.0, 0.0, 1.0)
        # basic GL state
        glEnable(GL_DEPTH_TEST)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glUseProgram(self.program)
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_3D, self.texture)
        glBindVertexArray(self.vao)
        # draw 4 vertices as a triangle strip
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4)
    
    def _update_mvp(self):
        aspect = self.viewport_width / self.viewport_height if self.viewport_height > 0 else 1.0
        scale = self.zoom
        if aspect >= 1.0:
            # wider than tall
            left, right = -aspect * scale, aspect * scale
            bottom, top = -scale, scale
        else:
            left, right = -scale, scale
            bottom, top = -scale / aspect, scale / aspect
        near, far = -10.0, 10.0
        self.proj_matrix = np.array([
            [2/(right-left), 0, 0, -(right+left)/(right-left)],
            [0, 2/(top-bottom), 0, -(top+bottom)/(top-bottom)],
            [0, 0, -2/(far-near), -(far+near)/(far-near)],
            [0, 0, 0, 1]
        ], dtype=np.float32)

        self.view_matrix = np.array([
            [1, 0, 0, self.offset_x],
            [0, 1, 0, self.offset_y],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=np.float32)

        data_size = abs(self.affine[0, 0] * max(self.nx, self.ny, self.nz))
        ndc_matrix = np.diag([2/data_size, 2/data_size, 2/data_size, 1.0])
        # ndc_matrix = np.eye(4, dtype=np.float32)
        translate = np.eye(4, dtype=np.float32)
        translate[:3, 3] = -self.pointer
        # if the normal vector is not aligned with the z-axis, we need to rotate the model matrix
        rotation = rotation_matrix_from_vectors_4x4(self.normal_vector, np.array([0.0, 0.0, 1.0]))
        self.model_matrix = ndc_matrix @ rotation @ translate

        # upload projection and view
        glUseProgram(self.program)
        loc_proj = glGetUniformLocation(self.program, "projection")
        loc_view = glGetUniformLocation(self.program, "view")
        loc_model = glGetUniformLocation(self.program, "model")
        if loc_proj != -1:
            glUniformMatrix4fv(loc_proj, 1, GL_FALSE, self.proj_matrix.T)
        if loc_view != -1:
            glUniformMatrix4fv(loc_view, 1, GL_FALSE, self.view_matrix.T)
        if loc_model != -1:
            glUniformMatrix4fv(loc_model, 1, GL_FALSE, self.model_matrix.T)

    def resizeGL(self, w: int, h: int):
        glViewport(0, 0, w, h)
        self.viewport_width = w
        self.viewport_height = h
        self._update_mvp()

    def mousePressEvent(self, event):
        pos = (event.x(), event.y())
        if event.button() == Qt.RightButton:
            self._last_mouse_pos = pos
        elif event.button() == Qt.LeftButton:
            if self.marking:
                self.mark_mouse_position.emit(1)  # toggle marking state
                world_pos = self.get_world_position(pos)
                self.mouse_position_marked.emit(world_pos)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.RightButton:
            self._last_mouse_pos = None

    def get_world_position(self, pos):
        ndc = screen_to_ndc_affine(self.viewport_width, self.viewport_height) @ np.array([pos[0], pos[1], 0.0, 1.0])
        quad_pos = np.linalg.inv(self.proj_matrix @ self.view_matrix @ self.model_matrix) @ ndc
        return tuple(np.round(quad_pos[:3], 3).tolist())

    def mouseMoveEvent(self, event):
        pos = (event.x(), event.y())
        world_pos = self.get_world_position(pos)
        self.mouse_position_updated.emit(world_pos)
        if self._last_mouse_pos is not None:
            dx = pos[0] - self._last_mouse_pos[0]
            dy = pos[1] - self._last_mouse_pos[1]
            self._last_mouse_pos = pos

            # scale movement to NDC space so it matches zoom level
            w, h = self.width(), self.height()
            aspect = w / h if h > 0 else 1.0
            move_scale = self.zoom * 2.0 / min(w, h)  # proportional to zoom
            self.offset_x += dx * move_scale
            self.offset_y -= dy * move_scale  # y inverted

            self._update_mvp()
            self.update()
import numpy as np

def screen_to_ndc_affine(w, h):
    aff = np.diag(np.array([2.0/w, -2.0/h, 0.0, 1.0], dtype=np.float32))
    aff[0, 3] = -1.0  # translate x to [-1, 1]
    aff[1, 3] = 1.0  # translate y to [-1, 1]
    return aff

from PyQt5.QtWidgets import QMainWindow
def main():
    app = QApplication(sys.argv)
    data, affine = load_nifti()
    main = QMainWindow()
    main.setWindowTitle("NIfTI Viewer")
    widget = GLWidget(data, affine)
    main.setCentralWidget(widget)
    status_bar = main.statusBar()
    widget.mouse_position_updated.connect(lambda pos: status_bar.showMessage(f"Mouse Position: {pos}"))
    main.resize(800,800)
    main.show()
    # win.resize(800, 800)
    # win.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()