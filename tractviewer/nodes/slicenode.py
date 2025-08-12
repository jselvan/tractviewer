from OpenGL.GL import *
from OpenGL.GL.shaders import compileProgram, compileShader
import numpy as np
import ctypes

from tractviewer.util.rotation import rotation_matrix_from_vectors_4x4
from tractviewer.util.vectors import VIEW_AXES
from tractviewer.nodes.node import Node

class SliceNode(Node):    
    VERTEX = """
    #version 330 core
    in vec3 in_pos_world;
    uniform mat4 world2texel;
    uniform mat4 projection;
    uniform mat4 view;
    uniform mat4 model;
    out vec3 v_texcoord;
    void main() {
        gl_Position = projection * view * model * vec4(in_pos_world, 1.0);
        v_texcoord = (world2texel * vec4(in_pos_world, 1.0)).xyz;
    }
    """

    FRAGMENT = """
    #version 330 core
    uniform sampler3D u_voltex;
    uniform float min_val;
    uniform float max_val;
    in vec3 v_texcoord;
    out vec4 f_color;
    uniform int interpmethod;

    float interpolate_tricubic_fast(sampler3D tex, vec3 coord)
    {
        // shift the coordinate from [0,1] to [-0.5, nrOfVoxels-0.5]
        vec3 nrOfVoxels = vec3(textureSize(tex, 0));
        vec3 coord_grid = coord * nrOfVoxels - 0.5;
        vec3 index = floor(coord_grid);
        vec3 fraction = coord_grid - index;
        vec3 one_frac = 1.0 - fraction;

        vec3 w0 = 1.0/6.0 * one_frac*one_frac*one_frac;
        vec3 w1 = 2.0/3.0 - 0.5 * fraction*fraction*(2.0-fraction);
        vec3 w2 = 2.0/3.0 - 0.5 * one_frac*one_frac*(2.0-one_frac);
        vec3 w3 = 1.0/6.0 * fraction*fraction*fraction;

        vec3 g0 = w0 + w1;
        vec3 g1 = w2 + w3;
        vec3 mult = 1.0 / nrOfVoxels;
        vec3 h0 = mult * ((w1 / g0) - 0.5 + index);  //h0 = w1/g0 - 1, move from [-0.5, nrOfVoxels-0.5] to [0,1]
        vec3 h1 = mult * ((w3 / g1) + 1.5 + index);  //h1 = w3/g1 + 1, move from [-0.5, nrOfVoxels-0.5] to [0,1]

        // fetch the eight linear interpolations
        // weighting and fetching is interleaved for performance and stability reasons
        float tex000 = texture(tex, h0).r;
        float tex100 = texture(tex, vec3(h1.x, h0.y, h0.z)).r;
        tex000 = mix(tex100, tex000, g0.x);  //weigh along the x-direction
        float tex010 = texture(tex, vec3(h0.x, h1.y, h0.z)).r;
        float tex110 = texture(tex, vec3(h1.x, h1.y, h0.z)).r;
        tex010 = mix(tex110, tex010, g0.x);  //weigh along the x-direction
        tex000 = mix(tex010, tex000, g0.y);  //weigh along the y-direction
        float tex001 = texture(tex, vec3(h0.x, h0.y, h1.z)).r;
        float tex101 = texture(tex, vec3(h1.x, h0.y, h1.z)).r;
        tex001 = mix(tex101, tex001, g0.x);  //weigh along the x-direction
        float tex011 = texture(tex, vec3(h0.x, h1.y, h1.z)).r;
        float tex111 = texture(tex, h1).r;
        tex011 = mix(tex111, tex011, g0.x);  //weigh along the x-direction
        tex001 = mix(tex011, tex001, g0.y);  //weigh along the y-direction

        return mix(tex001, tex000, g0.z);  //weigh along the z-direction
    };

    void main() {
        float v;
        if (interpmethod == 1) {
            v = interpolate_tricubic_fast(u_voltex, v_texcoord);
        } else {
            v = texture(u_voltex, v_texcoord).r;
        }
        v = (v - min_val) / (max_val - min_val);
        v = clamp(v, 0.0, 1.0);
        f_color = vec4(v, v, v, 1.0);
    }
    """

    def __init__(self, data, affine):
        super().__init__()

        if data.ndim != 3:
            raise ValueError(f"Expected 3D volume, got shape {data.shape}")
        maxdim = 1<<(max(data.shape)-1).bit_length()
        data = np.pad(data, [(0, maxdim-s) for s in data.shape], mode='constant', constant_values=0)
        # assume isotropy
        data_size = abs(affine[0,0] * maxdim)

        self.nx, self.ny, self.nz = data.shape
        self.data = data
        self.affine = affine

        self.uniforms = {
            'world2texel': None,
            'projection': np.eye(4, dtype=np.float32),
            'view': np.eye(4, dtype=np.float32),
            'model': np.eye(4, dtype=np.float32),
            'interpmethod': 1,
            'min_val': 0.0,
            'max_val': 255.0,
        }
        self.view_params = {
            'zoom': 2 * data_size, # set the initial zoom to show all data
            'offset_x': 0.0,
            'offset_y': 0.0,
        }
        self.orientation_params = {
            'normal_vector': np.array([0.0, 0.0, 1.0], dtype=np.float32),
            'up_vector': np.array([0.0, 1.0, 0.0], dtype=np.float32),
            'right_vector': np.array([1.0, 0.0, 0.0], dtype=np.float32),
        }

    @classmethod
    def from_nifti(cls, nifti_image):
        """
        Create a SliceNode from a NIfTI image.
        :param nifti_image: NIfTI image object.
        :return: SliceNode instance.
        """
        data = nifti_image.get_fdata(dtype=np.float32).squeeze()
        affine = nifti_image.affine.astype(np.float64)
        return cls(data, affine)
    
    def set_view_vectors(self, normal, up, right):
        self.orientation_params['normal_vector'] = np.array(normal, dtype=np.float32)
        self.orientation_params['up_vector'] = np.array(up, dtype=np.float32)
        self.orientation_params['right_vector'] = np.array(right, dtype=np.float32)
        if self.program is not None:
            self._update_mvp()
            self._update_verts()
    
    def set_view(self, view):
        """
        Set the view orientation based on a predefined view name.
        :param view: One of 'coronal', 'transverse', or 'sagittal'.
        """
        if view not in VIEW_AXES:
            raise ValueError(f"Unknown view: {view}")
        self.set_view_vectors(**VIEW_AXES[view])

    def set_pointer(self, pointer):
        """
        Set the pointer position in world coordinates.
        """
        self.pointer = np.array(pointer, dtype=np.float32)
        if self.program is not None:
            self._update_verts()
            self._update_mvp()
        
    def update_view_params(self, x=None, y=None, zf=None, dx=None, dy=None, scale_by_zoom=False):
        if x is not None and dx is not None:
            raise ValueError("Cannot set both x and dx")
        if y is not None and dy is not None:
            raise ValueError("Cannot set both y and dy")
        
        if scale_by_zoom:
            scale = self.view_params['zoom'] * 2 / min(self.viewport_width, self.viewport_height)
        else:
            scale = 1.0

        if x is not None:
            self.view_params['offset_x'] = x
        elif dx is not None:
            self.view_params['offset_x'] += dx * scale

        if y is not None:
            self.view_params['offset_y'] = y
        elif dy is not None:
            self.view_params['offset_y'] += dy * scale
        
        if zf is not None:
            self.view_params['zoom'] *= zf
        if self.program is not None:
            self._update_mvp()
    
    def change_brightness(self, delta):
        """ Adjust the brightness of the slice by changing the min and max values.
        :param delta: Amount to change brightness, positive to increase brightness.
        """
        self.uniforms['min_val'] += delta
        self.uniforms['max_val'] += delta
        if self.program is not None:
            self._set_uniform("min_val")
            self._set_uniform("max_val")
    
    def change_contrast(self, delta):
        """ Adjust the contrast of the slice by changing the min and max values.
        :param delta: Amount to change contrast, positive to increase contrast.
        """
        self.uniforms['min_val'] -= delta
        self.uniforms['max_val'] += delta
        if self.program is not None:
            self._set_uniform("max_val")
            self._set_uniform("min_val")

    def set_interpolation_method(self, method):
        """
        Set the interpolation method for texture sampling.
        :param method: 0 for linear, 1 for tricubic interpolation.
        """
        if method not in (0, 1):
            raise ValueError("Interpolation method must be 0 (linear) or 1 (tricubic)")
        self.uniforms['interpmethod'] = method
        if self.program is not None:
            self._set_uniform("interpmethod")

    def initialize(self, w, h):
        self.resize(w, h)
        # prepare OpenGL resources
        self._compile_program()
        self._load_texture()
        self._setup_verts()

        # prepare everything for first render
        self._update_verts()
        self._compute_inverse_affine()
        self._set_uniform("world2texel")
        self._set_uniform("min_val")
        self._set_uniform("max_val")
        self._set_uniform("interpmethod")
        self._update_mvp()

    def resize(self, width, height):
        self.viewport_width = width
        self.viewport_height = height
        if self.program is not None:
            self._update_mvp()
            self._set_uniform("interpmethod")
            self._set_uniform("min_val")
            self._set_uniform("max_val")
            self._set_uniform("world2texel")

    def draw(self):
        glEnable(GL_DEPTH_TEST)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glUseProgram(self.program)
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_3D, self.texture)
        glBindVertexArray(self.vao)
        # draw 4 vertices as a triangle strip
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4)

    def _load_texture(self):
        tex_data = np.ascontiguousarray(self.data.astype(np.float32))
        tex = glGenTextures(1)
        if isinstance(tex, (list, tuple, np.ndarray)):
            tex = int(tex[0])
        self.texture = tex
        glUseProgram(self.program)
        glBindTexture(GL_TEXTURE_3D, self.texture)
        interpmethod = GL_LINEAR
        glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MIN_FILTER, interpmethod)
        glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MAG_FILTER, interpmethod)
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
        scale = np.diag(1 / np.array([*self.data.shape, 1], dtype=np.float32))
        world2texel = scale @ inv_affine
        self.uniforms['world2texel'] = world2texel.astype(np.float32)

    def _update_verts(self):
        u, v = self.orientation_params['right_vector'], self.orientation_params['up_vector']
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

    def _setup_verts(self):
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

    def _set_uniform(self, name):
        glUseProgram(self.program)
        loc = glGetUniformLocation(self.program, name)
        if loc != -1:
            value = self.uniforms[name]
            if isinstance(value, np.ndarray) and value.ndim == 2 and value.shape == (4, 4):
                glUniformMatrix4fv(loc, 1, GL_FALSE, value.T)
            elif isinstance(value, int):
                glUniform1i(loc, value)
            elif isinstance(value, float):
                glUniform1f(loc, value)
        else:
            print(f"Warning: uniform {name} not found")

    def _update_mvp(self):
        normal = self.orientation_params['normal_vector']
        
        aspect = self.viewport_width / self.viewport_height if self.viewport_height > 0 else 1.0

        scale = self.view_params['zoom']
        offset_x = self.view_params['offset_x']
        offset_y = self.view_params['offset_y']
    
        #TODO: move scale to view matrix
        l,b,r,t = -1, -1, 1, 1
        if aspect >= 1.0:
            l, r = -aspect, aspect
        else:
            b, t = -1/aspect, 1/aspect
        l, b, r, t = l * scale, b * scale, r * scale, t * scale
        near, far = -10.0, 10.0
        self.proj_matrix = np.array([
            [2/(r-l), 0, 0, -(r+l)/(r-l)],
            [0, 2/(t-b), 0, -(t+b)/(t-b)],
            [0, 0, -2/(far-near), -(far+near)/(far-near)],
            [0, 0, 0, 1]
        ], dtype=np.float32)

        translate = np.eye(4, dtype=np.float32)
        translate[:3, 3] = -self.pointer
        rotation = rotation_matrix_from_vectors_4x4(normal, np.array([0.0, 0.0, 1.0]))

        self.view_matrix = np.array([
            [1, 0, 0, offset_x],
            [0, 1, 0, offset_y],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=np.float32) @ rotation @ translate

        self.model_matrix = np.eye(4, dtype=np.float32)

        # push mvp matrices to the shader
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

    def get_mvp(self) -> np.ndarray:
        return self.proj_matrix @ self.view_matrix @ self.model_matrix