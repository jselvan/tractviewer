from OpenGL.GL import GL_VERTEX_SHADER, GL_FRAGMENT_SHADER
from OpenGL.GL.shaders import compileProgram, compileShader

class Node:
    VERTEX = """
    """
    FRAGMENT = """
    """
    def __init__(self):
        self.program = None
        self.texture = None
        self.vao = None
        self.vbo = None

    def _compile_program(self):
        self.program = compileProgram(
            compileShader(self.VERTEX, GL_VERTEX_SHADER),
            compileShader(self.FRAGMENT, GL_FRAGMENT_SHADER),
        )
