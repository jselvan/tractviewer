import numpy as np

def rotation_matrix_from_vectors_4x4(a, b):
    m = np.eye(4, dtype=np.float32)
    m[:3, :3] = rotation_matrix_from_vectors(a, b)
    return m

def rotation_matrix_from_vectors(a, b):
    """
    Calculates the rotation matrix that rotates vector a to vector b.

    Args:
        a: The source unit vector.
        b: The target unit vector.

    Returns:
        A 3x3 rotation matrix.
    """
    a = np.array(a, dtype=np.float64)
    b = np.array(b, dtype=np.float64)
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)

    v = np.cross(a, b)
    s = np.linalg.norm(v)
    if s == 0:
        # Vectors are parallel or antiparallel.
        if np.dot(a,b) > 0:
           return np.eye(3) # Already aligned
        else:
           # Find an arbitrary perpendicular vector and rotate 180 degrees
           arbitrary = np.array([1.0, 0.0, 0.0])
           if np.allclose(np.cross(a, arbitrary), [0.0, 0.0, 0.0]):
               arbitrary = np.array([0.0, 1.0, 0.0])
           
           axis = np.cross(a, arbitrary)
           axis = axis / np.linalg.norm(axis)
           return rotation_matrix_from_axis_angle(axis, np.pi)
    
    c = np.dot(a, b)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    
    return np.eye(3) + k + k @ k * ((1 - c) / (s ** 2))

def rotation_matrix_from_axis_angle(axis, angle):
    """
    Calculates the rotation matrix from an axis and angle.

    Args:
        axis: The axis of rotation (must be a unit vector).
        angle: The angle of rotation in radians.

    Returns:
        A 3x3 rotation matrix.
    """
    axis = np.array(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    a = np.cos(angle)
    b = np.sin(angle)
    v = axis
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return a * np.eye(3) + b * k + (1 - a) * np.outer(v, v)
    
