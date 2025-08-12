import numpy as np

RIGHT = np.array([1.0, 0.0, 0.0], dtype=np.float32)
LEFT = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
ANTERIOR = np.array([0.0, 1.0, 0.0], dtype=np.float32)
POSTERIOR = np.array([0.0, -1.0, 0.0], dtype=np.float32)
DORSAL = np.array([0.0, 0.0, 1.0], dtype=np.float32)
VENTRAL = np.array([0.0, 0.0, -1.0], dtype=np.float32)

VIEW_AXES = {
    'coronal': {
        'normal': ANTERIOR,
        'up': DORSAL,
        'right': RIGHT,
    },
    'transverse': {
        'normal': DORSAL,
        'up': ANTERIOR,
        'right': RIGHT,
    },
    'sagittal': {
        'normal': RIGHT,
        'up': DORSAL,
        'right': POSTERIOR,
    }
}
