import sys

from PyQt5.QtWidgets import QFileDialog

import nibabel as nib
import numpy as np

def load_nifti(path=None):
    if path is None and len(sys.argv) > 1:
        path = sys.argv[1]
    if path is None:
        path, _ = QFileDialog.getOpenFileName(None, "Open NIfTI", ".", "NIfTI files (*.nii *.nii.gz)")
    if not path:
        raise ValueError("No NIfTI file selected")

    nii = nib.load(path)
    data = nii.get_fdata(dtype=np.float32).squeeze()
    affine = nii.affine.astype(np.float64)
    if data.ndim != 3:
        raise ValueError(f"Expected 3D volume, got shape {data.shape}")
    return data, affine

