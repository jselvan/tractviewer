import numpy as np
import nibabel as nib

def apply_affine_to_nifti(im, affine):
    new_affine = np.dot(affine, im.affine)
    new_im = nib.Nifti1Image(im.get_fdata(), new_affine, header=im.header)
    return new_im

def load_and_apply_affine(path, affine):
    """
    Load a NIfTI file and apply an affine transformation to it. 
    :param path: Path to the NIfTI file.
    :param affine: Affine transformation to apply.
    :return: NIfTI image with the applied affine.
    """
    nii = nib.load(path)
    data = nii.get_fdata(dtype=np.float32).squeeze()
    new_nii = apply_affine_to_nifti(nii, affine)
    return new_nii

def apply_affine_to_nifti_file_and_save(input_path, output_path, affine):
    """
    Load a NIfTI file, apply an affine transformation, and save the result.
    :param input_path: Path to the input NIfTI file.
    :param output_path: Path to save the transformed NIfTI file.
    :param affine: Affine transformation to apply.
    """
    new_nii = load_and_apply_affine(input_path, affine)
    nib.save(new_nii, output_path)