import numpy as np
import os
import glob
import SimpleITK as sitk

import sys
import niftiio as nio


# helper function
def copy_spacing_ori(src, dst):
    dst.SetSpacing(src.GetSpacing())
    dst.SetOrigin(src.GetOrigin())
    dst.SetDirection(src.GetDirection())
    return dst


import os


def get_institution_file_list(data_path, institution_id):
    """
    Retrieve a list of file paths for all images and labels associated with a specified institution.
    :param data_path: str, The path containing institution.txt
    :param institution_id: int, Designated institution number (e.g., 1, 2, ..., 7)
    :return: img_list: list of str, List of image paths
             label_list: list of str, List of tag paths
    """
    img_list = []
    label_list = []

    # 读取 institution.txt
    institution_file = os.path.join(data_path, "institution.txt")
    data_folder = os.path.join(data_path + "/data/")
    if not os.path.exists(institution_file):
        raise FileNotFoundError(f"{institution_file} not found.")

    with open(institution_file, 'r') as f:
        lines = f.readlines()

    for line in lines:
        line = line.strip()
        if not line:
            continue
        patient_id, ins_id = line.split()
        ins_id = int(ins_id)

        if ins_id == institution_id:
            img_path = os.path.join(data_folder, f"{patient_id}_img.nii")
            label_path = os.path.join(data_folder, f"{patient_id}_mask.nii")

            if not os.path.exists(img_path):
                print(f"Warning: Image not found {img_path}")
                continue
            if not os.path.exists(label_path):
                print(f"Warning: Label not found {label_path}")
                continue

            img_list.append(img_path)
            label_list.append(label_path)

    print(f"Institution {institution_id}: {len(img_list)} samples found.")
    return img_list, label_list


import copy

if __name__ == '__main__':
    OUT_FOLDER = "./tmp_normalized/"
    # 1 for UCLH
    # Replace the path to your raw Prostate Cross-Institution dataset.
    img_list, label_list = get_institution_file_list("/mnt/500BB4BC53DFF37D/data/Prostate/Cross-Institution", 1)

    scan_dir = OUT_FOLDER
    os.makedirs(scan_dir, exist_ok=True)

    reindex = 0
    for img_fid, seg_fid in zip(img_list, label_list):
        img_obj = sitk.ReadImage(img_fid)
        seg_obj = sitk.ReadImage(seg_fid)

        array = sitk.GetArrayFromImage(img_obj)

        min_val = array.min()
        max_val = array.max()

        if max_val > min_val:
            array = (array - min_val) / (max_val - min_val) * 255.0
        else:
            array = np.zeros_like(array)  # 防止全相同值

        # then normalize this
        wined_img = sitk.GetImageFromArray(array)
        wined_img = copy_spacing_ori(img_obj, wined_img)

        out_img_fid = os.path.join(scan_dir, f'image_{str(reindex)}.nii.gz')
        out_lb_fid = os.path.join(scan_dir, f'label_{str(reindex)}.nii.gz')

        # then save
        sitk.WriteImage(wined_img, out_img_fid, True)
        sitk.WriteImage(seg_obj, out_lb_fid, True)
        print("{} has been save".format(out_img_fid))
        print("{} has been save".format(out_lb_fid))
        reindex += 1
