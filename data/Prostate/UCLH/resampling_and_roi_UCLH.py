import numpy as np
import os
import glob
import SimpleITK as sitk
import sys
import niftiio as nio

IMG_FOLDER = "./tmp_normalized/"
SEG_FOLDER = IMG_FOLDER
imgs = glob.glob(IMG_FOLDER + "/image_*.nii.gz")
imgs = [fid for fid in sorted(imgs)]
segs = [fid for fid in sorted(glob.glob(SEG_FOLDER + "/label_*.nii.gz"))]

pids = [pid.split("_")[-1].split(".")[0] for pid in imgs]


# helper functions copy pasted
def resample_by_res(mov_img_obj, new_spacing, interpolator=sitk.sitkLinear, logging=True):
    resample = sitk.ResampleImageFilter()
    resample.SetInterpolator(interpolator)
    resample.SetOutputDirection(mov_img_obj.GetDirection())
    resample.SetOutputOrigin(mov_img_obj.GetOrigin())
    mov_spacing = mov_img_obj.GetSpacing()

    resample.SetOutputSpacing(new_spacing)
    RES_COE = np.array(mov_spacing) * 1.0 / np.array(new_spacing)
    new_size = np.array(mov_img_obj.GetSize()) * RES_COE

    resample.SetSize([int(sz + 1) for sz in new_size])
    if logging:
        print("Spacing: {} -> {}".format(mov_spacing, new_spacing))
        print("Size {} -> {}".format(mov_img_obj.GetSize(), new_size))

    return resample.Execute(mov_img_obj)


def resample_lb_by_res(mov_lb_obj, new_spacing, interpolator=sitk.sitkLinear, ref_img=None, logging=True):
    src_mat = sitk.GetArrayFromImage(mov_lb_obj)
    lbvs = np.unique(src_mat)
    if logging:
        print("Label values: {}".format(lbvs))
    for idx, lbv in enumerate(lbvs):
        _src_curr_mat = np.float32(src_mat == lbv)
        _src_curr_obj = sitk.GetImageFromArray(_src_curr_mat)
        _src_curr_obj.CopyInformation(mov_lb_obj)
        _tar_curr_obj = resample_by_res(_src_curr_obj, new_spacing, interpolator, logging)
        _tar_curr_mat = np.rint(sitk.GetArrayFromImage(_tar_curr_obj)) * lbv
        if idx == 0:
            out_vol = _tar_curr_mat
        else:
            out_vol[_tar_curr_mat == lbv] = lbv
    out_obj = sitk.GetImageFromArray(out_vol)
    out_obj.SetSpacing(_tar_curr_obj.GetSpacing())
    if ref_img != None:
        out_obj.CopyInformation(ref_img)
    return out_obj


## Then crop ROI
def get_label_center(label):
    nnz = np.sum(label > 1e-5)
    return np.int32(np.rint(np.sum(np.nonzero(label), axis=1) * 1.0 / nnz))


def image_crop(ori_vol, crop_size, referece_ctr_idx, padval=0., only_2d=True):
    """ crop a 3d matrix given the index of the new volume on the original volume
        Args:
            refernce_ctr_idx: the center of the new volume on the original volume (in indices)
            only_2d: only do cropping on first two dimensions
    """
    _expand_cropsize = [x + 1 for x in crop_size]  # to deal with boundary case
    if only_2d:
        assert len(crop_size) == 2, "Actual len {}".format(len(crop_size))
        assert len(referece_ctr_idx) == 2, "Actual len {}".format(len(referece_ctr_idx))
        _expand_cropsize.append(ori_vol.shape[-1])

    image_patch = np.ones(tuple(_expand_cropsize)) * padval

    half_size = tuple([int(x * 1.0 / 2) for x in _expand_cropsize])
    _min_idx = [0, 0, 0]
    _max_idx = list(ori_vol.shape)

    # bias of actual cropped size to the beginning and the end of this volume
    _bias_start = [0, 0, 0]
    _bias_end = [0, 0, 0]

    for dim, hsize in enumerate(half_size):
        if dim == 2 and only_2d:
            break

        _bias_start[dim] = np.min([hsize, referece_ctr_idx[dim]])
        _bias_end[dim] = np.min([hsize, ori_vol.shape[dim] - referece_ctr_idx[dim]])

        _min_idx[dim] = referece_ctr_idx[dim] - _bias_start[dim]
        _max_idx[dim] = referece_ctr_idx[dim] + _bias_end[dim]

    if only_2d:
        image_patch[half_size[0] - _bias_start[0]: half_size[0] + _bias_end[0], \
        half_size[1] - _bias_start[1]: half_size[1] + _bias_end[1], ...] = \
            ori_vol[referece_ctr_idx[0] - _bias_start[0]: referece_ctr_idx[0] + _bias_end[0], \
            referece_ctr_idx[1] - _bias_start[1]: referece_ctr_idx[1] + _bias_end[1], ...]

        image_patch = image_patch[0: crop_size[0], 0: crop_size[1], :]
    # then goes back to original volume
    else:
        image_patch[half_size[0] - _bias_start[0]: half_size[0] + _bias_end[0], \
        half_size[1] - _bias_start[1]: half_size[1] + _bias_end[1], \
        half_size[2] - _bias_start[2]: half_size[2] + _bias_end[2]] = \
            ori_vol[referece_ctr_idx[0] - _bias_start[0]: referece_ctr_idx[0] + _bias_end[0], \
            referece_ctr_idx[1] - _bias_start[1]: referece_ctr_idx[1] + _bias_end[1], \
            referece_ctr_idx[2] - _bias_start[2]: referece_ctr_idx[2] + _bias_end[2]]

        image_patch = image_patch[0: crop_size[0], 0: crop_size[1], 0: crop_size[2]]
    return image_patch


def copy_spacing_ori(src, dst):
    dst.SetSpacing(src.GetSpacing())
    dst.SetOrigin(src.GetOrigin())
    dst.SetDirection(src.GetDirection())
    return dst

def resample_to_fixed_size(img_obj, target_size, is_label=False, logging=False):
    """
    将图像重采样到指定分辨率（如 256x256 in-plane）
    :param img_obj: SimpleITK 图像对象
    :param target_size: 目标尺寸，如 [256, 256, z]
    :param is_label: 是否为标签（决定插值方式）
    :return: resampled 图像对象
    """
    original_size = img_obj.GetSize()
    original_spacing = img_obj.GetSpacing()
    original_direction = img_obj.GetDirection()
    original_origin = img_obj.GetOrigin()

    # 计算新的 spacing，保持物理尺寸（FOV）不变
    # FOV = size * spacing
    factor = [osz / tsz for osz, tsz in zip(original_size, target_size)]
    new_spacing = [ospc * fac for ospc, fac in zip(original_spacing, factor)]

    # 设置重采样器
    resample = sitk.ResampleImageFilter()
    resample.SetOutputDirection(original_direction)
    resample.SetOutputOrigin(original_origin)
    resample.SetSize(target_size)
    resample.SetOutputSpacing(new_spacing)

    if is_label:
        resample.SetInterpolator(sitk.sitkNearestNeighbor)
    else:
        resample.SetInterpolator(sitk.sitkLinear)

    if logging:
        print("Spacing: {} -> {}".format(original_spacing, new_spacing))
        print("Size {} -> {}".format(original_size, target_size))

    return resample.Execute(img_obj)


if __name__ == '__main__':
    OUT_FOLDER = "./UCLH_normalized"
    scan_dir = OUT_FOLDER
    os.makedirs(scan_dir, exist_ok=True)
    # BD_BIAS = 32  # cut irrelavent empty boundary to make roi stands out


    for img_fid, seg_fid, pid in zip(imgs, segs, pids):
        lb_n = nio.read_nii_bysitk(seg_fid)

        img_obj = sitk.ReadImage(img_fid)
        seg_obj = sitk.ReadImage(seg_fid)

        ## image
        array = sitk.GetArrayFromImage(img_obj)
        cropped_img_o = sitk.GetImageFromArray(array)
        cropped_img_o = copy_spacing_ori(img_obj, cropped_img_o)

        z_size = array.shape[0]  # slice 数量
        target_size = [256, 256, z_size]

        # resampling
        img_spa_ori = img_obj.GetSpacing()
        res_img_o = resample_to_fixed_size(cropped_img_o, target_size, is_label=False, logging=True)

        ## label
        lb_arr = sitk.GetArrayFromImage(seg_obj)
        cropped_lb_o = sitk.GetImageFromArray(lb_arr)
        cropped_lb_o = copy_spacing_ori(seg_obj, cropped_lb_o)
        lb_spa_ori = seg_obj.GetSpacing()

        # resampling
        res_lb_o = resample_to_fixed_size(cropped_lb_o, target_size, is_label=True)

        out_img_fid = os.path.join(scan_dir, f'image_{pid}.nii.gz')
        out_lb_fid = os.path.join(scan_dir, f'label_{pid}.nii.gz')

        # then save
        sitk.WriteImage(res_img_o, out_img_fid, True)
        sitk.WriteImage(res_lb_o, out_lb_fid, True)
        print("{} has been saved".format(out_img_fid))
        print("{} has been saved".format(out_lb_fid))


