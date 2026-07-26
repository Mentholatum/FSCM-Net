import numpy as np
import os
import glob
import SimpleITK as sitk


# helper function
def copy_spacing_ori(src, dst):
    dst.SetSpacing(src.GetSpacing())
    dst.SetOrigin(src.GetOrigin())
    dst.SetDirection(src.GetDirection())
    return dst


if __name__ == '__main__':
    data_folder = '/mnt/500BB4BC53DFF37D/data/Heart/CARE2025_MyoPS/CenterC'  # Replace the path to your raw CARE dataset.
    imgs = glob.glob(data_folder + "/*/*_C0.nii.gz")
    imgs = sorted(imgs)
    segs = sorted(glob.glob(data_folder + "/*/*_gd.nii.gz"))
    pids = [pid.split("Case")[-1].split("/")[0].split("_")[0] for pid in imgs]

    OUT_FOLDER = "./tmp_normalized/"
    os.makedirs(OUT_FOLDER, exist_ok=True)

    # Ensure same number of images and labels
    assert len(imgs) == len(segs), f"Number of images ({len(imgs)}) != labels ({len(segs)})"

    for idx, (img_fid, seg_fid) in enumerate(zip(imgs, segs)):
        # --- Process image ---
        img_obj = sitk.ReadImage(img_fid)
        array = sitk.GetArrayFromImage(img_obj)

        min_val = array.min()
        max_val = array.max()
        if max_val > min_val:
            array = (array - min_val) / (max_val - min_val) * 255.0
        else:
            array = np.zeros_like(array)

        wined_img = sitk.GetImageFromArray(array.astype(np.float32))  # or np.uint8 if you prefer
        wined_img = copy_spacing_ori(img_obj, wined_img)

        # --- Process label: remap 1220 and 2221 to 200 ---
        seg_obj = sitk.ReadImage(seg_fid)
        seg_array = sitk.GetArrayFromImage(seg_obj)

        # Create a copy to avoid modifying original
        new_seg_array = seg_array.copy()
        # Replace 1220 and 2221 with 200
        new_seg_array[(seg_array == 1220) | (seg_array == 2221)] = 200

        # Convert back to image
        new_seg_obj = sitk.GetImageFromArray(new_seg_array.astype(np.uint16))  # use appropriate dtype
        new_seg_obj = copy_spacing_ori(seg_obj, new_seg_obj)

        # --- Save ---
        pid = pids[idx]
        out_img_fid = os.path.join(OUT_FOLDER, f'image_{pid}.nii.gz')
        out_lb_fid = os.path.join(OUT_FOLDER, f'label_{pid}.nii.gz')

        sitk.WriteImage(wined_img, out_img_fid, True)
        sitk.WriteImage(new_seg_obj, out_lb_fid, True)

        print(f"Saved: {out_img_fid}")
        print(f"Saved: {out_lb_fid}")
