import cv2
import numpy as np


def align_contours(mask_ref, mask_mov):
    ref = mask_ref.astype(np.uint8)
    mov = mask_mov.astype(np.uint8)
    mr = cv2.moments(ref)
    mm = cv2.moments(mov)
    if mr["m00"] == 0 or mm["m00"] == 0:
        return (None, 0.0)
    cr = np.array([mr["m10"] / mr["m00"], mr["m01"] / mr["m00"]])
    cm = np.array([mm["m10"] / mm["m00"], mm["m01"] / mm["m00"]])
    s = np.sqrt(mr["m00"] / mm["m00"])
    H, W = ref.shape
    M = np.array([[s, 0.0, cr[0] - s * cm[0]], [0.0, s, cr[1] - s * cm[1]]])
    warped = cv2.warpAffine(mov, M, (W, H))
    inter = int(np.logical_and(ref > 0, warped > 0).sum())
    union = int(np.logical_or(ref > 0, warped > 0).sum())
    return (M, inter / union if union > 0 else 0.0)
