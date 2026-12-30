"""CFOG descriptors, RANSAC fitting and single-transform registration.

CFOG follows Ye et al. (2019); the matching pipeline builds on TWMM
(Meng et al., 2022; https://github.com/mlxljz/TWMM). This is an independent
NumPy/OpenCV implementation.
"""

import cv2
import numpy as np

from src.registration.features import gradient_magnitude
from src.registration.metrics import apply_affine as _apply


def _inv_affine(M):
    A = np.asarray(M, np.float64)
    if A.shape == (3, 3):
        return np.linalg.inv(A)
    R = A[:2, :2]
    t = A[:2, 2]
    Ri = np.linalg.inv(R)
    return np.hstack([Ri, (Ri @ -t).reshape(2, 1)])


def native_transform(M, K):
    A = np.asarray(M, np.float64)
    # Match the pixel-center convention of the native checkpoints.
    T_in = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])
    T_out = np.array([[1.0, 0.0, -0.5], [0.0, 1.0, -0.5], [0.0, 0.0, 1.0]])
    S = np.diag([1.0 / float(K), 1.0 / float(K), 1.0])
    return T_out @ S @ A @ T_in


def extract_cfog(
    gray,
    n_orient: int = 9,
    sigma: float = 2.0,
    sigma_orient: float = 1.0,
    pre_sigma: float = 1.0,
) -> np.ndarray:
    g = np.asarray(gray, np.float32)
    if pre_sigma and pre_sigma > 0:
        g = cv2.GaussianBlur(g, (0, 0), pre_sigma)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    chans = np.zeros((*gx.shape, n_orient), np.float32)
    for k in range(n_orient):
        th = 2.0 * np.pi * k / n_orient
        chans[:, :, k] = np.abs(gx * np.cos(th) + gy * np.sin(th))
    if sigma and sigma > 0:
        for k in range(n_orient):
            chans[:, :, k] = cv2.GaussianBlur(chans[:, :, k], (0, 0), sigma)
    if sigma_orient and sigma_orient > 0:
        half = int(max(1, np.ceil(3 * sigma_orient)))
        xs = np.arange(-half, half + 1, dtype=np.float32)
        kern = np.exp(-0.5 * (xs / sigma_orient) ** 2)
        kern /= kern.sum()
        src = chans.copy()
        for k in range(n_orient):
            acc = np.zeros_like(src[:, :, 0])
            for j, wv in zip(xs.astype(int), kern):
                acc += float(wv) * src[:, :, (k + j) % n_orient]
            chans[:, :, k] = acc
    norm = np.sqrt((chans**2).sum(axis=2, keepdims=True)) + 1e-06
    return (chans / norm).astype(np.float32)


def refine_transform(ref_pts, mov_pts, model="homography", ransac_thresh=3.0):
    if model != "homography":
        raise ValueError("Expected a homography")
    out = dict(
        M=None,
        n_cp=0,
        n_inliers=0,
        inlier_ratio=0.0,
        resid_median=float("nan"),
        resid_mean=float("nan"),
        inlier_mask=None,
    )
    if ref_pts is None or mov_pts is None or len(mov_pts) < 4:
        return out
    src = np.asarray(mov_pts, np.float32).reshape(-1, 1, 2)
    dst = np.asarray(ref_pts, np.float32).reshape(-1, 1, 2)
    out["n_cp"] = int(len(src))
    M, inl = cv2.findHomography(src, dst, cv2.RANSAC, ransac_thresh)
    if M is None or inl is None or not np.isfinite(M).all():
        return out
    mask = np.asarray(inl).ravel().astype(bool)
    M = np.asarray(M, np.float64)
    out["M"] = M
    proj = _apply(M, np.asarray(mov_pts, np.float64))
    d = np.linalg.norm(proj - np.asarray(ref_pts, np.float64), axis=1)
    d = np.nan_to_num(d, nan=np.inf, posinf=np.inf)
    d_in = d[mask] if mask.any() else d
    out["inlier_mask"] = mask
    out["n_inliers"] = int(mask.sum())
    out["inlier_ratio"] = round(float(mask.mean()), 3)
    out["resid_median"] = round(float(np.median(d_in)), 3)
    out["resid_mean"] = round(float(d_in.mean()), 3)
    return out


def _refine_once(
    cfog_ref,
    cfog_mov,
    init_M,
    mask_ref,
    mask_mov,
    ref_grad,
    sa,
    levels,
    search_r,
    sim_thresh,
    use_w,
    ransac_thresh,
):
    from src.registration.twmm_strict import twmm_match_strict

    empty = dict(
        n_cp=0,
        n_inliers=0,
        inlier_ratio=0.0,
        resid_median=float("nan"),
        resid_mean=float("nan"),
    )
    ref_pts, mov_pts, _ = twmm_match_strict(
        cfog_ref,
        cfog_mov,
        init_M,
        sa=sa,
        n_levels=levels,
        search_r=search_r,
        mask_ref=mask_ref,
        sim_thresh=sim_thresh,
        ref_grad=ref_grad,
        use_w=use_w,
    )
    if ref_pts is None:
        return (None, empty)
    if mask_mov is not None:
        h, w = mask_mov.shape[:2]
        xi = np.clip(np.round(mov_pts[:, 0]).astype(int), 0, w - 1)
        yi = np.clip(np.round(mov_pts[:, 1]).astype(int), 0, h - 1)
        keep = mask_mov[yi, xi].astype(bool)
        keep &= (
            (mov_pts[:, 0] >= 0)
            & (mov_pts[:, 0] < w)
            & (mov_pts[:, 1] >= 0)
            & (mov_pts[:, 1] < h)
        )
        if int(keep.sum()) < 4:
            return (None, empty)
        ref_pts, mov_pts = ref_pts[keep], mov_pts[keep]
    info = refine_transform(ref_pts, mov_pts, ransac_thresh=ransac_thresh)
    return info["M"], info


def align_cfog_twmm(
    gray_ct,
    photo_rgb,
    init_M,
    mask_ct=None,
    mask_ph=None,
    *,
    n_orient=9,
    sigma=2.0,
    pre_sigma=1.0,
    search_r=50,
    sim_thresh=0.0,
    levels=4,
    model="homography",
    ransac_thresh=3.0,
    min_inliers=20,
    min_inlier_ratio=0.0,
    matcher="twmm",
    sa=50,
    use_w=True,
    mask_filter=True,
):
    if model != "homography" or matcher != "twmm":
        raise ValueError("Expected TWMM and a homography")
    cfog_ct = extract_cfog(gray_ct, n_orient=n_orient, sigma=sigma, pre_sigma=pre_sigma)
    if photo_rgb.ndim == 3:
        photo_gray = cv2.cvtColor(photo_rgb, cv2.COLOR_RGB2GRAY)
    else:
        photo_gray = photo_rgb
    cfog_ph = extract_cfog(
        photo_gray, n_orient=n_orient, sigma=sigma, pre_sigma=pre_sigma
    )
    ref_grad = None
    if use_w:
        g_src = gray_ct
        if pre_sigma and pre_sigma > 0:
            g_src = cv2.GaussianBlur(gray_ct, (0, 0), pre_sigma)
        ref_grad = gradient_magnitude(g_src)

    return fit_features(
        cfog_ct,
        cfog_ph,
        init_M,
        mask_ct,
        mask_ph,
        ref_grad,
        sa,
        levels,
        search_r,
        sim_thresh,
        use_w,
        ransac_thresh,
        min_inliers,
        min_inlier_ratio,
        mask_filter,
    )


def fit_features(
    cfog_ct,
    cfog_ph,
    init_M,
    mask_ct,
    mask_ph,
    ref_grad,
    sa=50,
    levels=4,
    search_r=50,
    sim_thresh=0.0,
    use_w=True,
    ransac_thresh=3.0,
    min_inliers=20,
    min_inlier_ratio=0.0,
    mask_filter=True,
):
    M, info = _refine_once(
        cfog_ct,
        cfog_ph,
        init_M,
        mask_ct if mask_filter else None,
        mask_ph if mask_filter else None,
        ref_grad,
        sa,
        levels,
        search_r,
        sim_thresh,
        use_w,
        ransac_thresh,
    )
    ok = (
        M is not None
        and info["n_inliers"] >= min_inliers
        and info["inlier_ratio"] >= min_inlier_ratio
    )
    return (M if ok else None), info
