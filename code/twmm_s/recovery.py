"""Recovery of known perturbations on an already registered working grid."""

import numpy as np
import cv2
from src.registration.cfog import fit_features, extract_cfog
from src.registration.metrics import apply_affine

CONDITIONS = dict(
    T20=(20, 0, 0, 1),
    T40=(40, 0, 0, 1),
    R05=(0, 0, 0.5, 1),
    R10=(0, 0, 1, 1),
    S02=(0, 0, 0, 1.02),
    CMB=(20, 20, 0.5, 1),
)


def resample(im, H, shape, interp):
    offset = np.eye(3)
    offset[:2, 2] = 0.5
    warp = np.linalg.inv(offset) @ np.asarray(H) @ offset
    return cv2.warpPerspective(
        im, warp, (shape[1], shape[0]), flags=interp, borderMode=cv2.BORDER_CONSTANT
    )


def perturbation(name, shape):
    dx, dy, deg, scale = CONDITIONS[name]
    a = np.deg2rad(deg)
    t = np.eye(3)
    t[:2, :2] = scale * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    c = np.array([shape[1], shape[0]]) / 2
    t[:2, 2] = c - t[:2, :2] @ c + [dx, dy]
    return t


def aligned(prepared, H):
    k, ct, ph, mc, mp, init = prepared
    p0 = resample(ph, H, ct.shape, cv2.INTER_LINEAR)
    m0 = resample(mp.astype(np.uint8), H, ct.shape, cv2.INTER_NEAREST)
    idx = np.flatnonzero(mc)
    sample = np.random.default_rng(0).choice(idx, min(2000, len(idx)), replace=False)
    points = (
        np.column_stack((sample % ct.shape[1], sample // ct.shape[1])).astype(float)
        + 0.5
    )
    return p0, m0, points


def recover(face, condition, base, ref, w, mc, extract=extract_cfog):
    p0, m0, pts = base
    t = perturbation(condition, mc.shape)
    p1 = resample(p0, t, mc.shape, cv2.INTER_LINEAR)
    m1 = resample(m0, t, mc.shape, cv2.INTER_NEAREST).astype(bool)
    mov = extract(cv2.cvtColor(p1, cv2.COLOR_RGB2GRAY))
    cv2.setRNGSeed(0)
    h, info = fit_features(ref, mov, np.eye(3), mc, m1, w)
    err = None
    if h is not None:
        diff = apply_affine(h, pts) - apply_affine(np.linalg.inv(t), pts)
        err = float(np.median(np.linalg.norm(diff, axis=1)))
    return dict(
        face=face,
        condition=condition,
        T=t.tolist(),
        Hrec=h.tolist() if h is not None else None,
        error_work_px=err,
        n_points=len(pts),
        ninl=info["n_inliers"],
    )
