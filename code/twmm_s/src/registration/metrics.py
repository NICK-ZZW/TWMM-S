import numpy as np


def apply_affine(M, pts):
    M = np.asarray(M, np.float64)
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    if M.shape == (3, 3):
        q = pts @ M[:2, :2].T + M[:2, 2]
        w = pts @ M[2, :2] + M[2, 2]
        return q / np.where(np.abs(w) < 1e-12, np.nan, w)[:, None]
    return pts @ M[:2, :2].T + M[:2, 2]
