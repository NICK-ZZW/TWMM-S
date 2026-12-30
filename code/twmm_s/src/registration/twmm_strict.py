"""TWMM multilevel weighted template-matching core.

The weighted multilevel matching and max-index backtracking follow TWMM
(Meng et al., 2022; https://github.com/mlxljz/TWMM). This file is an
independent NumPy/OpenCV implementation that adds mask filtering.
"""

from __future__ import annotations

import cv2
import numpy as np

from src.registration.cfog import _apply, _inv_affine


def _patch_sim_map(cfog_mov, tpl, sr, ex, ey):
    side = 2 * sr + 1
    sa = tpl.shape[0]
    half = sa // 2
    wx0, wy0 = (int(round(ex)) - half - sr, int(round(ey)) - half - sr)
    H, W = cfog_mov.shape[:2]
    cx0, cy0 = (max(0, wx0), max(0, wy0))
    cx1, cy1 = (min(W, wx0 + sa + 2 * sr), min(H, wy0 + sa + 2 * sr))
    if cx1 - cx0 < sa or cy1 - cy0 < sa:
        return None
    win = np.ascontiguousarray(cfog_mov[cy0:cy1, cx0:cx1])
    acc = None
    for c in range(tpl.shape[2]):
        r = cv2.matchTemplate(win[:, :, c], tpl[:, :, c], cv2.TM_CCORR)
        acc = r.astype(np.float32) if acc is None else acc + r
    full = np.full((side, side), -np.inf, np.float32)
    ox, oy = (cx0 - wx0, cy0 - wy0)
    full[oy : oy + acc.shape[0], ox : ox + acc.shape[1]] = -acc
    return _normalize_cost(full)


def _normalize_cost(full):
    ok = np.isfinite(full)
    if not ok.any():
        return full
    v = full[ok]
    lo, hi = (float(v.min()), float(v.max()))
    if hi - lo < 1e-12:
        out = np.full_like(full, -np.inf)
        out[ok] = 1.0
        return out
    out = np.full_like(full, -np.inf)
    out[ok] = 1.0 - (full[ok] - lo) / (hi - lo)
    return out


def atomic_maps(
    cfog_ref,
    cfog_mov,
    centers,
    est,
    sa,
    sr,
    ref_grad=None,
    use_w=True,
    weight_pow: float = 1.0,
):
    n = len(centers)
    maps = np.empty((n, 2 * sr + 1, 2 * sr + 1), np.float32)
    keep = np.zeros(n, bool)
    grad = None if ref_grad is None else np.asarray(ref_grad, np.float32)
    for i in range(n):
        cy, cx = (int(centers[i, 1]), int(centers[i, 0]))
        if (
            cy - sa // 2 < 0
            or cx - sa // 2 < 0
            or cy + sa // 2 > cfog_ref.shape[0]
            or (cx + sa // 2 > cfog_ref.shape[1])
        ):
            continue
        tpl = cfog_ref[cy - sa // 2 : cy + sa // 2, cx - sa // 2 : cx + sa // 2].copy()
        if use_w and grad is not None:
            wa = grad[cy - sa // 2 : cy + sa // 2, cx - sa // 2 : cx + sa // 2]
            if weight_pow != 1.0:
                wa = np.power(np.maximum(wa, 0.0), weight_pow)
            tpl *= wa.astype(np.float32)[:, :, None]
        m = _patch_sim_map(cfog_mov, tpl, sr, est[i, 0], est[i, 1])
        if m is None:
            continue
        maps[i] = m
        keep[i] = True
    return (maps[keep], np.flatnonzero(keep))


_NEG = np.float32(-1e30)


def _pool3x3(a):
    d = cv2.dilate(np.where(np.isfinite(a), a, _NEG), np.ones((3, 3), np.uint8))
    d[d <= _NEG] = -np.inf
    return d


def build_mlm_pyramid(maps0, centers0, sa, n_levels, mib_pool=3):
    levels = [(centers0, maps0)]
    child_of = [None]
    for level in range(n_levels - 1):
        c_l, m_l = levels[-1]
        d = int(sa * 2**level // 2)
        cur_idx = {tuple(map(int, c)): i for i, c in enumerate(c_l)}
        cands = sorted({(int(c[0]) - d, int(c[1]) - d) for c in c_l})
        p_centers, p_maps, p_child = ([], [], [])
        for px, py in cands:
            kids = [
                (px - d, py - d),
                (px + d, py - d),
                (px - d, py + d),
                (px + d, py + d),
            ]
            if not all((k in cur_idx for k in kids)):
                continue
            idx4 = [cur_idx[k] for k in kids]
            pooled = np.stack([_pool3x3(m_l[i]) for i in idx4])
            bad = ~np.isfinite(pooled).all(axis=0)
            pm = (pooled.sum(axis=0, dtype=np.float64) / 4.0).astype(np.float32)
            pm[bad] = -np.inf
            p_centers.append((px, py))
            p_maps.append(pm)
            p_child.append(idx4)
        if not p_centers:
            break
        pm = np.stack(p_maps)
        pm[~np.isfinite(pm)] = -np.inf
        levels.append((np.asarray(p_centers, np.float64), pm))
        child_of.append(np.asarray(p_child, np.int64))
    return (levels, child_of)


def _argmax3x3(m, sx, sy):
    side = m.shape[0]
    x0, x1 = (max(0, sx - 1), min(side, sx + 2))
    y0, y1 = (max(0, sy - 1), min(side, sy + 2))
    blk = m[y0:y1, x0:x1]
    j = int(np.argmax(blk))
    dy, dx = divmod(j, blk.shape[1])
    return (x0 + dx, y0 + dy, float(blk[dy, dx]))


def mib_backtrack(levels, child_of):
    top = len(levels) - 1
    _, maps = levels[top]
    n_top = maps.shape[0]
    corr = np.empty((n_top, 2), np.int64)
    score = np.empty(n_top, np.float64)
    for p in range(n_top):
        j = int(np.argmax(maps[p]))
        sy, sx = divmod(j, maps[p].shape[1])
        corr[p] = (sx, sy)
        score[p] = float(maps[p, sy, sx])
    cur_corr, cur_score = (corr, score)
    for level in range(top - 1, -1, -1):
        _, m_l = levels[level]
        kids = child_of[level + 1]
        n_l = m_l.shape[0]
        best = np.full((n_l, 2), -1, np.int64)
        best_s = np.full(n_l, -np.inf, np.float64)
        for p in range(kids.shape[0]):
            sx0, sy0 = (int(cur_corr[p, 0]), int(cur_corr[p, 1]))
            s0 = cur_score[p]
            if not np.isfinite(s0):
                continue
            for c in kids[p]:
                sx, sy, v = _argmax3x3(m_l[c], sx0, sy0)
                if not np.isfinite(v):
                    continue
                s = s0 + v
                if s > best_s[c]:
                    best_s[c], best[c] = (s, (sx, sy))
        cur_corr, cur_score = (best, best_s)
    return (cur_corr, cur_score)


def twmm_match_strict(
    cfog_ref,
    cfog_mov,
    init_M,
    sa: int = 50,
    n_levels: int = 4,
    search_r: int = 50,
    mask_ref=None,
    min_cp: int = 20,
    sim_thresh: float = 0.0,
    ref_grad=None,
    use_w: bool = True,
    weight_pow: float = 1.0,
    mib_pool: int = 3,
):
    sa = int(sa)
    sr = int(search_r)
    if sa < 4 or sr < 1 or n_levels < 1:
        return (None, None, None)
    H, W = cfog_ref.shape[:2]
    ys = np.arange(sa // 2, H - sa // 2, sa)
    xs = np.arange(sa // 2, W - sa // 2, sa)
    if len(ys) == 0 or len(xs) == 0:
        return (None, None, None)
    gx, gy = np.meshgrid(xs, ys)
    centers = np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float64)
    if mask_ref is not None:
        keep = mask_ref[centers[:, 1].astype(int), centers[:, 0].astype(int)].astype(
            bool
        )
        centers = centers[keep]
    if len(centers) < min_cp:
        return (None, None, None)
    est = _apply(_inv_affine(init_M), centers)
    maps0, keep0 = atomic_maps(
        cfog_ref,
        cfog_mov,
        centers,
        est,
        sa,
        sr,
        ref_grad=ref_grad,
        use_w=use_w,
        weight_pow=weight_pow,
    )
    if len(keep0) < min_cp:
        return (None, None, None)
    centers, est = (centers[keep0], est[keep0])
    levels, child_of = build_mlm_pyramid(maps0, centers, sa, n_levels, mib_pool)
    corr, score = mib_backtrack(levels, child_of)
    bad = corr[:, 0] < 0
    ok = ~bad
    if sim_thresh > 0:
        ok &= score >= sim_thresh
    if int(ok.sum()) < min_cp:
        return (None, None, None)
    mov = np.empty((len(centers), 2), np.float64)
    mov[:, 0] = np.round(est[:, 0]) + (corr[:, 0] - sr)
    mov[:, 1] = np.round(est[:, 1]) + (corr[:, 1] - sr)
    return (centers[ok], mov[ok], score[ok].astype(np.float32))
