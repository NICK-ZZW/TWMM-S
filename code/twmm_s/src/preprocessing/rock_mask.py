"""Rock masks for CT slices and optical photographs (GrabCut)."""

from __future__ import annotations

import cv2
import numpy as np

from src.config import (
    PHOTO_ROCK_CENTER_RATIO,
    PHOTO_ROCK_CLOSE_KSIZE,
    PHOTO_ROCK_FALLBACK_THRESH,
    PHOTO_ROCK_GRABCUT_ITERS,
)


def _largest_component(mask):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n <= 1:
        return mask > 0
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == i


def _largest_intersect_component(mask, rect):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n <= 1:
        return mask > 0
    x0, y0, w, h = rect
    best_i, best_inter = (1, -1)
    for i in range(1, n):
        x, y, cw, ch, _ = stats[i]
        ix = max(x, x0)
        iy = max(y, y0)
        ix1 = min(x + cw, x0 + w)
        iy1 = min(y + ch, y0 + h)
        inter = max(0, ix1 - ix) * max(0, iy1 - iy)
        if inter > best_inter:
            best_inter, best_i = (inter, i)
    return labels == best_i


def _center_rect(h, w, center_ratio):
    r = np.sqrt(center_ratio)
    x0 = int(w * (1 - r) / 2)
    y0 = int(h * (1 - r) / 2)
    return (x0, y0, w - 2 * x0, h - 2 * y0)


def _fallback_center_crop(bgr, thresh=PHOTO_ROCK_FALLBACK_THRESH):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    mm = (1.0 - 0.9) / 2.0
    x0, y0 = (int(w * mm), int(h * mm))
    mask = np.zeros((h, w), np.uint8)
    mask[y0 : h - y0, x0 : w - x0] = (gray[y0 : h - y0, x0 : w - x0] > thresh).astype(
        np.uint8
    ) * 255
    return _largest_component(mask > 0)


def _rock_foreground(bgr, center_ratio, grabcut_iters, close_ksize):
    h, w = bgr.shape[:2]
    x0, y0, rw, rh = _center_rect(h, w, center_ratio)
    mask = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    mask[y0 : y0 + rh, x0 : x0 + rw] = cv2.GC_PR_FGD
    mask[0, :] = cv2.GC_BGD
    mask[-1, :] = cv2.GC_BGD
    mask[:, 0] = cv2.GC_BGD
    mask[:, -1] = cv2.GC_BGD
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    cv2.setRNGSeed(0)
    cv2.grabCut(bgr, mask, (0, 0, w, h), bgd, fgd, grabcut_iters, cv2.GC_INIT_WITH_MASK)
    fg = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8)
    fg = cv2.morphologyEx(
        fg, cv2.MORPH_CLOSE, np.ones((close_ksize, close_ksize), np.uint8)
    )
    rock = _largest_intersect_component(fg > 0, (x0, y0, rw, rh))
    used_fallback = bool(rock.mean() < 0.2)
    if used_fallback:
        rock = _fallback_center_crop(bgr)
    return rock


def extract_rock_mask_ct(
    ct,
    center_ratio=PHOTO_ROCK_CENTER_RATIO,
    grabcut_iters=PHOTO_ROCK_GRABCUT_ITERS,
    close_ksize=PHOTO_ROCK_CLOSE_KSIZE,
):
    gray = ct if ct.ndim == 2 else ct[:, :, 0]
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return _rock_foreground(bgr, center_ratio, grabcut_iters, close_ksize)


def extract_rock_mask_photo(
    photo_rgb,
    center_ratio=PHOTO_ROCK_CENTER_RATIO,
    grabcut_iters=PHOTO_ROCK_GRABCUT_ITERS,
    close_ksize=PHOTO_ROCK_CLOSE_KSIZE,
):
    bgr = cv2.cvtColor(photo_rgb, cv2.COLOR_RGB2BGR)
    return _rock_foreground(bgr, center_ratio, grabcut_iters, close_ksize)
