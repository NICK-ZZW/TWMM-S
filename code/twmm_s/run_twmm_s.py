"""Register rock photographs to near-surface micro-CT slices.

TWMM-S builds on the TWMM/CFOG matching ideas; see README.md for attribution.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from src.preprocessing.rock_mask import extract_rock_mask_ct, extract_rock_mask_photo
from src.registration.cfog import native_transform
from src.registration.contour import align_contours

PACKAGE = Path(__file__).resolve().parents[2]
from src.registration.cfog import extract_cfog, fit_features
from src.registration.features import gradient_magnitude

DEFAULT = (50, 50, 4)
GRID = (
    [DEFAULT]
    + [(s, 50, 4) for s in (30, 40, 60, 70, 80)]
    + [(50, r, 4) for r in (30, 40, 60, 70, 80)]
    + [(50, 50, l) for l in (2, 3, 5)]
)


def mask_side(m):
    x, y, w, h = cv2.boundingRect(m.astype(np.uint8))
    return (w + h - 2) * 0.5


def center(m):
    q = cv2.moments(m.astype(np.uint8))
    return np.array([q["m10"], q["m01"]]) / q["m00"]


def load(face, data, cache=None):
    ct = cv2.imdecode(np.fromfile(str(data / (face + ".tif")), np.uint8), 0)
    ph = cv2.cvtColor(
        cv2.imdecode(np.fromfile(str(data / (face + ".JPG")), np.uint8), 1),
        cv2.COLOR_BGR2RGB,
    )
    if cache is not None and (cache / (face + ".npz")).exists():
        with np.load(cache / (face + ".npz")) as z:

            def unpack(k):
                shape = tuple(z["s" + k])
                return (
                    np.unpackbits(z["m" + k], count=int(np.prod(shape)))
                    .reshape(shape)
                    .astype(bool)
                )

            mc, mp = unpack("c"), unpack("p")
        if mc.shape != ct.shape or mp.shape != ph.shape[:2]:
            raise ValueError("Mask size mismatch")
    else:
        mc = extract_rock_mask_ct(ct)
        mp = extract_rock_mask_photo(ph)
        if cache is not None:
            cache.mkdir(exist_ok=True, parents=True)
            np.savez(
                cache / (face + ".npz"),
                mc=np.packbits(mc),
                mp=np.packbits(mp),
                sc=mc.shape,
                sp=mp.shape,
            )
    return ct, ph, mc, mp


def prepare(data, arm="D", fixed=None):
    ct0, ph, mc, mp = data
    if arm in ("A", "A-wide"):
        k = float(fixed)
    elif arm == "B":
        k = float(np.sqrt(mp.sum() / mc.sum()))
    else:
        k = mask_side(mp) / mask_side(mc)
    ct = cv2.resize(ct0, None, fx=k, fy=k, interpolation=cv2.INTER_LINEAR)
    m = cv2.resize(
        mc.astype(np.uint8), None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST
    ).astype(bool)
    ct = cv2.bilateralFilter(ct, 9, 75, 75)
    init = np.eye(3)
    if arm in ("D", "E"):
        init[:2] = align_contours(m, mp)[0]
    else:
        init[:2, 2] = center(m) - center(mp)
    return k, ct, ph, m, mp, init


def features(ct, ph):
    a = extract_cfog(ct)
    b = extract_cfog(cv2.cvtColor(ph, cv2.COLOR_RGB2GRAY))
    w = gradient_magnitude(cv2.GaussianBlur(ct, (0, 0), 1.0))
    return a, b, w


def run(face, prepared, arm="D", grid=(DEFAULT,), seed=0):
    k, ct, ph, m, mp, init = prepared
    t = time.process_time()
    a, b, w = features(ct, ph)
    extraction = time.process_time() - t
    for sa, sr, lv in grid:
        cv2.setRNGSeed(seed)
        t = time.process_time()
        M, info = fit_features(
            a, b, init, m, mp, w, sa=sa, levels=lv, search_r=sr, mask_filter=arm != "E"
        )
        dt = time.process_time() - t
        rec = dict(
            face=face,
            arm=arm,
            K=k,
            initial_photo_to_work=init.tolist(),
            sa=sa,
            sr=sr,
            lv=lv,
            seed=seed,
            n_cp=info["n_cp"],
            ninl=info["n_inliers"],
            cpu_features_s=round(extraction, 5),
            cpu_match_s=round(dt, 5),
            M=None if M is None else native_transform(M, k).tolist(),
            M_up=None if M is None else M.tolist(),
        )
        yield rec


def write(rec, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(rec, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def fixed_scale(geom, face):
    return float(
        np.median(
            [v["K"] for f, v in geom.items() if f.split("-")[0] != face.split("-")[0]]
        )
    )


def main():
    from recovery import CONDITIONS, aligned, recover

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=PACKAGE / "data/pictures")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--faces", nargs="+", help="Face identifiers such as 1-1 7-3")
    ap.add_argument(
        "--suite",
        choices=["main", "ablation", "sensitivity", "recovery", "all"],
        default="main",
    )
    ap.add_argument(
        "--scales", type=Path, default=PACKAGE / "results/reported/scales.json"
    )
    ap.add_argument("--cache", type=Path, help="Mask cache for this exact image set")
    a = ap.parse_args()
    cv2.setNumThreads(1)
    available = {p.stem for p in a.data.glob("*.tif") if p.with_suffix(".JPG").exists()}
    faces = sorted(available) if not a.faces else a.faces
    if not faces or set(faces) - available:
        ap.error("Expected matched ID.tif and ID.JPG pairs")
    ab = a.suite in ("all", "ablation")
    sweep = a.suite in ("all", "sensitivity")
    recovery = a.suite in ("all", "recovery")
    if ab:
        geom = json.loads(a.scales.read_text(encoding="utf-8"))
    a.out.mkdir(parents=True, exist_ok=False)
    sample_points = {}
    for face in faces:
        print(face, flush=True)
        data = load(face, a.data, a.cache)
        p = prepare(data)
        for record in run(face, p, grid=GRID if sweep else [DEFAULT]):
            config = tuple(record[s] for s in ("sa", "sr", "lv"))
            if config == DEFAULT:
                d = record
                write(d, a.out / "reference_run" / (face + ".json"))
            if sweep:
                write(
                    record,
                    a.out
                    / "sensitivity"
                    / ("{}__sa{}_sr{}_lv{}.json".format(face, *config)),
                )
        if recovery:
            if d["M_up"] is None:
                raise RuntimeError("No initial transform for " + face)
            base = aligned(p, d["M_up"])
            sample_points[face] = base[2]
            ref = extract_cfog(p[1])
            w = gradient_magnitude(cv2.GaussianBlur(p[1], (0, 0), 1.0))
            for cond in CONDITIONS:
                write(
                    recover(face, cond, base, ref, w, p[3]),
                    a.out / "recovery" / cond / (face + ".json"),
                )
            del base, ref, w
        if ab:
            for arm in ["A", "A-wide", "B", "C", "E"]:
                cfg = (50, 75, 4) if arm == "A-wide" else DEFAULT
                prep = prepare(data, arm, fixed_scale(geom, face))
                rec = next(run(face, prep, arm, [cfg]))
                write(rec, a.out / "ablation" / arm / (face + ".json"))

    if recovery:
        np.savez_compressed(a.out / "recovery" / "sample_points.npz", **sample_points)


if __name__ == "__main__":
    main()
