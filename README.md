# TWMM-S

TWMM-S registers a prepared rock surface photograph to a near-surface micro-CT slice. It is a marker-free, training-free workflow for unmarked rock faces, described in the accompanying manuscript.

**This repository contains the core registration code only.** The benchmark data and results — the 50 CT–photograph pairs, 500 checkpoint pairs, reference transforms, derived benchmark tables, evaluation and figure scripts, and figure files — are **not** included in this repository. They are available from Zhiwen Zheng (13343295127@163.com) upon reasonable request. Raw CT slices and surface photographs are not redistributed.

## Contents

```text
code/twmm_s/        Core registration implementation
requirements.txt    Python dependencies (NumPy, OpenCV)
LICENSE             MIT licence for the code
LICENSE_DATA        Terms for benchmark data provided on request
CITATION.cff        Software citation metadata
checksums/          SHA-256 checksums of the files in this repository
```

## Setup

Run commands from the repository root in a clean Python 3.12 environment. For Windows, use `.venv\Scripts\activate` after creating the environment; on Linux or macOS use `source .venv/bin/activate`.

```sh
python -m venv .venv
```

After activation, install the dependencies:

```sh
python -m pip install -r requirements.txt
```

## Register images

The CT slices and surface photographs are not included in this repository. Obtain them from Zhiwen Zheng (13343295127@163.com), then supply a directory of matching `ID.tif` (near-surface CT slice) and `ID.JPG` (prepared surface photograph) files with `--data`:

```sh
python code/twmm_s/run_twmm_s.py --data path/to/pictures --faces 1-1 7-5 --out runs/sample
```

Omit `--faces` to process the full dataset. The default suite (`main`) runs configuration D. Other choices are `ablation`, `sensitivity`, `recovery` and `all`; the complete experiment requires substantially more time and memory. The A controls use supplied block scales and require the corresponding block IDs. Use a separate mask cache for each dataset if passing `--cache`.

```sh
python code/twmm_s/run_twmm_s.py --data path/to/pictures --suite all --out runs/full
```

### Model and coordinates

1. Estimate the scale K as the ratio of mean horizontal and vertical mask spans (photograph divided by native CT). A span is the maximum coordinate minus the minimum. Resample the CT slice and its mask.
2. Multiply photograph offsets from its mask centroid by the square root of the resampled CT mask area divided by photograph mask area. Add the resampled CT centroid. Invert this single mapping to predict search centers.
3. Compute nine channels of oriented gradients. Match 50-pixel templates within ±50 photograph pixels on both axes, using four pyramid levels. Fit one homography with OpenCV RANSAC at a 3-working-pixel threshold and retain it with at least 20 inliers.
4. The field `M_up` stores the working-grid homography. To project a native photograph point, add 0.5 to each coordinate, apply `M_up` with homogeneous division, divide by K and subtract 0.5. The field `M` already combines these operations. Apply it directly to integer-centered photograph coordinates.

The reference run uses one OpenCV thread and seed zero. Library builds, hardware and threading can affect numerical results and timing.

| Configuration | Scale | Initialization | Radius (photo px) |
| --- | --- | --- | ---: |
| A | Median of faces from the other eight blocks | Centroid translation | 50 |
| A-wide | Same as A | Centroid translation | 75 |
| B | Square root of native mask area ratio | Centroid translation | 50 |
| C | Mask span ratio | Centroid translation | 50 |
| D | Mask span ratio | Residual scale correction and centroid alignment | 50 |
| E | Same as D | Same as D, without mask checks during matching | 50 |

## Data and results availability

- **Code**: this repository, under the MIT licence (`LICENSE`).
- **Benchmark data and results**: the 50 CT–photograph pairs, 500 checkpoint pairs, reference transforms, derived benchmark tables, evaluation/figure scripts and figure files are not public; contact Zhiwen Zheng (13343295127@163.com). Checkpoint annotations and derived benchmark tables are provided under CC BY 4.0 (`LICENSE_DATA`); raw CT slices and photographs remain subject to the authors' data-sharing conditions.
- This code-only repository cannot reproduce the manuscript tables or figures without the data and scripts obtained on request.

## Related work and attribution

The CFOG representation and the weighted multilevel template-matching core follow TWMM (Meng et al., 2022) and CFOG (Ye et al., 2019). The original TWMM code is available at https://github.com/mlxljz/TWMM. This repository is an independent NumPy/OpenCV implementation for rock surface photographs and near-surface micro-CT slices. It adds rock-mask scale estimation, residual scale correction and centroid alignment, mask filtering, and the benchmark and evaluation protocol described in the manuscript. It does not redistribute the original TWMM code or third-party model weights.

References:

- Meng, L., Zhou, J., Liu, S., Wang, Z., Zhang, X., Ding, L., Shen, L., Wang, S., 2022. A robust registration method for UAV thermal infrared and visible images taken by dual-cameras. *ISPRS Journal of Photogrammetry and Remote Sensing* 192, 189–214. https://doi.org/10.1016/j.isprsjprs.2022.08.018
- Ye, Y., Bruzzone, L., Shan, J., Bovolo, F., Zhu, Q., 2019. Fast and robust matching for multimodal remote sensing image registration. *IEEE Transactions on Geoscience and Remote Sensing* 57, 9059–9070. https://doi.org/10.1109/TGRS.2019.2924684

## Licensing

See [LICENSE](LICENSE) for the MIT software licence, [LICENSE_DATA](LICENSE_DATA) for the terms applying to checkpoint annotations and derived benchmark tables provided on request, and [CITATION.cff](CITATION.cff) for software attribution. Raw CT and photograph images are not included in this repository and are not redistributed.
