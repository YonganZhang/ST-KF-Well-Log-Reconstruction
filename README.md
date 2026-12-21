# ST-KF: Boundary-Gated Soft-Thresholding Kalman Fusion for Robust Well-Log Reconstruction

Official public code, reproduction scripts, editable architecture figure sources, and frozen model weights for:

> **Boundary-Gated Soft-Thresholding Kalman Fusion for Robust Well-Log Reconstruction from Point Gaps to Whole Wells**  
> Yongan Zhang, Zhihan Qiu, Yizheng Li, and Youzhuang Sun (*IEEE Transactions on Geoscience and Remote Sensing*, under revision).

## Overview

ST-KF unifies three sequential modules under explicit training–inference decoupling:
1. **Multiscale Soft-Thresholding Denoising** (3-level undecimated Haar wavelet shrinkage with learnable thresholds plus inference-time neighbourhood-gated firm despiking).
2. **Distance-Gated Anchor Bridge** on a 3-layer Transformer encoder ($d_{\text{model}}=128$, 4 heads, 597,793 total parameters), trained on uncleaned spiky chords to prevent boundary copying shortcuts.
3. **Variance-Decoupled Soft-Thresholding Kalman Fusion**, solving the conditional AR(1) tridiagonal smoothing system in closed form via double-precision parallel cyclic reduction.

## Public Datasets (All Open Access)

| Region | Wells Enrolled | Official Public Source |
|---|---|---|
| Norwegian Northern North Sea (FORCE 2020) | 114 | https://doi.org/10.5281/zenodo.4351156 |
| New Zealand Taranaki Basin (IBM DAX / Gama et al. benchmark) | 149 | https://doi.org/10.5281/zenodo.10987946 |
| US Kansas Midcontinent (Kansas Geological Survey 2022 LAS Archive) | 66 | https://www.kgs.ku.edu/PRS/Scans/Log_Summary/2022.zip |

## Repository Structure

- `src/rv2/` — Core ST-KF architecture, cyclic-reduction tridiagonal Kalman fusion solver, baselines, data pipelines, masks, windows, and statistical evaluation utilities.
- `scripts/` — End-to-end FORCE 2020 cleaning, splitting, 5-seed training, ablation, sensitivity, Taranaki zero-shot evaluation, and manuscript figure generation scripts (`paper_fig2_data.py` through `paper_fig7_uncertainty.py`).
- `third_continent_kansas/` — Complete US Kansas Geological Survey (KGS) LAS download, QC screening, API-10 deduplication, frozen zero-shot inference, source-only LightGBM restoration, and 3-km spatial-cluster Wilcoxon-Holm evaluation suite (`wells.csv`, `linkage.csv`, `metrics.csv`, `tests.csv`, and SHA-256 verification manifests).
- `splits/` — Spatial-cluster well partitions and training-only normalization statistics.
- `figures_editable/` — Editable native PowerPoint (`.pptx`), vector `.pdf`, and high-resolution `.png` master files for Fig. 1.

## Trained Checkpoints & Release Assets

Frozen 5-seed ST-KF checkpoints (`v6b_s0`–`v6b_s4`, 597,793 parameters each), source-only restored LightGBM models (5 seeds × 2 targets), and the editable Fig. 1 bundle are hosted in [GitHub Release `v1.0.0`](https://github.com/YonganZhang/ST-KF-Well-Log-Reconstruction/releases/tag/v1.0.0).

## Environment

Tested with Python 3.10, PyTorch 2.13, Lightning 2.6.6, PyPOTS 1.5, LightGBM 4.7, and SciPy 1.15.

```bash
pip install -r requirements.txt
export PYTHONPATH=$PWD/src
```

## License

Released under the [MIT License](LICENSE).
