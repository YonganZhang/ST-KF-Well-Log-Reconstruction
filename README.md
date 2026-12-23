# ST-KF for well-log reconstruction

[Release files](https://github.com/YonganZhang/ST-KF-Well-Log-Reconstruction/releases) · [Results](results/) · [FORCE partitions](splits/) · [Kansas evaluation](third_continent_kansas/)

This repository contains the ST-KF implementation, inference weights, split assignments and aggregate evaluation records for the FORCE, Taranaki and Kansas benchmarks. You can check the statistics without downloading the well logs or running any model. For inference, use the **v1.1.0** packages together with the matching code. The public tables contain well-level statistics, not depth-indexed measurement records.

## 1. Check the published numbers on CPU

Run commands from the repository root on Linux. The reference environment uses Python 3.10.12. For the table checks alone, install the numerical packages below. Use the full requirements for neural inference or data processing.

```bash
git clone --branch v1.1.0 https://github.com/YonganZhang/ST-KF-Well-Log-Reconstruction.git
cd ST-KF-Well-Log-Reconstruction
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.2.6 pandas==2.3.3 scipy==1.15.3 statsmodels==0.14.6
export PYTHONPATH=src
python scripts/verify_results.py
python scripts/verify_ablation.py
```

The first command recomputes scenario means, pooled statistics and paired tests from the archived aggregate records. It also invokes `third_continent_kansas/verify.py --tables-only` to check the Kansas cohort, coverage, well and cluster tests, and pooled R². The second command checks all 30 trained-component ablation rows. These checks use the supplied error sums and target sums of squares. They do not check original LAS samples or re-create predictions.

| Resource | Contents |
|---|---|
| `src/rv2/` | Data, masks, windows, networks, smoother and frozen-run loader |
| `splits/force2020_split_v1.json`, `*_wells.csv` | Locked well roles and well-level split diagnostics |
| `results/force_per_well.csv.gz`, `ot_per_well.csv.gz` | Per-run, per-well model errors by scenario and target, plus separate `*_sst.csv` denominators |
| `results/v7_test_*.csv` | FORCE summaries, ranks, bootstrap intervals, pooled metrics and full test families |
| `results/tests_942.csv` | External comparisons after within-family correction |
| `results/ot_*.csv` | NPHI/PEF counts, rankings, pooled scores and 330 tests including 312 anchored comparisons |
| `results/final_ablation.csv` | Trained variants relative to the backbone with inference enhancements off |
| `results/taranaki_full_*.csv` | New Zealand well-level error sums, metrics and tests |
| `third_continent_kansas/` | LAS preparation, transfer, checksums, per-well errors and spatial sensitivity |
| `figures_editable/` | Editable Fig. 1 and PDF/PNG exports |

### Statistical conventions

- For FORCE, first average each well's RMSE over seeds, then average wells. Pool squared errors and counts across the 13 anchored standard scenarios for the pooled RMSE. For R², sum the target sums of squares centered within each scenario. The 14-scenario summary includes whole-well masking and excludes Linear.
- `v7_test_tests.csv` contains 1,338 rows. Each well-set × scenario × target family includes available external baselines **and** three inference variants. Correct two-sided Wilcoxon and paired t-test p-values separately with Holm, then remove the 396 internal comparisons to get `tests_942.csv`. Reapplying Holm to those 942 rows changes the families. The 702 standard anchored tests plus 96 noisy 20 m comparisons give 798 anchored tests. The other 144 cover whole wells. A negative `rel_pct` favors ST-KF. The external Wilcoxon counts at 0.05 are 794 wins, 147 nonsignificant and one loss.
- Preserve the row order of the compressed score files when checking exact ties. Reordering floating-point summands can change comparisons between nearly identical internal variants. The label `原稿方法` identifies the ST-KF-Autoformer baseline. A blank metric represents an unevaluated combination. Linear has no whole-well prediction.
- Taranaki and Kansas take the square root of the seed-mean MSE within each well before averaging wells. Whole-well Kansas therefore has six eligible models. The published sets have 114 FORCE wells (66 train, 10 validation, 38 blind), 149 Taranaki wells and 66 Kansas wells.
- For the separate NPHI/PEF experiment, the predictors are GR, DTC, CALI and log10 deep and medium resistivity. Comparators are Transformer, SAITS, BiGRU and Linear. These runs use separate weights.

## 2. Restore the release and check the models

Install a PyTorch build suitable for your hardware. The archived GPU environment used PyTorch 2.13.0+cu130. CUDA training and FORCE inference used mixed precision. Kansas inference used CPU float32, with float64 smoothing. Minor device-dependent differences are possible.

```bash
python -m pip install -r requirements.txt
base=https://github.com/YonganZhang/ST-KF-Well-Log-Reconstruction/releases/download/v1.1.0
mkdir -p downloads
(
  set -e
  cd downloads
  curl -fLSs --retry 3 -O "$base/SHA256SUMS"
  while read -r hash file; do curl -fLSs --retry 3 -O "$base/$file"; done < SHA256SUMS
  sha256sum -c SHA256SUMS
  for f in *.tar.gz; do tar -xzf "$f" -C ..; done
)
python third_continent_kansas/source_check.py
python third_continent_kansas/verify_source_lgb.py --packaged
sha256sum --quiet -c results/ot_models.sha256
python scripts/check_models.py --all
```

Use a fresh checkout. Extracting packages replaces files with the same names. Run `python scripts/check_models.py` without `--all` if only the ST-KF package is installed. It restores the five full configurations and checks finite outputs on synthetic, unanchored 1,024-sample inputs. With all packages installed, the script also strictly loads all 64 neural checkpoints.

| Asset | Extraction layout and purpose |
|---|---|
| `stkf_frozen_5seeds_checkpoints.tar.gz` | Five `runs/v6b_s0` through `v6b_s4` checkpoints and metadata, with `v6b_m14`, `v6b_m1h` and `v6b_m14nb` inference descriptors |
| `baselines_7models_5seeds_checkpoints.tar.gz` | 35 checkpoints and metadata for Transformer, SAITS, BiGRU, BiLSTM, U-Net, Autoformer and ST-KF-Autoformer |
| `nphi_pef_5seeds_checkpoints.tar.gz` | 20 cross-modal checkpoints for ST-KF and three neural baselines |
| `gate_controls.tar.gz` | Three v7C and one fixed-center control checkpoint for the gate analysis |
| `source_lgb_models.tar.gz` | Ten source-trained boosters and validation records in `third_continent_kansas/source_lgb/`, plus five run descriptors |
| `fig1_editable_sources.zip` | Fig. 1 PPTX, PDF and PNG |
| `SHA256SUMS` | SHA-256 digest of each of the six archives |

The checkpoints contain inference tensors only. Each neural run has a `best.ckpt` with a `state_dict` and a `meta.json` specifying architecture and seed. The loader resolves `meta_infer.json` to the underlying run and restores the inference settings. For example, `from rv2.runio import load_run_model` followed by `load_run_model("v6b_m14_s0")` restores the full model. Loading `v6b_s0` alone leaves inference enhancements off. Linear interpolation is deterministic and has no checkpoint. Historical component ablations are supplied as scores.

## 3. Optional replay from official data

Obtain the source datasets from their providers under the applicable terms. No original LAS or measurement CSV files are distributed here. Generated outputs go to `data/interim/`, `reports/`, `runs/` and the Kansas working directory. Use a separate checkout for replay, since Kansas scripts regenerate files in place.

### FORCE 2020

Put [FORCE 2020](https://doi.org/10.5281/zenodo.4351156) files `train.zip` (containing `train.csv`), `leaderboard_test_features.csv` and `hidden_test.csv` in `data/raw/force2020/`. Keep the shipped split for frozen evaluation. The normalization statistics are fitted on the 66 training wells. The flat-line QC tolerance uses dataset-level statistics before splitting.

```bash
export PYTHONPATH=src RV2_TARGETS=paper
python scripts/clean_force.py
mkdir -p reports/eval
python scripts/predict_force.py --device cuda
for run in runs/v6b*_s? runs/v3_*_s? runs/lgbm_s?; do
  python scripts/evaluate.py "$run" --out "part_$(basename "$run").csv"
done
python scripts/summarize_v7.py
python scripts/bench_matched.py
bash scripts/run_ot_frozen.sh 0
```

The full replay requires substantial disk space for per-depth predictions and a compatible CUDA device. Use a new `reports/eval/` directory for each replay so that old `part_*.csv` files cannot enter aggregation. Use `predict_force.py --figures-only` to prepare just the predictions needed for Figures 3 and 5. `bench_matched.py` times the seven models sequentially in one CUDA process. The matching archived timing is `results/latency_matched_7models.csv`. The two older cost tables are retained only for legacy table scripts.

### Taranaki

Place [Taranaki logs](https://doi.org/10.5281/zenodo.10987946) in `data/raw/taranaki/taranaki-basin-curated-well-logs/logs.csv`, alongside `coords.csv` for the map. After preparing FORCE and restoring the model assets, run:

```bash
python scripts/eval_taranaki_zeroshot.py --tag full --seeds 0,1,2,3,4 \
  --fam STKF=v6b_m14,STKF-base=v6b,Transformer=v3_transformer,SAITS=v3_saits,BiGRU=v3_bigru,LightGBM=lgbm
python scripts/taranaki_tests.py --tag full
```

### Kansas

The [KGS 2022 LAS collection](https://www.kgs.ku.edu/PRS/Scans/Log_Summary/2022.zip) and [well index](https://www.kgs.ku.edu/PRS/Ora_Archive/ks_las_files.zip) are fetched by the commands below. The provider updates the index. A changed digest requires a separate linkage check. The archived linkage and tables remain usable offline.

```bash
cd third_continent_kansas
bash fetch.sh
python prepare.py
python crosscheck.py
python mask_audit.py
WORKERS=2 python infer.py
python transfer_lgb.py
bash finalize.sh
cd ..
```

`verify.py --tables-only` checks the archived tables offline. The default `verify.py` additionally requires regenerated inputs and prediction arrays. `frozen.sha256` covers the published source code and split, while `models.sha256` covers the packaged main-model, baseline and LightGBM files. The original source-model provenance manifest refers to the pre-export split hash. Its public JSON counterpart omits a build identifier and retains the frozen roles. The optional source training and replay scripts are separate from frozen evaluation. They require FORCE inputs and locally generated reference predictions.

### Figure inputs

The figure entry points are `scripts/paper_fig2_data.py` through `scripts/paper_fig7_uncertainty.py`. Create `reports/eval/` and copy the archived `results/*.csv` there in an isolated figure workspace. Figure 2 additionally needs the two source datasets and Natural Earth 10m layers `ne_10m_land`, `ne_10m_coastline` and `ne_10m_admin_0_countries` in same-named directories under `data/naturalearth/` or `NATURALEARTH_DIR`. Figures 3 and 5 need the saved predictions. Figure 4 uses the summary CSV. Figures 6 and 7 need FORCE data and weights. Figure 7 recalculates calibration on CUDA and uses the gate controls. Font availability can affect layout.

## License

The [MIT license](LICENSE) applies to repository code. The data providers retain their respective dataset terms.
