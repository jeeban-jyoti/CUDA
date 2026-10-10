# DSM speedup model

Predicts how much faster (or slower) a normal CUDA kernel gets when you write a
thread-block-cluster / distributed-shared-memory (DSM) version of it, from the
**baseline kernel's ncu metrics** plus the **DSM design you plan**.

It uses the sweep in `../NCU_all_sweep` (run_summary.csv + `<app>/metrics_by_launch.csv`).

## Files

| script | does | writes to `out/` |
|---|---|---|
| `01_build_pairs.py` | matches every baseline run with its DSM twin run (same problem config), speedup = baseline time / DSM time | `pairs_dataset.csv`, `pairs_summary.csv` |
| `02_correlate.py` | correlates every baseline metric with log2(speedup) in three ways, FDR-corrected, de-duplicated | `correlations_all.csv`, `top_metrics.csv`, `plots/top_metrics_*.png` |
| `03_train_model.py` | scores ~40 models (ridge, kNN, SVR, Gaussian process, PLS, MLP, extra trees, random forest, XGBoost, ensemble) with group-wise CV, saves the best | `model_comparison.csv`, `cv_predictions.csv`, `model.joblib`, `model_info.json` |
| `04_model_stats.py` | prints accuracy, error by app/family, error bands, wins, worst cases, feature importance | `model_report.md`, `model_feature_importance.csv`, `plots/model_*.png` |
| `05_predict.py` | predicts the DSM speedup of a new kernel from its ncu raw CSV | (prints) |
| `common.py`, `modeling.py` | shared code | |

## Setup (once)

```bash
cd ~/"Desktop/Study/BTP Cuda/Application Codes/dsm_speedup_model"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# optional extra model: pip install xgboost   (macOS: brew install libomp first)
```

## Run

```bash
python 01_build_pairs.py        # ~15 s
python 02_correlate.py          # ~15 s
python 03_train_model.py        # ~5-8 min  (python 03_train_model.py --quick  for ~1 min)
python 04_model_stats.py        # ~1 min
```

Predict for a new kernel:

```bash
# on the GPU server
ncu --set full --export mykernel ./my_app <args>
ncu --import mykernel.ncu-rep --csv --page raw --print-units base > mykernel_raw.csv
# copy mykernel_raw.csv here, then
python 05_predict.py --raw-csv mykernel_raw.csv --kernel my_kernel_name \
    --cluster-size 2 4 8 --remote read
```

`--remote read|write|atomic` (any combination), `--centralized`, `--generic`
describe the DSM version you are planning. `--print-units base` matters: the
model was trained on base units.

## Useful options

- `01_build_pairs.py --sweep-dir PATH` if the sweep folder is somewhere else.
- `02_correlate.py --redundancy 0.9 --top 60` changes de-duplication / list length.
- `03_train_model.py --select-by guarded|combined|baseline|app` changes how the
  winner is picked (see the docstring); `--only svr` scores only matching models.
- `--include-cluster1` (02, 03) also uses DSM runs with cluster size 1.

## How to read the results

Two cross-validations are reported, and the difference matters:

- **new config (leave-one-baseline-out)**: the kernel was seen at other
  sizes/configs. This is what the model is good at.
- **new kernel (leave-one-app-out)**: the whole application was held out.
  With only 4 real applications no model beats guessing the average here.
  More applications with DSM twins are what fixes this, not a fancier model.

`log2` errors: 1.0 = off by 2x, 0.58 = off by 1.5x, 0.32 = off by 1.25x.

## Adding more data (the biggest lever)

1. Add the new app to the sweep and profile both versions.
2. Add the app name to `APPS` in `common.py`.
3. Add an entry to `PAIR_SPECS` in `01_build_pairs.py` (baseline variant+kernel,
   DSM variant+kernel, the config params that must match, how to get the
   cluster size, and which remote accesses the DSM version does).
4. Rerun steps 1-4.

Pairs are skipped automatically when either run is not `OK` in run_summary.csv
(WRONG / FAIL / TIMEOUT) or when the configs are known to mismatch.
