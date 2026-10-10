#!/usr/bin/env python3
"""Step 3 - train a model that predicts the DSM speedup of a kernel.

Prediction target : log2(baseline time / DSM time) for a baseline kernel
                    plus a planned DSM design (cluster size, remote
                    read / write / atomic, centralized, generic large block).
Model inputs      : the BASELINE kernel's ncu metrics + that design.

Every candidate model is scored with two group-wise cross-validations,
so no test row ever shares a baseline run with its training rows:

  leave-one-BASELINE-out  hold out every pair built on one baseline run.
                          "Known kernel, new size / configuration."
  leave-one-APP-out       hold out a whole application.
                          "Brand-new kernel." The real goal, but with only
                          4-5 apps it is a very noisy, pessimistic estimate.

Selection (--select-by):
  guarded   (default) best leave-one-baseline-out MAE among models whose
            leave-one-app-out MAE is at most 10% worse than just guessing
            the average - accurate on new configurations, and does not
            blow up on a kernel unlike the training data
  combined  mean of the two MAEs, each divided by the MAE of guessing
  baseline  best leave-one-baseline-out MAE
  app       best leave-one-app-out MAE

After the zoo, an ensemble of the 3 best distinct model families is
also scored. The winner is refit on all usable pairs and saved.

Outputs (in --out-dir):
  model_comparison.csv   every candidate, both CV schemes, all scores
  cv_predictions.csv     out-of-fold predictions of the chosen model
  model.joblib           chosen model + metadata (used by 04 and 05)
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone

from common import DEFAULT_OUT_DIR, DESIGN_COLS, TARGET, model_frame, read_pairs, save_json
from modeling import (CV_SCHEMES, AverageEnsemble, cv_predict, feature_builders, fit_model,
                      model_family, model_zoo, scores)

warnings.filterwarnings("ignore")
GROUP_COL = {"baseline": "base_tag", "app": "app"}
SHOW = ["MAE_log2", "R2_log2", "typical_factor_error", "spearman_rank",
        "balanced_direction_acc", "within_2x"]


def evaluate(name, model, df, y, n_jobs):
    t = time.time()
    row, preds = {"model": name, "family": model_family(name)}, {}
    for cv, gcol in GROUP_COL.items():
        p = cv_predict(model, df, y, df[gcol].to_numpy(), n_jobs=n_jobs)
        preds[cv] = p
        for k, v in scores(y, p).items():
            row[f"{cv}:{k}"] = v
    row["seconds"] = round(time.time() - t, 1)
    return row, preds


def add_selection_score(table: pd.DataFrame, guard: float = 1.10) -> pd.DataFrame:
    ref = table.set_index("model").loc["mean (no model)"]
    table["skill_baseline"] = 1 - table["baseline:MAE_log2"] / ref["baseline:MAE_log2"]
    table["skill_app"] = 1 - table["app:MAE_log2"] / ref["app:MAE_log2"]
    table["combined"] = 0.5 * (table["baseline:MAE_log2"] / ref["baseline:MAE_log2"]
                               + table["app:MAE_log2"] / ref["app:MAE_log2"])
    ok = table["app:MAE_log2"] <= guard * ref["app:MAE_log2"]
    table["passes_guard"] = ok
    table["guarded"] = table["baseline:MAE_log2"] + np.where(ok, 0.0, 100.0)
    return table


def sort_key(select_by: str) -> str:
    return {"guarded": "guarded", "combined": "combined", "baseline": "baseline:MAE_log2",
            "app": "app:MAE_log2"}[select_by]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--select-by", choices=["guarded", "combined", "baseline", "app"],
                    default="guarded")
    ap.add_argument("--guard", type=float, default=1.10,
                    help="'guarded': max leave-one-app-out MAE relative to guessing (default 1.10)")
    ap.add_argument("--include-cluster1", action="store_true",
                    help="also train on pairs whose DSM run had cluster size 1")
    ap.add_argument("--quick", action="store_true", help="small model zoo (about 1 minute)")
    ap.add_argument("--only", default="", help="only models whose name contains this text")
    ap.add_argument("--jobs", type=int, default=-1, help="parallel CV folds (-1 = all cores)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df = model_frame(read_pairs(args.out_dir), args.include_cluster1)
    y = df[TARGET].to_numpy(float)
    print(f"Training data: {len(df)} pairs, {df['base_tag'].nunique()} baseline runs, "
          f"{df['app'].nunique()} apps ({', '.join(sorted(df['app'].unique()))})")
    print(f"Target log2(speedup): min {y.min():.2f}  median {np.median(y):.2f}  max {y.max():.2f}"
          f"   ({(y > 0).sum()} pairs where DSM was faster)\n")

    zoo = model_zoo(seed=args.seed, quick=args.quick)
    if args.only:
        keep = {"mean (no model)"} | {n for n in zoo if args.only.lower() in n.lower()}
        zoo = {n: m for n, m in zoo.items() if n in keep}

    rows, all_preds = [], {}
    print(f"Scoring {len(zoo)} candidate models "
          f"(MAE in log2 units; 1.0 = off by 2x, 0.32 = off by 1.25x)")
    print(f"  {'model':<34} {'new config MAE':>14} {'new app MAE':>12} {'secs':>6}")
    for name, model in zoo.items():
        row, preds = evaluate(name, model, df, y, args.jobs)
        rows.append(row)
        all_preds[name] = (model, preds)
        print(f"  {name:<34} {row['baseline:MAE_log2']:>14.3f} {row['app:MAE_log2']:>12.3f} "
              f"{row['seconds']:>6.1f}", flush=True)

    table = add_selection_score(pd.DataFrame(rows), args.guard)
    key = sort_key(args.select_by)

    # Ensemble of the best model of each of the top 3 families
    ranked = table[~table.model.isin(["mean (no model)", "ridge | design only"])].sort_values(key)
    picks = ranked.drop_duplicates("family").head(3)["model"].tolist()
    if len(picks) >= 2:
        ens_name = "ensemble | " + " + ".join(model_family(p) for p in picks)
        ens = AverageEnsemble([all_preds[p][0] for p in picks])
        row, preds = evaluate(ens_name, ens, df, y, args.jobs)
        row["members"] = " ; ".join(picks)
        all_preds[ens_name] = (ens, preds)
        table = add_selection_score(pd.concat([table, pd.DataFrame([row])], ignore_index=True),
                                    args.guard)
        print(f"  {ens_name:<34} {row['baseline:MAE_log2']:>14.3f} {row['app:MAE_log2']:>12.3f} "
              f"{row['seconds']:>6.1f}")

    table = table.sort_values(key).reset_index(drop=True)
    table.insert(0, "rank", np.arange(1, len(table) + 1))
    table.to_csv(args.out_dir / "model_comparison.csv", index=False)

    best = table.iloc[0]["model"]
    model, preds = all_preds[best]
    print(f"\nBest by '{args.select_by}': {best}")

    # Out-of-fold predictions of the chosen model
    cvp = df[["pair_id", "family", "app", "config", "cluster_size", "base_tag", "dsm_tag",
              "speedup", TARGET]].copy()
    for cv in GROUP_COL:
        cvp[f"pred_log2_{cv}_cv"] = preds[cv]
        cvp[f"pred_speedup_{cv}_cv"] = 2.0 ** preds[cv]
    cvp.to_csv(args.out_dir / "cv_predictions.csv", index=False)

    # Refit on everything and save
    final = fit_model(clone(model), df, y)
    fb = feature_builders(final)
    used_metrics = sorted({m for b in fb for m in b.metrics_})
    used_design = sorted({c for b in fb for c in b.design_cols_})
    ranges = {c: (float(pd.to_numeric(df[c], errors="coerce").min()),
                  float(pd.to_numeric(df[c], errors="coerce").max()))
              for c in used_metrics + used_design}
    bundle = {
        "model": final, "name": best, "select_by": args.select_by,
        "include_cluster1": args.include_cluster1,
        "n_train": len(df), "apps": sorted(df["app"].unique()),
        "families": sorted(df["family"].unique()),
        "metrics_used": used_metrics, "design_used": used_design, "train_ranges": ranges,
        "target_range": (float(y.min()), float(y.max())),
        "cv_scores": {cv: scores(y, preds[cv]) for cv in GROUP_COL},
        "cv_residuals": {cv: (preds[cv] - y).tolist() for cv in GROUP_COL},
        "cv_descriptions": CV_SCHEMES,
        "versions": {"python": sys.version.split()[0], "sklearn": sklearn.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__},
    }
    joblib.dump(bundle, args.out_dir / "model.joblib")
    save_json(args.out_dir / "model_info.json",
              {k: v for k, v in bundle.items() if k not in ("model", "cv_residuals")})

    # Summary
    pd.set_option("display.width", 200)
    cols = ["rank", "model"] + [f"{cv}:{m}" for cv in GROUP_COL for m in ("MAE_log2", "R2_log2")]
    cols += ["passes_guard", "combined"]
    print("\nTop 10 candidates:")
    print(table[cols].head(10).round(3).to_string(index=False))
    for cv in GROUP_COL:
        s = bundle["cv_scores"][cv]
        print(f"\n{best}  -  {CV_SCHEMES[cv]}")
        print("  " + "  ".join(f"{k}={s[k]:.3f}" for k in SHOW))
    print(f"\nFinal model uses {len(used_design)} design inputs and {len(used_metrics)} "
          f"baseline metrics.")
    print(f"wrote {args.out_dir / 'model_comparison.csv'}")
    print(f"wrote {args.out_dir / 'cv_predictions.csv'}")
    print(f"wrote {args.out_dir / 'model.joblib'}  (+ model_info.json)")
    print("\nNext: python 04_model_stats.py")


if __name__ == "__main__":
    main()
