#!/usr/bin/env python3
"""Step 4 - statistics about the trained speedup model.

Reads out/model.joblib, out/cv_predictions.csv, out/model_comparison.csv and
out/pairs_dataset.csv (all written by steps 1 and 3) and reports:

  1. model card          what was trained on what
  2. accuracy            both CV schemes, against "just predict the average"
  3. error by app/family where the model is good and where it is not
  4. error bands         "80% of predictions are within x F of the truth"
  5. DSM wins            how the model did on the pairs where DSM was faster
  6. worst predictions
  7. what it relies on   permutation importance of every input
  8. model comparison    top candidates from step 3

All scores are OUT-OF-FOLD (each prediction comes from a model that never
saw that baseline run / that application). Plots go to out/plots/model_*.png
and everything printed is also saved to out/model_report.md.
"""
from __future__ import annotations

import argparse
import io
import warnings
from contextlib import redirect_stdout
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from common import DEFAULT_OUT_DIR, TARGET, metric_group, model_frame, read_pairs
from modeling import CV_SCHEMES, feature_builders, scores

warnings.filterwarnings("ignore")
CVS = ["baseline", "app"]
LABEL = {"baseline": "new config (leave-one-baseline-out)",
         "app": "new kernel (leave-one-app-out)"}


def factor(log2_err: float) -> str:
    return f"x{2 ** abs(log2_err):.2f}"


def section(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def accuracy_table(y, cvp, comp) -> pd.DataFrame:
    ref = comp.set_index("model").loc["mean (no model)"]
    rows = []
    for cv in CVS:
        s = scores(y, cvp[f"pred_log2_{cv}_cv"].to_numpy())
        rows.append({
            "CV scheme": LABEL[cv],
            "MAE (log2)": s["MAE_log2"],
            "mean error factor": 2 ** s["MAE_log2"],
            "median error factor": s["typical_factor_error"],
            "R2 (log2)": s["R2_log2"],
            "Spearman rank": s["spearman_rank"],
            "direction acc": s["direction_acc"],
            "balanced direction acc": s["balanced_direction_acc"],
            "within 25%": s["within_25pct"],
            "within 2x": s["within_2x"],
            "MAE of guessing avg": ref[f"{cv}:MAE_log2"],
            "skill vs guessing": 1 - s["MAE_log2"] / ref[f"{cv}:MAE_log2"],
        })
    return pd.DataFrame(rows).set_index("CV scheme").T


def breakdown(cvp: pd.DataFrame, by: str) -> pd.DataFrame:
    rows = []
    for key, g in cvp.groupby(by):
        r = {by: key, "pairs": len(g),
             "actual median speedup": g["speedup"].median()}
        for cv in CVS:
            err = g[f"pred_log2_{cv}_cv"] - g[TARGET]
            r[f"{cv}: MAE"] = err.abs().mean()
            r[f"{cv}: bias"] = err.mean()
            r[f"{cv}: dir acc"] = ((g[f"pred_log2_{cv}_cv"] > 0) == (g[TARGET] > 0)).mean()
        rows.append(r)
    return pd.DataFrame(rows).sort_values("pairs", ascending=False)


def error_bands(cvp: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cv in CVS:
        a = (cvp[f"pred_log2_{cv}_cv"] - cvp[TARGET]).abs()
        rows.append({"CV scheme": LABEL[cv],
                     **{f"{int(q * 100)}% of predictions within":
                        f"x{2 ** a.quantile(q):.2f}" for q in (0.5, 0.8, 0.9, 0.95)}})
    return pd.DataFrame(rows).set_index("CV scheme").T


def importance(bundle, df, y, repeats: int, seed: int = 0) -> pd.DataFrame:
    """Permutation importance on the training data (in-sample): how much the
    MAE grows when one input is shuffled."""
    model = bundle["model"]
    inputs = bundle["design_used"] + bundle["metrics_used"]
    base = np.mean(np.abs(np.ravel(model.predict(df)) - y))
    rng = np.random.default_rng(seed)
    rows = []
    for c in inputs:
        incr = []
        for _ in range(repeats):
            X = df.copy()
            X[c] = rng.permutation(X[c].to_numpy())
            incr.append(np.mean(np.abs(np.ravel(model.predict(X)) - y)) - base)
        rho = df[c].rank().corr(pd.Series(y).rank()) if df[c].nunique() > 1 else np.nan
        rows.append({"input": c, "kind": "design" if c in bundle["design_used"] else
                     metric_group(c), "MAE increase": float(np.mean(incr)),
                     "std": float(np.std(incr)), "spearman with target": rho})
    return pd.DataFrame(rows).sort_values("MAE increase", ascending=False).reset_index(drop=True)


def plots(cvp, imp, comp, out_dir: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed - skipping plots")
        return
    pdir = out_dir / "plots"
    pdir.mkdir(parents=True, exist_ok=True)
    apps = sorted(cvp["app"].unique())
    colors = dict(zip(apps, ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#b279a2", "#72b7b2"]))

    # 1. predicted vs actual
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    lo = min(cvp[TARGET].min(), cvp[[f"pred_log2_{c}_cv" for c in CVS]].min().min()) - 0.3
    hi = max(cvp[TARGET].max(), cvp[[f"pred_log2_{c}_cv" for c in CVS]].max().max()) + 0.3
    for ax, cv in zip(axes, CVS):
        for a in apps:
            g = cvp[cvp.app == a]
            ax.scatter(g[TARGET], g[f"pred_log2_{cv}_cv"], s=26, alpha=0.85, color=colors[a],
                       label=a)
        xs = np.linspace(lo, hi, 10)
        ax.plot(xs, xs, "k-", lw=0.8)
        ax.fill_between(xs, xs - 1, xs + 1, color="grey", alpha=0.12, label="within 2x")
        ax.axhline(0, color="k", lw=0.5, ls=":")
        ax.axvline(0, color="k", lw=0.5, ls=":")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ticks = np.arange(np.floor(lo), np.ceil(hi) + 1)
        ax.set_xticks(ticks, [f"{2 ** t:g}x" for t in ticks], fontsize=8)
        ax.set_yticks(ticks, [f"{2 ** t:g}x" for t in ticks], fontsize=8)
        s = scores(cvp[TARGET].to_numpy(), cvp[f"pred_log2_{cv}_cv"].to_numpy())
        ax.set_title(f"{LABEL[cv]}\nMAE {s['MAE_log2']:.2f} log2 (x{2 ** s['MAE_log2']:.2f}), "
                     f"R2 {s['R2_log2']:.2f}", fontsize=10)
        ax.set_xlabel("actual speedup (DSM vs baseline)")
        ax.set_ylabel("predicted speedup")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Out-of-fold predictions (top-right quadrant = DSM faster, correctly predicted)")
    fig.tight_layout()
    fig.savefig(pdir / "model_pred_vs_actual.png", dpi=150)
    plt.close(fig)

    # 2. residuals per app
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, cv in zip(axes, CVS):
        data = [(cvp.loc[cvp.app == a, f"pred_log2_{cv}_cv"] - cvp.loc[cvp.app == a, TARGET])
                for a in apps]
        try:
            ax.boxplot(data, tick_labels=apps, showfliers=True)
        except TypeError:  # matplotlib < 3.9
            ax.boxplot(data, labels=apps, showfliers=True)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title(LABEL[cv], fontsize=10)
        ax.set_ylabel("predicted - actual (log2; +1 = 2x too optimistic)")
    fig.tight_layout()
    fig.savefig(pdir / "model_residuals_by_app.png", dpi=150)
    plt.close(fig)

    # 3. importance
    top = imp.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 0.35 * len(top) + 1.5))
    ax.barh(range(len(top)), top["MAE increase"], xerr=top["std"],
            color=["#e45756" if k == "design" else "#4c78a8" for k in top["kind"]])
    ax.set_yticks(range(len(top)), [m if len(m) < 70 else m[:67] + "..." for m in top["input"]],
                  fontsize=7)
    ax.set_xlabel("MAE increase when shuffled (log2)   red = DSM design input")
    ax.set_title("What the model relies on (permutation importance, training data)")
    fig.tight_layout()
    fig.savefig(pdir / "model_feature_importance.png", dpi=150)
    plt.close(fig)

    # 4. comparison
    c = comp.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 0.4 * len(c) + 1.5))
    yy = np.arange(len(c))
    ax.barh(yy - 0.2, c["baseline:MAE_log2"], 0.4, label=LABEL["baseline"], color="#4c78a8")
    ax.barh(yy + 0.2, c["app:MAE_log2"], 0.4, label=LABEL["app"], color="#f58518")
    ax.set_yticks(yy, c["model"], fontsize=7)
    ax.set_xlabel("MAE (log2 speedup) - lower is better")
    ax.legend(fontsize=8)
    ax.set_title("Model comparison (step 3)")
    fig.tight_layout()
    fig.savefig(pdir / "model_comparison.png", dpi=150)
    plt.close(fig)
    print(f"\nplots -> {pdir}/model_*.png")


def report(bundle, df, cvp, comp, repeats) -> pd.DataFrame:
    y = df[TARGET].to_numpy(float)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 80)

    section("1. MODEL CARD")
    print(f"model            : {bundle['name']}")
    print(f"selected by      : {bundle['select_by']}")
    print(f"trained on       : {bundle['n_train']} pairs, {df['base_tag'].nunique()} baseline runs,"
          f" apps = {', '.join(bundle['apps'])}")
    print(f"DSM families     : {len(bundle['families'])}")
    for f in bundle["families"]:
        print(f"                   - {f}")
    print(f"inputs           : {len(bundle['design_used'])} design + "
          f"{len(bundle['metrics_used'])} baseline metrics")
    lo, hi = bundle["target_range"]
    print(f"speedup range    : {2 ** lo:.3f}x .. {2 ** hi:.3f}x seen in training "
          f"(predictions are clipped to it)")

    section("2. ACCURACY (out-of-fold)")
    print("error factor x1.50 = prediction is 1.5x too high or too low")
    print(accuracy_table(y, cvp, comp).round(3).to_string())

    section("3. ERROR BY APPLICATION AND BY DSM FAMILY")
    print("bias > 0 = model too optimistic about DSM, < 0 = too pessimistic")
    print(breakdown(cvp, "app").round(3).to_string(index=False))
    print()
    print(breakdown(cvp, "family").round(3).to_string(index=False))

    section("4. ERROR BANDS (use these as prediction intervals)")
    print(error_bands(cvp).to_string())

    section("5. PAIRS WHERE DSM WAS ACTUALLY FASTER")
    wins = cvp[cvp["speedup"] > 1].copy()
    if wins.empty:
        print("none")
    else:
        for cv in CVS:
            wins[f"pred ({cv} cv)"] = wins[f"pred_speedup_{cv}_cv"]
        print(wins[["family", "config", "cluster_size", "speedup", "pred (baseline cv)",
                    "pred (app cv)"]].round(3).to_string(index=False))
        caught = (wins["pred_log2_baseline_cv"] > 0).mean()
        print(f"\nnew-config CV flags {caught:.0%} of the real DSM wins as wins")

    section("6. WORST 10 PREDICTIONS (new-config CV)")
    w = cvp.assign(err=(cvp["pred_log2_baseline_cv"] - cvp[TARGET]).abs())
    w = w.sort_values("err", ascending=False).head(10)
    w["off by"] = w["err"].map(lambda e: f"x{2 ** e:.2f}")
    print(w[["pair_id", "family", "config", "cluster_size", "speedup",
             "pred_speedup_baseline_cv", "off by"]].round(3).to_string(index=False))

    section("7. WHAT THE MODEL RELIES ON (permutation importance, in-sample)")
    imp = importance(bundle, df, y, repeats)
    print(imp.head(25).round(4).to_string(index=False))

    section("8. MODEL COMPARISON (from step 3, sorted by the selection score)")
    cols = ["rank", "model", "baseline:MAE_log2", "baseline:R2_log2", "app:MAE_log2",
            "app:R2_log2"] + [c for c in ("passes_guard", "combined") if c in comp.columns]
    print(comp[cols].head(12).round(3).to_string(index=False))

    section("HOW TO READ THIS")
    print("- 'new config' = the model has seen this kernel at other sizes/configs; that is the")
    print("  regime the numbers above say it is useful for.")
    print("- 'new kernel' = the kernel's application was never in training. With only "
          f"{len(bundle['apps'])} apps")
    print("  this score is noisy; skill <= 0 means it is no better than guessing the average.")
    print("  Adding more applications with DSM twins is what improves this number.")
    return imp


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--repeats", type=int, default=10, help="permutation repeats per input")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    path = args.out_dir / "model.joblib"
    if not path.exists():
        raise SystemExit(f"{path} not found - run 03_train_model.py first")
    bundle = joblib.load(path)
    df = model_frame(read_pairs(args.out_dir), bundle["include_cluster1"])
    cvp = pd.read_csv(args.out_dir / "cv_predictions.csv")
    comp = pd.read_csv(args.out_dir / "model_comparison.csv")
    if len(cvp) != len(df):
        raise SystemExit("cv_predictions.csv does not match pairs_dataset.csv - rerun step 3")

    buf = io.StringIO()
    with redirect_stdout(buf):
        imp = report(bundle, df, cvp, comp, args.repeats)
    text = buf.getvalue()
    print(text)
    (args.out_dir / "model_report.md").write_text("```\n" + text + "\n```\n")
    imp.to_csv(args.out_dir / "model_feature_importance.csv", index=False)
    if not args.no_plots:
        plots(cvp, imp, comp, args.out_dir)
    print(f"wrote {args.out_dir / 'model_report.md'}")
    print(f"wrote {args.out_dir / 'model_feature_importance.csv'}")


if __name__ == "__main__":
    main()
