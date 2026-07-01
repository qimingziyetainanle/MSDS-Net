# -*- coding: utf-8 -*-
"""
Five-run ablation study for MSDS-Net with rho = 0.50.

Required files in the same directory:
    msds_net_930_full_ablation_v27.py
    930T.csv
    930V.csv

Run:
    python msds_net_930_ablation_five_runs_rho050.py

Protocol:
1) final data split remains 70% training / 30% test;
2) rho is fixed to 0.50, selected by the internal 55%/15% validation;
3) six variants are evaluated with the same five random seeds;
4) the injected test events are fixed across all variants and seeds;
5) each completed run is saved immediately and can be resumed;
6) existing five-run FULL results can be reused to avoid retraining FULL.

Outputs:
    msds_ablation_five_runs_rho050/
"""

import gc
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

import msds_net_930_full_ablation_v27 as base


# ============================================================
# User settings
# ============================================================
SEEDS = [42, 2024, 2025, 2026, 2027]
RHO = 0.50

VARIANTS = [
    "FULL",
    "w/o Subspace",
    "w/o Separation",
    "w/o MQ-RGA",
    "w/o Gate",
    "w/o EdgeBias",
]

OUTPUT_DIR = Path("msds_ablation_five_runs_rho050")

# Reuse the five FULL runs that have already been completed.
# Set to False if you want this script to retrain FULL as well.
REUSE_EXISTING_FULL_RUNS = True

# The previous five-run FULL script saves here by default.
FULL_RESULTS_CANDIDATES = [
    Path("msds_full_five_runs_rho050/full_five_runs_all_results.csv"),
    Path("msds_full_five_runs_rho050_fixed/full_five_runs_all_results.csv"),
]

# Set True only for a quick code check. It runs seed 42 only.
QUICK_CHECK = False


VARIANT_DISPLAY = {
    "FULL": "Full model",
    "w/o Subspace": "w/o Subspace",
    "w/o Separation": "w/o Separation",
    "w/o MQ-RGA": "w/o MC-RGA",
    "w/o Gate": "w/o Gate",
    "w/o EdgeBias": "w/o EdgeBias",
}


# ============================================================
# Helpers
# ============================================================
def sample_std(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    if len(values) <= 1:
        return 0.0
    return float(np.std(values, ddof=1))


def mean_std_text(values: np.ndarray) -> str:
    values = np.asarray(values, dtype=float)
    return f"{np.mean(values):.4f} ± {sample_std(values):.4f}"


def cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def find_existing_full_results() -> Optional[Path]:
    for path in FULL_RESULTS_CANDIDATES:
        if path.exists():
            return path
    return None


def load_existing_full_rows(path: Path, seeds: List[int]) -> List[Dict[str, float]]:
    df = pd.read_csv(path)
    required = {
        "Seed", "FAR", "AdjPrecision", "AdjRecall", "AdjF1",
        "Precision", "Recall", "F1", "AUC", "Threshold",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            f"Existing FULL result file is missing columns: {sorted(missing)}"
        )

    df = df[df["Seed"].astype(int).isin([int(s) for s in seeds])].copy()
    rows: List[Dict[str, float]] = []
    for _, r in df.iterrows():
        rows.append({
            "Variant": "FULL",
            "VariantDisplay": VARIANT_DISPLAY["FULL"],
            "Seed": int(r["Seed"]),
            "Rho": float(RHO),
            "FAR": float(r["FAR"]),
            "AdjPrecision": float(r["AdjPrecision"]),
            "AdjRecall": float(r["AdjRecall"]),
            "AdjF1": float(r["AdjF1"]),
            "Precision": float(r["Precision"]),
            "Recall": float(r["Recall"]),
            "F1": float(r["F1"]),
            "AUC": float(r["AUC"]),
            "Threshold": float(r["Threshold"]),
            "EvalPoints": int(r.get("EvalPoints", 0)),
            "Source": "reused_full_five_runs",
        })
    return rows


def run_one(
    variant: str,
    seed: int,
    cfg: base.Config,
    device: torch.device,
    scaled_df: pd.DataFrame,
    injected_scaled_df: pd.DataFrame,
    subspace_cols: Dict[str, List[str]],
    feature_cols: List[str],
    train_end: int,
    n: int,
    labels: np.ndarray,
    events_df: pd.DataFrame,
    eval_mask: np.ndarray,
) -> Dict[str, float]:
    # Explicitly enforce the final paper setting.
    cfg.seed = int(seed)
    cfg.train_ratio = 0.70
    cfg.a_residual_mix = float(RHO)

    # SubspaceBranch.forward reads module-level base.CFG.
    base.CFG.seed = int(seed)
    base.CFG.train_ratio = 0.70
    base.CFG.a_residual_mix = float(RHO)

    base.set_seed(seed)

    model, variant_subspace_cols = base.make_model_for_variant(
        variant,
        subspace_cols,
        feature_cols,
        cfg,
        device,
    )

    train_arrays = base.build_subspace_arrays(
        scaled_df,
        variant_subspace_cols,
    )
    eval_arrays = base.build_subspace_arrays(
        injected_scaled_df,
        variant_subspace_cols,
    )

    train_loader, eval_loader, train_eval_loader = base.build_loaders_for_arrays(
        train_arrays,
        eval_arrays,
        train_end,
        cfg,
        device,
    )

    epochs = cfg.epochs if variant == "FULL" else cfg.ablation_epochs
    base.train_model(
        model,
        train_loader,
        cfg,
        device,
        epochs=epochs,
        title=f"{variant} | rho={RHO:.2f} | seed={seed}",
    )

    train_result = base.aggregate_scores(
        model,
        train_eval_loader,
        n_points=n,
        cfg=cfg,
        device=device,
        collect_components=False,
    )
    threshold = base.choose_threshold(
        train_result["score"][:train_end],
        cfg.threshold_quantile,
    )

    eval_result = base.aggregate_scores(
        model,
        eval_loader,
        n_points=n,
        cfg=cfg,
        device=device,
        collect_components=False,
    )

    metrics = base.compute_event_adjusted_metrics(
        labels,
        eval_result["score"],
        threshold,
        events_df,
        eval_mask,
    )

    row = {
        "Variant": variant,
        "VariantDisplay": VARIANT_DISPLAY[variant],
        "Seed": int(seed),
        "Rho": float(RHO),
        "FAR": float(metrics["FAR"]),
        "AdjPrecision": float(metrics["AdjPrecision"]),
        "AdjRecall": float(metrics["AdjRecall"]),
        "AdjF1": float(metrics["AdjF1"]),
        "Precision": float(metrics["Precision"]),
        "Recall": float(metrics["Recall"]),
        "F1": float(metrics["F1"]),
        "AUC": float(metrics["AUC"]),
        "Threshold": float(threshold),
        "EvalPoints": int(np.sum(eval_mask)),
        "Source": "trained_in_ablation_script",
    }

    print(
        f"\n[{variant}, seed={seed}] "
        f"FAR={row['FAR']:.4f} | "
        f"AdjPrecision={row['AdjPrecision']:.4f} | "
        f"AdjRecall={row['AdjRecall']:.4f} | "
        f"AdjF1={row['AdjF1']:.4f}",
        flush=True,
    )

    del model, train_loader, eval_loader, train_eval_loader
    del train_result, eval_result, train_arrays, eval_arrays
    cleanup_cuda()

    return row


def build_summary(all_results: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows = []
    paper_rows = []
    metrics = ["FAR", "AdjPrecision", "AdjRecall", "AdjF1"]

    for variant in VARIANTS:
        sub = all_results[all_results["Variant"] == variant].copy()
        if sub.empty:
            continue

        summary_item = {
            "Variant": variant,
            "VariantDisplay": VARIANT_DISPLAY[variant],
            "Runs": int(len(sub)),
            "Rho": float(RHO),
        }
        paper_item = {
            "Variant": VARIANT_DISPLAY[variant],
            "Runs": int(len(sub)),
        }

        for metric in metrics:
            values = sub[metric].to_numpy(dtype=float)
            summary_item[f"{metric}_Mean"] = float(np.mean(values))
            summary_item[f"{metric}_Std"] = sample_std(values)
            summary_item[f"{metric}_Min"] = float(np.min(values))
            summary_item[f"{metric}_Max"] = float(np.max(values))
            summary_item[f"{metric}_MeanStd"] = mean_std_text(values)

            # Mean-only table keeps the same layout as the user's current Table 5.
            paper_item[metric] = float(np.mean(values))
            paper_item[f"{metric}_MeanStd"] = mean_std_text(values)

        summary_rows.append(summary_item)
        paper_rows.append(paper_item)

    return pd.DataFrame(summary_rows), pd.DataFrame(paper_rows)


def format_tex_value(
    value: str,
    bold: bool,
) -> str:
    text = str(value).replace(" ± ", r"\pm")
    if bold:
        return "$\\mathbf{" + text + "}$"
    return "$" + text + "$"


def save_latex_tables(paper_df: pd.DataFrame, out_dir: Path) -> None:
    if paper_df.empty:
        return

    # Best values based on the mean: FAR is minimized; the other metrics are maximized.
    best_far = float(paper_df["FAR"].min())
    best_adjp = float(paper_df["AdjPrecision"].max())
    best_adjr = float(paper_df["AdjRecall"].max())
    best_adjf1 = float(paper_df["AdjF1"].max())

    mean_only_lines = []
    mean_std_lines = []

    for _, r in paper_df.iterrows():
        far_mean = float(r["FAR"])
        adjp_mean = float(r["AdjPrecision"])
        adjr_mean = float(r["AdjRecall"])
        adjf1_mean = float(r["AdjF1"])

        far_plain = f"{far_mean:.4f}"
        adjp_plain = f"{adjp_mean:.4f}"
        adjr_plain = f"{adjr_mean:.4f}"
        adjf1_plain = f"{adjf1_mean:.4f}"

        mean_only_lines.append(
            str(r["Variant"])
            + " & " + format_tex_value(far_plain, np.isclose(far_mean, best_far))
            + " & " + format_tex_value(adjp_plain, np.isclose(adjp_mean, best_adjp))
            + " & " + format_tex_value(adjr_plain, np.isclose(adjr_mean, best_adjr))
            + " & " + format_tex_value(adjf1_plain, np.isclose(adjf1_mean, best_adjf1))
            + r" \\"
        )

        mean_std_lines.append(
            str(r["Variant"])
            + " & " + format_tex_value(r["FAR_MeanStd"], np.isclose(far_mean, best_far))
            + " & " + format_tex_value(r["AdjPrecision_MeanStd"], np.isclose(adjp_mean, best_adjp))
            + " & " + format_tex_value(r["AdjRecall_MeanStd"], np.isclose(adjr_mean, best_adjr))
            + " & " + format_tex_value(r["AdjF1_MeanStd"], np.isclose(adjf1_mean, best_adjf1))
            + r" \\"
        )

    (out_dir / "ablation_table5_mean_only_rows.tex").write_text(
        "\n".join(mean_only_lines),
        encoding="utf-8",
    )
    (out_dir / "ablation_table5_mean_std_rows.tex").write_text(
        "\n".join(mean_std_lines),
        encoding="utf-8",
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    seeds = [42] if QUICK_CHECK else list(SEEDS)

    cfg = base.CFG
    cfg.train_ratio = 0.70
    cfg.a_residual_mix = float(RHO)
    cfg.run_ablation = False
    cfg.show_figures = False
    cfg.save_figures = False
    cfg.output_dir = str(OUTPUT_DIR)

    # Explicitly synchronize the module-level configuration.
    base.CFG.train_ratio = 0.70
    base.CFG.a_residual_mix = float(RHO)

    print("=" * 72)
    print("MSDS-Net five-run ablation study")
    print(f"rho = {RHO:.2f}")
    print(f"seeds = {seeds}")
    print("final split = 70% training / 30% test")
    print(f"reuse existing FULL runs = {REUSE_EXISTING_FULL_RUNS}")
    print("=" * 72)

    base.set_seed(42)
    device = base.get_training_device(cfg)

    # Fixed final 70%/30% data split.
    raw_df = base.load_raw_inputs(cfg)
    n = len(raw_df)
    train_end = int(n * cfg.train_ratio)

    print(
        f"Loaded {n} samples. "
        f"Training segment: [0, {train_end}); "
        f"test segment: [{train_end}, {n})."
    )

    feature_df, subspace_cols, feature_cols = base.add_engineered_features(raw_df)
    scaled_df, scaler = base.scale_features(
        feature_df,
        feature_cols,
        train_end,
        scaler=None,
    )

    # Fix the injected test events for every variant and seed.
    base.set_seed(42)
    injected_raw, labels, events_df = base.inject_synthetic_anomalies(
        raw_df,
        train_end,
        cfg,
    )
    injected_feature_df, _, _ = base.add_engineered_features(injected_raw)
    injected_scaled_df, _ = base.scale_features(
        injected_feature_df,
        feature_cols,
        train_end,
        scaler=scaler,
    )
    eval_mask = base.build_controlled_eval_mask(
        labels,
        events_df,
        n,
        cfg,
    )

    events_df.to_csv(
        OUTPUT_DIR / "injected_events.csv",
        index=False,
        encoding="utf-8-sig",
    )

    results_path = OUTPUT_DIR / "ablation_five_runs_all_results.csv"
    if results_path.exists():
        existing = pd.read_csv(results_path)
        rows = existing.to_dict("records")
        completed = {
            (str(v), int(s))
            for v, s in zip(existing["Variant"], existing["Seed"])
        }
        print(f"Resume mode: {len(completed)} runs already completed.")
    else:
        rows = []
        completed = set()

    # Reuse the already-completed FULL five-run results when available.
    if REUSE_EXISTING_FULL_RUNS:
        full_path = find_existing_full_results()
        if full_path is not None:
            print(f"Reuse FULL results from: {full_path}")
            full_rows = load_existing_full_rows(full_path, seeds)
            for row in full_rows:
                key = ("FULL", int(row["Seed"]))
                if key not in completed:
                    rows.append(row)
                    completed.add(key)
            pd.DataFrame(rows).to_csv(
                results_path,
                index=False,
                encoding="utf-8-sig",
            )
        else:
            print(
                "Existing FULL result file was not found. "
                "FULL will be trained in this script."
            )

    for variant in VARIANTS:
        for seed in seeds:
            key = (variant, int(seed))
            if key in completed:
                print(f"Skip completed run: {variant}, seed={seed}")
                continue

            row = run_one(
                variant=variant,
                seed=seed,
                cfg=cfg,
                device=device,
                scaled_df=scaled_df,
                injected_scaled_df=injected_scaled_df,
                subspace_cols=subspace_cols,
                feature_cols=feature_cols,
                train_end=train_end,
                n=n,
                labels=labels,
                events_df=events_df,
                eval_mask=eval_mask,
            )
            rows.append(row)
            completed.add(key)

            # Save immediately after every completed run.
            pd.DataFrame(rows).drop_duplicates(
                subset=["Variant", "Seed"],
                keep="last",
            ).to_csv(
                results_path,
                index=False,
                encoding="utf-8-sig",
            )

    all_results = pd.DataFrame(rows).drop_duplicates(
        subset=["Variant", "Seed"],
        keep="last",
    )

    variant_order = {v: i for i, v in enumerate(VARIANTS)}
    all_results["_variant_order"] = all_results["Variant"].map(variant_order)
    all_results = all_results.sort_values(
        ["_variant_order", "Seed"]
    ).drop(columns=["_variant_order"]).reset_index(drop=True)
    all_results.to_csv(
        results_path,
        index=False,
        encoding="utf-8-sig",
    )

    summary_df, paper_df = build_summary(all_results)

    summary_df.to_csv(
        OUTPUT_DIR / "ablation_five_runs_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Direct replacement table using means only, matching the current paper layout.
    paper_df[[
        "Variant", "FAR", "AdjPrecision", "AdjRecall", "AdjF1"
    ]].to_csv(
        OUTPUT_DIR / "ablation_table5_mean_only.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # More rigorous mean ± standard deviation table.
    paper_df[[
        "Variant",
        "FAR_MeanStd",
        "AdjPrecision_MeanStd",
        "AdjRecall_MeanStd",
        "AdjF1_MeanStd",
    ]].to_csv(
        OUTPUT_DIR / "ablation_table5_mean_std.csv",
        index=False,
        encoding="utf-8-sig",
    )

    save_latex_tables(paper_df, OUTPUT_DIR)

    print("\nFinal ablation results: mean ± sample standard deviation")
    display_cols = [
        "VariantDisplay",
        "Runs",
        "FAR_MeanStd",
        "AdjPrecision_MeanStd",
        "AdjRecall_MeanStd",
        "AdjF1_MeanStd",
    ]
    print(summary_df[display_cols].to_string(index=False))
    print(f"\nOutputs saved to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
