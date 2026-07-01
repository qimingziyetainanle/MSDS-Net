# -*- coding: utf-8 -*-
"""
Five-run final evaluation for FULL MSDS-Net with rho = 0.50.

Required files in the same directory:
    msds_net_930_full_ablation_v27.py
    930T.csv
    930V.csv

Run:
    python msds_net_930_full_five_runs_rho050.py

This script:
1) keeps the final 70%/30% split unchanged;
2) runs only the FULL MSDS-Net;
3) uses rho = 0.50 selected by internal validation;
4) repeats training with five random seeds;
5) reports mean ± sample standard deviation.

Outputs:
    msds_full_five_runs_rho050/
"""

import gc
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

import msds_net_930_full_ablation_v27 as base


SEEDS = [42, 2024, 2025, 2026, 2027]
RHO = 0.50
OUTPUT_DIR = Path("msds_full_five_runs_rho050")


def run_one_seed(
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
    cfg.seed = int(seed)
    cfg.a_residual_mix = float(RHO)

    # SubspaceBranch.forward reads the module-level base.CFG.
    base.CFG.seed = int(seed)
    base.CFG.a_residual_mix = float(RHO)

    base.set_seed(seed)

    model, variant_subspace_cols = base.make_model_for_variant(
        "FULL", subspace_cols, feature_cols, cfg, device
    )

    train_arrays = base.build_subspace_arrays(
        scaled_df, variant_subspace_cols
    )
    eval_arrays = base.build_subspace_arrays(
        injected_scaled_df, variant_subspace_cols
    )

    train_loader, eval_loader, train_eval_loader = base.build_loaders_for_arrays(
        train_arrays,
        eval_arrays,
        train_end,
        cfg,
        device,
    )

    base.train_model(
        model,
        train_loader,
        cfg,
        device,
        epochs=cfg.epochs,
        title=f"FULL rho={RHO:.2f}, seed={seed}",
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
    }

    print(
        f"\n[seed={seed}] "
        f"FAR={row['FAR']:.4f} | "
        f"AdjPrecision={row['AdjPrecision']:.4f} | "
        f"AdjRecall={row['AdjRecall']:.4f} | "
        f"AdjF1={row['AdjF1']:.4f}",
        flush=True,
    )

    del model, train_loader, eval_loader, train_eval_loader
    del train_result, eval_result, train_arrays, eval_arrays
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return row


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    cfg = base.CFG
    cfg.train_ratio = 0.70
    cfg.a_residual_mix = RHO
    cfg.run_ablation = False
    cfg.show_figures = False
    cfg.save_figures = False
    cfg.output_dir = str(OUTPUT_DIR)

    base.set_seed(42)
    device = base.get_training_device(cfg)

    # Fixed final 70%/30% data split and fixed test injection.
    raw_df = base.load_raw_inputs(cfg)
    n = len(raw_df)
    train_end = int(n * cfg.train_ratio)

    print(
        f"Loaded {n} samples. "
        f"Final training segment: [0, {train_end}); "
        f"final test segment: [{train_end}, {n})."
    )

    feature_df, subspace_cols, feature_cols = base.add_engineered_features(raw_df)
    scaled_df, scaler = base.scale_features(
        feature_df,
        feature_cols,
        train_end,
        scaler=None,
    )

    # Keep the test anomaly injection identical for all five seeds.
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

    results_path = OUTPUT_DIR / "full_five_runs_all_results.csv"
    if results_path.exists():
        existing = pd.read_csv(results_path)
        rows = existing.to_dict("records")
        completed_seeds = set(existing["Seed"].astype(int).tolist())
        print(f"Resume mode: completed seeds = {sorted(completed_seeds)}")
    else:
        rows = []
        completed_seeds = set()

    for seed in SEEDS:
        if int(seed) in completed_seeds:
            print(f"Skip completed seed: {seed}")
            continue

        rows.append(
            run_one_seed(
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
        )

        # Save after each completed seed, so interrupted runs can resume.
        pd.DataFrame(rows).sort_values("Seed").to_csv(
            results_path,
            index=False,
            encoding="utf-8-sig",
        )

    all_results = (
        pd.DataFrame(rows)
        .drop_duplicates(subset=["Seed"], keep="last")
        .sort_values("Seed")
        .reset_index(drop=True)
    )

    metrics = ["FAR", "AdjPrecision", "AdjRecall", "AdjF1"]
    summary_rows = []
    for metric in metrics:
        values = all_results[metric].to_numpy(dtype=float)
        summary_rows.append(
            {
                "Metric": metric,
                "Mean": float(np.mean(values)),
                "Std": float(np.std(values, ddof=1)),
                "Min": float(np.min(values)),
                "Max": float(np.max(values)),
                "Mean±Std": (
                    f"{np.mean(values):.4f} ± "
                    f"{np.std(values, ddof=1):.4f}"
                ),
            }
        )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(
        OUTPUT_DIR / "full_five_runs_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    paper_row = pd.DataFrame(
        [
            {
                "Method": "MSDS-Net",
                "Rho": RHO,
                "FAR": (
                    f"{all_results['FAR'].mean():.4f} ± "
                    f"{all_results['FAR'].std(ddof=1):.4f}"
                ),
                "AdjPrecision": (
                    f"{all_results['AdjPrecision'].mean():.4f} ± "
                    f"{all_results['AdjPrecision'].std(ddof=1):.4f}"
                ),
                "AdjRecall": (
                    f"{all_results['AdjRecall'].mean():.4f} ± "
                    f"{all_results['AdjRecall'].std(ddof=1):.4f}"
                ),
                "AdjF1": (
                    f"{all_results['AdjF1'].mean():.4f} ± "
                    f"{all_results['AdjF1'].std(ddof=1):.4f}"
                ),
            }
        ]
    )
    paper_row.to_csv(
        OUTPUT_DIR / "msds_net_table3_new_row.csv",
        index=False,
        encoding="utf-8-sig",
    )

    r = paper_row.iloc[0]

    # Python 3.8 does not allow backslashes inside f-string expressions.
    # Convert the mean±std strings to LaTeX before formatting the row.
    far_tex = str(r["FAR"]).replace(" ± ", r"\pm")
    adjp_tex = str(r["AdjPrecision"]).replace(" ± ", r"\pm")
    adjr_tex = str(r["AdjRecall"]).replace(" ± ", r"\pm")
    adjf1_tex = str(r["AdjF1"]).replace(" ± ", r"\pm")

    latex_row = (
        r"& Ours (MSDS-Net) "
        + f"& $\\mathbf{{{far_tex}}}$ "
        + f"& $\\mathbf{{{adjp_tex}}}$ "
        + f"& ${adjr_tex}$ "
        + f"& $\\mathbf{{{adjf1_tex}}}$ " + r"\\"
    )
    (OUTPUT_DIR / "msds_net_table3_new_row.tex").write_text(
        latex_row,
        encoding="utf-8",
    )

    print("\nFinal five-run results for FULL MSDS-Net (rho=0.50):")
    print(summary.to_string(index=False))
    print(f"\nOutputs saved to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
