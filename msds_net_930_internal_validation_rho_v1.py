# -*- coding: utf-8 -*-
"""
Internal-validation rho sensitivity analysis for MSDS-Net.

Purpose
-------
This script does NOT use the original final 30% test segment.
It uses only the original first 70% reference segment and divides it as:

    original 0%--55%  : temporary training segment
    original 55%--70% : internal validation background
    original 70%--100%: completely excluded from this script

For every rho value, the FULL MSDS-Net is trained five times with different
random seeds. Controlled anomalies are injected only into the internal
validation segment. The output reports mean +/- sample standard deviation.

Required files in the same directory
------------------------------------
    msds_net_930_full_ablation_v27.py
    930T.csv
    930V.csv

Run
---
    python msds_net_930_internal_validation_rho_v1.py

Outputs
-------
    msds_internal_validation_rho_outputs/
        split_information.csv
        validation_injected_events.csv
        validation_eval_mask.csv
        rho_validation_all_runs.csv
        rho_validation_summary_numeric.csv
        rho_validation_paper_table.csv
        rho_validation_rows.tex
        fig_rho_validation_adjf1.png/.pdf
        fig_rho_validation_far.png/.pdf

Notes
-----
1. The original v27 code is imported but not modified.
2. The old 70/30 final test results are not overwritten.
3. This script is only for internal validation and rho sensitivity.
"""

from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import msds_net_930_full_ablation_v27 as base


# ============================================================
# 1. Configuration
# ============================================================

@dataclass
class InternalValidationConfig:
    output_dir: str = "msds_internal_validation_rho_outputs"

    # Five repeated runs, consistent with the comparative experiments.
    seeds: Tuple[int, ...] = (42, 2024, 2025, 2026, 2027)

    # rho=0: learned anomaly head only
    # rho=1: direct residual X-L-E only, used as a diagnostic endpoint
    rhos: Tuple[float, ...] = (
        0.00,
        0.30,
        0.50,
        0.70,
        0.90,
        0.93,
        0.99,
        1.00,
    )

    # Ratios relative to the complete original sequence.
    temporary_train_ratio: float = 0.55
    reference_end_ratio: float = 0.70

    # Fixed data/injection seed. Model seeds still vary across five runs.
    data_seed: int = 42

    # Save after every completed run and skip completed combinations on restart.
    resume_completed_runs: bool = True

    # Set True only to check that the code can run. It will use rho=0.93,
    # seed=42, and 2 epochs. Set it back to False for the formal experiment.
    quick_check: bool = False


IVCFG = InternalValidationConfig()


# ============================================================
# 2. Utilities
# ============================================================

def ensure_dir(path: str) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def rho_mode(rho: float) -> str:
    if np.isclose(rho, 0.0):
        return "Learned head only"
    if np.isclose(rho, 1.0):
        return "Direct residual only"
    return "Mixed residual"


def load_existing_runs(path: Path) -> List[Dict[str, float]]:
    if not path.exists():
        return []
    df = pd.read_csv(path)
    if not {"Rho", "Seed"}.issubset(df.columns):
        return []
    return df.to_dict("records")


def save_all_runs(rows: List[Dict[str, float]], path: Path) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if not df.empty:
        df = (
            df.sort_values(["Rho", "Seed"])
              .drop_duplicates(subset=["Rho", "Seed"], keep="last")
              .reset_index(drop=True)
        )
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return df


def is_completed(rows: List[Dict[str, float]], rho: float, seed: int) -> bool:
    for row in rows:
        try:
            same_rho = np.isclose(float(row["Rho"]), float(rho), atol=1e-12)
            same_seed = int(row["Seed"]) == int(seed)
            if same_rho and same_seed:
                return True
        except Exception:
            continue
    return False


# ============================================================
# 3. Build the internal validation data
# ============================================================

def prepare_internal_validation_data(cfg: base.Config, out_dir: Path):
    """
    Load the complete sequence, then physically remove the original final 30%.

    The retained data are the original first 70%. Within this retained segment:
        original 0%--55%  -> temporary training
        original 55%--70% -> validation background
    """
    base.set_seed(IVCFG.data_seed)

    raw_full = base.load_raw_inputs(cfg)
    full_n = len(raw_full)

    temporary_train_end = int(full_n * IVCFG.temporary_train_ratio)
    reference_end = int(full_n * IVCFG.reference_end_ratio)

    if not (0 < temporary_train_end < reference_end < full_n):
        raise ValueError("Invalid internal-validation split ratios.")

    # Critical operation: the original final 30% is removed here.
    raw_reference = raw_full.iloc[:reference_end].copy().reset_index(drop=True)
    reference_n = len(raw_reference)

    # Ratio within the retained first-70% sequence. This is about 0.785714.
    inner_train_ratio = temporary_train_end / reference_n
    cfg.train_ratio = float(inner_train_ratio)

    print("\n" + "=" * 76)
    print("INTERNAL VALIDATION SPLIT")
    print("=" * 76)
    print(f"Complete sequence length       : {full_n}")
    print(
        f"Temporary training segment    : [0, {temporary_train_end}) "
        f"= original first {IVCFG.temporary_train_ratio:.0%}"
    )
    print(
        f"Internal validation segment   : [{temporary_train_end}, {reference_end}) "
        f"= original {IVCFG.temporary_train_ratio:.0%}--{IVCFG.reference_end_ratio:.0%}"
    )
    print(
        f"Original final test excluded  : [{reference_end}, {full_n}) "
        f"= original final {1-IVCFG.reference_end_ratio:.0%}"
    )
    print(f"train_ratio inside retained data: {inner_train_ratio:.10f}")
    print("=" * 76 + "\n")

    split_df = pd.DataFrame(
        [
            {
                "Segment": "Temporary training",
                "StartIndex": 0,
                "EndIndexExclusive": temporary_train_end,
                "OriginalRatioStart": 0.00,
                "OriginalRatioEnd": IVCFG.temporary_train_ratio,
                "UsedByThisScript": True,
            },
            {
                "Segment": "Internal validation",
                "StartIndex": temporary_train_end,
                "EndIndexExclusive": reference_end,
                "OriginalRatioStart": IVCFG.temporary_train_ratio,
                "OriginalRatioEnd": IVCFG.reference_end_ratio,
                "UsedByThisScript": True,
            },
            {
                "Segment": "Original final test",
                "StartIndex": reference_end,
                "EndIndexExclusive": full_n,
                "OriginalRatioStart": IVCFG.reference_end_ratio,
                "OriginalRatioEnd": 1.00,
                "UsedByThisScript": False,
            },
        ]
    )
    split_df.to_csv(out_dir / "split_information.csv", index=False, encoding="utf-8-sig")

    feature_df, subspace_cols, feature_cols = base.add_engineered_features(raw_reference)

    # Fit scaler only on the temporary training segment: original 0%--55%.
    scaled_df, scaler = base.scale_features(
        feature_df,
        feature_cols,
        temporary_train_end,
        scaler=None,
    )

    # Inject controlled anomalies only after temporary_train_end. Since raw_reference
    # ends at original 70%, all injected events are inside original 55%--70%.
    injected_raw, labels, events_df = base.inject_synthetic_anomalies(
        raw_reference,
        temporary_train_end,
        cfg,
    )

    injected_feature_df, _, _ = base.add_engineered_features(injected_raw)
    injected_scaled_df, _ = base.scale_features(
        injected_feature_df,
        feature_cols,
        temporary_train_end,
        scaler=scaler,
    )

    eval_mask = base.build_controlled_eval_mask(
        labels,
        events_df,
        reference_n,
        cfg,
    )

    # Safety checks: validation events and controlled evaluation regions must not
    # enter the temporary training segment.
    if len(events_df) == 0:
        raise RuntimeError("No validation anomaly events were generated.")

    if int(events_df["start_idx"].min()) < temporary_train_end:
        raise RuntimeError("A validation anomaly was injected into the training segment.")

    if bool(eval_mask[:temporary_train_end].any()):
        raise RuntimeError("The controlled validation mask overlaps the training segment.")

    events_df.to_csv(
        out_dir / "validation_injected_events.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame(
        {
            "time": injected_raw["time"],
            "label": labels.astype(int),
            "validation_eval_mask": eval_mask.astype(int),
        }
    ).to_csv(
        out_dir / "validation_eval_mask.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("Validation events:")
    print(
        events_df[
            ["short", "mechanism", "start_idx", "end_idx", "start_time", "end_time"]
        ].to_string(index=False)
    )

    return {
        "raw_reference": raw_reference,
        "feature_df": feature_df,
        "scaled_df": scaled_df,
        "injected_raw": injected_raw,
        "injected_feature_df": injected_feature_df,
        "injected_scaled_df": injected_scaled_df,
        "labels": labels,
        "events_df": events_df,
        "eval_mask": eval_mask,
        "subspace_cols": subspace_cols,
        "feature_cols": feature_cols,
        "temporary_train_end": temporary_train_end,
        "reference_end": reference_end,
        "full_n": full_n,
        "reference_n": reference_n,
    }


# ============================================================
# 4. One rho-seed run
# ============================================================

def run_one_setting(
    rho: float,
    seed: int,
    cfg: base.Config,
    device: torch.device,
    data: Dict,
) -> Dict[str, float]:
    # SubspaceBranch.forward reads rho from the module-level base.CFG.
    # cfg and base.CFG refer to the same global configuration object here.
    cfg.seed = int(seed)
    cfg.a_residual_mix = float(rho)
    base.CFG.seed = int(seed)
    base.CFG.a_residual_mix = float(rho)

    base.set_seed(int(seed))

    model, variant_subspace_cols = base.make_model_for_variant(
        "FULL",
        data["subspace_cols"],
        data["feature_cols"],
        cfg,
        device,
    )

    train_arrays = base.build_subspace_arrays(
        data["scaled_df"],
        variant_subspace_cols,
    )
    validation_arrays = base.build_subspace_arrays(
        data["injected_scaled_df"],
        variant_subspace_cols,
    )

    train_loader, validation_loader, train_score_loader = base.build_loaders_for_arrays(
        train_arrays,
        validation_arrays,
        data["temporary_train_end"],
        cfg,
        device,
    )

    epochs = 2 if IVCFG.quick_check else cfg.epochs
    title = f"Internal validation | rho={rho:.2f} | seed={seed}"

    base.train_model(
        model,
        train_loader,
        cfg,
        device,
        epochs=epochs,
        title=title,
    )

    # Threshold is computed only from temporary-training normal scores.
    train_result = base.aggregate_scores(
        model,
        train_score_loader,
        n_points=data["reference_n"],
        cfg=cfg,
        device=device,
        collect_components=False,
    )
    threshold = base.choose_threshold(
        train_result["score"][: data["temporary_train_end"]],
        cfg.threshold_quantile,
    )

    validation_result = base.aggregate_scores(
        model,
        validation_loader,
        n_points=data["reference_n"],
        cfg=cfg,
        device=device,
        collect_components=False,
    )

    metrics = base.compute_event_adjusted_metrics(
        data["labels"],
        validation_result["score"],
        threshold,
        data["events_df"],
        data["eval_mask"],
    )

    row = {
        "Rho": float(rho),
        "Mode": rho_mode(rho),
        "Seed": int(seed),
        "Epochs": int(epochs),
        "FAR": float(metrics["FAR"]),
        "AdjPrecision": float(metrics["AdjPrecision"]),
        "AdjRecall": float(metrics["AdjRecall"]),
        "AdjF1": float(metrics["AdjF1"]),
        "Precision": float(metrics.get("Precision", np.nan)),
        "Recall": float(metrics.get("Recall", np.nan)),
        "F1": float(metrics.get("F1", np.nan)),
        "AUC": float(metrics.get("AUC", np.nan)),
        "Threshold": float(threshold),
        "ValidationEvalPoints": int(data["eval_mask"].sum()),
        "TemporaryTrainEnd": int(data["temporary_train_end"]),
        "ReferenceEnd": int(data["reference_end"]),
    }

    print(
        f"[rho={rho:.2f} | seed={seed}] "
        f"FAR={row['FAR']:.4f} | "
        f"AdjPrecision={row['AdjPrecision']:.4f} | "
        f"AdjRecall={row['AdjRecall']:.4f} | "
        f"AdjF1={row['AdjF1']:.4f}",
        flush=True,
    )

    del model, train_loader, validation_loader, train_score_loader
    del train_result, validation_result, train_arrays, validation_arrays
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return row


# ============================================================
# 5. Summary and figures
# ============================================================

def build_summary(all_runs: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    metrics = ["FAR", "AdjPrecision", "AdjRecall", "AdjF1", "Threshold"]

    grouped = all_runs.groupby(["Rho", "Mode"], sort=True)[metrics].agg(
        ["mean", "std", "min", "max"]
    )
    grouped.columns = [f"{metric}_{stat}" for metric, stat in grouped.columns]
    summary = grouped.reset_index()

    summary.to_csv(
        out_dir / "rho_validation_summary_numeric.csv",
        index=False,
        encoding="utf-8-sig",
    )

    paper = summary[["Rho", "Mode"]].copy()
    for metric in ["FAR", "AdjPrecision", "AdjRecall", "AdjF1"]:
        paper[f"{metric}_mean_std"] = summary.apply(
            lambda r: f"{r[f'{metric}_mean']:.4f} ± {r[f'{metric}_std']:.4f}",
            axis=1,
        )

    paper.to_csv(
        out_dir / "rho_validation_paper_table.csv",
        index=False,
        encoding="utf-8-sig",
    )

    latex_lines = []
    for _, row in paper.iterrows():
        far = row["FAR_mean_std"].replace(" ± ", r"\pm")
        ap = row["AdjPrecision_mean_std"].replace(" ± ", r"\pm")
        ar = row["AdjRecall_mean_std"].replace(" ± ", r"\pm")
        af = row["AdjF1_mean_std"].replace(" ± ", r"\pm")
        latex_lines.append(
            f"${row['Rho']:.2f}$ & ${far}$ & ${ap}$ & ${ar}$ & ${af}$ \\\\"
        )

    (out_dir / "rho_validation_rows.tex").write_text(
        "\n".join(latex_lines),
        encoding="utf-8",
    )

    print("\nInternal-validation rho sensitivity: mean ± sample standard deviation")
    print(
        paper[
            [
                "Rho",
                "Mode",
                "FAR_mean_std",
                "AdjPrecision_mean_std",
                "AdjRecall_mean_std",
                "AdjF1_mean_std",
            ]
        ].to_string(index=False)
    )

    return summary


def save_figures(summary: pd.DataFrame, out_dir: Path) -> None:
    x = summary["Rho"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    ax.errorbar(
        x,
        summary["AdjF1_mean"],
        yerr=summary["AdjF1_std"],
        marker="o",
        capsize=4,
    )
    ax.set_xlabel(r"$\rho$")
    ax.set_ylabel("Validation AdjF1")
    ax.set_title(r"Internal-validation sensitivity of AdjF1 to $\rho$")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_rho_validation_adjf1.png", dpi=300)
    fig.savefig(out_dir / "fig_rho_validation_adjf1.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    ax.errorbar(
        x,
        summary["FAR_mean"],
        yerr=summary["FAR_std"],
        marker="o",
        capsize=4,
    )
    ax.set_xlabel(r"$\rho$")
    ax.set_ylabel("Validation FAR")
    ax.set_title(r"Internal-validation sensitivity of FAR to $\rho$")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_rho_validation_far.png", dpi=300)
    fig.savefig(out_dir / "fig_rho_validation_far.pdf")
    plt.close(fig)


# ============================================================
# 6. Main
# ============================================================

def main() -> None:
    cfg = base.CFG

    # Do not generate the original v27 figures or ablation variants.
    cfg.run_ablation = False
    cfg.make_threshold_sensitivity_figure = False
    cfg.show_figures = False
    cfg.save_figures = False
    cfg.output_dir = IVCFG.output_dir

    out_dir = ensure_dir(IVCFG.output_dir)
    all_runs_path = out_dir / "rho_validation_all_runs.csv"

    base.set_seed(IVCFG.data_seed)
    device = base.get_training_device(cfg)
    data = prepare_internal_validation_data(cfg, out_dir)

    if IVCFG.quick_check:
        rhos = (0.93,)
        seeds = (42,)
        print("\nQUICK CHECK MODE: rho=0.93, seed=42, epochs=2 only.\n")
    else:
        rhos = IVCFG.rhos
        seeds = IVCFG.seeds

    rows = (
        load_existing_runs(all_runs_path)
        if IVCFG.resume_completed_runs
        else []
    )

    total = len(rhos) * len(seeds)
    completed = sum(
        is_completed(rows, rho, seed)
        for rho in rhos
        for seed in seeds
    )
    print(f"Planned runs: {total}; already completed: {completed}.")

    for rho in rhos:
        for seed in seeds:
            if IVCFG.resume_completed_runs and is_completed(rows, rho, seed):
                print(f"Skip completed run: rho={rho:.2f}, seed={seed}")
                continue

            print(
                "\n"
                + "=" * 76
                + f"\nRunning internal validation: rho={rho:.2f}, seed={seed}\n"
                + "=" * 76,
                flush=True,
            )

            row = run_one_setting(
                rho=rho,
                seed=seed,
                cfg=cfg,
                device=device,
                data=data,
            )
            rows.append(row)

            save_all_runs(rows, all_runs_path)
            print(f"Saved checkpoint: {all_runs_path}", flush=True)

    all_runs = save_all_runs(rows, all_runs_path)
    summary = build_summary(all_runs, out_dir)

    if not IVCFG.quick_check:
        save_figures(summary, out_dir)

    print(f"\nAll outputs saved to: {out_dir.resolve()}")
    print("The original final 30% test segment was not used by this script.")


if __name__ == "__main__":
    main()
