# -*- coding: utf-8 -*-
"""
Joint synthetic identifiability verification for the MSDS-Net L/E/A objective.

Purpose
-------
This experiment directly addresses the question:

    X_syn = L_true + E_true + A_true

Can the structured disturbance separation objective recover:
    1) the known smooth trend L_true,
    2) the known dense Gaussian disturbance E_true,
    3) the known sparse pulse support A_true?

Unlike the previous real-background component-injection experiment, all three
components are present simultaneously and are fully known.

What is optimized
-----------------
The script directly optimizes the exact decomposition variables used by the
V27 objective with rho fixed at 0.50:

    A = rho * (X - L - E) + (1 - rho) * A_tilde
    X_hat = L + E + A

with the V27 loss:

    L_rec
    + lambda_trend * ||D L||_2^2
    + lambda_dist  * ||E||_2^2
    + lambda_res   * ||A||_{2,1}

No true component is used in optimization. Ground truth is used only after
optimization to calculate recovery metrics.

Why objective-level optimization is used
----------------------------------------
The teacher's concern is specifically about the algebra and identifiability of
Eqs. 18-19 and Eq. 34. Optimizing the decomposition variables directly isolates
whether this objective itself can recover known components, independently of
encoder approximation error.

Dependencies
------------
Only:
    msds_net_930_full_ablation_v27.py

No industrial CSV file and no previously generated result CSV are required.

Outputs
-------
    msds_joint_synthetic_identifiability/
        synthetic_mixture.svg
        synthetic_L_recovery.svg
        synthetic_E_recovery.svg
        synthetic_A_recovery.svg
        synthetic_recovery_combined.svg
        initialization_stability.svg
        synthetic_all_runs.csv
        synthetic_summary.csv
        synthetic_representative_series.csv
        experiment_assessment.txt

SVG text remains editable in PowerPoint/Illustrator/Inkscape.

Run
---
    python msds_net_joint_synthetic_identifiability.py

Quick smoke test:
    python msds_net_joint_synthetic_identifiability.py --quick
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt

import msds_net_930_full_ablation_v27 as base


SCRIPT_VERSION = "2026-06-25-joint-synthetic-identifiability-rho050-v2"
OUTPUT_DIR = Path("msds_joint_synthetic_identifiability_rho050")

# Five data realizations, consistent with the paper's repeated-run convention.
DATA_SEEDS = [42, 2024, 2025, 2026, 2027]

# Three small random initializations per synthetic realization.
# These are used to quantify optimization stability.
INIT_SEEDS = [0, 1, 2]

RHO = 0.50

SIGNAL_LENGTH = 600
NOISE_STD = 0.002

# Sparse pulses are deliberately much larger than the normal dense disturbance.
# This reflects the intended semantics: E is small/dense; A is large/sparse.
PULSE_AMPLITUDE = 0.25
PULSE_CENTERS = [150, 330, 480]
PULSE_FACTORS = [1.00, -1.20, 0.80]
PULSE_KERNEL = np.array([0.45, 1.00, 0.45], dtype=np.float32)

DEFAULT_STEPS = 3000
DEFAULT_LR = 0.05
INIT_STD = 1e-3

# Empirical acceptance criteria used only to print a transparent assessment.
L_CORR_THRESHOLD = 0.95
E_CORR_THRESHOLD = 0.50
E_VAR_RATIO_MIN = 0.50
E_VAR_RATIO_MAX = 1.50
A_F1_THRESHOLD = 0.80
A_IOU_THRESHOLD = 0.67


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.unicode_minus": False,
    "svg.fonttype": "none",  # keep text editable in SVG
})


def set_deterministic(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float).reshape(-1)
    b = np.asarray(b, dtype=float).reshape(-1)

    a = a - np.mean(a)
    b = b - np.mean(b)

    denominator = float(
        np.sqrt(np.sum(a ** 2) * np.sum(b ** 2))
    )

    if denominator < 1e-12:
        return np.nan

    return float(np.sum(a * b) / denominator)


def nrmse(true: np.ndarray, pred: np.ndarray) -> float:
    true = np.asarray(true, dtype=float)
    pred = np.asarray(pred, dtype=float)

    return float(
        np.linalg.norm(pred - true)
        / max(np.linalg.norm(true), 1e-12)
    )


def make_synthetic_signal(
    seed: int,
    length: int = SIGNAL_LENGTH,
) -> Dict[str, np.ndarray]:
    """Generate one fully known L + E + A signal in standardized units."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, length)

    phase = rng.uniform(-0.10, 0.10)

    # Smooth low-frequency trend.
    L_true = (
        0.70 * np.sin(2.0 * np.pi * (0.70 * t + phase))
        + 0.10 * np.sin(2.0 * np.pi * (0.18 * t + 0.30))
        + 0.20 * t
    ).astype(np.float32)

    # Dense, zero-mean Gaussian operational disturbance.
    E_true = rng.normal(
        loc=0.0,
        scale=NOISE_STD,
        size=length,
    ).astype(np.float32)

    # Sparse pulse anomalies.
    A_true = np.zeros(length, dtype=np.float32)

    for center, factor in zip(
        PULSE_CENTERS,
        PULSE_FACTORS,
    ):
        start = center - 1
        end = center + 2

        if start < 0 or end > length:
            raise ValueError(
                "Pulse center is outside the signal range."
            )

        A_true[start:end] += (
            PULSE_AMPLITUDE
            * factor
            * PULSE_KERNEL
        )

    X = L_true + E_true + A_true

    return {
        "time": np.arange(length, dtype=int),
        "X": X.astype(np.float32),
        "L_true": L_true,
        "E_true": E_true,
        "A_true": A_true,
    }


def build_batched_experiment() -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    List[Tuple[int, int]],
]:
    """Create all data-seed × initialization-seed runs in one batch."""
    X_rows = []
    L_rows = []
    E_rows = []
    A_rows = []
    metadata = []

    for data_seed in DATA_SEEDS:
        signal = make_synthetic_signal(data_seed)

        for init_seed in INIT_SEEDS:
            X_rows.append(signal["X"])
            L_rows.append(signal["L_true"])
            E_rows.append(signal["E_true"])
            A_rows.append(signal["A_true"])
            metadata.append((data_seed, init_seed))

    return (
        np.stack(X_rows),
        np.stack(L_rows),
        np.stack(E_rows),
        np.stack(A_rows),
        metadata,
    )


def optimize_decomposition(
    X_np: np.ndarray,
    rho: float,
    cfg: base.Config,
    metadata: List[Tuple[int, int]],
    device: torch.device,
    steps: int,
    learning_rate: float,
) -> Dict[str, np.ndarray]:
    """Optimize the exact V27 SDS objective for a batch of synthetic signals."""
    X = torch.tensor(
        X_np,
        dtype=torch.float32,
        device=device,
    )

    batch_size, length = X.shape

    L_init = []
    E_init = []
    A_tilde_init = []

    for data_seed, init_seed in metadata:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(
            int(data_seed * 1009 + init_seed * 97)
        )

        L_init.append(
            INIT_STD
            * torch.randn(
                length,
                generator=generator,
            )
        )
        E_init.append(
            INIT_STD
            * torch.randn(
                length,
                generator=generator,
            )
        )
        A_tilde_init.append(
            INIT_STD
            * torch.randn(
                length,
                generator=generator,
            )
        )

    L = torch.stack(L_init).to(device).requires_grad_()
    E = torch.stack(E_init).to(device).requires_grad_()
    A_tilde = (
        torch.stack(A_tilde_init)
        .to(device)
        .requires_grad_()
    )

    optimizer = torch.optim.Adam(
        [L, E, A_tilde],
        lr=learning_rate,
    )

    history = []

    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)

        A_residual = X - L - E
        A = (
            float(rho) * A_residual
            + (1.0 - float(rho)) * A_tilde
        )
        X_hat = L + E + A

        rec_per_run = ((X_hat - X) ** 2).mean(dim=1)
        trend_per_run = (
            (L[:, 1:] - L[:, :-1]) ** 2
        ).mean(dim=1)
        dist_per_run = (E ** 2).mean(dim=1)
        res_per_run = torch.sqrt(
            A ** 2 + 1e-8
        ).mean(dim=1)

        total_per_run = (
            rec_per_run
            + cfg.lambda_trend * trend_per_run
            + cfg.lambda_dist * dist_per_run
            + cfg.lambda_res * res_per_run
        )

        loss = total_per_run.mean()
        loss.backward()
        optimizer.step()

        if (
            step == 1
            or step % 500 == 0
            or step == steps
        ):
            current = float(loss.detach().cpu())
            history.append((step, current))
            print(
                f"rho={rho:.2f} | "
                f"step={step:04d}/{steps} | "
                f"loss={current:.8f}",
                flush=True,
            )

    with torch.no_grad():
        A_residual = X - L - E
        A = (
            float(rho) * A_residual
            + (1.0 - float(rho)) * A_tilde
        )
        X_hat = L + E + A

    return {
        "L_hat": L.detach().cpu().numpy(),
        "E_hat": E.detach().cpu().numpy(),
        "A_hat": A.detach().cpu().numpy(),
        "A_tilde": A_tilde.detach().cpu().numpy(),
        "X_hat": X_hat.detach().cpu().numpy(),
        "history": np.asarray(history, dtype=float),
    }


def top_k_support_metrics(
    A_true: np.ndarray,
    A_hat: np.ndarray,
) -> Dict[str, float]:
    """Recover support using top-K absolute values, with K equal to true support."""
    true_support = np.abs(A_true) > 1e-12
    k = int(np.sum(true_support))

    pred_support = np.zeros_like(
        true_support,
        dtype=bool,
    )

    if k > 0:
        indices = np.argsort(-np.abs(A_hat))[:k]
        pred_support[indices] = True

    tp = int(np.sum(true_support & pred_support))
    fp = int(np.sum(~true_support & pred_support))
    fn = int(np.sum(true_support & ~pred_support))

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (
        2.0 * precision * recall
        / max(precision + recall, 1e-12)
    )
    iou = tp / max(tp + fp + fn, 1)

    return {
        "A_Precision": float(precision),
        "A_Recall": float(recall),
        "A_F1": float(f1),
        "A_IoU": float(iou),
    }


def calculate_run_metrics(
    rho: float,
    X_true: np.ndarray,
    L_true: np.ndarray,
    E_true: np.ndarray,
    A_true: np.ndarray,
    optimized: Dict[str, np.ndarray],
    metadata: List[Tuple[int, int]],
) -> pd.DataFrame:
    rows = []

    for index, (data_seed, init_seed) in enumerate(
        metadata
    ):
        L_hat = optimized["L_hat"][index]
        E_hat = optimized["E_hat"][index]
        A_hat = optimized["A_hat"][index]
        X_hat = optimized["X_hat"][index]

        support = top_k_support_metrics(
            A_true[index],
            A_hat,
        )

        e_true_var = float(np.var(E_true[index]))
        e_hat_var = float(np.var(E_hat))

        row = {
            "Rho": float(rho),
            "ReconstructionCoefficient": (
                1.0 - float(rho)
            ) ** 2,
            "DataSeed": int(data_seed),
            "InitSeed": int(init_seed),
            "L_Correlation": pearson_corr(
                L_true[index],
                L_hat,
            ),
            "L_NRMSE": nrmse(
                L_true[index],
                L_hat,
            ),
            "E_Correlation": pearson_corr(
                E_true[index],
                E_hat,
            ),
            "E_TrueVariance": e_true_var,
            "E_RecoveredVariance": e_hat_var,
            "E_VarianceRatio": (
                e_hat_var
                / max(e_true_var, 1e-12)
            ),
            "E_VarianceRelativeError": abs(
                e_hat_var - e_true_var
            ) / max(e_true_var, 1e-12),
            "A_Correlation": pearson_corr(
                A_true[index],
                A_hat,
            ),
            "ReconstructionMSE": float(
                np.mean(
                    (X_hat - X_true[index]) ** 2
                )
            ),
        }
        row.update(support)
        rows.append(row)

    return pd.DataFrame(rows)


def mean_pairwise_correlation(
    arrays: List[np.ndarray],
) -> float:
    correlations = []

    for first, second in itertools.combinations(
        arrays,
        2,
    ):
        correlations.append(
            pearson_corr(first, second)
        )

    if not correlations:
        return np.nan

    return float(np.nanmean(correlations))


def calculate_initialization_stability(
    optimized: Dict[str, np.ndarray],
    metadata: List[Tuple[int, int]],
) -> pd.DataFrame:
    rows = []

    for data_seed in DATA_SEEDS:
        indices = [
            index
            for index, (seed, _) in enumerate(metadata)
            if seed == data_seed
        ]

        rows.append({
            "DataSeed": data_seed,
            "L_InitStability": (
                mean_pairwise_correlation(
                    [
                        optimized["L_hat"][i]
                        for i in indices
                    ]
                )
            ),
            "E_InitStability": (
                mean_pairwise_correlation(
                    [
                        optimized["E_hat"][i]
                        for i in indices
                    ]
                )
            ),
            "A_InitStability": (
                mean_pairwise_correlation(
                    [
                        optimized["A_hat"][i]
                        for i in indices
                    ]
                )
            ),
        })

    return pd.DataFrame(rows)


def summarize_metrics(
    all_runs: pd.DataFrame,
    stability_by_rho: Dict[float, pd.DataFrame],
) -> pd.DataFrame:
    metric_columns = [
        "L_Correlation",
        "L_NRMSE",
        "E_Correlation",
        "E_VarianceRatio",
        "E_VarianceRelativeError",
        "A_Correlation",
        "A_F1",
        "A_IoU",
        "ReconstructionMSE",
    ]

    rows = []

    for rho, group in all_runs.groupby("Rho"):
        row = {
            "Rho": float(rho),
            "ReconstructionCoefficient": (
                1.0 - float(rho)
            ) ** 2,
        }

        for column in metric_columns:
            row[f"{column}_Mean"] = float(
                group[column].mean()
            )
            row[f"{column}_Std"] = float(
                group[column].std(ddof=1)
            )

        stability = stability_by_rho[float(rho)]

        for column in [
            "L_InitStability",
            "E_InitStability",
            "A_InitStability",
        ]:
            row[f"{column}_Mean"] = float(
                stability[column].mean()
            )
            row[f"{column}_Std"] = float(
                stability[column].std(ddof=1)
            )

        rows.append(row)

    return (
        pd.DataFrame(rows)
        .sort_values("Rho", ascending=False)
        .reset_index(drop=True)
    )


def annotate_metrics(
    ax,
    lines: List[str],
) -> None:
    ax.text(
        0.015,
        0.97,
        "\n".join(lines),
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9.5,
        bbox=dict(
            facecolor="white",
            edgecolor="0.70",
            alpha=0.92,
            boxstyle="round,pad=0.25",
        ),
    )


def save_recovery_figures(
    representative: Dict[str, np.ndarray],
    representative_metrics: pd.Series,
    output_dir: Path,
) -> None:
    time = representative["time"]
    colors = {
        "X": "#1f77b4",
        "L": "#2ca02c",
        "E": "#ff7f0e",
        "A": "#d62728",
        "truth": "#555555",
    }

    # Input mixture
    fig, ax = plt.subplots(figsize=(8.0, 3.0))
    ax.plot(
        time,
        representative["X"],
        color=colors["X"],
        linewidth=1.5,
        label=r"$X_{\mathrm{syn}}$",
    )
    ax.set_xlabel("Time index")
    ax.set_ylabel("Standardized amplitude")
    ax.set_title(
        r"Synthetic signal: "
        r"$X_{\mathrm{syn}}=L_{\mathrm{true}}+"
        r"E_{\mathrm{true}}+A_{\mathrm{true}}$"
    )
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(
        output_dir / "synthetic_mixture.svg",
        format="svg",
        bbox_inches="tight",
    )
    fig.savefig(
        output_dir / "synthetic_mixture.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    component_specs = [
        (
            "L",
            representative["L_true"],
            representative["L_hat"],
            "synthetic_L_recovery",
            [
                (
                    "Corr. = "
                    f"{representative_metrics['L_Correlation']:.3f}"
                ),
                (
                    "NRMSE = "
                    f"{representative_metrics['L_NRMSE']:.3f}"
                ),
            ],
        ),
        (
            "E",
            representative["E_true"],
            representative["E_hat"],
            "synthetic_E_recovery",
            [
                (
                    "Corr. = "
                    f"{representative_metrics['E_Correlation']:.3f}"
                ),
                (
                    "Variance ratio = "
                    f"{representative_metrics['E_VarianceRatio']:.3f}"
                ),
            ],
        ),
        (
            "A",
            representative["A_true"],
            representative["A_hat"],
            "synthetic_A_recovery",
            [
                (
                    "Corr. = "
                    f"{representative_metrics['A_Correlation']:.3f}"
                ),
                (
                    "F1 = "
                    f"{representative_metrics['A_F1']:.3f}"
                ),
                (
                    "IoU = "
                    f"{representative_metrics['A_IoU']:.3f}"
                ),
            ],
        ),
    ]

    for (
        component,
        true_values,
        recovered_values,
        filename,
        metric_lines,
    ) in component_specs:
        fig, ax = plt.subplots(figsize=(8.0, 3.0))
        ax.plot(
            time,
            true_values,
            "--",
            color=colors["truth"],
            linewidth=1.8,
            label=rf"True ${component}$",
        )
        ax.plot(
            time,
            recovered_values,
            color=colors[component],
            linewidth=1.7,
            label=rf"Recovered $\widehat{{{component}}}$",
        )
        ax.set_xlabel("Time index")
        ax.set_ylabel("Standardized amplitude")
        ax.set_title(
            f"{component}-component recovery"
        )
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right")
        annotate_metrics(ax, metric_lines)
        fig.tight_layout()
        fig.savefig(
            output_dir / f"{filename}.svg",
            format="svg",
            bbox_inches="tight",
        )
        fig.savefig(
            output_dir / f"{filename}.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)

    # Combined convenience figure
    fig, axes = plt.subplots(
        4,
        1,
        figsize=(9.0, 10.5),
        sharex=True,
    )

    axes[0].plot(
        time,
        representative["X"],
        color=colors["X"],
        linewidth=1.4,
        label=r"$X_{\mathrm{syn}}$",
    )
    axes[0].set_ylabel(r"$X$")
    axes[0].set_title(
        "Joint synthetic identifiability verification"
    )
    axes[0].legend(loc="upper right")
    axes[0].grid(True, alpha=0.25)

    for ax, (
        component,
        true_values,
        recovered_values,
        _,
        metric_lines,
    ) in zip(axes[1:], component_specs):
        ax.plot(
            time,
            true_values,
            "--",
            color=colors["truth"],
            linewidth=1.8,
            label=rf"True ${component}$",
        )
        ax.plot(
            time,
            recovered_values,
            color=colors[component],
            linewidth=1.7,
            label=rf"Recovered $\widehat{{{component}}}$",
        )
        ax.set_ylabel(component)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right")
        annotate_metrics(ax, metric_lines)

    axes[-1].set_xlabel("Time index")
    fig.tight_layout()
    fig.savefig(
        output_dir / "synthetic_recovery_combined.svg",
        format="svg",
        bbox_inches="tight",
    )
    fig.savefig(
        output_dir / "synthetic_recovery_combined.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def save_initialization_stability(
    stability: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Visualize decomposition stability across three random initializations."""
    labels = [
        r"$L$",
        r"$E$",
        r"$A$",
    ]
    means = [
        float(stability["L_InitStability"].mean()),
        float(stability["E_InitStability"].mean()),
        float(stability["A_InitStability"].mean()),
    ]
    stds = [
        float(stability["L_InitStability"].std(ddof=1)),
        float(stability["E_InitStability"].std(ddof=1)),
        float(stability["A_InitStability"].std(ddof=1)),
    ]

    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.bar(
        x,
        means,
        yerr=stds,
        capsize=5,
        width=0.58,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Pairwise correlation")
    ax.set_title(
        r"Initialization stability at $\rho=0.50$"
    )
    ax.grid(axis="y", alpha=0.25)

    for index, value in enumerate(means):
        ax.text(
            index,
            min(value + stds[index] + 0.035, 1.02),
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    fig.tight_layout()
    fig.savefig(
        output_dir / "initialization_stability.svg",
        format="svg",
        bbox_inches="tight",
    )
    fig.savefig(
        output_dir / "initialization_stability.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def build_assessment(
    target_summary: pd.Series,
) -> str:
    checks = {
        "L trend correlation": (
            target_summary["L_Correlation_Mean"]
            >= L_CORR_THRESHOLD
        ),
        "E temporal correlation": (
            target_summary["E_Correlation_Mean"]
            >= E_CORR_THRESHOLD
        ),
        "E variance recovery": (
            E_VAR_RATIO_MIN
            <= target_summary["E_VarianceRatio_Mean"]
            <= E_VAR_RATIO_MAX
        ),
        "A support F1": (
            target_summary["A_F1_Mean"]
            >= A_F1_THRESHOLD
        ),
        "A support IoU": (
            target_summary["A_IoU_Mean"]
            >= A_IOU_THRESHOLD
        ),
    }

    lines = [
        f"Script version: {SCRIPT_VERSION}",
        f"Fixed rho: {RHO:.2f}",
        "",
        "Acceptance checks:",
    ]

    for name, passed in checks.items():
        lines.append(
            f"  {'PASS' if passed else 'FAIL'} | {name}"
        )

    lines.extend([
        "",
        "Important interpretation:",
        (
            "This is empirical recoverability and initialization-stability "
            "evidence under the stated synthetic generative assumptions."
        ),
        (
            "It is not a proof of global mathematical uniqueness for arbitrary signals."
        ),
        (
            "A support metrics use top-K recovery, where K equals the known "
            "synthetic pulse-support size."
        ),
    ])

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a short smoke test with 50 optimization steps.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=DEFAULT_STEPS,
        help="Number of optimization steps per rho value.",
    )
    args = parser.parse_args()

    steps = 50 if args.quick else int(args.steps)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(f"Running {SCRIPT_VERSION}")
    print(
        "This script uses no industrial CSV and no prior result CSV.",
        flush=True,
    )

    cfg = base.Config()

    # Use the exact V27 decomposition regularization parameters.
    cfg.lambda_trend = float(base.CFG.lambda_trend)
    cfg.lambda_dist = float(base.CFG.lambda_dist)
    cfg.lambda_res = float(base.CFG.lambda_res)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}")

    (
        X_true,
        L_true,
        E_true,
        A_true,
        metadata,
    ) = build_batched_experiment()

    print(
        f"\nOptimizing joint decomposition for rho={RHO:.2f}",
        flush=True,
    )

    optimized = optimize_decomposition(
        X_np=X_true,
        rho=RHO,
        cfg=cfg,
        metadata=metadata,
        device=device,
        steps=steps,
        learning_rate=DEFAULT_LR,
    )

    all_runs = calculate_run_metrics(
        rho=RHO,
        X_true=X_true,
        L_true=L_true,
        E_true=E_true,
        A_true=A_true,
        optimized=optimized,
        metadata=metadata,
    )

    stability = calculate_initialization_stability(
        optimized,
        metadata,
    )

    summary = summarize_metrics(
        all_runs,
        {RHO: stability},
    )

    all_runs.to_csv(
        OUTPUT_DIR / "synthetic_all_runs.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary.to_csv(
        OUTPUT_DIR / "synthetic_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Fixed representative realization; no best-run selection.
    representative_index = metadata.index((42, 0))
    target_optimized = optimized

    representative = {
        "time": np.arange(SIGNAL_LENGTH),
        "X": X_true[representative_index],
        "L_true": L_true[representative_index],
        "E_true": E_true[representative_index],
        "A_true": A_true[representative_index],
        "L_hat": target_optimized[
            "L_hat"
        ][representative_index],
        "E_hat": target_optimized[
            "E_hat"
        ][representative_index],
        "A_hat": target_optimized[
            "A_hat"
        ][representative_index],
        "X_hat": target_optimized[
            "X_hat"
        ][representative_index],
    }

    representative_metrics = all_runs[
        (all_runs["Rho"] == RHO)
        & (all_runs["DataSeed"] == 42)
        & (all_runs["InitSeed"] == 0)
    ].iloc[0]

    pd.DataFrame(
        representative
    ).to_csv(
        OUTPUT_DIR
        / "synthetic_representative_series.csv",
        index=False,
        encoding="utf-8-sig",
    )

    save_recovery_figures(
        representative,
        representative_metrics,
        OUTPUT_DIR,
    )
    save_initialization_stability(
        stability,
        OUTPUT_DIR,
    )

    stability.to_csv(
        OUTPUT_DIR / "initialization_stability.csv",
        index=False,
        encoding="utf-8-sig",
    )

    target_summary = summary.iloc[0]

    assessment = build_assessment(
        target_summary
    )
    (
        OUTPUT_DIR
        / "experiment_assessment.txt"
    ).write_text(
        assessment,
        encoding="utf-8",
    )

    print("\nSummary:")
    with pd.option_context(
        "display.max_columns",
        None,
        "display.width",
        240,
    ):
        print(summary.to_string(index=False))

    print("\n" + assessment)
    print(
        f"\nOutputs saved to: {OUTPUT_DIR.resolve()}"
    )


if __name__ == "__main__":
    main()
