# -*- coding: utf-8 -*-
"""
MSDS-Net internal-validation sensitivity analysis for the remaining key
hyperparameters, using five random seeds for every training configuration.

This script does NOT search rho. It reads rho from
msds_net_930_full_ablation_v27.py and requires it to be 0.50.

Data protocol
-------------
Original 0%--55%  : internal training
Original 55%--70% : internal validation
Original 70%--100%: completely excluded

Formal sensitivity design
-------------------------
A. Training-sensitive loss weights:
   lambda_trend, lambda_dist, lambda_res, lambda_graph

   Each parameter has exactly three levels:
       lower / current / upper

   Each level is evaluated with five seeds.
   Only one parameter changes at a time. The shared current configuration is
   trained once and reused in all four sensitivity profiles.

   Unique training count:
       1 baseline configuration + 8 one-factor side configurations = 9
       9 configurations x 5 seeds = 45 training runs

B. Joint lambda confirmation:
   The script recommends one value for each lambda from the five-seed
   sensitivity results. If the resulting joint combination has not already
   been trained, it is automatically confirmed with five seeds.
   Maximum extra training count: 5.

C. Scoring-stage parameters, without retraining:
   graph_score_weight, threshold_quantile, residual weights

   Three levels are evaluated for each. A small 3x3x3 grid is evaluated from
   the saved five-seed model outputs. This does not retrain the network.

Required files in the same directory
------------------------------------
    msds_net_930_full_ablation_v27.py
    930T.csv
    930V.csv

Run
---
    python msds_net_930_internal_validation_remaining_hyperparameters_5seeds.py

Main outputs
------------
    msds_internal_validation_remaining_hyperparameters_5seeds/
        split_information.csv
        lambda_all_training_runs.csv
        lambda_sensitivity_summary.csv
        lambda_recommended_values.csv
        joint_lambda_confirmation_summary.csv
        posthoc_grid_summary.csv
        posthoc_one_factor_sensitivity_summary.csv
        selected_final_hyperparameters.csv
        selected_final_validation_summary.csv
        fig_remaining_hyperparameter_sensitivity.png/.pdf

Notes
-----
1. QUICK_CHECK must remain False for formal results.
2. The script supports interruption/resume.
3. The original final 30% test segment is never used.
4. The output is a validation-selected recommended configuration, not a
   mathematical guarantee of a global optimum.
"""

from __future__ import annotations

import gc
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

import msds_net_930_full_ablation_v27 as base

try:
    import matplotlib.pyplot as plt
    plt.switch_backend("Agg")
except Exception:
    import matplotlib.pyplot as plt


# ============================================================
# 1. Experiment configuration
# ============================================================

@dataclass
class ExperimentConfig:
    output_dir: str = "msds_internal_validation_remaining_hyperparameters_5seeds"

    seeds: Tuple[int, ...] = (42, 2024, 2025, 2026, 2027)

    # Ratios relative to the complete original sequence.
    temporary_train_ratio: float = 0.55
    reference_end_ratio: float = 0.70

    # Fixed validation anomaly set for all candidates and model seeds.
    data_seed: int = 42

    epochs: int = 30
    resume_completed_runs: bool = True

    # Stable-platform rule.
    # A candidate within 0.003 AdjF1 of the best is treated as near-best.
    adjf1_tolerance: float = 0.003
    far_tolerance: float = 0.005

    # Only for checking whether the script can run.
    # Formal experiments require False.
    quick_check: bool = False


ECFG = ExperimentConfig()


BASE_LAMBDAS: Dict[str, float] = {
    "lambda_trend": 1.75,
    "lambda_dist": 0.14,
    "lambda_res": 0.0008,
    "lambda_graph": 0.018,
}

LAMBDA_ORDER: Tuple[str, ...] = (
    "lambda_trend",
    "lambda_dist",
    "lambda_res",
    "lambda_graph",
)

# Exactly lower / current / upper, as requested.
LAMBDA_LEVELS: Dict[str, Tuple[float, float, float]] = {
    "lambda_trend": (1.00, 1.75, 2.50),
    "lambda_dist": (0.10, 0.14, 0.20),
    "lambda_res": (0.0004, 0.0008, 0.0012),
    "lambda_graph": (0.009, 0.018, 0.027),
}

CURRENT_GRAPH_SCORE_WEIGHT = 0.031
GRAPH_SCORE_WEIGHT_LEVELS: Tuple[float, float, float] = (0.015, 0.031, 0.050)

CURRENT_THRESHOLD_QUANTILE = 0.960
THRESHOLD_QUANTILE_LEVELS: Tuple[float, float, float] = (0.950, 0.960, 0.970)

CURRENT_THETA: Tuple[float, float, float, float, float] = (
    1.45, 0.70, 0.70, 1.35, 1.80
)


def theta_from_contrast(alpha: float) -> Tuple[float, float, float, float, float]:
    """
    Build lower/current/upper residual-weight contrast around equal weighting.

    theta(alpha) = 1 + alpha * (theta_current - 1)

    alpha=0.5: lower contrast
    alpha=1.0: current weights
    alpha=1.5: higher contrast
    """
    current = np.asarray(CURRENT_THETA, dtype=np.float64)
    theta = 1.0 + float(alpha) * (current - 1.0)
    if np.any(theta <= 0):
        raise ValueError("Residual weights must remain positive.")
    return tuple(float(x) for x in theta)


THETA_LEVELS: Dict[str, Tuple[float, float, float, float, float]] = {
    "LowerContrast": theta_from_contrast(0.5),
    "Current": theta_from_contrast(1.0),
    "HigherContrast": theta_from_contrast(1.5),
}
THETA_ALPHA: Dict[str, float] = {
    "LowerContrast": 0.5,
    "Current": 1.0,
    "HigherContrast": 1.5,
}


# ============================================================
# 2. Generic utilities
# ============================================================

def ensure_dir(path: str) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def safe_std(values: pd.Series) -> float:
    if len(values) <= 1:
        return 0.0
    return float(values.std(ddof=1))


def float_key(value: float) -> str:
    return format(float(value), ".12g").replace("-", "m").replace(".", "p")


def lambda_config_key(values: Dict[str, float]) -> str:
    return (
        "lt" + float_key(values["lambda_trend"])
        + "_ld" + float_key(values["lambda_dist"])
        + "_lr" + float_key(values["lambda_res"])
        + "_lg" + float_key(values["lambda_graph"])
    )


def run_key(seed: int, values: Dict[str, float]) -> str:
    return lambda_config_key(values) + "_seed" + str(int(seed))


def component_path(out_dir: Path, seed: int, values: Dict[str, float]) -> Path:
    return out_dir / "components" / ("components_" + run_key(seed, values) + ".npz")


def normalized_theta(theta: Tuple[float, ...]) -> np.ndarray:
    arr = np.asarray(theta, dtype=np.float64)
    total = float(arr.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Residual weights must have a positive finite sum.")
    return arr / total


def compose_score(
    r_all: np.ndarray,
    graph_score: np.ndarray,
    theta: Tuple[float, float, float, float, float],
    graph_weight: float,
) -> np.ndarray:
    theta_n = normalized_theta(theta)
    residual_score = np.sum(
        np.asarray(r_all, dtype=np.float64) * theta_n[None, :],
        axis=1,
    )
    return residual_score + float(graph_weight) * np.asarray(
        graph_score, dtype=np.float64
    )


def save_json(data: Any, path: Path) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def set_nonsearched_settings(cfg: base.Config) -> None:
    """
    Keep all non-searched settings fixed.

    rho is deliberately NOT assigned here. It is read from v27.
    """
    cfg.graph_score_weight = float(CURRENT_GRAPH_SCORE_WEIGHT)
    cfg.threshold_quantile = float(CURRENT_THRESHOLD_QUANTILE)
    cfg.subspace_theta = tuple(CURRENT_THETA)

    cfg.run_ablation = False
    cfg.make_threshold_sensitivity_figure = False
    cfg.show_figures = False
    cfg.save_figures = False

    base.CFG.graph_score_weight = float(CURRENT_GRAPH_SCORE_WEIGHT)
    base.CFG.threshold_quantile = float(CURRENT_THRESHOLD_QUANTILE)
    base.CFG.subspace_theta = tuple(CURRENT_THETA)


def apply_lambda_values(cfg: base.Config, values: Dict[str, float]) -> None:
    for name in LAMBDA_ORDER:
        setattr(cfg, name, float(values[name]))
        setattr(base.CFG, name, float(values[name]))


def load_run_cache(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if "RunKey" not in df.columns:
        return pd.DataFrame()
    return (
        df.drop_duplicates(subset=["RunKey"], keep="last")
        .reset_index(drop=True)
    )


def save_run_cache(df: pd.DataFrame, path: Path) -> None:
    if not df.empty:
        df = (
            df.drop_duplicates(subset=["RunKey"], keep="last")
            .sort_values(["ConfigKey", "Seed"])
            .reset_index(drop=True)
        )
    df.to_csv(path, index=False, encoding="utf-8-sig")


# ============================================================
# 3. Internal-validation data: 55% / 15%, final 30% excluded
# ============================================================

def prepare_internal_validation_data(
    cfg: base.Config,
    out_dir: Path,
) -> Dict[str, Any]:
    base.set_seed(ECFG.data_seed)

    raw_full = base.load_raw_inputs(cfg)
    full_n = len(raw_full)

    temporary_train_end = int(full_n * ECFG.temporary_train_ratio)
    reference_end = int(full_n * ECFG.reference_end_ratio)

    if not (0 < temporary_train_end < reference_end < full_n):
        raise ValueError("Invalid 55%/15%/30% split.")

    # Physically remove the original final 30%.
    raw_reference = (
        raw_full.iloc[:reference_end]
        .copy()
        .reset_index(drop=True)
    )
    reference_n = len(raw_reference)

    cfg.train_ratio = float(temporary_train_end / reference_n)
    base.CFG.train_ratio = cfg.train_ratio

    print("\n" + "=" * 82)
    print("INTERNAL VALIDATION SPLIT")
    print("=" * 82)
    print("Complete sequence                  :", full_n)
    print(f"Internal training (original 0-55%) : [0, {temporary_train_end})")
    print(
        f"Internal validation (55-70%)       : "
        f"[{temporary_train_end}, {reference_end})"
    )
    print(
        f"Final test excluded (70-100%)      : "
        f"[{reference_end}, {full_n})"
    )
    print("=" * 82 + "\n")

    pd.DataFrame(
        [
            {
                "Segment": "Internal training",
                "StartIndex": 0,
                "EndIndexExclusive": temporary_train_end,
                "OriginalRatioStart": 0.00,
                "OriginalRatioEnd": ECFG.temporary_train_ratio,
                "Used": True,
            },
            {
                "Segment": "Internal validation",
                "StartIndex": temporary_train_end,
                "EndIndexExclusive": reference_end,
                "OriginalRatioStart": ECFG.temporary_train_ratio,
                "OriginalRatioEnd": ECFG.reference_end_ratio,
                "Used": True,
            },
            {
                "Segment": "Final test",
                "StartIndex": reference_end,
                "EndIndexExclusive": full_n,
                "OriginalRatioStart": ECFG.reference_end_ratio,
                "OriginalRatioEnd": 1.00,
                "Used": False,
            },
        ]
    ).to_csv(
        out_dir / "split_information.csv",
        index=False,
        encoding="utf-8-sig",
    )

    feature_df, subspace_cols, feature_cols = base.add_engineered_features(
        raw_reference
    )

    scaled_df, scaler = base.scale_features(
        feature_df,
        feature_cols,
        temporary_train_end,
        scaler=None,
    )

    # The same injected validation events are reused by every parameter and seed.
    base.set_seed(ECFG.data_seed)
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

    if len(events_df) == 0:
        raise RuntimeError("No validation anomaly events were generated.")
    if int(events_df["start_idx"].min()) < temporary_train_end:
        raise RuntimeError(
            "A validation anomaly was injected into the internal training segment."
        )
    if bool(eval_mask[:temporary_train_end].any()):
        raise RuntimeError(
            "The controlled validation mask overlaps the internal training segment."
        )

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

    train_arrays = base.build_subspace_arrays(scaled_df, subspace_cols)
    validation_arrays = base.build_subspace_arrays(
        injected_scaled_df,
        subspace_cols,
    )

    return {
        "raw_reference": raw_reference,
        "feature_df": feature_df,
        "scaled_df": scaled_df,
        "injected_raw": injected_raw,
        "injected_scaled_df": injected_scaled_df,
        "labels": labels,
        "events_df": events_df,
        "eval_mask": eval_mask,
        "subspace_cols": subspace_cols,
        "feature_cols": feature_cols,
        "train_arrays": train_arrays,
        "validation_arrays": validation_arrays,
        "temporary_train_end": temporary_train_end,
        "reference_end": reference_end,
        "reference_n": reference_n,
        "full_n": full_n,
    }


# ============================================================
# 4. One training run
# ============================================================

def train_one_configuration(
    seed: int,
    values: Dict[str, float],
    config_label: str,
    cfg: base.Config,
    device: torch.device,
    data: Dict[str, Any],
    epochs: int,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    set_nonsearched_settings(cfg)
    apply_lambda_values(cfg, values)

    cfg.seed = int(seed)
    base.CFG.seed = int(seed)
    base.set_seed(int(seed))

    model, _ = base.make_model_for_variant(
        "FULL",
        data["subspace_cols"],
        data["feature_cols"],
        cfg,
        device,
    )

    train_loader, validation_loader, train_score_loader = (
        base.build_loaders_for_arrays(
            data["train_arrays"],
            data["validation_arrays"],
            data["temporary_train_end"],
            cfg,
            device,
        )
    )

    title = config_label + " | seed=" + str(int(seed))
    base.train_model(
        model,
        train_loader,
        cfg,
        device,
        epochs=epochs,
        title=title,
    )

    train_result = base.aggregate_scores(
        model,
        train_score_loader,
        n_points=data["reference_n"],
        cfg=cfg,
        device=device,
        collect_components=False,
    )

    validation_result = base.aggregate_scores(
        model,
        validation_loader,
        n_points=data["reference_n"],
        cfg=cfg,
        device=device,
        collect_components=False,
    )

    # Formal lambda sensitivity is evaluated with the current scoring settings.
    train_score = compose_score(
        train_result["r_all"],
        train_result["graph_score"],
        CURRENT_THETA,
        CURRENT_GRAPH_SCORE_WEIGHT,
    )
    validation_score = compose_score(
        validation_result["r_all"],
        validation_result["graph_score"],
        CURRENT_THETA,
        CURRENT_GRAPH_SCORE_WEIGHT,
    )

    threshold = base.choose_threshold(
        train_score[: data["temporary_train_end"]],
        CURRENT_THRESHOLD_QUANTILE,
    )

    metrics = base.compute_event_adjusted_metrics(
        data["labels"],
        validation_score,
        threshold,
        data["events_df"],
        data["eval_mask"],
    )

    row: Dict[str, Any] = {
        "RunKey": run_key(seed, values),
        "ConfigKey": lambda_config_key(values),
        "ConfigLabel": config_label,
        "Seed": int(seed),
        "Epochs": int(epochs),
        "RhoReadFromV27": float(cfg.a_residual_mix),
        "lambda_trend": float(values["lambda_trend"]),
        "lambda_dist": float(values["lambda_dist"]),
        "lambda_res": float(values["lambda_res"]),
        "lambda_graph": float(values["lambda_graph"]),
        "GraphScoreWeightUsed": float(CURRENT_GRAPH_SCORE_WEIGHT),
        "ThresholdQuantileUsed": float(CURRENT_THRESHOLD_QUANTILE),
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
    }

    outputs = {
        "train_r_all": np.asarray(
            train_result["r_all"], dtype=np.float32
        ),
        "train_graph_score": np.asarray(
            train_result["graph_score"], dtype=np.float32
        ),
        "validation_r_all": np.asarray(
            validation_result["r_all"], dtype=np.float32
        ),
        "validation_graph_score": np.asarray(
            validation_result["graph_score"], dtype=np.float32
        ),
    }

    print(
        "[%s] FAR=%.4f | AdjP=%.4f | AdjR=%.4f | AdjF1=%.4f"
        % (
            title,
            row["FAR"],
            row["AdjPrecision"],
            row["AdjRecall"],
            row["AdjF1"],
        ),
        flush=True,
    )

    del model, train_loader, validation_loader, train_score_loader
    del train_result, validation_result
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return row, outputs


def get_or_run_configuration(
    seed: int,
    values: Dict[str, float],
    config_label: str,
    cfg: base.Config,
    device: torch.device,
    data: Dict[str, Any],
    run_cache: pd.DataFrame,
    run_cache_path: Path,
    out_dir: Path,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    key = run_key(seed, values)
    comp_path = component_path(out_dir, seed, values)

    if ECFG.resume_completed_runs and not run_cache.empty:
        matched = run_cache[run_cache["RunKey"] == key]
        if not matched.empty and comp_path.exists():
            print("Skip cached run:", key)
            return matched.iloc[-1].to_dict(), run_cache

    epochs = 2 if ECFG.quick_check else ECFG.epochs
    row, outputs = train_one_configuration(
        seed=seed,
        values=values,
        config_label=config_label,
        cfg=cfg,
        device=device,
        data=data,
        epochs=epochs,
    )

    comp_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        comp_path,
        train_r_all=outputs["train_r_all"],
        train_graph_score=outputs["train_graph_score"],
        validation_r_all=outputs["validation_r_all"],
        validation_graph_score=outputs["validation_graph_score"],
        lambda_trend=np.asarray(
            [values["lambda_trend"]], dtype=np.float64
        ),
        lambda_dist=np.asarray(
            [values["lambda_dist"]], dtype=np.float64
        ),
        lambda_res=np.asarray(
            [values["lambda_res"]], dtype=np.float64
        ),
        lambda_graph=np.asarray(
            [values["lambda_graph"]], dtype=np.float64
        ),
        seed=np.asarray([seed], dtype=np.int64),
    )

    run_cache = pd.concat(
        [run_cache, pd.DataFrame([row])],
        ignore_index=True,
    )
    save_run_cache(run_cache, run_cache_path)
    return row, run_cache


def load_components(
    out_dir: Path,
    seed: int,
    values: Dict[str, float],
) -> Dict[str, np.ndarray]:
    path = component_path(out_dir, seed, values)
    if not path.exists():
        raise FileNotFoundError("Missing component cache: " + str(path))
    loaded = np.load(path)
    return {name: loaded[name] for name in loaded.files}


# ============================================================
# 5. Formal five-seed one-factor lambda sensitivity
# ============================================================

def build_unique_training_configurations() -> Dict[str, Dict[str, float]]:
    configurations: Dict[str, Dict[str, float]] = {
        "BASELINE": dict(BASE_LAMBDAS),
    }

    for parameter in LAMBDA_ORDER:
        lower, current, upper = LAMBDA_LEVELS[parameter]

        if not np.isclose(current, BASE_LAMBDAS[parameter]):
            raise ValueError(
                parameter + " current value does not match BASE_LAMBDAS."
            )

        low_values = dict(BASE_LAMBDAS)
        low_values[parameter] = float(lower)
        configurations[parameter + "_LOW"] = low_values

        high_values = dict(BASE_LAMBDAS)
        high_values[parameter] = float(upper)
        configurations[parameter + "_HIGH"] = high_values

    return configurations


def run_formal_lambda_sensitivity(
    cfg: base.Config,
    device: torch.device,
    data: Dict[str, Any],
    out_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    run_cache_path = out_dir / "lambda_all_training_runs.csv"
    run_cache = load_run_cache(run_cache_path)

    configurations = build_unique_training_configurations()
    seeds = (42,) if ECFG.quick_check else ECFG.seeds

    print("\n" + "=" * 82)
    print("FORMAL LAMBDA SENSITIVITY")
    print("=" * 82)
    print("Unique configurations:", len(configurations))
    print("Seeds per configuration:", len(seeds))
    print(
        "Planned training runs:",
        len(configurations) * len(seeds),
    )
    print("=" * 82 + "\n")

    for config_label, values in configurations.items():
        for seed in seeds:
            _, run_cache = get_or_run_configuration(
                seed=int(seed),
                values=values,
                config_label=config_label,
                cfg=cfg,
                device=device,
                data=data,
                run_cache=run_cache,
                run_cache_path=run_cache_path,
                out_dir=out_dir,
            )

    save_run_cache(run_cache, run_cache_path)

    long_rows: List[Dict[str, Any]] = []

    for parameter in LAMBDA_ORDER:
        lower, current, upper = LAMBDA_LEVELS[parameter]
        level_items = [
            ("Lower", float(lower), parameter + "_LOW"),
            ("Current", float(current), "BASELINE"),
            ("Upper", float(upper), parameter + "_HIGH"),
        ]

        for level_name, candidate_value, config_label in level_items:
            config_values = dict(BASE_LAMBDAS)
            config_values[parameter] = candidate_value
            config_key = lambda_config_key(config_values)

            subset = run_cache[
                run_cache["ConfigKey"] == config_key
            ].copy()

            for _, row in subset.iterrows():
                item = row.to_dict()
                item["Parameter"] = parameter
                item["Level"] = level_name
                item["CandidateValue"] = candidate_value
                long_rows.append(item)

    long_df = pd.DataFrame(long_rows)
    long_df.to_csv(
        out_dir / "lambda_sensitivity_all_seed_results_long.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary_rows: List[Dict[str, Any]] = []
    group_cols = ["Parameter", "Level", "CandidateValue"]

    for keys, group in long_df.groupby(group_cols, sort=False):
        parameter, level_name, candidate_value = keys
        item: Dict[str, Any] = {
            "Parameter": parameter,
            "Level": level_name,
            "CandidateValue": float(candidate_value),
            "Runs": int(len(group)),
        }
        for metric in [
            "FAR",
            "AdjPrecision",
            "AdjRecall",
            "AdjF1",
            "Threshold",
        ]:
            item[metric + "_mean"] = float(group[metric].mean())
            item[metric + "_std"] = safe_std(group[metric])
        summary_rows.append(item)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(
        out_dir / "lambda_sensitivity_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    selection_rows: List[Dict[str, Any]] = []

    for parameter in LAMBDA_ORDER:
        d = (
            summary[summary["Parameter"] == parameter]
            .copy()
            .sort_values("CandidateValue")
        )

        best_f1 = float(d["AdjF1_mean"].max())
        near = d[
            d["AdjF1_mean"] >= best_f1 - ECFG.adjf1_tolerance
        ].copy()

        min_far = float(near["FAR_mean"].min())
        near = near[
            near["FAR_mean"] <= min_far + ECFG.far_tolerance
        ].copy()

        current_value = float(BASE_LAMBDAS[parameter])
        near["IsCurrent"] = np.isclose(
            near["CandidateValue"],
            current_value,
        ).astype(int)
        span = max(
            float(d["CandidateValue"].max() - d["CandidateValue"].min()),
            1e-12,
        )
        near["DistanceToCurrent"] = (
            np.abs(near["CandidateValue"] - current_value) / span
        )

        # Prefer the current value when it lies on the near-best stable platform.
        # Otherwise prefer lower FAR, lower AdjF1 std, then closeness to current.
        near = near.sort_values(
            [
                "IsCurrent",
                "FAR_mean",
                "AdjF1_std",
                "DistanceToCurrent",
                "AdjF1_mean",
            ],
            ascending=[False, True, True, True, False],
        )
        selected = near.iloc[0]

        selection_rows.append(
            {
                "Parameter": parameter,
                "CurrentValue": current_value,
                "RecommendedValue": float(selected["CandidateValue"]),
                "RecommendedLevel": str(selected["Level"]),
                "AdjF1_mean": float(selected["AdjF1_mean"]),
                "AdjF1_std": float(selected["AdjF1_std"]),
                "FAR_mean": float(selected["FAR_mean"]),
                "BestAdjF1_meanAmongThree": best_f1,
                "WithinStablePlatform": bool(
                    float(selected["AdjF1_mean"])
                    >= best_f1 - ECFG.adjf1_tolerance
                ),
            }
        )

    selections = pd.DataFrame(selection_rows)
    selections.to_csv(
        out_dir / "lambda_recommended_values.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\nLambda sensitivity summary:")
    print(summary.to_string(index=False))
    print("\nRecommended lambda values:")
    print(selections.to_string(index=False))

    return run_cache, summary, selections


# ============================================================
# 6. Joint lambda confirmation with five seeds
# ============================================================

def build_joint_lambda_values(
    selections: pd.DataFrame,
) -> Dict[str, float]:
    values = dict(BASE_LAMBDAS)
    for _, row in selections.iterrows():
        values[str(row["Parameter"])] = float(row["RecommendedValue"])
    return values


def confirm_joint_lambda_configuration(
    joint_values: Dict[str, float],
    cfg: base.Config,
    device: torch.device,
    data: Dict[str, Any],
    out_dir: Path,
    run_cache: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    run_cache_path = out_dir / "lambda_all_training_runs.csv"
    seeds = (42,) if ECFG.quick_check else ECFG.seeds

    for seed in seeds:
        _, run_cache = get_or_run_configuration(
            seed=int(seed),
            values=joint_values,
            config_label="JOINT_RECOMMENDED",
            cfg=cfg,
            device=device,
            data=data,
            run_cache=run_cache,
            run_cache_path=run_cache_path,
            out_dir=out_dir,
        )

    key = lambda_config_key(joint_values)
    runs = (
        run_cache[run_cache["ConfigKey"] == key]
        .copy()
        .sort_values("Seed")
    )

    runs.to_csv(
        out_dir / "joint_lambda_confirmation_runs.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary_rows: List[Dict[str, Any]] = []
    for metric in ["FAR", "AdjPrecision", "AdjRecall", "AdjF1", "Threshold"]:
        summary_rows.append(
            {
                "Metric": metric,
                "Mean": float(runs[metric].mean()),
                "Std": safe_std(runs[metric]),
                "Min": float(runs[metric].min()),
                "Max": float(runs[metric].max()),
                "Mean±Std": "%.4f ± %.4f"
                % (
                    float(runs[metric].mean()),
                    safe_std(runs[metric]),
                ),
            }
        )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(
        out_dir / "joint_lambda_confirmation_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame([joint_values]).to_csv(
        out_dir / "joint_recommended_lambda_configuration.csv",
        index=False,
        encoding="utf-8-sig",
    )

    return run_cache, summary


# ============================================================
# 7. Three-level post-hoc scoring sensitivity, no retraining
# ============================================================

def summarize_metric_groups(
    all_runs: pd.DataFrame,
    group_cols: List[str],
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []

    for keys, group in all_runs.groupby(group_cols, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        item: Dict[str, Any] = dict(zip(group_cols, keys))
        item["Runs"] = int(len(group))
        for metric in [
            "FAR",
            "AdjPrecision",
            "AdjRecall",
            "AdjF1",
            "Threshold",
        ]:
            item[metric + "_mean"] = float(group[metric].mean())
            item[metric + "_std"] = safe_std(group[metric])
        rows.append(item)

    return pd.DataFrame(rows)


def evaluate_posthoc_grid(
    joint_values: Dict[str, float],
    data: Dict[str, Any],
    out_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    seeds = (42,) if ECFG.quick_check else ECFG.seeds
    rows: List[Dict[str, Any]] = []

    for seed in seeds:
        comp = load_components(
            out_dir=out_dir,
            seed=int(seed),
            values=joint_values,
        )

        for theta_name, theta in THETA_LEVELS.items():
            for graph_weight in GRAPH_SCORE_WEIGHT_LEVELS:
                train_score = compose_score(
                    comp["train_r_all"],
                    comp["train_graph_score"],
                    theta,
                    graph_weight,
                )
                validation_score = compose_score(
                    comp["validation_r_all"],
                    comp["validation_graph_score"],
                    theta,
                    graph_weight,
                )

                for quantile in THRESHOLD_QUANTILE_LEVELS:
                    threshold = base.choose_threshold(
                        train_score[: data["temporary_train_end"]],
                        quantile,
                    )
                    metrics = base.compute_event_adjusted_metrics(
                        data["labels"],
                        validation_score,
                        threshold,
                        data["events_df"],
                        data["eval_mask"],
                    )

                    rows.append(
                        {
                            "Seed": int(seed),
                            "ThetaName": theta_name,
                            "ThetaAlpha": float(THETA_ALPHA[theta_name]),
                            "Theta_T": float(theta[0]),
                            "Theta_U": float(theta[1]),
                            "Theta_I": float(theta[2]),
                            "Theta_B": float(theta[3]),
                            "Theta_ET": float(theta[4]),
                            "GraphScoreWeight": float(graph_weight),
                            "ThresholdQuantile": float(quantile),
                            "FAR": float(metrics["FAR"]),
                            "AdjPrecision": float(metrics["AdjPrecision"]),
                            "AdjRecall": float(metrics["AdjRecall"]),
                            "AdjF1": float(metrics["AdjF1"]),
                            "Threshold": float(threshold),
                        }
                    )

    all_runs = pd.DataFrame(rows)
    all_runs.to_csv(
        out_dir / "posthoc_grid_all_seed_results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    group_cols = [
        "ThetaName",
        "ThetaAlpha",
        "Theta_T",
        "Theta_U",
        "Theta_I",
        "Theta_B",
        "Theta_ET",
        "GraphScoreWeight",
        "ThresholdQuantile",
    ]
    summary = summarize_metric_groups(all_runs, group_cols)
    summary.to_csv(
        out_dir / "posthoc_grid_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    best_f1 = float(summary["AdjF1_mean"].max())
    near = summary[
        summary["AdjF1_mean"] >= best_f1 - ECFG.adjf1_tolerance
    ].copy()

    min_far = float(near["FAR_mean"].min())
    near = near[
        near["FAR_mean"] <= min_far + ECFG.far_tolerance
    ].copy()

    gw_span = max(
        max(GRAPH_SCORE_WEIGHT_LEVELS)
        - min(GRAPH_SCORE_WEIGHT_LEVELS),
        1e-12,
    )
    q_span = max(
        max(THRESHOLD_QUANTILE_LEVELS)
        - min(THRESHOLD_QUANTILE_LEVELS),
        1e-12,
    )

    near["DistanceToCurrent"] = (
        np.abs(
            near["GraphScoreWeight"] - CURRENT_GRAPH_SCORE_WEIGHT
        )
        / gw_span
        + np.abs(
            near["ThresholdQuantile"] - CURRENT_THRESHOLD_QUANTILE
        )
        / q_span
        + np.abs(near["ThetaAlpha"] - 1.0)
    )

    near["IsFullyCurrent"] = (
        np.isclose(
            near["GraphScoreWeight"],
            CURRENT_GRAPH_SCORE_WEIGHT,
        )
        & np.isclose(
            near["ThresholdQuantile"],
            CURRENT_THRESHOLD_QUANTILE,
        )
        & np.isclose(near["ThetaAlpha"], 1.0)
    ).astype(int)

    near = near.sort_values(
        [
            "IsFullyCurrent",
            "FAR_mean",
            "AdjF1_std",
            "DistanceToCurrent",
            "AdjF1_mean",
        ],
        ascending=[False, True, True, True, False],
    )

    selected = near.iloc[0]
    pd.DataFrame([selected]).to_csv(
        out_dir / "selected_posthoc_configuration.csv",
        index=False,
        encoding="utf-8-sig",
    )

    return all_runs, summary, selected


def build_posthoc_one_factor_profiles(
    all_runs: pd.DataFrame,
    out_dir: Path,
) -> pd.DataFrame:
    profile_frames: List[pd.DataFrame] = []

    # theta_g varies, other scoring parameters stay current.
    graph_profile = all_runs[
        (all_runs["ThetaName"] == "Current")
        & np.isclose(
            all_runs["ThresholdQuantile"],
            CURRENT_THRESHOLD_QUANTILE,
        )
    ].copy()
    graph_profile["Parameter"] = "graph_score_weight"
    graph_profile["LevelValue"] = graph_profile["GraphScoreWeight"]
    profile_frames.append(graph_profile)

    # threshold quantile varies, other scoring parameters stay current.
    threshold_profile = all_runs[
        (all_runs["ThetaName"] == "Current")
        & np.isclose(
            all_runs["GraphScoreWeight"],
            CURRENT_GRAPH_SCORE_WEIGHT,
        )
    ].copy()
    threshold_profile["Parameter"] = "threshold_quantile"
    threshold_profile["LevelValue"] = threshold_profile[
        "ThresholdQuantile"
    ]
    profile_frames.append(threshold_profile)

    # residual-weight contrast varies, other scoring parameters stay current.
    theta_profile = all_runs[
        np.isclose(
            all_runs["GraphScoreWeight"],
            CURRENT_GRAPH_SCORE_WEIGHT,
        )
        & np.isclose(
            all_runs["ThresholdQuantile"],
            CURRENT_THRESHOLD_QUANTILE,
        )
    ].copy()
    theta_profile["Parameter"] = "residual_weight_contrast"
    theta_profile["LevelValue"] = theta_profile["ThetaAlpha"]
    profile_frames.append(theta_profile)

    profiles = pd.concat(profile_frames, ignore_index=True)
    profiles.to_csv(
        out_dir / "posthoc_one_factor_all_seed_results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary = summarize_metric_groups(
        profiles,
        ["Parameter", "LevelValue"],
    )
    summary.to_csv(
        out_dir / "posthoc_one_factor_sensitivity_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return summary


# ============================================================
# 8. Final selected configuration and figures
# ============================================================

def save_final_outputs(
    joint_values: Dict[str, float],
    posthoc_all_runs: pd.DataFrame,
    selected_posthoc: pd.Series,
    cfg: base.Config,
    out_dir: Path,
) -> None:
    theta_name = str(selected_posthoc["ThetaName"])
    theta = THETA_LEVELS[theta_name]

    mask = (
        (posthoc_all_runs["ThetaName"] == theta_name)
        & np.isclose(
            posthoc_all_runs["GraphScoreWeight"],
            float(selected_posthoc["GraphScoreWeight"]),
        )
        & np.isclose(
            posthoc_all_runs["ThresholdQuantile"],
            float(selected_posthoc["ThresholdQuantile"]),
        )
    )
    selected_runs = (
        posthoc_all_runs[mask]
        .copy()
        .sort_values("Seed")
    )

    selected_runs.to_csv(
        out_dir / "selected_final_validation_runs.csv",
        index=False,
        encoding="utf-8-sig",
    )

    metric_rows: List[Dict[str, Any]] = []
    for metric in ["FAR", "AdjPrecision", "AdjRecall", "AdjF1"]:
        metric_rows.append(
            {
                "Metric": metric,
                "Mean": float(selected_runs[metric].mean()),
                "Std": safe_std(selected_runs[metric]),
                "Min": float(selected_runs[metric].min()),
                "Max": float(selected_runs[metric].max()),
                "Mean±Std": "%.4f ± %.4f"
                % (
                    float(selected_runs[metric].mean()),
                    safe_std(selected_runs[metric]),
                ),
            }
        )

    metric_summary = pd.DataFrame(metric_rows)
    metric_summary.to_csv(
        out_dir / "selected_final_validation_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    final_parameters = {
        "rho_read_from_v27_not_searched": float(cfg.a_residual_mix),
        "lambda_trend": float(joint_values["lambda_trend"]),
        "lambda_dist": float(joint_values["lambda_dist"]),
        "lambda_res": float(joint_values["lambda_res"]),
        "lambda_graph": float(joint_values["lambda_graph"]),
        "graph_score_weight": float(
            selected_posthoc["GraphScoreWeight"]
        ),
        "threshold_quantile": float(
            selected_posthoc["ThresholdQuantile"]
        ),
        "theta_level": theta_name,
        "theta_contrast_alpha": float(THETA_ALPHA[theta_name]),
        "theta_T": float(theta[0]),
        "theta_U": float(theta[1]),
        "theta_I": float(theta[2]),
        "theta_B": float(theta[3]),
        "theta_ET": float(theta[4]),
    }

    pd.DataFrame([final_parameters]).to_csv(
        out_dir / "selected_final_hyperparameters.csv",
        index=False,
        encoding="utf-8-sig",
    )
    save_json(
        final_parameters,
        out_dir / "selected_final_hyperparameters.json",
    )

    print("\n" + "=" * 82)
    print("VALIDATION-SELECTED RECOMMENDED HYPERPARAMETERS")
    print("=" * 82)
    for key, value in final_parameters.items():
        print("%-36s : %s" % (key, value))
    print("\nFive-seed internal-validation summary:")
    print(metric_summary.to_string(index=False))
    print("=" * 82)


def save_sensitivity_figure(
    lambda_summary: pd.DataFrame,
    posthoc_profile_summary: pd.DataFrame,
    out_dir: Path,
) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(14.0, 7.2))
    axes = axes.ravel()

    panel_index = 0

    for parameter in LAMBDA_ORDER:
        ax = axes[panel_index]
        panel_index += 1

        d = (
            lambda_summary[
                lambda_summary["Parameter"] == parameter
            ]
            .copy()
            .sort_values("CandidateValue")
        )
        ax.errorbar(
            d["CandidateValue"],
            d["AdjF1_mean"],
            yerr=d["AdjF1_std"],
            marker="o",
            capsize=3,
        )
        ax.set_xlabel(parameter)
        ax.set_ylabel("Validation AdjF1")
        ax.grid(axis="y", alpha=0.25)

    posthoc_panels = [
        ("graph_score_weight", r"Graph score weight $\theta_g$"),
        ("threshold_quantile", "Threshold quantile"),
        (
            "residual_weight_contrast",
            r"Residual-weight contrast $\alpha$",
        ),
    ]

    for parameter, x_label in posthoc_panels:
        ax = axes[panel_index]
        panel_index += 1

        d = (
            posthoc_profile_summary[
                posthoc_profile_summary["Parameter"] == parameter
            ]
            .copy()
            .sort_values("LevelValue")
        )
        ax.errorbar(
            d["LevelValue"],
            d["AdjF1_mean"],
            yerr=d["AdjF1_std"],
            marker="o",
            capsize=3,
        )
        ax.set_xlabel(x_label)
        ax.set_ylabel("Validation AdjF1")
        ax.grid(axis="y", alpha=0.25)

    while panel_index < len(axes):
        axes[panel_index].axis("off")
        panel_index += 1

    fig.tight_layout()
    fig.savefig(
        out_dir / "fig_remaining_hyperparameter_sensitivity.png",
        dpi=300,
        bbox_inches="tight",
    )
    fig.savefig(
        out_dir / "fig_remaining_hyperparameter_sensitivity.pdf",
        bbox_inches="tight",
    )
    plt.close(fig)


def save_experiment_plan(out_dir: Path) -> None:
    rows: List[Dict[str, Any]] = []

    for parameter in LAMBDA_ORDER:
        lower, current, upper = LAMBDA_LEVELS[parameter]
        rows.append(
            {
                "Parameter": parameter,
                "Levels": "%s, %s, %s" % (lower, current, upper),
                "Seeds": ", ".join(str(x) for x in ECFG.seeds),
                "RetrainingRequired": True,
                "Design": "One-factor-at-a-time",
            }
        )

    rows.extend(
        [
            {
                "Parameter": "graph_score_weight",
                "Levels": ", ".join(
                    str(x) for x in GRAPH_SCORE_WEIGHT_LEVELS
                ),
                "Seeds": ", ".join(str(x) for x in ECFG.seeds),
                "RetrainingRequired": False,
                "Design": "Post-hoc from saved outputs",
            },
            {
                "Parameter": "threshold_quantile",
                "Levels": ", ".join(
                    str(x) for x in THRESHOLD_QUANTILE_LEVELS
                ),
                "Seeds": ", ".join(str(x) for x in ECFG.seeds),
                "RetrainingRequired": False,
                "Design": "Post-hoc from saved outputs",
            },
            {
                "Parameter": "residual_weight_contrast",
                "Levels": "0.5, 1.0, 1.5",
                "Seeds": ", ".join(str(x) for x in ECFG.seeds),
                "RetrainingRequired": False,
                "Design": "Post-hoc from saved outputs",
            },
        ]
    )

    pd.DataFrame(rows).to_csv(
        out_dir / "experiment_plan.csv",
        index=False,
        encoding="utf-8-sig",
    )


# ============================================================
# 9. Main
# ============================================================

def main() -> None:
    out_dir = ensure_dir(ECFG.output_dir)
    (out_dir / "components").mkdir(parents=True, exist_ok=True)
    save_experiment_plan(out_dir)

    cfg = base.CFG
    set_nonsearched_settings(cfg)
    cfg.output_dir = ECFG.output_dir

    # rho is not searched here. This safety check prevents accidental use of
    # the old 0.93 setting.
    if not np.isclose(float(cfg.a_residual_mix), 0.50, atol=1e-12):
        raise RuntimeError(
            "The imported v27 file does not use rho=0.50. "
            "Please change a_residual_mix to 0.50 in "
            "msds_net_930_full_ablation_v27.py before running this script."
        )

    if ECFG.quick_check:
        print(
            "QUICK_CHECK=True: only seed=42 and 2 epochs are used. "
            "Do not use these outputs in the paper."
        )

    device = base.get_training_device(cfg)
    data = prepare_internal_validation_data(cfg, out_dir)

    # Stage A: 45 formal training runs.
    run_cache, lambda_summary, lambda_selections = (
        run_formal_lambda_sensitivity(
            cfg=cfg,
            device=device,
            data=data,
            out_dir=out_dir,
        )
    )

    # Stage B: confirm the joint lambda recommendation with five seeds.
    joint_values = build_joint_lambda_values(lambda_selections)
    run_cache, joint_summary = confirm_joint_lambda_configuration(
        joint_values=joint_values,
        cfg=cfg,
        device=device,
        data=data,
        out_dir=out_dir,
        run_cache=run_cache,
    )

    # Stage C: three-level scoring-parameter grid, without retraining.
    posthoc_all_runs, posthoc_summary, selected_posthoc = (
        evaluate_posthoc_grid(
            joint_values=joint_values,
            data=data,
            out_dir=out_dir,
        )
    )

    posthoc_profile_summary = build_posthoc_one_factor_profiles(
        all_runs=posthoc_all_runs,
        out_dir=out_dir,
    )

    save_final_outputs(
        joint_values=joint_values,
        posthoc_all_runs=posthoc_all_runs,
        selected_posthoc=selected_posthoc,
        cfg=cfg,
        out_dir=out_dir,
    )

    save_sensitivity_figure(
        lambda_summary=lambda_summary,
        posthoc_profile_summary=posthoc_profile_summary,
        out_dir=out_dir,
    )

    print("\nAll outputs saved to:")
    print(out_dir.resolve())
    print("\nThe original final 30% test segment was never used.")
    print("rho was read from v27 and was not searched.")
    print(
        "Review selected_final_hyperparameters.csv before rerunning "
        "the final 70/30 Ours and ablation experiments."
    )


if __name__ == "__main__":
    main()
