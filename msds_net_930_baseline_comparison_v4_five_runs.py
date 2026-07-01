# -*- coding: utf-8 -*-
"""
Baseline comparison for MSDS-Net electro-thermal anomaly detection.

Clean V4: five-run baseline comparison built directly from the V3 script.

Save this file in the same folder as:
    msds_net_930_full_ablation_v27.py
    930T.csv
    930V.csv

Run:
    python msds_net_930_baseline_comparison_v4_five_runs.py

Outputs:
    msds_baseline_outputs_5runs/baseline_comparison_all_runs.csv
    msds_baseline_outputs_5runs/baseline_comparison_summary.csv
    msds_baseline_outputs_5runs/baseline_comparison_paper_table.csv
    msds_baseline_outputs_5runs/baseline_comparison_paper_rows.tex
    msds_baseline_outputs_5runs/baseline_event_level_all_runs.csv
    msds_baseline_outputs_5runs/fig_baseline_adjf1_rose_mean.png

Note:
    Deep baselines here are compact re-implementations for controlled comparison under
    the same data split, anomaly injection, threshold rule, and event-adjusted metrics.
    If you need exact reproduction of a specific paper, replace the corresponding class
    with the official implementation while keeping the same evaluation functions.
"""

import os
import math
import random
import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Sequence

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

import matplotlib
import matplotlib.pyplot as plt

# Import your current MSDS-Net script. Keep this baseline script in the same directory.
import msds_net_930_full_ablation_v27 as base


# =========================
# 1. Baseline configuration
# =========================

@dataclass
class BaselineConfig:
    output_dir: str = "msds_baseline_outputs_5runs"

    # Five seeds already used for MSDS-Net. Keep exactly the same seeds for every method.
    seeds: Tuple[int, ...] = (42, 2024, 2025, 2026, 2027)

    # The data split, scaler and injected anomaly events must remain fixed across runs.
    # Only model initialization, minibatch order and stochastic training change with run_seed.
    data_seed: int = 42

    baseline_epochs: int = 30
    baseline_batch_size: int = 128
    baseline_lr: float = 1e-3
    baseline_weight_decay: float = 1e-5
    hidden_dim: int = 64
    latent_dim: int = 32

    # Compact USAD setting. V2 used flat//4 (=210 for 60x14),
    # which made USAD over-capacitated relative to the other lightweight baselines.
    usad_bottleneck: int = 32
    transformer_heads: int = 4
    transformer_layers: int = 2
    dropout: float = 0.10

    # DCdetector-style compact implementation.
    dcd_temperature: float = 0.20
    dcd_scales: Tuple[int, ...] = (3, 5, 9)

    # ImDiffusion-style compact implementation.
    # Small diffusion step count is used because every baseline is trained five times.
    imdiff_steps: int = 8
    imdiff_mask_gap: int = 4
    imdiff_score_offsets: int = 4

    # Standard deviation in the paper table: sample standard deviation (ddof=1).
    std_ddof: int = 1

    # Save point-wise score files for every method and seed. Disable to reduce disk usage.
    save_each_run_scores: bool = False

    # Restart-safe execution. Completed method-seed pairs in all-runs CSV are skipped.
    resume_completed_runs: bool = True

    # Optional subset for debugging, e.g. ("PCA", "DCdetector", "ImDiffusion").
    # None means all methods.
    methods_to_run: Optional[Tuple[str, ...]] = None

    # Use the same event-level metric setting as the ablation experiment.
    use_same_threshold_quantile_as_full: bool = True


BCFG = BaselineConfig()


# =========================
# 2. Utilities
# =========================

def ensure_dir(path: str) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


class PlainWindowDataset(Dataset):
    def __init__(self, x: np.ndarray, starts: np.ndarray, seq_len: int) -> None:
        self.x = x.astype(np.float32)
        self.starts = starts.astype(np.int64)
        self.seq_len = int(seq_len)

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int):
        s = int(self.starts[idx])
        return torch.tensor(self.x[s:s + self.seq_len], dtype=torch.float32), torch.tensor(s, dtype=torch.long)


def make_plain_loaders(x_train_full: np.ndarray, x_eval_full: np.ndarray, train_end: int, cfg: base.Config, device: torch.device):
    train_starts = base.make_start_indices(len(x_train_full), cfg.seq_len, cfg.stride, end_limit=train_end)
    all_starts = base.make_start_indices(len(x_train_full), cfg.seq_len, cfg.stride, end_limit=None)

    g = torch.Generator()
    g.manual_seed(cfg.seed)

    train_loader = DataLoader(
        PlainWindowDataset(x_train_full, train_starts, cfg.seq_len),
        batch_size=BCFG.baseline_batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        generator=g,
    )
    eval_loader = DataLoader(
        PlainWindowDataset(x_eval_full, all_starts, cfg.seq_len),
        batch_size=BCFG.baseline_batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    train_eval_loader = DataLoader(
        PlainWindowDataset(x_train_full, all_starts, cfg.seq_len),
        batch_size=BCFG.baseline_batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    return train_loader, eval_loader, train_eval_loader


def point_metric_row(name: str, score: np.ndarray, train_score: np.ndarray, train_end: int,
                     labels: np.ndarray, events_df: pd.DataFrame, eval_mask: np.ndarray, cfg: base.Config) -> Dict[str, float]:
    threshold = base.choose_threshold(train_score[:train_end], cfg.threshold_quantile)
    met = base.compute_event_adjusted_metrics(labels, score, threshold, events_df, eval_mask)
    met["Variant"] = name
    met["Threshold"] = threshold
    met["EvalPoints"] = int(eval_mask.sum())
    return met


def safe_method_name(name: str) -> str:
    return name.replace("/", "_").replace(" ", "_")


def save_baseline_score_csv(out_dir: Path, name: str, seed: int, time: pd.Series, score: np.ndarray,
                            threshold: float, labels: np.ndarray) -> None:
    score_dir = ensure_dir(str(out_dir / "run_scores" / f"seed_{seed}"))
    df = pd.DataFrame({
        "time": time,
        "score": score,
        "threshold": threshold,
        "pred_anomaly": (score > threshold).astype(int),
        "label": labels.astype(int),
    })
    df.to_csv(score_dir / f"{safe_method_name(name)}_score.csv", index=False, encoding="utf-8-sig")


def save_event_metrics(name: str, seed: int, score: np.ndarray, threshold: float,
                       events_df: pd.DataFrame) -> List[Dict[str, float]]:
    rows = []
    pred = (score > threshold).astype(int)
    for _, row in events_df.iterrows():
        s, e = int(row["start_idx"]), int(row["end_idx"])
        rows.append({
            "Variant": name,
            "Seed": int(seed),
            "Event": row.get("short", ""),
            "Mechanism": row.get("mechanism", ""),
            "DetectionRatio": float(pred[s:e].mean()),
            "MeanScore": float(np.nanmean(score[s:e])),
            "MaxScore": float(np.nanmax(score[s:e])),
        })
    return rows


# =========================
# 3. Classical baselines
# =========================

def run_pca_baseline(x_train: np.ndarray, x_eval: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    pca = PCA(n_components=0.95, svd_solver="full")
    pca.fit(x_train)
    rec_train = pca.inverse_transform(pca.transform(x_train))
    rec_eval = pca.inverse_transform(pca.transform(x_eval))
    train_score = np.mean((x_train - rec_train) ** 2, axis=1)
    eval_score = np.mean((x_eval - rec_eval) ** 2, axis=1)
    return train_score, eval_score


def run_iforest_baseline(x_train: np.ndarray, x_eval: np.ndarray, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    model = IsolationForest(n_estimators=300, contamination="auto", random_state=seed, n_jobs=-1)
    model.fit(x_train)
    # Higher score = more anomalous.
    train_score = -model.decision_function(x_train)
    eval_score = -model.decision_function(x_eval)
    return train_score, eval_score


def run_ocsvm_baseline(x_train: np.ndarray, x_eval: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    # nu controls expected abnormal fraction in the reference data.
    model = OneClassSVM(kernel="rbf", gamma="scale", nu=0.03)
    model.fit(x_train)
    train_score = -model.decision_function(x_train)
    eval_score = -model.decision_function(x_eval)
    return train_score, eval_score


# =========================
# 4. Deep baseline modules
# =========================

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[:pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1), :]


class LSTMAE(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int, dropout: float) -> None:
        super().__init__()
        self.encoder = nn.LSTM(input_dim, hidden_dim, num_layers=1, batch_first=True, dropout=0.0)
        self.to_latent = nn.Linear(hidden_dim, latent_dim)
        self.from_latent = nn.Linear(latent_dim, hidden_dim)
        self.decoder = nn.LSTM(hidden_dim, hidden_dim, num_layers=1, batch_first=True, dropout=0.0)
        self.out = nn.Linear(hidden_dim, input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h, _) = self.encoder(x)
        z = self.to_latent(h[-1])
        dec_in = self.from_latent(z).unsqueeze(1).repeat(1, x.size(1), 1)
        y, _ = self.decoder(dec_in)
        return self.out(y)


class USADLite(nn.Module):
    def __init__(self, seq_len: int, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        flat = seq_len * input_dim
        # Compact bottleneck: keep USAD comparable to other lightweight baselines.
        # V2 used max(hidden_dim, flat // 4), i.e. 210 for 60x14, which was over-capacitated.
        bottleneck = int(hidden_dim)
        mid = max(8, bottleneck // 2)
        self.ae1 = nn.Sequential(
            nn.Linear(flat, bottleneck), nn.ReLU(),
            nn.Linear(bottleneck, mid), nn.ReLU(),
            nn.Linear(mid, flat),
        )
        self.ae2 = nn.Sequential(
            nn.Linear(flat, bottleneck), nn.ReLU(),
            nn.Linear(bottleneck, mid), nn.ReLU(),
            nn.Linear(mid, flat),
        )
        self.seq_len = seq_len
        self.input_dim = input_dim

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        flat = x.reshape(x.size(0), -1)
        rec1 = self.ae1(flat).reshape(x.size(0), self.seq_len, self.input_dim)
        rec2 = self.ae2(flat).reshape(x.size(0), self.seq_len, self.input_dim)
        rec12 = self.ae2(rec1.reshape(x.size(0), -1)).reshape(x.size(0), self.seq_len, self.input_dim)
        return {"rec1": rec1, "rec2": rec2, "rec12": rec12}


class OmniAnomalyLite(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)
        self.dec = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, input_dim))

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        h, _ = self.gru(x)
        mu = self.mu(h)
        logvar = torch.clamp(self.logvar(h), -6.0, 4.0)
        eps = torch.randn_like(mu) if self.training else torch.zeros_like(mu)
        z = mu + eps * torch.exp(0.5 * logvar)
        rec = self.dec(z)
        return {"rec": rec, "mu": mu, "logvar": logvar}


class FeatureAttentionAE(nn.Module):
    """MTAD-GAT-like compact baseline: variable attention + temporal GRU reconstruction."""
    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.node_emb = nn.Parameter(torch.randn(input_dim, hidden_dim) * 0.02)
        self.in_proj = nn.Linear(input_dim, hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.out = nn.Linear(hidden_dim, input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Feature-attention mixing at each time step.
        adj = torch.softmax(self.node_emb @ self.node_emb.t() / math.sqrt(self.node_emb.size(1)), dim=-1)
        xm = torch.einsum("blf,fg->blg", x, adj)
        z = self.in_proj(xm)
        h, _ = self.gru(z)
        return self.out(h)


class GDNLite(nn.Module):
    """GDN-like compact baseline: learned sensor graph + temporal reconstruction."""
    def __init__(self, input_dim: int, hidden_dim: int, topk: int = 4) -> None:
        super().__init__()
        self.emb = nn.Parameter(torch.randn(input_dim, hidden_dim) * 0.02)
        self.topk = min(topk, input_dim)
        self.msg = nn.Linear(input_dim, hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.out = nn.Linear(hidden_dim, input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sim = self.emb @ self.emb.t()
        topv, topi = torch.topk(sim, k=self.topk, dim=-1)
        adj = torch.zeros_like(sim)
        adj.scatter_(1, topi, F.softmax(topv, dim=-1))
        xm = torch.einsum("blf,fg->blg", x, adj)
        h, _ = self.gru(self.msg(xm))
        return self.out(h)


class TransformerAELite(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, heads: int, layers: int, dropout: float) -> None:
        super().__init__()
        self.proj = nn.Linear(input_dim, hidden_dim)
        self.pe = PositionalEncoding(hidden_dim, max_len=512)
        enc_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=heads, dim_feedforward=hidden_dim * 4,
                                               dropout=dropout, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.out = nn.Linear(hidden_dim, input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.pe(self.proj(x))
        h = self.encoder(z)
        return self.out(h)


class TranADLite(nn.Module):
    """TranAD-like two-stage transformer reconstruction baseline."""
    def __init__(self, input_dim: int, hidden_dim: int, heads: int, layers: int, dropout: float) -> None:
        super().__init__()
        self.stage1 = TransformerAELite(input_dim, hidden_dim, heads, layers, dropout)
        self.stage2 = TransformerAELite(input_dim * 2, hidden_dim, heads, layers, dropout)
        self.out2 = nn.Linear(input_dim * 3, input_dim)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        rec1 = self.stage1(x)
        err = torch.abs(x - rec1)
        rec2_raw = self.stage2(torch.cat([x, err], dim=-1))
        rec2 = self.out2(torch.cat([rec2_raw, err], dim=-1))
        return {"rec1": rec1, "rec2": rec2}


class TimesBlockLite(nn.Module):
    def __init__(self, channels: int, dropout: float) -> None:
        super().__init__()
        self.conv3 = nn.Conv1d(channels, channels, kernel_size=3, padding=1, groups=1)
        self.conv5 = nn.Conv1d(channels, channels, kernel_size=5, padding=2, groups=1)
        self.conv9 = nn.Conv1d(channels, channels, kernel_size=9, padding=4, groups=1)
        self.norm = nn.BatchNorm1d(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,L,C]
        y = x.transpose(1, 2)
        z = (self.conv3(y) + self.conv5(y) + self.conv9(y)) / 3.0
        z = self.drop(F.gelu(self.norm(z))).transpose(1, 2)
        return x + z


class TimesNetLite(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.inp = nn.Linear(input_dim, hidden_dim)
        self.blocks = nn.Sequential(TimesBlockLite(hidden_dim, dropout), TimesBlockLite(hidden_dim, dropout), TimesBlockLite(hidden_dim, dropout))
        self.out = nn.Linear(hidden_dim, input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        h = self.blocks(h)
        return self.out(h)


class CATCHLite(nn.Module):
    """CATCH-like compact baseline: frequency-channel gate + temporal reconstruction."""
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, input_dim), nn.Sigmoid())
        self.inp = nn.Linear(input_dim, hidden_dim)
        self.conv = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1), nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=7, padding=3), nn.GELU(), nn.Dropout(dropout),
        )
        self.out = nn.Linear(hidden_dim, input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        freq = torch.fft.rfft(x, dim=1)
        summary = torch.log1p(torch.abs(freq)).mean(dim=1)
        ch_gate = self.gate(summary).unsqueeze(1)
        xg = x * (0.5 + ch_gate)
        h = self.inp(xg).transpose(1, 2)
        h = self.conv(h).transpose(1, 2)
        return self.out(h)


class DCDetectorLite(nn.Module):
    """Compact DCdetector-style model.

    It preserves the comparison script's controlled-reimplementation philosophy:
    a multi-scale local branch and a global temporal-attention branch are optimized
    with a pure contrastive objective. It is not a drop-in copy of the official repo.
    """
    def __init__(self, input_dim: int, hidden_dim: int, heads: int, layers: int,
                 dropout: float, scales: Sequence[int], temperature: float) -> None:
        super().__init__()
        self.temperature = float(temperature)
        self.scales = tuple(int(s) for s in scales)
        self.global_proj = nn.Linear(input_dim, hidden_dim)
        self.local_proj = nn.Linear(input_dim, hidden_dim)
        self.pe_global = PositionalEncoding(hidden_dim, max_len=512)
        self.pe_local = PositionalEncoding(hidden_dim, max_len=512)
        global_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=heads, dim_feedforward=hidden_dim * 4,
            dropout=dropout, batch_first=True, activation="gelu",
        )
        local_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=heads, dim_feedforward=hidden_dim * 4,
            dropout=dropout, batch_first=True, activation="gelu",
        )
        self.global_encoder = nn.TransformerEncoder(global_layer, num_layers=max(1, layers))
        self.local_encoder = nn.TransformerEncoder(local_layer, num_layers=max(1, layers))
        self.channel_gate = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, input_dim), nn.Sigmoid(),
        )
        self.norm_global = nn.LayerNorm(hidden_dim)
        self.norm_local = nn.LayerNorm(hidden_dim)

    def _multi_scale_local(self, x: torch.Tensor) -> torch.Tensor:
        y = x.transpose(1, 2)
        views = []
        for k in self.scales:
            k = max(1, int(k))
            if k % 2 == 0:
                k += 1
            views.append(F.avg_pool1d(y, kernel_size=k, stride=1, padding=k // 2))
        local = torch.stack(views, dim=0).mean(dim=0).transpose(1, 2)
        gate = self.channel_gate(x.mean(dim=1)).unsqueeze(1)
        return local * (0.5 + gate)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        global_h = self.global_encoder(self.pe_global(self.global_proj(x)))
        local_x = self._multi_scale_local(x)
        local_h = self.local_encoder(self.pe_local(self.local_proj(local_x)))
        global_h = F.normalize(self.norm_global(global_h), dim=-1)
        local_h = F.normalize(self.norm_local(local_h), dim=-1)
        return {"global": global_h, "local": local_h}

    def contrastive_loss(self, x: torch.Tensor) -> torch.Tensor:
        out = self.forward(x)
        g, l = out["global"], out["local"]
        # Same-time positions are positives; other positions within the window are negatives.
        logits_gl = torch.bmm(g, l.transpose(1, 2)) / self.temperature
        logits_lg = torch.bmm(l, g.transpose(1, 2)) / self.temperature
        b, seq_len, _ = logits_gl.shape
        targets = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(b, -1).reshape(-1)
        loss_gl = F.cross_entropy(logits_gl.reshape(b * seq_len, seq_len), targets)
        loss_lg = F.cross_entropy(logits_lg.reshape(b * seq_len, seq_len), targets)
        return 0.5 * (loss_gl + loss_lg)

    @torch.no_grad()
    def anomaly_score(self, x: torch.Tensor) -> torch.Tensor:
        out = self.forward(x)
        # Normal points should have consistent global/local representations.
        return 1.0 - F.cosine_similarity(out["global"], out["local"], dim=-1)


class DiffusionDenoiserLite(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.inp = nn.Linear(input_dim * 3, hidden_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.net = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1), nn.SiLU(), nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2), nn.SiLU(), nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1), nn.SiLU(),
        )
        self.out = nn.Linear(hidden_dim, input_dim)

    @staticmethod
    def sinusoidal_time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
        half = dim // 2
        scale = math.log(10000.0) / max(half - 1, 1)
        freq = torch.exp(torch.arange(half, device=t.device, dtype=torch.float32) * -scale)
        emb = t.float().unsqueeze(1) * freq.unsqueeze(0)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        if emb.size(1) < dim:
            emb = F.pad(emb, (0, dim - emb.size(1)))
        return emb

    def forward(self, noisy_cond: torch.Tensor, observed: torch.Tensor,
                observed_mask: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        h = self.inp(torch.cat([noisy_cond, observed, observed_mask], dim=-1))
        temb = self.time_mlp(self.sinusoidal_time_embedding(t, h.size(-1))).unsqueeze(1)
        h = h + temb
        h = self.net(h.transpose(1, 2)).transpose(1, 2)
        return self.out(h)


class ImDiffusionLite(nn.Module):
    """Compact ImDiffusion-style grating-mask diffusion imputer.

    Training uses masked noise prediction. Scoring imputes each grating offset and
    uses imputation error as the point-wise anomaly score. The reverse trajectory
    is short to keep five-run experiments computationally feasible.
    """
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float,
                 diffusion_steps: int, mask_gap: int, score_offsets: int) -> None:
        super().__init__()
        self.steps = int(diffusion_steps)
        self.mask_gap = max(2, int(mask_gap))
        self.score_offsets = min(max(1, int(score_offsets)), self.mask_gap)
        self.denoiser = DiffusionDenoiserLite(input_dim, hidden_dim, dropout)

        betas = torch.linspace(1e-4, 2e-2, self.steps, dtype=torch.float32)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bar", alpha_bar)

    def _grating_mask(self, x: torch.Tensor, offset: int) -> torch.Tensor:
        _, seq_len, feat = x.shape
        time_idx = torch.arange(seq_len, device=x.device).view(1, seq_len, 1)
        feat_idx = torch.arange(feat, device=x.device).view(1, 1, feat)
        missing = ((time_idx + feat_idx + int(offset)) % self.mask_gap == 0)
        return (~missing).to(dtype=x.dtype).expand(x.size(0), -1, -1)

    def training_loss(self, x: torch.Tensor) -> torch.Tensor:
        b = x.size(0)
        offset = int(torch.randint(0, self.mask_gap, (1,), device=x.device).item())
        observed_mask = self._grating_mask(x, offset)
        missing_mask = 1.0 - observed_mask
        t = torch.randint(0, self.steps, (b,), device=x.device)
        noise = torch.randn_like(x)
        ab = self.alpha_bar[t].view(b, 1, 1)
        noisy = torch.sqrt(ab) * x + torch.sqrt(1.0 - ab) * noise
        observed = observed_mask * x
        noisy_cond = observed_mask * x + missing_mask * noisy
        pred_noise = self.denoiser(noisy_cond, observed, observed_mask, t)
        denom = missing_mask.sum().clamp_min(1.0)
        return (((pred_noise - noise) ** 2) * missing_mask).sum() / denom

    @torch.no_grad()
    def _impute_once(self, x: torch.Tensor, offset: int) -> Tuple[torch.Tensor, torch.Tensor]:
        observed_mask = self._grating_mask(x, offset)
        missing_mask = 1.0 - observed_mask
        observed = observed_mask * x
        # Deterministic zero initialization makes repeated scoring reproducible.
        current = observed.clone()
        trajectory_predictions = []

        for step in reversed(range(self.steps)):
            t = torch.full((x.size(0),), step, device=x.device, dtype=torch.long)
            eps = self.denoiser(current, observed, observed_mask, t)
            alpha_t = self.alphas[step]
            alpha_bar_t = self.alpha_bar[step]
            beta_t = self.betas[step]
            x0_pred = (current - torch.sqrt(1.0 - alpha_bar_t) * eps) / torch.sqrt(alpha_bar_t)
            trajectory_predictions.append(x0_pred)
            mean = (current - beta_t / torch.sqrt(1.0 - alpha_bar_t) * eps) / torch.sqrt(alpha_t)
            # No stochastic noise during evaluation.
            current = observed_mask * x + missing_mask * mean

        # Ensemble the final few denoised estimates, following the step-output idea.
        take = min(3, len(trajectory_predictions))
        imputed = torch.stack(trajectory_predictions[-take:], dim=0).mean(dim=0)
        completed = observed_mask * x + missing_mask * imputed
        return completed, missing_mask

    @torch.no_grad()
    def anomaly_score(self, x: torch.Tensor) -> torch.Tensor:
        err_sum = torch.zeros_like(x)
        count = torch.zeros_like(x)
        for offset in range(self.score_offsets):
            imputed, missing_mask = self._impute_once(x, offset)
            err_sum += ((x - imputed) ** 2) * missing_mask
            count += missing_mask
        feature_error = err_sum / count.clamp_min(1.0)
        # Positions not directly masked in this compact pass receive the nearest local estimate.
        point_error = feature_error.mean(dim=-1)
        if self.score_offsets < self.mask_gap:
            pooled = F.avg_pool1d(point_error.unsqueeze(1), kernel_size=3, stride=1, padding=1).squeeze(1)
            uncovered = (count.sum(dim=-1) == 0)
            point_error = torch.where(uncovered, pooled, point_error)
        return point_error


# =========================
# 5. Deep baseline training / scoring
# =========================

def deep_loss(model: nn.Module, x: torch.Tensor, name: str, epoch: int) -> torch.Tensor:
    if name == "DCdetector":
        return model.contrastive_loss(x)
    if name == "ImDiffusion":
        return model.training_loss(x)

    out = model(x)
    if name == "USAD":
        rec1, rec2, rec12 = out["rec1"], out["rec2"], out["rec12"]
        return 0.5 * F.mse_loss(rec1, x) + 0.25 * F.mse_loss(rec2, x) + 0.25 * F.mse_loss(rec12, x)
    if name == "OmniAnomaly":
        rec, mu, logvar = out["rec"], out["mu"], out["logvar"]
        recon = F.mse_loss(rec, x)
        kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        return recon + 1e-3 * kl
    if name == "TranAD":
        return 0.35 * F.mse_loss(out["rec1"], x) + 0.65 * F.mse_loss(out["rec2"], x)
    return F.mse_loss(out, x)


@torch.no_grad()
def deep_window_score(model: nn.Module, x: torch.Tensor, name: str) -> torch.Tensor:
    if name == "DCdetector":
        return model.anomaly_score(x)
    if name == "ImDiffusion":
        return model.anomaly_score(x)

    out = model(x)
    if name == "USAD":
        rec = 0.5 * out["rec1"] + 0.5 * out["rec2"]
    elif name == "OmniAnomaly":
        rec = out["rec"]
    elif name == "TranAD":
        rec = out["rec2"]
    else:
        rec = out
    return ((x - rec) ** 2).mean(dim=-1)  # [B,L]

def train_deep_baseline(model: nn.Module, train_loader: DataLoader, device: torch.device, name: str) -> None:
    """Train deep baselines with the same progress-bar style as FULL MSDS-Net."""
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=BCFG.baseline_lr, weight_decay=BCFG.baseline_weight_decay)
    print(
        f"\n[{name}] Training start | epochs={BCFG.baseline_epochs} | "
        f"batches/epoch={len(train_loader)} | AMP=False",
        flush=True,
    )
    for ep in range(1, BCFG.baseline_epochs + 1):
        total = 0.0
        nb = 0
        for batch_idx, (x, _) in enumerate(train_loader, start=1):
            x = x.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = deep_loss(model, x, name, ep)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += float(loss.detach().cpu())
            nb += 1
            bar = base.progress_bar(batch_idx, len(train_loader))
            print(
                f"\r[{name}] Epoch {ep:03d}/{BCFG.baseline_epochs} [{bar}] "
                f"{batch_idx:03d}/{len(train_loader):03d} | running_loss={total / max(nb, 1):.6f}",
                end="",
                flush=True,
            )
        avg = total / max(nb, 1)
        print(
            f"\r[{name}] Epoch {ep:03d}/{BCFG.baseline_epochs} "
            f"[██████████████████████████████] {len(train_loader):03d}/{len(train_loader):03d} | "
            f"loss={avg:.6f}",
            flush=True,
        )


@torch.no_grad()
def aggregate_deep_scores(model: nn.Module, loader: DataLoader, n_points: int, device: torch.device, cfg: base.Config, name: str) -> np.ndarray:
    model.eval()
    score_sum = np.zeros(n_points, dtype=np.float64)
    count = np.zeros(n_points, dtype=np.float64)
    for x, starts in loader:
        x = x.to(device, non_blocking=True)
        s_np = starts.cpu().numpy()
        s_win = deep_window_score(model, x, name).detach().cpu().numpy()
        for b, s in enumerate(s_np):
            e = int(s) + cfg.seq_len
            score_sum[int(s):e] += s_win[b]
            count[int(s):e] += 1.0
    count[count == 0] = 1.0
    return score_sum / count


def make_deep_model(name: str, input_dim: int, cfg: base.Config, device: torch.device) -> nn.Module:
    if name == "LSTM-AE":
        model = LSTMAE(input_dim, BCFG.hidden_dim, BCFG.latent_dim, BCFG.dropout)
    elif name == "USAD":
        model = USADLite(cfg.seq_len, input_dim, BCFG.usad_bottleneck)
    elif name == "OmniAnomaly":
        model = OmniAnomalyLite(input_dim, BCFG.hidden_dim, BCFG.latent_dim)
    elif name == "MTAD-GAT":
        model = FeatureAttentionAE(input_dim, BCFG.hidden_dim)
    elif name == "GDN":
        model = GDNLite(input_dim, BCFG.hidden_dim, topk=4)
    elif name == "Anomaly Transformer":
        model = TransformerAELite(input_dim, BCFG.hidden_dim, BCFG.transformer_heads,
                                  BCFG.transformer_layers, BCFG.dropout)
    elif name == "TranAD":
        model = TranADLite(input_dim, BCFG.hidden_dim, BCFG.transformer_heads,
                           BCFG.transformer_layers, BCFG.dropout)
    elif name == "TimesNet":
        model = TimesNetLite(input_dim, BCFG.hidden_dim, BCFG.dropout)
    elif name == "CATCH":
        model = CATCHLite(input_dim, BCFG.hidden_dim, BCFG.dropout)
    elif name == "DCdetector":
        model = DCDetectorLite(
            input_dim=input_dim,
            hidden_dim=BCFG.hidden_dim,
            heads=BCFG.transformer_heads,
            layers=1,
            dropout=BCFG.dropout,
            scales=BCFG.dcd_scales,
            temperature=BCFG.dcd_temperature,
        )
    elif name == "ImDiffusion":
        model = ImDiffusionLite(
            input_dim=input_dim,
            hidden_dim=BCFG.hidden_dim,
            dropout=BCFG.dropout,
            diffusion_steps=BCFG.imdiff_steps,
            mask_gap=BCFG.imdiff_mask_gap,
            score_offsets=BCFG.imdiff_score_offsets,
        )
    else:
        raise ValueError(f"Unknown deep baseline: {name}")
    return model.to(device)


# =========================
# 6. FULL MSDS-Net run
# =========================

def run_full_msds(cfg: base.Config, device: torch.device, scaled_df: pd.DataFrame, injected_scaled_df: pd.DataFrame,
                  subspace_cols: Dict[str, List[str]], feature_cols: List[str], train_end: int, n: int,
                  labels: np.ndarray, events_df: pd.DataFrame, eval_mask: np.ndarray) -> Tuple[Dict[str, float], np.ndarray, float]:
    set_seed(cfg.seed)
    model, variant_subspace_cols = base.make_model_for_variant("FULL", subspace_cols, feature_cols, cfg, device)
    train_arrays = base.build_subspace_arrays(scaled_df, variant_subspace_cols)
    eval_arrays = base.build_subspace_arrays(injected_scaled_df, variant_subspace_cols)
    train_loader, eval_loader, train_eval_loader = base.build_loaders_for_arrays(train_arrays, eval_arrays, train_end, cfg, device)
    base.train_model(model, train_loader, cfg, device, epochs=cfg.epochs, title="FULL")
    train_result = base.aggregate_scores(model, train_eval_loader, n_points=n, cfg=cfg, device=device, collect_components=False)
    threshold = base.choose_threshold(train_result["score"][:train_end], cfg.threshold_quantile)
    eval_result = base.aggregate_scores(model, eval_loader, n_points=n, cfg=cfg, device=device, collect_components=False)
    met = base.compute_event_adjusted_metrics(labels, eval_result["score"], threshold, events_df, eval_mask)
    met["Variant"] = "MSDS-Net"
    met["Threshold"] = threshold
    met["EvalPoints"] = int(eval_mask.sum())
    return met, eval_result["score"], threshold



# =========================
# 7. Repeated-run reporting
# =========================

PAPER_METRICS = ("FAR", "AdjPrecision", "AdjRecall", "AdjF1")
METHOD_ORDER = (
    "PCA", "Isolation Forest", "One-Class SVM",
    "LSTM-AE", "USAD", "OmniAnomaly", "MTAD-GAT", "GDN",
    "Anomaly Transformer", "TranAD", "TimesNet", "DCdetector",
    "ImDiffusion", "CATCH", "MSDS-Net",
)


def selected_methods() -> Tuple[str, ...]:
    if BCFG.methods_to_run is None:
        return METHOD_ORDER
    unknown = [m for m in BCFG.methods_to_run if m not in METHOD_ORDER]
    if unknown:
        raise ValueError(f"Unknown methods in BCFG.methods_to_run: {unknown}")
    return tuple(BCFG.methods_to_run)


def method_category(name: str) -> str:
    if name in {"PCA", "Isolation Forest", "One-Class SVM"}:
        return "Traditional"
    if name == "MSDS-Net":
        return "Proposed"
    return "Deep learning"


def append_and_save_rows(rows: List[Dict[str, float]], path: Path, preferred_cols: Sequence[str]) -> None:
    df = pd.DataFrame(rows)
    if df.empty:
        return
    cols = [c for c in preferred_cols if c in df.columns]
    cols += [c for c in df.columns if c not in cols]
    df = df[cols]
    df.to_csv(path, index=False, encoding="utf-8-sig")


def summarize_repeated_runs(all_runs_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method in METHOD_ORDER:
        part = all_runs_df[all_runs_df["Variant"] == method]
        if part.empty:
            continue
        row: Dict[str, object] = {
            "Category": method_category(method),
            "Variant": method,
            "Runs": int(len(part)),
        }
        for metric in PAPER_METRICS:
            values = pd.to_numeric(part[metric], errors="coerce").dropna().to_numpy(dtype=float)
            mean = float(np.mean(values)) if len(values) else float("nan")
            if len(values) >= 2:
                std = float(np.std(values, ddof=BCFG.std_ddof))
            else:
                std = 0.0
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = std
            row[f"{metric}_mean_std"] = f"{mean:.4f} ± {std:.4f}"
        rows.append(row)
    return pd.DataFrame(rows)


def save_paper_tables(summary_df: pd.DataFrame, out_dir: Path) -> None:
    paper_cols = ["Category", "Variant"] + [f"{m}_mean_std" for m in PAPER_METRICS]
    paper_df = summary_df[[c for c in paper_cols if c in summary_df.columns]].copy()
    paper_df.to_csv(out_dir / "baseline_comparison_paper_table.csv", index=False, encoding="utf-8-sig")

    lines = []
    for _, row in summary_df.iterrows():
        vals = [f"${float(row[f'{m}_mean']):.4f}\\pm{float(row[f'{m}_std']):.4f}$" for m in PAPER_METRICS]
        lines.append(f"{row['Variant']} & " + " & ".join(vals) + r" \\")
    (out_dir / "baseline_comparison_paper_rows.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def is_completed(existing_df: pd.DataFrame, method: str, seed: int) -> bool:
    if existing_df.empty or not BCFG.resume_completed_runs:
        return False
    mask = (existing_df["Variant"].astype(str) == method) & (existing_df["Seed"].astype(int) == int(seed))
    return bool(mask.any())


def cleanup_after_model(model: Optional[nn.Module] = None) -> None:
    if model is not None:
        del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# =========================
# 8. Plotting comparison rose
# =========================

def plot_baseline_rose(metrics_df: pd.DataFrame, out_dir: Path, filename: str = "fig_baseline_adjf1_rose_mean.png") -> None:
    df = metrics_df.copy()
    variants = df["Variant"].tolist()
    value_col = "AdjF1_mean" if "AdjF1_mean" in df.columns else "AdjF1"
    std_col = "AdjF1_std" if "AdjF1_std" in df.columns else None
    f1 = df[value_col].fillna(0).to_numpy(dtype=float)
    f1_std = df[std_col].fillna(0).to_numpy(dtype=float) if std_col else np.zeros(len(df), dtype=float)
    n = len(df)
    theta = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    width = (2 * np.pi / max(n, 1)) * 0.92

    r0, rmax = 0.0, 1.0
    levels = np.arange(0.0, 1.0001, 0.05)
    cmap = matplotlib.colormaps["Spectral_r"]
    norm = matplotlib.colors.Normalize(vmin=0.50, vmax=1.00)

    fig = plt.figure(figsize=(11.2, 9.0))
    ax = fig.add_axes([0.06, 0.10, 0.72, 0.78], projection="polar")
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    for i, val in enumerate(f1):
        val_clip = float(np.clip(val, r0, rmax))
        for lower, upper in zip(levels[:-1], levels[1:]):
            seg_top = min(val_clip, upper)
            if seg_top <= lower:
                continue
            ax.bar(theta[i], seg_top - lower, bottom=lower, width=width,
                   color=cmap(norm(np.clip((lower + seg_top) / 2, 0.50, 1.0))),
                   edgecolor="white", linewidth=0.18, align="center", alpha=0.96)
        ax.bar(theta[i], val_clip, bottom=0.0, width=width, facecolor="none",
               edgecolor="0.20", linewidth=0.48, align="center")
        value_text = f"{val:.3f}±{f1_std[i]:.3f}" if std_col else f"{val:.3f}"
        ax.text(theta[i], min(max(val_clip - 0.035, 0.12), 0.96), value_text,
                ha="center", va="center", fontsize=7.0,
                bbox=dict(boxstyle="round,pad=0.13", fc="white", ec="none", alpha=0.78))

    label_map = {
        "MSDS-Net": "MSDS-Net",
        "Isolation Forest": "Isolation\nForest",
        "One-Class SVM": "One-Class\nSVM",
        "Anomaly Transformer": "Anomaly\nTransformer",
    }
    labels = [label_map.get(v, v.replace("-", "-\n") if len(v) > 9 else v) for v in variants]
    ax.set_xticks(theta)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.tick_params(axis="x", pad=12)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.25, 0.50, 0.75, 0.90, 1.00])
    ax.set_yticklabels(["", "", "", "", "1.00"], fontsize=8)
    ax.grid(color="0.78", linestyle="--", linewidth=0.65, alpha=0.85)
    ax.spines["polar"].set_linewidth(0.9)
    fig.suptitle("Baseline comparison: mean event-adjusted F1 over five runs", y=0.955, fontsize=13.0)

    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cax = fig.add_axes([0.87, 0.26, 0.024, 0.46])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label("Event-adjusted F1 level", fontsize=9)
    ticks = [0.50, 0.65, 0.75, 0.85, 0.95, 1.00]
    cbar.set_ticks(ticks)
    cbar.set_ticklabels([f"{t:.2f}" for t in ticks])
    cbar.ax.tick_params(labelsize=8)

    fig.savefig(out_dir / filename, dpi=300, bbox_inches="tight")
    print(f"Saved figure: {out_dir / filename}")


# =========================
# 9. Main baseline comparison: five runs for every method
# =========================

def main() -> None:
    cfg = base.CFG
    # Keep final FULL model parameters in the imported code. Make sure your imported script has:
    # edge_bias=[0.015, 0.0075, 0.018], gamma=0.0295.
    cfg.run_ablation = False
    cfg.output_dir = BCFG.output_dir
    out_dir = ensure_dir(BCFG.output_dir)

    methods = selected_methods()
    seeds = tuple(int(s) for s in BCFG.seeds)
    if len(seeds) != 5:
        print(f"Warning: BCFG.seeds contains {len(seeds)} seeds, not five: {seeds}")

    # ---------------------------------------------------------
    # Fixed data preparation. Do not regenerate anomalies by run.
    # ---------------------------------------------------------
    cfg.seed = int(BCFG.data_seed)
    set_seed(cfg.seed)
    device = base.get_training_device(cfg)

    raw_df = base.load_raw_inputs(cfg)
    n = len(raw_df)
    train_end = int(n * cfg.train_ratio)
    print(f"Loaded {n} samples. Training reference: [0, {train_end}).")
    print(f"Fixed data/injection seed: {BCFG.data_seed}")
    print(f"Model run seeds: {list(seeds)}")
    print(f"Methods: {list(methods)}")

    feature_df, subspace_cols, feature_cols = base.add_engineered_features(raw_df)
    scaled_df, scaler = base.scale_features(feature_df, feature_cols, train_end, scaler=None)

    injected_raw, labels, events_df = base.inject_synthetic_anomalies(raw_df, train_end, cfg)
    injected_feature_df, _, _ = base.add_engineered_features(injected_raw)
    injected_scaled_df, _ = base.scale_features(injected_feature_df, feature_cols, train_end, scaler=scaler)
    eval_mask = base.build_controlled_eval_mask(labels, events_df, n, cfg)
    events_df.to_csv(out_dir / "baseline_injected_events_fixed.csv", index=False, encoding="utf-8-sig")

    x_train_full = scaled_df[feature_cols].values.astype(np.float32)
    x_eval_full = injected_scaled_df[feature_cols].values.astype(np.float32)
    x_train_ref = x_train_full[:train_end]

    all_runs_path = out_dir / "baseline_comparison_all_runs.csv"
    event_runs_path = out_dir / "baseline_event_level_all_runs.csv"

    if BCFG.resume_completed_runs and all_runs_path.exists():
        existing_df = pd.read_csv(all_runs_path)
        metrics_rows: List[Dict[str, float]] = existing_df.to_dict("records")
        print(f"Resume enabled: loaded {len(existing_df)} completed result rows.")
    else:
        existing_df = pd.DataFrame()
        metrics_rows = []

    if BCFG.resume_completed_runs and event_runs_path.exists():
        event_rows: List[Dict[str, float]] = pd.read_csv(event_runs_path).to_dict("records")
    else:
        event_rows = []

    preferred_metric_cols = [
        "Variant", "Seed", "FAR", "AdjPrecision", "AdjRecall", "AdjF1",
        "Threshold", "EvalPoints", "Precision", "Recall", "F1", "AUC", "Detected",
    ]
    preferred_event_cols = [
        "Variant", "Seed", "Event", "Mechanism", "DetectionRatio", "MeanScore", "MaxScore",
    ]

    classical_names = {"PCA", "Isolation Forest", "One-Class SVM"}
    deep_names = {
        "LSTM-AE", "USAD", "OmniAnomaly", "MTAD-GAT", "GDN",
        "Anomaly Transformer", "TranAD", "TimesNet", "DCdetector",
        "ImDiffusion", "CATCH",
    }

    # Method outer loop makes it easy to inspect all five runs of one baseline together.
    for method_idx, name in enumerate(methods, start=1):
        print(f"\n{'=' * 80}\nMETHOD {method_idx}/{len(methods)}: {name}\n{'=' * 80}")

        for run_idx, seed in enumerate(seeds, start=1):
            if is_completed(pd.DataFrame(metrics_rows), name, seed):
                print(f"[{name}] seed={seed} already completed; skipping.")
                continue

            print(f"\n--- {name} | run {run_idx}/{len(seeds)} | seed={seed} ---")
            cfg.seed = int(seed)
            set_seed(cfg.seed)
            model: Optional[nn.Module] = None

            try:
                if name == "MSDS-Net":
                    met, score, th = run_full_msds(
                        cfg, device, scaled_df, injected_scaled_df, subspace_cols, feature_cols,
                        train_end, n, labels, events_df, eval_mask,
                    )

                elif name in classical_names:
                    if name == "PCA":
                        train_score_ref, score = run_pca_baseline(x_train_ref, x_eval_full)
                    elif name == "Isolation Forest":
                        train_score_ref, score = run_iforest_baseline(x_train_ref, x_eval_full, seed)
                    else:
                        train_score_ref, score = run_ocsvm_baseline(x_train_ref, x_eval_full)

                    train_score_full = np.zeros(n, dtype=float)
                    train_score_full[:train_end] = train_score_ref
                    if train_end < n:
                        train_score_full[train_end:] = np.nanmedian(train_score_ref)
                    met = point_metric_row(
                        name, score, train_score_full, train_end,
                        labels, events_df, eval_mask, cfg,
                    )
                    th = float(met["Threshold"])

                elif name in deep_names:
                    # Rebuild loaders for each method-seed pair so the shuffle generator is reset.
                    train_loader, eval_loader, train_eval_loader = make_plain_loaders(
                        x_train_full, x_eval_full, train_end, cfg, device,
                    )
                    model = make_deep_model(name, input_dim=len(feature_cols), cfg=cfg, device=device)
                    train_deep_baseline(model, train_loader, device, name)
                    train_score = aggregate_deep_scores(model, train_eval_loader, n, device, cfg, name)
                    score = aggregate_deep_scores(model, eval_loader, n, device, cfg, name)
                    met = point_metric_row(
                        name, score, train_score, train_end,
                        labels, events_df, eval_mask, cfg,
                    )
                    th = float(met["Threshold"])

                else:
                    raise ValueError(f"Unsupported method: {name}")

                met["Variant"] = name
                met["Seed"] = int(seed)
                metrics_rows.append(met)
                event_rows.extend(save_event_metrics(name, seed, score, th, events_df))

                if BCFG.save_each_run_scores:
                    save_baseline_score_csv(
                        out_dir, name, seed, injected_feature_df["time"], score, th, labels,
                    )

                # Checkpoint immediately after every successful method-seed run.
                append_and_save_rows(metrics_rows, all_runs_path, preferred_metric_cols)
                append_and_save_rows(event_rows, event_runs_path, preferred_event_cols)

                print(
                    f"[{name} | seed={seed}] FAR={met['FAR']:.4f} | "
                    f"AdjPrecision={met['AdjPrecision']:.4f} | "
                    f"AdjRecall={met['AdjRecall']:.4f} | AdjF1={met['AdjF1']:.4f}"
                )

            finally:
                cleanup_after_model(model)

    all_runs_df = pd.DataFrame(metrics_rows)
    if all_runs_df.empty:
        raise RuntimeError("No baseline runs were completed.")

    # Keep one row per method-seed pair if a previous interrupted run produced duplicates.
    all_runs_df = all_runs_df.drop_duplicates(subset=["Variant", "Seed"], keep="last")
    method_rank = {m: i for i, m in enumerate(METHOD_ORDER)}
    all_runs_df["_method_rank"] = all_runs_df["Variant"].map(method_rank).fillna(999)
    all_runs_df = all_runs_df.sort_values(["_method_rank", "Seed"]).drop(columns="_method_rank")
    all_runs_df.to_csv(all_runs_path, index=False, encoding="utf-8-sig")

    summary_df = summarize_repeated_runs(all_runs_df)
    summary_df.to_csv(out_dir / "baseline_comparison_summary.csv", index=False, encoding="utf-8-sig")
    save_paper_tables(summary_df, out_dir)

    print("\nFive-run mean ± sample standard deviation:")
    display_cols = ["Variant"] + [f"{m}_mean_std" for m in PAPER_METRICS]
    print(summary_df[display_cols].to_string(index=False))

    plot_baseline_rose(summary_df, out_dir)

    if cfg.show_figures:
        plt.show(block=True)
    else:
        plt.close("all")

    print(f"\nSaved all runs: {all_runs_path}")
    print(f"Saved summary: {out_dir / 'baseline_comparison_summary.csv'}")
    print(f"Saved paper table: {out_dir / 'baseline_comparison_paper_table.csv'}")
    print(f"Saved LaTeX rows: {out_dir / 'baseline_comparison_paper_rows.tex'}")


if __name__ == "__main__":
    main()
