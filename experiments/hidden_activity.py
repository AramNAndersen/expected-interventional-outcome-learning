"""Hill-anchor and buffered ordinal activity experiments (Section 6.3 and Appendix E)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from scipy.stats import spearmanr
from torch.utils.data import DataLoader, Dataset
@dataclass
class HiddenActivityConfig:

    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seeds: Tuple[int, ...] = tuple(range(10))

    n_train: int = 20000
    n_calib: int = 5000
    n_test: int = 5000

    batch_size: int = 256
    hidden_dim: int = 64
    lr: float = 1e-3
    num_epochs: int = 50
    num_workers: int = 0

    ci_z: float = 1.96

    # -----------------------------
    # Binary Hill experiment
    # -----------------------------
    hill_C_max: float = 3.0
    hill_n: float = 3.0
    hill_K: float = 1.0
    hill_theta: float = 0.5
    hill_sigma_x: float = 0.3
    hill_d: int = 5
    hill_noise_levels: Tuple[float, ...] = (0.0, 0.1, 0.2, 0.3)
    hill_rep_eta: float = 0.2
    hill_c_bins: int = 20
    hill_a_bins: int = 20

    # train only on extreme control regimes
    hill_train_on_anchor_regimes_only: bool = True
    hill_anchor_low_max: float = 0.15
    hill_anchor_high_min: float = 2.85
    hill_balance_anchor_classes: bool = True

    # formal sweep over anchor strictness
    # width w means anchors are [0, w] and [C_max - w, C_max]
    hill_anchor_widths: Tuple[float, ...] = (0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.05, 1.20)
    hill_anchor_sweep_eta: float = 0.2

    # -----------------------------
    # Three-level ordinal experiment
    # -----------------------------
    three_sigma_x: float = 0.3
    three_d: int = 5
    three_noise_levels: Tuple[float, ...] = (0.0, 0.1, 0.2, 0.3)
    three_rep_eta: float = 0.1
    three_a_bins: int = 24
    three_a_range: Tuple[float, float] = (-3.0, 3.0)
    three_thresholds: Tuple[float, float] = (-1.0, 1.0)

    # buffered ordinal supervision
    three_use_buffered_supervision: bool = True
    three_buffer_delta: float = 0.8
    three_task_supervision_balance: bool = False

    # formal sweep over ordinal threshold buffers
    three_buffer_deltas: Tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8)
    three_buffer_sweep_eta: float = 0.1
    three_eval_band_halfwidth: float = 0.5

    # figure text sizes
    title_fs: int = 15
    label_fs: int = 14
    tick_fs: int = 13
    legend_fs: int = 11

# =============================================================================
def set_all_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    rho = spearmanr(x, y).correlation
    if rho is None or np.isnan(rho):
        return np.nan
    return float(rho)


def compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)

    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    ss_res = np.sum((y_true - y_pred) ** 2)
    if ss_tot <= 0:
        return np.nan
    return float(1.0 - ss_res / ss_tot)


def binary_accuracy(y_true: np.ndarray, p1: np.ndarray, threshold: float = 0.5) -> float:
    y_hat = (p1 >= threshold).astype(np.int64)
    return float(np.mean(y_hat == y_true))


def multiclass_accuracy(y_true: np.ndarray, probs: np.ndarray) -> float:
    y_hat = np.argmax(probs, axis=1)
    return float(np.mean(y_hat == y_true))


def binary_nll(y_true: np.ndarray, p1: np.ndarray, eps: float = 1e-8) -> float:
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    p1 = np.asarray(p1, dtype=np.float64).reshape(-1)
    p1 = np.clip(p1, eps, 1.0 - eps)
    return float(-np.mean(y_true * np.log(p1) + (1.0 - y_true) * np.log(1.0 - p1)))


def multiclass_nll(y_true: np.ndarray, probs: np.ndarray, eps: float = 1e-8) -> float:
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    probs = np.asarray(probs, dtype=np.float64)
    probs = np.clip(probs, eps, 1.0)
    row_probs = probs[np.arange(len(y_true)), y_true]
    return float(-np.mean(np.log(row_probs)))


def fit_affine_calibration(x_cal: np.ndarray, y_cal: np.ndarray) -> Tuple[float, float]:
    """
    Fits y ≈ a0 + a1 x on the calibration set.
    Returns (a0, a1).
    """
    x_cal = np.asarray(x_cal, dtype=np.float64).reshape(-1)
    y_cal = np.asarray(y_cal, dtype=np.float64).reshape(-1)

    x_mean = x_cal.mean()
    y_mean = y_cal.mean()
    var_x = np.sum((x_cal - x_mean) ** 2)

    if var_x <= 1e-12:
        a1 = 0.0
    else:
        a1 = float(np.sum((x_cal - x_mean) * (y_cal - y_mean)) / var_x)
    a0 = float(y_mean - a1 * x_mean)
    return a0, a1


def fit_classmean_baseline(
    a_cal: np.ndarray,
    y_cal: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """
    Empirical class-conditional means E[A | Y=c] estimated on calibration data.
    Missing classes fall back to the global mean.
    """
    a_cal = np.asarray(a_cal, dtype=np.float64).reshape(-1)
    y_cal = np.asarray(y_cal, dtype=np.int64).reshape(-1)

    global_mean = float(np.mean(a_cal))
    means = np.full(num_classes, global_mean, dtype=np.float64)

    for c in range(num_classes):
        mask = (y_cal == c)
        if np.any(mask):
            means[c] = float(np.mean(a_cal[mask]))
    return means


def apply_classmean_baseline(y: np.ndarray, class_means: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    return class_means[y]


def summarize_long_df(
    df: pd.DataFrame,
    group_cols: List[str],
    value_col: str = "value",
    ci_z: float = 1.96,
) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=group_cols + ["n", "mean", "sd", "se", "ci_low", "ci_high"])

    summary = (
        df.groupby(group_cols)[value_col]
        .agg(["count", "mean", "std"])
        .reset_index()
        .rename(columns={"count": "n", "std": "sd"})
    )
    summary["sd"] = summary["sd"].fillna(0.0)
    summary["se"] = summary["sd"] / np.sqrt(summary["n"])
    summary["ci_low"] = summary["mean"] - ci_z * summary["se"]
    summary["ci_high"] = summary["mean"] + ci_z * summary["se"]
    return summary


def estimate_string(mean: float, lo: float, hi: float) -> str:
    return f"{mean:.4f} [{lo:.4f}, {hi:.4f}]"


def build_metric_report(
    summary_df: pd.DataFrame,
    eta_col: str,
    metric_order: List[str],
    metric_display: Dict[str, str],
) -> pd.DataFrame:
    rows = []
    eta_values = sorted(summary_df[eta_col].unique())

    for eta in eta_values:
        row = {eta_col: eta}
        for metric in metric_order:
            sub = summary_df[
                (summary_df[eta_col] == eta) &
                (summary_df["metric"] == metric)
            ]
            if len(sub) == 0:
                row[metric_display[metric]] = ""
            else:
                r = sub.iloc[0]
                row[metric_display[metric]] = estimate_string(r["mean"], r["ci_low"], r["ci_high"])
        rows.append(row)

    return pd.DataFrame(rows)


def append_binned_rows(
    rows: List[Dict],
    seed: int,
    eta_train: float,
    x: np.ndarray,
    series_dict: Dict[str, np.ndarray],
    edges: np.ndarray,
    x_name: str,
) -> None:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    mids = 0.5 * (edges[:-1] + edges[1:])
    bin_id = np.digitize(x, edges[1:-1], right=False)

    for k in range(len(mids)):
        mask = (bin_id == k)
        if not np.any(mask):
            continue
        x_mid = float(mids[k])
        x_mean = float(np.mean(x[mask]))

        for curve_name, values in series_dict.items():
            vals = np.asarray(values, dtype=np.float64).reshape(-1)
            rows.append({
                "seed": seed,
                "eta_train": float(eta_train),
                "curve": curve_name,
                "bin_id": int(k),
                "bin_mid": x_mid,
                "bin_mean_x": x_mean,
                x_name: x_mid,
                "value": float(np.mean(vals[mask])),
            })


# =============================================================================
# Dataset
# =============================================================================

class XYDataset(Dataset):
    def __init__(self, X: np.ndarray, Y: np.ndarray):
        self.X = torch.from_numpy(np.asarray(X, dtype=np.float32))
        self.Y = torch.from_numpy(np.asarray(Y, dtype=np.int64))

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int):
        return self.X[idx], self.Y[idx]


class OrdinalMaskedDataset(Dataset):
    def __init__(self, X: np.ndarray, targets: np.ndarray, mask: np.ndarray):
        self.X = torch.from_numpy(np.asarray(X, dtype=np.float32))
        self.targets = torch.from_numpy(np.asarray(targets, dtype=np.float32))
        self.mask = torch.from_numpy(np.asarray(mask, dtype=np.float32))

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int):
        return self.X[idx], self.targets[idx], self.mask[idx]


# =============================================================================
# Binary Hill-type SCM
# =============================================================================

class HillActivitySCM:
    """
    C -> A -> X, with binary labels Y = 1{A >= theta}
    """

    def __init__(
        self,
        C_max: float = 3.0,
        n: float = 3.0,
        K: float = 1.0,
        sigma_x: float = 0.3,
        d: int = 5,
        seed: int = 42,
    ):
        self.C_max = float(C_max)
        self.n = float(n)
        self.K = float(K)
        self.sigma_x = float(sigma_x)
        self.d = int(d)
        self.rng = np.random.RandomState(seed)

    def hill(self, c: np.ndarray) -> np.ndarray:
        c = np.asarray(c, dtype=np.float32)
        return (c ** self.n) / (self.K ** self.n + c ** self.n)

    def g(self, a: np.ndarray) -> np.ndarray:
        a = np.asarray(a, dtype=np.float32).reshape(-1)
        base = np.stack(
            [a, a ** 2, np.sin(np.pi * a), np.cos(np.pi * a), a ** 3],
            axis=1,
        )
        if self.d <= 5:
            return base[:, :self.d]
        reps = int(np.ceil(self.d / 5))
        tiled = np.tile(base, (1, reps))
        return tiled[:, :self.d]

    def sample(self, n: int, theta: float = 0.5, eta: float = 0.0) -> Dict[str, np.ndarray]:
        C = self.rng.uniform(0.0, self.C_max, size=n).astype(np.float32)
        A = self.hill(C).astype(np.float32)

        X_clean = self.g(A)
        X = X_clean + self.sigma_x * self.rng.randn(n, self.d).astype(np.float32)

        Y_clean = (A >= theta).astype(np.int64)
        Y_obs = Y_clean.copy()

        if eta > 0.0:
            flip = self.rng.rand(n) < eta
            Y_obs[flip] = 1 - Y_obs[flip]

        return {
            "C": C.astype(np.float32),
            "A": A.astype(np.float32),
            "X": X.astype(np.float32),
            "Y_clean": Y_clean.astype(np.int64),
            "Y_obs": Y_obs.astype(np.int64),
        }


# =============================================================================
# Three-level SCM
# =============================================================================

class ThreeLevelActivitySCM:
    """
    A -> X, with ordered 3-level labels from thresholds on A.
    """

    def __init__(
        self,
        sigma_x: float = 0.3,
        d: int = 5,
        seed: int = 42,
    ):
        self.sigma_x = float(sigma_x)
        self.d = int(d)
        self.rng = np.random.RandomState(seed)

    def g(self, a: np.ndarray) -> np.ndarray:
        a = np.asarray(a, dtype=np.float32).reshape(-1)
        base = np.stack(
            [a, a ** 3, np.sin(a), np.cos(a), a ** 2],
            axis=1,
        )
        if self.d <= 5:
            return base[:, :self.d]
        reps = int(np.ceil(self.d / 5))
        tiled = np.tile(base, (1, reps))
        return tiled[:, :self.d]

    @staticmethod
    def discretize(a: np.ndarray) -> np.ndarray:
        y = np.zeros_like(a, dtype=np.int64)
        y[a >= -1.0] = 1
        y[a >= 1.0] = 2
        return y

    def sample(self, n: int, eta: float = 0.0) -> Dict[str, np.ndarray]:
        A = self.rng.randn(n).astype(np.float32)
        X_clean = self.g(A)
        X = X_clean + self.sigma_x * self.rng.randn(n, self.d).astype(np.float32)

        Y_clean = self.discretize(A)
        Y_obs = Y_clean.copy()

        if eta > 0.0:
            flip_mask = self.rng.rand(n) < eta
            flip_idx = np.where(flip_mask)[0]
            for i in flip_idx:
                current = Y_obs[i]
                others = [c for c in (0, 1, 2) if c != current]
                Y_obs[i] = self.rng.choice(others)

        return {
            "A": A.astype(np.float32),
            "X": X.astype(np.float32),
            "Y_clean": Y_clean.astype(np.int64),
            "Y_obs": Y_obs.astype(np.int64),
        }


# =============================================================================
# Models
# =============================================================================

class BinaryBottleneckClassifier(nn.Module):
    def __init__(self, input_dim: int = 5, hidden_dim: int = 64):
        super().__init__()
        self.feature = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
        )
        self.bottleneck = nn.Linear(hidden_dim, 1)
        self.output = nn.Linear(1, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.feature(x)
        z = self.bottleneck(h)
        logits = self.output(z)
        return logits.squeeze(-1), z.squeeze(-1)


class OrdinalBottleneckClassifier(nn.Module):
    """
    Cumulative-link ordinal bottleneck model.

    For K classes, models:
        P(Y > k | x) = sigmoid(z(x) - c_k),   k = 0,...,K-2
    with ordered cutpoints c_0 < c_1 < ... < c_{K-2}.
    """

    def __init__(self, input_dim: int = 5, hidden_dim: int = 64, num_classes: int = 3):
        super().__init__()
        if num_classes < 3:
            raise ValueError("OrdinalBottleneckClassifier is intended for >= 3 ordered classes.")

        self.num_classes = int(num_classes)

        self.feature = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
        )
        self.bottleneck = nn.Linear(hidden_dim, 1)

        # ordered cutpoints
        self.raw_cut0 = nn.Parameter(torch.tensor(0.0))
        self.raw_deltas = nn.Parameter(torch.zeros(num_classes - 2))

    def cutpoints(self) -> torch.Tensor:
        cuts = [self.raw_cut0]
        current = self.raw_cut0
        for delta in self.raw_deltas:
            current = current + F.softplus(delta)
            cuts.append(current)
        return torch.stack(cuts)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.feature(x)
        z = self.bottleneck(h).squeeze(-1)             # (batch,)
        cuts = self.cutpoints()                        # (K-1,)
        cum_logits = z.unsqueeze(1) - cuts.unsqueeze(0)
        return cum_logits, z


def ordinal_class_probs_from_cum_logits(cum_logits: np.ndarray) -> np.ndarray:
    """
    Convert cumulative logits for P(Y > k) into class probabilities.
    """
    cum_logits = np.asarray(cum_logits, dtype=np.float64)
    p_gt = 1.0 / (1.0 + np.exp(-cum_logits))  # shape (n, K-1)
    n, km1 = p_gt.shape
    K = km1 + 1

    probs = np.zeros((n, K), dtype=np.float64)
    probs[:, 0] = 1.0 - p_gt[:, 0]
    for k in range(1, K - 1):
        probs[:, k] = p_gt[:, k - 1] - p_gt[:, k]
    probs[:, K - 1] = p_gt[:, K - 2]

    probs = np.clip(probs, 1e-10, None)
    probs /= probs.sum(axis=1, keepdims=True)
    return probs


# =============================================================================
# Training
# =============================================================================
def train_binary_classifier(
    model: BinaryBottleneckClassifier,
    dataloader: DataLoader,
    num_epochs: int = 50,
    lr: float = 1e-3,
    device: str = "cpu",
    pos_weight: Optional[float] = None,
) -> BinaryBottleneckClassifier:
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    if pos_weight is None:
        criterion = nn.BCEWithLogitsLoss()
    else:
        criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(float(pos_weight), dtype=torch.float32, device=device)
        )

    model.train()
    for _ in range(num_epochs):
        for X_batch, Y_batch in dataloader:
            X_batch = X_batch.to(device)
            Y_batch = Y_batch.to(device).float()

            logits, _ = model(X_batch)
            loss = criterion(logits, Y_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    return model

def train_ordinal_classifier(
    model: OrdinalBottleneckClassifier,
    dataloader: DataLoader,
    num_epochs: int = 50,
    lr: float = 1e-3,
    device: str = "cpu",
    task_pos_weights: Optional[np.ndarray] = None,
) -> OrdinalBottleneckClassifier:
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    if task_pos_weights is not None:
        task_pos_weights_t = torch.tensor(
            np.asarray(task_pos_weights, dtype=np.float32),
            dtype=torch.float32,
            device=device,
        ).view(1, -1)
    else:
        task_pos_weights_t = None

    model.train()
    for _ in range(num_epochs):
        for X_batch, targets_batch, mask_batch in dataloader:
            X_batch = X_batch.to(device)
            targets_batch = targets_batch.to(device)
            mask_batch = mask_batch.to(device)

            cum_logits, _ = model(X_batch)
            loss_mat = bce(cum_logits, targets_batch)

            if task_pos_weights_t is not None:
                pos_scale = 1.0 + (task_pos_weights_t - 1.0) * targets_batch
                loss_mat = loss_mat * pos_scale

            denom = torch.clamp(mask_batch.sum(), min=1.0)
            loss = (loss_mat * mask_batch).sum() / denom

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    return model

# =============================================================================
# Prediction helpers
# =============================================================================

@torch.no_grad()
def predict_binary(
    model: BinaryBottleneckClassifier,
    X: np.ndarray,
    device: str = "cpu",
) -> Dict[str, np.ndarray]:
    model.eval()
    model.to(device)

    X_t = torch.from_numpy(np.asarray(X, dtype=np.float32)).to(device)
    logits, z = model(X_t)
    probs = torch.sigmoid(logits)

    return {
        "logits": logits.cpu().numpy().astype(np.float64),
        "z": z.cpu().numpy().astype(np.float64),
        "probs": probs.cpu().numpy().astype(np.float64),
    }


@torch.no_grad()
def predict_ordinal(
    model: OrdinalBottleneckClassifier,
    X: np.ndarray,
    device: str = "cpu",
) -> Dict[str, np.ndarray]:
    model.eval()
    model.to(device)

    X_t = torch.from_numpy(np.asarray(X, dtype=np.float32)).to(device)
    cum_logits, z = model(X_t)

    cum_logits_np = cum_logits.cpu().numpy().astype(np.float64)
    z_np = z.cpu().numpy().astype(np.float64)
    probs = ordinal_class_probs_from_cum_logits(cum_logits_np)

    return {
        "cum_logits": cum_logits_np,
        "z": z_np,
        "probs": probs,
    }


# =============================================================================
# Evaluation
# =============================================================================

def evaluate_binary_hidden_activity(
    model: BinaryBottleneckClassifier,
    calib: Dict[str, np.ndarray],
    test: Dict[str, np.ndarray],
    device: str = "cpu",
    middle_interval: Optional[Tuple[float, float]] = None,
) -> Dict[str, object]:
    pred_cal = predict_binary(model, calib["X"], device=device)
    pred_test = predict_binary(model, test["X"], device=device)

    a0, a1 = fit_affine_calibration(pred_cal["z"], calib["A"])
    A_hat_test = a0 + a1 * pred_test["z"]

    label_means = fit_classmean_baseline(calib["A"], calib["Y_clean"], num_classes=2)
    A_labelmean_test = apply_classmean_baseline(test["Y_clean"], label_means)
    A_rawlabel_test = test["Y_clean"].astype(np.float64)

    sign_align = 1.0 if a1 >= 0 else -1.0
    z_aligned_test = sign_align * pred_test["z"]

    metrics = {
        "accuracy": binary_accuracy(test["Y_clean"], pred_test["probs"]),
        "nll": binary_nll(test["Y_clean"], pred_test["probs"]),
        "r2_latent_oos": compute_r2(test["A"], A_hat_test),
        "r2_labelmean_oos": compute_r2(test["A"], A_labelmean_test),
        "r2_rawlabel_oos": compute_r2(test["A"], A_rawlabel_test),
        "spearman_aligned_z": safe_spearman(z_aligned_test, test["A"]),
    }

    if middle_interval is not None:
        c_lo, c_hi = middle_interval
        C_test = np.asarray(test["C"], dtype=np.float64)
        mid_mask = (C_test > c_lo) & (C_test < c_hi)

        metrics["mid_fraction"] = float(np.mean(mid_mask))

        if np.sum(mid_mask) >= 10:
            metrics["r2_latent_mid_oos"] = compute_r2(test["A"][mid_mask], A_hat_test[mid_mask])
            metrics["r2_labelmean_mid_oos"] = compute_r2(test["A"][mid_mask], A_labelmean_test[mid_mask])
            metrics["r2_rawlabel_mid_oos"] = compute_r2(test["A"][mid_mask], A_rawlabel_test[mid_mask])
            metrics["spearman_mid_aligned_z"] = safe_spearman(z_aligned_test[mid_mask], test["A"][mid_mask])
        else:
            metrics["r2_latent_mid_oos"] = np.nan
            metrics["r2_labelmean_mid_oos"] = np.nan
            metrics["r2_rawlabel_mid_oos"] = np.nan
            metrics["spearman_mid_aligned_z"] = np.nan

    return {
        "metrics": metrics,
        "arrays": {
            "A_test": np.asarray(test["A"], dtype=np.float64),
            "Y_test": np.asarray(test["Y_clean"], dtype=np.int64),
            "C_test": np.asarray(test["C"], dtype=np.float64),
            "z_test": np.asarray(pred_test["z"], dtype=np.float64),
            "z_aligned_test": z_aligned_test,
            "p_test": np.asarray(pred_test["probs"], dtype=np.float64),
            "A_hat_test": A_hat_test,
            "A_labelmean_test": A_labelmean_test,
            "A_rawlabel_test": A_rawlabel_test,
        },
        "calibration": {
            "a0": a0,
            "a1": a1,
            "label_means": label_means,
        },
    }


def evaluate_threelevel_hidden_activity(
    model: OrdinalBottleneckClassifier,
    calib: Dict[str, np.ndarray],
    test: Dict[str, np.ndarray],
    device: str = "cpu",
    thresholds: Tuple[float, float] = (-1.0, 1.0),
    eval_band_halfwidth: float = 0.5,
) -> Dict[str, object]:
    pred_cal = predict_ordinal(model, calib["X"], device=device)
    pred_test = predict_ordinal(model, test["X"], device=device)

    a0, a1 = fit_affine_calibration(pred_cal["z"], calib["A"])
    A_hat_test = a0 + a1 * pred_test["z"]

    label_means = fit_classmean_baseline(calib["A"], calib["Y_clean"], num_classes=3)
    A_labelmean_test = apply_classmean_baseline(test["Y_clean"], label_means)
    A_rawlabel_test = test["Y_clean"].astype(np.float64)

    sign_align = 1.0 if a1 >= 0 else -1.0
    z_aligned_test = sign_align * pred_test["z"]

    A_test = np.asarray(test["A"], dtype=np.float64)
    band_mask = np.zeros_like(A_test, dtype=bool)
    for t in thresholds:
        band_mask |= np.abs(A_test - float(t)) <= float(eval_band_halfwidth)

    metrics = {
        "accuracy": multiclass_accuracy(test["Y_clean"], pred_test["probs"]),
        "nll": multiclass_nll(test["Y_clean"], pred_test["probs"]),
        "r2_latent_oos": compute_r2(A_test, A_hat_test),
        "r2_labelmean_oos": compute_r2(A_test, A_labelmean_test),
        "r2_rawlabel_oos": compute_r2(A_test, A_rawlabel_test),
        "spearman_aligned_z": safe_spearman(z_aligned_test, A_test),
        "band_fraction": float(np.mean(band_mask)),
    }

    if np.sum(band_mask) >= 10:
        metrics["r2_latent_band_oos"] = compute_r2(A_test[band_mask], A_hat_test[band_mask])
        metrics["r2_labelmean_band_oos"] = compute_r2(A_test[band_mask], A_labelmean_test[band_mask])
        metrics["r2_rawlabel_band_oos"] = compute_r2(A_test[band_mask], A_rawlabel_test[band_mask])
        metrics["spearman_band_aligned_z"] = safe_spearman(z_aligned_test[band_mask], A_test[band_mask])
    else:
        metrics["r2_latent_band_oos"] = np.nan
        metrics["r2_labelmean_band_oos"] = np.nan
        metrics["r2_rawlabel_band_oos"] = np.nan
        metrics["spearman_band_aligned_z"] = np.nan

    return {
        "metrics": metrics,
        "arrays": {
            "A_test": A_test,
            "Y_test": np.asarray(test["Y_clean"], dtype=np.int64),
            "z_test": np.asarray(pred_test["z"], dtype=np.float64),
            "z_aligned_test": z_aligned_test,
            "class_probs_test": np.asarray(pred_test["probs"], dtype=np.float64),
            "A_hat_test": A_hat_test,
            "A_labelmean_test": A_labelmean_test,
            "A_rawlabel_test": A_rawlabel_test,
            "band_mask": band_mask,
        },
        "calibration": {
            "a0": a0,
            "a1": a1,
            "label_means": label_means,
        },
    }


def build_threelevel_buffered_training_data(
    train: Dict[str, np.ndarray],
    thresholds: Tuple[float, float],
    delta: float,
) -> Dict[str, np.ndarray]:
    """
    Build buffered ordinal supervision for the cumulative-link targets.

    For threshold t_k, the ordinal target is 1{Y > k}. Samples within delta of t_k
    are masked out for that threshold-specific binary task.
    """
    A = np.asarray(train["A"], dtype=np.float64).reshape(-1)
    X = np.asarray(train["X"], dtype=np.float32)
    Y_obs = np.asarray(train["Y_obs"], dtype=np.int64).reshape(-1)

    num_thresholds = len(thresholds)
    targets = np.stack([(Y_obs > k).astype(np.float32) for k in range(num_thresholds)], axis=1)
    mask = np.ones_like(targets, dtype=np.float32)

    for k, t in enumerate(thresholds):
        if delta > 0.0:
            mask[:, k] = (np.abs(A - float(t)) >= float(delta)).astype(np.float32)

    task_supervision_fraction = float(mask.mean())
    full_supervision_fraction = float(np.mean(mask.sum(axis=1) == num_thresholds))
    any_supervision_fraction = float(np.mean(mask.sum(axis=1) > 0))

    pos_fracs = []
    for k in range(num_thresholds):
        mk = mask[:, k] > 0.5
        if np.any(mk):
            pos_fracs.append(float(np.mean(targets[mk, k])))
        else:
            pos_fracs.append(np.nan)

    return {
        "X": X,
        "targets": targets.astype(np.float32),
        "mask": mask.astype(np.float32),
        "task_supervision_fraction": task_supervision_fraction,
        "full_supervision_fraction": full_supervision_fraction,
        "any_supervision_fraction": any_supervision_fraction,
        "task_pos_fractions": np.asarray(pos_fracs, dtype=np.float64),
    }


def compute_task_pos_weights(mask: np.ndarray, targets: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    n_tasks = mask.shape[1]
    weights = np.ones(n_tasks, dtype=np.float64)

    for k in range(n_tasks):
        mk = mask[:, k] > 0.5
        if not np.any(mk):
            weights[k] = 1.0
            continue
        pos = np.sum(targets[mk, k] > 0.5)
        neg = np.sum(targets[mk, k] <= 0.5)
        if pos <= 0 or neg <= 0:
            weights[k] = 1.0
        else:
            weights[k] = float(neg / pos)
    return weights


def build_hill_anchor_training_data(
    train: Dict[str, np.ndarray],
    c_low_max: float,
    c_high_min: float,
    eta_train: float = 0.0,
    rng: Optional[np.random.RandomState] = None,
) -> Dict[str, np.ndarray]:
    """
    Build anchor-labeled training data from the extreme control regimes only.

    Low-control anchor:
        C <= c_low_max  -> surrogate label 0

    High-control anchor:
        C >= c_high_min -> surrogate label 1

    Intermediate controls are excluded from supervised training.
    """
    if rng is None:
        rng = np.random.RandomState(0)

    C = np.asarray(train["C"], dtype=np.float64).reshape(-1)
    X = np.asarray(train["X"], dtype=np.float32)
    A = np.asarray(train["A"], dtype=np.float32)

    low_mask = (C <= c_low_max)
    high_mask = (C >= c_high_min)
    anchor_mask = low_mask | high_mask

    if not np.any(anchor_mask):
        raise ValueError("No anchor samples selected. Adjust the anchor thresholds.")

    X_anchor = X[anchor_mask]
    A_anchor = A[anchor_mask]
    C_anchor = C[anchor_mask].astype(np.float32)

    # surrogate labels from control regime, not from thresholded A
    Y_anchor = high_mask[anchor_mask].astype(np.int64)

    if eta_train > 0.0:
        flip = rng.rand(len(Y_anchor)) < eta_train
        Y_anchor = Y_anchor.copy()
        Y_anchor[flip] = 1 - Y_anchor[flip]

    n_total = len(C)
    n_anchor = len(Y_anchor)
    n_neg = int(np.sum(Y_anchor == 0))
    n_pos = int(np.sum(Y_anchor == 1))

    if n_neg == 0 or n_pos == 0:
        raise ValueError(
            "Anchor construction produced only one class. "
            "Choose wider low/high anchor regions."
        )

    return {
        "X": X_anchor.astype(np.float32),
        "A_anchor": A_anchor.astype(np.float32),
        "C_anchor": C_anchor,
        "Y_anchor": Y_anchor.astype(np.int64),
        "n_total": int(n_total),
        "n_anchor": int(n_anchor),
        "anchor_fraction": float(n_anchor / n_total),
        "n_neg": n_neg,
        "n_pos": n_pos,
        "pos_fraction": float(n_pos / n_anchor),
    }
# =============================================================================
# Experiment runners
# =============================================================================
def run_hill_anchor_sweep(cfg: HiddenActivityConfig) -> Dict[str, pd.DataFrame]:
    raw_rows: List[Dict] = []

    for seed in cfg.seeds:
        print(f"[Hill anchor sweep] seed={seed}")
        set_all_seeds(seed)

        for w in cfg.hill_anchor_widths:
            if not (0.0 < w < 0.5 * cfg.hill_C_max):
                continue

            low_max = float(w)
            high_min = float(cfg.hill_C_max - w)
            strictness = float(1.0 - 2.0 * w / cfg.hill_C_max)
            anchor_fraction = float(2.0 * w / cfg.hill_C_max)

            print(f"  anchor_width={w:.2f}  strictness={strictness:.3f}")

            scm = HillActivitySCM(
                C_max=cfg.hill_C_max,
                n=cfg.hill_n,
                K=cfg.hill_K,
                sigma_x=cfg.hill_sigma_x,
                d=cfg.hill_d,
                seed=seed,
            )

            train = scm.sample(cfg.n_train, theta=cfg.hill_theta, eta=0.0)
            calib = scm.sample(cfg.n_calib, theta=cfg.hill_theta, eta=0.0)
            test = scm.sample(cfg.n_test, theta=cfg.hill_theta, eta=0.0)

            anchor_rng = np.random.RandomState(seed + 2000 + int(round(100 * cfg.hill_anchor_sweep_eta)))
            train_sup = build_hill_anchor_training_data(
                train=train,
                c_low_max=low_max,
                c_high_min=high_min,
                eta_train=cfg.hill_anchor_sweep_eta,
                rng=anchor_rng,
            )

            pos_weight = None
            if cfg.hill_balance_anchor_classes:
                pos_weight = train_sup["n_neg"] / max(train_sup["n_pos"], 1)

            loader = DataLoader(
                XYDataset(train_sup["X"], train_sup["Y_anchor"]),
                batch_size=cfg.batch_size,
                shuffle=True,
                num_workers=cfg.num_workers,
                pin_memory=torch.cuda.is_available(),
            )

            model = BinaryBottleneckClassifier(input_dim=cfg.hill_d, hidden_dim=cfg.hidden_dim)
            model = train_binary_classifier(
                model=model,
                dataloader=loader,
                num_epochs=cfg.num_epochs,
                lr=cfg.lr,
                device=cfg.device,
                pos_weight=pos_weight,
            )

            eval_res = evaluate_binary_hidden_activity(
                model=model,
                calib=calib,
                test=test,
                device=cfg.device,
                middle_interval=(low_max, high_min),
            )

            for metric_name, value in eval_res["metrics"].items():
                raw_rows.append({
                    "seed": seed,
                    "anchor_width": float(w),
                    "anchor_strictness": strictness,
                    "anchor_fraction_theory": anchor_fraction,
                    "eta_train": float(cfg.hill_anchor_sweep_eta),
                    "metric": metric_name,
                    "value": float(value),
                })

            raw_rows.extend([
                {
                    "seed": seed,
                    "anchor_width": float(w),
                    "anchor_strictness": strictness,
                    "anchor_fraction_theory": anchor_fraction,
                    "eta_train": float(cfg.hill_anchor_sweep_eta),
                    "metric": "anchor_fraction",
                    "value": float(train_sup["anchor_fraction"]),
                },
                {
                    "seed": seed,
                    "anchor_width": float(w),
                    "anchor_strictness": strictness,
                    "anchor_fraction_theory": anchor_fraction,
                    "eta_train": float(cfg.hill_anchor_sweep_eta),
                    "metric": "anchor_pos_fraction",
                    "value": float(train_sup["pos_fraction"]),
                },
            ])

            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    raw_df = pd.DataFrame(raw_rows)

    summary_df = summarize_long_df(
        raw_df,
        group_cols=["anchor_width", "anchor_strictness", "anchor_fraction_theory", "eta_train", "metric"],
        value_col="value",
        ci_z=cfg.ci_z,
    )

    report_df = build_metric_report(
        summary_df=summary_df,
        eta_col="anchor_strictness",
        metric_order=[
            "r2_latent_oos",
            "r2_latent_mid_oos",
            "r2_labelmean_oos",
            "r2_labelmean_mid_oos",
            "spearman_aligned_z",
            "accuracy",
            "anchor_fraction",
        ],
        metric_display={
            "r2_latent_oos": "OOS $R^2(\\hat A_z,A)$",
            "r2_latent_mid_oos": "Mid OOS $R^2(\\hat A_z,A)$",
            "r2_labelmean_oos": "OOS $R^2(\\hat A_Y,A)$",
            "r2_labelmean_mid_oos": "Mid OOS $R^2(\\hat A_Y,A)$",
            "spearman_aligned_z": "Spearman$(z_{al},A)$",
            "accuracy": "Accuracy",
            "anchor_fraction": "Anchor fraction",
        },
    )

    return {
        "raw_metrics": raw_df,
        "summary_metrics": summary_df,
        "report_table": report_df,
    }


def run_hill_experiment(cfg: HiddenActivityConfig) -> Dict[str, pd.DataFrame]:
    raw_metric_rows: List[Dict] = []
    c_curve_rows: List[Dict] = []
    a_curve_rows: List[Dict] = []

    for seed in cfg.seeds:
        print(f"[Hill] seed={seed}")
        set_all_seeds(seed)

        for eta in cfg.hill_noise_levels:
            print(f"  eta_train={eta:.2f}")

            scm = HillActivitySCM(
                C_max=cfg.hill_C_max,
                n=cfg.hill_n,
                K=cfg.hill_K,
                sigma_x=cfg.hill_sigma_x,
                d=cfg.hill_d,
                seed=seed,
            )

            # clean SCM draws
            train = scm.sample(cfg.n_train, theta=cfg.hill_theta, eta=0.0)
            calib = scm.sample(cfg.n_calib, theta=cfg.hill_theta, eta=0.0)
            test = scm.sample(cfg.n_test, theta=cfg.hill_theta, eta=0.0)

            # anchor-only supervision
            anchor_rng = np.random.RandomState(seed + 1000 + int(round(100 * eta)))
            train_sup = build_hill_anchor_training_data(
                train=train,
                c_low_max=cfg.hill_anchor_low_max,
                c_high_min=cfg.hill_anchor_high_min,
                eta_train=eta,
                rng=anchor_rng,
            )

            X_train_sup = train_sup["X"]
            Y_train_sup = train_sup["Y_anchor"]

            pos_weight = None
            if cfg.hill_balance_anchor_classes:
                pos_weight = train_sup["n_neg"] / max(train_sup["n_pos"], 1)

            raw_metric_rows.extend([
                {
                    "seed": seed,
                    "eta_train": float(eta),
                    "metric": "anchor_fraction",
                    "value": float(train_sup["anchor_fraction"]),
                },
                {
                    "seed": seed,
                    "eta_train": float(eta),
                    "metric": "anchor_pos_fraction",
                    "value": float(train_sup["pos_fraction"]),
                },
            ])

            loader = DataLoader(
                XYDataset(X_train_sup, Y_train_sup),
                batch_size=cfg.batch_size,
                shuffle=True,
                num_workers=cfg.num_workers,
                pin_memory=torch.cuda.is_available(),
            )

            model = BinaryBottleneckClassifier(input_dim=cfg.hill_d, hidden_dim=cfg.hidden_dim)
            model = train_binary_classifier(
                model=model,
                dataloader=loader,
                num_epochs=cfg.num_epochs,
                lr=cfg.lr,
                device=cfg.device,
                pos_weight=pos_weight,
            )

            eval_res = evaluate_binary_hidden_activity(
                model=model,
                calib=calib,
                test=test,
                device=cfg.device,
                middle_interval=(cfg.hill_anchor_low_max, cfg.hill_anchor_high_min),
            )

            for metric_name, value in eval_res["metrics"].items():
                raw_metric_rows.append({
                    "seed": seed,
                    "eta_train": float(eta),
                    "metric": metric_name,
                    "value": float(value),
                })

            if np.isclose(eta, cfg.hill_rep_eta):
                arr = eval_res["arrays"]

                c_edges = np.linspace(0.0, cfg.hill_C_max, cfg.hill_c_bins + 1)
                append_binned_rows(
                    rows=c_curve_rows,
                    seed=seed,
                    eta_train=eta,
                    x=arr["C_test"],
                    series_dict={
                        "A_true": arr["A_test"],
                        "A_hat": arr["A_hat_test"],
                        "A_labelmean": arr["A_labelmean_test"],
                    },
                    edges=c_edges,
                    x_name="C_mid",
                )

                a_edges = np.linspace(0.0, 1.0, cfg.hill_a_bins + 1)
                append_binned_rows(
                    rows=a_curve_rows,
                    seed=seed,
                    eta_train=eta,
                    x=arr["A_test"],
                    series_dict={
                        "A_hat": arr["A_hat_test"],
                        "A_labelmean": arr["A_labelmean_test"],
                        "A_rawlabel": arr["A_rawlabel_test"],
                    },
                    edges=a_edges,
                    x_name="A_mid",
                )

            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    raw_metrics_df = pd.DataFrame(raw_metric_rows)
    summary_metrics_df = summarize_long_df(
        raw_metrics_df,
        group_cols=["eta_train", "metric"],
        value_col="value",
        ci_z=cfg.ci_z,
    )

    hill_metric_display = {
        "r2_latent_oos": "OOS $R^2(\\hat A_z,A)$",
        "r2_latent_mid_oos": "Mid OOS $R^2(\\hat A_z,A)$",
        "r2_labelmean_oos": "OOS $R^2(\\hat A_Y,A)$",
        "r2_labelmean_mid_oos": "Mid OOS $R^2(\\hat A_Y,A)$",
        "r2_rawlabel_oos": "OOS $R^2(Y,A)$",
        "accuracy": "Accuracy",
        "spearman_aligned_z": "Spearman$(z_{al},A)$",
        "nll": "NLL",
        "anchor_fraction": "Anchor fraction",
        "anchor_pos_fraction": "Anchor pos fraction",
    }

    hill_report_df = build_metric_report(
        summary_df=summary_metrics_df,
        eta_col="eta_train",
        metric_order=[
            "r2_latent_oos",
            "r2_latent_mid_oos",
            "r2_labelmean_oos",
            "r2_labelmean_mid_oos",
            "r2_rawlabel_oos",
            "accuracy",
            "spearman_aligned_z",
            "nll",
            "anchor_fraction",
        ],
        metric_display=hill_metric_display,
    )

    c_curve_df = pd.DataFrame(c_curve_rows)
    c_curve_summary_df = summarize_long_df(
        c_curve_df,
        group_cols=["eta_train", "curve", "bin_id", "bin_mid", "C_mid"],
        value_col="value",
        ci_z=cfg.ci_z,
    )

    a_curve_df = pd.DataFrame(a_curve_rows)
    a_curve_summary_df = summarize_long_df(
        a_curve_df,
        group_cols=["eta_train", "curve", "bin_id", "bin_mid", "A_mid"],
        value_col="value",
        ci_z=cfg.ci_z,
    )

    return {
        "raw_metrics": raw_metrics_df,
        "summary_metrics": summary_metrics_df,
        "report_table": hill_report_df,
        "c_curve_raw": c_curve_df,
        "c_curve_summary": c_curve_summary_df,
        "a_curve_raw": a_curve_df,
        "a_curve_summary": a_curve_summary_df,
    }


def run_threelevel_experiment(cfg: HiddenActivityConfig) -> Dict[str, pd.DataFrame]:
    raw_metric_rows: List[Dict] = []
    a_curve_rows: List[Dict] = []

    for seed in cfg.seeds:
        print(f"[Three-level] seed={seed}")
        set_all_seeds(seed)

        for eta in cfg.three_noise_levels:
            print(f"  eta_train={eta:.2f}")
            scm = ThreeLevelActivitySCM(
                sigma_x=cfg.three_sigma_x,
                d=cfg.three_d,
                seed=seed,
            )

            train = scm.sample(cfg.n_train, eta=eta)
            calib = scm.sample(cfg.n_calib, eta=0.0)
            test = scm.sample(cfg.n_test, eta=0.0)

            train_sup = build_threelevel_buffered_training_data(
                train=train,
                thresholds=cfg.three_thresholds,
                delta=cfg.three_buffer_delta if cfg.three_use_buffered_supervision else 0.0,
            )

            task_pos_weights = None
            if cfg.three_task_supervision_balance:
                task_pos_weights = compute_task_pos_weights(train_sup["mask"], train_sup["targets"])

            loader = DataLoader(
                OrdinalMaskedDataset(train_sup["X"], train_sup["targets"], train_sup["mask"]),
                batch_size=cfg.batch_size,
                shuffle=True,
                num_workers=cfg.num_workers,
                pin_memory=torch.cuda.is_available(),
            )

            model = OrdinalBottleneckClassifier(
                input_dim=cfg.three_d,
                hidden_dim=cfg.hidden_dim,
                num_classes=3,
            )
            model = train_ordinal_classifier(
                model=model,
                dataloader=loader,
                num_epochs=cfg.num_epochs,
                lr=cfg.lr,
                device=cfg.device,
                task_pos_weights=task_pos_weights,
            )

            eval_res = evaluate_threelevel_hidden_activity(
                model=model,
                calib=calib,
                test=test,
                device=cfg.device,
                thresholds=cfg.three_thresholds,
                eval_band_halfwidth=cfg.three_eval_band_halfwidth,
            )

            for metric_name, value in eval_res["metrics"].items():
                raw_metric_rows.append({
                    "seed": seed,
                    "eta_train": float(eta),
                    "metric": metric_name,
                    "value": float(value),
                })

            raw_metric_rows.extend([
                {
                    "seed": seed,
                    "eta_train": float(eta),
                    "metric": "task_supervision_fraction",
                    "value": float(train_sup["task_supervision_fraction"]),
                },
                {
                    "seed": seed,
                    "eta_train": float(eta),
                    "metric": "full_supervision_fraction",
                    "value": float(train_sup["full_supervision_fraction"]),
                },
            ])

            if np.isclose(eta, cfg.three_rep_eta):
                arr = eval_res["arrays"]

                a_edges = np.linspace(
                    cfg.three_a_range[0],
                    cfg.three_a_range[1],
                    cfg.three_a_bins + 1,
                )
                append_binned_rows(
                    rows=a_curve_rows,
                    seed=seed,
                    eta_train=eta,
                    x=arr["A_test"],
                    series_dict={
                        "A_hat": arr["A_hat_test"],
                        "A_labelmean": arr["A_labelmean_test"],
                        "A_rawlabel": arr["A_rawlabel_test"],
                    },
                    edges=a_edges,
                    x_name="A_mid",
                )

            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    raw_metrics_df = pd.DataFrame(raw_metric_rows)
    summary_metrics_df = summarize_long_df(
        raw_metrics_df,
        group_cols=["eta_train", "metric"],
        value_col="value",
        ci_z=cfg.ci_z,
    )

    metric_display = {
        "r2_latent_oos": "OOS $R^2(\\hat A_z,A)$",
        "r2_latent_band_oos": "Band OOS $R^2(\\hat A_z,A)$",
        "r2_labelmean_oos": "OOS $R^2(\\hat A_Y,A)$",
        "r2_labelmean_band_oos": "Band OOS $R^2(\\hat A_Y,A)$",
        "r2_rawlabel_oos": "OOS $R^2(Y,A)$",
        "accuracy": "Accuracy",
        "spearman_aligned_z": "Spearman$(z_{al},A)$",
        "nll": "NLL",
        "task_supervision_fraction": "Task supervision fraction",
    }

    report_df = build_metric_report(
        summary_df=summary_metrics_df,
        eta_col="eta_train",
        metric_order=[
            "r2_latent_oos",
            "r2_latent_band_oos",
            "r2_labelmean_oos",
            "r2_labelmean_band_oos",
            "r2_rawlabel_oos",
            "accuracy",
            "spearman_aligned_z",
            "nll",
            "task_supervision_fraction",
        ],
        metric_display=metric_display,
    )

    a_curve_df = pd.DataFrame(a_curve_rows)
    a_curve_summary_df = summarize_long_df(
        a_curve_df,
        group_cols=["eta_train", "curve", "bin_id", "bin_mid", "A_mid"],
        value_col="value",
        ci_z=cfg.ci_z,
    )

    return {
        "raw_metrics": raw_metrics_df,
        "summary_metrics": summary_metrics_df,
        "report_table": report_df,
        "a_curve_raw": a_curve_df,
        "a_curve_summary": a_curve_summary_df,
    }


def run_threelevel_buffer_sweep(cfg: HiddenActivityConfig) -> Dict[str, pd.DataFrame]:
    raw_rows: List[Dict] = []

    for seed in cfg.seeds:
        print(f"[Three-level buffer sweep] seed={seed}")
        set_all_seeds(seed)

        for delta in cfg.three_buffer_deltas:
            print(f"  buffer_delta={delta:.2f}")

            scm = ThreeLevelActivitySCM(
                sigma_x=cfg.three_sigma_x,
                d=cfg.three_d,
                seed=seed,
            )

            train = scm.sample(cfg.n_train, eta=cfg.three_buffer_sweep_eta)
            calib = scm.sample(cfg.n_calib, eta=0.0)
            test = scm.sample(cfg.n_test, eta=0.0)

            train_sup = build_threelevel_buffered_training_data(
                train=train,
                thresholds=cfg.three_thresholds,
                delta=float(delta),
            )

            task_pos_weights = None
            if cfg.three_task_supervision_balance:
                task_pos_weights = compute_task_pos_weights(train_sup["mask"], train_sup["targets"])

            loader = DataLoader(
                OrdinalMaskedDataset(train_sup["X"], train_sup["targets"], train_sup["mask"]),
                batch_size=cfg.batch_size,
                shuffle=True,
                num_workers=cfg.num_workers,
                pin_memory=torch.cuda.is_available(),
            )

            model = OrdinalBottleneckClassifier(
                input_dim=cfg.three_d,
                hidden_dim=cfg.hidden_dim,
                num_classes=3,
            )
            model = train_ordinal_classifier(
                model=model,
                dataloader=loader,
                num_epochs=cfg.num_epochs,
                lr=cfg.lr,
                device=cfg.device,
                task_pos_weights=task_pos_weights,
            )

            eval_res = evaluate_threelevel_hidden_activity(
                model=model,
                calib=calib,
                test=test,
                device=cfg.device,
                thresholds=cfg.three_thresholds,
                eval_band_halfwidth=cfg.three_eval_band_halfwidth,
            )

            for metric_name, value in eval_res["metrics"].items():
                raw_rows.append({
                    "seed": seed,
                    "buffer_delta": float(delta),
                    "eta_train": float(cfg.three_buffer_sweep_eta),
                    "metric": metric_name,
                    "value": float(value),
                })

            raw_rows.extend([
                {
                    "seed": seed,
                    "buffer_delta": float(delta),
                    "eta_train": float(cfg.three_buffer_sweep_eta),
                    "metric": "task_supervision_fraction",
                    "value": float(train_sup["task_supervision_fraction"]),
                },
                {
                    "seed": seed,
                    "buffer_delta": float(delta),
                    "eta_train": float(cfg.three_buffer_sweep_eta),
                    "metric": "full_supervision_fraction",
                    "value": float(train_sup["full_supervision_fraction"]),
                },
            ])

            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    raw_df = pd.DataFrame(raw_rows)
    summary_df = summarize_long_df(
        raw_df,
        group_cols=["buffer_delta", "eta_train", "metric"],
        value_col="value",
        ci_z=cfg.ci_z,
    )

    report_df = build_metric_report(
        summary_df=summary_df,
        eta_col="buffer_delta",
        metric_order=[
            "r2_latent_oos",
            "r2_latent_band_oos",
            "r2_labelmean_oos",
            "r2_labelmean_band_oos",
            "accuracy",
            "spearman_aligned_z",
            "task_supervision_fraction",
        ],
        metric_display={
            "r2_latent_oos": "OOS $R^2(\\hat A_z,A)$",
            "r2_latent_band_oos": "Band OOS $R^2(\\hat A_z,A)$",
            "r2_labelmean_oos": "OOS $R^2(\\hat A_Y,A)$",
            "r2_labelmean_band_oos": "Band OOS $R^2(\\hat A_Y,A)$",
            "accuracy": "Accuracy",
            "spearman_aligned_z": "Spearman$(z_{al},A)$",
            "task_supervision_fraction": "Task supervision fraction",
        },
    )

    return {
        "raw_metrics": raw_df,
        "summary_metrics": summary_df,
        "report_table": report_df,
    }


def save_experiment_outputs(
    out_dir: Path,
    prefix: str,
    result: Dict[str, pd.DataFrame],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, df in result.items():
        path = out_dir / f"{prefix}_{key}.csv"
        df.to_csv(path, index=False)
