"""Hidden-state recovery under ordered and nonmonotone control labels (Section 5.5)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple, List

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim

from scipy.stats import spearmanr
from sklearn.metrics import r2_score, log_loss, accuracy_score


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

@dataclass
class Config:
    # data
    n_train: int = 20000
    n_test: int = 5000
    dim_x: int = 5
    sigma_y: float = 0.4
    sigma_x: float = 0.3

    # structural design
    alpha0: Tuple[float, ...] = (0.55, 0.25, 0.15, 0.05)   # empirical
    alpha: Tuple[float, ...] = (0.25, 0.25, 0.25, 0.25)    # target
    mu_z: Tuple[float, ...] = (-1.0, -0.2, 0.5, 1.2)

    # control groups defining the "ordered control" story
    inactive_group: Tuple[int, ...] = (0, 1)
    active_group: Tuple[int, ...] = (2, 3)

    # model / training
    hidden_dim: int = 64
    batch_size: int = 256
    lr: float = 1e-3
    n_epochs: int = 50
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # experiment
    seeds: Tuple[int, ...] = tuple(range(10))
    n_score_bins: int = 12

    # penetrance
    baseline_penetrance: float = 1.0
    penetrance_grid: Tuple[float, ...] = (0.10, 0.25, 0.40, 0.55, 0.70, 0.85, 1.00)


def set_all_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    try:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


# ---------------------------------------------------------------------
# SCM
# ---------------------------------------------------------------------

def nonlinear_embedding(y: np.ndarray, dim_x: int) -> np.ndarray:
    """
    Fixed nonlinear embedding g(y): R -> R^d.

    Base features:
        y, y^2, sin(pi y), cos(pi y), y^3
    """
    y = y.reshape(-1)
    base = np.stack(
        [
            y,
            y**2,
            np.sin(np.pi * y),
            np.cos(np.pi * y),
            y**3,
        ],
        axis=1,
    )

    if dim_x <= 5:
        return base[:, :dim_x]

    reps = math.ceil(dim_x / 5)
    tiled = np.tile(base, (1, reps))
    return tiled[:, :dim_x]


def apply_control_penetrance(
    mu_z: np.ndarray,
    penetrance: float,
    inactive_group: Tuple[int, ...],
    active_group: Tuple[int, ...],
) -> np.ndarray:
    """
    Shrink the separation between the inactive and active group centers while
    preserving within-group offsets.

    If penetrance = 1.0:
        returns the original mu_z.

    If penetrance -> 0:
        inactive and active group centers collapse toward a common midpoint,
        while within-group ordering is preserved.

    This models lack of penetrance of the causal control at the latent-state level.
    """
    if not (0.0 <= penetrance <= 1.0):
        raise ValueError("penetrance must be in [0, 1].")

    mu_z = np.asarray(mu_z, dtype=np.float64).copy()

    idx_inactive = np.array(inactive_group, dtype=int)
    idx_active = np.array(active_group, dtype=int)

    g0 = mu_z[idx_inactive].mean()
    g1 = mu_z[idx_active].mean()
    center = 0.5 * (g0 + g1)

    g0_pen = center + penetrance * (g0 - center)
    g1_pen = center + penetrance * (g1 - center)

    mu_new = mu_z.copy()

    # preserve within-group offsets
    mu_new[idx_inactive] = g0_pen + (mu_z[idx_inactive] - g0)
    mu_new[idx_active] = g1_pen + (mu_z[idx_active] - g1)

    return mu_new


def sample_scm(
    n: int,
    alpha: np.ndarray,
    mu_z: np.ndarray,
    sigma_y: float,
    sigma_x: float,
    dim_x: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sample from:
        Z ~ alpha
        Y | do(Z=z) ~ N(mu_z[z], sigma_y^2)
        X | Y=y ~ N(g(y), sigma_x^2 I)
    """
    k = len(alpha)
    Z = rng.choice(k, size=n, p=alpha)
    Y = rng.normal(loc=mu_z[Z], scale=sigma_y, size=n)
    G = nonlinear_embedding(Y, dim_x=dim_x)
    X = G + rng.normal(scale=sigma_x, size=G.shape)

    return (
        Z.astype(np.int64),
        Y.astype(np.float32),
        X.astype(np.float32),
    )


def make_datasets(
    cfg: Config,
    seed: int,
    penetrance: float,
) -> Dict[str, Dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)

    alpha0 = np.asarray(cfg.alpha0, dtype=np.float64)
    alpha = np.asarray(cfg.alpha, dtype=np.float64)
    mu_z_base = np.asarray(cfg.mu_z, dtype=np.float64)

    mu_z_pen = apply_control_penetrance(
        mu_z=mu_z_base,
        penetrance=penetrance,
        inactive_group=cfg.inactive_group,
        active_group=cfg.active_group,
    )

    Z_train, Y_train, X_train = sample_scm(
        n=cfg.n_train,
        alpha=alpha0,
        mu_z=mu_z_pen,
        sigma_y=cfg.sigma_y,
        sigma_x=cfg.sigma_x,
        dim_x=cfg.dim_x,
        rng=rng,
    )

    Z_test0, Y_test0, X_test0 = sample_scm(
        n=cfg.n_test,
        alpha=alpha0,
        mu_z=mu_z_pen,
        sigma_y=cfg.sigma_y,
        sigma_x=cfg.sigma_x,
        dim_x=cfg.dim_x,
        rng=rng,
    )

    Z_testa, Y_testa, X_testa = sample_scm(
        n=cfg.n_test,
        alpha=alpha,
        mu_z=mu_z_pen,
        sigma_y=cfg.sigma_y,
        sigma_x=cfg.sigma_x,
        dim_x=cfg.dim_x,
        rng=rng,
    )

    return {
        "train": {"Z": Z_train, "Y": Y_train, "X": X_train},
        "test_alpha0": {"Z": Z_test0, "Y": Y_test0, "X": X_test0},
        "test_alpha": {"Z": Z_testa, "Y": Y_testa, "X": X_testa},
    }


# ---------------------------------------------------------------------
# Control stories
# ---------------------------------------------------------------------

def labels_ordered_control(Z: np.ndarray) -> np.ndarray:
    """
    Ordered control story:
        {0,1} -> 0
        {2,3} -> 1
    """
    return (Z >= 2).astype(np.int64)


def labels_extremes_vs_center(Z: np.ndarray) -> np.ndarray:
    """
    Structured negative control:
        {0,3} -> 0   (extremes)
        {1,2} -> 1   (center)
    """
    return np.isin(Z, [1, 2]).astype(np.int64)


STORIES = {
    "ordered_control": {
        "label_fn": labels_ordered_control,
        "display": "Ordered control",
    },
    "extremes_center": {
        "label_fn": labels_extremes_vs_center,
        "display": "Extremes-vs-center",
    },
}


# ---------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------

class ControlLatentNet(nn.Module):
    """
    MLP with a 1D bottleneck s_theta(X) and a final binary logit.
    """

    def __init__(self, dim_x: int, hidden_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim_x, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)   # bottleneck score s(X)
        self.out = nn.Linear(1, 1)            # final logit

        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.activation(self.fc1(x))
        s = self.fc2(h)
        logits = self.out(s)
        return logits.squeeze(-1), s.squeeze(-1)


# ---------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------

def train_eil_model(
    cfg: Config,
    datasets: Dict[str, Dict[str, np.ndarray]],
    story_name: str,
) -> ControlLatentNet:
    device = torch.device(cfg.device)

    alpha0 = np.asarray(cfg.alpha0, dtype=np.float64)
    alpha = np.asarray(cfg.alpha, dtype=np.float64)
    w_z = alpha / alpha0
    w_t = torch.tensor(w_z, dtype=torch.float32, device=device)

    X = datasets["train"]["X"]
    Z = datasets["train"]["Z"]
    y_train = STORIES[story_name]["label_fn"](Z)

    idx = np.arange(len(X))

    model = ControlLatentNet(dim_x=cfg.dim_x, hidden_dim=cfg.hidden_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr)
    criterion = nn.BCEWithLogitsLoss(reduction="none")

    model.train()
    for _ in range(cfg.n_epochs):
        np.random.shuffle(idx)

        for start in range(0, len(X), cfg.batch_size):
            take = idx[start:start + cfg.batch_size]

            xb = torch.tensor(X[take], dtype=torch.float32, device=device)
            zb = torch.tensor(Z[take], dtype=torch.long, device=device)
            yb = torch.tensor(y_train[take], dtype=torch.float32, device=device)

            logits, _ = model(xb)
            loss_vec = criterion(logits, yb)
            loss = (w_t[zb] * loss_vec).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    return model


# ---------------------------------------------------------------------
# Prediction utilities
# ---------------------------------------------------------------------

@torch.no_grad()
def predict_outputs(
    cfg: Config,
    model: ControlLatentNet,
    X: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Returns:
        raw_score      : bottleneck s(X)
        aligned_score  : sign-aligned bottleneck
        logit          : final classifier logit
        prob           : sigmoid(logit)
        out_weight     : scalar output-layer weight
    """
    device = torch.device(cfg.device)
    model.eval()

    x_t = torch.tensor(X, dtype=torch.float32, device=device)
    logits, raw_score = model(x_t)

    logits_np = logits.detach().cpu().numpy().reshape(-1)
    raw_score_np = raw_score.detach().cpu().numpy().reshape(-1)
    prob_np = 1.0 / (1.0 + np.exp(-logits_np))

    out_weight = float(model.out.weight.detach().cpu().numpy().reshape(-1)[0])
    sign = 1.0 if out_weight >= 0.0 else -1.0
    aligned_score_np = sign * raw_score_np

    return {
        "raw_score": raw_score_np,
        "aligned_score": aligned_score_np,
        "logit": logits_np,
        "prob": prob_np,
        "out_weight": np.array([out_weight], dtype=np.float64),
    }


# ---------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------

def evaluate_classification(
    y_true: np.ndarray,
    probs: np.ndarray,
) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    probs = np.asarray(probs, dtype=np.float64).reshape(-1)
    probs = np.clip(probs, 1e-8, 1.0 - 1e-8)

    y_pred = (probs >= 0.5).astype(np.int64)

    acc = accuracy_score(y_true, y_pred)
    nll = log_loss(y_true, probs, labels=[0, 1])

    return {
        "accuracy": float(acc),
        "nll": float(nll),
    }


def evaluate_latent_recovery(
    y_true: np.ndarray,
    aligned_score: np.ndarray,
    logit: np.ndarray,
    split_seed: int,
) -> Dict[str, float]:
    """
    Latent recovery under q_alpha:
    - Spearman between final logit and latent Y
    - out-of-sample affine R^2 using aligned bottleneck score
    """
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    aligned_score = np.asarray(aligned_score, dtype=np.float64).reshape(-1)
    logit = np.asarray(logit, dtype=np.float64).reshape(-1)

    rho_logit, _ = spearmanr(logit, y_true)
    if not np.isfinite(rho_logit):
        rho_logit = np.nan

    n = len(y_true)
    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(n)

    fit_idx = perm[: n // 2]
    eval_idx = perm[n // 2 :]

    s_fit = aligned_score[fit_idx]
    y_fit = y_true[fit_idx]
    s_eval = aligned_score[eval_idx]
    y_eval = y_true[eval_idx]

    s_mean = s_fit.mean()
    y_mean = y_fit.mean()

    num = np.sum((s_fit - s_mean) * (y_fit - y_mean))
    den = np.sum((s_fit - s_mean) ** 2) + 1e-12
    b = num / den
    a = y_mean - b * s_mean

    y_hat_eval = a + b * s_eval
    r2_oos = r2_score(y_eval, y_hat_eval)

    return {
        "spearman_logit": float(rho_logit),
        "r2_aligned_score": float(r2_oos),
        "a": float(a),
        "b": float(b),
    }


def compute_binned_latent_curve(
    y_true: np.ndarray,
    aligned_score: np.ndarray,
    n_bins: int,
) -> pd.DataFrame:
    """
    Sort by aligned score and compute mean latent Y within aligned-score quantile bins.
    """
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    aligned_score = np.asarray(aligned_score, dtype=np.float64).reshape(-1)

    order = np.argsort(aligned_score)
    y_sorted = y_true[order]

    n = len(y_sorted)
    bin_edges = np.linspace(0, n, n_bins + 1, dtype=int)

    rows = []
    for b in range(n_bins):
        lo = bin_edges[b]
        hi = bin_edges[b + 1]
        y_bin = y_sorted[lo:hi]

        rows.append({
            "bin_id": b + 1,
            "bin_mid": (b + 0.5) / n_bins,
            "y_mean": float(np.mean(y_bin)),
            "y_sd": float(np.std(y_bin, ddof=1)) if len(y_bin) > 1 else 0.0,
            "n_bin": int(len(y_bin)),
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------

def summarize_values(
    df: pd.DataFrame,
    group_cols: List[str],
    value_col: str = "value",
    ci_z: float = 1.96,
) -> pd.DataFrame:
    out = (
        df.groupby(group_cols)[value_col]
        .agg(["count", "mean", "std"])
        .reset_index()
        .rename(columns={"count": "n", "std": "sd"})
    )
    out["sd"] = out["sd"].fillna(0.0)
    out["se"] = out["sd"] / np.sqrt(out["n"])
    out["ci_low"] = out["mean"] - ci_z * out["se"]
    out["ci_high"] = out["mean"] + ci_z * out["se"]
    return out


def run_baseline_experiment3(
    cfg: Config,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw_metric_rows = []
    raw_bin_rows = []

    for seed in cfg.seeds:
        print(f"\n=== Baseline seed {seed} ===")
        set_all_seeds(seed)

        datasets = make_datasets(
            cfg=cfg,
            seed=seed,
            penetrance=cfg.baseline_penetrance,
        )

        for story in STORIES.keys():
            print(f"  -> Training story: {STORIES[story]['display']}")
            model = train_eil_model(cfg, datasets, story_name=story)

            # classification on both test designs
            for split_name, split_key in [("alpha0", "test_alpha0"), ("alpha", "test_alpha")]:
                Z = datasets[split_key]["Z"]
                X = datasets[split_key]["X"]
                y_label = STORIES[story]["label_fn"](Z)

                pred = predict_outputs(cfg, model, X)
                clf_metrics = evaluate_classification(y_label, pred["prob"])

                raw_metric_rows.extend([
                    {
                        "seed": seed,
                        "story": story,
                        "split": split_name,
                        "metric": "accuracy",
                        "value": clf_metrics["accuracy"],
                    },
                    {
                        "seed": seed,
                        "story": story,
                        "split": split_name,
                        "metric": "nll",
                        "value": clf_metrics["nll"],
                    },
                ])

            # latent recovery on q_alpha
            X = datasets["test_alpha"]["X"]
            Y = datasets["test_alpha"]["Y"]

            pred = predict_outputs(cfg, model, X)
            rec = evaluate_latent_recovery(
                y_true=Y,
                aligned_score=pred["aligned_score"],
                logit=pred["logit"],
                split_seed=seed + 10000,
            )

            raw_metric_rows.extend([
                {
                    "seed": seed,
                    "story": story,
                    "split": "alpha",
                    "metric": "spearman_logit",
                    "value": rec["spearman_logit"],
                },
                {
                    "seed": seed,
                    "story": story,
                    "split": "alpha",
                    "metric": "r2_aligned_score",
                    "value": rec["r2_aligned_score"],
                },
            ])

            bins_df = compute_binned_latent_curve(
                y_true=Y,
                aligned_score=pred["aligned_score"],
                n_bins=cfg.n_score_bins,
            )
            bins_df["seed"] = seed
            bins_df["story"] = story
            raw_bin_rows.append(bins_df)

    raw_metrics = pd.DataFrame(raw_metric_rows)
    raw_bins = pd.concat(raw_bin_rows, ignore_index=True)

    summary_metrics = summarize_values(
        raw_metrics,
        group_cols=["story", "split", "metric"],
        value_col="value",
    )

    summary_bins = summarize_values(
        raw_bins.rename(columns={"y_mean": "value"}),
        group_cols=["story", "bin_id", "bin_mid"],
        value_col="value",
    )

    summary_metrics["formatted"] = summary_metrics.apply(
        lambda r: f"{r['mean']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]",
        axis=1,
    )

    report_df = (
        summary_metrics
        .assign(colname=summary_metrics["metric"] + "_" + summary_metrics["split"])
        .pivot_table(index="story", columns="colname", values="formatted", aggfunc="first")
        .reset_index()
    )
    report_df["story"] = report_df["story"].map(lambda s: STORIES[s]["display"])

    return raw_metrics, summary_metrics, report_df, summary_bins


# ---------------------------------------------------------------------
# Penetrance robustness loop
# ---------------------------------------------------------------------

def run_penetrance_robustness(
    cfg: Config,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    raw_rows = []

    for penetrance in cfg.penetrance_grid:
        print(f"\n=== Penetrance = {penetrance:.2f} ===")

        for seed in cfg.seeds:
            set_all_seeds(seed)

            datasets = make_datasets(
                cfg=cfg,
                seed=seed,
                penetrance=penetrance,
            )

            for story in STORIES.keys():
                model = train_eil_model(cfg, datasets, story_name=story)

                # classification under both designs
                for split_name, split_key in [("alpha0", "test_alpha0"), ("alpha", "test_alpha")]:
                    Z = datasets[split_key]["Z"]
                    X = datasets[split_key]["X"]
                    y_label = STORIES[story]["label_fn"](Z)

                    pred = predict_outputs(cfg, model, X)
                    clf_metrics = evaluate_classification(y_label, pred["prob"])

                    raw_rows.extend([
                        {
                            "penetrance": penetrance,
                            "seed": seed,
                            "story": story,
                            "split": split_name,
                            "metric": "accuracy",
                            "value": clf_metrics["accuracy"],
                        },
                        {
                            "penetrance": penetrance,
                            "seed": seed,
                            "story": story,
                            "split": split_name,
                            "metric": "nll",
                            "value": clf_metrics["nll"],
                        },
                    ])

                # latent recovery under q_alpha
                X = datasets["test_alpha"]["X"]
                Y = datasets["test_alpha"]["Y"]

                pred = predict_outputs(cfg, model, X)
                rec = evaluate_latent_recovery(
                    y_true=Y,
                    aligned_score=pred["aligned_score"],
                    logit=pred["logit"],
                    split_seed=seed + 10000,
                )

                raw_rows.extend([
                    {
                        "penetrance": penetrance,
                        "seed": seed,
                        "story": story,
                        "split": "alpha",
                        "metric": "spearman_logit",
                        "value": rec["spearman_logit"],
                    },
                    {
                        "penetrance": penetrance,
                        "seed": seed,
                        "story": story,
                        "split": "alpha",
                        "metric": "r2_aligned_score",
                        "value": rec["r2_aligned_score"],
                    },
                ])

    raw_df = pd.DataFrame(raw_rows)

    summary_df = summarize_values(
        raw_df,
        group_cols=["penetrance", "story", "split", "metric"],
        value_col="value",
    )

    summary_df["formatted"] = summary_df.apply(
        lambda r: f"{r['mean']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]",
        axis=1,
    )

    return raw_df, summary_df
