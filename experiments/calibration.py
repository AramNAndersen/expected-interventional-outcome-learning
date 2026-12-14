"""Observed- and latent-target calibration and intervention-design sweeps (Sections 5.2–5.4)."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

class WeightedClassificationDataset(Dataset):
    def __init__(self, X, Y, Z, sample_weights=None):
        self.X = torch.from_numpy(np.asarray(X, dtype=np.float32))
        self.Y = torch.from_numpy(np.asarray(Y, dtype=np.int64))
        self.Z = torch.from_numpy(np.asarray(Z, dtype=np.int64))
        if sample_weights is None:
            self.sample_weights = torch.ones(len(self.X), dtype=torch.float32)
        else:
            self.sample_weights = torch.from_numpy(np.asarray(sample_weights, dtype=np.float32))

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx], self.Z[idx], self.sample_weights[idx]


class SoftClassificationDataset(Dataset):
    def __init__(self, X, soft_targets, Z, sample_weights=None):
        self.X = torch.from_numpy(np.asarray(X, dtype=np.float32))
        self.soft_targets = torch.from_numpy(np.asarray(soft_targets, dtype=np.float32))
        self.Z = torch.from_numpy(np.asarray(Z, dtype=np.int64))
        if sample_weights is None:
            self.sample_weights = torch.ones(len(self.X), dtype=torch.float32)
        else:
            self.sample_weights = torch.from_numpy(np.asarray(sample_weights, dtype=np.float32))

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.soft_targets[idx], self.Z[idx], self.sample_weights[idx]


class WeightedRegressionDataset(Dataset):
    def __init__(self, X, Y, Z, sample_weights=None):
        self.X = torch.from_numpy(np.asarray(X, dtype=np.float32))
        self.Y = torch.from_numpy(np.asarray(Y, dtype=np.float32))
        self.Z = torch.from_numpy(np.asarray(Z, dtype=np.int64))
        if sample_weights is None:
            self.sample_weights = torch.ones(len(self.X), dtype=torch.float32)
        else:
            self.sample_weights = torch.from_numpy(np.asarray(sample_weights, dtype=np.float32))

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx], self.Z[idx], self.sample_weights[idx]


# -----------------------------------------------------------------------------
# Models
# -----------------------------------------------------------------------------

class MLPClassifier(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=64, num_classes=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class MLPRegressor(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=64, output_dim=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.net(x)


# -----------------------------------------------------------------------------
# Training utilities
# -----------------------------------------------------------------------------

def train_hard_classifier(model, dataloader, num_epochs=50, lr=1e-3, device="cpu"):
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    model.train()

    for _ in range(num_epochs):
        for X, Y, _, w in dataloader:
            X = X.to(device)
            Y = Y.to(device)
            w = w.to(device)

            logits = model(X)
            log_probs = nn.functional.log_softmax(logits, dim=1)
            nll = -log_probs[torch.arange(Y.shape[0], device=device), Y]
            loss = (w * nll).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    return model


def train_soft_classifier(model, dataloader, num_epochs=50, lr=1e-3, device="cpu"):
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    model.train()

    for _ in range(num_epochs):
        for X, PI, _, w in dataloader:
            X = X.to(device)
            PI = PI.to(device)
            w = w.to(device)

            logits = model(X)
            log_probs = nn.functional.log_softmax(logits, dim=1)
            soft_nll = -(PI * log_probs).sum(dim=1)
            loss = (w * soft_nll).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    return model


def train_regressor(model, dataloader, num_epochs=50, lr=1e-3, device="cpu"):
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    model.train()

    for _ in range(num_epochs):
        for X, Y, _, w in dataloader:
            X = X.to(device)
            Y = Y.to(device)
            w = w.to(device)

            pred = model(X)
            mse = ((pred - Y) ** 2).sum(dim=1)
            loss = (w * mse).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    return model


@torch.no_grad()
def evaluate_hard_classifier(model, X, Y, device="cpu"):
    model.eval()
    model.to(device)
    X_t = torch.from_numpy(np.asarray(X, dtype=np.float32)).to(device)
    Y_t = torch.from_numpy(np.asarray(Y, dtype=np.int64)).to(device)

    logits = model(X_t)
    log_probs = nn.functional.log_softmax(logits, dim=1)
    nll = -log_probs[torch.arange(Y_t.shape[0], device=device), Y_t]
    return float(nll.mean().cpu())


@torch.no_grad()
def evaluate_soft_classifier(model, X, PI, device="cpu"):
    model.eval()
    model.to(device)
    X_t = torch.from_numpy(np.asarray(X, dtype=np.float32)).to(device)
    PI_t = torch.from_numpy(np.asarray(PI, dtype=np.float32)).to(device)

    logits = model(X_t)
    log_probs = nn.functional.log_softmax(logits, dim=1)
    soft_nll = -(PI_t * log_probs).sum(dim=1)
    return float(soft_nll.mean().cpu())


@torch.no_grad()
def evaluate_regressor(model, X, Y, device="cpu"):
    model.eval()
    model.to(device)
    X_t = torch.from_numpy(np.asarray(X, dtype=np.float32)).to(device)
    Y_t = torch.from_numpy(np.asarray(Y, dtype=np.float32)).to(device)

    pred = model(X_t)
    mse = ((pred - Y_t) ** 2).sum(dim=1)
    return float(mse.mean().cpu())


# -----------------------------------------------------------------------------
# Discrete SCM
# -----------------------------------------------------------------------------

def _normalize_prob_vector(p, name):
    p = np.asarray(p, dtype=np.float32)
    if p.ndim != 1:
        raise ValueError(f"{name} must be a 1D vector")
    if np.any(p < 0):
        raise ValueError(f"{name} contains negative values")
    s = float(p.sum())
    if s <= 0:
        raise ValueError(f"{name} must sum to a positive value")
    return (p / s).astype(np.float32)


def make_skewed_design(K=5, dominant_idx=0, p_main=0.60):
    """
    Convenience helper for sweeps over empirical design skew.
    Example:
        p_main = 0.20 -> uniform for K=5
        p_main = 0.60 -> original default skew for dominant_idx=0
    """
    if not (0 <= dominant_idx < K):
        raise ValueError("dominant_idx out of range")
    if not (0.0 < p_main < 1.0):
        raise ValueError("p_main must be in (0, 1)")
    if K == 1:
        return np.array([1.0], dtype=np.float32)

    rest = (1.0 - p_main) / (K - 1)
    alpha0 = np.full(K, rest, dtype=np.float32)
    alpha0[dominant_idx] = p_main
    return _normalize_prob_vector(alpha0, "alpha0")


def total_variation_distance(p, q):
    p = _normalize_prob_vector(p, "p")
    q = _normalize_prob_vector(q, "q")
    return 0.5 * float(np.abs(p - q).sum())


def kl_divergence(p, q, eps=1e-30):
    p = _normalize_prob_vector(p, "p")
    q = _normalize_prob_vector(q, "q")
    return float(np.sum(p * np.log((p + eps) / (q + eps))))


class DiscreteSCM:
    def __init__(
        self,
        K=5,
        C=4,
        sigma=0.5,
        seed=42,
        Theta=None,
        mu=None,
        alpha0=None,
        alpha=None,
    ):
        self.rng = np.random.RandomState(seed)
        self.K = K
        self.C = C
        self.sigma = float(sigma)

        Theta_default = np.array([
            [0.70, 0.20, 0.08, 0.02],
            [0.10, 0.70, 0.15, 0.05],
            [0.05, 0.10, 0.70, 0.15],
            [0.05, 0.05, 0.20, 0.70],
            [0.25, 0.25, 0.25, 0.25],
        ], dtype=np.float32)
        Theta = Theta_default if Theta is None else np.asarray(Theta, dtype=np.float32)
        if Theta.shape != (K, C):
            raise ValueError(f"Theta must have shape {(K, C)}, got {Theta.shape}")
        self.Theta = Theta / Theta.sum(axis=1, keepdims=True)

        mu_default = np.array([
            [0.0, 0.0],
            [3.0, 0.0],
            [0.0, 3.0],
            [3.0, 3.0],
        ], dtype=np.float32)
        mu = mu_default if mu is None else np.asarray(mu, dtype=np.float32)
        if mu.shape != (C, 2):
            raise ValueError(f"mu must have shape {(C, 2)}, got {mu.shape}")
        self.mu = mu

        alpha0_default = np.array([0.60, 0.20, 0.10, 0.08, 0.02], dtype=np.float32)
        alpha_default = np.ones(K, dtype=np.float32) / K

        self.alpha0 = _normalize_prob_vector(alpha0_default if alpha0 is None else alpha0, "alpha0")
        self.alpha = _normalize_prob_vector(alpha_default if alpha is None else alpha, "alpha")

        if len(self.alpha0) != K or len(self.alpha) != K:
            raise ValueError(f"alpha0 and alpha must have length K={K}")

    def sample(self, n, design="alpha0"):
        if design == "alpha0":
            design_vec = self.alpha0
        elif design == "alpha":
            design_vec = self.alpha
        else:
            raise ValueError("design must be 'alpha0' or 'alpha'")

        Z = self.rng.choice(self.K, size=n, p=design_vec)
        Y = np.array([self.rng.choice(self.C, p=self.Theta[z]) for z in Z], dtype=np.int64)
        X = self.mu[Y] + self.sigma * self.rng.randn(n, 2).astype(np.float32)
        return X.astype(np.float32), Y.astype(np.int64), Z.astype(np.int64)

    def posterior_y_given_zx(self, X, Z):
        X = np.asarray(X, dtype=np.float32)
        Z = np.asarray(Z, dtype=np.int64)

        diffs = X[:, None, :] - self.mu[None, :, :]
        sq = np.sum(diffs ** 2, axis=2)
        log_px_given_y = -0.5 * sq / (self.sigma ** 2)

        log_py_given_z = np.log(self.Theta[Z] + 1e-30)
        logits = log_py_given_z + log_px_given_y
        logits = logits - logits.max(axis=1, keepdims=True)

        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        return probs.astype(np.float32)



# -----------------------------------------------------------------------------
# Continuous SCM
# -----------------------------------------------------------------------------


class ContinuousSCM:
    def __init__(
        self,
        K=5,
        sigma_y=0.25,
        sigma_x=0.15,
        seed=42,
        m=None,
        alpha0=None,
        alpha=None,
        g_amplitude=0.5,
    ):
        self.rng = np.random.RandomState(seed)
        self.K = K
        self.sigma_y = float(sigma_y)
        self.sigma_x = float(sigma_x)
        self.g_amplitude = float(g_amplitude)

        m_default = np.array([
            [0.0, 0.0],
            [2.0, 0.0],
            [0.0, 2.0],
            [2.0, 2.0],
            [1.0, 1.0],
        ], dtype=np.float32)
        m = m_default if m is None else np.asarray(m, dtype=np.float32)
        if m.shape != (K, 2):
            raise ValueError(f"m must have shape {(K, 2)}, got {m.shape}")
        self.m = m

        alpha0_default = np.array([0.60, 0.20, 0.10, 0.08, 0.02], dtype=np.float32)
        alpha_default = np.ones(K, dtype=np.float32) / K

        self.alpha0 = _normalize_prob_vector(alpha0_default if alpha0 is None else alpha0, "alpha0")
        self.alpha = _normalize_prob_vector(alpha_default if alpha is None else alpha, "alpha")

        if len(self.alpha0) != K or len(self.alpha) != K:
            raise ValueError(f"alpha0 and alpha must have length K={K}")

    def g(self, Y):
        Y = np.asarray(Y, dtype=np.float32)
        y1 = Y[..., 0]
        y2 = Y[..., 1]
        x1 = y1 + self.g_amplitude * np.sin(y2)
        x2 = y2 + self.g_amplitude * np.sin(y1)
        return np.stack([x1, x2], axis=-1)

    def sample(self, n, design="alpha0"):
        if design == "alpha0":
            design_vec = self.alpha0
        elif design == "alpha":
            design_vec = self.alpha
        else:
            raise ValueError("design must be 'alpha0' or 'alpha'")

        Z = self.rng.choice(self.K, size=n, p=design_vec)
        Y = self.m[Z] + self.sigma_y * self.rng.randn(n, 2).astype(np.float32)
        X_clean = self.g(Y)
        X = X_clean + self.sigma_x * self.rng.randn(n, 2).astype(np.float32)
        return X.astype(np.float32), Y.astype(np.float32), Z.astype(np.int64)

    def posterior_mean_y_given_zx(self, X, Z, num_particles=2048, chunk_size=256, seed=777):
        X = np.asarray(X, dtype=np.float32)
        Z = np.asarray(Z, dtype=np.int64)
        n = len(X)
        out = np.zeros((n, 2), dtype=np.float32)
        rng = np.random.RandomState(seed)

        for z in range(self.K):
            idx = np.where(Z == z)[0]
            if len(idx) == 0:
                continue

            props = self.m[z] + self.sigma_y * rng.randn(num_particles, 2).astype(np.float32)
            g_props = self.g(props)

            for start in range(0, len(idx), chunk_size):
                take = idx[start:start + chunk_size]
                xb = X[take]
                diff = xb[:, None, :] - g_props[None, :, :]
                sq = np.sum(diff ** 2, axis=2)
                logw = -0.5 * sq / (self.sigma_x ** 2)
                logw = logw - logw.max(axis=1, keepdims=True)
                w = np.exp(logw)
                w /= w.sum(axis=1, keepdims=True)
                out[take] = w @ props

        return out.astype(np.float32)

def _safe_to_csv(df, path_like, index=False):
    path = Path(path_like)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index)


def run_discrete_observed_experiment(
    n_train=20000, n_test=5000, batch_size=256, num_epochs=50,
    device="cpu", seed=123, return_artifacts=False, scm_kwargs=None
):
    np.random.seed(seed)
    torch.manual_seed(seed)
    scm = DiscreteSCM(seed=seed, **(scm_kwargs or {}))

    X_train, Y_train, Z_train = scm.sample(n_train, design="alpha0")

    counts_y = np.bincount(Y_train, minlength=scm.C).astype(np.float64)
    freq_y = counts_y / counts_y.sum()
    u_y = 1.0 / np.maximum(freq_y, 1e-6)
    u_y /= u_y.mean()

    w_z = scm.alpha / scm.alpha0

    w_naive = np.ones_like(Y_train, dtype=np.float32)
    w_class = u_y[Y_train].astype(np.float32)
    w_eil = w_z[Z_train].astype(np.float32)

    dl_naive = DataLoader(
        WeightedClassificationDataset(X_train, Y_train, Z_train, w_naive),
        batch_size=batch_size, shuffle=True
    )
    dl_class = DataLoader(
        WeightedClassificationDataset(X_train, Y_train, Z_train, w_class),
        batch_size=batch_size, shuffle=True
    )
    dl_eil = DataLoader(
        WeightedClassificationDataset(X_train, Y_train, Z_train, w_eil),
        batch_size=batch_size, shuffle=True
    )

    X_test_emp, Y_test_emp, _ = scm.sample(n_test, design="alpha0")
    X_test_bal, Y_test_bal, _ = scm.sample(n_test, design="alpha")

    def make_model():
        return MLPClassifier(input_dim=2, hidden_dim=64, num_classes=scm.C)

    models = {
        "Naive ERM": train_hard_classifier(make_model(), dl_naive, num_epochs=num_epochs, device=device),
        "Class-balanced": train_hard_classifier(make_model(), dl_class, num_epochs=num_epochs, device=device),
        "EIL (control-balanced)": train_hard_classifier(make_model(), dl_eil, num_epochs=num_epochs, device=device),
    }

    res = {}
    for name, model in models.items():
        res[name] = {
            "nll_empirical": evaluate_hard_classifier(model, X_test_emp, Y_test_emp, device=device),
            "nll_balanced": evaluate_hard_classifier(model, X_test_bal, Y_test_bal, device=device),
        }

    if return_artifacts:
        return {
            "results": res,
            "models": models,
            "scm": scm,
            "train_data": (X_train, Y_train, Z_train),
            "test_empirical": (X_test_emp, Y_test_emp),
            "test_balanced": (X_test_bal, Y_test_bal),
        }
    return res


def run_continuous_observed_experiment(
    n_train=20000, n_test=5000, batch_size=256, num_epochs=50,
    device="cpu", seed=123, scm_kwargs=None
):
    np.random.seed(seed)
    torch.manual_seed(seed)
    scm = ContinuousSCM(seed=seed, **(scm_kwargs or {}))

    X_train, Y_train, Z_train = scm.sample(n_train, design="alpha0")
    w_z = scm.alpha / scm.alpha0

    k_bins = 5
    y1, y2 = Y_train[:, 0], Y_train[:, 1]
    edges1 = np.linspace(np.min(y1), np.max(y1), k_bins + 1)
    edges2 = np.linspace(np.min(y2), np.max(y2), k_bins + 1)
    b1 = np.clip(np.digitize(y1, edges1) - 1, 0, k_bins - 1)
    b2 = np.clip(np.digitize(y2, edges2) - 1, 0, k_bins - 1)
    bins = b1 * k_bins + b2

    counts = np.bincount(bins, minlength=k_bins * k_bins).astype(np.float64)
    freq = np.maximum(counts / counts.sum(), 1e-6)
    u_bins = 1.0 / freq
    u_bins /= u_bins.mean()

    w_naive = np.ones(len(X_train), dtype=np.float32)
    w_class = u_bins[bins].astype(np.float32)
    w_eil = w_z[Z_train].astype(np.float32)

    dl_naive = DataLoader(
        WeightedRegressionDataset(X_train, Y_train, Z_train, w_naive),
        batch_size=batch_size, shuffle=True
    )
    dl_class = DataLoader(
        WeightedRegressionDataset(X_train, Y_train, Z_train, w_class),
        batch_size=batch_size, shuffle=True
    )
    dl_eil = DataLoader(
        WeightedRegressionDataset(X_train, Y_train, Z_train, w_eil),
        batch_size=batch_size, shuffle=True
    )

    X_test_emp, Y_test_emp, _ = scm.sample(n_test, design="alpha0")
    X_test_bal, Y_test_bal, _ = scm.sample(n_test, design="alpha")

    def make_model():
        return MLPRegressor(input_dim=2, hidden_dim=64, output_dim=2)

    models = {
        "Naive ERM": train_regressor(make_model(), dl_naive, num_epochs=num_epochs, device=device),
        "Class-balanced": train_regressor(make_model(), dl_class, num_epochs=num_epochs, device=device),
        "EIL (control-balanced)": train_regressor(make_model(), dl_eil, num_epochs=num_epochs, device=device),
    }

    res = {}
    for name, model in models.items():
        res[name] = {
            "mse_empirical": evaluate_regressor(model, X_test_emp, Y_test_emp, device=device),
            "mse_balanced": evaluate_regressor(model, X_test_bal, Y_test_bal, device=device),
        }
    return res


# -----------------------------------------------------------------------------
# Latent-target calibration experiments
# -----------------------------------------------------------------------------

def run_discrete_latent_experiment(
    n_train=20000, n_test=5000, batch_size=256, num_epochs=50,
    device="cpu", seed=123, return_artifacts=False, scm_kwargs=None
):
    np.random.seed(seed)
    torch.manual_seed(seed)
    scm = DiscreteSCM(seed=seed, **(scm_kwargs or {}))

    X_train, _, Z_train = scm.sample(n_train, design="alpha0")
    PI_train = scm.posterior_y_given_zx(X_train, Z_train)

    counts_soft = PI_train.sum(axis=0)
    freq_soft = counts_soft / counts_soft.sum()
    u_y = 1.0 / np.maximum(freq_soft, 1e-6)
    u_y /= u_y.mean()

    w_z = scm.alpha / scm.alpha0

    w_naive = np.ones(len(X_train), dtype=np.float32)
    w_class = (PI_train @ u_y).astype(np.float32)
    w_eil = w_z[Z_train].astype(np.float32)

    dl_naive = DataLoader(
        SoftClassificationDataset(X_train, PI_train, Z_train, w_naive),
        batch_size=batch_size, shuffle=True
    )
    dl_class = DataLoader(
        SoftClassificationDataset(X_train, PI_train, Z_train, w_class),
        batch_size=batch_size, shuffle=True
    )
    dl_eil = DataLoader(
        SoftClassificationDataset(X_train, PI_train, Z_train, w_eil),
        batch_size=batch_size, shuffle=True
    )

    X_test_emp, _, Z_test_emp = scm.sample(n_test, design="alpha0")
    X_test_bal, _, Z_test_bal = scm.sample(n_test, design="alpha")
    PI_test_emp = scm.posterior_y_given_zx(X_test_emp, Z_test_emp)
    PI_test_bal = scm.posterior_y_given_zx(X_test_bal, Z_test_bal)

    def make_model():
        return MLPClassifier(input_dim=2, hidden_dim=64, num_classes=scm.C)

    models = {
        "Naive ERM": train_soft_classifier(make_model(), dl_naive, num_epochs=num_epochs, device=device),
        "Class-balanced": train_soft_classifier(make_model(), dl_class, num_epochs=num_epochs, device=device),
        "EIL (control-balanced)": train_soft_classifier(make_model(), dl_eil, num_epochs=num_epochs, device=device),
    }

    res = {}
    for name, model in models.items():
        res[name] = {
            "soft_nll_empirical": evaluate_soft_classifier(model, X_test_emp, PI_test_emp, device=device),
            "soft_nll_balanced": evaluate_soft_classifier(model, X_test_bal, PI_test_bal, device=device),
        }

    if return_artifacts:
        return {
            "results": res,
            "models": models,
            "scm": scm,
            "train_data": (X_train, Z_train, PI_train),
            "test_empirical": (X_test_emp, Z_test_emp, PI_test_emp),
            "test_balanced": (X_test_bal, Z_test_bal, PI_test_bal),
        }

    return res


def run_continuous_latent_experiment(
    n_train=12000, n_test=3000, batch_size=256, num_epochs=50,
    device="cpu", seed=123, num_particles_train=1024,
    num_particles_test=2048, scm_kwargs=None
):
    np.random.seed(seed)
    torch.manual_seed(seed)
    scm = ContinuousSCM(seed=seed, **(scm_kwargs or {}))

    X_train, _, Z_train = scm.sample(n_train, design="alpha0")
    M_train = scm.posterior_mean_y_given_zx(
        X_train, Z_train, num_particles=num_particles_train, seed=seed + 17
    )

    w_z = scm.alpha / scm.alpha0
    w_naive = np.ones(len(X_train), dtype=np.float32)

    k_bins = 5
    m1, m2 = M_train[:, 0], M_train[:, 1]
    edges1 = np.linspace(np.min(m1), np.max(m1), k_bins + 1)
    edges2 = np.linspace(np.min(m2), np.max(m2), k_bins + 1)
    b1 = np.clip(np.digitize(m1, edges1) - 1, 0, k_bins - 1)
    b2 = np.clip(np.digitize(m2, edges2) - 1, 0, k_bins - 1)
    bins = b1 * k_bins + b2

    counts = np.bincount(bins, minlength=k_bins * k_bins).astype(np.float64)
    freq = np.maximum(counts / counts.sum(), 1e-6)
    u_bins = 1.0 / freq
    u_bins /= u_bins.mean()

    w_class = u_bins[bins].astype(np.float32)
    w_eil = w_z[Z_train].astype(np.float32)

    dl_naive = DataLoader(
        WeightedRegressionDataset(X_train, M_train, Z_train, w_naive),
        batch_size=batch_size, shuffle=True
    )
    dl_class = DataLoader(
        WeightedRegressionDataset(X_train, M_train, Z_train, w_class),
        batch_size=batch_size, shuffle=True
    )
    dl_eil = DataLoader(
        WeightedRegressionDataset(X_train, M_train, Z_train, w_eil),
        batch_size=batch_size, shuffle=True
    )

    X_test_emp, _, Z_test_emp = scm.sample(n_test, design="alpha0")
    X_test_bal, _, Z_test_bal = scm.sample(n_test, design="alpha")
    M_test_emp = scm.posterior_mean_y_given_zx(
        X_test_emp, Z_test_emp, num_particles=num_particles_test, seed=seed + 29
    )
    M_test_bal = scm.posterior_mean_y_given_zx(
        X_test_bal, Z_test_bal, num_particles=num_particles_test, seed=seed + 43
    )

    def make_model():
        return MLPRegressor(input_dim=2, hidden_dim=64, output_dim=2)

    models = {
        "Naive ERM": train_regressor(make_model(), dl_naive, num_epochs=num_epochs, device=device),
        "Class-balanced": train_regressor(make_model(), dl_class, num_epochs=num_epochs, device=device),
        "EIL (control-balanced)": train_regressor(make_model(), dl_eil, num_epochs=num_epochs, device=device),
    }

    res = {}
    for name, model in models.items():
        res[name] = {
            "posterior_mean_mse_empirical": evaluate_regressor(model, X_test_emp, M_test_emp, device=device),
            "posterior_mean_mse_balanced": evaluate_regressor(model, X_test_bal, M_test_bal, device=device),
        }
    return res


_SETUP_RUNNERS = {
    "observed_discrete": run_discrete_observed_experiment,
    "observed_continuous": run_continuous_observed_experiment,
    "latent_discrete": run_discrete_latent_experiment,
    "latent_continuous": run_continuous_latent_experiment,
}


def _run_single_setup(setup_name, seed, device="cpu", runner_kwargs=None):
    runner_kwargs = deepcopy(runner_kwargs or {})

    if setup_name not in _SETUP_RUNNERS:
        raise ValueError(f"Unknown setup_name: {setup_name}")

    runner = _SETUP_RUNNERS[setup_name]

    if setup_name in {"observed_discrete", "latent_discrete"}:
        runner_kwargs["return_artifacts"] = False

    result = runner(seed=seed, device=device, **runner_kwargs)

    if result is None:
        raise RuntimeError(
            f"Runner '{setup_name}' returned None. "
            f"Check that the function ends with a return statement."
        )
    if not isinstance(result, dict):
        raise TypeError(
            f"Runner '{setup_name}' returned type {type(result).__name__}, expected dict."
        )

    return result

def _flatten_result_dict(setup_name, seed, result_dict):
    if not isinstance(result_dict, dict):
        raise TypeError(
            f"result_dict for setup '{setup_name}' must be a dict, got {type(result_dict).__name__}"
        )

    rows = []

    for model_name, metrics in result_dict.items():
        if not isinstance(metrics, dict):
            raise TypeError(
                f"Metrics for model '{model_name}' in setup '{setup_name}' "
                f"must be a dict, got {type(metrics).__name__}"
            )

        for metric_name, value in metrics.items():
            if metric_name.endswith("_empirical"):
                eval_design = "empirical"
            elif metric_name.endswith("_balanced"):
                eval_design = "balanced"
            else:
                eval_design = "unknown"

            if "nll" in metric_name:
                loss_name = "nll"
            elif "mse" in metric_name:
                loss_name = "mse"
            else:
                loss_name = metric_name

            rows.append({
                "setup": setup_name,
                "seed": seed,
                "model": model_name,
                "metric_name": metric_name,
                "loss_name": loss_name,
                "eval_design": eval_design,
                "value": float(value),
            })

    return rows


def _summarize_values(df, group_cols, value_col="value", ci_z=1.96):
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


def benchmark_all_setups_over_seeds(
    seeds,
    device="cpu",
    observed_discrete_kwargs=None,
    observed_continuous_kwargs=None,
    latent_discrete_kwargs=None,
    latent_continuous_kwargs=None,
    ci_z=1.96,
    save_prefix=None,
):
    """
    Runs all four setups over multiple seeds.

    Returns
    -------
    raw_df:
        One row per (setup, seed, model, metric).
    summary_df:
        Mean / sd / se / approx 95% CI by (setup, model, loss_name, eval_design).
    report_df:
        Wide reporting table with formatted strings.
    """
    kw_map = {
        "observed_discrete": deepcopy(observed_discrete_kwargs or {}),
        "observed_continuous": deepcopy(observed_continuous_kwargs or {}),
        "latent_discrete": deepcopy(latent_discrete_kwargs or {}),
        "latent_continuous": deepcopy(latent_continuous_kwargs or {}),
    }

    all_rows = []
    for seed in seeds:
        for setup_name in _SETUP_RUNNERS.keys():
            result_dict = _run_single_setup(
                setup_name=setup_name,
                seed=seed,
                device=device,
                runner_kwargs=kw_map[setup_name],
            )
            all_rows.extend(_flatten_result_dict(setup_name, seed, result_dict))

    raw_df = pd.DataFrame(all_rows)

    summary_df = _summarize_values(
        raw_df,
        group_cols=["setup", "model", "loss_name", "eval_design"],
        value_col="value",
        ci_z=ci_z,
    )

    summary_df["mean_sd"] = summary_df.apply(
        lambda r: f"{r['mean']:.4f} ± {r['sd']:.4f}", axis=1
    )
    summary_df["mean_ci95"] = summary_df.apply(
        lambda r: f"{r['mean']:.4f} [{r['ci_low']:.4f}, {r['ci_high']:.4f}]", axis=1
    )

    report_df = (
        summary_df.pivot_table(
            index=["setup", "loss_name", "eval_design"],
            columns="model",
            values="mean_ci95",
            aggfunc="first",
        )
        .reset_index()
    )

    if save_prefix is not None:
        _safe_to_csv(raw_df, f"{save_prefix}_raw.csv", index=False)
        _safe_to_csv(summary_df, f"{save_prefix}_summary.csv", index=False)
        _safe_to_csv(report_df, f"{save_prefix}_report.csv", index=False)

    return raw_df, summary_df, report_df


# -----------------------------------------------------------------------------
# Boundary condition sweeps
# -----------------------------------------------------------------------------

_NOISE_KEY_BY_SETUP = {
    "observed_discrete": "sigma",
    "latent_discrete": "sigma",
    "observed_continuous": "sigma_x",
    "latent_continuous": "sigma_x",
}


def _compute_eil_advantage_rows(raw_df, condition_cols):
    """
    Computes seed-level derived metrics:
    - balanced gain of EIL vs Naive
    - balanced gain of EIL vs Class-balanced
    - empirical penalty of EIL vs Naive
    """
    pivot = raw_df.pivot_table(
        index=condition_cols + ["seed", "setup", "loss_name"],
        columns=["model", "eval_design"],
        values="value",
        aggfunc="first",
    )

    rows = []
    for idx, row in pivot.iterrows():
        idx_dict = dict(zip(condition_cols + ["seed", "setup", "loss_name"], idx))

        naive_bal = row.get(("Naive ERM", "balanced"), np.nan)
        class_bal = row.get(("Class-balanced", "balanced"), np.nan)
        eil_bal = row.get(("EIL (control-balanced)", "balanced"), np.nan)

        naive_emp = row.get(("Naive ERM", "empirical"), np.nan)
        eil_emp = row.get(("EIL (control-balanced)", "empirical"), np.nan)

        rows.append({
            **idx_dict,
            "metric": "eil_gain_vs_naive_balanced",
            "value": float(naive_bal - eil_bal),
        })
        rows.append({
            **idx_dict,
            "metric": "eil_gain_vs_class_balanced",
            "value": float(class_bal - eil_bal),
        })
        rows.append({
            **idx_dict,
            "metric": "eil_empirical_penalty_vs_naive",
            "value": float(eil_emp - naive_emp),
        })

    return pd.DataFrame(rows)


def sweep_eil_boundary_conditions(
    setup_name,
    seeds,
    design_main_probs,
    noise_values,
    device="cpu",
    base_runner_kwargs=None,
    dominant_idx=0,
    target_alpha=None,
    ci_z=1.96,
    save_prefix=None,
):
    """
    Generic 2D sweep over:
    - empirical design skew alpha0 via p_main
    - observation noise / overlap via sigma or sigma_x

    Returns
    -------
    raw_df:
        All per-seed raw losses.
    raw_summary_df:
        Mean / sd / CI of the raw losses.
    adv_df:
        All per-seed derived EIL advantage metrics.
    adv_summary_df:
        Mean / sd / CI of the advantage metrics.
    """
    if setup_name not in _SETUP_RUNNERS:
        raise ValueError(f"Unknown setup_name: {setup_name}")

    base_runner_kwargs = deepcopy(base_runner_kwargs or {})
    scm_kwargs_base = deepcopy(base_runner_kwargs.get("scm_kwargs", {}))

    K = int(scm_kwargs_base.get("K", 5))
    if target_alpha is None:
        target_alpha = np.ones(K, dtype=np.float32) / K
    target_alpha = _normalize_prob_vector(target_alpha, "target_alpha")

    noise_key = _NOISE_KEY_BY_SETUP[setup_name]

    rows = []
    for p_main in design_main_probs:
        alpha0 = make_skewed_design(K=K, dominant_idx=dominant_idx, p_main=p_main)
        tv = total_variation_distance(target_alpha, alpha0)
        kl = kl_divergence(target_alpha, alpha0)

        for noise_val in noise_values:
            for seed in seeds:
                runner_kwargs = deepcopy(base_runner_kwargs)
                scm_kwargs = deepcopy(scm_kwargs_base)

                scm_kwargs["alpha0"] = alpha0
                scm_kwargs["alpha"] = target_alpha
                scm_kwargs[noise_key] = noise_val
                runner_kwargs["scm_kwargs"] = scm_kwargs

                result_dict = _run_single_setup(
                    setup_name=setup_name,
                    seed=seed,
                    device=device,
                    runner_kwargs=runner_kwargs,
                )

                this_rows = _flatten_result_dict(setup_name, seed, result_dict)
                for r in this_rows:
                    r["p_main"] = float(p_main)
                    r["tv_alpha"] = float(tv)
                    r["kl_alpha_vs_alpha0"] = float(kl)
                    r[noise_key] = float(noise_val)
                rows.extend(this_rows)

    raw_df = pd.DataFrame(rows)

    condition_cols = ["p_main", "tv_alpha", "kl_alpha_vs_alpha0", noise_key]

    raw_summary_df = _summarize_values(
        raw_df,
        group_cols=["setup", "model", "loss_name", "eval_design"] + condition_cols,
        value_col="value",
        ci_z=ci_z,
    )

    adv_df = _compute_eil_advantage_rows(raw_df, condition_cols=condition_cols)

    adv_summary_df = _summarize_values(
        adv_df,
        group_cols=["setup", "loss_name", "metric"] + condition_cols,
        value_col="value",
        ci_z=ci_z,
    )

    if save_prefix is not None:
        _safe_to_csv(raw_df, f"{save_prefix}_raw.csv", index=False)
        _safe_to_csv(raw_summary_df, f"{save_prefix}_raw_summary.csv", index=False)
        _safe_to_csv(adv_df, f"{save_prefix}_adv.csv", index=False)
        _safe_to_csv(adv_summary_df, f"{save_prefix}_adv_summary.csv", index=False)

    return raw_df, raw_summary_df, adv_df, adv_summary_df
