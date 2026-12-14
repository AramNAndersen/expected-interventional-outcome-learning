"""Figures 1, S1 and S2. Render the phase and boundary sweeps from the saved seed results."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.colors import BoundaryNorm, ListedColormap, TwoSlopeNorm
from matplotlib.gridspec import GridSpec

EIL_NAME = "EIL (control-balanced)"
NAIVE_NAME = "Naive ERM"
CLASS_NAME = "Class-balanced"
BEST_MODEL_ORDER = [NAIVE_NAME, CLASS_NAME, EIL_NAME]
BEST_MODEL_CODES = {m: i for i, m in enumerate(BEST_MODEL_ORDER)}
BEST_MODEL_CMAP = ListedColormap(["#1f77b4", "#ff7f0e", "#2ca02c"])
BEST_MODEL_NORM = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], BEST_MODEL_CMAP.N)
ADV_LABELS = {
    "eil_gain_vs_naive_balanced": "EIL gain vs Naive (balanced)",
    "eil_gain_vs_class_balanced": "EIL gain vs Class-balanced (balanced)",
    "eil_empirical_penalty_vs_naive": "EIL penalty vs Naive (empirical)",
}

ADV_COLORS = {
    "eil_gain_vs_naive_balanced": "#1f77b4",
    "eil_gain_vs_class_balanced": "#ff7f0e",
    "eil_empirical_penalty_vs_naive": "#666666",
}

def edges_from_centers(vals):
    vals = np.asarray(vals, dtype=float)
    if len(vals) == 1:
        return np.array([vals[0] - 0.5, vals[0] + 0.5])
    mids = 0.5 * (vals[:-1] + vals[1:])
    left = vals[0] - (mids[0] - vals[0])
    right = vals[-1] + (vals[-1] - mids[-1])
    return np.concatenate([[left], mids, [right]])


def summarize_best_model_cells(df_raw, xcol, ycol):
    """
    Choose the model with lowest mean balanced-design loss in each phase cell.
    """
    sub = df_raw[df_raw["eval_design"] == "balanced"].copy()

    mean_df = (
        sub.groupby([xcol, ycol, "model"], as_index=False)["value"]
        .mean()
        .rename(columns={"value": "mean_loss"})
    )

    best = (
        mean_df.sort_values("mean_loss")
        .groupby([xcol, ycol], as_index=False)
        .first()
    )
    best["best_code"] = best["model"].map(BEST_MODEL_CODES)
    return best


def make_matrix(df, value_col, xcol, ycol):
    xvals = np.sort(df[xcol].unique())
    yvals = np.sort(df[ycol].unique())
    mat = (
        df.pivot_table(index=ycol, columns=xcol, values=value_col, aggfunc="first")
        .reindex(index=yvals, columns=xvals)
        .to_numpy()
    )
    return xvals, yvals, mat


def draw_heatmap(ax, xvals, yvals, mat, title, xlabel, ylabel, cmap="coolwarm", center_zero=True, value_fmt="{:.3f}"):
    xedges = edges_from_centers(xvals)
    yedges = edges_from_centers(yvals)

    if center_zero:
        vmax = max(np.nanmax(np.abs(mat)), 1e-12)
        norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    else:
        norm = None

    mesh = ax.pcolormesh(xedges, yedges, mat, cmap=cmap, norm=norm, shading="auto")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    return mesh


def get_adv_curve(df, metric, xcol):
    sub = df[df["metric"] == metric].copy().sort_values(xcol)
    return sub[xcol].to_numpy(), sub["mean"].to_numpy(), sub["ci_low"].to_numpy(), sub["ci_high"].to_numpy()


def _nice_tv_label():
    return r"Design mismatch $\mathrm{TV}(\alpha,\alpha_0)$"


def _panel_advantage_plot(ax, df_adv, xcol, xlabel, title):
    metrics = [
        "eil_gain_vs_naive_balanced",
        "eil_gain_vs_class_balanced",
        "eil_empirical_penalty_vs_naive",
    ]

    for metric in metrics:
        x, y, lo, hi = get_adv_curve(df_adv, metric, xcol)
        ax.plot(x, y, lw=2.2, color=ADV_COLORS[metric], label=ADV_LABELS[metric])
        ax.fill_between(x, lo, hi, color=ADV_COLORS[metric], alpha=0.16)

    ax.axhline(0.0, color="black", lw=1.0, ls="--", alpha=0.8)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Loss difference")
    ax.grid(alpha=0.25)

def paired_effects(df, metric, xcol, ycol):
    cells = df.loc[df["metric"] == metric].groupby([xcol, ycol])["value"]
    summary = cells.agg(["mean", "std"]).reset_index()
    summary["dz"] = summary["mean"] / summary["std"].where(summary["std"] > 0)
    return summary


def save(fig, out_path):
    fig.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def phase_map(data, out_path):
    disc_raw = pd.read_csv(data / "boundary_latent_discrete_phase_raw.csv")
    cont_raw = pd.read_csv(data / "boundary_latent_continuous_phase_raw.csv")
    disc_best = summarize_best_model_cells(disc_raw, "tv_alpha", "sigma")
    cont_best = summarize_best_model_cells(cont_raw, "tv_alpha", "sigma_x")
    fig = plt.figure(figsize=(11, 4.5))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1, 1, 0.06], wspace=0.32)

    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    cax = fig.add_subplot(gs[0, 2])

    xv, yv, mat = make_matrix(disc_best, "best_code", "tv_alpha", "sigma")
    xedges = edges_from_centers(xv)
    yedges = edges_from_centers(yv)
    mesh0 = ax0.pcolormesh(
        xedges, yedges, mat,
        cmap=BEST_MODEL_CMAP,
        norm=BEST_MODEL_NORM,
        shading="auto"
    )
    ax0.set_title("Latent discrete\nBest model under $q_{\\alpha}$")
    ax0.set_xlabel(r"$\mathrm{TV}(\alpha,\alpha_0)$")
    ax0.set_ylabel(r"$\sigma$")

    xv, yv, mat = make_matrix(cont_best, "best_code", "tv_alpha", "sigma_x")
    xedges = edges_from_centers(xv)
    yedges = edges_from_centers(yv)
    mesh1 = ax1.pcolormesh(
        xedges, yedges, mat,
        cmap=BEST_MODEL_CMAP,
        norm=BEST_MODEL_NORM,
        shading="auto"
    )
    ax1.set_title("Latent continuous\nBest model under $q_{\\alpha}$")
    ax1.set_xlabel(r"$\mathrm{TV}(\alpha,\alpha_0)$")
    ax1.set_ylabel(r"$\sigma_X$")

    cbar = fig.colorbar(mesh1, cax=cax, ticks=[0, 1, 2])
    cbar.ax.set_yticklabels(["Naive ERM", "Class-balanced", "EIL"])

    save(fig, out_path)


def paired_effect_map(data, out_path):
    disc_adv = pd.read_csv(data / "boundary_latent_discrete_phase_adv.csv")
    cont_adv = pd.read_csv(data / "boundary_latent_continuous_phase_adv.csv")
    disc_adv_naive = paired_effects(disc_adv, "eil_gain_vs_naive_balanced", "tv_alpha", "sigma")
    disc_adv_class = paired_effects(disc_adv, "eil_gain_vs_class_balanced", "tv_alpha", "sigma")

    cont_adv_naive = paired_effects(cont_adv, "eil_gain_vs_naive_balanced", "tv_alpha", "sigma_x")
    cont_adv_class = paired_effects(cont_adv, "eil_gain_vs_class_balanced", "tv_alpha", "sigma_x")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=144, sharex=False, sharey=False)

    specs_dz = [
        (axes[0, 0], disc_adv_naive, "tv_alpha", "sigma", "dz", "Latent discrete\nStandardized effect vs Naive", r"$\mathrm{TV}(\alpha,\alpha_0)$", r"$\sigma$"),
        (axes[0, 1], disc_adv_class, "tv_alpha", "sigma", "dz", "Latent discrete\nStandardized effect vs Class-balanced", r"$\mathrm{TV}(\alpha,\alpha_0)$", r"$\sigma$"),
        (axes[1, 0], cont_adv_naive, "tv_alpha", "sigma_x", "dz", "Latent continuous\nStandardized effect vs Naive", r"$\mathrm{TV}(\alpha,\alpha_0)$", r"$\sigma_X$"),
        (axes[1, 1], cont_adv_class, "tv_alpha", "sigma_x", "dz", "Latent continuous\nStandardized effect vs Class-balanced", r"$\mathrm{TV}(\alpha,\alpha_0)$", r"$\sigma_X$"),
    ]

    for ax, df, xcol, ycol, valcol, title, xlabel, ylabel in specs_dz:
        xv, yv, mat = make_matrix(df, valcol, xcol, ycol)
        mesh = draw_heatmap(ax, xv, yv, mat, title, xlabel, ylabel, cmap="coolwarm", center_zero=True, value_fmt="{:.2f}")
        cbar = fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(r"Paired effect size $d_z$")

    fig.tight_layout()
    save(fig, out_path)


def boundary_sweeps(data, out_path):
    dfs = {
        f"{short}_{sweep}_adv": pd.read_csv(data / f"boundary_latent_{setup}_{sweep}_adv_summary.csv")
        for short, setup in (("disc", "discrete"), ("cont", "continuous"))
        for sweep in ("design", "noise")
    }
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=144, sharey=False)

    # Design sweep
    _panel_advantage_plot(
        axes[0, 0],
        dfs["disc_design_adv"],
        xcol="tv_alpha",
        xlabel=_nice_tv_label(),
        title="Latent discrete: design sweep",
    )

    _panel_advantage_plot(
        axes[0, 1],
        dfs["cont_design_adv"],
        xcol="tv_alpha",
        xlabel=_nice_tv_label(),
        title="Latent continuous: design sweep",
    )

    # Noise sweep
    _panel_advantage_plot(
        axes[1, 0],
        dfs["disc_noise_adv"],
        xcol="sigma",
        xlabel=r"Observation ambiguity $\sigma$",
        title="Latent discrete: noise sweep",
    )

    _panel_advantage_plot(
        axes[1, 1],
        dfs["cont_noise_adv"],
        xcol="sigma_x",
        xlabel=r"Measurement noise $\sigma_X$",
        title="Latent continuous: noise sweep",
    )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save(fig, out_path)
