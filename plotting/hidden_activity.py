"""Figures 3 and S3. Hill anchors and buffered ordinal supervision."""
from __future__ import annotations

from types import SimpleNamespace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def make_hill_figure(
    cfg: SimpleNamespace,
    anchor_sweep_summary_df: pd.DataFrame,
    summary_metrics_df: pd.DataFrame,
    c_curve_summary_df: pd.DataFrame,
    a_curve_summary_df: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.0))
    axes = axes.ravel()

    title_fs = cfg.title_fs
    label_fs = cfg.label_fs
    tick_fs = cfg.tick_fs
    legend_fs = cfg.legend_fs

    # -----------------------------------------------------------------
    # A. Anchor strictness sweep
    # -----------------------------------------------------------------
    ax = axes[0]
    sweep = anchor_sweep_summary_df.copy()

    for metric, label, color, linestyle, marker in [
        ("r2_latent_oos", r"Latent full-range $\hat A_z$", "tab:blue", "-", "o"),
        ("r2_latent_mid_oos", r"Latent middle-regime $\hat A_z$", "tab:blue", "--", "s"),
        ("r2_labelmean_oos", r"Label-only full-range $\hat A_Y$", "tab:green", "-", "^"),
        ("r2_labelmean_mid_oos", r"Label-only middle-regime $\hat A_Y$", "tab:green", "--", "D"),
    ]:
        sub = sweep[sweep["metric"] == metric].copy().sort_values("anchor_strictness")
        x = sub["anchor_strictness"].to_numpy()
        y = sub["mean"].to_numpy()
        lo = sub["ci_low"].to_numpy()
        hi = sub["ci_high"].to_numpy()

        ax.plot(x, y, color=color, linestyle=linestyle, marker=marker, linewidth=2.2, label=label)
        ax.fill_between(x, lo, hi, color=color, alpha=0.10)

    ax2 = ax.twinx()
    sub = sweep[sweep["metric"] == "anchor_fraction"].copy().sort_values("anchor_strictness")
    if len(sub) > 0:
        ax2.plot(
            sub["anchor_strictness"].to_numpy(),
            sub["mean"].to_numpy(),
            color="gray",
            linestyle=":",
            linewidth=2.0,
            label="Labeled anchor fraction",
        )
        ax2.set_ylabel("Labeled anchor fraction", fontsize=label_fs, color="gray")
        ax2.tick_params(axis="y", labelsize=tick_fs, colors="gray")

    ax.set_xlabel("Anchor strictness", fontsize=label_fs)
    ax.set_ylabel(r"Out-of-sample $R^2$", fontsize=label_fs)
    ax.set_title(
        rf"A. Stricter causal anchors improve latent interpolation (at $\eta={cfg.hill_anchor_sweep_eta:.1f}$)",
        fontsize=title_fs,
    )
    ax.tick_params(labelsize=tick_fs)
    ax.grid(alpha=0.25)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, frameon=False, fontsize=legend_fs, loc="lower left")

    # -----------------------------------------------------------------
    # B. Noise robustness at chosen anchor setting
    # -----------------------------------------------------------------
    ax = axes[1]
    for metric, label, style in [
        ("r2_latent_oos", r"Latent affine $\hat A_z$", dict(color="tab:blue", marker="o")),
        ("r2_labelmean_oos", r"Label-only $\hat A_Y = E[A \mid Y]$", dict(color="tab:green", marker="s")),
        ("r2_rawlabel_oos", r"Raw label surrogate $Y$", dict(color="tab:orange", marker="^")),
    ]:
        sub = summary_metrics_df[summary_metrics_df["metric"] == metric].copy().sort_values("eta_train")
        x = sub["eta_train"].to_numpy()
        y = sub["mean"].to_numpy()
        lo = sub["ci_low"].to_numpy()
        hi = sub["ci_high"].to_numpy()

        ax.plot(x, y, linewidth=2.4, label=label, **style)
        ax.fill_between(x, lo, hi, alpha=0.12, color=style["color"])

    ax.set_xlabel(r"Anchor-label noise $\eta$", fontsize=label_fs)
    ax.set_ylabel(r"Out-of-sample $R^2$", fontsize=label_fs)
    ax.set_title("B. Recovery of continuous activity from anchor-regime labels", fontsize=title_fs)
    ax.tick_params(labelsize=tick_fs)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=legend_fs)

    # -----------------------------------------------------------------
    # C. Hill curve reconstruction at representative eta
    # -----------------------------------------------------------------
    ax = axes[2]
    rep = c_curve_summary_df[np.isclose(c_curve_summary_df["eta_train"], cfg.hill_rep_eta)].copy()

    c_vals = np.linspace(0.0, cfg.hill_C_max, 300)
    true_curve = (c_vals ** cfg.hill_n) / (cfg.hill_K ** cfg.hill_n + c_vals ** cfg.hill_n)
    ax.plot(c_vals, true_curve, color="black", linewidth=2.3, label="True Hill curve")

    for curve_name, label, color in [
        ("A_hat", r"Latent affine $\hat A_z$", "tab:blue"),
        ("A_labelmean", r"Label-only $\hat A_Y$", "tab:green"),
    ]:
        sub = rep[rep["curve"] == curve_name].copy().sort_values("C_mid")
        x = sub["C_mid"].to_numpy()
        y = sub["mean"].to_numpy()
        lo = sub["ci_low"].to_numpy()
        hi = sub["ci_high"].to_numpy()

        ax.plot(x, y, color=color, linewidth=2.3, marker="o", label=label)
        ax.fill_between(x, lo, hi, color=color, alpha=0.12)

    ax.set_xlabel("Control value $C$", fontsize=label_fs)
    ax.set_ylabel("Recovered activity", fontsize=label_fs)
    ax.set_ylim(-0.05, 1.05)
    ax.set_title(
        rf"C. Recovery of the Hill curve at $\eta={cfg.hill_rep_eta:.1f}$",
        fontsize=title_fs,
    )
    ax.tick_params(labelsize=tick_fs)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=legend_fs)

    # -----------------------------------------------------------------
    # D. Predicted activity vs true activity
    # -----------------------------------------------------------------
    ax = axes[3]
    rep = a_curve_summary_df[np.isclose(a_curve_summary_df["eta_train"], cfg.hill_rep_eta)].copy()

    diag = np.linspace(0.0, 1.0, 200)
    ax.plot(diag, diag, linestyle="--", color="black", linewidth=1.6, label=r"$y=x$")

    for curve_name, label, color in [
        ("A_hat", r"Latent affine $\hat A_z$", "tab:blue"),
        ("A_labelmean", r"Label-only $\hat A_Y$", "tab:green"),
        ("A_rawlabel", r"Raw label surrogate $Y$", "tab:orange"),
    ]:
        sub = rep[rep["curve"] == curve_name].copy().sort_values("A_mid")
        x = sub["A_mid"].to_numpy()
        y = sub["mean"].to_numpy()
        lo = sub["ci_low"].to_numpy()
        hi = sub["ci_high"].to_numpy()

        ax.plot(x, y, color=color, linewidth=2.2, marker="o", label=label)
        ax.fill_between(x, lo, hi, color=color, alpha=0.12)

    ax.set_xlabel("True activity $A$", fontsize=label_fs)
    ax.set_ylabel("Predicted / surrogate activity", fontsize=label_fs)
    ax.set_title(
        rf"D. Activity regression at $\eta={cfg.hill_rep_eta:.1f}$",
        fontsize=title_fs,
    )
    ax.tick_params(labelsize=tick_fs)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=legend_fs)

    fig.subplots_adjust(
        left=0.07,
        right=0.985,
        top=0.93,
        bottom=0.10,
        wspace=0.28,
        hspace=0.32,
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_threelevel_figure(
    cfg: SimpleNamespace,
    buffer_sweep_summary_df: pd.DataFrame,
    summary_metrics_df: pd.DataFrame,
    a_curve_summary_df: pd.DataFrame,
    out_path: Path,
) -> None:
    if buffer_sweep_summary_df.empty:
        raise ValueError("buffer_sweep_summary_df is empty.")
    if summary_metrics_df.empty:
        raise ValueError("summary_metrics_df is empty.")
    if a_curve_summary_df.empty:
        raise ValueError("a_curve_summary_df is empty.")

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.0))
    axes = np.ravel(axes)

    title_fs = cfg.title_fs
    label_fs = cfg.label_fs
    tick_fs = cfg.tick_fs
    legend_fs = cfg.legend_fs

    # -----------------------------------------------------------------
    # A. Buffer sweep
    # -----------------------------------------------------------------
    ax = axes[0]
    sweep = buffer_sweep_summary_df.copy()

    for metric, label, color, linestyle, marker in [
        ("r2_latent_oos", r"Latent full-range $\hat A_z$", "tab:blue", "-", "o"),
        ("r2_latent_band_oos", r"Latent threshold-band $\hat A_z$", "tab:blue", "--", "s"),
        ("r2_labelmean_oos", r"Label-only full-range $\hat A_Y$", "tab:green", "-", "^"),
        ("r2_labelmean_band_oos", r"Label-only threshold-band $\hat A_Y$", "tab:green", "--", "D"),
    ]:
        sub = sweep[sweep["metric"] == metric].copy().sort_values("buffer_delta")
        if sub.empty:
            continue

        x = sub["buffer_delta"].to_numpy(dtype=float)
        y = sub["mean"].to_numpy(dtype=float)
        lo = sub["ci_low"].to_numpy(dtype=float)
        hi = sub["ci_high"].to_numpy(dtype=float)

        ax.plot(x, y, color=color, linestyle=linestyle, marker=marker, linewidth=2.2, label=label)
        ax.fill_between(x, lo, hi, color=color, alpha=0.10)

    ax2 = ax.twinx()
    sub = sweep[sweep["metric"] == "task_supervision_fraction"].copy().sort_values("buffer_delta")
    if not sub.empty:
        ax2.plot(
            sub["buffer_delta"].to_numpy(dtype=float),
            sub["mean"].to_numpy(dtype=float),
            color="gray",
            linestyle=":",
            linewidth=2.0,
            label="Task supervision fraction",
        )
        ax2.set_ylabel("Task supervision fraction", fontsize=label_fs, color="gray")
        ax2.tick_params(axis="y", labelsize=tick_fs, colors="gray")

    ax.set_xlabel(r"Threshold buffer $\delta$", fontsize=label_fs)
    ax.set_ylabel(r"Out-of-sample $R^2$", fontsize=label_fs)
    ax.set_title(
        rf"A. Buffered ordinal supervision improves threshold-band recovery (at $\eta={cfg.three_buffer_sweep_eta:.1f}$)",
        fontsize=title_fs,
    )
    ax.tick_params(labelsize=tick_fs)
    ax.grid(alpha=0.25)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, frameon=False, fontsize=legend_fs, loc="lower right")

    # -----------------------------------------------------------------
    # B. Noise robustness
    # -----------------------------------------------------------------
    ax = axes[1]
    for metric, label, style in [
        ("r2_latent_oos", r"Latent affine $\hat A_z$", dict(color="tab:blue", marker="o")),
        ("r2_labelmean_oos", r"Label-only $\hat A_Y = \mathrm{E}[A \mid Y]$", dict(color="tab:green", marker="s")),
        ("r2_rawlabel_oos", r"Raw label surrogate $Y$", dict(color="tab:orange", marker="^")),
    ]:
        sub = summary_metrics_df[summary_metrics_df["metric"] == metric].copy().sort_values("eta_train")
        if sub.empty:
            continue

        x = sub["eta_train"].to_numpy(dtype=float)
        y = sub["mean"].to_numpy(dtype=float)
        lo = sub["ci_low"].to_numpy(dtype=float)
        hi = sub["ci_high"].to_numpy(dtype=float)

        ax.plot(x, y, linewidth=2.4, label=label, **style)
        ax.fill_between(x, lo, hi, alpha=0.12, color=style["color"])

    ax.set_xlabel(r"Training-label noise $\eta$", fontsize=label_fs)
    ax.set_ylabel(r"Out-of-sample $R^2$", fontsize=label_fs)
    ax.set_title(
        rf"B. Ordinal latent-activity recovery with buffer $\delta={cfg.three_buffer_delta:.1f}$",
        fontsize=title_fs,
    )
    ax.tick_params(labelsize=tick_fs)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=legend_fs)

    # -----------------------------------------------------------------
    # C. Classification + monotonicity
    # -----------------------------------------------------------------
    ax = axes[2]
    for metric, label, style in [
        ("accuracy", "Clean-label accuracy", dict(color="tab:purple", marker="o")),
        ("spearman_aligned_z", r"Spearman$(z_{al},A)$", dict(color="tab:red", marker="s")),
    ]:
        sub = summary_metrics_df[summary_metrics_df["metric"] == metric].copy().sort_values("eta_train")
        if sub.empty:
            continue

        x = sub["eta_train"].to_numpy(dtype=float)
        y = sub["mean"].to_numpy(dtype=float)
        lo = sub["ci_low"].to_numpy(dtype=float)
        hi = sub["ci_high"].to_numpy(dtype=float)

        ax.plot(x, y, linewidth=2.4, label=label, **style)
        ax.fill_between(x, lo, hi, alpha=0.12, color=style["color"])

    ax.set_xlabel(r"Training-label noise $\eta$", fontsize=label_fs)
    ax.set_ylabel("Metric value", fontsize=label_fs)
    ax.set_ylim(-0.05, 1.05)
    ax.set_title(
        rf"C. Ordered-label prediction and latent ordering with buffer $\delta={cfg.three_buffer_delta:.1f}$",
        fontsize=title_fs,
    )
    ax.tick_params(labelsize=tick_fs)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=legend_fs)

    # -----------------------------------------------------------------
    # D. Predicted activity vs true activity
    # -----------------------------------------------------------------
    ax = axes[3]
    rep = a_curve_summary_df[np.isclose(a_curve_summary_df["eta_train"], cfg.three_rep_eta)].copy()

    x_diag = np.linspace(cfg.three_a_range[0], cfg.three_a_range[1], 200)
    ax.plot(x_diag, x_diag, linestyle="--", color="black", linewidth=1.6, label=r"$y=x$")

    for curve_name, label, color in [
        ("A_hat", r"Latent affine $\hat A_z$", "tab:blue"),
        ("A_labelmean", r"Label-only $\hat A_Y$", "tab:green"),
        ("A_rawlabel", r"Raw label surrogate $Y$", "tab:orange"),
    ]:
        sub = rep[rep["curve"] == curve_name].copy().sort_values("A_mid")
        if sub.empty:
            continue

        x = sub["A_mid"].to_numpy(dtype=float)
        y = sub["mean"].to_numpy(dtype=float)
        lo = sub["ci_low"].to_numpy(dtype=float)
        hi = sub["ci_high"].to_numpy(dtype=float)

        ax.plot(x, y, color=color, linewidth=2.2, marker="o", label=label)
        ax.fill_between(x, lo, hi, color=color, alpha=0.12)

    ax.set_xlabel("True activity $A$", fontsize=label_fs)
    ax.set_ylabel("Predicted / surrogate activity", fontsize=label_fs)
    ax.set_title(
        rf"D. Activity regression at $\eta={cfg.three_rep_eta:.1f}$",
        fontsize=title_fs,
    )
    ax.tick_params(labelsize=tick_fs)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=legend_fs)

    fig.subplots_adjust(
        left=0.07,
        right=0.985,
        top=0.93,
        bottom=0.10,
        wspace=0.28,
        hspace=0.32,
    )
    fig.savefig(str(out_path), dpi=300, bbox_inches="tight")
    plt.close(fig)
