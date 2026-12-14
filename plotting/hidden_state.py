"""Figure 2. Hidden-state recovery and control penetrance."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STORY_NAMES = {"ordered_control": "Ordered control", "extremes_center": "Extremes-vs-center"}


def make_figure(
    baseline_metrics_summary: pd.DataFrame,
    baseline_bins_summary: pd.DataFrame,
    penetrance_summary: pd.DataFrame,
    out_path: Path,
) -> None:
    """
    2x2 figure with larger text:
    A. control-label classification accuracy at baseline penetrance
    B. aligned-score-ordered latent-state curves at baseline penetrance
    C. latent recovery metrics at baseline penetrance
    D. penetrance robustness for latent recovery under q_alpha
    """
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.5))
    axes = axes.ravel()

    stories = list(STORY_NAMES)

    title_fs = 17
    label_fs = 16
    tick_fs = 15
    legend_fs = 15

    # ---------------------------------------------------------------
    # Panel A: classification accuracy
    # ---------------------------------------------------------------
    ax = axes[0]
    designs = ["alpha0", "alpha"]
    x = np.arange(len(stories))
    width = 0.32

    for j, design in enumerate(designs):
        sub = baseline_metrics_summary[
            (baseline_metrics_summary["metric"] == "accuracy") &
            (baseline_metrics_summary["split"] == design)
        ].copy()
        sub = sub.set_index("story").loc[stories].reset_index()

        xpos = x + (j - 0.5) * width
        ax.bar(
            xpos,
            sub["mean"].to_numpy(),
            width=width,
            yerr=(sub["ci_high"] - sub["mean"]).to_numpy(),
            capsize=5,
            label=r"$q_{\alpha_0}$" if design == "alpha0" else r"$q_{\alpha}$",
        )

    ax.set_xticks(x)
    ax.set_xticklabels([STORY_NAMES[s] for s in stories], rotation=10, fontsize=tick_fs)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Accuracy", fontsize=label_fs)
    ax.set_title("A. Control-label prediction", fontsize=title_fs)
    ax.legend(frameon=False, fontsize=legend_fs)
    ax.tick_params(labelsize=tick_fs)
    ax.grid(axis="y", alpha=0.25)

    # ---------------------------------------------------------------
    # Panel B: aligned score-ordered latent Y curves
    # ---------------------------------------------------------------
    ax = axes[1]
    for story in stories:
        sub = (
            baseline_bins_summary[baseline_bins_summary["story"] == story]
            .copy()
            .sort_values("bin_id")
        )
        ax.plot(
            sub["bin_mid"].to_numpy(),
            sub["mean"].to_numpy(),
            marker="o",
            markersize=6,
            linewidth=2.4,
            label=STORY_NAMES[story],
        )
        ax.fill_between(
            sub["bin_mid"].to_numpy(),
            sub["ci_low"].to_numpy(),
            sub["ci_high"].to_numpy(),
            alpha=0.18,
        )

    ax.set_xlabel("Aligned score quantile bin", fontsize=label_fs)
    ax.set_ylabel(r"Mean latent state $Y$", fontsize=label_fs)
    ax.set_title("B. Latent state ordered by aligned score", fontsize=title_fs)
    ax.legend(frameon=False, fontsize=legend_fs)
    ax.tick_params(labelsize=tick_fs)
    ax.grid(alpha=0.25)

    # ---------------------------------------------------------------
    # Panel C: latent recovery at baseline
    # ---------------------------------------------------------------
    ax = axes[2]
    recovery_sub = baseline_metrics_summary[
        (baseline_metrics_summary["split"] == "alpha") &
        (baseline_metrics_summary["metric"].isin(["spearman_logit", "r2_aligned_score"]))
    ].copy()

    metrics_order = ["spearman_logit", "r2_aligned_score"]
    metric_labels = {
        "spearman_logit": r"Spearman$(\ell_\theta(X), Y)$",
        "r2_aligned_score": r"Out-of-sample $R^2$",
    }

    x = np.arange(len(stories))
    width = 0.32

    for j, metric in enumerate(metrics_order):
        sub = recovery_sub[recovery_sub["metric"] == metric].copy()
        sub = sub.set_index("story").loc[stories].reset_index()

        xpos = x + (j - 0.5) * width
        ax.bar(
            xpos,
            sub["mean"].to_numpy(),
            width=width,
            yerr=(sub["ci_high"] - sub["mean"]).to_numpy(),
            capsize=5,
            label=metric_labels[metric],
        )

    ax.set_xticks(x)
    ax.set_xticklabels([STORY_NAMES[s] for s in stories], rotation=10, fontsize=tick_fs)
    ax.set_ylabel("Recovery metric", fontsize=label_fs)
    ax.set_title(r"C. Latent-state recovery under $q_{\alpha}$", fontsize=title_fs)
    ax.legend(frameon=False, fontsize=legend_fs)
    ax.tick_params(labelsize=tick_fs)
    ax.grid(axis="y", alpha=0.25)

    # ---------------------------------------------------------------
    # Panel D: penetrance robustness
    # ---------------------------------------------------------------
    ax = axes[3]

    color_map = {
        "ordered_control": "tab:blue",
        "extremes_center": "tab:orange",
    }
    linestyle_map = {
        "spearman_logit": "-",
        "r2_aligned_score": "--",
    }
    label_map = {
        ("ordered_control", "spearman_logit"): "Ordered: Spearman",
        ("ordered_control", "r2_aligned_score"): "Ordered: OOS $R^2$",
        ("extremes_center", "spearman_logit"): "Extremes-center: Spearman",
        ("extremes_center", "r2_aligned_score"): "Extremes-center: OOS $R^2$",
    }

    for story in stories:
        for metric in ["spearman_logit", "r2_aligned_score"]:
            sub = penetrance_summary[
                (penetrance_summary["story"] == story) &
                (penetrance_summary["split"] == "alpha") &
                (penetrance_summary["metric"] == metric)
            ].copy().sort_values("penetrance")

            xvals = sub["penetrance"].to_numpy()
            yvals = sub["mean"].to_numpy()
            ylo = sub["ci_low"].to_numpy()
            yhi = sub["ci_high"].to_numpy()

            ax.plot(
                xvals,
                yvals,
                color=color_map[story],
                linestyle=linestyle_map[metric],
                linewidth=2.4,
                marker="o",
                markersize=5.5,
                label=label_map[(story, metric)],
            )
            ax.fill_between(
                xvals,
                ylo,
                yhi,
                color=color_map[story],
                alpha=0.10,
            )

    ax.set_xlabel("Control penetrance", fontsize=label_fs)
    ax.set_ylabel("Recovery metric", fontsize=label_fs)
    ax.set_ylim(-0.05, 1.05)
    ax.set_title(r"D. Robustness to lack of penetrance under $q_{\alpha}$", fontsize=title_fs)
    ax.tick_params(labelsize=tick_fs)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=legend_fs, loc="best")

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
