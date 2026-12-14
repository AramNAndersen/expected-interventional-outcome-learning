"""Entry points for the manuscript's multi-seed simulation runs."""
from dataclasses import asdict
import json


def run_calibration(study, root, device):
    from .calibration import benchmark_all_setups_over_seeds, sweep_eil_boundary_conditions

    seeds = range(10)
    shared = dict(n_train=20000, n_test=5000, batch_size=256, num_epochs=50)
    continuous = {**shared, "num_particles_train": 256, "num_particles_test": 512}
    folder = root / "calibration"
    if study == "benchmark":
        benchmark_all_setups_over_seeds(
            seeds, device=device, observed_discrete_kwargs=shared, observed_continuous_kwargs=shared,
            latent_discrete_kwargs=shared, latent_continuous_kwargs=continuous,
            save_prefix=folder / "all_setups_multiseed")
        return

    probs = [0.20, 0.35, 0.50, 0.60, 0.70, 0.80] if study != "noise" else [0.60]
    for setup, default_noise, grid, settings in [
        ("latent_discrete", 0.50, [0.25, 0.40, 0.50, 0.65, 0.80, 1.00], shared),
        ("latent_continuous", 0.15, [0.05, 0.10, 0.15, 0.20, 0.30, 0.40], continuous),
    ]:
        sweep_eil_boundary_conditions(
            setup, seeds, probs, [default_noise] if study == "design" else grid,
            device=device, base_runner_kwargs=settings, save_prefix=folder / f"boundary_{setup}_{study}")


def run_hidden_state(root, device):
    from .hidden_state import Config, run_baseline_experiment3, run_penetrance_robustness

    cfg = Config(device=device)
    folder = root / "hidden_state"
    folder.mkdir(parents=True, exist_ok=True)
    names = ("baseline_raw_metrics", "baseline_summary_metrics", "baseline_report_table",
             "baseline_aligned_score_bins_summary")
    for name, frame in zip(names, run_baseline_experiment3(cfg), strict=True):
        frame.to_csv(folder / f"experiment3_{name}.csv", index=False)
    for name, frame in zip(("raw_metrics", "summary_metrics"), run_penetrance_robustness(cfg), strict=True):
        frame.to_csv(folder / f"experiment3_penetrance_{name}.csv", index=False)


def run_activity(study, root, device):
    from .hidden_activity import (
        HiddenActivityConfig, run_hill_anchor_sweep, run_hill_experiment,
        run_threelevel_buffer_sweep, run_threelevel_experiment, save_experiment_outputs,
    )

    cfg = HiddenActivityConfig(device=device)
    root = root / "hidden_activity"
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(asdict(cfg), indent=2) + "\n", encoding="utf-8")
    if study == "hill":
        folder = root / "hill_binary"
        save_experiment_outputs(folder, "hill", run_hill_experiment(cfg))
        save_experiment_outputs(folder, "hill_anchor_sweep", run_hill_anchor_sweep(cfg))
    else:
        folder = root / "threelevel_ordinal"
        save_experiment_outputs(folder, "threelevel", run_threelevel_experiment(cfg))
        save_experiment_outputs(folder, "threelevel_buffer_sweep", run_threelevel_buffer_sweep(cfg))


def simulate(study, root, device):
    import torch

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("The requested CUDA device is unavailable.")
    if study in ("benchmark", "design", "noise", "phase"):
        run_calibration(study, root, device)
    elif study == "hidden-state":
        run_hidden_state(root, device)
    else:
        run_activity(study, root, device)
