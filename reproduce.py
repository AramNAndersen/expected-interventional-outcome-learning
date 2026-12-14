"""Render study outputs from saved data or rerun the simulations."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
FIGURES = {
    "1": "figure-1-phase-map.png",
    "2": "figure-2-hidden-state.png",
    "3": "figure-3-hill-activity.png",
    "S1": "figure-s1-boundary-sweeps.png",
    "S2": "figure-s2-paired-effects.png",
    "S3": "figure-s3-buffered-ordinal.png",
}


def render(label, data, output):
    import matplotlib
    matplotlib.use("Agg")
    import pandas as pd
    from plotting import calibration, hidden_state, hidden_activity

    path = output / FIGURES[label]
    if label in ("1", "S1", "S2"):
        plot = {"1": calibration.phase_map, "S1": calibration.boundary_sweeps,
                "S2": calibration.paired_effect_map}[label]
        plot(data / "calibration", path)
    elif label == "2":
        folder = data / "hidden_state"
        hidden_state.make_figure(
            pd.read_csv(folder / "experiment3_baseline_summary_metrics.csv"),
            pd.read_csv(folder / "experiment3_baseline_aligned_score_bins_summary.csv"),
            pd.read_csv(folder / "experiment3_penetrance_summary_metrics.csv"), path)
    else:
        folder = data / "hidden_activity"
        cfg = SimpleNamespace(**json.loads((folder / "config.json").read_text()))
        if label == "3":
            folder = folder / "hill_binary"
            hidden_activity.make_hill_figure(
                cfg, pd.read_csv(folder / "hill_anchor_sweep_summary_metrics.csv"),
                pd.read_csv(folder / "hill_summary_metrics.csv"),
                pd.read_csv(folder / "hill_c_curve_summary.csv"),
                pd.read_csv(folder / "hill_a_curve_summary.csv"), path)
        else:
            folder = folder / "threelevel_ordinal"
            hidden_activity.make_threelevel_figure(
                cfg, pd.read_csv(folder / "threelevel_buffer_sweep_summary_metrics.csv"),
                pd.read_csv(folder / "threelevel_summary_metrics.csv"),
                pd.read_csv(folder / "threelevel_a_curve_summary.csv"), path)
    print(path)


def tables(data, output):
    import numpy as np
    import pandas as pd

    raw = pd.read_csv(data / "calibration" / "all_setups_multiseed_raw.csv")
    groups = raw.groupby(["setup", "model", "eval_design"])["value"]
    cells = groups.agg(["mean", "std", "count"])
    half_width = 1.96 * cells["std"] / np.sqrt(cells["count"])
    estimates = [f"{m:.4f} [{m-w:.4f}, {m+w:.4f}]"
                 for m, w in zip(cells["mean"], half_width)]
    wide = pd.Series(estimates, index=cells.index).unstack("eval_design")
    models = ["Naive ERM", "Class-balanced", "EIL (control-balanced)"]
    for number, target in enumerate(("observed", "latent"), 1):
        index = [(f"{target}_{scm}", model) for scm in ("discrete", "continuous") for model in models]
        frame = wide.loc[index, ["empirical", "balanced"]].reset_index()
        path = output / f"table-{number}.csv"
        frame.to_csv(path, index=False)
        print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    figs = sub.add_parser("figures", help="Render publication figures from saved CSVs.")
    figs.add_argument("--only", nargs="+", choices=FIGURES, default=list(FIGURES))
    for cmd, name in [(figs, "figures"), (sub.add_parser("tables"), "tables")]:
        cmd.add_argument("--data", type=Path, default=ROOT / "data")
        cmd.add_argument("--out", type=Path, default=ROOT / "build" / name)
    sim = sub.add_parser("simulate", help="Train the models and write fresh seed results.")
    sim.add_argument("study", choices=["benchmark", "design", "noise", "phase", "hidden-state", "hill", "ordinal"])
    sim.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    sim.add_argument("--out", type=Path, default=ROOT / "build" / "data")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == "figures":
        for label in args.only:
            render(label, args.data, args.out)
    elif args.command == "tables":
        tables(args.data, args.out)
    else:
        from experiments.run import simulate
        simulate(args.study, args.out, args.device)


if __name__ == "__main__":
    main()
