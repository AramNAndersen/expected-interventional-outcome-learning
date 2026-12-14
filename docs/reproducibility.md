# Reproducibility and figure provenance

The reference is the [May 31, 2026 manuscript](../manuscript/expected-interventional-outcome-learning.pdf). Each PNG below was located by comparing the decoded RGB image and alpha mask on its PDF page against candidates in the original experiment archive. All six matched at every pixel and were copied without re-encoding. Independently, every figure was redrawn from its archived CSV inputs and matched the corresponding PDF image pixel for pixel.

| Figure | PDF page | Dimensions (pixels) | Source PNG in the author's archive | Rendering entry point |
|---|---:|---:|---|---|
| [1](../figures/figure-1-phase-map.png) | 18 | 2595 × 1125 | `tables/figures_phase/phase_best_model_under_balanced.png` | [phase_map](../plotting/calibration.py) |
| [2](../figures/figure-2-hidden-state.png) | 20 | 4839 × 3196 | `experiment3_outputs/experiment3_main_figure_with_penetrance_1x4.png` | [make_figure](../plotting/hidden_state.py) |
| [3](../figures/figure-3-hill-activity.png) | 27 | 4784 × 3031 | `hidden_activity_outputs/hill_binary/hill_main_figure.png` | [make_hill_figure](../plotting/hidden_activity.py) |
| [S1](../figures/figure-s1-boundary-sweeps.png) | 68 | 2976 × 1994 | `tables/figures_boundary/latent_boundary_1d_sweeps.png` | [boundary_sweeps](../plotting/calibration.py) |
| [S2](../figures/figure-s2-paired-effects.png) | 69 | 2971 × 1969 | `tables/figures_phase/phase_standardized_effect_dz.png` | [paired_effect_map](../plotting/calibration.py) |
| [S3](../figures/figure-s3-buffered-ordinal.png) | 70 | 4825 × 3031 | `hidden_activity_outputs/threelevel_ordinal/threelevel_ordinal_figure.png` | [make_threelevel_figure](../plotting/hidden_activity.py) |

## Source scripts and inputs

The source filenames in this table omit the common prefix `Expected outcome learning - `. The simulations and final plotting routines are now split so that drawing a figure does not start model training.

| Result | Source script suffix | Inputs used to produce the publication plot or table |
|---|---|---|
| Tables 1–2 | `synthetic latent_calibration_revised_phase tests.py` | Ten-seed benchmark across the four setups. Means and 95% intervals are recomputed from `all_setups_multiseed_raw.csv`. |
| Fig. 1 | `synthetic latent_calibration_revised_phase tests.py` and `synthetic latent_calibration_phase tests signif plots.py` | The discrete and continuous `*_phase_raw.csv` files. Within each cell the winner minimizes mean loss under the balanced target design. |
| Fig. 2 | `hidden state experiments_expanded_revised w robustness.py` | Baseline metric summary, aligned-score-bin summary, and penetrance metric summary. The source filename ends in `1x4`; the four panels in the actual file form a 2 × 2 grid. |
| Fig. 3 | `hidden-activity experiments_revised_buffered_ordinal.py` | Hill anchor-sweep summary, noise-series summary, and the binned control and activity curves. The saved ten-seed config supplies the Hill parameters and representative noise level. |
| Fig. S1 | `synthetic latent_calibration_revised_phase tests.py` and `synthetic latent_calibration_phase tests plots.py` | The four `*_design_adv_summary.csv` and `*_noise_adv_summary.csv` files for discrete and continuous setups. |
| Fig. S2 | `synthetic latent_calibration_revised_phase tests.py` and `synthetic latent_calibration_phase tests signif plots.py` | The two `*_phase_adv.csv` files. Each cell shows the mean paired target-design loss difference divided by its sample standard deviation across seeds. |
| Fig. S3 | `hidden-activity experiments_revised_buffered_ordinal.py` | Ordinal buffer-sweep summary, noise-series summary, and the binned activity curve, using the saved ten-seed config. |

**Reading Figure S1.** The left column shows the discrete model and the right column the continuous model. The upper row varies design mismatch and the lower row varies measurement noise. The axis titles, plotted data, and archived scripts agree on the layout above.

## Check against the manuscript

After installing the plotting requirements, run the independent PDF comparison from the repository root.

```bash
python -m pip install PyMuPDF==1.26.6
python verify.py
```

This checks every RGBA pixel in all six archived PNGs. For Tables 1 and 2 it calculates each mean and the normal-approximation interval $\bar{x}\pm1.96s/\sqrt{10}$ from the ten individual losses. It then compares the 24 formatted estimates and intervals with the PDF, preserving experiment, training-method, and evaluation-design order.

### Pixel-identical figure regeneration

The source PNG metadata identify Matplotlib 3.10.8. The plotting code sets the layout resolution of S1 and S2 to 144 DPI before calling `tight_layout`. Figures 1, S1, and S2 are saved at 250 DPI. Figures 2, 3, and S3 are saved at 300 DPI.

For the independent regeneration check, the curated functions constructed the figures from the CSVs using Python 3.12, NumPy 2.3.5, pandas 2.2.3, and Matplotlib 3.10.8. The resulting Matplotlib figures were laid out and rasterized with the Agg backend in Debian's Matplotlib 3.10.1 build linked against **FreeType 2.13.3**. All six outputs matched every RGBA pixel in the PDF. The same plots rendered using the pip wheel's bundled FreeType 2.6.1 showed small differences in text and margins.

On Debian 13, the distribution packages `python3-matplotlib` and `python3-pandas` provide an alternative to the pip plotting environment. Run `/usr/bin/python3 reproduce.py figures` to use the system renderer. In an existing Conda or Spyder environment, check which FreeType build Matplotlib uses and compare your outputs:

```bash
python -c "import matplotlib.ft2font as ft; print(ft.__freetype_version__)"
python reproduce.py figures
python verify.py --figures build/figures
```

The pixel check tests decoded image content. PNG compression and file metadata can differ between encoders.

The simulation code retains the training, sampling, and evaluation functions from the selected scripts. For Figure 2, the earlier baseline/penetrance run and the final plotting revision share the same simulation routines. The ten-seed metrics and final four-panel plot are included. The archived hidden-activity configuration records CUDA, ten seeds, and 50 epochs. No original PyTorch environment lockfile accompanied the archive. The training dependencies declare the packages needed for reruns. The full training sweeps were not rerun during curation.

## Data conventions

- [Calibration](../data/calibration/) contains per-seed loss records, paired differences, and aggregated summaries. `empirical` denotes the collection design and `balanced` the uniform target design. For paired target-design gains the sign is baseline loss minus EIL loss.
- [Hidden state](../data/hidden_state/) contains the baseline and penetrance results. The aligned-score-bin curve is supplied as a summary. The archive provides individual seeds for the performance metrics.
- [Hidden activity](../data/hidden_activity/) contains the original run configuration, seed metrics, estimates across seeds, and binned recovery curves for the Hill and buffered ordinal experiments.
