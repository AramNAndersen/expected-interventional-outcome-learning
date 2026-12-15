# Expected Interventional Outcome Learning

**A Causal–Bayesian Framework for Control-Manifold Estimation**

Aram Nikolai Andersen · BI Norwegian Business School · May 2026

[Read the manuscript](manuscript/expected-interventional-outcome-learning.pdf) · [Browse the figures](figures/) · [Reproduce the results](#reproduce-the-results) · [Figure provenance](docs/reproducibility.md)

[![Manuscript DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25198605-blue)](https://doi.org/10.5281/zenodo.25198605)

How do we define ground truth for an AI system when the process we want it to recognize is hidden? In learning from actions and interventions, we often know what was done and can observe what followed. The learning problem runs in the opposite direction to the causal process. An action influences a hidden state, and that state generates an observation. Given the observation, which states should the learner consider plausible?

Expected Interventional Outcome Learning (EIL) makes this question precise. When several states can produce the same observation, their relative plausibility depends in part on how often different actions give rise to them. By specifying the causal mechanisms and choosing a distribution over interventions, we define the posterior over hidden states that a neural network should learn. The paper shows how to train toward that target using data collected under a different intervention design, and when supervision derived from the interventions can recover structure in a process that was never directly labeled.

![Graphical abstract showing how intervention choice, a latent process, and multimodal readouts determine the inference target.](docs/graphical-abstract.webp)

## The target of inference

Let $Z$ denote the intervention, $Y$ the process state, and $X$ its readout. For the structural causal model $Z\to Y\to X$, a distribution $\alpha$ over interventions specifies the joint law

$$
q_\alpha(z,y,x) = \alpha(z)\,P(y\mid\mathrm{do}(z))\,P(x\mid y).
$$

The recognition target is $`q_\alpha(Y\mid X=x)`$, with conditional mean $`f_\alpha(x)=\mathbb{E}_{q_\alpha}[Y\mid X=x]`$. The mechanisms can stay fixed while a change in $\alpha$ alters what a readout implies about $Y$. If the data were collected under $\alpha_0$, weighting each training example by $\alpha(z)/\alpha_0(z)$ recovers the target-design risk wherever the empirical design covers the target interventions. For hidden $Y$, training also requires a way to evaluate that risk, such as a posterior target supplied by the structural model. The surrogate-label experiments examine what can be recovered under weaker supervision.

## Results in the paper

| Result | Scientific question | Saved data |
|---|---|---|
| [Tables 1–2](data/calibration/all_setups_multiseed_report.csv) | How do empirical risk minimization, class-balancing, and intervention weighting compare under the collection and target designs? | [Losses for each seed](data/calibration/all_setups_multiseed_raw.csv) |
| [Figure 1](figures/figure-1-phase-map.png) | Which method attains the lowest mean target-design loss as intervention frequencies and measurement noise change? | [Calibration sweeps](data/calibration/) |
| [Figure 2](figures/figure-2-hidden-state.png) | Can a classifier recover a hidden coordinate from coarse control labels? An ordered control grouping is compared with an extremes-versus-center grouping. | [Hidden-state experiment](data/hidden_state/) |
| [Figure 3](figures/figure-3-hill-activity.png) | Can labels from the low and high ends of a Hill response recover activity in the unlabeled transition region? | [Hill experiment](data/hidden_activity/hill_binary/) |
| [Figure S1](figures/figure-s1-boundary-sweeps.png) · [Figure S2](figures/figure-s2-paired-effects.png) | How large are the gains across individual sweeps, and how consistent are the paired gains across seeds? | [Boundary and phase sweeps](data/calibration/) |
| [Figure S3](figures/figure-s3-buffered-ordinal.png) | How does withholding ordinal supervision near two cutpoints affect recovery there? | [Buffered ordinal experiment](data/hidden_activity/threelevel_ordinal/) |

Changing which interventions a learner should be prepared for can change the optimal interpretation of the same observation, even when the underlying causal mechanisms stay fixed. In the calibration experiments, weighting training examples by intervention frequency aligned predictions with the chosen target design. The benefit was most pronounced when observations were ambiguous enough for several hidden states to remain plausible.

When the state of interest was hidden, the decisive question was which distinctions the supervision preserved. Grouping interventions in a way that respected the ordering of the hidden state allowed a classifier to recover that ordering. A different grouping was still predictable but erased it from the classifier’s score. In the continuous-activity experiments, restricting supervision to regions where coarse labels were reliable improved recovery even in the regions left unlabeled. Together, these findings show how a causal model can guide both what a learner should infer and where its training labels can be trusted.

## Reproduce the results

From the repository root, using Python 3.12, the following commands rebuild Tables 1–2 and Figures 1–3 and S1–S3 from the archived CSVs. They require no model training.

```bash
python -m pip install -r requirements.txt
python reproduce.py tables
python reproduce.py figures
```

The tables appear in `build/tables/` and the plots in `build/figures/`. To rebuild individual plots, use e.g. `python reproduce.py figures --only 2 3 S3`. The [publication figures](figures/) are the original PNGs matched pixel for pixel to the PDF. All six also regenerated pixel for pixel from the CSVs with the rendering settings recorded below. Matplotlib builds with a different FreeType version can give slightly different text and margins. [Verification steps and source mapping](docs/reproducibility.md)

### Run the simulations

The [experiment code](experiments/) generates observations from the structural causal models, trains the predictors, and writes new CSVs under `build/data/`. The archived [data](data/) contain seed-level measurements, summaries, and plot inputs. Training observations are generated by the scripts. Install the additional dependencies once.

```bash
python -m pip install -r requirements-training.txt
```

| To regenerate | Run |
|---|---|
| Tables 1–2 | `python reproduce.py simulate benchmark` |
| Figure 1 and Figure S2 | `python reproduce.py simulate phase` |
| Figure 2 | `python reproduce.py simulate hidden-state` |
| Figure 3 | `python reproduce.py simulate hill` |
| Figure S1 | `python reproduce.py simulate design` and `python reproduce.py simulate noise` |
| Figure S3 | `python reproduce.py simulate ordinal` |

All seven commands use the manuscript settings and seeds 0–9. The two-dimensional phase sweep trains three methods at each of 36 settings for each of two structural models and ten seeds, for 2,160 model fits. Training uses CUDA when available and otherwise uses the CPU. To choose explicitly, append `--device cuda` or `--device cpu`. For example, after running `simulate hill`, render its new results with `python reproduce.py figures --data build/data --only 3`. After `simulate benchmark`, run `python reproduce.py tables --data build/data`.

## Citation

Andersen, Aram Nikolai (2026). *Expected Interventional Outcome Learning: A Causal–Bayesian Framework for Control-Manifold Estimation*. 
Zenodo. https://doi.org/10.5281/zenodo.25198605

For the accompanying code and simulations, citation metadata are provided in [CITATION.cff](CITATION.cff).


