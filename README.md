# PCN Command-Space Counterfactuals

Pareto-Conditioned Networks (PCN) with command-space counterfactual explanations using ZOO and C&W. Given a fixed state and a requested foil action, CF-ZOO searches for a nearby command that changes the policy decision while minimizing scaled command distance. This work is based on the paper "Command Space Counterfactual Explanations for Pareto Conditioned Reinforcement Learning".

<p align="center">
  <img src="readme_gifs/cfzoo_algorithm.gif" alt="Animated CF-ZOO command-space counterfactual search" width="100%">
</p>

## Deep Sea Treasure realization

This replay uses the actual Deep Sea Treasure environment. From the same state, the original command moves down to treasure 8 in 8 moves; the nearby CF-ZOO command changes the decision to right and realizes treasure 16 in 9 moves.

<p align="center">
  <img src="readme_gifs/dst_counterfactual_realization.gif" alt="Deep Sea Treasure counterfactual realized in the actual environment" width="100%">
</p>

## Installation

Python 3.12 is recommended. The Conda environment is the complete installation and includes PyGMO and FFmpeg.

```bash
conda env create -f environment.yml
conda activate pcn-cfzoo
```

For a pip-oriented installation, first create an environment containing the two non-PyPI dependencies, then install the tested package set:

```bash
conda create -n pcn-cfzoo-pip -c conda-forge python=3.12 pygmo=2.19.7 ffmpeg
conda activate pcn-cfzoo-pip
python -m pip install -r requirements.txt
```

The code uses CUDA when available and otherwise runs on CPU.

## Quick start

Evaluate or render the included Minecart checkpoint:

```bash
python eval_pcn.py Minecart --checkpoint 10
python render_pcn.py Minecart --checkpoint 10 --policy-index 0
python custom_run_pcn.py Minecart
```

Train a new PCN run:

```bash
python main_pcn.py --env dst --run-name dst_baseline
```

Run command-space counterfactual explanations:

```bash
# Interactive methods
python interactive_pcn_zoo_cf.py
python interactive_pcn_cw.py

# Small batch evaluations
python evaluate_pcn_zoo_counterfactuals.py --runs Minecart --max-cases 20
python evaluate_cw_vs_zoo_paper_experiments.py --runs Minecart --max-benchmark-cases 20
```

Outputs are written under `output_artifacts/`. The included compact `output_artifacts/Minecart/log.h5` preserves the scalar/evaluation history and exact final logged Pareto front. C&W creates a local `.art/` runtime configuration directory when used.

Supported environments include Deep Sea Treasure, Minecart, Fruit Tree, Four Room, Resource Gathering, Breakable Bottles, Collect Two, Branch Path, Reward Line, Three Tree, and WalkRoom.

## Command-line reference

Every parser also provides `-h`/`--help`, which is the source of truth for defaults. `MODEL` may be a run name such as `Minecart` or a run path; render commands also accept a checkpoint path.

| File | Purpose | Minimal command |
| --- | --- | --- |
| `main_pcn.py` | Train or resume a PCN. | `python main_pcn.py --env dst --run-name NAME` |
| `eval_pcn.py` | Evaluate policies from a logged Pareto front. | `python eval_pcn.py MODEL` |
| `render_pcn.py` | Export rollout frames, GIFs, and MP4s. | `python render_pcn.py MODEL` |
| `custom_run_pcn.py` | Choose a desired return and render it. | `python custom_run_pcn.py [MODEL]` |
| `interactive_pcn_zoo_cf.py` | Prompt-driven CF-ZOO explanation. | `python interactive_pcn_zoo_cf.py` |
| `interactive_pcn_cw.py` | Prompt-driven C&W explanation. | `python interactive_pcn_cw.py` |
| `evaluate_pcn_zoo_counterfactuals.py` | Batch CF-ZOO evaluation. | `python evaluate_pcn_zoo_counterfactuals.py` |
| `evaluate_cw_vs_zoo_paper_experiments.py` | C&W-versus-ZOO experiments and plots. | `python evaluate_cw_vs_zoo_paper_experiments.py` |
| `generate_showcase_landscapes.py` | Curate high-quality comparison landscapes. | `python generate_showcase_landscapes.py` |

<details>
<summary><code>main_pcn.py</code></summary>

- `--env`: environment name or alias; `--run-name`: output run name; `--resume-run`: resume an existing run in place.
- `--model`: initialize from a model; `--total-steps`: absolute training-step target; `--fruit-tree-depth`: Fruit Tree depth (`5`, `6`, or `7`).

</details>

<details>
<summary><code>eval_pcn.py</code></summary>

- `MODEL`: run name/path; `--checkpoint`: latest, number, filename, or path; `--interactive`: choose a policy interactively.

</details>

<details>
<summary><code>render_pcn.py</code></summary>

- `MODEL`: run/checkpoint name or path; `--env`: override environment inference; `--checkpoint`: choose the checkpoint.
- `--policy-index`: render one front row; `--interactive`: choose a row interactively; `--fps`: output frame rate.

</details>

<details>
<summary><code>custom_run_pcn.py</code></summary>

- `[MODEL]`: optional run/checkpoint name or path; `--fps`: output frame rate. Missing values are requested interactively.

</details>

<details>
<summary><code>evaluate_pcn_zoo_counterfactuals.py</code></summary>

- `--runs`, `--checkpoint`, `--label`: select runs/checkpoints and name the output.
- `--max-fronts`, `--max-timesteps`, `--foil-top-k`, `--max-cases`: bound the evaluated front rows, rollout steps, foils, and total cases.
- `--max-queries`, `--random-directions`, `--line-search-steps`: set the ZOO query, ray, and line-search budgets.
- `--learning-rate`, `--finite-diff-h`, `--margin`, `--c`: tune ZOO optimization and success margin.
- `--seed`: random seed; `--no-clip-command`: disable environment-bound command clipping.

</details>

<details>
<summary><code>evaluate_cw_vs_zoo_paper_experiments.py</code></summary>

- `--label`, `--checkpoint`, `--runs`, `--max-runs`: name the output and select runs/checkpoints.
- `--skip-experiment1`, `--skip-benchmark`, `--full-benchmark`: choose which experiment sections and benchmark scope to run.
- `--max-fronts`, `--max-timesteps`, `--foil-top-k`, `--max-benchmark-cases`: bound benchmark sampling.
- `--landscape-limit`, `--landscape-case-json`, `--heatmap-grid`: select landscape cases and plot resolution.
- `--success-margin`, `--seed`, `--no-clip-command`: set verification margin, reproducibility, and clipping.
- `--zoo-max-queries`, `--zoo-random-directions`, `--zoo-line-search-steps`: set ZOO search budgets.
- `--zoo-learning-rate`, `--zoo-finite-diff-h`, `--zoo-c`: tune ZOO optimization.
- `--cw-confidence`, `--cw-learning-rate`, `--cw-binary-search-steps`, `--cw-max-iter`, `--cw-initial-const`: tune the ART C&W attack.
- `--cw-max-halving`, `--cw-max-doubling`, `--cw-batch-size`, `--cw-art-clip-relaxation`, `--cw-verbose`: control C&W line search, batching, relaxed clipping, and logging.

</details>

<details>
<summary><code>generate_showcase_landscapes.py</code></summary>

- `--label`, `--runs`, `--checkpoint`: name the output and select runs/checkpoints.
- `--max-fronts`, `--max-timesteps`, `--foil-top-k`, `--max-candidates-per-run`: bound candidate collection.
- `--shortlist`, `--score-grid`, `--final-grid`, `--min-screen-score`, `--window-padding-fraction`: rank candidates and configure final plots.
- `--success-margin`, `--seed`, `--no-clip-command`: set verification margin, reproducibility, and clipping.
- `--zoo-max-queries`, `--zoo-random-directions`, `--zoo-line-search-steps`, `--zoo-learning-rate`, `--zoo-finite-diff-h`, `--zoo-c`: configure ZOO.
- `--cw-confidence`, `--cw-learning-rate`, `--cw-binary-search-steps`, `--cw-max-iter`, `--cw-initial-const`: configure ART C&W.
- `--cw-max-halving`, `--cw-max-doubling`, `--cw-batch-size`, `--cw-art-clip-relaxation`, `--cw-verbose`: control C&W line search, batching, relaxed clipping, and logging.

</details>

## Notes

- Only load trusted `.pt` checkpoints; PyTorch model files can execute serialized Python code.
- MP4 export requires the `ffmpeg` executable supplied by the Conda environment or available on `PATH`.
- Run names may contain letters, numbers, `.`, `_`, and `-`.

## Research basis

This code builds on:

> Reymond, M., Bargiacchi, E., & Nowé, A. (2022). *Pareto Conditioned Networks*. Proceedings of AAMAS 2022, 1110–1118. [Paper](https://www.ifaamas.org/Proceedings/aamas2022/pdfs/p1110.pdf)
