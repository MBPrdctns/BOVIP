# BOVIP: Bayesian optimization for variational inverse problems with biased evaluations

Code for the paper **Bias-aware Bayesian Optimization for Bilevel Learning in Inverse Problems** by M. Baumann, S. Göttlich and S. Weissmann (University of Mannheim). A link to the paper will be added after publication.

BOVIP tunes the regularization parameters of variational inverse problems with Bayesian optimization. Each evaluation solves the inner (reconstruction) problem only approximately, based on an accuracy schedule. The resulting bias in the observed loss is bounded with a computable a-posteriori bound and accounted for in the acquisition function, which keeps the optimality certificate valid.

## Repository layout

| Path | Content |
|---|---|
| `src/BO/` | GP surrogate, acquisition functions, accuracy schedules, BO loop |
| `src/InverseProblems/` | Data models (signal denoising, randomized Shepp–Logan CT), regularizers, variational problem with the L-BFGS inner solver |
| `src/problems.py` | The two inverse problems of the paper, built in one place |
| `src/BOVIP.py` | Couples both levels: one BO evaluation solves the inner problem for a batch of samples |
| `src/utils/` | JSON helper and the scripts that compute the lookup tables |
| `experiments/` | One BO run per call (signal denoising, CT) and the two-point example |
| `configs/data/` | Lookup tables: the exact loss at every point of the parameter grid |
| `results/` | Raw results of all runs in the paper |
| `figures/` | Scripts that create the figures of the paper |


The CT system matrix (`RandomSheppLogan_BIP.compute_A` in `src/InverseProblems/bip.py`) is a Python
translation of the MATLAB code accompanying [Staudigl et al., "Derivative-free stochastic bilevel optimization for inverse
problems",  Computational Optimization and Applications (2026)].

## Installation

Tested with Python 3.9.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH="$(pwd)"
```

All commands below are run from the repository root.

## Reproducing the figures

The raw results of all runs used in the paper are included in `results/`:

```
results/shepp-logan/runs/        # CT: 6 accuracy schedules x seeds 0-999
results/signal_denoising/runs/   # signal denoising: 5 accuracy schedules x seeds 0-999
```

The figures are created from these runs and the lookup tables in `configs/data/`:

```bash
python figures/create_signal_denoising_figures.py      
python figures/create_radon_figures.py                
python experiments/two_point_scenarios.py             
```

| Figure in the paper | Created by | Output file |
|---|---|---|
| Fig. 3.1 (two-point example) | `experiments/two_point_scenarios.py` | `figures/Two-Point/two_point_scenarios_early_decaying_constant_selection.pdf` |
| Fig. 5.1 (denoising reconstructions) | `figures/create_signal_denoising_figures.py` | `figures/Signal_Denoising/Reconstructions.pdf` |
| Fig. 5.2 (denoising losses) | `figures/create_signal_denoising_figures.py` | `figures/Signal_Denoising/Losses.pdf` |
| Fig. 5.3 (denoising certificates) | `figures/create_signal_denoising_figures.py` | `figures/Signal_Denoising/Certificates.pdf` |
| Fig. 5.4 (CT reconstructions) | `figures/create_radon_figures.py` | `figures/Shepp-Logan/reconstructions.pdf` |
| Fig. 5.5 (CT losses and stopping cost) | `figures/create_radon_figures.py` | `figures/Shepp-Logan/Loss-Certificate.pdf` |


## Running the experiments

### A single run

One BO run (one acquisition function, accuracy schedule and seed) with the settings of the paper.

```bash
# signal denoising: about 2 minutes on 16 cores
python experiments/signal_denoising-2_parameter.py --acq tight_biased_ucb --schedule polynomial_p=2_bmax=10 \
    --seed 0 --n_iterations 400 --output_dir results/test

# CT (128 x 128): several hours on 16 cores
python experiments/shepp_logan.py --acq tight_biased_ucb --schedule exploration_tied-0.01 \
    --seed 0 --output_dir results/test
```

`--acq` is `tight_biased_ucb` (BOVIP) or `ucb` (GP-UCB without bias term), `--n_jobs` sets the number of inner problems solved in parallel (default 16). `python experiments/<script>.py --help` lists all options.

### The runs of the paper

Every accuracy schedule was run for the seeds 0–999, one cluster job with 16 cores per seed, with the commands above and these schedules:

| Experiment | `--schedule` |
|---|---|
| Signal denoising | `fixed-10`, `fixed-1e-4`, `fixed-1e-8`, `polynomial_p=1_bmax=10`, `polynomial_p=2_bmax=10` |
| CT | `fixed-1e3`, `fixed-1e1`, `fixed-1e-2`, `polynomial_p=1`, `polynomial_p=2`, `exploration_tied-0.01` |


### Lookup tables

`configs/data/` contains the lookup tables used in the paper (mean reconstruction error over 64 fixed samples at every grid point). To recompute them (this overwrites the files in `configs/data/`):

```bash
python src/utils/create_signal_denoising_lookup.py  
python src/utils/create_shepp_logan_lookup.py      
```

## Result files

Each run writes one JSON file `{acquisition}_{schedule}_seed{seed:03d}.json` with the run settings (`meta`) and the per-iteration histories: selected parameters, observations, requested and achieved accuracy (bias bound), noise variance, cost (inner-solver iterations), certificate, the LCB/UCB indices and values, and the posterior-mean minimizer.



## Citation

```bibtex
@misc{baumann_bias-aware_bo,
  title  = {Bias-aware Bayesian Optimization for Bilevel Learning in Inverse Problems},
  author = {Baumann, M. and G{\"o}ttlich, S. and Weissmann, S.},
  year   = {2026},
  note   = {Submitted}
}
```

## License

This project is licensed under the MIT License, see [LICENSE](LICENSE).
