# Tuning Kolmogorov-Arnold networks for injection moulding quality prediction

Code for the paper

> Boakye PN, Hafizh H, Lohar P, Abdul Majeed APP. *Tuning KANs Across Data Scales: A Comparative Study of Hyperparameter Optimisers and Training Variability in Injection Moulding Quality Prediction.* Journal of Intelligent Manufacturing (submitted).

A Kolmogorov-Arnold network (KAN) predicts gear diameter, tensile force and solution viscosity of an injection-moulded polyamide gear from process data. Five tuners search the same space of KAN settings with the same budget of 54 evaluations: grid search, particle swarm optimisation (PSO), the grey wolf optimiser (GWO), the simulated Kalman filter (SKF) and Bayesian optimisation (BO, Optuna). Tuning runs in a nested, shot-grouped cross-validation on mould A, and every selected setting is trained with ten network seeds. The tuned networks are then fine-tuned with L2-SP on three nominally identical moulds (B, C, D), using the first 60% of the shots in time and testing on the last 40%.

## Contents

| File | What it does |
|---|---|
| `KAN_HPO.py` | The whole study in one script: data, tuning, timing, fine-tuning, statistics, tables and figures |
| `data/README.md` | File names and columns the script expects |
| `requirements.txt` | Python packages |

The script runs in five stages, which can also be run one at a time:

| Stage | What it does |
|---|---|
| `data` | Sizes of all datasets after screening (Table 2) |
| `tune` | Signal selection, nested 4 x 4-fold CV on mould A, five tuners with three search seeds, ten network seeds per selected setting |
| `timing` | Tuning time of a complete search, three repetitions per tuner (Fig. 4) |
| `finetune` | L2-SP fine-tuning and training from scratch on moulds B, C and D |
| `summary` | Statistical tests, tables, figures and the text report |

## Data

The production data belong to the industrial partner and are not included. They are available from the corresponding author on reasonable request and with permission of the partner. See `data/README.md` for the file names and columns the script expects.

## Installation

Python 3.10 or newer. The results in the paper were produced with Python 3.12, PyTorch 2.6.0, scikit-learn 1.8.0 and Optuna 5.1.0.

```
pip install -r requirements.txt
```

Everything runs on the CPU, one thread per training. No GPU is needed.

## Usage

```
python KAN_HPO.py --quick --data-dir path/to/data            # smoke test, a few minutes, not for results
python KAN_HPO.py --data-dir path/to/data --jobs 6           # full study
python KAN_HPO.py --data-dir path/to/data --stage summary    # tables and figures only
python KAN_HPO.py --data-dir path/to/data --chars Viscosity  # one characteristic
```

Without `--data-dir`, the script looks for a folder `Data` next to itself. `--jobs` sets the number of parallel trainings (default: CPU cores minus two). Run `python P8_KAN_HPO.py --help` for all options.

The full study takes many CPU hours. Finished jobs are checkpointed, so an interrupted run continues where it stopped when the same command is run again. Seeds are fixed (search seed 42, network seeds 1 to 10), so the results do not depend on `--jobs`. Measured tuning times depend on the computer.

Results are written to `Results_v6/` next to the script, or to `--out-dir`:

- `Summary/` - csv tables, `P8_Report.txt` with all numbers of the paper, and `Figures/` (pdf and 600 dpi png)
- `MouldA/` - per characteristic: selected signals, all evaluations, selected settings, network results and predictions
- `FineTune/` - results and predictions of fine-tuning and training from scratch on moulds B, C and D
- `Settings.json` - versions of Python and the packages, and the settings of the run
- `logs/` - run logs

## Citation

If you use this code, please cite the paper above (see `CITATION.cff`).

## Licence

MIT, see `LICENSE`.
