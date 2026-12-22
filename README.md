# Inference Energy Savings Hidden in the Rashomon Set of Boosted Trees

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24914057.svg)](https://doi.org/10.5281/zenodo.24914057)

Replication package for the article

> Zia, M.A.; Ikram, A.; Elzaghmouri, B.; Mir, S.R.; Hasrat, I.R.; Naeem, M.
> *Inference Energy Savings Hidden in the Rashomon Set of Boosted Trees.* 2026.

The study asks whether the near-optimal gradient-boosted tree models that a routine hyperparameter search already
produces (the Rashomon set) differ enough in inference cost to save energy without giving up accuracy. It trains
9,720 LightGBM, XGBoost and CatBoost models on nine public tabular datasets (three stratified 60/20/20 splits each),
compares the usual best-validation-AUC choice with the cheapest member of each Rashomon set, tests non-inferiority on
held-out data with paired DeLong tests, compares the post-hoc choice with an NSGA-II multi-objective search of the same
budget, and re-measures 359 selected models with Intel RAPL energy counters on a bare-metal Linux machine.

## Repository layout

| Folder | Contents |
|---|---|
| `notebooks/` | Google Colab notebooks. `rashomon_free_speed_pipeline.ipynb` is the documented pipeline to rerun the study: Stages 0–16 (data, random search, Rashomon sets, re-timing, non-inferiority tests, NSGA-II baseline, fair comparison, figures and tables, export for the energy run and the Linux energy analysis). `rashomon_free_speed_as_run.ipynb` is the notebook exactly as it was run, with its printed outputs, kept as a record; it also contains the one-time fix of Stage 11b. |
| `energy/` | Bare-metal energy measurement: `measure_energy.py` (RAPL package and DRAM counters), `setup.sh` (pinned environment) and `selected_models.txt` (the 359 configurations measured). |
| `results/` | Raw and processed results: search-phase timings of every model, re-timing rounds, MO-HPO trials and Optuna journals, test predictions used in the DeLong tests, statistical tests, tables and the raw RAPL energy readings. See `results/README.md` for every file and column. |
| `logs/` | Machine and package versions recorded at the start of each Colab session, and the progress logs of the long runs. |
| `figures/` | All figures of the article, numbered as in the manuscript. |
| `scripts/` | `method_figures.py`, which draws the study pipeline and energy measurement schematics, and `bootstrap_intervals.py`, which computes the 95% bootstrap intervals of the pooled medians. |

## Software

| Component | Version |
|---|---|
| Python | 3.10–3.13 |
| LightGBM | 4.6.0 |
| XGBoost | 3.4.1 |
| CatBoost | 1.2.10 |
| scikit-learn | 1.6.1 |
| pandas | 2.2.3 |
| Optuna | 5.0.0 (NSGA-II sampler, population 20) |

## Data

All nine datasets are public and are downloaded by Stage 2 of the notebook; they are not redistributed here.

| Dataset | Source |
|---|---|
| Adult | OpenML 1590 |
| Bank Marketing | OpenML 1461 |
| German Credit | OpenML 31 |
| Electricity | OpenML 151 |
| MAGIC Gamma Telescope | OpenML 1120 |
| Phoneme | OpenML 1489 |
| Default of Credit Card Clients | OpenML 42477 |
| Online Shoppers Purchasing Intention | UCI 468 |
| Electrical Grid Stability (simulated) | UCI 471 |

The energy script rebuilds every processed split and compares its SHA-256 fingerprint with the one recorded in the
Colab run, so a rerun confirms that it uses identical data.

## How to reproduce

### 1. Search, latency and statistics (Google Colab)

1. Open `notebooks/rashomon_free_speed_pipeline.ipynb` in Google Colab (a CPU runtime is enough).
2. In the CONFIG cell, set `ROOT` to a folder on your Google Drive.
3. Run the cells in order up to Stage 15. Every stage writes its output to Drive after each model, so an interrupted
   session resumes where it stopped. The full run (Stages 5 and 10) takes many hours on the free tier.
4. After the energy step below, copy `energy_raw_all.csv` and `machine_*.json` to `results/energy_linux/` in the Drive
   project folder and run Stage 16.

The notebook writes the random-search files (`main_*.csv`) directly in `results/`; in this repository they are grouped
in `results/random_search/`.

### 2. Energy (bare-metal Linux with an Intel CPU)

RAPL counters are not exposed inside most virtual machines or cloud notebooks, so this step needs a physical machine.

```bash
cd energy
./setup.sh                                   # creates ./venv with the pinned versions
./venv/bin/python measure_energy.py --check  # checks the machine is bare metal and RAPL is readable
# if RAPL is not readable:  sudo chmod a+r /sys/class/powercap/intel-rapl:*/energy_uj
./venv/bin/python measure_energy.py --quick  # ~2 min smoke test
nohup ./venv/bin/python measure_energy.py > energy_run.log 2>&1 &   # full run, ~2-3 h
```

The script downloads the nine datasets, rebuilds the processed splits exactly as the notebook does, and stops if any
SHA-256 fingerprint differs from the Colab run. Each tuning run is measured on one pinned core over five rounds, with a 3 s idle baseline per round and measurement windows of at least
1.5 s and 20 calls. Net energy per prediction is `e = (E_pkg − P_idle · t) / N`.

## Licence

Code: MIT License (see `LICENSE`). Results, tables and figures: Creative Commons Attribution 4.0 International (CC BY 4.0).

## How to cite

Please cite the article and this archive (see `CITATION.cff`).

Archived on Zenodo: [https://doi.org/10.5281/zenodo.24914057](https://doi.org/10.5281/zenodo.24914057).
The Zenodo record holds this repository in two archives: `rashomon-inference-energy-1.0.0.zip` (everything except the
test-set predictions) and `rashomon-inference-energy-1.0.0-test-predictions.zip` (`results/retime/preds/`). Unzip both
into the same folder to recover the full layout.
