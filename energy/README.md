# Energy measurement (bare-metal Linux, Intel CPU)

`measure_energy.py` retrains the 359 selected configurations listed in `selected_models.txt` and measures their
inference energy with the Intel RAPL package and DRAM counters (`/sys/class/powercap`).

1. `./setup.sh` creates `./venv` with the pinned library versions (Python 3.10–3.13).
2. `./venv/bin/python measure_energy.py --check` confirms a bare-metal machine with readable RAPL counters.
   If RAPL is not readable: `sudo chmod a+r /sys/class/powercap/intel-rapl:*/energy_uj`.
3. `./venv/bin/python measure_energy.py --quick` runs one tuning run with short windows (about 2 minutes).
4. Close other programs, then run the full measurement (about 2–3 hours):
   `nohup ./venv/bin/python measure_energy.py > energy_run.log 2>&1 &`
5. `results/RESULTS_DONE.txt` appears when the run is complete.

The script rebuilds the processed datasets and stops if any SHA-256 fingerprint differs from the Colab run.
Inference is pinned to one core; each round starts with a 3 s idle-power baseline, models are measured in random order,
and each window runs for at least 1.5 s and 20 calls. Net energy per prediction is `(E_pkg − P_idle · t) / N`.

`selected_models.txt` format: one line per tuning run with dataset index, library index, split, the configuration
indices of the best-validation model and of the cheapest and fewest-node models at ε = 0.001, 0.005 and 0.010, and
the best validation AUC (digits after "0.").
