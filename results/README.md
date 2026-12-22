# Results

All files are as written by the pipeline. Latencies are in microseconds (`_us`), energy in joules (`_J`) or joules per
1,000 predictions (`J_per_1k_*`). `dataset`, `lib` and `split` identify a tuning run (9 datasets × 3 libraries × 3
splits = 81 runs). `config_id` is the index (0–119) of a random-search configuration within its run.

| Folder | Stage | Contents |
|---|---|---|
| `random_search/` | 5 | `main_<dataset>_<lib>_s<split>.csv`: one row per random-search model (81 files × 120 = 9,720 models). Hyperparameters (`cfg_*`), validation and test AUC, training time, model size (`n_trees`, `total_nodes`, `max_depth_real`, `file_bytes`) and search-phase latency: `lat1_*` single-row requests, `latB_*` batch of 1,024 rows per row. `host` is the anonymous ID of the Colab session that ran it. |
| `smoke_test/` | 4b | Smoke test on Online Shoppers, split 0, 5 configurations per library. |
| `mohpo/` | 10 | NSGA-II baseline. `mohpo_<run>.csv` has one row per trial in the same format as `random_search/`; `<run>.journal` is the Optuna journal storage of each study (objectives: maximize validation AUC, minimize batch latency). |
| `retime/` | 8 | `picks.csv`: the configuration chosen by each selection rule (`best_val`, `cheapest_latency`, `fewest_nodes`) at each tolerance `eps`. `retime_<run>.csv`: the selected models retrained and re-timed together over 5 interleaved rounds (`rt_*`), with the retrained validation and test AUC and the difference from the search phase (`val_auc_diff`). `preds/`: test-set predicted probabilities of each selected model (`<run>_c<config_id>.npy`), used for the paired DeLong tests. |
| `retime_cmp/` | 12 | Fair comparison: random-search picks and NSGA-II picks retrained and re-timed in the same session (`source` = `rs` or `mo`). |
| `energy_linux/` | Linux | RAPL measurements on the bare-metal machine. `raw/energy_<run>.csv` and `energy_raw_all.csv`: every measurement window (`round` 0–4, `mode` `batch1024` or `single`, calls, predictions, seconds, package and DRAM energy, idle power of the round, net energy). `energy_per_model_median.csv`: median over 5 rounds per model and mode. `energy_selection_comparison.csv`: energy and latency ratio of each rule's pick against the best-validation model. `energy_summary.csv`: medians by mode, rule and tolerance. `machine_*.json`: hardware and software of the measurement machine (hostname removed). `progress.txt`: run log. |
| `analysis/` | 7a, 9, 11, 12, 16, 17 | Intermediate analysis tables: Rashomon set sizes, non-inferiority tests, Spearman attribution, hypervolume, random search vs NSGA-II, energy selection, and `16_manuscript_facts.txt`, the numbers quoted in the manuscript. `17_bootstrap_intervals.csv` holds the 95% bootstrap intervals of the pooled medians, written by `scripts/bootstrap_intervals.py`. |
| `tables/` | 13, 16 | Tables of the manuscript as CSV. |
| `figures/` | 13, 16 | Result figures as PNG (300 dpi) and PDF, with the file names used by the notebook (manuscript Figures 3–9). |

Five of the 81 fair-comparison files were regenerated after a float-rounding fix in reading configurations from CSV
(Stage 11b in the notebook); only the regenerated files are included.
