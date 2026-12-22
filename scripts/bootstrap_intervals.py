"""95% bootstrap intervals for the pooled medians at epsilon = 0.005 (lowest-latency rule).

Whole datasets are resampled with replacement, because tuning runs on the same dataset are
not independent. German Credit is excluded, as in the pooled results of the article.
Run from the repository root: python scripts/bootstrap_intervals.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / 'results' / 'analysis'
EPS, B, SEED = 0.005, 5000, 0


def select(df):
    return df[(df.dataset != 'credit_g') & np.isclose(df.eps, EPS) & (df.rule == 'cheapest_latency')]


def dataset_bootstrap(df, col):
    rng = np.random.default_rng(SEED)
    groups = [g[col].to_numpy() for _, g in df.groupby('dataset')]
    meds = [np.median(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]))
            for _ in range(B)]
    return np.percentile(meds, [2.5, 97.5])


energy = select(pd.read_csv(ROOT / '16_energy_selection.csv'))
timing = select(pd.read_csv(ROOT / '9_selection_noninferiority.csv'))
rows = []
for name, df, col in [
    ('net energy ratio, batch', energy[energy['mode'] == 'batch1024'], 'er_net'),
    ('net energy ratio, single row', energy[energy['mode'] == 'single'], 'er_net'),
    ('batch speedup', timing, 'speedup_B'),
    ('test AUC difference', timing, 'dAUC'),
]:
    lo, hi = dataset_bootstrap(df, col)
    rows.append(dict(quantity=name, runs=len(df), median=df[col].median(), ci95_low=lo, ci95_high=hi))
out = pd.DataFrame(rows).round(4)
out.to_csv(ROOT / '17_bootstrap_intervals.csv', index=False)
print(out.to_string(index=False))
