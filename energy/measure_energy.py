#!/usr/bin/env python3
"""
Free Speed in the Rashomon Set: inference ENERGY measurement on bare-metal Linux (Intel/AMD RAPL).

What it does
  1. Checks the machine: bare metal (not a VM), RAPL energy counters present and readable.
  2. Rebuilds the 9 processed datasets from OpenML/UCI exactly as in the Colab notebook and verifies
     them against SHA-256 fingerprints exported from the Colab run (any mismatch stops the run).
  3. Retrains the 359 selected models (best-AUC, cheapest-in-Rashomon-set, fewest-nodes picks at
     eps = 0.001/0.005/0.010 for 81 tuning runs) from their saved configs and checks validation AUC.
  4. Measures package energy (RAPL) for single-thread inference, batch-1024 and single-row, in
     interleaved rounds with a fresh idle-power baseline per round; reports total and net-of-idle joules.
  5. Saves after every tuning run (resume-safe), then writes a summary and RESULTS_DONE.txt.

Usage (inside the package folder, after ./setup.sh):
  ./venv/bin/python measure_energy.py --check      # machine + RAPL check only (seconds)
  ./venv/bin/python measure_energy.py --quick      # 1 tuning run, short windows (~2 min), writes results_quick/
  ./venv/bin/python measure_energy.py              # full run (~2-3 h), writes results/
"""
import argparse, os, sys, glob, json, time, hashlib, platform, socket, datetime, random, gc, zlib, tempfile, subprocess, itertools

HERE = os.path.dirname(os.path.abspath(__file__))
LIBS = ['lightgbm', 'xgboost', 'catboost']
DATASET_INDEX = ['adult', 'bank_marketing', 'credit_default', 'credit_g', 'electricity',
                 'grid_stability', 'magic_telescope', 'online_shoppers', 'phoneme']
PICK_COLS = [('best_val', 0.0), ('cheapest_latency', 0.001), ('cheapest_latency', 0.005), ('cheapest_latency', 0.010),
             ('fewest_nodes', 0.001), ('fewest_nodes', 0.005), ('fewest_nodes', 0.010)]
EXPECTED_VERSIONS = {'lightgbm': '4.6.0', 'xgboost': '3.4.1', 'catboost': '1.2.10', 'sklearn': '1.6.1', 'pandas': '2.2.3'}
TRAIN_THREADS = 2          # identical to the Colab run (models must rebuild exactly)
INFER_THREADS = 1          # all inference measured single-threaded


def log(*a):
    print(f'[{datetime.datetime.now():%H:%M:%S}]', *a, flush=True)


# ----------------------------------------------------------------------------------------- selections
def load_selections(path):
    runs, fps = [], {}
    section = 'runs'
    for line in open(path):
        line = line.strip()
        if not line or (line.startswith('#') and not line.startswith('#FP')):
            continue
        if line.startswith('#FP'):
            section = 'fp'; continue
        p = line.split()
        if section == 'runs':
            d, l, s = int(p[0]), int(p[1]), int(p[2])
            ids = [int(x) for x in p[3:10]]
            runs.append(dict(dataset=DATASET_INDEX[d], lib=LIBS[l], split=s, picks=ids, best_val=float('0.' + p[10])))
        else:
            fps[p[0]] = dict(shape=p[1], X=p[2], y=p[3], splits=p[4])
    return runs, fps


# ----------------------------------------------------------------------------------------- RAPL
class Rapl:
    """Reads RAPL counters from /sys/class/powercap. Sums top-level 'package-*' domains; records DRAM separately."""
    def __init__(self, root='/sys/class/powercap', fake=False):
        self.fake = fake
        self.domains = []
        if fake:
            self.t0 = time.perf_counter(); return
        for d in sorted(glob.glob(os.path.join(root, 'intel-rapl:*'))):
            ef = os.path.join(d, 'energy_uj')
            if not os.path.exists(ef):
                continue
            name = open(os.path.join(d, 'name')).read().strip()
            top = os.path.basename(d).count(':') == 1
            rng = int(open(os.path.join(d, 'max_energy_range_uj')).read())
            kind = 'pkg' if (top and name.startswith('package')) else ('dram' if name == 'dram' else 'other')
            self.domains.append(dict(path=ef, dir=os.path.basename(d), name=name, kind=kind, max=rng))

    def describe(self):
        return 'FAKE (test mode)' if self.fake else ', '.join(f"{d['dir']}={d['name']}" for d in self.domains)

    def readable(self):
        if self.fake:
            return True, ''
        if not any(d['kind'] == 'pkg' for d in self.domains):
            return False, 'no RAPL package domain found'
        try:
            for d in self.domains:
                open(d['path']).read()
            return True, ''
        except PermissionError:
            return False, 'permission'

    def read(self):
        if self.fake:   # test mode only: pretend 15 W package, 2 W DRAM
            t = time.perf_counter() - self.t0
            return {'pkg': t * 15e6, 'dram': t * 2e6}
        return {d['path']: int(open(d['path']).read()) for d in self.domains if d['kind'] in ('pkg', 'dram')}

    def delta(self, a, b):
        """Joules per kind between two reads, handling counter wraparound."""
        if self.fake:
            return {'pkg': (b['pkg'] - a['pkg']) / 1e6, 'dram': (b['dram'] - a['dram']) / 1e6}
        out = {'pkg': 0.0, 'dram': 0.0}
        for d in self.domains:
            if d['kind'] not in out:
                continue
            x = b[d['path']] - a[d['path']]
            if x < 0:
                x += d['max']
            out[d['kind']] += x / 1e6
        return out


def detect_virtualization():
    try:
        r = subprocess.run(['systemd-detect-virt'], capture_output=True, text=True, timeout=5)
        v = r.stdout.strip()
        if v and v != 'none':
            return v
    except Exception:
        pass
    try:
        if 'hypervisor' in open('/proc/cpuinfo').read().split('flags', 1)[1].split('\n', 1)[0]:
            return 'hypervisor flag in /proc/cpuinfo'
    except Exception:
        pass
    return 'none'


def read_first(paths, default='n/a'):
    for p in paths:
        try:
            return open(p).read().strip()
        except Exception:
            continue
    return default


def machine_info(rapl):
    cpu = 'unknown'
    try:
        for line in open('/proc/cpuinfo'):
            if line.startswith('model name'):
                cpu = line.split(':', 1)[1].strip(); break
    except Exception:
        pass
    import numpy, pandas, sklearn, lightgbm, xgboost, catboost
    return {
        'time_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'hostname': socket.gethostname(), 'cpu_model': cpu, 'logical_cpus': os.cpu_count(),
        'kernel': platform.release(), 'os': read_first(['/etc/os-release']).split('\n')[0],
        'python': sys.version.split()[0], 'virtualization': detect_virtualization(),
        'governor_cpu0': read_first(['/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor']),
        'intel_no_turbo': read_first(['/sys/devices/system/cpu/intel_pstate/no_turbo']),
        'cpufreq_boost': read_first(['/sys/devices/system/cpu/cpufreq/boost']),
        'rapl_domains': rapl.describe(), 'loadavg_1m': os.getloadavg()[0],
        'numpy': numpy.__version__, 'pandas': pandas.__version__, 'sklearn': sklearn.__version__,
        'lightgbm': lightgbm.__version__, 'xgboost': xgboost.__version__, 'catboost': catboost.__version__,
    }


def check_machine(rapl, allow_virtual=False):
    ok = True
    virt = detect_virtualization()
    if virt != 'none' and not allow_virtual:
        log(f'STOP: this looks like a virtual machine ({virt}). RAPL energy is only valid on bare metal.')
        ok = False
    good, why = rapl.readable()
    if not good:
        ok = False
        if why == 'permission':
            log('STOP: RAPL counters exist but are readable only by root (normal on Linux kernels since 2020).')
            log('Run this once (it lasts until the next reboot), then start again:')
            log("    sudo chmod a+r /sys/class/powercap/intel-rapl:*/energy_uj")
        else:
            log(f'STOP: {why}. This CPU/kernel does not expose RAPL energy counters via powercap.')
    return ok


# ----------------------------------------------------------------------------------------- data (identical to Colab Stages 2-3)
OPENML_UCI = {
    'online_shoppers': ('uci', 468), 'adult': ('openml', 1590), 'bank_marketing': ('openml', 1461),
    'credit_g': ('openml', 31), 'electricity': ('openml', 151), 'magic_telescope': ('openml', 1120),
    'phoneme': ('openml', 1489), 'credit_default': ('openml', 42477), 'grid_stability': ('uci', 471),
}


def fetch_raw(name, src, did):
    import pandas as pd
    if src == 'openml':
        from sklearn.datasets import fetch_openml
        b = fetch_openml(data_id=did, as_frame=True, parser='auto')
        return b.data, b.target
    from ucimlrepo import fetch_ucirepo
    r = fetch_ucirepo(id=did)
    if name == 'grid_stability':
        allx = pd.concat([r.data.features, r.data.targets], axis=1) if r.data.targets is not None else r.data.features
        allx = allx.loc[:, ~allx.columns.duplicated()]
        return allx.drop(columns=[c for c in ['stab', 'stabf'] if c in allx.columns]), allx['stabf']
    return r.data.features, r.data.targets.iloc[:, 0]


def build_processed(name, data_dir):
    import numpy as np, pandas as pd
    from sklearn.model_selection import train_test_split
    raw = os.path.join(data_dir, f'{name}.parquet')
    if not os.path.exists(raw):
        X, y = fetch_raw(name, *OPENML_UCI[name])
        df = X.copy()
        df['__target__'] = y.astype(str).values
        df.attrs = {}
        df.to_parquet(raw)
    df = pd.read_parquet(raw)
    y_raw = df.pop('__target__')
    minority = y_raw.value_counts().idxmin()
    y = (y_raw == minority).astype(np.int8).values
    cat_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    for c in cat_cols:
        codes = df[c].astype('category').cat.codes.astype('float32')
        df[c] = codes.where(codes >= 0, np.nan)
    X = df.astype('float32').values
    splits = {}
    for s in [0, 1, 2]:
        idx = np.arange(len(y))
        tr, tmp = train_test_split(idx, test_size=0.4, stratify=y, random_state=s)
        va, te = train_test_split(tmp, test_size=0.5, stratify=y[tmp], random_state=s)
        splits[f'train_{s}'], splits[f'val_{s}'], splits[f'test_{s}'] = tr, va, te
    out = os.path.join(data_dir, 'processed', f'{name}.npz')
    np.savez_compressed(out, X=X, y=y, feature_names=np.array(df.columns, dtype=str),
                        positive_label=np.array(str(minority)), cat_cols=np.array(cat_cols, dtype=str), **splits)


def fingerprint(npz_path):
    import numpy as np
    d = np.load(npz_path)
    sha = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]
    split_keys = sorted(k for k in d.files if k.startswith(('train_', 'val_', 'test_')))
    joined = ''.join(sha(d[k]) for k in split_keys)
    return dict(shape='x'.join(map(str, d['X'].shape)), X=sha(d['X']), y=sha(d['y']),
                splits=hashlib.sha256(joined.encode()).hexdigest()[:12])


def prepare_data(names, fps, data_dir):
    os.makedirs(os.path.join(data_dir, 'processed'), exist_ok=True)
    bad = []
    for n in names:
        p = os.path.join(data_dir, 'processed', f'{n}.npz')
        if not os.path.exists(p):
            log(f'building dataset {n} (download once from OpenML/UCI)')
            build_processed(n, data_dir)
        got, want = fingerprint(p), fps[n]
        same = all(got[k] == want[k] for k in ('shape', 'X', 'y', 'splits'))
        log(f'dataset {n:16s} {got["shape"]:>9s}  fingerprint {"MATCHES the Colab run" if same else "DOES NOT MATCH"}')
        if not same:
            bad.append((n, got, want))
    if bad:
        log('STOP: the rebuilt data differs from the Colab run, so models would not be identical.')
        log('Fix: download MyDrive/rashomon_free_speed/data/processed/ from Google Drive and put the .npz files in')
        log(f'     {os.path.join(data_dir, "processed")}  (replace the ones there), then run again.')
        for n, g, w in bad:
            log(f'  {n}: got {g} expected {w}')
        sys.exit(2)


# ----------------------------------------------------------------------------------------- models (identical to Colab Stage 4a)
def sample_config(lib, config_id, base_seed=2026):
    import numpy as np
    rng = np.random.default_rng([base_seed, zlib.crc32(lib.encode()), config_id])
    loguni = lambda lo, hi: float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    logint = lambda lo, hi: int(round(loguni(lo, hi)))
    c = {'n_estimators': logint(50, 1000), 'learning_rate': loguni(0.01, 0.3)}
    if lib == 'lightgbm':
        c.update(num_leaves=logint(4, 256), max_depth=int(rng.choice([-1, 3, 4, 5, 6, 8, 10, 12])),
                 min_child_samples=logint(5, 100), subsample=float(rng.uniform(0.5, 1.0)),
                 colsample_bytree=float(rng.uniform(0.5, 1.0)), reg_lambda=loguni(1e-3, 10))
    elif lib == 'xgboost':
        c.update(max_depth=int(rng.integers(2, 13)), min_child_weight=loguni(1, 20),
                 subsample=float(rng.uniform(0.5, 1.0)), colsample_bytree=float(rng.uniform(0.5, 1.0)),
                 reg_lambda=loguni(1e-3, 10))
    else:
        c.update(depth=int(rng.integers(2, 11)), l2_leaf_reg=loguni(1, 10), subsample=float(rng.uniform(0.5, 1.0)))
    return c


def train(lib, cfg, X, y, seed):
    if lib == 'lightgbm':
        import lightgbm as lgb
        p = dict(objective='binary', learning_rate=cfg['learning_rate'], num_leaves=cfg['num_leaves'],
                 max_depth=cfg['max_depth'], min_child_samples=cfg['min_child_samples'],
                 bagging_fraction=cfg['subsample'], bagging_freq=1, feature_fraction=cfg['colsample_bytree'],
                 lambda_l2=cfg['reg_lambda'], num_threads=TRAIN_THREADS, seed=seed, deterministic=True,
                 force_col_wise=True, verbose=-1)
        return lgb.train(p, lgb.Dataset(X, y), num_boost_round=cfg['n_estimators'])
    if lib == 'xgboost':
        import xgboost as xgb
        p = dict(objective='binary:logistic', eta=cfg['learning_rate'], max_depth=cfg['max_depth'],
                 min_child_weight=cfg['min_child_weight'], subsample=cfg['subsample'],
                 colsample_bytree=cfg['colsample_bytree'], reg_lambda=cfg['reg_lambda'],
                 tree_method='hist', nthread=TRAIN_THREADS, seed=seed)
        return xgb.train(p, xgb.DMatrix(X, label=y), num_boost_round=cfg['n_estimators'])
    from catboost import CatBoostClassifier
    m = CatBoostClassifier(iterations=cfg['n_estimators'], learning_rate=cfg['learning_rate'], depth=cfg['depth'],
                           l2_leaf_reg=cfg['l2_leaf_reg'], bootstrap_type='Bernoulli', subsample=cfg['subsample'],
                           thread_count=TRAIN_THREADS, random_seed=seed, verbose=0, allow_writing_files=False)
    return m.fit(X, y)


def set_threads(lib, model, t):
    if lib == 'xgboost':
        model.set_param({'nthread': t})


def predict(lib, model, X, t):
    if lib == 'lightgbm':
        return model.predict(X, num_threads=t)
    if lib == 'xgboost':
        return model.inplace_predict(X)
    return model.predict(X, prediction_type='Probability', thread_count=t)[:, 1]


# ----------------------------------------------------------------------------------------- measurement
def idle_power(rapl, seconds):
    a = rapl.read(); t0 = time.perf_counter()
    time.sleep(seconds)
    b = rapl.read(); dt = time.perf_counter() - t0
    e = rapl.delta(a, b)
    return e['pkg'] / dt, e['dram'] / dt


def energy_window(rapl, fn, preds_per_call, window_s, min_calls=20):
    for _ in range(3):
        fn()                                   # warm-up
    n = 0
    a = rapl.read(); t0 = time.perf_counter()
    while True:
        fn(); n += 1
        if n >= min_calls and time.perf_counter() - t0 >= window_s:
            break
    dt = time.perf_counter() - t0; b = rapl.read()
    e = rapl.delta(a, b)
    return dict(calls=n, preds=n * preds_per_call, seconds=dt, E_pkg_J=e['pkg'], E_dram_J=e['dram'])


def pin_to(cpus):
    try:
        os.sched_setaffinity(0, cpus)
    except Exception:
        pass


def run_group(run, data_dir, rapl, rounds, window_s, idle_s, core, all_cpus):
    import numpy as np
    from sklearn.metrics import roc_auc_score
    ds, lib, sp = run['dataset'], run['lib'], run['split']
    d = np.load(os.path.join(data_dir, 'processed', f'{ds}.npz'))
    X, y = d['X'], d['y']
    tr, va, te = d[f'train_{sp}'], d[f'val_{sp}'], d[f'test_{sp}']
    cids = sorted(set(run['picks']))

    pin_to(all_cpus)
    models, check = {}, {}
    for cid in cids:
        m = train(lib, sample_config(lib, cid), X[tr], y[tr], seed=cid)
        set_threads(lib, m, TRAIN_THREADS)
        check[cid] = roc_auc_score(y[va], predict(lib, m, X[va], TRAIN_THREADS))
        set_threads(lib, m, INFER_THREADS)
        models[cid] = m
    best_diff = abs(check[run['picks'][0]] - run['best_val'])

    rng = np.random.default_rng(1000 + sp)
    Xt = X[te]
    Xb = np.ascontiguousarray(Xt[rng.integers(0, len(Xt), 1024)])
    singles = [np.ascontiguousarray(Xt[i:i + 1]) for i in rng.integers(0, len(Xt), 200)]

    pin_to({core})
    rows = []
    gc.collect(); gc.disable()
    try:
        for r in range(rounds):
            p_idle, p_idle_dram = idle_power(rapl, idle_s)
            order = cids[:]; random.Random(7919 * r + 31 * sp + LIBS.index(lib)).shuffle(order)
            for cid in order:
                m = models[cid]
                cyc = itertools.cycle(singles)
                modes = [('batch1024', lambda m=m: predict(lib, m, Xb, INFER_THREADS), 1024),
                         ('single', lambda m=m, c=cyc: predict(lib, m, next(c), INFER_THREADS), 1)]
                if r % 2:
                    modes.reverse()
                for mode, fn, ppc in modes:
                    w = energy_window(rapl, fn, ppc, window_s)
                    net = w['E_pkg_J'] - p_idle * w['seconds']
                    rows.append(dict(dataset=ds, lib=lib, split=sp, config_id=cid, round=r, mode=mode, **w,
                                     P_idle_pkg_W=p_idle, P_idle_dram_W=p_idle_dram,
                                     P_pkg_W=w['E_pkg_J'] / w['seconds'], E_net_pkg_J=net,
                                     J_per_1k_pkg=1000 * w['E_pkg_J'] / w['preds'],
                                     J_per_1k_net=1000 * net / w['preds'],
                                     J_per_1k_dram=1000 * w['E_dram_J'] / w['preds'],
                                     us_per_pred=1e6 * w['seconds'] / w['preds'],
                                     val_auc_rebuilt=check[cid]))
    finally:
        gc.enable()
        pin_to(all_cpus)
    del models; gc.collect()
    return rows, best_diff


def summarize(raw, runs, out_dir):
    import numpy as np, pandas as pd
    from scipy.stats import spearmanr
    med = raw.groupby(['dataset', 'lib', 'split', 'config_id', 'mode'])[
        ['J_per_1k_pkg', 'J_per_1k_net', 'J_per_1k_dram', 'us_per_pred', 'P_pkg_W', 'P_idle_pkg_W']].median().reset_index()
    med.to_csv(os.path.join(out_dir, 'energy_per_model_median.csv'), index=False)
    key = med.set_index(['dataset', 'lib', 'split', 'config_id', 'mode'])
    rows = []
    for run in runs:
        best = run['picks'][0]
        for (rule, eps), cid in zip(PICK_COLS[1:], run['picks'][1:]):
            for mode in ('batch1024', 'single'):
                try:
                    b = key.loc[(run['dataset'], run['lib'], run['split'], best, mode)]
                    c = key.loc[(run['dataset'], run['lib'], run['split'], cid, mode)]
                except KeyError:
                    continue
                rows.append(dict(dataset=run['dataset'], lib=run['lib'], split=run['split'], rule=rule, eps=eps, mode=mode,
                                 best_id=best, pick_id=cid, same_model=int(best == cid),
                                 energy_ratio_pkg=b.J_per_1k_pkg / c.J_per_1k_pkg,
                                 energy_ratio_net=b.J_per_1k_net / c.J_per_1k_net if c.J_per_1k_net > 0 else np.nan,
                                 latency_ratio=b.us_per_pred / c.us_per_pred,
                                 kWh_saved_per_1e9_pkg=(b.J_per_1k_pkg - c.J_per_1k_pkg) * 1e6 / 3.6e6,
                                 kWh_saved_per_1e9_net=(b.J_per_1k_net - c.J_per_1k_net) * 1e6 / 3.6e6))
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(out_dir, 'energy_selection_comparison.csv'), index=False)
    if S.empty:
        return
    Sm = S[S.dataset != 'credit_g']
    agg = Sm.groupby(['mode', 'rule', 'eps']).agg(
        cells=('energy_ratio_pkg', 'size'), median_energy_ratio_pkg=('energy_ratio_pkg', 'median'),
        median_energy_ratio_net=('energy_ratio_net', 'median'), median_latency_ratio=('latency_ratio', 'median'),
        median_kWh_saved_per_billion_net=('kWh_saved_per_1e9_net', 'median')).round(4)
    agg.to_csv(os.path.join(out_dir, 'energy_summary.csv'))
    log('ENERGY SUMMARY (credit_g excluded; ratio = best-AUC model / selected model, >1 means the selected model uses less energy)')
    print(agg.to_string(), flush=True)
    lib_tab = Sm[(Sm.rule == 'cheapest_latency') & (Sm.eps == 0.005)].groupby(['mode', 'lib'])[
        ['energy_ratio_pkg', 'energy_ratio_net', 'latency_ratio']].median().round(3)
    print('\nBy library, cheapest_latency, eps 0.005:\n' + lib_tab.to_string(), flush=True)
    for mode in ('batch1024', 'single'):
        q = med[med['mode'] == mode]
        if len(q) > 3:
            rho = spearmanr(q.us_per_pred, q.J_per_1k_net).statistic
            print(f'Spearman rho (latency vs net energy per prediction), {mode}: {rho:.3f}', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--check', action='store_true', help='only check the machine and RAPL access')
    ap.add_argument('--quick', action='store_true', help='1 tuning run, 1 round, short windows; writes results_quick/')
    ap.add_argument('--rounds', type=int, default=5)
    ap.add_argument('--window', type=float, default=1.5, help='seconds per energy window')
    ap.add_argument('--idle', type=float, default=3.0, help='seconds of idle baseline per round')
    ap.add_argument('--core', type=int, default=-1, help='CPU to pin inference to (default: last CPU)')
    ap.add_argument('--out', default=None, help='results folder (default: ./results or ./results_quick)')
    ap.add_argument('--data', default=os.path.join(HERE, 'data'))
    ap.add_argument('--fake-rapl', action='store_true', help=argparse.SUPPRESS)        # developer test only
    ap.add_argument('--allow-virtual', action='store_true', help=argparse.SUPPRESS)    # developer test only
    a = ap.parse_args()

    rapl = Rapl(fake=a.fake_rapl)
    log('RAPL domains:', rapl.describe() or 'none found')
    if not check_machine(rapl, allow_virtual=a.allow_virtual or a.fake_rapl):
        sys.exit(1)
    env = machine_info(rapl)
    for k, v in env.items():
        log(f'{k:16s}: {v}')
    off = [f'{k} {env[k]} (expected {v})' for k, v in EXPECTED_VERSIONS.items() if env[k] != v]
    if off:
        log('WARNING: library versions differ from the Colab run: ' + '; '.join(off))
    if env['loadavg_1m'] > 1.0:
        log(f'WARNING: the machine is busy (load {env["loadavg_1m"]:.2f}). Close other programs for clean energy numbers.')
    if a.check:
        log('CHECK PASSED: bare metal, RAPL readable. Ready for --quick and then the full run.')
        return

    runs, fps = load_selections(os.path.join(HERE, 'selected_models.txt'))
    if a.quick:
        runs = [r for r in runs if r['dataset'] == 'phoneme' and r['lib'] == 'lightgbm' and r['split'] == 0]
        a.rounds, a.window, a.idle = 1, 0.5, 1.0
    out = a.out or os.path.join(HERE, 'results_quick' if a.quick else 'results')
    if a.fake_rapl:
        out += '_FAKE_TEST'
    raw_dir = os.path.join(out, 'raw'); os.makedirs(raw_dir, exist_ok=True)
    stamp = env['time_utc'][:19].replace(':', '-')
    with open(os.path.join(out, f'machine_{stamp}.json'), 'w') as f:
        json.dump(env, f, indent=2)

    prepare_data(sorted({r['dataset'] for r in runs}), fps, a.data)

    all_cpus = os.sched_getaffinity(0)
    core = a.core if a.core >= 0 else max(all_cpus)
    n_models = sum(len(set(r['picks'])) for r in runs)
    log(f'{len(runs)} tuning runs, {n_models} models | rounds {a.rounds}, window {a.window}s, idle {a.idle}s, inference pinned to CPU {core}')
    import pandas as pd
    t_all, done_models, worst_diff = time.time(), 0, 0.0
    for i, run in enumerate(runs, 1):
        name = f"{run['dataset']}_{run['lib']}_s{run['split']}"
        path = os.path.join(raw_dir, f'energy_{name}.csv')
        if os.path.exists(path):
            continue
        t0 = time.time()
        rows, diff = run_group(run, a.data, rapl, a.rounds, a.window, a.idle, core, all_cpus)
        worst_diff = max(worst_diff, diff)
        pd.DataFrame(rows).to_csv(path + '.tmp', index=False)
        os.replace(path + '.tmp', path)                      # atomic: a crash never leaves a half file
        done_models += len(set(run['picks']))
        eta = (time.time() - t_all) / done_models * (n_models - done_models) / 3600
        flag = '' if diff < 1e-6 else f'  (best-model val AUC differs by {diff:.1e})'
        log(f'{i:2d}/{len(runs)} {name:28s} {len(set(run["picks"]))} models {time.time() - t0:5.0f}s | ETA ~{eta:.1f} h{flag}')
        with open(os.path.join(out, 'progress.txt'), 'w') as f:
            f.write(f'{datetime.datetime.now():%Y-%m-%d %H:%M} | {i}/{len(runs)} | {name} | ETA ~{eta:.1f} h\n')

    files = sorted(glob.glob(os.path.join(raw_dir, 'energy_*.csv')))
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    raw.to_csv(os.path.join(out, 'energy_raw_all.csv'), index=False)
    summarize(raw, runs, out)
    n_runs_done = len(files)
    rebuilt = raw.groupby(['dataset', 'lib', 'split', 'config_id']).val_auc_rebuilt.first()
    diffs = [abs(rebuilt[(r['dataset'], r['lib'], r['split'], r['picks'][0])] - r['best_val'])
             for r in runs if (r['dataset'], r['lib'], r['split'], r['picks'][0]) in rebuilt.index]
    worst_diff = max(diffs) if diffs else float('nan')
    log(f'Rebuild check: best-AUC models whose validation AUC differs from Colab by >1e-6: '
        f'{sum(d > 1e-6 for d in diffs)}/{len(diffs)} (max difference {worst_diff:.2e})')
    with open(os.path.join(out, 'RESULTS_DONE.txt'), 'w') as f:
        f.write(f'Finished {datetime.datetime.now(datetime.timezone.utc).isoformat()} | runs {n_runs_done}/{len(runs)} | '
                f'rows {len(raw)} | max best-model val AUC difference vs Colab {worst_diff:.2e}\n')
    log('=' * 70)
    log(f'ENERGY RUN DONE: {n_runs_done}/{len(runs)} tuning runs, {len(raw)} measurement rows. Results in: {out}')
    log('Next: upload this whole folder to Google Drive -> MyDrive/rashomon_free_speed/results/energy_linux/')
    log('=' * 70)


if __name__ == '__main__':
    main()
