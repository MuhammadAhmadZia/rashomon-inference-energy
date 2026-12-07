"""Methodology figures, v2 (matplotlib only, no external images)."""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Polygon, Rectangle, Wedge

OUT = 'figures_out'
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9})
INK = '#2B2B2B'
SOFT = '#5A5A5A'


def rbox(ax, x, y, w, h, fc, ec='none', lw=0, r=0.018, z=1, alpha=1.0):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw, zorder=z, alpha=alpha)
    ax.add_patch(p)
    return p


def card(ax, x, y, w, h, num, title, body, color, glyph=None, hb=0.062, aspect=1.0):
    rbox(ax, x + 0.004, y - 0.006, w, h, '#000000', z=1, alpha=0.10)                 # shadow
    rbox(ax, x, y, w, h, 'white', ec='#D0D0D0', lw=0.8, z=2)                          # card
    rbox(ax, x, y + h - hb, w, hb, color, z=3)                                        # header band
    ax.add_patch(Rectangle((x, y + h - hb), w, hb / 2, fc=color, ec='none', zorder=3))  # square lower corners
    if num is not None:
        ax.plot([x + 0.022], [y + h - hb / 2], marker='o', ms=15, mfc='white', mec='none', zorder=4)
        ax.text(x + 0.022, y + h - hb / 2, str(num), ha='center', va='center', fontsize=8.5, fontweight='bold', color=color, zorder=5)
        tx = x + 0.044
    else:
        tx = x + 0.012
    ax.text(tx, y + h - hb / 2, title, ha='left', va='center', fontsize=9.2, fontweight='bold', color='white', zorder=5)
    ax.text(x + 0.012, y + h - hb - 0.022, body, ha='left', va='top', fontsize=7.9, color=INK, linespacing=1.45, zorder=5)
    if glyph:
        glyph(ax, x + w - 0.052, y + 0.018, 0.042, 0.062, color)


def arrow(ax, x0, y0, x1, y1, color='#4A4A4A', ls='-', lw=1.6, rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>,head_length=5,head_width=3.2', lw=lw, color=color,
                                 linestyle=ls, connectionstyle=f'arc3,rad={rad}', zorder=6, shrinkA=0, shrinkB=0))


# ---------------------------------------------------------------- small glyphs (all drawn, x,y = lower-left, w,h = size)
def g_table(ax, x, y, w, h, c):
    for i in range(4):
        for j in range(3):
            ax.add_patch(Rectangle((x + j * w / 3, y + i * h / 4), w / 3 * 0.92, h / 4 * 0.86,
                                   fc=c if i == 3 else '#EDEDED', ec='none', zorder=5, alpha=0.9 if i == 3 else 1))


def g_trees(ax, x, y, w, h, c):
    for k, s in enumerate([0.8, 1.0, 0.7]):
        cx = x + w * (0.18 + 0.32 * k)
        ax.add_patch(Polygon([[cx - w * 0.15 * s, y + h * 0.25], [cx + w * 0.15 * s, y + h * 0.25], [cx, y + h * (0.25 + 0.7 * s)]],
                             fc=c, ec='none', alpha=0.55 + 0.15 * k, zorder=5))
        ax.add_patch(Rectangle((cx - w * 0.025, y + h * 0.08), w * 0.05, h * 0.17, fc=SOFT, ec='none', zorder=5))


def g_band(ax, x, y, w, h, c):
    rng = np.random.default_rng(3)
    px, py = rng.uniform(0, 1, 16), rng.uniform(0, 1, 16)
    ax.add_patch(Rectangle((x, y + h * 0.68), w, h * 0.3, fc=c, alpha=0.18, ec='none', zorder=4))
    for a, b in zip(px, py):
        ax.add_patch(Circle((x + a * w, y + b * h), w * 0.045, fc=c if b > 0.68 else '#BBBBBB', ec='none', zorder=5))


def g_bars(ax, x, y, w, h, c):
    hs = [0.9, 0.55, 0.75, 0.25, 0.6]
    for k, v in enumerate(hs):
        ax.add_patch(Rectangle((x + k * w / 5, y), w / 5 * 0.75, h * v, fc=c if v == min(hs) else '#CFCFCF', ec='none', zorder=5))


def g_ci(ax, x, y, w, h, c):
    ax.plot([x, x + w], [y + h * 0.25, y + h * 0.25], color='#D55E00', lw=1.1, ls='--', zorder=5)
    for k, (m, e) in enumerate([(0.62, 0.18), (0.55, 0.22), (0.7, 0.15)]):
        cx = x + w * (0.2 + 0.3 * k)
        ax.plot([cx, cx], [y + h * (m - e), y + h * (m + e)], color=c, lw=1.3, zorder=5)
        ax.add_patch(Circle((cx, y + h * m), w * 0.06, fc=c, ec='none', zorder=6))


def g_front(ax, x, y, w, h, c):
    t = np.linspace(0, 1, 30)
    ax.plot(x + w * t, y + h * (0.15 + 0.8 * (1 - t) ** 2.2), color=c, lw=1.6, zorder=5)
    for a in [0.1, 0.35, 0.6, 0.85]:
        ax.add_patch(Circle((x + w * a, y + h * (0.15 + 0.8 * (1 - a) ** 2.2)), w * 0.06, fc=c, ec='white', lw=0.6, zorder=6))


def g_watch(ax, x, y, w, h, c):
    cx, cy, r = x + w / 2, y + h * 0.45, min(w, h) * 0.42
    ax.add_patch(Circle((cx, cy), r, fc='white', ec=c, lw=1.5, zorder=5))
    ax.add_patch(Rectangle((cx - r * 0.18, cy + r * 0.95), r * 0.36, r * 0.3, fc=c, ec='none', zorder=5))
    ax.plot([cx, cx], [cy, cy + r * 0.7], color=INK, lw=1.1, zorder=6)
    ax.plot([cx, cx + r * 0.5], [cy, cy - r * 0.2], color=INK, lw=1.1, zorder=6)


def g_check(ax, x, y, w, h, c):
    ax.add_patch(Circle((x + w / 2, y + h * 0.45), min(w, h) * 0.45, fc=c, ec='none', zorder=5, alpha=0.9))
    ax.plot([x + w * 0.28, x + w * 0.45, x + w * 0.74], [y + h * 0.45, y + h * 0.3, y + h * 0.62], color='white', lw=2.0,
            solid_capstyle='round', zorder=6)


def g_bolt(ax, x, y, w, h, c):
    pts = [[0.55, 1.0], [0.15, 0.45], [0.45, 0.45], [0.35, 0.0], [0.85, 0.6], [0.55, 0.6], [0.7, 1.0]]
    ax.add_patch(Polygon([[x + w * a, y + h * b] for a, b in pts], fc='#F2B701', ec=c, lw=0.8, zorder=5))


def g_line(ax, x, y, w, h, c):
    rng = np.random.default_rng(5)
    t = rng.uniform(0.05, 0.95, 14)
    for a in t:
        ax.add_patch(Circle((x + w * a, y + h * (a + rng.normal(0, 0.05))), w * 0.045, fc=c, ec='none', zorder=5, alpha=0.85))
    ax.plot([x, x + w], [y, y + h], color=INK, lw=0.9, ls='--', zorder=4)


def g_cloud(ax, x, y, s, c):
    for dx, dy, r in [(0, 0, 0.55), (0.55, 0.18, 0.7), (1.15, 0, 0.5)]:
        ax.add_patch(Circle((x + dx * s, y + dy * s), r * s, fc=c, ec='none', zorder=5))
    ax.add_patch(Rectangle((x, y - 0.5 * s), 1.15 * s, 0.5 * s, fc=c, ec='none', zorder=5))


def g_chip(ax, x, y, s, c):
    ax.add_patch(Rectangle((x, y), s, s, fc=c, ec='none', zorder=5))
    ax.add_patch(Rectangle((x + s * 0.25, y + s * 0.25), s * 0.5, s * 0.5, fc='white', ec='none', zorder=6))
    for k in range(3):
        o = s * (0.2 + 0.3 * k)
        for (a, b, cw, ch) in [(x + o, y - s * 0.18, s * 0.08, s * 0.18), (x + o, y + s, s * 0.08, s * 0.18),
                               (x - s * 0.18, y + o, s * 0.18, s * 0.08), (x + s, y + o, s * 0.18, s * 0.08)]:
            ax.add_patch(Rectangle((a, b), cw, ch, fc=c, ec='none', zorder=5))


# =============================================================== Figure 1: study pipeline
fig = plt.figure(figsize=(11.5, 6.9))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')

C1 = ['#3B6EA8', '#2F5E99', '#5B4B9A', '#7A3E8E', '#1F8A8A']
C_BASE, C_RT = '#D9822B', '#1F8A8A'
C_E = ['#2E8B57', '#23774A', '#1A633D']

# panels
rbox(ax, 0.01, 0.415, 0.98, 0.575, '#EEF4FB', r=0.025, z=0)
rbox(ax, 0.01, 0.01, 0.98, 0.37, '#EEF7F0', r=0.025, z=0)
g_cloud(ax, 0.030, 0.958, 0.011, '#3B6EA8')
ax.text(0.062, 0.957, 'Cloud notebook  |  Google Colab, 2 vCPUs  |  training, latency, statistics', fontsize=9, color='#2F5E99',
        fontweight='bold', va='center')
g_chip(ax, 0.258, 0.338, 0.018, '#2E8B57')
ax.text(0.292, 0.348, 'Bare-metal Linux PC  |  Intel Core i5-8500  |  RAPL energy counters', fontsize=9, color='#23774A',
        fontweight='bold', va='center')

w, h, y1 = 0.172, 0.29, 0.635
xs = [0.025, 0.218, 0.411, 0.604, 0.797]
card(ax, xs[0], y1, w, h, 1, 'Data', '9 public tabular datasets\nminority class = positive\n3 stratified splits\n60 / 20 / 20 %', C1[0], g_table)
card(ax, xs[1], y1, w, h, 2, 'Random search', 'LightGBM, XGBoost,\nCatBoost\n120 configs per run\n81 runs, 9,720 models', C1[1], g_trees)
card(ax, xs[2], y1, w, h, 3, 'Rashomon sets', 'models within ε of the\nbest validation AUC\nε = 0.001, 0.005,\n0.010', C1[2], g_band)
card(ax, xs[3], y1, w, h, 4, 'Selection', 'best validation AUC\nlowest batch latency\nfewest tree nodes', C1[3], g_bars)
card(ax, xs[4], y1, w, h, 5, 'Held-out test', 'paired DeLong test\nnon-inferiority\nmargins δ = 0.01, δ = ε', C1[4], g_ci)
for i in range(4):
    arrow(ax, xs[i] + w + 0.004, y1 + h * 0.5, xs[i + 1] - 0.004, y1 + h * 0.5)

y2, h2 = 0.445, 0.155
card(ax, xs[1], y2, w, h2, None, 'Baseline: NSGA-II', 'same space and budget\nAUC + latency, 9,720 trials', C_BASE, None)
card(ax, xs[3], y2, w * 2 + 0.021, h2, None, 'Re-timing and comparison',
     'selected models retrained and timed together\n5 interleaved rounds, latency ratios, hypervolume', C_RT, g_watch)
arrow(ax, xs[1] + w / 2, y1 - 0.006, xs[1] + w / 2, y2 + h2 + 0.002)
arrow(ax, xs[3] + w / 2, y1 - 0.006, xs[3] + w / 2, y2 + h2 + 0.002)
arrow(ax, xs[1] + w + 0.004, y2 + h2 * 0.45, xs[3] - 0.004, y2 + h2 * 0.45, color=C_BASE, ls=(0, (4, 3)))

# bridge between panels
xr, yg = xs[3] + w * 1.5, 0.397
ax.plot([xr, xr], [y2 - 0.006, yg], color='#4A4A4A', lw=1.6, zorder=6)
ax.plot([xr, 0.165], [yg, yg], color='#4A4A4A', lw=1.6, zorder=6)
arrow(ax, 0.165, yg, 0.165, 0.06 + 0.225 + 0.003)
ax.text((xr + 0.165) / 2, yg, '  359 selected configurations  ', fontsize=8.2, ha='center', va='center', color=INK, zorder=7,
        bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='#BDBDBD', lw=0.6))

w3, h3, y3 = 0.29, 0.225, 0.06
x3 = [0.025, 0.355, 0.685]
card(ax, x3[0], y3, w3, h3, 6, 'Rebuild and verify', 'retrain from stored configurations\ndata fingerprints: 9 of 9 match\nvalidation AUC: identical', C_E[0], g_check)
card(ax, x3[1], y3, w3, h3, 7, 'RAPL energy', 'package and DRAM counters\none pinned core, 5 rounds\nidle baseline every round\nbatch of 1,024 and single row', C_E[1], g_bolt)
card(ax, x3[2], y3, w3, h3, 8, 'Energy analysis', 'net energy per 1,000 predictions\nenergy ratio, best vs selected\nenergy against latency', C_E[2], g_line)
arrow(ax, x3[0] + w3 + 0.004, y3 + h3 * 0.5, x3[1] - 0.004, y3 + h3 * 0.5)
arrow(ax, x3[1] + w3 + 0.004, y3 + h3 * 0.5, x3[2] - 0.004, y3 + h3 * 0.5)

for ext in ('png', 'pdf'):
    fig.savefig(os.path.join(OUT, 'fig0a_study_pipeline.' + ext), dpi=300, bbox_inches='tight', pad_inches=0.05)
plt.close(fig)

# =============================================================== Figure 2: energy measurement protocol
fig = plt.figure(figsize=(11.5, 5.0))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
C_IDLE, C_B, C_S, C_T = '#BDBDBD', '#0072B2', '#E69F00', '#9DB9D5'

# timeline layout
segs = []   # (x0, x1, kind, label, model)
x = 0.175
round_spans = []
for r, (order, modes) in enumerate([(['m3', 'm1', 'm2'], ['batch', 'single']), (['m2', 'm3', 'm1'], ['single', 'batch'])]):
    x0 = x
    segs.append((x, x + 0.042, 'idle', 'idle\n3 s', None)); x += 0.042
    for m in order:
        for md in modes:
            segs.append((x, x + 0.038, md, md, m)); x += 0.038
    round_spans.append((x0, x, f'Round {r + 1}'))
    x += 0.018
x_end = x

# schematic power trace (top)
base, yb, yscale = 0.50, 0.53, 0.30
rng = np.random.default_rng(11)
ax.text(0.012, 0.93, 'package\npower', fontsize=8.2, color=SOFT, va='top')
ax.annotate('', xy=(0.075, 0.95), xytext=(0.075, 0.52), arrowprops=dict(arrowstyle='-|>', lw=0.9, color=SOFT))
ax.plot([0.075, x_end + 0.005], [0.52, 0.52], color=SOFT, lw=0.9)
p_idle = 0.06
level = {'idle': p_idle, 'batch': 0.30, 'single': 0.27}
# train block power (schematic, two threads)
ax.add_patch(Rectangle((0.085, 0.52), 0.075, 0.33, fc=C_T, ec='none', alpha=0.55, zorder=2))
ax.text(0.1225, 0.87, 'training', ha='center', fontsize=7.6, color=SOFT)
for (a, b, kind, _, _) in segs:
    lv = level[kind] + (rng.normal(0, 0.012) if kind != 'idle' else 0)
    col = C_IDLE if kind == 'idle' else (C_B if kind == 'batch' else C_S)
    ax.add_patch(Rectangle((a, 0.52), b - a, p_idle, fc='#E0E0E0', ec='none', hatch='////', zorder=2))
    if kind != 'idle':
        ax.add_patch(Rectangle((a, 0.52 + p_idle), b - a, lv - p_idle, fc=col, ec='none', alpha=0.35, zorder=2))
    ax.plot([a, b], [0.52 + lv, 0.52 + lv], color=INK if kind != 'idle' else SOFT, lw=1.2, zorder=3)
ax.plot([0.16, x_end], [0.52 + p_idle, 0.52 + p_idle], color='#D55E00', lw=0.9, ls='--', zorder=4)
ax.text(x_end + 0.008, 0.52 + p_idle, 'P_idle', color='#D55E00', fontsize=8, va='center')
ax.text(x_end + 0.008, 0.52 + 0.20, 'net energy\n= bar area\nabove P_idle', color=INK, fontsize=7.8, va='center')
ax.text(0.5, 0.985, 'schematic, not measured values', fontsize=7.5, color='#8A8A8A', ha='center', va='top', style='italic')

# timeline blocks (bottom)
yt, ht = 0.30, 0.12
rbox(ax, 0.085, yt, 0.075, ht, C_T, r=0.012, z=3)
ax.text(0.1225, yt + ht / 2, 'train\nmodels', ha='center', va='center', fontsize=7.8, color=INK, zorder=4)
for (a, b, kind, lab, m) in segs:
    col = C_IDLE if kind == 'idle' else (C_B if kind == 'batch' else C_S)
    rbox(ax, a + 0.0015, yt, b - a - 0.003, ht, col, r=0.008, z=3)
    ax.text((a + b) / 2, yt + ht / 2, lab, ha='center', va='center', fontsize=7.4, zorder=4,
            color='white' if kind != 'idle' else INK, fontweight='bold' if kind != 'idle' else 'normal')
for i in range(0, len(segs)):
    a, b, kind, lab, m = segs[i]
    if kind != 'idle' and i + 1 < len(segs) and segs[i + 1][4] == m:
        ax.text(b, yt - 0.03, m, ha='center', va='top', fontsize=7.8, color=SOFT)
for (a, b, name) in round_spans:
    ax.annotate('', xy=(a, yt - 0.085), xytext=(b, yt - 0.085), arrowprops=dict(arrowstyle='<->', lw=0.9, color=SOFT))
    ax.text((a + b) / 2, yt - 0.1, name + '  (random model order)', ha='center', va='top', fontsize=8, color=INK)
ax.text(x_end + 0.004, yt + ht / 2, '. . .  to\nround 5', ha='left', va='center', fontsize=8.2, color=INK)
g_chip(ax, 0.017, yt + 0.035, 0.035, '#23774A')
ax.text(0.035, yt - 0.03, '1 core', ha='center', va='top', fontsize=7.6, color=SOFT)

# formula card (right)
fx, fy, fw, fh = 0.818, 0.06, 0.175, 0.44
card(ax, fx, fy, fw, fh, None, 'Per window', 'runs ≥ 1.5 s and ≥ 20 calls\n\nnet energy per prediction\n\n\n\nE_pkg: RAPL package energy\nt: window length\nN: predictions in window\n\nreported: median of 5 rounds', '#23774A', None)
ax.text(fx + fw / 2, fy + fh - 0.062 - 0.155, 'e = (E_pkg − P_idle · t) / N', ha='center', va='center', fontsize=8.0, fontweight='bold', color='#1A633D', zorder=6)

# legend
for k, (c, lab) in enumerate([(C_IDLE, 'idle reading'), (C_B, 'batch of 1,024 rows'), (C_S, 'single-row requests'), (C_T, 'training')]):
    rbox(ax, 0.175 + k * 0.155, 0.045, 0.022, 0.035, c, r=0.006, z=3)
    ax.text(0.175 + k * 0.155 + 0.03, 0.0625, lab, va='center', fontsize=8, color=INK)

for ext in ('png', 'pdf'):
    fig.savefig(os.path.join(OUT, 'fig0b_energy_protocol.' + ext), dpi=300, bbox_inches='tight', pad_inches=0.05)
plt.close(fig)
print('ok')
