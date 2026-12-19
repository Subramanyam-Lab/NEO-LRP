"""Plot the number of Prodhon instances needed to recover the offline training cost."""

import colorsys
import math
import sys
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_results import load_results


def scaled_label_time(path):
    with path.open() as f:
        for line in f:
            if line.startswith("#solve_time_vroom_scaled_f1000 "):
                yield float(line.split()[1].rstrip("s"))


labels_dir = Path(__file__).resolve().parents[3] / "training" / "data" / "labels"
times = [t for name in ("train_val.txt", "test.txt") for t in scaled_label_time(labels_dir / name)]
if len(times) != 120000:
    raise ValueError("Expected 120000 scaled VROOM labels.")
budget = math.fsum(times) + 6 * 3600

results, _ = load_results("P_prodhon", str)
neo_time = results["T_total"].mean()
with open("prodhon_sota_table_updated.tex") as f:
    rows = [line.split("&") for line in f if line.strip() and line.strip()[0].isdigit()]
baseline_times = [mean(float(row[i]) for row in rows) for i in (3, 5, 7, 9)]
counts = [math.ceil(budget / (t - neo_time)) for t in baseline_times]

plt.rcParams.update({
    'text.usetex': True,
    'text.latex.preamble': r'\usepackage{amsfonts}',
    'font.family': 'serif',
    'font.serif': ['Computer Modern Roman'],
    'font.size': 13.5,
    'axes.linewidth': 0.5,
    'xtick.major.width': 0.4,
    'ytick.major.width': 0.4,
    'pdf.fonttype': 42,
})
colors = {'HCC-500K': 'purple', 'TSBA_speed': 'orange', 'GRASP/VNS': 'green',
          'HALNS': 'blue'}


def muted_fill(color):
    hue, lightness, saturation = colorsys.rgb_to_hls(*to_rgb(color))
    return colorsys.hls_to_rgb(hue, 0.60 + 0.20 * lightness, min(saturation, 0.35))


fills = {name: muted_fill(color) for name, color in colors.items()}
labels = {'HCC-500K': 'HCC-500K', 'TSBA_speed': r'TSBA$_{\mathrm{speed}}$',
          'GRASP/VNS': 'GRASP/VNS', 'HALNS': 'HALNS'}


def time_label(seconds):
    return rf"{{\fontsize{{11}}{{13}}\selectfont ({float(seconds):,.2f} s)}}"


names = list(labels)
ticks = [labels[name] + '\n' + time_label(t) for name, t in zip(names, baseline_times)]
positions = list(range(len(counts)))

fig, ax = plt.subplots(figsize=(5.8, 3.0))
fig.subplots_adjust(left=0.25, right=0.98, bottom=0.20, top=0.97)
ax.barh(positions, [n - 1 for n in counts], left=1, height=0.48,
        color=[fills[name] for name in names],
        edgecolor=[colors[name] for name in names], linewidth=0.35, zorder=3)
ax.set_yticks(positions, labels=ticks)
ax.set_ylim(3.6, -0.6)
ax.set_xscale('log')
ax.set_xlim(1, 20000)
ax.xaxis.set_major_locator(FixedLocator([1, 10, 100, 1000, 10000]))
ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f'{int(x):,}'))
ax.xaxis.set_minor_locator(NullLocator())
ax.tick_params(axis='y', length=0, pad=7)
ax.tick_params(axis='x', labelsize=12)
ax.grid(axis='x', linestyle='--', linewidth=0.35, color='0.85', zorder=0)
for y, n in zip(positions, counts):
    ax.annotate(f'{n:,}', (n, y), xytext=(4, 0), textcoords='offset points',
                va='center', ha='left', fontsize=13.5)
ax.set_xlabel(r'Number of instances to break even ($\mathbb{P}$)', labelpad=7, fontsize=14)

fig.savefig('cost_recovery.pdf', bbox_inches='tight')
fig.savefig('cost_recovery.png', dpi=170, bbox_inches='tight')
