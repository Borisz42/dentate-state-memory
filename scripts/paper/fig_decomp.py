"""Paper 1b Figure 2: dev 2x2 accuracy per task (reads paper/decomp_2x2.json; writes paper/figures/fig_decomp.pdf).

    python -m scripts.paper.fig_decomp
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = json.loads((ROOT / "paper" / "decomp_2x2.json").read_text(encoding="utf-8"))

TASKS = [("babilong_qa1", "qa1"), ("babilong_qa2", "qa2"), ("babilong_qa3", "qa3"),
         ("babilong_qa15", "qa15"), ("babilong_qa16", "qa16"), ("ruler_vt", "VT")]
# Hybrid is the neutral reference; hue = arm (render-matched orange, Dentate blue); texture = modules off
BARS = [("H", "Hybrid", "#9a9a9a", None), ("R_off", "Render-matched, modules off", "#f47230", "////"),
        ("D_off", "Dentate, modules off", "#257de0", "////"), ("R_on", "Render-matched, modules on", "#f47230", None),
        ("D_on", "Dentate, modules on", "#257de0", None)]

plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.edgecolor": "#666666", "hatch.linewidth": 0.6})
fig, ax = plt.subplots(figsize=(3.15, 1.85))
w, gap = 0.15, 0.02
for j, (cell, label, color, hatch) in enumerate(BARS):
    xs, ys = [], []
    for i, (suite, _) in enumerate(TASKS):
        xs.append(i + (j - 2) * (w + gap))
        ys.append(RES["suites"][suite]["acc"][cell])
    if hatch:
        ax.bar(xs, ys, w, color="white", edgecolor=color, hatch=hatch, linewidth=0.6, label=label)
    else:
        ax.bar(xs, ys, w, color=color, edgecolor="white", linewidth=0.3, label=label)
ax.set_xticks(range(len(TASKS)), [t for _, t in TASKS])
ax.set_ylabel("Accuracy (%)")
ax.set_ylim(0, 100)
ax.yaxis.grid(True, color="#e6e6e6", linewidth=0.5)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.tick_params(length=0)
ax.legend(ncol=2, fontsize=5.6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.38), handlelength=1.4,
          columnspacing=0.8)
fig.tight_layout(pad=0.2)
out = ROOT / "paper" / "figures" / "fig_decomp.pdf"
fig.savefig(out)
fig.savefig(out.with_suffix(".png"), dpi=200)
print(out)
