"""Paper Figure 3: 2-panel length stability (dev 8K..128K) and retrieval recall vs accuracy (test n=100).

Reads ``paper/length_recall.json`` (written by ``scripts/paper/paper1b_diagnostics.py``) and writes
``paper/figures/fig_length_recall.pdf`` (and ``.png``).

    python -m scripts.paper.fig_length_recall
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = json.loads((ROOT / "paper" / "length_recall.json").read_text(encoding="utf-8"))

plt.rcParams.update({
    "font.size": 7,
    "font.family": "serif",
    "axes.edgecolor": "#666666",
    "axes.linewidth": 0.6,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 1.66), gridspec_kw={"width_ratios": [1.05, 1.15]})

# Panel (a): Dev BABILong accuracy across context lengths 8K..128K
lengths = DATA["lengths"]
x_len = list(range(len(lengths)))
SERIES = [
    ("D_on", "Dentate (mod. on)", "#257de0", "-", "o", 1.5),
    ("F_on", "Binary flag", "#8c564b", "-.", "s", 1.1),
    ("D_off", "Dentate (mod. off)", "#257de0", "--", "^", 1.0),
    ("R_on", "Render-matched", "#f47230", "-", "D", 1.1),
    ("H", "Hybrid", "#9a9a9a", ":", "v", 1.1),
]
for key, label, color, ls, marker, lw in SERIES:
    ys = [DATA["length_dev"][key][L]["acc_pct"] for L in lengths]
    ax1.plot(x_len, ys, label=label, color=color, linestyle=ls, marker=marker, markersize=3.2, linewidth=lw)

ax1.set_xticks(x_len, [L.upper() for L in lengths])
ax1.set_xlabel("Context length (tokens)")
ax1.set_ylabel("Accuracy (%)")
ax1.set_ylim(0, 105)
ax1.set_yticks([0, 25, 50, 75, 100])
ax1.set_title("(a) Dev BABILong accuracy vs. length", fontsize=7.5, pad=17)
ax1.yaxis.grid(True, color="#e6e6e6", linewidth=0.5)
ax1.set_axisbelow(True)
for s in ("top", "right"):
    ax1.spines[s].set_visible(False)
ax1.tick_params(length=2, width=0.5)
ax1.legend(
    ncol=3,
    fontsize=5.0,
    frameon=False,
    loc="lower center",
    bbox_to_anchor=(0.5, 1.00),
    handlelength=1.35,
    columnspacing=0.55,
    handletextpad=0.35,
    borderpad=0.02,
)

# Panel (b): Test BABILong (n=100) gold recall vs exact-match accuracy
ARMS = [
    ("hybrid_rag", "Hybrid"),
    ("esr_render_matched", "Render-\nmatched"),
    ("binary_flag", "Binary\nflag"),
    ("oracle_evidence", "Oracle"),
    ("dentate", "Dentate"),
]
METRICS = [
    ("any_gold_pct", "Any gold retrieved", "#c7d9ec"),
    ("all_gold_pct", "All gold retrieved", "#7aaee3"),
    ("acc_pct", "Accuracy (official metric)", "#257de0"),
]
w = 0.24
for j, (mkey, mlabel, color) in enumerate(METRICS):
    xs = [i + (j - 1) * (w + 0.02) for i in range(len(ARMS))]
    ys = [DATA["recall_vs_acc_test"][akey][mkey] for akey, _ in ARMS]
    bars = ax2.bar(xs, ys, w, color=color, edgecolor="white", linewidth=0.3, label=mlabel)
    if mkey == "acc_pct":
        for bar, y in zip(bars, ys):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                y + 1.8,
                f"{y:.0f}",
                ha="center",
                va="bottom",
                fontsize=5.6,
                fontweight="bold",
                color="#1c4e8a",
            )

ax2.set_xticks(range(len(ARMS)), [lbl for _, lbl in ARMS], fontsize=6.2)
ax2.set_ylabel("Percent (%)")
ax2.set_ylim(0, 108)
ax2.set_yticks([0, 25, 50, 75, 100])
ax2.set_title("(b) Test BABILong: retrieval recall vs. accuracy", fontsize=7.5, pad=17)
ax2.yaxis.grid(True, color="#e6e6e6", linewidth=0.5)
ax2.set_axisbelow(True)
for s in ("top", "right"):
    ax2.spines[s].set_visible(False)
ax2.tick_params(length=0)
ax2.legend(
    ncol=3,
    fontsize=5.2,
    frameon=False,
    loc="lower center",
    bbox_to_anchor=(0.5, 1.02),
    handlelength=1.1,
    columnspacing=0.65,
    handletextpad=0.35,
    borderpad=0.02,
)

fig.tight_layout(pad=0.18, w_pad=0.85)
out = ROOT / "paper" / "figures" / "fig_length_recall.pdf"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out)
fig.savefig(out.with_suffix(".png"), dpi=220)
print(out)
