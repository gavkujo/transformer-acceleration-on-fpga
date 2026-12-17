"""Generate the paper's plots from the synthesis / simulation tables in the repo.

Every number here is copied from a results table in transformer_experiment/ or
basic_charlm/ (source noted next to each dataset). Nothing is re-measured.

    python3 paper/figures/make_plots.py
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__))

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "axes.linewidth": 0.6,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "axes.axisbelow": True,
    "legend.frameon": False,
    "pdf.fonttype": 42,
})

COL_W = 3.45  # one IEEE-style column, inches


def save(fig, name):
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight")
    plt.close(fig)


def label_bars(ax, bars, fmt, horizontal=False, pad=3):
    for b in bars:
        v = b.get_width() if horizontal else b.get_height()
        if horizontal:
            ax.annotate(fmt(v), (v, b.get_y() + b.get_height() / 2),
                        xytext=(pad, 0), textcoords="offset points",
                        va="center", ha="left", color=INK, fontsize=7)
        else:
            ax.annotate(fmt(v), (b.get_x() + b.get_width() / 2, v),
                        xytext=(0, pad), textcoords="offset points",
                        ha="center", va="bottom", color=INK, fontsize=7)


# ---------------------------------------------------------------------------
# Fig. matmul efficiency: cycles per output element
# src: milestone2_matmul/RESULTS_LOG.md "Efficiency Metrics"
# ---------------------------------------------------------------------------
def matmul_cpe():
    names = ["16x16\nbaseline", "32x32\npipelined", "64x64\ntiled", "128x128\ntiled"]
    cpe = [16.1, 3.06, 4.12, 5.25]
    fig, ax = plt.subplots(figsize=(COL_W, 1.9))
    colors = [INK2, BLUE, BLUE, BLUE]
    bars = ax.bar(names, cpe, width=0.55, color=colors, edgecolor="white", linewidth=1)
    label_bars(ax, bars, lambda v: f"{v:.2f}")
    ax.set_ylabel("Cycles / output element")
    ax.set_ylim(0, 19)
    ax.grid(axis="x", visible=False)
    save(fig, "matmul_cpe.pdf")


# ---------------------------------------------------------------------------
# Fig. matmul stage latencies (stages overlap, so shown side by side, not stacked)
# src: RESULTS_LOG.md "Detailed Stage Breakdown" (32x32) and (64x64, totals over calls)
# ---------------------------------------------------------------------------
def matmul_stages():
    stages = ["Load A", "Load B", "Zero C", "Compute", "Store C"]
    p32 = [1027, 1026, 1026, 37, 1026]
    t64 = [8288, 8280, 4104, 304, 4132]
    fig, ax = plt.subplots(figsize=(COL_W, 2.0))
    y = range(len(stages))
    h = 0.36
    b1 = ax.barh([i - h / 2 for i in y], p32, height=h, color=BLUE, label="Pipelined 32x32",
                 edgecolor="white", linewidth=1)
    b2 = ax.barh([i + h / 2 for i in y], t64, height=h, color=ORANGE, label="Tiled 64x64",
                 edgecolor="white", linewidth=1)
    label_bars(ax, b1, lambda v: f"{int(v):,}", horizontal=True, pad=2)
    label_bars(ax, b2, lambda v: f"{int(v):,}", horizontal=True, pad=2)
    ax.set_yticks(list(y))
    ax.set_yticklabels(stages)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(20, 60000)
    ax.set_xlabel("Cycles (log scale)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=7)
    save(fig, "matmul_stages.pdf")


# ---------------------------------------------------------------------------
# Fig. attention stage breakdown (sequential stages -> stacked is valid)
# src: milestone4_attention/RESULTS.md, OPTIMIZATION_RESULTS.md,
#      SEQUENCE_MULTIHEAD_RESULTS.md
# ---------------------------------------------------------------------------
def attention_stages():
    rows = ["16x32\nTaylor-2 softmax", "16x32\nreciprocal LUT", "32x32\nreciprocal LUT"]
    scores = [8207, 8207, 32783]
    softmax = [1793, 1073, 3681]
    apply_ = [8211, 8211, 32787]
    fig, ax = plt.subplots(figsize=(COL_W, 2.0))
    y = list(range(len(rows)))
    kw = dict(height=0.5, edgecolor="white", linewidth=1)
    ax.barh(y, scores, color=BLUE, label=r"$QK^\top$ scores", **kw)
    left = scores
    ax.barh(y, softmax, left=left, color=ORANGE, label="Softmax", **kw)
    left = [a + b for a, b in zip(scores, softmax)]
    ax.barh(y, apply_, left=left, color=AQUA, label=r"Attn $\times V$", **kw)
    for i, (s, sm) in enumerate(zip(scores, softmax)):
        ax.annotate(f"{sm:,}", (s + sm / 2, i), xytext=(0, 9), textcoords="offset points",
                    ha="center", va="bottom", fontsize=6.5, color=INK)
    totals = [18216, 17496, 69256]  # reported end-to-end latencies
    for i, t in enumerate(totals):
        ax.annotate(f"{t:,}", (t, i), xytext=(3, 0), textcoords="offset points",
                    va="center", fontsize=7, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(rows)
    ax.invert_yaxis()
    ax.set_xlim(0, 82000)
    ax.set_xlabel("Cycles")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.38), ncol=3, fontsize=7)
    save(fig, "attention_stages.pdf")


# ---------------------------------------------------------------------------
# Fig. multi-head numerical debugging
# src: SEQUENCE_MULTIHEAD_RESULTS.md "Debugging Journey"
# ---------------------------------------------------------------------------
def softmax_debug():
    steps = ["Initial\nmulti-head", "Widened\nfixed-point", "Range-reduction\nexp"]
    err = [8334, 405, 0.26]
    mism = [996, 15, 0]
    fig, ax = plt.subplots(figsize=(COL_W, 1.85))
    bars = ax.bar(steps, err, width=0.5, color=[INK2, ORANGE, BLUE], edgecolor="white", linewidth=1)
    for b, e, m in zip(bars, err, mism):
        ax.annotate(f"{e:g}%\n{m}/1024 wrong", (b.get_x() + b.get_width() / 2, e),
                    xytext=(0, 2), textcoords="offset points", ha="center", va="bottom",
                    fontsize=6.5, color=INK)
    ax.set_yscale("log")
    ax.set_ylim(0.05, 3e5)
    ax.set_ylabel("Max relative error (%)")
    ax.grid(axis="x", visible=False)
    save(fig, "softmax_debug.pdf")


# ---------------------------------------------------------------------------
# Fig. cycles per generated token at t = 31
# src: M4 recomputes the full 32-token context (83,883 cyc, SEQUENCE_MULTIHEAD_RESULTS),
#      M6 4,736 (milestone6 README), M7 1,444 (milestone7 README; window full for t>=7)
# ---------------------------------------------------------------------------
def per_token():
    names = ["Batch\n(recompute)", "KV cache\nINT8", "Windowed KV cache\nINT4, W=8"]
    vals = [83883, 4736, 1444]
    fig, ax = plt.subplots(figsize=(COL_W, 1.8))
    bars = ax.bar(names, vals, width=0.5, color=[INK2, BLUE, AQUA], edgecolor="white", linewidth=1)
    label_bars(ax, bars, lambda v: f"{int(v):,}")
    ax.set_yscale("log")
    ax.set_ylim(500, 4e5)
    ax.set_ylabel("Cycles per token (t = 31)")
    ax.grid(axis="x", visible=False)
    save(fig, "per_token.pdf")


# ---------------------------------------------------------------------------
# Fig. per-token multiply-accumulates in basic_charlm
# src: basic_charlm/README.md "Why offload matmuls" (QKV, WO, FFN, attention);
#      lm_head = 1024 x 256 from the model dimensions table.
#      attention = 64-token window x 256 dims x 2 (QK scores + weighted V sum) = 32,768.
# ---------------------------------------------------------------------------
def mac_breakdown():
    ops = ["FFN (W1, W2)", "LM head", "QKV projections", "Output proj. (WO)", "Attention (64-token window)"]
    macs = [262144, 262144, 196608, 65536, 32768]
    where = ["PL", "PS", "PL", "PL", "PL"]
    total = sum(macs)
    fig, ax = plt.subplots(figsize=(COL_W, 1.8))
    colors = [BLUE if w == "PL" else INK2 for w in where]
    bars = ax.barh(ops, [m / 1000 for m in macs], height=0.55, color=colors,
                   edgecolor="white", linewidth=1)
    for b, m in zip(bars, macs):
        ax.annotate(f"{m:,} ({100*m/total:.1f}%)", (m / 1000, b.get_y() + b.get_height() / 2),
                    xytext=(3, 0), textcoords="offset points", va="center", fontsize=7, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 400)
    ax.set_xlabel("Multiply-accumulates per token (thousands)")
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="Programmable logic"),
                       Patch(color=INK2, label="ARM (PS)")],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=7)
    save(fig, "mac_breakdown.pdf")


if __name__ == "__main__":
    matmul_cpe()
    matmul_stages()
    attention_stages()
    softmax_debug()
    per_token()
    mac_breakdown()
    print("wrote plots to", OUT)
