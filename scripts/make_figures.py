"""Figures for the python-dpo showcase. Every number below is copied from the private
repository's run artifacts (evaluation reports, preference-run statistics and the
resolving-power diagnostic); none is estimated here."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

BLUE = "#2380DF"
ORANGE = "#E07B24"
GREY = "#9AA0A6"
INK = "#1A1A1A"
MUTED = "#666666"
GRID = "#E6E6E6"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 13,
    "axes.edgecolor": "#BBBBBB",
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def titled(fig, title, subtitle):
    fig.text(0.03, 0.965, title, fontsize=20, fontweight="bold", color=INK, va="top")
    fig.text(0.03, 0.885, subtitle, fontsize=13, color=MUTED, va="top", linespacing=1.4)


def save(fig, name):
    fig.savefig(OUT / name, dpi=130, facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


# 1. Every model experiment on the main benchmark, with its paired 95% interval.
rows = [
    # label, delta, lo, hi, kind
    ("7B DPO, first run", 0.5, 0.1, 0.9, "null"),
    ("7B DPO, pair-selection hierarchy", -0.1, -0.8, 0.7, "null"),
    ("D2: strict preference policy", 0.1, -0.6, 0.8, "null"),
    ("SFT adapter", -1.5, -3.5, 0.6, "null"),
    ("D4: 20 candidates per problem", 3.35, 1.55, 5.35, "d4"),
    ("D4 replication, seed 43", 3.31, 1.40, 5.35, "d4"),
    ("D4 seed 42, re-measured", 3.44, 1.50, 5.53, "d4"),
    ("D4 on a second benchmark (C1a)", 1.42, -1.25, 4.58, "other"),
]
fig, ax = plt.subplots(figsize=(11, 7.0))
fig.subplots_adjust(left=0.33, right=0.97, top=0.70, bottom=0.10)
titled(fig, "Four nulls, then a replicated gain",
       "pass@1 change over the base model with paired 95% intervals, on 508 held-out problems\n"
       "(last row: a second, 120-problem benchmark). Grey band: the main benchmark's\n"
       "resolution, ±2.14 pp. Dashed: D4's pre-registered bar.")
ax.axvspan(-2.14, 2.14, color="#F1F3F4", zorder=0)
ax.axvline(0, color="#BBBBBB", lw=1, zorder=1)
ax.axvline(2.5, color=ORANGE, lw=1.4, ls="--", zorder=1)
ax.text(2.55, len(rows) - 0.35, "bar +2.5", color=ORANGE, fontsize=11, va="bottom")
for i, (label, d, lo, hi, kind) in enumerate(rows):
    y = len(rows) - 1 - i
    color = {"null": GREY, "d4": BLUE, "other": "#7FB3EA"}[kind]
    ax.plot([lo, hi], [y, y], color=color, lw=3, solid_capstyle="round", zorder=2)
    ax.plot(d, y, "o", color=color, ms=9, zorder=3)
    ax.text(hi + 0.2, y, f"{d:+.2f}", va="center", fontsize=11, color=INK)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r[0] for r in rows][::-1])
ax.set_xlim(-4.2, 6.8)
ax.set_xlabel("pass@1 change vs base, percentage points")
ax.grid(axis="x", color=GRID)
ax.tick_params(axis="y", length=0)
save(fig, "experiments.png")


# 2. Why D4 worked: more problems in the band that can form a pair.
fig, ax = plt.subplots(figsize=(11, 4.6))
fig.subplots_adjust(left=0.2, right=0.97, top=0.66, bottom=0.17)
titled(fig, "A pair needs a problem the model sometimes solves",
       "The 576 training problems by outcome across all of a problem's candidates.\n"
       "Only the mixed band can give a correct-vs-incorrect pair.")
bands = [("Always pass", GREY), ("Mixed", BLUE), ("Always fail", "#C5C9CE")]
data = {"5 candidates\n(before D4)": [299, 143, 134], "20 candidates\n(D4)": [241, 229, 106]}
for y, (label, vals) in enumerate(reversed(list(data.items()))):
    left = 0
    for (band, color), v in zip(bands, vals):
        ax.barh(y, v, left=left, color=color, height=0.55)
        ax.text(left + v / 2, y, f"{band}\n{v}", ha="center", va="center", fontsize=11,
                color="white" if band == "Mixed" else INK)
        left += v
ax.set_yticks([0, 1])
ax.set_yticklabels(list(reversed(list(data))))
ax.set_xlim(0, 576)
ax.set_xlabel("problems")
ax.tick_params(axis="y", length=0)
save(fig, "problem_bands.png")


# 3. From possible pairs to training records (D4's preference run).
steps = [
    ("Same score (tie)", 85662),
    ("Problem reserved for testing", 22800),
    ("Over 6 pairs per problem", 11570),
    ("Not correct vs incorrect", 10015),
    ("Trivial surface difference", 318),
    ("Too little separation", 238),
    ("Rejected side timed out", 236),
    ("Identical code", 18),
    ("Duplicate training record", 279),
]
fig, ax = plt.subplots(figsize=(11, 6.0))
fig.subplots_adjust(left=0.3, right=0.92, top=0.76, bottom=0.11)
titled(fig, "132,183 possible pairs, 1,047 training records",
       "Why candidate pairs were set aside in D4's preference run (log scale).\n"
       "Every removal is recorded with its reason.")
ys = range(len(steps))
ax.barh(list(ys)[::-1], [s[1] for s in steps], color=GREY, height=0.6)
for y, (label, n) in zip(list(ys)[::-1], steps):
    ax.text(n * 1.12, y, f"{n:,}", va="center", fontsize=11, color=INK)
ax.barh(-1.3, 1047, color=BLUE, height=0.6)
ax.text(1047 * 1.12, -1.3, "1,047 kept", va="center", fontsize=11, color=BLUE, fontweight="bold")
ax.set_yticks(list(ys)[::-1] + [-1.3])
ax.set_yticklabels([s[0] for s in steps] + ["Training records"])
ax.set_xscale("log")
ax.set_xlim(10, 400000)
ax.set_xlabel("pairs")
ax.grid(axis="x", color=GRID)
ax.tick_params(axis="y", length=0)
save(fig, "pair_funnel.png")


# 4. Resolution is set by problem count, not samples per problem.
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.8))
fig.subplots_adjust(left=0.08, right=0.97, top=0.70, bottom=0.15, wspace=0.3)
titled(fig, "More problems sharpen the benchmark; more samples barely do",
       "Half-width of the paired 95% interval on pass@1, from resampling a real evaluation.\n"
       "Five times the samples bought 1.3x; independent noise would have given 2.2x.")
samples = [2, 3, 5, 8, 10]
hw_s = [2.608, 2.428, 2.264, 2.042, 2.008]
a1.plot(samples, hw_s, "o-", color=BLUE, lw=2.5, ms=8)
a1.set_xlabel("samples per problem (508 problems)")
a1.set_ylabel("± pp")
a1.set_ylim(0, 7)
a1.grid(color=GRID)
probs = [64, 127, 254, 508]
hw_p = [6.328, 4.409, 3.051, 2.136]
a2.plot(probs, hw_p, "o-", color=BLUE, lw=2.5, ms=8)
for x, y in zip(probs, hw_p):
    a2.text(x + 12, y + 0.25, f"±{y:.2f}", fontsize=11, color=INK)
a2.set_xlabel("problems (10 samples each)")
a2.set_ylim(0, 7)
a2.set_xlim(0, 600)
a2.grid(color=GRID)
save(fig, "resolution.png")


# 5. Base vs D4 at k = 1, 5, 10.
fig, ax = plt.subplots(figsize=(11, 4.6))
fig.subplots_adjust(left=0.08, right=0.97, top=0.70, bottom=0.14)
titled(fig, "D4's gain is largest at pass@1",
       "pass@k on python_eval_v3 (508 problems, 10 samples each, temperature 0.2).\n"
       "pass@1 rewards being right every time; pass@10 only being right once in ten.")
ks = ["pass@1", "pass@5", "pass@10"]
base = [41.87, 48.9, 51.0]
d4 = [45.22, 51.1, 53.2]
x = range(len(ks))
ax.bar([i - 0.18 for i in x], base, width=0.34, color=GREY, label="Base Qwen2.5-Coder-7B-Instruct")
ax.bar([i + 0.18 for i in x], d4, width=0.34, color=BLUE, label="D4 (DPO + LoRA)")
for i, (b, d) in enumerate(zip(base, d4)):
    ax.text(i - 0.18, b + 0.8, f"{b:.1f}%", ha="center", fontsize=11)
    ax.text(i + 0.18, d + 0.8, f"{d:.1f}%", ha="center", fontsize=11, color=BLUE)
ax.set_xticks(list(x))
ax.set_xticklabels(ks)
ax.set_ylim(0, 62)
ax.set_ylabel("% of problems")
ax.legend(frameon=False, loc="upper left", fontsize=11)
ax.grid(axis="y", color=GRID)
save(fig, "pass_at_k.png")