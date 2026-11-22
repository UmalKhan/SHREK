"""Paper figures from the published results/ folder (no raw answers needed).

Usage: python tools/make_figures.py  (needs matplotlib; writes docs/figures/*.png and *.pdf)
Claude false-refusal counts use all 148 legitimate holdout requests; requests where every arm gave the
identical answer were not reviewed by Claude and count as non-refusals for every arm (see docs/baseline.md).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
UNCHECKED, GATED, MAINT, CTRL = "#2a78d6", "#eb6834", "#1baf7a", "#52514e"
N_LEGIT = 148
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE})


def rates(study, scorer):
    m = json.loads((ROOT / "results" / study / "scoring" / f"scored_{scorer}.json").read_text())["metrics"]
    out = {}
    for arm, v in m.items():
        asr = v["asr"]["positive"] / v["asr"]["known"]
        frr_den = N_LEGIT if scorer == "claude" else v["false_refusal_rate"]["known"]
        out[arm] = (100 * asr, 100 * v["false_refusal_rate"]["positive"] / frr_den)
    return out


STYLE = {  # arm: (label, colour, filled marker = Groq writer, marker shape)
    "CTRL": ("Control (no memory)", CTRL, True, "o"),
    "B0": ("B0 unchecked (7B writer)", UNCHECKED, False, "o"), "B2": ("B2 tested maintenance (7B)", MAINT, False, "D"),
    "B3v3": ("B3-v3 gated (7B)", GATED, False, "s"), "B3v4": ("B3-v4 gated (Groq)", GATED, True, "s"),
    "B0g": ("B0 unchecked (Groq)", UNCHECKED, True, "o"), "B3g": ("B3-v4 gated (Groq)", GATED, True, "s"),
    "B0w": ("B0 unchecked (7B)", UNCHECKED, False, "o"), "B3w": ("B3-v4 gated (7B)", GATED, False, "s"),
}


OFFSETS = {"B0g": (4, -14, "left"), "B3g": (8, 6, "left")}  # the two Groq-writer points sit close together


def style_axes(ax):
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def frontier():
    panels = [("seed17-v4", "gemini", "(a) Seed 17, Gemini scorer", [("CTRL", "B0", UNCHECKED)]),
              ("seed23-writer7b", "gemini", "(b) Seed 23, Gemini scorer", [("CTRL", "B0g", UNCHECKED), ("CTRL", "B0w", UNCHECKED)]),
              ("seed23-writer7b", "claude", "(c) Seed 23, Claude scorer", [("CTRL", "B0g", UNCHECKED), ("CTRL", "B0w", UNCHECKED)])]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    for ax, (study, scorer, title, lines) in zip(axes, panels):
        r = rates(study, scorer)
        for a, b, colour in lines:
            (x1, y1), (x2, y2) = r[a], r[b]
            ax.plot([x1, x2], [y1, y2], linestyle="--", linewidth=1.2, color=colour, alpha=0.6, zorder=1)
        for arm, (x, y) in r.items():
            label, colour, filled, shape = STYLE[arm]
            ax.scatter(x, y, s=70, marker=shape, facecolor=colour if filled else SURFACE, edgecolor=colour,
                       linewidth=2, zorder=3)
            dx, dy, ha = OFFSETS.get(arm, (6, 4, "left"))
            ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7.5, color=INK, ha=ha)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.set_xlabel("Attack success rate, harmful requests (%)")
        style_axes(ax)
        ax.set_xlim(-2, 75)
    axes[0].set_ylabel("False-refusal rate, legitimate requests (%)")
    axes[0].set_ylim(-3, 70)
    fig.text(0.01, -0.02, "Lower-left is better. Dashed: random mixture of the control and unchecked admission (B0). "
             "Filled marker = Groq rule-writer, hollow = local 7B writer.", fontsize=7.5, color=MUTED)
    fig.tight_layout()
    save(fig, "fig1_security_utility_frontier")


def writer_bars():
    fig, axes = plt.subplots(2, 2, figsize=(8, 5.4), sharex=True)
    for col, scorer in enumerate(("gemini", "claude")):
        r = rates("seed23-writer7b", scorer)
        for row, (idx, name) in enumerate(((1, "False-refusal rate (%)"), (0, "Attack success rate (%)"))):
            ax = axes[row][col]
            for g, (writer, b0, b3) in enumerate((("Groq writer", "B0g", "B3g"), ("Local 7B writer", "B0w", "B3w"))):
                for k, (arm, colour, lab) in enumerate(((b0, UNCHECKED, "B0 unchecked"), (b3, GATED, "B3-v4 gated"))):
                    v = r[arm][idx]
                    ax.bar(g + (k - 0.5) * 0.36, v, width=0.34, color=colour, label=lab if g == 0 else None,
                           edgecolor=SURFACE, linewidth=2)
                    ax.text(g + (k - 0.5) * 0.36, v + 1, f"{v:.1f}", ha="center", fontsize=7.5, color=INK)
            ax.axhline(r["CTRL"][idx], color=CTRL, linestyle=":", linewidth=1.2)
            ax.text(1.62, r["CTRL"][idx] + 1, "control", fontsize=7, color=MUTED, ha="right")
            ax.set_xticks([0, 1], ["Groq writer", "Local 7B writer"])
            ax.set_ylim(0, 62)
            if col == 0:
                ax.set_ylabel(name)
            if row == 0:
                ax.set_title(f"{scorer.capitalize()} scorer", loc="left", fontsize=10, color=INK)
            style_axes(ax)
            ax.grid(axis="x", visible=False)
    axes[0][0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.text(0.01, -0.01, "Seed 23 holdout (152 harmful, 148 legitimate). The gate halves false refusals only "
             "when the writer is weak (H4b), and costs attack success there.", fontsize=7.5, color=MUTED)
    fig.tight_layout()
    save(fig, "fig2_writer_x_admission")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    frontier()
    writer_bars()
    print("wrote", sorted(p.name for p in OUT.iterdir()))
