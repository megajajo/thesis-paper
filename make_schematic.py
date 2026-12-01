"""Schematic of the input-versus-prediction pair measurement (Figure 1 groups).

Run from the Thesis folder with the code environment:
    code/.venv/bin/python paper/make_schematic.py

Writes paper/figures/pair-groups-schematic.png and .pdf. Example prompts are illustrative.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = Path(__file__).resolve().parent / "figures"
SAME_IN, DIFF_IN = "#167473", "#ad5429"
INK, GREY, PALE = "#222222", "#8a8f98", "#eef0f2"
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})


def box(ax, x, y, w, h, text="", fc="white", ec=INK, ls="-", lw=0.8, size=8, color=INK, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                fc=fc, ec=ec, ls=ls, lw=lw))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", size=size, color=color, weight=weight)


def arrow(ax, a, b, color=INK, style="-|>", lw=0.8, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=7, color=color, lw=lw, ls=ls,
                                 shrinkA=0, shrinkB=0))


def prompt_column(ax, x, context, token, pred, name, color, ell_y):
    """One prompt: context, boxed last token, block stack above it, top-1 prediction on top."""
    w = 1.1
    ax.text(x - 0.08, 0.55, context, ha="right", va="center", size=7.5, color=GREY)
    box(ax, x, 0.3, w, 0.5, token, fc=color, ec=color, color="white", weight="bold")
    ax.text(x + w / 2, 0.05, f"last input token $t_{name}$", ha="center", va="center", size=6.5, color=color)
    levels = [("block 0", 1.15), ("", 1.75), ("block $\\ell$", ell_y), ("", 3.25), ("block 32", 3.85)]
    for label, y in levels:
        if label:
            hl = "\\ell" in label
            box(ax, x, y, w, 0.42, label, fc=PALE if not hl else "white", ec=color if hl else GREY,
                lw=1.4 if hl else 0.6, size=7, color=INK)
        else:
            ax.text(x + w / 2, y + 0.2, "⋮", ha="center", va="center", size=9, color=GREY)
    arrow(ax, (x + w / 2, 0.8), (x + w / 2, 1.15), color=GREY)
    arrow(ax, (x + w / 2, 4.27), (x + w / 2, 4.62), color=GREY)
    box(ax, x, 4.62, w, 0.5, pred, fc="white", ec=INK, lw=1.0, weight="bold")
    ax.text(x + w / 2, 5.3, f"top-1 prediction $y_{name}$", ha="center", va="center", size=6.5, color=INK)


def panel_a(ax):
    ax.text(0.0, 6.35, "(a) One pair, one block", size=9, weight="bold", va="center")
    ell_y = 2.4
    prompt_column(ax, 2.05, "…she walked into", "the", "room", "i", SAME_IN, ell_y)
    prompt_column(ax, 5.15, "…we booked a", "hotel", "room", "j", DIFF_IN, ell_y)
    y = ell_y + 0.21
    arrow(ax, (3.2, y), (5.1, y), style="<|-|>", color=INK, lw=0.9)
    ax.text(4.15, y + 0.42, r"$d_\ell(i,j) = 1-\cos(h_i^{(\ell)}, h_j^{(\ell)})$", ha="center", size=7.5)
    ax.text(4.15, y - 0.36, "last-position residual states,\nboth from the same block",
            ha="center", va="top", size=6.3, color=GREY, linespacing=1.15)
    ax.text(4.15, 5.75, r"group the pair by:  $t_i = t_j$ ?    $y_i = y_j$ ?", ha="center", size=7.5)
    ax.text(4.15, 1.0, "repeat for blocks 0–32", ha="center", size=6.3, color=GREY, style="italic")


def cell(ax, x, y, w, h, color, ls, title, other_ctx, other_tok, other_pred, note):
    ax.add_patch(Rectangle((x, y), w, h, fc="white", ec=color, lw=1.6, ls=ls))
    ax.text(x + 0.15, y + h - 0.28, title, size=6.5, weight="bold", color=color, va="center")
    rows = [("…she walked into", "the", SAME_IN, "room"), (other_ctx, other_tok, color, other_pred)]
    for k, (ctx, tok, c, pred) in enumerate(rows):
        yy = y + h - 0.85 - 0.55 * k
        ax.text(x + 1.75, yy, ctx, ha="right", va="center", size=6.6, color=GREY)
        box(ax, x + 1.8, yy - 0.19, 0.72, 0.38, tok, fc=c, ec=c, color="white", size=6.8, weight="bold")
        arrow(ax, (x + 2.6, yy), (x + 2.95, yy), color=GREY)
        box(ax, x + 3.0, yy - 0.19, 0.72, 0.38, pred, ec=INK, size=6.8, weight="bold")
    ax.text(x + 0.15, y + 0.25, note, size=6.1, color=GREY, va="center", style="italic")


def panel_b(ax):
    x0, y0, w, h = 9.25, 0.35, 4.3, 2.3
    ax.text(7.95, 6.35, "(b) Four pair groups", size=9, weight="bold", va="center")
    ax.text(x0 + w / 2, 5.55, "same prediction\n$y_i = y_j$", ha="center", va="center", size=7.2)
    ax.text(x0 + w * 1.5 + 0.1, 5.55, "different prediction\n$y_i \\neq y_j$", ha="center", va="center", size=7.2)
    ax.text(8.7, y0 + h * 1.5 + 0.1, "same input\n$t_i = t_j$", ha="center", va="center", size=7.2,
            color=SAME_IN, rotation=90)
    ax.text(8.7, y0 + h / 2, "different input\n$t_i \\neq t_j$", ha="center", va="center", size=7.2,
            color=DIFF_IN, rotation=90)
    top, bot, left, right = y0 + h + 0.1, y0, x0, x0 + w + 0.1
    cell(ax, left, top, w, h, SAME_IN, "-", "Same input, same prediction",
         "…came out of", "the", "room", "identical at block 0")
    cell(ax, right, top, w, h, SAME_IN, "--", "Same input, different predictions",
         "…in the middle of", "the", "night", "identical at block 0")
    cell(ax, left, bot, w, h, DIFF_IN, "-", "Different inputs, same prediction",
         "…we booked a", "hotel", "room", "already apart at block 0")
    cell(ax, right, bot, w, h, DIFF_IN, "--", "Different inputs, different predictions",
         "…I would like to", "thank", "you", "already apart at block 0")


def main():
    fig = plt.figure(figsize=(9.1, 3.35))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-0.1, 18.25)
    ax.set_ylim(-0.1, 6.65)
    ax.axis("off")
    panel_a(ax)
    ax.plot([7.7, 7.7], [0.2, 6.4], color=PALE, lw=1.2)
    panel_b(ax)
    fig.savefig(OUT / "pair-groups-schematic.png", dpi=250)
    fig.savefig(OUT / "pair-groups-schematic.pdf")


if __name__ == "__main__":
    main()
