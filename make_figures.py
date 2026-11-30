"""Paper figures built directly from saved run outputs (code/data/runs).

Run from the Thesis folder with the code environment:
    code/.venv/bin/python paper/make_figures.py

Writes paper/figures/e1-controls.png and paper/figures/shared-direction.png and
prints the numbers quoted in outline.tex, so the text can be checked against them.
Other figures in paper/figures/ are saved notebook outputs (see outline.tex captions).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "code" / "data" / "runs"
OUT = ROOT / "paper" / "figures"

TRAINED, SHUFFLED, RANDOM = "#17766f", "#b0552a", "#5b6b7f"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})


def pr_profile(run, variant="raw"):
    """Full-sample (b = 0) participation ratio at blocks 0-32 from the document bootstrap file."""
    vals = {}
    with open(RUNS / run / "bootstrap_spread.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if (r.get("b") == 0 and r.get("variant") == variant
                    and r.get("measure") == "participation_ratio" and r["site"].startswith("layer_")):
                vals[int(r["site"][-2:])] = r["value"]
    return np.array([vals[b] for b in range(33)])


def competitor(run, variant):
    return np.load(RUNS / run / "competitor" / f"{variant}.npz")


def e1_controls():
    corpora = [
        ("WikiText-20 (Cheng et al.'s setting)", "llama3-8b_normal", "llama3-8b_shuffled",
         ["llama3-8b-rand0_normal", "llama3-8b-rand1_normal", "llama3-8b-rand2_normal"]),
        ("FineWeb, 256 tokens", "llama3-8b_fw256_normal", "llama3-8b_fw256_shuffled",
         ["llama3-8b-rand0_fw256_normal", "llama3-8b-rand1_fw256_normal", "llama3-8b-rand2_fw256_normal"]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.4), sharey=True)
    blocks = np.arange(33)
    print("E1: participation ratio (raw, full sample), peak over blocks 2-32 and peak / block 32")
    for ax, (title, normal, shuffled, randoms) in zip(axes, corpora):
        for k, r in enumerate(randoms):
            p = pr_profile(r)
            ax.plot(blocks, p, color=RANDOM, lw=1, label="random init (3 seeds)" if k == 0 else None)
            print(f"  {r:32s} peak {2 + p[2:].argmax():2d}  ratio {p[2:].max() / p[32]:6.2f}")
        for r, c, lab in [(normal, TRAINED, "trained, normal text"), (shuffled, SHUFFLED, "trained, shuffled text")]:
            p = pr_profile(r)
            ax.plot(blocks, p, color=c, lw=1.5, label=lab)
            print(f"  {r:32s} peak {2 + p[2:].argmax():2d}  ratio {p[2:].max() / p[32]:6.2f}")
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("block (0 = token embedding)")
    axes[0].set_ylabel("participation ratio")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=3, loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(OUT / "e1-controls.png", dpi=200)


def shared_direction():
    runs = {
        "random init": ["llama3-8b-rand0_fw256_normal", "llama3-8b-rand1_fw256_normal", "llama3-8b-rand2_fw256_normal"],
        "trained,\nnormal": ["llama3-8b_fw256_normal"],
        "trained,\nshuffled": ["llama3-8b_fw256_shuffled"],
    }
    colors = [RANDOM, TRAINED, SHUFFLED]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.75, 2.3), gridspec_kw={"width_ratios": [1, 1.6]})

    # (a) mean cosine distance between final states (block 32), raw vs centred; seeds weighted equally
    print("Shared direction: mean cosine distance between final states (block 32)")
    x = np.arange(len(runs))
    for j, variant in enumerate(["raw", "centred"]):
        means = [np.mean([competitor(r, variant)["other_cos"][-1].mean() for r in rs]) for rs in runs.values()]
        for i, m in enumerate(means):
            a.bar(x[i] + (j - 0.5) * 0.38, m, 0.36, color=colors[i], alpha=1.0 if j == 0 else 0.4)
            a.text(x[i] + (j - 0.5) * 0.38, m + 0.02, f"{m:.2f}", ha="center", fontsize=6.5)
        print(f"  {variant:8s}", "  ".join(f"{k.replace(chr(10), ' ')} {m:.3f}" for k, m in zip(runs, means)))
    a.set_xticks(x, list(runs))
    a.set_ylim(0, 1.15)
    a.set_ylabel("cosine distance")
    a.set_title("(a) final states, raw | centred")

    # (b) mean number of competitors (other endpoints closer than the own endpoint), raw vs centred
    print("Shared direction: mean cosine competitor count (bank of 1,023 alternatives)")
    blocks = np.arange(1, 33)
    for run, c, lab in [("llama3-8b_fw256_normal", TRAINED, "trained, normal"),
                        ("llama3-8b_fw256_shuffled", SHUFFLED, "trained, shuffled")]:
        for variant, ls in [("raw", "-"), ("centred", "--")]:
            count = 1023 * competitor(run, variant)["A_cos"].mean(axis=1)
            b.plot(blocks, np.maximum(count, 1e-2), color=c, ls=ls, lw=1.5, label=f"{lab}, {variant}")
            print(f"  {lab:18s} {variant:8s} blocks 1,16,18,19,20,24: "
                  + ", ".join(f"{count[k - 1]:.2f}" for k in (1, 16, 18, 19, 20, 24)))
    rnd = max(1023 * competitor(r, "raw")["A_cos"].max() for r in runs["random init"])
    print(f"  random init: max competitor fraction x 1023 over all blocks and contexts = {rnd:.3f}")
    b.set_yscale("log")
    b.set_ylim(0.05, 400)
    b.set_xlabel("block")
    b.set_ylabel("competitors per context")
    b.set_title("(b) competitor count (random init: 0)")
    b.legend(frameon=False, fontsize=6.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "shared-direction.png", dpi=200)


if __name__ == "__main__":
    e1_controls()
    shared_direction()
