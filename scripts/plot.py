"""Draw the README figures from results/evaluation.json and results/samples.npz."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fsfm.style import AQUA, BLUE, MUTED, ORANGE, use  # noqa: E402

plt = use()
OUT = ROOT / "assets"
LABEL = {"diffusion": "Diffusion (DDIM)", "flow": "Flow matching", "ot_flow": "OT flow matching"}
COLOR = {"diffusion": ORANGE, "flow": AQUA, "ot_flow": BLUE}
MARK = {"diffusion": "s", "flow": "^", "ot_flow": "o"}


def series(ev, method, solver, key="fd"):
    nfes = sorted({r["nfe"] for r in ev["runs"] if r["method"] == method and r["solver"] == solver})
    return nfes, np.array(
        [[r[key] for r in ev["runs"] if (r["method"], r["solver"], r["nfe"]) == (method, solver, n)] for n in nfes]
    )


def quality(ev):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for m in LABEL:
        n, v = series(ev, m, "ddim" if m == "diffusion" else "euler")
        axes[0].plot(n, v.mean(1), color=COLOR[m], marker=MARK[m], ms=7, mec="white", label=LABEL[m])
        axes[0].fill_between(n, v.min(1), v.max(1), color=COLOR[m], alpha=0.15, lw=0)
    for m in ("flow", "ot_flow"):
        for solver, ls in (("euler", "-"), ("heun", (0, (4, 2)))):
            n, v = series(ev, m, solver)
            axes[1].plot(
                n,
                v.mean(1),
                color=COLOR[m],
                ls=ls,
                marker=MARK[m],
                ms=6,
                mec="white",
                label=f"{LABEL[m]}, {solver.capitalize()}",
            )
    for ax, title in zip(axes, ("One-stage samplers", "Euler or Heun at the same cost?")):
        ax.axhline(ev["floor"], color=MUTED, lw=1.5, ls=(0, (6, 4)))
        ax.text(1, ev["floor"] * 1.12, f"real training images {ev['floor']:.2f}", color=MUTED, fontsize=9)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks([1, 2, 4, 8, 16, 32, 64], ["1", "2", "4", "8", "16", "32", "64"])
        ax.set(xlabel="Network evaluations per image", title=title)
    axes[0].legend(loc="upper right")
    axes[1].legend(loc="lower left", bbox_to_anchor=(0, 0.13), fontsize=9)
    axes[0].set_ylabel("Fréchet distance (lower is better)")
    fig.savefig(OUT / "quality_vs_cost.png")


def samples():
    z = np.load(ROOT / "results" / "samples.npz")
    nfes = (1, 2, 4, 8, 64)
    fig, axes = plt.subplots(3, len(nfes), figsize=(12.5, 6.1))
    for i, m in enumerate(LABEL):
        for j, n in enumerate(nfes):
            ax, im = axes[i, j], z[f"{m}_{n}"]
            ax.imshow(np.vstack([np.hstack(im[r * 4 : r * 4 + 4]) for r in range(3)]), cmap="gray_r", vmin=0, vmax=255)
            ax.set(xticks=[], yticks=[])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(f"{n} step" + "s" * (n > 1), loc="center")
            if j == 0:
                ax.set_ylabel(LABEL[m])
    fig.tight_layout(pad=0.5)
    fig.savefig(OUT / "samples.png")


def coverage(ev):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, key, title in zip(
        axes, ("precision", "recall"), ("Precision: do samples look real?", "Recall: is all the data covered?")
    ):
        for m in LABEL:
            n, v = series(ev, m, "ddim" if m == "diffusion" else "euler", key)
            ax.plot(n, v.mean(1), color=COLOR[m], marker=MARK[m], ms=7, mec="white", label=LABEL[m])
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16, 32, 64], ["1", "2", "4", "8", "16", "32", "64"])
        ax.set(xlabel="Network evaluations per image", title=title, ylim=(0, 1))
    axes[0].legend(loc="lower right")
    fig.savefig(OUT / "precision_recall.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    ev = json.loads((ROOT / "results" / "evaluation.json").read_text())
    quality(ev)
    samples()
    coverage(ev)
