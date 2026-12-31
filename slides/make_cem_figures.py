"""Pictures of the uncertainty slides, from the committed predictions (MERT, beta = 0, 5-seed ensemble, artist folds).

    python slides/make_cem_figures.py          (from the repo root; needs data/interim/labels_fixed.csv)

Writes slides/cem_*.png and slides/cem_examples.md (the numbers used in content.yaml).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("slides")
INK, BLUE, BAND, PAPER = "#111111", "#0b4f93", "#b9d0e8", "#f9f9f5"
Y = pd.read_csv("data/interim/labels_fixed.csv").set_index("song_id")
RUNS = [pd.read_csv(f"results/predictions/mert_hetero_b0__artist__seed{s}.csv").set_index("song_id").sort_index() for s in range(5)]
plt.rcParams.update({"font.family": ["Segoe UI", "Arial", "DejaVu Sans"], "font.size": 17})


def ensemble(d):
    mu, sd = (np.array([r[f"{k}_{d}"] for r in RUNS]) for k in ("mu", "sigma"))
    return pd.DataFrame({"mu": mu.mean(0), "sd": np.sqrt((sd**2).mean(0) + mu.var(0)), "y": Y.loc[RUNS[0].index, f"mu_{d}"]}, index=RUNS[0].index)


def canvas(ends):
    fig, ax = plt.subplots(figsize=(10.0, 5.9), facecolor=PAPER)
    ax.set_position([0.04, 0.12, 0.92, 0.84])
    ax.set(xlim=(-1, 1), ylim=(0, 1), yticks=[], xticks=[], facecolor=PAPER)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.text(-1, -0.03, "−1  " + ends[0], va="top"), ax.text(1, -0.03, ends[1] + "  +1", va="top", ha="right")
    return fig, ax


def save(fig, name):
    fig.savefig(OUT / f"cem_{name}.png", dpi=150, facecolor=PAPER)
    plt.close(fig)


def number(ax, x, y, value, word, side):
    dx, ha = (0.05, "left") if side == "r" else (-0.05, "right")
    ax.text(x + dx, y, f"{value:.2f}".replace("-", "−"), fontsize=31, fontweight="bold", ha=ha, va="center", color=INK)
    ax.text(x + dx, y - 0.075, word, fontsize=18, ha=ha, va="center", color=INK)


def song(name, r, ends, band=True, side="r"):
    fig, ax = canvas(ends)
    if band:
        ax.axvspan(r.mu - 1.96 * r.sd, r.mu + 1.96 * r.sd, color=BAND, lw=0)
    ax.axvline(r.mu, color=BLUE, lw=5)
    number(ax, r.mu, 0.8, r.mu, "model", side)
    if band:
        ax.scatter([r.y], [0.4], s=700, color=INK, zorder=3, clip_on=False)
        number(ax, r.y + 0.03, 0.42, r.y, "listeners", "r")
    save(fig, name)


V, A = ensemble("V"), ensemble("A")
POS, ENERGY = ("negative", "positive"), ("calm", "energetic")
song("number", V.loc[1335], POS, band=False)
song("range", V.loc[1335], POS, side="l")
song("warned", A.loc[661], ENERGY)
song("confident", V.loc[568], POS)

p = V.loc[np.random.default_rng(415).choice(V.index, 20, replace=False)].sort_values("mu")
fig, ax = canvas(POS)
for i, r in enumerate(p.itertuples()):
    y = 0.97 - i * 0.0485
    ax.plot([r.mu - 1.96 * r.sd, r.mu + 1.96 * r.sd], [y, y], color=BAND, lw=11, solid_capstyle="butt")
    ax.scatter([r.y], [y], s=75, color=INK, zorder=3)
save(fig, "twenty")

rows = ["| slide | clip | artist, title | dim | prediction | sigma | rating | clips with a smaller sigma |", "|---|---|---|---|---|---|---|---|"]
for name, c, d, e in (("range", 1335, "V", V), ("warned", 661, "A", A), ("confident", 568, "V", V)):
    r = e.loc[c]
    rows.append(f"| {name} | {c} | {Y.artist_raw[c]}, {Y.title[c]} | {d} | {r.mu:.3f} | {r.sd:.3f} | {r.y:.3f} | {(e.sd < r.sd).mean():.1%} |")
inside = {d: ((e.y - e.mu).abs() <= 1.96 * e.sd).mean() for d, e in (("V", V), ("A", A))}
rows += ["", f"95 % intervals: {((p.y - p.mu).abs() <= 1.96 * p.sd).sum()} of the 20 random clips inside (V); all clips {inside['V']:.3f} (V), {inside['A']:.3f} (A)."]
(OUT / "cem_examples.md").write_text("# Numbers on the uncertainty slides\n\nMERT, beta = 0, 5-seed ensemble, artist folds. Written by `make_cem_figures.py`.\n\n" + "\n".join(rows) + "\n", encoding="utf-8", newline="\n")
