"""Figures 1-3 of the paper. Writes figures/*.pdf and figures/numbers.json with the values they show."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sheep
from model import GAMMA, PD, PS, compatible, invert, pressure, profile, speed

OUT = Path(__file__).parent / "figures"
BLUE, RED, GOLD = "#1f4e9c", "#b2182b", "#c98a00"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6,
                     "lines.linewidth": 1.1, "legend.frameon": False, "pdf.fonttype": 42})


def panel_labels(axes):
    for a, t in zip(axes, "ab"):
        a.set_title(f"({t})", loc="left", fontsize=8)


def fig1(R, c1, c2):
    """Same two speeds, different pressures, with the near-constant gap between the laws marked."""
    p1, _, b1 = invert(c1, c2, R, 1)
    x = np.linspace(1, R, 200)
    dist = 100 * (x - 1)
    P2, P1 = pressure(x, 2, PD, GAMMA), pressure(x, 1, p1, b1)
    d = P1 - P2
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.3))
    ax[0].plot(dist, speed(x, 2, PD, GAMMA), color=BLUE, label="Area law")
    ax[0].plot(dist, speed(x, 1, p1, b1), color=RED, ls="--", label="Diameter law")
    ax[0].plot([0, 100 * (R - 1)], [c1, c2], "ko", ms=4, zorder=5, label="Supplied speeds")
    ax[0].legend(loc="upper left", fontsize=6.5)
    ax[1].plot(dist, P2, color=BLUE, label=f"Area law, $p_2$ = {PD:.1f}")
    ax[1].plot(dist, P1, color=RED, ls="--", label=f"Diameter law, $p_1$ = {p1:.1f}")
    for k in (40, 140):   # double arrows: the gap is nearly the same at low and high distension
        ax[1].annotate("", xy=(dist[k], P1[k]), xytext=(dist[k], P2[k]),
                       arrowprops=dict(arrowstyle="<->", color="k", lw=0.6, shrinkA=0, shrinkB=0))
        ax[1].text(dist[k] + 0.1, P1[k] - 1.5, f"{-d[k]:.1f} mmHg", fontsize=6.5, va="top")   # below both curves
    ax[1].legend(loc="upper left", fontsize=6.5)
    ax[0].set(ylabel="Local wave speed (m/s)")
    ax[1].set(ylabel="Pressure (mmHg)")
    for a, t in zip(ax, "ab"):
        a.set_xlabel("Distension $100(D/D_d-1)$ (%)")
        a.set_title(f"({t})", loc="left", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "tbme_fig1_same_speeds.pdf")
    return {"r": R, "c1": c1, "c2": c2, "p_diameter": float(p1), "b_diameter": b1,
            "difference_diastole": float(d[0]), "difference_peak": float(d[-1]),
            "difference_range": [float(d.min()), float(d.max())]}


def fig2(R):
    """Diastolic pressures compatible with three exact area-law speeds as the tolerance grows."""
    x = np.array([1.0, (1 + R) / 2, R])
    c = speed(x, 2, PD, GAMMA)
    cap = 250.0
    D = np.logspace(-4, -1, 160)
    fig, ax = plt.subplots(figsize=(3.45, 2.5))
    table = {}
    for m, col, lab, ls, alpha in ((2, BLUE, "Area law", "-", 0.25), (1, RED, "Diameter law", "--", 0.18)):
        sets = [compatible(x, c, m, d) for d in D]
        lo = np.array([np.nan if s is None else s[0] for s in sets])
        hi = np.array([np.nan if s is None else min(s[1], cap) for s in sets])
        ax.fill_between(100 * D, lo, hi, color=col, alpha=alpha, lw=0)
        ax.plot(100 * D, lo, color=col, ls=ls, label=lab)
        ax.plot(100 * D, hi, color=col, ls=ls)
        table[lab] = {f"{100 * d:g}%": compatible(x, c, m, d) for d in (0.0005, 0.001, 0.01, 0.02, 0.05, 0.1)}
    ax.axvspan(5.2, 8.0, color=GOLD, alpha=0.15, lw=0)
    ax.annotate("reported\nrepeatability", xy=(5.5, 190), xytext=(0.9, 190), ha="center", va="center",
                fontsize=6.5, color="#7a5500", arrowprops=dict(arrowstyle="->", color="#7a5500", lw=0.6))
    ax.axhline(PD, color="k", lw=0.5, ls=":")
    ax.set_xscale("log")
    ax.set(xlim=(0.01, 10), ylim=(0, cap), xlabel="Speed tolerance $100d$ (%)",
           ylabel="Compatible diastolic (mmHg)")
    ax.legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "tbme_fig2_tolerance.pdf")
    return table


def fig3():
    """Sheep arteries: law fits to artery C, and diastolic pressure recovered from two derived speeds."""
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4))
    p, d, qa, qd = sheep.law_fits("C", sheep.FIVE)
    pp = np.linspace(50, 150, 100)
    ax[0].plot(p, d, ".", color="0.6", ms=1.5, label="Measured, artery C")
    ax[0].plot(pp, np.sqrt(np.polyval(qa, np.log(pp))), color=BLUE, label="Area law fit")
    ax[0].plot(pp, np.polyval(qd, np.log(pp)), color=RED, ls="--", label="Diameter law fit")
    ax[0].set(xlabel="Pressure (mmHg)", ylabel="Inner diameter (mm)")
    ax[0].legend(fontsize=6.5, loc="lower right")
    res = {}
    for j, k in enumerate(sheep.ARTERIES):
        if j % 2 == 0:   # shade alternate arteries so each group of four reads as one column
            ax[1].axvspan(j - 0.5, j + 0.5, color="0.93", lw=0, zorder=0)
        for rows, mk, lab, off, mfc in ((sheep.FIVE, "o", "five positions", -0.21, None),
                                        (sheep.MID, "s", "middle position", 0.07, "white")):
            (p1, pp1), (p2, pp2) = sheep.recover(k, rows=rows)
            res.setdefault(lab, {})[k] = {"diameter": p1, "area": p2, "pp_diameter": pp1, "pp_area": pp2}
            ax[1].plot(j + off, p2, mk, color=BLUE, ms=4.5, mfc=mfc)
            ax[1].plot(j + off + 0.14, p1, mk, color=RED, ms=4.5, mfc=mfc)
    ax[1].axhline(75, color="k", lw=0.6, ls=":")
    ax[1].set(xticks=range(5), xticklabels=list(sheep.ARTERIES), xlabel="Artery",
              ylabel="Recovered diastolic (mmHg)", ylim=(0, 175), xlim=(-0.5, 4.5))
    ax[1].tick_params(axis="x", length=0)
    handles = [plt.Line2D([], [], color=BLUE, marker="o", ls=""), plt.Line2D([], [], color=RED, marker="o", ls=""),
               plt.Line2D([], [], color=BLUE, marker="s", mfc="white", ls=""),
               plt.Line2D([], [], color=RED, marker="s", mfc="white", ls="")]
    ax[1].legend(handles, ["Area law, mean of five positions", "Diameter law, mean of five positions",
                           "Area law, middle position", "Diameter law, middle position"],
                 fontsize=6, loc="upper right", framealpha=0.9)
    panel_labels(ax)
    fig.tight_layout()
    fig.savefig(OUT / "tbme_fig3_sheep.pdf")
    return res


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    R, c1, c2 = profile(PD, PS, GAMMA)
    numbers = {"fig1": fig1(R, c1, c2), "fig2_three_speed_sets": fig2(R), "fig3_sheep": fig3()}
    text = json.dumps(numbers, indent=1, default=float)
    (OUT / "numbers.json").write_text(text + "\n")
    print(text)
