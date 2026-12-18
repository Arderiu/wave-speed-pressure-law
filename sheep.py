"""Sheep carotid arteries A-E (Vervenne et al., KU Leuven RDR, doi:10.48804/3SI2PR).

Wave speeds are not measured here. They are derived from the measured pressure-diameter curve
with Bramwell-Hill, c^2 = 1 / (rho d ln A / dP), and only the speeds and diameters are given to
the two laws. Pulse pressure is therefore recovered almost by construction.

Run `python sheep.py` to print the sheep results quoted in the paper.
"""
from functools import cache
from pathlib import Path

import numpy as np
import openpyxl
import scipy.io as sio

from model import MMHG, RHO, invert, separation_tolerance

DATA = Path(__file__).parent / "data" / "sheep"
ARTERIES = "ABCDE"
STEP = 0.027                          # camera resolution, mm
MID, FIVE = (5,), (3, 4, 5, 6, 7)     # diameter rows: middle position, five positions


@cache
def rings():
    """Inner and outer diameter of the load-free closed ring for each artery."""
    ws = openpyxl.load_workbook(DATA / "PB_ALL_DATA.xlsx", data_only=True).active
    return {ws.cell(i, 1).value: (ws.cell(i, 17).value, ws.cell(i, 18).value) for i in range(4, 9)}


def load(k, seg="Infl", rows=FIVE, stretch=1.75, wall=1.0, lag=0):
    """Pressure (mmHg) and squared inner diameter (mm^2) for the 5th cycle at the 75 % axial step.
    Inner diameter follows from the outer one by conserving wall area; `lag` shifts the images
    against pressure by whole frames."""
    w = sio.loadmat(DATA / k / "LoadSteps_rowWidths.mat")[f"Displ75_LC5_{seg}_RowWidths"]
    p = sio.loadmat(DATA / k / "EI_LoadStepData.mat")[f"Displ75_LC5_{seg}_pressure"].ravel()
    di, do = rings()[k]
    A = w[list(rows)].mean(0) ** 2 - wall * (do**2 - di**2) / stretch
    if lag > 0:
        p, A = p[lag:], A[:-lag]
    elif lag < 0:
        p, A = p[:lag], A[-lag:]
    return p, A


def fit(p, A, win=(50, 150), deg=2):
    """Polynomial in log P fitted to log A within the pressure window."""
    m = (p >= win[0]) & (p <= win[1])
    return np.polyfit(np.log(p[m]), np.log(A[m]), deg)


def speeds(q, P):
    """Normalized diameters and Bramwell-Hill speeds of fit q at pressures P (first is diastole)."""
    P = np.asarray(P, float)
    u = np.log(P)
    slope = np.polyval(np.polyder(q), u) / P
    x = np.exp((np.polyval(q, u) - np.polyval(q, u[0])) / 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        return x, np.sqrt(MMHG / (RHO * np.where(slope > 0, slope, np.nan)))


def recover(k, pd=75, ps=120, win=(50, 150), deg=2, **kw):
    """(p, pulse pressure) from the diameter law and from the area law, given two derived speeds."""
    x, c = speeds(fit(*load(k, **kw), win, deg), [pd, ps])
    return [invert(c[0], c[1], x[1], m)[:2] for m in (1, 2)]


def tolerance(k, pd=75, ps=120, win=(50, 150), deg=2, **kw):
    """Nominal separation tolerance: smallest d at which both laws fit three derived speeds."""
    x, c = speeds(fit(*load(k, **kw), win, deg), np.linspace(pd, ps, 3))
    return max(separation_tolerance(x, c, m) for m in (1, 2))


def law_fits(k, rows):
    """Diameter and both law fits between 50 and 150 mmHg; the laws are linear in log P
    in D^2 (area law) and in D (diameter law)."""
    p, A = load(k, rows=rows)
    m = (p >= 50) & (p <= 150)
    u, d = np.log(p[m]), np.sqrt(A[m])
    return p[m], d, np.polyfit(u, d**2, 1), np.polyfit(u, d, 1)


INFLATION = {"five positions": {}, "middle position": dict(rows=MID),
             "three middle positions": dict(rows=(4, 5, 6)), "cubic fit": dict(deg=3),
             "fit window 60-140": dict(win=(60, 140)), "fit window 40-170": dict(win=(40, 170)),
             "images 2 frames later": dict(lag=-2), "images 2 frames earlier": dict(lag=2)}
SENSITIVITY = {**INFLATION, "deflation": dict(seg="Defl"), "wall area -25 %": dict(wall=0.75),
               "wall area +25 %": dict(wall=1.25), "axial stretch 1.5": dict(stretch=1.5),
               "true range 80-120": dict(pd=80), "true range 70-110": dict(pd=70, ps=110)}


def row(label, values, fmt):
    print(f"  {label:24s}" + "".join(format(v, fmt) for v in values))


if __name__ == "__main__":
    print("RMS misfit of each law, camera steps, 50-150 mmHg (area, diameter)")
    for k in ARTERIES:
        out = []
        for rows in (FIVE, MID):
            p, d, qa, qd = law_fits(k, rows)
            u = np.log(p)
            out += [np.std(d - np.sqrt(np.polyval(qa, u))) / STEP, np.std(d - np.polyval(qd, u)) / STEP]
        print(f"  {k}: five positions {out[0]:.2f}, {out[1]:.2f} | middle position {out[2]:.2f}, {out[3]:.2f}")

    print("\nOuter diameter change 75-120 mmHg, camera steps (five positions, middle position)")
    for k in ARTERIES:
        p = sio.loadmat(DATA / k / "EI_LoadStepData.mat")["Displ75_LC5_Infl_pressure"].ravel()
        w = sio.loadmat(DATA / k / "LoadSteps_rowWidths.mat")["Displ75_LC5_Infl_RowWidths"]
        i = np.argsort(p)
        steps = [np.ptp(np.interp([75, 120], p[i], w[list(rows)].mean(0)[i])) / STEP for rows in (FIVE, MID)]
        print(f"  {k}: {steps[0]:.1f}, {steps[1]:.1f}")

    print("\nNominal separation tolerance (%), three speeds at 75-120 mmHg, arteries A-E")
    for label, kw in {**INFLATION, "deflation": dict(seg="Defl")}.items():
        row(label, [100 * tolerance(k, **kw) for k in ARTERIES], "7.2f")

    print("\nRecovered diastolic (true 75) and pulse pressure (true 45), mmHg: diameter law, area law")
    for label, rows in (("five positions", FIVE), ("middle position", MID)):
        print(f"  {label}")
        for k in ARTERIES:
            (p1, pp1), (p2, pp2) = recover(k, rows=rows)
            print(f"    {k}: diastolic {p1:5.1f}, {p2:5.1f} | pulse {pp1:4.1f}, {pp2:4.1f}")

    print("\n95 % block-bootstrap intervals of recovered diastolic (blocks of 6 frames, 2000 replicates)")
    rng = np.random.default_rng(3)
    for label, rows in (("five positions", FIVE), ("middle position", MID)):
        print(f"  {label}")
        for k in ARTERIES:
            p, A = load(k, rows=rows)
            m = (p >= 50) & (p <= 150)
            p, y = p[m], np.log(A[m])
            q = np.polyfit(np.log(p), y, 2)
            base = np.polyval(q, np.log(p))
            res, n = y - base, len(p)
            boot = []
            for _ in range(2000):
                i = np.concatenate([np.arange(s, s + 6) for s in rng.integers(0, n - 5, n // 6 + 1)])[:n]
                x, c = speeds(np.polyfit(np.log(p), base + res[i] * np.sqrt(n / (n - 3)), 2), [75, 120])
                boot.append([invert(c[0], c[1], x[1], law)[0] for law in (1, 2)])
            lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
            print(f"    {k}: diameter law [{lo[0]:.0f}, {hi[0]:.0f}], area law [{lo[1]:.0f}, {hi[1]:.0f}]")

    print("\nDiameter-law diastolic error (mmHg), arteries A-E")
    for label, kw in SENSITIVITY.items():
        row(label, [recover(k, **kw)[0][0] - kw.get("pd", 75) for k in ARTERIES], "7.0f")
