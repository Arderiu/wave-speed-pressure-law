"""Exponential pressure laws, their local wave speeds and the inversions used in the paper.

x = D/D_d is the diameter normalized to diastole. Law m is P_m(x) = p exp[b (x^m - 1)]:
m = 1 is exponential in diameter, m = 2 in area. Bramwell-Hill gives c^2 = (x / 2 rho) dP/dx.
Pressures are in mmHg and speeds in m/s.
"""
import numpy as np
from scipy.optimize import linprog

RHO = 1060.0
MMHG = 133.322


def pressure(x, m, p, b):
    return p * np.exp(b * (x**m - 1))


def speed(x, m, p, b):
    return np.sqrt(m * b * x**m * pressure(x, m, p, b) * MMHG / (2 * RHO))


def invert(c1, c2, r, m):
    """Two-speed inversion with c1 at x = 1 and c2 at x = r. Returns (p, pulse pressure, b).
    No solution (nan) unless h = log(c2^2 / c1^2) - m log r is positive."""
    h = 2 * np.log(c2 / c1) - m * np.log(r)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(h > 0, 2 * RHO * c1**2 * (r**m - 1) / (m * h) / MMHG, np.nan)
    return p, p * (np.exp(h) - 1), h / (r**m - 1)


def profile(pd, ps, gamma):
    """Area-law profile from diastolic and systolic pressure: (r, c at diastole, c at systole)."""
    r = np.sqrt(1 + np.log(ps / pd) / gamma)
    return r, speed(1.0, 2, pd, gamma), speed(r, 2, pd, gamma)


def separation_tolerance(x, c, m):
    """Smallest reciprocal tolerance d (as a fraction) at which law m reproduces every speed,
    i.e. min over (p, b > 0) of max_i |log(c_i / c_m(x_i))|, solved as a linear programme."""
    y = np.log(c) - 0.5 * m * np.log(x)
    A = np.c_[np.ones(len(x)), (x**m - 1) / 2]
    one = np.ones((len(x), 1))
    s = linprog([0, 0, 1], A_ub=np.r_[np.c_[A, -one], np.c_[-A, -one]], b_ub=np.r_[y, -y],
                bounds=[(None, None), (1e-9, None), (0, None)], method="highs")
    return np.expm1(s.x[2])


def compatible(x, c, m, d, b=np.logspace(-3, 2.5, 40000)):
    """Range (min, max) of diastolic pressures p for which some b reproduces every speed within
    reciprocal tolerance d, or None. For fixed b the bounds on log p are an intersection of intervals."""
    e = 2 * np.log1p(d)
    B = b[:, None]
    y = 2 * np.log(c) - np.log(m * B * x**m * MMHG / (2 * RHO)) - B * (x**m - 1)
    lo, hi = (y - e).max(1), (y + e).min(1)
    ok = lo <= hi
    if not ok.any():
        return None
    return float(np.exp(lo[ok].min())), float(np.exp(hi[ok].max()))


# Overall profile and age groups of Giudici et al. (2021), Table 1: (diastolic, systolic, gamma).
PROFILES = {"all": (75.2, 120.3, 3.53), "<=35 y": (67.0, 110.5, 2.11),
            "36-59 y": (77.8, 118.5, 3.29), ">=60 y": (77.5, 128.1, 4.64)}
PD, PS, GAMMA = PROFILES["all"]
