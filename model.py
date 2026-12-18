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


def compatible(x, c, m, d):
    """Exact range (min, max) of diastolic pressures p for which some b > 0 reproduces every speed
    within reciprocal tolerance d, or None (Supplementary Section S4). With y = 2 log c - m log x and
    z = x^m - 1, each speed bounds a + b z within e = 2 log(1 + d), where a = log(m b p / 2 rho).
    The extremes lie at the ends of the feasible slope interval; the maximum is inf if it reaches 0.
    x must be increasing."""
    x, c = np.asarray(x, float), np.asarray(c, float)
    e = 2 * np.log1p(d)
    y, z = 2 * np.log(c) - m * np.log(x), x**m - 1
    i, j = np.triu_indices(len(x), 1)
    dy, dz = y[j] - y[i], z[j] - z[i]
    lo_b, hi_b = max(0.0, ((dy - 2 * e) / dz).max()), ((dy + 2 * e) / dz).min()
    if hi_b <= 0 or lo_b > hi_b:
        return None
    k = 2 * RHO / (m * MMHG)
    p_min = k * np.exp((y - e - hi_b * z).max()) / hi_b
    p_max = k * np.exp((y + e - lo_b * z).min()) / lo_b if lo_b > 0 else np.inf
    return float(p_min), float(p_max)


# Overall profile and age groups of Giudici et al. (2021), Table 1: (diastolic, systolic, gamma).
PROFILES = {"all": (75.2, 120.3, 3.53), "<=35 y": (67.0, 110.5, 2.11),
            "36-59 y": (77.8, 118.5, 3.29), ">=60 y": (77.5, 128.1, 4.64)}
PD, PS, GAMMA = PROFILES["all"]
