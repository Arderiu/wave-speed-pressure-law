"""Numbers quoted in the text and Table I of the paper that are not shown in a figure.
Sheep results are printed by sheep.py."""
import numpy as np
from scipy.optimize import brentq

from model import (GAMMA, MMHG, PD, PROFILES, PS, RHO, compatible, invert, profile,
                   separation_tolerance, speed)

R, C1, C2 = profile(PD, PS, GAMMA)
H2 = 2 * np.log(C2 / C1) - 2 * np.log(R)


def section(title):
    print(f"\n{title}\n" + "-" * len(title))


def three_point_pair(r, t):
    """Area and diameter law that share exact speeds at x = 1, 1 + t(r - 1) and r. Returns (b2, b1)."""
    xm = 1 + t * (r - 1)
    M = np.array([[xm - 1, -(xm**2 - 1)], [r - 1, -(r**2 - 1)]])
    b1, b2 = np.linalg.solve(M, [np.log(xm), np.log(r)])
    return b2, b1


section("Overall profile")
p1, pp1, b1 = invert(C1, C2, R, 1)
print(f"r = {R:.4f}, speeds {C1:.2f} and {C2:.2f} m/s")
print(f"diastolic: area law {PD:.1f}, diameter law {p1:.1f} (b1 = {b1:.2f}); difference {PD - p1:.1f} mmHg")
k = np.exp(H2) / np.expm1(H2) - 1 / H2
print(f"first-order amplification of a speed error: diastolic 2 + 4/h2 = {2 + 4 / H2:.1f}, "
      f"pulse pressure {abs(2 - 2 * k) + abs(2 * k):.1f}")

section("Three exact speeds: both laws fit only for b2 in (1/(2 r^2), 1/2)")
b2, b1 = three_point_pair(R, 0.5)
p1 = 2 * RHO * speed(1.0, 2, PD, b2)**2 / (b1 * MMHG)
print(f"speeds at 1, (1+r)/2, r: area law b2 = {b2:.3f}, p2 = {PD}; diameter law b1 = {b1:.3f}, p1 = {p1:.1f}; "
      f"pulse pressure {PD * np.expm1(b2 * (R**2 - 1)):.1f} and {p1 * np.expm1(b1 * (R - 1)):.1f}")
for r in (R, 1.15):
    pp = [PD * np.expm1(three_point_pair(r, t)[0] * (r**2 - 1)) for t in (0.25, 0.5, 0.75)]
    print(f"r = {r:.4f}: window ({1 / (2 * r * r):.3f}, 0.5), pulse pressure {min(pp):.1f}-{max(pp):.1f} mmHg")

section("Separation tolerance d0 and separation bound sqrt(1 + d0) - 1 (%)")
d0 = []
for name, (pd, ps, g) in PROFILES.items():
    r = np.sqrt(1 + np.log(ps / pd) / g)
    x = np.linspace(1, r, 3)
    b1 = np.log(ps / pd) / (r - 1)
    pair = (separation_tolerance(x, speed(x, 2, pd, g), 1),    # area law generates, diameter law refits
            separation_tolerance(x, speed(x, 1, pd, b1), 2))   # and the reverse
    d0 += pair
    print(f"{name:8s} d0 {100 * pair[0]:.4f} (area generates), {100 * pair[1]:.4f} (diameter generates)")
bound = lambda d: 100 * (np.sqrt(1 + d) - 1)
print(f"eight combinations: d0 {100 * min(d0):.3f}-{100 * max(d0):.3f}, bound {bound(min(d0)):.3f}-{bound(max(d0)):.3f}")
for n in (3, 4, 5, 50, 1000):
    x = np.linspace(1, R, n)
    d = separation_tolerance(x, speed(x, 2, PD, GAMMA), 1)
    print(f"overall profile, {n:4d} speeds: d0 {100 * d:.4f}, bound {bound(d):.4f}")

section("Two-speed area law within +/-5 mmHg of 75.2")
x2, c2 = np.array([1.0, R]), np.array([C1, C2])
width = lambda d: max(PD - compatible(x2, c2, 2, d)[0], compatible(x2, c2, 2, d)[1] - PD) - 5
print(f"tolerance {100 * brentq(width, 1e-4, 0.05, xtol=1e-7):.2f} %")

section("Independent random log-speed errors, area law; n beats averaged in log speed before inversion")
rng = np.random.default_rng(1)
n = 400_000
for s1, s2, beats in ((0.01, 0.01, 1), (0.07, 0.10, 1), (0.07, 0.10, 10), (0.07, 0.10, 100)):
    root_n = np.sqrt(beats)   # averaging log speeds over n beats divides each standard deviation by sqrt(n)
    c1 = C1 * np.exp(rng.normal(0, s1 / root_n, n))
    c2 = C2 * np.exp(rng.normal(0, s2 / root_n, n))
    p, pp, _ = invert(c1, c2, R, 2)
    ok = np.isfinite(p)   # no admissible fit when h2 <= 0; counted as a miss
    lo, hi = np.percentile(p[ok], [2.5, 97.5])
    ql, qh = np.percentile(pp[ok], [2.5, 97.5])
    print(f"{100 * s1:.0f} % / {100 * s2:.0f} %, {beats:3d} beats: diastolic 95 % [{lo:.0f}, {hi:.0f}], "
          f"within 5 mmHg {100 * np.mean(ok & (abs(p - PD) < 5)):.0f} % | pulse 95 % [{ql:.0f}, {qh:.0f}], "
          f"within 5 mmHg {100 * np.mean(ok & (abs(pp - (PS - PD)) < 5)):.0f} %")

section("Table I: diastolic and pulse pressure from the same two speeds")
for name, (pd, ps, g) in PROFILES.items():
    r, c1, c2 = profile(pd, ps, g)
    p1, pp1, _ = invert(c1, c2, r, 1)
    p2, pp2, _ = invert(c1, c2, r, 2)
    print(f"constructed {name:8s} true {pd:.1f}/{ps - pd:.1f} | diameter law {p1:.1f}/{pp1:.1f} | "
          f"area law {p2:.1f}/{pp2:.1f}")

# Langewouters et al. (1984) arctangent law, A = A_m [1/2 + arctan((P - p0) / p1) / pi], with age regressions.
out = []
for sex, a0 in (("male", 76), ("female", 72)):
    for age in range(30, 90, 10):   # within the donor age range
        p0, w = a0 - 0.89 * age, 57 - 0.44 * age
        area = lambda P: 0.5 + np.arctan((P - p0) / w) / np.pi
        c = lambda P: np.sqrt(area(P) * np.pi * w * (1 + ((P - p0) / w)**2) * MMHG / RHO)
        r = np.sqrt(area(120.0) / area(75.0))
        out.append([invert(c(75.0), c(120.0), r, m)[:2] for m in (1, 2)])
out = np.array(out)   # case, law, (diastolic, pulse)
print(f"Langewouters, ages 30-80, true 75/45 | diameter law {out[:, 0, 0].min():.1f}-{out[:, 0, 0].max():.1f} | "
      f"area law {out[:, 1, 0].min():.1f}-{out[:, 1, 0].max():.1f} | pulse {out[:, :, 1].min():.1f}-{out[:, :, 1].max():.1f}")

# Simulated carotid of Bantwal et al. (2025), Fig. 5, read from the plotted curves:
# areas (mm^2), speeds (m/s) and pressures (mmHg) at diastole and systole.
for name, a1, a2, c1, c2, pd, ps in (("S1", 41.66, 44.10, 8.38, 9.87, 83.5, 121.1),
                                     ("S2", 41.65, 44.16, 8.33, 9.86, 83.3, 121.7)):
    r = np.sqrt(a2 / a1)
    (p1, pp1), (p2, pp2) = [invert(c1, c2, r, m)[:2] for m in (1, 2)]
    print(f"simulated carotid {name}: true {pd:.1f}/{ps - pd:.1f} | diameter law {p1:.0f}/{pp1:.1f} | "
          f"area law {p2:.0f}/{pp2:.1f}")

section("Published group averages (illustrative)")
# Nabeel et al. (2018): diastolic speed 3.04 m/s, peak strain 0.115, 21.6 mmHg hydrostatic correction
#   (local pressure 0.97 * 85 - 1.05 before it). Raj et al. (2022): 3.92 m/s, strain 0.45 / 6.28, 77.5 mmHg.
for name, c, p, strain, offset in (("Nabeel 2018", 3.04, 0.97 * 85 - 1.05 - 21.6, 0.115, 21.6),
                                   ("Raj 2022", 3.92, 77.5, 0.45 / 6.28, 0.0)):
    beta = 2 * RHO * c**2 / (p * MMHG)
    for f in (0.25, 0.5, 0.8):   # position of the second speed as a fraction of peak distension
        d = f * strain
        ratio = np.sqrt((1 + d) * np.exp(beta * d))   # speed ratio for which the diameter law returns p
        pa = invert(c, c * ratio, 1 + d, 2)[0]
        print(f"{name} at {f:.2f}: second speed {c * ratio:.2f} m/s, diameter law {p + offset:.1f}, "
              f"area law {pa + offset:.0f} mmHg")
    print(f"{name} small-strain ratio beta/(beta-1) = {beta / (beta - 1):.2f} (beta = {beta:.2f})")
d = 0.8 * 0.45 / 6.28
print(f"Raj 2022 printed speeds 3.92 and 4.21 m/s at 80 %: diameter law {invert(3.92, 4.21, 1 + d, 1)[0]:.0f} mmHg")

section("Discussion: Nabeel et al. (2018)")
print(f"regression on diastolic speed alone (r = 0.79, cohort SD 12): residual SD {12 * np.sqrt(1 - 0.79**2):.1f} mmHg")
for name, est, cd in (("normotensive", 74, 2.88), ("hypertensive", 88, 3.20)):
    print(f"{name}: implied beta {2 * RHO * cd**2 / ((est - 21.6) * MMHG):.2f}")
raw = 0.97 * 85 - 1.05 - 21.6
beta = 2 * RHO * 3.04**2 / (raw * MMHG)
d = 0.25 * np.log((101 - 21.6) / raw) / beta   # second point at 25 % of distension
ratio = np.sqrt((1 + d) * np.exp(beta * d))
T = 23 / 3.04                                  # transit time over 23 mm, ms
print(f"speed ratio {ratio:.3f}: {T * (1 - 1 / ratio):.2f} ms of {T:.1f} ms; "
      f"1 % ratio error moves diastolic by {2 / (beta * d):.0f} %")

section("Discussion: Raj et al. (2022)")
need = 2 * RHO * 3.92**2 / (77.5 * MMHG)
d = 0.8 * 0.45 / 6.28
a, b = (2 + 2 / (need * d)) * 0.052, 2 / (need * d) * 0.064
print(f"diastolic variation from 5.2 % and 6.4 % speed variation: {100 * np.hypot(a, b):.0f} % if independent; "
      f"3.9 % needs correlation {1 - (0.039**2 - (a - b)**2) / (2 * a * b):.4f}")

section("Limitations: uncorrected flow 0.1 and 0.5 m/s, overall profile")
print(f"area-law diastolic {invert(C1 + 0.1, C2 + 0.5, R, 2)[0]:.1f} mmHg")
