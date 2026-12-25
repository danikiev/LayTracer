"""Shared tools of the comparison scripts.

The scripts in this folder are run by hand. Each one writes the figures and
tables of one comparison page into ``docs/source/comparisons/<page>/``. The
documentation build only includes these stored results: it does not run the
scripts and does not need their packages.
"""

from __future__ import annotations

import datetime
import json
import math
import os
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import mpmath
import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
PAGES_DIR = REPOSITORY_ROOT / "docs" / "source" / "comparisons"
REFERENCE_DIGITS = 40


def one_thread():
    """Limit BLAS, OpenMP and Numba to one thread, before they are imported."""
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMBA_NUM_THREADS"):
        os.environ[name] = "1"


def output_dir(page: str) -> Path:
    """Folder of the stored results of one page."""
    path = PAGES_DIR / page
    path.mkdir(parents=True, exist_ok=True)
    return path


# --------------------------------------------------------------------------
# Exact reference
# --------------------------------------------------------------------------

def legs_between(depths, velocities, z_from: float, z_to: float):
    """(thickness, velocity) of each layer that a ray crosses between two depths."""
    tops = np.asarray(depths, dtype=float)
    bottoms = np.append(tops[1:], np.inf)
    lo, hi = min(z_from, z_to), max(z_from, z_to)
    legs = []
    for top, bottom, v in zip(tops, bottoms, velocities):
        a, b = max(lo, top), min(hi, bottom)
        if b > a:
            legs.append((b - a, float(v)))
    return legs


def reference_two_point(legs, offset: float, digits: int = REFERENCE_DIGITS,
                        full: bool = False):
    """Two-point travel time of a ray from its leg list, in mpmath.

    The offset X(q) is a strictly increasing function of the dimensionless ray
    parameter q, so the root of X(q) = offset is unique. It is bracketed, then
    refined by Newton steps that fall back to bisection. The travel time is
    summed in the horizontal slowness p. With ``full``, the function returns
    the tuple (travel time, p, q).
    """
    with mpmath.workdps(digits):
        h = [mpmath.mpf(a) for a, _ in legs]
        v = [mpmath.mpf(b) for _, b in legs]
        vmax = max(v)
        lam = [vj / vmax for vj in v]
        s = [1 - lj * lj for lj in lam]
        target = mpmath.mpf(offset)
        if target == 0:
            q = mpmath.mpf(0)
        else:
            def x_of(q):
                return mpmath.fsum(hj * lj * q / mpmath.sqrt(1 + sj * q * q)
                                   for hj, lj, sj in zip(h, lam, s))

            def dx_of(q):
                return mpmath.fsum(hj * lj / (1 + sj * q * q) ** mpmath.mpf(1.5)
                                   for hj, lj, sj in zip(h, lam, s))

            lo, hi = mpmath.mpf(0), mpmath.mpf(1)
            while x_of(hi) < target:
                hi *= 2
            q = (lo + hi) / 2
            tolerance = mpmath.mpf(10) ** (10 - digits)
            for _ in range(4 * digits + 100):
                residual = x_of(q) - target
                if abs(residual) <= tolerance * target:
                    break
                if residual > 0:
                    hi = q
                else:
                    lo = q
                step = q - residual / dx_of(q)
                q = step if lo < step < hi else (lo + hi) / 2
            if abs(x_of(q) - target) > mpmath.mpf(10) ** (20 - digits) * target:
                raise RuntimeError("The reference two-point solve did not converge.")
        p = q / (vmax * mpmath.sqrt(1 + q * q))
        t = mpmath.fsum(hj / (vj * mpmath.sqrt(1 - (p * vj) ** 2)) for hj, vj in zip(h, v))
        return (float(t), float(p), float(q)) if full else float(t)


def reference_direct(depths, velocities, z_source: float, z_receiver: float,
                     offset: float, digits: int = REFERENCE_DIGITS) -> float:
    """Travel time of the direct wave; a horizontal ray if both depths are equal."""
    if z_source == z_receiver:
        layer = np.searchsorted(np.asarray(depths, dtype=float), z_source, side="right") - 1
        with mpmath.workdps(digits):
            return float(mpmath.mpf(offset) / mpmath.mpf(float(velocities[layer])))
    legs = legs_between(depths, velocities, z_source, z_receiver)
    return reference_two_point(legs, offset, digits)


def reference_sphere(segments, offset: float, radius: float,
                     digits: int = REFERENCE_DIGITS) -> float:
    """Travel time of a ray through shells of constant velocity of a sphere, in mpmath.

    ``segments`` are the (top depth, bottom depth, velocity) of the parts of
    the shells that the ray crosses, and ``offset`` is the distance along the
    surface. In a shell of constant velocity v the ray is straight. With the
    spherical ray parameter p, its closest distance to the centre is p v.
    Between the radii r_top > r_bottom the ray turns by acos(p v / r_top) -
    acos(p v / r_bottom) and travels sqrt(r_top^2 - (p v)^2) - sqrt(r_bottom^2
    - (p v)^2). The angle is an increasing function of p, so the root of
    angle(p) = offset / radius is unique. It is found by bisection.
    """
    with mpmath.workdps(digits):
        big = mpmath.mpf(radius)
        shells = [(big - mpmath.mpf(top), big - mpmath.mpf(bottom), mpmath.mpf(v))
                  for top, bottom, v in segments]
        target = mpmath.mpf(offset) / big
        p = mpmath.mpf(0)
        if target > 0:
            def angle(p):
                return mpmath.fsum(mpmath.acos(p * v / r_top) - mpmath.acos(p * v / r_bottom)
                                   for r_top, r_bottom, v in shells)

            lo, hi = mpmath.mpf(0), min(r_bottom / v for _, r_bottom, v in shells)
            for _ in range(int(3.5 * digits) + 20):
                p = (lo + hi) / 2
                if angle(p) > target:
                    hi = p
                else:
                    lo = p
        return float(mpmath.fsum(
            (mpmath.sqrt(r_top ** 2 - (p * v) ** 2) - mpmath.sqrt(r_bottom ** 2 - (p * v) ** 2)) / v
            for r_top, r_bottom, v in shells))


def reference_head_wave(legs, v_head: float, offset: float,
                        digits: int = REFERENCE_DIGITS) -> float:
    """Closed-form time of a head wave, or NaN where it does not exist.

    ``legs`` are the layers between the endpoints and the interface, and
    ``v_head`` is the velocity of the layer beyond the interface.
    """
    if any(v >= v_head for _, v in legs):
        return np.nan
    with mpmath.workdps(digits):
        vn = mpmath.mpf(v_head)
        h = [mpmath.mpf(a) for a, _ in legs]
        v = [mpmath.mpf(b) for _, b in legs]
        x_crit = mpmath.fsum(hj * vj / mpmath.sqrt(vn * vn - vj * vj) for hj, vj in zip(h, v))
        if mpmath.mpf(offset) < x_crit:
            return np.nan
        t = mpmath.mpf(offset) / vn + mpmath.fsum(
            hj * mpmath.sqrt(1 / (vj * vj) - 1 / (vn * vn)) for hj, vj in zip(h, v))
        return float(t)


# --------------------------------------------------------------------------
# Exact reference in layers with velocity gradients
# --------------------------------------------------------------------------
#
# The part of a ray in one layer, from the velocity va at its upper end to vb at
# its lower end, has closed forms, with eta(v) = sqrt(1 - p^2 v^2):
#
# - offset X = p h (va + vb) / (eta(va) + eta(vb)), also for g = 0;
# - time T = ln(vb (1 + eta(va)) / (va (1 + eta(vb)))) / g, or h / (v eta(v)) for g = 0;
# - from va down to the turning point v = 1/p (g > 0): X = eta(va) / (p g) and
#   T = ln((1 + eta(va)) / (p va)) / g.

SCAN_POINTS = 6000      # samples of the ray parameter in each family of rays
FIRST_MARGIN = 1e-8     # candidates within this relative margin of the earliest get mpmath


class GradientModel:
    """Flat layers with linear velocity gradients, in m, m/s and 1/s.

    Layer k has the velocity v(z) = V_k + g_k (z - D_k) from its top D_k to the
    next top. The last layer has no bottom, and the first one continues above
    its top. Negative gradients are not covered: with them, a ray can also turn
    above the shallower endpoint.
    """

    def __init__(self, depths, v_top, gradients):
        self.tops = np.asarray(depths, dtype=float)
        self.v = np.asarray(v_top, dtype=float)
        self.g = np.asarray(gradients, dtype=float)
        if np.any(self.g < 0):
            raise ValueError("negative gradients are not covered")
        self.uppers = np.append(-np.inf, self.tops[1:])
        self.bottoms = np.append(self.tops[1:], np.inf)

    @classmethod
    def from_frame(cls, frame, cos_dip: float = 1.0):
        """The P velocities of a LayTracer model. For layers with the dip acos(cos_dip),
        the model along their normal: the depths times cos_dip, the gradients over it."""
        gradient = frame["dVp_dz"] if "dVp_dz" in frame.columns else 0.0 * frame["Vp"]
        return cls(frame["Depth"].to_numpy(dtype=float) * cos_dip,
                   frame["Vp"].to_numpy(dtype=float),
                   np.asarray(gradient, dtype=float) / cos_dip)

    def layer(self, z: float) -> int:
        """Layer that contains a depth; an interface belongs to the layer below."""
        return max(int(np.searchsorted(self.tops, z, side="right")) - 1, 0)

    def velocity(self, k: int, z):
        return self.v[k] + self.g[k] * (np.asarray(z, dtype=float) - self.tops[k])

    def velocity_at(self, z):
        """Velocity at the depths z; an interface belongs to the layer below."""
        z = np.asarray(z, dtype=float)
        k = np.maximum(np.searchsorted(self.tops, z, side="right") - 1, 0)
        return self.v[k] + self.g[k] * (z - self.tops[k])

    def segments(self, z_lo: float, z_hi: float):
        """(thickness, velocity at the top, velocity at the bottom, gradient) of the parts
        of the layers between the depths z_lo <= z_hi."""
        out = []
        for k in range(len(self.tops)):
            a, b = max(z_lo, self.uppers[k]), min(z_hi, self.bottoms[k])
            if b > a:
                out.append((b - a, float(self.velocity(k, a)), float(self.velocity(k, b)),
                            float(self.g[k])))
        return out


def _leg(p, h, va, vb, g, exact):
    """Offset and time of the part of a ray in one layer (float64, or mpmath if exact)."""
    if exact:
        h, va, vb = mpmath.mpf(h), mpmath.mpf(va), mpmath.mpf(vb)
        ea = mpmath.sqrt(max(1 - (p * va) ** 2, 0))
        eb = mpmath.sqrt(max(1 - (p * vb) ** 2, 0))
        log = mpmath.log
    else:
        ea = math.sqrt(max(1.0 - (p * va) ** 2, 0.0))
        eb = math.sqrt(max(1.0 - (p * vb) ** 2, 0.0))
        log = math.log
    x = p * h * (va + vb) / (ea + eb)
    t = h / (va * ea) if g == 0.0 else log(vb * (1 + ea) / (va * (1 + eb))) / g
    return x, t


def _turn(p, va, g, exact):
    """Offset and time from the velocity va down to the turning point v = 1/p."""
    if exact:
        va, g = mpmath.mpf(va), mpmath.mpf(g)
        ea = mpmath.sqrt(max(1 - (p * va) ** 2, 0))
        return ea / (p * g), mpmath.log((1 + ea) / (p * va)) / g
    ea = math.sqrt(max(1.0 - (p * va) ** 2, 0.0))
    return ea / (p * g), math.log((1.0 + ea) / (p * va)) / g


class _Family:
    """Rays of the direct wave between the depths z_deep >= z_shallow: without a turning
    point (k None, p from 0 to 1/vmax between the depths), or with one in layer k at or
    below z_deep (g_k > 0, 1/p from the largest velocity above the turning part to the
    velocity at the bottom of layer k)."""

    def __init__(self, model: GradientModel, z_deep: float, z_shallow: float, k=None):
        self.k = k
        if k is None:
            self.legs, self.turn = model.segments(z_shallow, z_deep), None
            velocities = [v for leg in self.legs for v in leg[1:3]]
            self.p_lo, self.p_hi = 0.0, 1.0 / max(velocities) if velocities else 0.0
            self.bottom = z_deep
            return
        top = max(float(model.tops[k]), z_deep)
        self.legs = model.segments(z_shallow, top) + model.segments(z_deep, top)
        v_top = float(model.velocity(k, top))
        self.turn = (v_top, float(model.g[k]))
        self.p_hi = 1.0 / max([v for leg in self.legs for v in leg[1:3]] + [v_top])
        bottom = model.bottoms[k]
        self.p_lo = 1.0 / float(model.velocity(k, bottom)) if np.isfinite(bottom) else 0.0
        self.top_k, self.v_k, self.g_k = (float(model.tops[k]), float(model.v[k]),
                                          float(model.g[k]))

    def offsets(self, p: np.ndarray) -> np.ndarray:
        """Offsets of the rays with the ray parameters p (float64)."""
        x = np.zeros_like(p)
        with np.errstate(divide="ignore", invalid="ignore"):
            for h, va, vb, _ in self.legs:
                ea = np.sqrt(np.maximum(1.0 - (p * va) ** 2, 0.0))
                eb = np.sqrt(np.maximum(1.0 - (p * vb) ** 2, 0.0))
                x = x + p * h * (va + vb) / (ea + eb)
            if self.turn is not None:
                va, g = self.turn
                x = x + 2.0 * np.sqrt(np.maximum(1.0 - (p * va) ** 2, 0.0)) / (p * g)
        return x

    def offset_time(self, p, exact: bool = False):
        x = t = mpmath.mpf(0) if exact else 0.0
        for leg in self.legs:
            dx, dt = _leg(p, *leg, exact)
            x, t = x + dx, t + dt
        if self.turn is not None:
            dx, dt = _turn(p, *self.turn, exact)
            x, t = x + 2 * dx, t + 2 * dt
        return x, t

    def deepest(self, p: float) -> float:
        """Depth of the deepest point of the ray with the ray parameter p."""
        if self.turn is None:
            return self.bottom
        return self.top_k + (1.0 / p - self.v_k) / self.g_k


def _illinois(residual, a, b, digits: int, scale):
    """Root of residual in the bracket [a, b] (Illinois method), in mpmath."""
    fa, fb = residual(a), residual(b)
    if fa == 0:
        return a
    if fb == 0:
        return b
    tolerance = mpmath.mpf(10) ** (10 - digits) * max(abs(scale), mpmath.mpf(1))
    side = 0
    for _ in range(20 * digits):
        m = (a * fb - b * fa) / (fb - fa)
        fm = residual(m)
        if abs(fm) <= tolerance:
            return m
        if (fm > 0) == (fb > 0):
            b, fb = m, fm
            if side == -1:
                fa /= 2
            side = -1
        else:
            a, fa = m, fm
            if side == 1:
                fb /= 2
            side = 1
    raise RuntimeError("The reference root did not converge.")


def _waves_along_interfaces(model: GradientModel, z1: float, z2: float):
    """Each path that runs along an interface: (row, velocity v_i, legs).

    The path runs along interface j just above or just below it, at the
    velocity v_i of that side. The legs from both endpoints to the interface
    have the ray parameter 1/v_i, so every velocity on them must be smaller
    than v_i; only the end at the interface may reach it. The list includes
    paths that are never the earliest, for example along an interface with a
    gradient that increases the velocity away from it: every path is a
    possible path, so the earliest of all candidates stays exact.
    """
    out = []
    for j in range(1, len(model.tops)):
        depth = float(model.tops[j])
        for side in (j - 1, j):
            v_i = float(model.velocity(side, depth))
            legs = []
            for z in (z1, z2):
                parts = model.segments(min(z, depth), max(z, depth))
                if not parts:
                    continue
                ends = [v for part in parts for v in part[1:3]]
                at_interface, others = (ends[-1], ends[:-1]) if z < depth else (ends[0], ends[1:])
                if at_interface > v_i * (1 + 1e-12) or max(others) >= v_i * (1 - 1e-12):
                    break
                legs += parts
            else:
                out.append((j, v_i, legs))
    return out


def _scan(lo: float, hi: float, n: int = SCAN_POINTS) -> np.ndarray:
    """Points from lo to hi, dense near both ends, where an offset can grow without bound."""
    near = 10.0 ** -np.arange(8.0, 16.0)
    s = np.concatenate([near[::-1], 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, n)), 1.0 - near])
    return lo + (hi - lo) * np.unique(s)


def first_arrivals(model: GradientModel, z1: float, z2: float, offsets,
                   digits: int = REFERENCE_DIGITS):
    """Exact first-arrival times between the depths z1 and z2 at several offsets.

    The first arrival is the earliest of all paths between the endpoints. With
    no negative gradient, such a path is a ray of the direct wave, either
    without a turning point or with one below the deeper endpoint, or a path
    that runs along one interface (``_waves_along_interfaces``). All rays of
    the direct wave at an offset follow from a dense scan of the ray parameter
    in float64, and each root is refined in float64. The candidates within
    ``FIRST_MARGIN`` of the earliest are then computed again in mpmath, and
    the earliest of them is returned; the direct wave wins a tie.

    Returns, for each offset: the time, the branch (-1 for the direct wave,
    else the row of the interface of the path along it), the turning layer
    (-1 without a turning point), the depth of the deepest point of the path,
    and the time to the earliest candidate of another branch or turning layer
    (inf if there is none).
    """
    from scipy.optimize import brentq

    z_deep, z_shallow = max(z1, z2), min(z1, z2)
    families = [_Family(model, z_deep, z_shallow)]
    families += [_Family(model, z_deep, z_shallow, k)
                 for k in range(model.layer(z_deep), len(model.tops)) if model.g[k] > 0]
    families = [f for f in families if f.p_hi > f.p_lo]
    scans = []
    for family in families:
        p = _scan(family.p_lo, family.p_hi)
        scans.append((p, family.offsets(p)))
    waves = _waves_along_interfaces(model, z1, z2)
    flat = z_deep == z_shallow and model.g[model.layer(z_deep)] == 0.0
    v_flat = float(model.velocity_at(z_deep)) if flat else None
    results = []
    for target in np.asarray(offsets, dtype=float):
        # (time in float64, kind, data) of every candidate
        candidates = []
        if flat:
            candidates.append((target / v_flat, "flat", None))
        for family, (p, x) in zip(families, scans):
            f = x - target
            ok = ~np.isnan(f) & np.isfinite(x)
            for i in np.flatnonzero(ok[:-1] & ok[1:] & (np.sign(f[:-1]) != np.sign(f[1:]))):
                a, b = float(p[i]), float(p[i + 1])
                try:
                    root = a if f[i] == 0 else brentq(
                        lambda q: family.offset_time(q)[0] - target, a, b, xtol=1e-300,
                        rtol=4 * np.finfo(float).eps, maxiter=200)
                except ValueError:  # the scalar and the scan disagree in the last digit
                    root = a if abs(f[i]) < abs(f[i + 1]) else b
                candidates.append((family.offset_time(root)[1], "ray", (family, a, b, root)))
        for j, v_i, legs in waves:
            x_legs = t_legs = 0.0
            for leg in legs:
                dx, dt = _leg(1.0 / v_i, *leg, False)
                x_legs, t_legs = x_legs + dx, t_legs + dt
            if target >= x_legs * (1 - 1e-12):
                candidates.append((t_legs + (target - x_legs) / v_i, "wave", (j, v_i, legs)))
        if not candidates:
            results.append((np.nan, -1, -1, np.nan, np.inf))
            continue
        earliest = min(c[0] for c in candidates)
        exact = []
        with mpmath.workdps(digits):
            for t64, kind, data in candidates:
                if t64 > earliest * (1 + FIRST_MARGIN):
                    exact.append((t64, 0, -1, -1, np.nan))
                    continue
                if kind == "flat":
                    exact.append((mpmath.mpf(target) / mpmath.mpf(v_flat), 0, -1, -1, z_deep))
                elif kind == "ray":
                    family, a, b, root = data
                    mt = mpmath.mpf(target)

                    def residual(q, family=family, mt=mt):
                        return family.offset_time(q, exact=True)[0] - mt

                    near = [mpmath.mpf(root) * (1 - mpmath.mpf(1e-12)),
                            mpmath.mpf(root) * (1 + mpmath.mpf(1e-12))]
                    lo, hi = max(near[0], mpmath.mpf(a)), min(near[1], mpmath.mpf(b))
                    if residual(lo) * residual(hi) > 0:
                        lo, hi = mpmath.mpf(a), mpmath.mpf(b)
                    q = _illinois(residual, lo, hi, digits, mt)
                    layer = -1 if family.k is None else family.k
                    exact.append((family.offset_time(q, exact=True)[1], 0, -1, layer,
                                  family.deepest(float(q))))
                else:
                    j, v_i, legs = data
                    pm = 1 / mpmath.mpf(v_i)
                    x_legs = t_legs = mpmath.mpf(0)
                    for leg in legs:
                        dx, dt = _leg(pm, *leg, True)
                        x_legs, t_legs = x_legs + dx, t_legs + dt
                    exact.append((t_legs + (mpmath.mpf(target) - x_legs) * pm, 1, j, -1,
                                  max(z1, z2, float(model.tops[j]))))
            # earliest time; the direct wave (second key 0) wins a tie
            best = min(exact, key=lambda c: (c[0], c[1]))
            others = [c[0] for c in exact if (c[2], c[3]) != (best[2], best[3])]
            second = float(min(others) - best[0]) if others else np.inf
            results.append((float(best[0]), best[2], best[3], best[4], second))
    return [np.array(column) for column in zip(*results)]


# --------------------------------------------------------------------------
# Run information
# --------------------------------------------------------------------------

def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=REPOSITORY_ROOT, capture_output=True,
                             text=True, timeout=30, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def _script_path(path: str) -> str:
    path = Path(path).resolve()
    try:
        return path.relative_to(REPOSITORY_ROOT).as_posix()
    except ValueError:
        return path.name


def run_information(packages, **extra) -> dict:
    """Date, machine, Python, package versions and LayTracer revision of a run."""
    versions = {}
    for name in packages:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    status = _git("status", "--porcelain", "--untracked-files=no", "laytracer")
    return {
        "date": datetime.date.today().isoformat(),
        "laytracer_commit": _git("rev-parse", "--short", "HEAD"),
        "laytracer_modified": bool(status) if status is not None else None,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "versions": versions,
        "command": " ".join(["python", _script_path(sys.argv[0]), *sys.argv[1:]]),
        **extra,
    }


def write_json(data: dict, path: Path) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def configure_matplotlib() -> None:
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams.update({
        "figure.dpi": 100,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 10,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
    })
