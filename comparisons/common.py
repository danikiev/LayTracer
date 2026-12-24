"""Shared tools of the comparison scripts.

The scripts in this folder are run by hand. Each one writes the figures and
tables of one comparison page into ``docs/source/comparisons/<page>/``. The
documentation build only includes these stored results: it does not run the
scripts and does not need their packages.
"""

from __future__ import annotations

import datetime
import json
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
