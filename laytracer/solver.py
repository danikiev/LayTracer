r"""
Core two-point ray tracing solver using the dimensionless *q*-parameter.

Implements the method of :cite:t:`FangChen2019`:

*   Dimensionless ray parameter :math:`q` for numerical stability
*   Vectorised offset equation :math:`X(q)` and its derivatives
*   Asymptotic initial estimate (Section 2.2 of Fang and Chen, 2019)
*   Second-order Newton iteration (Section 2.3 of Fang and Chen, 2019)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import scipy.optimize as opt

from .model import normalize_phase, q_factor_key, velocity_key

_FLOAT_EPS = np.finfo(float).eps

# Relative tolerance of an offset at a junction, where the rays that turn in
# the next layer continue a family of rays without an edge.
_JUNCTION_RTOL = 1e-12

# Two arrivals have the same time if they differ by less than this part of it.  Their order is then
# fixed, so that a rounding error does not select one of them: the direct wave comes before a wave
# along an interface, and a deeper interface before a shallower one.  Of the rays of the direct
# wave, the one without a turning point, or the arc in the layer of both endpoints, comes first,
# then those that touch no caustic, and then the others.  In both groups, a ray that turns below
# both endpoints comes before one above them, and a nearer turning point before a farther one.
_TIE_RTOL = 1e-12

SOLVE_OUTPUTS = frozenset({
    "travel_times",
    "rays",
    "ray_parameters",
    "tstar",
    "spreading",
    "trans_product",
    "complex_coefficient_product",
    "diagnostics",
    "doffset_dray_parameter",
    "endpoint_cosines",
    "wavefront_curvatures",
    "endpoint_directions",
})

# Sampling of a curved ray path: at most one degree of ray angle between two
# points, and one point at this angle (rad) from each endpoint, so that the
# first and the last chord follow the end tangents within 1e-4 rad.
_ARC_ANGLE_STEP = math.radians(1.0)
_ARC_END_ANGLE = 1e-4


def _normalize_requested(requested):
    if requested is None:
        return None
    if isinstance(requested, str):
        requested = (requested,)

    normalized = frozenset(str(name) for name in requested)
    invalid = normalized - SOLVE_OUTPUTS
    if invalid:
        valid = ", ".join(sorted(SOLVE_OUTPUTS))
        invalid_str = ", ".join(sorted(invalid))
        raise ValueError(f"Invalid requested outputs: {invalid_str}. Valid outputs: {valid}")

    if "travel_times" not in normalized:
        raise ValueError("requested must include 'travel_times'")

    return normalized


def _psv_key_phase(phase: str) -> str:
    """Return the one-letter key used by P-SV coefficient dictionaries."""
    return "p" if normalize_phase(phase) == "P" else "s"


def _normalize_transcoef_method(method: str) -> str:
    """Return the canonical interface-coefficient convention.

    ``"angle"`` was historically accepted as an undocumented spelling for
    the unnormalised (standard Zoeppritz) convention.  Keeping the alias is
    important for existing callers while making invalid values explicit.
    """
    method = str(method).lower()
    if method == "angle":
        return "standard"
    if method not in {"standard", "normalized"}:
        raise ValueError(
            "transcoef_method must be 'standard', 'normalized', or the "
            "legacy alias 'angle'."
        )
    return method


# =======================================================================
#  Offset equation and derivatives
# =======================================================================

def _offset_from_s(
    q: float,
    h: np.ndarray,
    lmd: np.ndarray,
    s: np.ndarray,
) -> float:
    """Evaluate the offset with model-only terms already computed."""
    return float(np.sum(q * lmd * h / np.sqrt(1.0 + s * q * q)))


def offset(q: float, h: np.ndarray, lmd: np.ndarray) -> float:
    r"""Total horizontal range :math:`X(q)`.

    .. math::
        X(q) = \sum_{k=1}^{N}
               \frac{q\,\lambda_k\,h_k}
                    {\sqrt{1 + (1 - \lambda_k^2)\,q^2}}

    Parameters
    ----------
    q : float
        Dimensionless ray parameter.
    h : numpy.ndarray
        Layer thicknesses (m), shape ``(N,)``.
    lmd : numpy.ndarray
        Velocity ratios :math:`\lambda_k = v_k / v_{\max}`, shape ``(N,)``.

    Returns
    -------
    float
    """
    s = 1.0 - lmd * lmd          # (1 - lambda^2)
    return _offset_from_s(q, h, lmd, s)


def _offset_dq_from_s(
    q: float,
    h: np.ndarray,
    lmd: np.ndarray,
    s: np.ndarray,
) -> float:
    """Evaluate the first derivative with model-only terms precomputed."""
    return float(np.sum(lmd * h / (1.0 + s * q * q) ** 1.5))


def offset_dq(q: float, h: np.ndarray, lmd: np.ndarray) -> float:
    r"""First derivative :math:`\mathrm{d}X/\mathrm{d}q`.

    .. math::
        \frac{\mathrm{d}X}{\mathrm{d}q}
        = \sum_{k=1}^{N}
          \frac{\lambda_k\,h_k}
               {\bigl[1 + (1 - \lambda_k^2)\,q^2\bigr]^{3/2}}

    Parameters
    ----------
    q : float
        Dimensionless ray parameter.
    h : numpy.ndarray
        Layer thicknesses (m), shape ``(N,)``.
    lmd : numpy.ndarray
        Velocity ratios :math:`\lambda_k = v_k / v_{\max}`, shape ``(N,)``.

    Returns
    -------
    float
        :math:`\mathrm{d}X/\mathrm{d}q` (m), positive for :math:`q \ge 0`.
    """
    s = 1.0 - lmd * lmd
    return _offset_dq_from_s(q, h, lmd, s)


def _offset_dq2_from_s(
    q: float,
    h: np.ndarray,
    lmd: np.ndarray,
    s: np.ndarray,
) -> float:
    """Evaluate the second derivative with model-only terms precomputed."""
    return float(-3.0 * q * np.sum(s * lmd * h / (1.0 + s * q * q) ** 2.5))


def offset_dq2(q: float, h: np.ndarray, lmd: np.ndarray) -> float:
    r"""Second derivative :math:`\mathrm{d}^2X/\mathrm{d}q^2`.

    .. math::
        \frac{\mathrm{d}^2X}{\mathrm{d}q^2}
        = -3\,q\,\sum_{k=1}^{N}
          \frac{(1 - \lambda_k^2)\,\lambda_k\,h_k}
               {\bigl[1 + (1 - \lambda_k^2)\,q^2\bigr]^{5/2}}

    Parameters
    ----------
    q : float
        Dimensionless ray parameter.
    h : numpy.ndarray
        Layer thicknesses (m), shape ``(N,)``.
    lmd : numpy.ndarray
        Velocity ratios :math:`\lambda_k = v_k / v_{\max}`, shape ``(N,)``.

    Returns
    -------
    float
        :math:`\mathrm{d}^2X/\mathrm{d}q^2` (m), zero or negative for
        :math:`q \ge 0`.
    """
    s = 1.0 - lmd * lmd
    return _offset_dq2_from_s(q, h, lmd, s)


# =======================================================================
#  Parameter conversions
# =======================================================================

def q_from_p(p: float, vmax: float) -> float:
    r"""Convert horizontal slowness *p* to dimensionless parameter *q*.

    .. math:: q = \frac{p\,v_{\max}}{\sqrt{1 - p^2\,v_{\max}^2}}

    Parameters
    ----------
    p : float
        Horizontal slowness (s/m), with :math:`0 \le p\,v_{\max} < 1`.
    vmax : float
        Largest velocity along the path (m/s).

    Returns
    -------
    float
        Dimensionless ray parameter :math:`q \ge 0`.

    Notes
    -----
    Near grazing incidence, where :math:`p\,v_{\max} \to 1`, the difference
    :math:`1 - p^2 v_{\max}^2` cancels and the relative error of the result
    grows like :math:`\varepsilon\,q^2`.  For a solved ray, use the exact
    :attr:`RayResult.q` instead of converting its ray parameter.
    """
    pv = p * vmax
    return pv / np.sqrt(1.0 - pv * pv)


def p_from_q(q: float, vmax: float) -> float:
    r"""Convert dimensionless parameter *q* to horizontal slowness *p*.

    .. math:: p = \frac{q}{v_{\max}\,\sqrt{1 + q^2}}

    Parameters
    ----------
    q : float
        Dimensionless ray parameter, :math:`q \ge 0`.
    vmax : float
        Largest velocity along the path (m/s).

    Returns
    -------
    float
        Horizontal slowness (s/m), with :math:`0 \le p\,v_{\max} < 1` for
        finite *q*.
    """
    return q / (vmax * np.sqrt(1.0 + q * q))


def _criticality_margin(q: float) -> float:
    r"""Return :math:`1 - p\,v_{\max}` from *q* without cancellation.

    .. math::
        1 - p\,v_{\max} = 1 - \frac{q}{\sqrt{1 + q^2}}
        = \frac{1}{\sqrt{1 + q^2}\,\bigl(\sqrt{1 + q^2} + q\bigr)}

    A horizontal ray, :math:`q = \infty`, has a margin of zero.
    """
    if not math.isfinite(q):
        return 0.0
    root = math.sqrt(1.0 + q * q)
    return 1.0 / (root * (root + q))


# =======================================================================
#  Initial estimate
# =======================================================================

def initial_q(
    X_target: float,
    h: np.ndarray,
    lmd: np.ndarray,
) -> float:
    r"""Asymptotic initial estimate :math:`q_0` for the Newton iteration.

    Two linear asymptotes of :math:`X(q)`:

    *   **Near-field** (:math:`q\to 0`):
        :math:`X \approx m_0\,q`, where :math:`m_0 = \sum \lambda_k h_k`.

    *   **Far-field** (:math:`q\to\infty`):
        :math:`X \approx m_\infty q + b_\infty`, where
        :math:`m_\infty = \sum_{k:\,\lambda_k=1} h_k` and
        :math:`b_\infty = \sum_{k:\,\lambda_k<1}
        \frac{\lambda_k h_k}{\sqrt{1-\lambda_k^2}}`.

    The initial estimate is chosen as:

    *   :math:`q_0 = X / m_0` when :math:`X \le X^*` (near-field),
    *   :math:`q_0 = (X - b_\infty) / m_\infty` otherwise.

    where :math:`X^* = m_0\,q^*` and :math:`q^* = b_\infty/(m_0-m_\infty)`.

    Parameters
    ----------
    X_target : float
        Requested horizontal range :math:`X_R` (m).
    h : numpy.ndarray
        Layer thicknesses (m), shape ``(N,)``.
    lmd : numpy.ndarray
        Velocity ratios :math:`\lambda_k = v_k / v_{\max}`, shape ``(N,)``.

    Returns
    -------
    float
        Initial estimate :math:`q_0`, at least ``1e-10``.  If
        :math:`m_0` vanishes, the estimate is ``1.0``.
    """
    m0 = float(np.sum(lmd * h))  # near-field slope

    # The limit of np.isclose(lmd, 1.0, atol=1e-12), without its slower checks
    is_max = np.abs(lmd - 1.0) <= 1e-12 + 1e-5
    m_inf = float(np.sum(h[is_max])) if np.any(is_max) else 0.0

    not_max = ~is_max
    if np.any(not_max):
        b_inf = float(
            np.sum(lmd[not_max] * h[not_max] / np.sqrt(1.0 - lmd[not_max] ** 2))
        )
    else:
        b_inf = 0.0

    # Default: near-field
    if m0 < 1e-15:
        return 1.0
    q0 = X_target / m0

    # Switch to far-field if X_target is beyond the crossover
    if m_inf > 0 and m0 - m_inf > 1e-12:
        q_cross = b_inf / (m0 - m_inf)
        X_cross = m0 * q_cross
        if X_target > X_cross and m_inf > 1e-12:
            q0 = (X_target - b_inf) / m_inf

    return max(q0, 1e-10)


# =======================================================================
#  Second-order Newton iteration
# =======================================================================

def newton_step(
    q_i: float,
    X_target: float,
    h: np.ndarray,
    lmd: np.ndarray,
) -> tuple[float, float]:
    r"""One second-order (quadratic) Newton step.

    Solves the local quadratic approximation

    .. math::
        \tfrac{1}{2}\,X''(q_i)\,\Delta q^2
        + X'(q_i)\,\Delta q
        + \bigl[X(q_i) - X_R\bigr] = 0

    and selects, among the roots with :math:`q_i+\Delta q > 0`, the one that
    minimises :math:`|X(q_i+\Delta q)-X_R|`.
    With :math:`A = \tfrac{1}{2}X''(q_i)`, :math:`B = X'(q_i) > 0` and
    :math:`C = X(q_i) - X_R`, the roots are evaluated as :math:`C/Q` and
    :math:`Q/A` with :math:`Q = -\tfrac{1}{2}\bigl(B + \sqrt{B^2 - 4AC}\bigr)`,
    which keeps the small root accurate when :math:`4|AC| \ll B^2`.

    Parameters
    ----------
    q_i : float
        Current iterate.
    X_target : float
        Desired horizontal range.
    h, lmd : numpy.ndarray
        Layer thicknesses and velocity ratios.

    Returns
    -------
    q_new : float
        Updated iterate.
    X_new : float
        Offset at ``q_new``.
    """
    s = 1.0 - lmd * lmd
    return _newton_step_from_s(q_i, X_target, h, lmd, s)


def _newton_step_from_s(
    q_i: float,
    X_target: float,
    h: np.ndarray,
    lmd: np.ndarray,
    s: np.ndarray,
) -> tuple[float, float]:
    """Perform one quadratic update using cached model-only terms."""
    X_i = _offset_from_s(q_i, h, lmd, s)
    C = X_i - X_target
    B = _offset_dq_from_s(q_i, h, lmd, s)
    A = 0.5 * _offset_dq2_from_s(q_i, h, lmd, s)

    # Linear fallback
    if abs(A) < 1e-15:
        dq = -C / B if abs(B) > 1e-15 else 0.0
    else:
        disc = B * B - 4.0 * A * C
        if disc < 0:
            dq = -C / B if abs(B) > 1e-15 else 0.0
        else:
            # Cancellation-free roots: B = X'(q) > 0, so qq < 0 and the small
            # root C/qq stays accurate when 4|AC| << B^2.
            sd = math.sqrt(disc)
            qq = -0.5 * (B + sd)
            dq1 = C / qq
            dq2 = qq / A

            q1, q2 = q_i + dq1, q_i + dq2
            ok1, ok2 = q1 > 0, q2 > 0
            if ok1 and ok2:
                e1 = abs(_offset_from_s(q1, h, lmd, s) - X_target)
                e2 = abs(_offset_from_s(q2, h, lmd, s) - X_target)
                dq = dq1 if e1 <= e2 else dq2
            elif ok1:
                dq = dq1
            elif ok2:
                dq = dq2
            else:
                dq = -C / B if abs(B) > 1e-15 else 0.0

    q_new = q_i + dq
    if q_new <= 0:
        q_new = q_i * 0.5
    return q_new, _offset_from_s(q_new, h, lmd, s)


# =======================================================================
#  Result container
# =======================================================================

@dataclass(frozen=True)
class SolveDiagnostics:
    r"""Numerical certificate for one two-point solve.

    Attributes
    ----------
    converged : bool
        Whether the independently recomputed offset meets the tolerance.
        :func:`solve` raises :class:`RuntimeError` when it does not, so the
        diagnostics of a ray always have ``converged=True``.  It is *False*
        only where no ray exists; ``failure_reason`` then says why.
    method : str
        ``"q_newton"`` for the quadratic iteration, ``"q_brentq"`` for
        the safeguarded bracketed fallback, ``"head_wave"`` for the
        closed-form head wave, which has ``q`` infinite, ``"arc"`` for the
        closed-form arc between two endpoints in one layer with a velocity
        gradient, ``"turning"`` for a ray of the direct wave that turns in
        another layer, or ``"none"`` where no ray exists.
    iterations : int
        Number of quadratic Newton updates attempted.
    fallback_iterations : int
        Number of bracketed iterations, or zero when no fallback was used.
    initial_q, final_q : float
        Initial and accepted dimensionless ray parameters.  Both are
        infinite for a ray that turns in another layer
        (``method="turning"``), whose largest velocity is :math:`1/p`
        itself; its ``conditioning`` and ``criticality_margin`` are zero.
    initial_ray_parameter, ray_parameter : float
        Initial and accepted physical horizontal slownesses (s/m).
    signed_offset_residual, absolute_offset_residual : float
        Recomputed offset minus requested offset, and its magnitude (m).
    conditioning : float
        Dimensionless logarithmic slope ``abs(q / X * dX/dq)``.  The
        zero-offset limit is reported as one.
    criticality_margin : float
        ``1 - p * vmax``; values approaching zero indicate grazing
        propagation in the fastest traversed leg.  It is evaluated as
        ``1 / (sqrt(1 + q**2) * (sqrt(1 + q**2) + q))``, which keeps full
        precision as the margin approaches zero.
    failure_reason : str or None
        Why no ray exists, or *None*.  An S wave does not cross a layer
        without S velocity, such as a fluid.  In a model with velocity
        gradients, a ray of the itinerary does not exist beyond its largest
        offset, or where the arc between two endpoints in one layer leaves
        the layer.  The numerical fields are then NaN.  Failed solves of an
        existing ray raise instead.
    n_rays : int
        Number of rays of the itinerary between the two endpoints.  More than
        one exists only for the direct wave in a model with velocity
        gradients, where rays that turn in different layers, or on different
        pieces of one branch, can connect the same endpoints.  The returned
        ray is the earliest.  Zero where no ray exists.
    branch_edge_distance : float
        Offset distance (m) from the ray to the nearest edge of its family
        of rays, where zero-order ray theory fails.  An edge is a fold,
        where :math:`\partial X/\partial p = 0` and the rays touch a
        caustic, or an end of the family where the ray grazes an interface.
        Here the largest offset :math:`X_\infty` of an itinerary, and the
        offset at which an arc in one layer turns at the boundary of the
        layer, count as edges.  For the direct wave, the functions
        :func:`~laytracer.trace_rays` and
        :func:`~laytracer.trace_all_direct_rays` know its turning rays and
        do not count a junction where a turning ray continues the family
        smoothly, as at :math:`X_\infty` where the ray is horizontal at an
        endpoint and at no other point.  Infinite where the family has no
        edge, as in a model without velocity gradients, and for head waves.
        NaN where no ray exists.
    channel : bool
        Whether the endpoints of the direct wave lie in a low-velocity
        channel: one ray parameter turns a ray both above and below them, so
        that rays with more than one turning point, which are not traced,
        connect them at some offsets.  Set by :func:`~laytracer.trace_rays`
        and :func:`~laytracer.trace_all_direct_rays` for the direct wave and
        for the first arrival.
    """

    converged: bool
    method: str
    iterations: int
    initial_q: float
    final_q: float
    initial_ray_parameter: float
    ray_parameter: float
    signed_offset_residual: float
    absolute_offset_residual: float
    conditioning: float
    criticality_margin: float
    fallback_iterations: int = 0
    failure_reason: str | None = None
    n_rays: int = 1
    branch_edge_distance: float = math.inf
    channel: bool = False


@dataclass
class RayResult:
    r"""Result of a single two-point ray trace.

    Attributes
    ----------
    travel_time : float
        Total travel time (s).
    ray_path : numpy.ndarray or None
        Ray coordinates in the 2-D ray plane, shape ``(M, 2)``
        with columns ``[x, z]``.  *None* if not requested.
    ray_parameter : float or None
        Horizontal slowness *p* (s/m).
    tstar : float or None
        Attenuation operator :math:`t^*` (s), if requested.
    spreading : float or None
        Relative geometrical spreading factor :math:`\mathcal{L}`, if requested.
    trans_product : float or None
        Product of transmission-coefficient magnitudes along the ray,
        if requested.
    complex_coefficient_product : complex or None
        Signed/complex cumulative interface coefficient, if requested.
    diagnostics : SolveDiagnostics or None
        Numerical certificate, if requested.
    q : float or None
        Transformed ray parameter
        :math:`q = p\,v_{\max}/\sqrt{1 - p^2 v_{\max}^2}` of the solved ray.
        Leg cosines evaluated from *q* keep full precision near grazing
        incidence, where :math:`p\,v_{\max} \to 1`.  Infinite for a ray
        that turns in another layer.
    doffset_dray_parameter : float or None
        Derivative :math:`X_p = \partial X/\partial p` of the offset with
        respect to the ray parameter (m^2/s), if requested.
    endpoint_cosines : numpy.ndarray or None
        Cosines of the angle between the ray and the vertical at the source
        and at the receiver, shape ``(2,)``, if requested.
    wavefront_curvatures : numpy.ndarray or None
        Principal curvatures of the wavefront (1/m), shape ``(2, 2)``, if
        requested.  Row 0 is the source and row 1 the receiver; column 0 is
        the curvature in the ray plane and column 1 the curvature across
        it.  At each endpoint the wave comes from the other endpoint.
    endpoint_directions : numpy.ndarray or None
        Vertical direction of the ray at the source and at the receiver,
        shape ``(2,)``, if requested: +1 where the ray moves downward, -1
        where it moves upward, both in the direction from the source to the
        receiver, and 0 where it is horizontal.
    failure_reason : str or None
        Why no ray exists, or *None* for a ray.  Where no ray exists, the
        outputs are NaN and the ray path is empty.
    turning_depth : float or None
        Depth where the ray turns (m), or *None* for a ray without a turning
        point.
    """

    travel_time: float
    ray_path: np.ndarray | None
    ray_parameter: float | None
    tstar: float | None = None
    spreading: float | None = None
    trans_product: float | None = None
    complex_coefficient_product: complex | None = None
    diagnostics: SolveDiagnostics | None = None
    q: float | None = None
    doffset_dray_parameter: float | None = None
    endpoint_cosines: np.ndarray | None = None
    wavefront_curvatures: np.ndarray | None = None
    endpoint_directions: np.ndarray | None = None
    failure_reason: str | None = None
    turning_depth: float | None = None


def _segment_direction(segment: dict) -> float:
    """Return +1 for a downward segment and -1 for an upward one."""
    return 1.0 if segment["end_z"] >= segment["start_z"] else -1.0


def _outgoing_wave(
    segments: list[dict], interactions: list[dict],
) -> tuple[float, float, float] | None:
    """Return the velocity, direction and gradient at a receiver on the last interaction.

    A receiver on the interface of the last interaction has no leg after it,
    but the wave there is the outgoing one.  The direction is +1 downward and
    -1 upward, and the velocity gradient (1/s) is that of the layer of the
    outgoing wave.  Returns *None* if the path ends with a leg.
    """
    if not interactions or int(interactions[-1]["seg_idx"]) != len(segments) - 1:
        return None
    inter, seg = interactions[-1], segments[-1]
    direction = _segment_direction(seg)
    key = velocity_key(inter["out_phase"]).lower()
    if inter["type"] != "reflection":
        gradient = float(inter.get(f"{key}_gradient_beyond", 0.0))
        return float(inter[f"{key}_beyond"]), direction, gradient
    layer = -1 if direction > 0.0 else 0
    top, bottom = float(seg[key][layer]), float(seg.get(f"{key}_bottom", seg[key])[layer])
    return bottom if direction > 0.0 else top, -direction, (bottom - top) / float(seg["h"][layer])


def _endpoint_directions(segments: list[dict], interactions: list[dict]) -> np.ndarray:
    """Return +1 downward and -1 upward for the ray at the source and at the receiver."""
    outgoing = _outgoing_wave(segments, interactions)
    return np.array([
        _segment_direction(segments[0]),
        _segment_direction(segments[-1]) if outgoing is None else outgoing[1],
    ])


def _endpoint_velocities(
    segments: list[dict], interactions: list[dict],
) -> tuple[float, float]:
    """Return the phase velocities of the path at the source and at the receiver."""
    first_seg = segments[0]
    last_seg = segments[-1]
    first_down = first_seg["end_z"] >= first_seg["start_z"]
    last_down = last_seg["end_z"] >= last_seg["start_z"]
    outgoing = _outgoing_wave(segments, interactions)
    return (
        float(first_seg["v"][0 if first_down else -1]),
        float(last_seg["v"][-1 if last_down else 0]) if outgoing is None else outgoing[0],
    )


def _validate_dynamic_inputs(
    segments: list[dict],
    interactions: list[dict],
    need_tstar: bool,
    need_coefficients: bool,
) -> None:
    """Validate only properties needed by explicitly requested attributes."""
    if need_tstar:
        for seg in segments:
            q_values = seg.get(q_factor_key(seg["phase"]))
            if q_values is None:
                raise ValueError(
                    f"{q_factor_key(seg['phase']).upper()} is required when tstar is requested."
                )
            q_values = np.asarray(q_values, dtype=float)
            if np.any(~np.isfinite(q_values)) or np.any(q_values <= 0.0):
                raise ValueError("Requested tstar requires finite, positive Q values.")

    if not need_coefficients:
        return

    interacting_segments = {int(inter["seg_idx"]) for inter in interactions}
    for seg_i, seg in enumerate(segments):
        crosses_interface = len(seg["h"]) > 1 or seg_i in interacting_segments
        if not crosses_interface:
            continue
        rho = seg.get("rho")
        if rho is None:
            raise ValueError(
                "Rho is required when interface coefficients are requested."
            )
        rho = np.asarray(rho, dtype=float)
        if np.any(~np.isfinite(rho)) or np.any(rho <= 0.0):
            raise ValueError(
                "Requested interface coefficients require finite, positive density."
            )

    for inter in interactions:
        rho_beyond = float(inter.get("rho_beyond", 0.0))
        if not np.isfinite(rho_beyond) or rho_beyond <= 0.0:
            raise ValueError(
                "Rho is required on both sides of every requested interaction coefficient."
            )


# =======================================================================
#  Main solver
# =======================================================================

def solve(
    h: np.ndarray,
    v: np.ndarray,
    segments: list[dict],
    interactions: list[dict],
    epicentral_dist: float,
    z_src: float,
    z_rcv: float,
    requested=None,
    return_ray_path: bool = True,
    need_ray_parameter: bool = True,
    need_tstar: bool = False,
    need_spreading: bool = False,
    need_trans_product: bool = False,
    transcoef_method: str = "standard",
    tol: float = 1e-4,
    max_iter: int = 10,
    need_complex_coefficient_product: bool = False,
    need_diagnostics: bool = False,
    need_doffset_dray_parameter: bool = False,
    need_endpoint_cosines: bool = False,
    need_wavefront_curvatures: bool = False,
    need_endpoint_directions: bool = False,
) -> RayResult:
    r"""Solve the two-point ray tracing problem for an arbitrary path.

    Parameters
    ----------
    h : numpy.ndarray
        Concatenated layer thicknesses for the entire path (m).
    v : numpy.ndarray
        Concatenated phase velocities (Vp or Vs) for the entire path (m/s).
        In a layer with a velocity gradient, the velocity at its top.
    segments : list of dict
        Metadata for each logical monotonic segment (used for reconstruction).
        Dict keys: 'h', 'v', 'phase', 'start_z', 'end_z'.
        Interface coefficients also use 'vp', 'vs' and 'rho', and t* uses
        'qp' or 'qs'.  Layers with a velocity gradient also need
        'v_bottom', 'vp_bottom' and 'vs_bottom', the velocities at the
        bottom of each layer, and 'g', the gradient of the phase velocity
        (1/s).  A single layer may give 'v_limit', the largest velocity of
        its model layer (infinite by default), which bounds an arc that
        turns between the endpoints (see Notes).
    interactions : list of dict
        Metadata for interactions (reflections/refractions) impacting amplitude.
        Dict keys: 'type', 'depth', 'in_phase', 'out_phase', 'seg_idx'.
        Interface coefficients also use 'vp_beyond', 'vs_beyond' and
        'rho_beyond'.  An interaction occurs at the end of the segment
        given by 'seg_idx'.  At a receiver on the interface of the last
        interaction, the spreading and the wavefront outputs use the
        velocities of the outgoing wave from the same keys, and its
        gradient from 'vp_gradient_beyond' or 'vs_gradient_beyond'
        (zero by default).
    epicentral_dist : float
        Horizontal source-receiver distance :math:`X_R` (m).
    z_src, z_rcv : float
        Source and receiver depths (m, positive downward).  They locate the
        endpoints of the returned ray path.
    requested : collection of str, optional
        Outputs to compute: ``travel_times``, ``rays``, ``ray_parameters``,
        ``tstar``, ``spreading``, ``trans_product``,
        ``complex_coefficient_product``, ``diagnostics``,
        ``doffset_dray_parameter``, ``endpoint_cosines``,
        ``wavefront_curvatures`` and ``endpoint_directions``.  The set must
        include ``travel_times``.  When given, it overrides the boolean
        flags below.
    return_ray_path : bool
        Return the ray path.
    need_ray_parameter : bool
        Return the horizontal slowness *p*.
    need_tstar : bool
        Compute the attenuation operator :math:`t^*`.  Requires finite,
        positive Q values in the segments.
    need_spreading : bool
        Compute the relative geometrical spreading.
    need_trans_product : bool
        Compute the product of interface-coefficient magnitudes.  Requires
        finite, positive densities on both sides of every interface crossed.
    transcoef_method : str
        ``'standard'`` (Zoeppritz) or ``'normalized'`` (energy-flux
        normalized) interface coefficients.  The legacy spelling ``'angle'``
        is an alias for ``'standard'``.
    tol : float
        Absolute tolerance on the offset :math:`|X(q) - X_R|` (m) that ends
        the quadratic iteration.  The independent recheck of the final ray
        accepts a residual up to ``max(tol, 64 * eps * max(X_R, 1 m))``,
        where ``eps`` is the machine epsilon.
    max_iter : int
        Maximum number of quadratic Newton updates before the bracketed
        Brent fallback.
    need_complex_coefficient_product : bool
        Compute the signed or complex product of interface coefficients.
    need_diagnostics : bool
        Return a :class:`SolveDiagnostics` record.
    need_doffset_dray_parameter : bool
        Return :math:`X_p = \partial X/\partial p` (m^2/s).
    need_endpoint_cosines : bool
        Return the cosines of the angle between the ray and the vertical at
        the source and at the receiver.
    need_wavefront_curvatures : bool
        Return the principal curvatures of the wavefront at the source and
        at the receiver (see Notes).
    need_endpoint_directions : bool
        Return the vertical direction of the ray at the source and at the
        receiver: +1 downward, -1 upward, 0 horizontal.

    Returns
    -------
    RayResult
        The solved ray.  Outputs that were not requested are *None*.  Where
        no ray exists, the outputs are NaN, the ray path is empty and
        ``failure_reason`` says why.

    Raises
    ------
    ValueError
        If *requested* or *transcoef_method* is invalid, if *epicentral_dist*
        is negative or NaN, if Q values or densities required by a requested
        output are missing or invalid, or if a velocity gradient makes the
        velocity zero or negative on the path.
    RuntimeError
        If the root in *q* cannot be bracketed, or if the recomputed offset
        misses the tolerance.

    Notes
    -----
    In a layer with the velocity gradient :math:`g`, the velocity is linear
    in depth, and each leg has closed forms without division by :math:`g`
    (see the methodology).  Without a constant layer at the largest velocity
    of the path, the offset has an upper limit :math:`X_\infty`; beyond it,
    the ray of the itinerary would turn, and no ray is returned.  Between two
    endpoints in one gradient layer, the ray is an arc of a circle, which
    can turn between them.  It must not leave its layer: if it turns, the
    velocity :math:`1/p` at its turning point must not exceed 'v_limit'.

    At an endpoint with the velocity :math:`v_e` and the cosine :math:`c_e`,
    the wavefront of a wave that comes from the other endpoint has the
    principal curvatures

    .. math::

       \kappa_{\mathrm{in}} = \frac{v_e}{c_e^2\,X_p}, \qquad
       \kappa_{\mathrm{out}} = \frac{p\,v_e}{X}

    in the ray plane and across it.  :math:`X_p` and the cosines are
    evaluated from *q*, without cancellation near grazing incidence.  A
    vertical ray has :math:`X_p = \sum_k h_k v_k`, and both curvatures equal
    :math:`v_e / X_p`.  At a receiver on the interface of the last
    interaction, :math:`v_e` and :math:`c_e` are those of the outgoing wave;
    if that wave is evanescent, the outputs with :math:`c_e` are NaN.
    """
    if not epicentral_dist >= 0.0:
        raise ValueError(f"epicentral_dist must not be negative or NaN, got {epicentral_dist}.")
    requested = _normalize_requested(requested)
    if requested is not None:
        return_ray_path = "rays" in requested
        need_ray_parameter = "ray_parameters" in requested
        need_tstar = "tstar" in requested
        need_spreading = "spreading" in requested
        need_trans_product = "trans_product" in requested
        need_complex_coefficient_product = "complex_coefficient_product" in requested
        need_diagnostics = "diagnostics" in requested
        need_doffset_dray_parameter = "doffset_dray_parameter" in requested
        need_endpoint_cosines = "endpoint_cosines" in requested
        need_wavefront_curvatures = "wavefront_curvatures" in requested
        need_endpoint_directions = "endpoint_directions" in requested

    need_coefficients = need_trans_product or need_complex_coefficient_product
    need_wavefront = (
        need_doffset_dray_parameter or need_endpoint_cosines or need_wavefront_curvatures
    )
    if need_coefficients:
        transcoef_method = _normalize_transcoef_method(transcoef_method)
    needs = _Needs(
        ray_path=return_ray_path,
        ray_parameter=need_ray_parameter,
        tstar=need_tstar,
        spreading=need_spreading,
        trans_product=need_trans_product,
        complex_product=need_complex_coefficient_product,
        diagnostics=need_diagnostics,
        doffset=need_doffset_dray_parameter,
        cosines=need_endpoint_cosines,
        curvatures=need_wavefront_curvatures,
        directions=need_endpoint_directions,
    )
    if not np.all(v) and any(
        np.any((np.asarray(seg["v"]) == 0.0) & (np.asarray(seg.get("g", 0.0)) == 0.0))
        for seg in segments
    ):
        return _no_ray("No S wave crosses a layer without S velocity, such as a fluid.", needs)
    if need_tstar or need_coefficients:
        _validate_dynamic_inputs(
            segments,
            interactions,
            need_tstar=need_tstar,
            need_coefficients=need_coefficients,
        )

    has_gradient = any("g" in seg and np.any(seg["g"]) for seg in segments)
    if not has_gradient and "g" in segments[-1]:
        # A converted wave at a receiver on the last interaction can have one.
        outgoing = _outgoing_wave(segments, interactions)
        has_gradient = outgoing is not None and outgoing[2] != 0.0
    if has_gradient:
        return _solve_gradient(
            np.asarray(h, dtype=np.float64),
            segments,
            interactions,
            float(epicentral_dist),
            float(z_src),
            float(z_rcv),
            needs,
            transcoef_method,
            tol,
            max_iter,
        )

    N = len(h)
    directions_val = (
        _endpoint_directions(segments, interactions) if need_endpoint_directions else None
    )

    # -- Vertical / zero-offset ray --
    if epicentral_dist < 1e-10:
        tt = float(np.sum(h / v))
        pts = None
        if return_ray_path:
            pts_list = [[0.0, z_src]]
            for seg in segments:
                if len(seg["h"]) > 0:
                    pts_list.append([0.0, seg["end_z"]])
            pts = np.array(pts_list)

        tstar = None
        trans_prod_val = 1.0 if need_trans_product else None
        complex_prod_val = 1.0 + 0.0j if need_complex_coefficient_product else None
        spreading_val = None
        
        if need_tstar or need_spreading or need_coefficients:
            # Use the p -> 0 limit of the direct-wave spreading expression.
            # For a layered vertical ray this reduces to sum(h_k * v_k), i.e.
            # Vrms^2 * travel time along the traversed path.
            tstar_val = 0.0
            spreading_val = float(np.sum(h * v)) if need_spreading else None
            
            # Since p=0 for vertical ray
            p_vert = 0.0
                                   
            for seg_i, seg in enumerate(segments):
                ph = seg["phase"]
                q_key = q_factor_key(ph)
                if need_tstar:
                    tstar_val += np.sum(seg["h"] / seg["v"] / seg[q_key])

                if need_coefficients:
                    n_lay = len(seg["h"])
                    z_start = seg["start_z"]
                    z_end = seg["end_z"]
                    going_down = z_end >= z_start
                    range_k = range(n_lay) if going_down else range(n_lay - 1, -1, -1)

                    for k in range_k:
                        has_next_layer = (k < n_lay - 1) if going_down else (k > 0)
                        if has_next_layer:
                            k_next = (k + 1) if going_down else (k - 1)
                            coeff = _calc_intra_transmission(
                                p_vert, k, k_next, seg, transcoef_method,
                                magnitude=False,
                            )
                            if need_trans_product:
                                trans_prod_val *= abs(coeff)
                            if need_complex_coefficient_product:
                                complex_prod_val *= coeff

                    for inter in interactions:
                        if inter["seg_idx"] == seg_i:
                            coeff = _calc_interaction_coeff(
                                p_vert, inter, segments, seg_i, transcoef_method,
                                magnitude=False,
                            )
                            if need_trans_product:
                                trans_prod_val *= abs(coeff)
                            if need_complex_coefficient_product:
                                complex_prod_val *= coeff

            tstar = float(tstar_val) if need_tstar else None

        dXdp_val = cosines_val = curvatures_val = None
        if need_wavefront:
            # p -> 0 limits: X_p = sum(h_k * v_k), and p * v_e / X -> v_e / X_p.
            dXdp_val = float(np.sum(h * v))
            v_ends = np.array(_endpoint_velocities(segments, interactions))
            cosines_val = np.ones(2)
            curvatures_val = np.column_stack((v_ends / dXdp_val, v_ends / dXdp_val))

        diagnostics = SolveDiagnostics(
            converged=True,
            method="q_newton",
            iterations=0,
            initial_q=0.0,
            final_q=0.0,
            initial_ray_parameter=0.0,
            ray_parameter=0.0,
            signed_offset_residual=0.0,
            absolute_offset_residual=0.0,
            conditioning=1.0,
            criticality_margin=1.0,
        ) if need_diagnostics else None

        return RayResult(
            travel_time=tt,
            ray_path=pts,
            ray_parameter=0.0 if need_ray_parameter else None,
            tstar=tstar,
            spreading=spreading_val,
            trans_product=trans_prod_val,
            complex_coefficient_product=complex_prod_val,
            diagnostics=diagnostics,
            q=0.0,
            doffset_dray_parameter=dXdp_val if need_doffset_dray_parameter else None,
            endpoint_cosines=cosines_val if need_endpoint_cosines else None,
            wavefront_curvatures=curvatures_val if need_wavefront_curvatures else None,
            endpoint_directions=directions_val,
        )

    # -- Same-layer (direct line) --
    if N == 1 and not interactions:
        # Simple straight line in one uniform block
        # dZ is total vertical distance traversed
        dz = np.sum(h) 
        dist = np.sqrt(epicentral_dist ** 2 + dz ** 2)
        tt = dist / v[0]
        p = epicentral_dist / (v[0] * dist)
        pts = np.array([[0.0, z_src], [epicentral_dist, z_rcv]]) if return_ray_path else None

        tstar = None
        trans_prod = None
        complex_prod = None
        spreading = None
        if need_tstar or need_spreading or need_coefficients:
             seg = segments[0]
             q_key = q_factor_key(seg["phase"])
             if need_tstar:
                 tstar = tt / seg[q_key][0]
             if need_spreading:
                 spreading = dist * v[-1]
             if need_trans_product:
                 trans_prod = 1.0
             if need_complex_coefficient_product:
                 complex_prod = 1.0 + 0.0j

        dXdp_val = cosines_val = curvatures_val = None
        if need_wavefront:
            # A straight ray of length R: c = dz / R, X_p = v R / c^2 and both
            # curvatures equal 1 / R.
            cos_ray = dz / dist
            dXdp_val = float(v[0] * dist / cos_ray**2)
            cosines_val = np.full(2, cos_ray)
            curvatures_val = np.full((2, 2), 1.0 / dist)

        # q = tan(theta) of the straight leg; q_from_p(p) would cancel near grazing
        q_direct = float(epicentral_dist / dz) if dz > 0.0 else np.inf
        diagnostics = SolveDiagnostics(
            converged=True,
            method="q_newton",
            iterations=0,
            initial_q=float(q_direct),
            final_q=float(q_direct),
            initial_ray_parameter=float(p),
            ray_parameter=float(p),
            signed_offset_residual=0.0,
            absolute_offset_residual=0.0,
            conditioning=0.0 if not np.isfinite(q_direct) else 1.0,
            criticality_margin=_criticality_margin(q_direct),
        ) if need_diagnostics else None

        return RayResult(
            travel_time=tt,
            ray_path=pts,
            ray_parameter=p if need_ray_parameter else None,
            tstar=tstar,
            spreading=spreading,
            trans_product=trans_prod,
            complex_coefficient_product=complex_prod,
            diagnostics=diagnostics,
            q=float(q_direct),
            doffset_dray_parameter=dXdp_val if need_doffset_dray_parameter else None,
            endpoint_cosines=cosines_val if need_endpoint_cosines else None,
            wavefront_curvatures=curvatures_val if need_wavefront_curvatures else None,
            endpoint_directions=directions_val,
        )

    # -- General multi-layer case --
    vmax = float(np.max(v))
    lmd = v / vmax
    offset_s = 1.0 - lmd * lmd

    # 1. Initial estimate
    q = initial_q(epicentral_dist, h, lmd)
    q_initial = float(q) if need_diagnostics else None

    # 2. Newton iteration
    converged = False
    iterations = 0
    for iterations in range(1, max_iter + 1):
        q, X_new = _newton_step_from_s(
            q, epicentral_dist, h, lmd, offset_s
        )
        if not math.isfinite(q) or q <= 0.0 or not math.isfinite(X_new):
            break
        if abs(X_new - epicentral_dist) < tol:
            converged = True
            break

    # 3. Safeguarded fallback.  X(q) is monotone and X(0)=0, while the
    # fastest traversed leg guarantees X(q)->infinity as q->infinity.
    method = "q_newton" if need_diagnostics else None
    fallback_iterations = 0
    if not converged:
        if need_diagnostics:
            method = "q_brentq"

        def _signed_residual(qq):
            return _offset_from_s(qq, h, lmd, offset_s) - epicentral_dist

        q_hi = max(1.0, float(q) if math.isfinite(q) and q > 0.0 else 1.0)
        for _ in range(128):
            f_hi = _signed_residual(q_hi)
            if math.isfinite(f_hi) and f_hi >= 0.0:
                break
            q_hi *= 2.0
        else:
            raise RuntimeError("Could not bracket the transformed ray-parameter root.")

        if f_hi == 0.0:
            q = q_hi
        else:
            # The tiny xtol leaves the relative tolerance, also for a small root.
            q, fallback_result = opt.brentq(
                _signed_residual,
                0.0,
                q_hi,
                xtol=np.finfo(float).tiny,
                rtol=4.0 * _FLOAT_EPS,
                maxiter=200,
                full_output=True,
                disp=False,
            )
            fallback_iterations = int(fallback_result.iterations)

    # 4. Convert to ray parameter
    p = p_from_q(q, vmax)
    signed_residual = _offset_from_s(q, h, lmd, offset_s) - epicentral_dist
    roundoff_tol = 64.0 * _FLOAT_EPS * (
        epicentral_dist if epicentral_dist > 1.0 else 1.0
    )
    verification_tol = tol if tol >= roundoff_tol else roundoff_tol
    if not math.isfinite(signed_residual) or abs(signed_residual) > verification_tol:
        raise RuntimeError(
            "Two-point ray solve did not meet the requested offset tolerance: "
            f"residual={signed_residual:.6g} m, tolerance={verification_tol:.6g} m."
        )

    diagnostics = None
    if need_diagnostics:
        conditioning = abs(
            q * _offset_dq_from_s(q, h, lmd, offset_s) / epicentral_dist
        )
        diagnostics = SolveDiagnostics(
            converged=True,
            method=method,
            iterations=iterations,
            initial_q=q_initial,
            final_q=float(q),
            initial_ray_parameter=float(p_from_q(q_initial, vmax)),
            ray_parameter=float(p),
            signed_offset_residual=float(signed_residual),
            absolute_offset_residual=float(abs(signed_residual)),
            conditioning=float(conditioning),
            criticality_margin=_criticality_margin(float(q)),
            fallback_iterations=fallback_iterations,
        )

    # -- Propagate ray --
    tt = 0.0
    tstar_val = 0.0
    trans_prod_val = 1.0 if need_trans_product else None
    complex_prod_val = 1.0 + 0.0j if need_complex_coefficient_product else None

    pts_list = [[0.0, z_src]] if return_ray_path else None
    x_cum = 0.0
    z_cum = z_src
    root_q = math.sqrt(1.0 + q * q)
    
    # We iterate over SEGMENTS to reconstruct the path logic
    # The solver treated 'h' and 'v' as one giant array.
    # We need to map back to the segments structure for Q and coordinates.
    
    for seg_i, seg in enumerate(segments):
        n_lay = len(seg["h"])
        seg_h = seg["h"]
        seg_v = seg["v"]
        
        # Amplitude stuff for this segment
        seg_q = seg[q_factor_key(seg["phase"])] if need_tstar else None
        # Determine direction for Z update
        start_z = seg["start_z"]
        end_z = seg["end_z"]
        going_down = end_z >= start_z
        
        # NOTE: segments["h"] is ordered top-to-bottom physically.
                
        range_k = range(n_lay) if going_down else range(n_lay - 1, -1, -1)
        
        for k in range_k:
                        
            val_v = seg_v[k]
            val_h = seg_h[k]
            
            # Evaluate the leg in q: sqrt(1/v^2 - p^2) cancels as p*vmax -> 1.
            # dx_k are the terms of X(q), so the path ends at the solved offset.
            lmd_k = val_v / vmax
            root_k = math.sqrt(1.0 + (1.0 - lmd_k * lmd_k) * q * q)
            dx_k = val_h * lmd_k * q / root_k
            dt_k = val_h * root_q / (val_v * root_k)
            
            tt += dt_k
            x_cum += dx_k
            
            # Update Z
            # If going down, z increases by h
            # If going up, z decreases by h
            dz = val_h if going_down else -val_h
            z_cum += dz
            
            if return_ray_path:
                pts_list.append([x_cum, z_cum])

            if need_tstar:
                tstar_val += dt_k / seg_q[k]
                
            # Transmission logic within the segment
            # This handles standard transmission across interfaces INSIDE the monotonic stack.
            # If we are traversing indices k -> k+1 (Down) or k -> k-1 (Up):
            # Interface is between them.
            if need_coefficients:
                # Identification of the interface
                has_next_layer = (k < n_lay - 1) if going_down else (k > 0)
                
                if has_next_layer:
                    # Index of the next layer
                    k_next = (k + 1) if going_down else (k - 1)
                    
                    coeff = _calc_intra_transmission(
                        p, k, k_next, seg, transcoef_method,
                        magnitude=False, q=q, vmax=vmax,
                    )
                    if need_trans_product:
                        trans_prod_val *= abs(coeff)
                    if need_complex_coefficient_product:
                        complex_prod_val *= coeff

        # -- Explicit Interaction at End of Segment --
        # Check if there is an interaction defined for this segment index
        if need_coefficients:
            # Find interaction where seg_idx == seg_i
            # (There should be at most one per segment end)
            for inter in interactions:
                if inter["seg_idx"] == seg_i:
                    coeff = _calc_interaction_coeff(
                        p, inter, segments, seg_i, transcoef_method,
                        magnitude=False, q=q, vmax=vmax,
                    )
                    if need_trans_product:
                        trans_prod_val *= abs(coeff)
                    if need_complex_coefficient_product:
                        complex_prod_val *= coeff

    pts = np.array(pts_list) if return_ray_path else None

    # -- Geometrical spreading and the wavefront at the endpoints --
    spreading_val = None
    dXdp_val = cosines_val = curvatures_val = None
    if need_spreading or need_wavefront:
        dXdq = offset_dq(q, h, lmd)
        # dq/dp = vmax / (1 - p^2 vmax^2)^1.5 = vmax (1 + q^2)^1.5, and the
        # source- and receiver-side cosines are taken from q, without cancellation.
        dqdp = vmax * root_q ** 3
        dXdp = dXdq * dqdp

        v_sourceside, v_receiverside = _endpoint_velocities(segments, interactions)

        cos_is = math.sqrt(1.0 + (1.0 - (v_sourceside / vmax) ** 2) * q * q) / root_q
        # Negative for an outgoing wave that is evanescent.
        square_ir = 1.0 + (1.0 - (v_receiverside / vmax) ** 2) * q * q
        cos_ir = math.sqrt(square_ir) / root_q if square_ir >= 0.0 else math.nan

        if need_spreading and abs(dXdp) > 0:
            # Relative geometrical spreading (Cerveny, 2001). For an almost
            # vertical ray, X / p tends to dX/dp and the cosines tend to 1.
            spreading_val = float(
                np.sqrt(epicentral_dist * abs(dXdp) * cos_is * cos_ir / p)
                if p > 1e-15 else abs(dXdp)
            )

        if need_wavefront:
            # Principal curvatures in and across the ray plane (see Notes).
            cosines_val = np.array([cos_is, cos_ir])
            curvatures_val = np.array([
                [v_sourceside / (cos_is * cos_is * dXdp), p * v_sourceside / epicentral_dist],
                [v_receiverside / (cos_ir * cos_ir * dXdp), p * v_receiverside / epicentral_dist],
            ])
            dXdp_val = float(dXdp)

    return RayResult(
        travel_time=tt,
        ray_path=pts,
        ray_parameter=p if need_ray_parameter else None,
        tstar=tstar_val if need_tstar else None,
        spreading=spreading_val,
        trans_product=trans_prod_val,
        complex_coefficient_product=complex_prod_val,
        diagnostics=diagnostics,
        q=float(q),
        doffset_dray_parameter=dXdp_val if need_doffset_dray_parameter else None,
        endpoint_cosines=cosines_val if need_endpoint_cosines else None,
        wavefront_curvatures=curvatures_val if need_wavefront_curvatures else None,
        endpoint_directions=directions_val,
    )


# =======================================================================
#  Layers with a linear velocity gradient
# =======================================================================

@dataclass(frozen=True)
class _Needs:
    """Outputs requested from the gradient solver."""

    ray_path: bool
    ray_parameter: bool
    tstar: bool
    spreading: bool
    trans_product: bool
    complex_product: bool
    diagnostics: bool
    doffset: bool
    cosines: bool
    curvatures: bool
    directions: bool


def _atanh_remainder(d: np.ndarray) -> np.ndarray:
    r"""Return :math:`\varphi(d) = (\operatorname{atanh} d - d)/d^3` without cancellation.

    For :math:`|d| < 0.1` the series :math:`\sum_k d^{2k}/(2k+3)` is summed up
    to :math:`d^{14}`; its remainder is below :math:`10^{-17}`.
    """
    d = np.asarray(d, dtype=np.float64)
    small = np.abs(d) < 0.1
    d2 = np.where(small, d * d, 0.0)
    series = np.zeros_like(d2)
    for k in range(7, -1, -1):
        series = series * d2 + 1.0 / (2 * k + 3)
    big = np.where(small, 0.5, d)
    return np.where(small, series, (np.arctanh(big) - big) / big**3)


def _gradient_leg_times(
    h: np.ndarray,
    va: np.ndarray,
    vb: np.ndarray,
    g: np.ndarray,
    ca: np.ndarray,
    cb: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Time and intercept time of legs with a linear velocity.

    A leg of thickness :math:`h` runs from the velocity :math:`v_a` at its
    top to :math:`v_b` at its bottom, with the gradient :math:`g` and the
    cosines :math:`c_a, c_b` of the ray angle at its ends.  With

    .. math::

       K = \frac{h\,(v_a + v_b)}{v_a^2 c_b + v_b^2 c_a}, \qquad d = g K,

    the time is :math:`T = K \operatorname{atanh}(d)/d = K\,(1 + d^2\varphi(d))`
    and the intercept time :math:`\tau = T - pX = K\,(c_a c_b + d^2\varphi(d))`,
    where :math:`\varphi(d) = (\operatorname{atanh} d - d)/d^3`.  This is
    Equation (A2) of :cite:t:`FangChen2019` without the division by
    :math:`g`; for :math:`g = 0` it gives :math:`T = h/(v c)` and
    :math:`\tau = h c / v`.
    """
    K = h * (va + vb) / (va * va * cb + vb * vb * ca)
    d = g * K
    d2phi = d * d * _atanh_remainder(d)
    return K * (1.0 + d2phi), K * (ca * cb + d2phi)


def _gradient_offset_terms(
    q: float,
    h: np.ndarray,
    la: np.ndarray,
    lb: np.ndarray,
    sa: np.ndarray,
    sb: np.ndarray,
    order: int = 0,
):
    r"""Offset :math:`X(q)` of legs with a linear velocity, and its derivatives.

    With :math:`R = \sqrt{1 + s\,q^2}` and :math:`s = 1 - \lambda^2` at the
    top (:math:`a`) and the bottom (:math:`b`) of each leg,

    .. math::

       X = \sum \frac{q\,h\,(\lambda_a + \lambda_b)}{R_a + R_b}, \qquad
       \frac{\mathrm{d}X}{\mathrm{d}q} =
       \sum \frac{h\,(\lambda_a + \lambda_b)}{R_a R_b\,(R_a + R_b)}.

    Returns :math:`X` for ``order=0``, :math:`\mathrm{d}X/\mathrm{d}q` for
    ``order=1`` and :math:`\mathrm{d}^2X/\mathrm{d}q^2` for ``order=2``.
    """
    ra = np.sqrt(1.0 + sa * q * q)
    rb = np.sqrt(1.0 + sb * q * q)
    lam = h * (la + lb)
    if order == 0:
        return float(np.sum(q * lam / (ra + rb)))
    denom = ra * rb * (ra + rb)
    if order == 1:
        return float(np.sum(lam / denom))
    ddenom = q * (
        sa * rb * (ra + rb) / ra + sb * ra * (ra + rb) / rb + sa * rb + sb * ra
    )
    return float(-np.sum(lam * ddenom / denom**2))


def _gradient_newton_step(
    q_i: float,
    X_target: float,
    h: np.ndarray,
    la: np.ndarray,
    lb: np.ndarray,
    sa: np.ndarray,
    sb: np.ndarray,
) -> tuple[float, float]:
    """One quadratic Newton step on the offset of legs with gradients.

    The same update as :func:`newton_step`, with the terms of
    :func:`_gradient_offset_terms`.
    """
    terms = (h, la, lb, sa, sb)
    C = _gradient_offset_terms(q_i, *terms) - X_target
    B = _gradient_offset_terms(q_i, *terms, order=1)
    A = 0.5 * _gradient_offset_terms(q_i, *terms, order=2)
    dq = -C / B if abs(B) > 1e-15 else 0.0
    disc = B * B - 4.0 * A * C
    if abs(A) >= 1e-15 and disc >= 0.0:
        qq = -0.5 * (B + math.sqrt(disc))
        candidates = [q_i + C / qq, q_i + qq / A]
        candidates = [q_new for q_new in candidates if q_new > 0.0]
        if candidates:
            dq = min(
                candidates,
                key=lambda q_new: abs(_gradient_offset_terms(q_new, *terms) - X_target),
            ) - q_i
    q_new = q_i + dq
    if q_new <= 0.0:
        q_new = q_i * 0.5
    return q_new, _gradient_offset_terms(q_new, *terms)


def _arc_points(
    x0: float,
    z0: float,
    psi0: float,
    psi1: float,
    p: float,
    g: float,
    at_start: bool,
    at_end: bool,
) -> list[list[float]]:
    r"""Points inside an arc of a ray in a layer with the gradient :math:`g`.

    :math:`\psi` is the angle of the ray from the downward vertical, with
    :math:`\sin\psi = p\,v` and :math:`\mathrm{d}\psi/\mathrm{d}s = p\,g`.
    From the point :math:`(x_0, z_0)` at :math:`\psi_0`, the arc reaches
    :math:`x = x_0 + (\cos\psi_0 - \cos\psi)/(p g)` and
    :math:`z = z_0 + (\sin\psi - \sin\psi_0)/(p g)`.  The points divide
    :math:`[\psi_0, \psi_1]` into steps of at most one degree.  With
    *at_start* or *at_end*, a point at 1e-4 rad from that end is added, so
    that the chord to the end follows its tangent within 1e-4 rad.  The
    ends themselves are not returned.
    """
    span = psi1 - psi0
    n_steps = max(1, math.ceil(abs(span) / _ARC_ANGLE_STEP))
    angles = list(psi0 + span * np.arange(1, n_steps) / n_steps)
    if abs(span) > 4.0 * _ARC_END_ANGLE:
        step = math.copysign(_ARC_END_ANGLE, span)
        if at_start:
            angles.insert(0, psi0 + step)
        if at_end:
            angles.append(psi1 - step)
    points = []
    for psi in angles:
        half = 0.5 * (psi - psi0)
        mean = 0.5 * (psi + psi0)
        chord = 2.0 * math.sin(half) / (p * g)
        points.append([x0 + chord * math.sin(mean), z0 + chord * math.cos(mean)])
    return points


def _no_ray(reason: str, needs: _Needs) -> RayResult:
    """Return the result of an itinerary without a ray: NaN outputs and an empty path."""
    diagnostics = SolveDiagnostics(
        converged=False,
        method="none",
        iterations=0,
        initial_q=np.nan,
        final_q=np.nan,
        initial_ray_parameter=np.nan,
        ray_parameter=np.nan,
        signed_offset_residual=np.nan,
        absolute_offset_residual=np.nan,
        conditioning=np.nan,
        criticality_margin=np.nan,
        failure_reason=reason,
        n_rays=0,
        branch_edge_distance=np.nan,
    ) if needs.diagnostics else None
    return RayResult(
        travel_time=np.nan,
        ray_path=np.empty((0, 2)) if needs.ray_path else None,
        ray_parameter=np.nan if needs.ray_parameter else None,
        tstar=np.nan if needs.tstar else None,
        spreading=np.nan if needs.spreading else None,
        trans_product=np.nan if needs.trans_product else None,
        complex_coefficient_product=complex(np.nan, 0.0) if needs.complex_product else None,
        diagnostics=diagnostics,
        q=np.nan,
        doffset_dray_parameter=np.nan if needs.doffset else None,
        endpoint_cosines=np.full(2, np.nan) if needs.cosines else None,
        wavefront_curvatures=np.full((2, 2), np.nan) if needs.curvatures else None,
        endpoint_directions=np.full(2, np.nan) if needs.directions else None,
        failure_reason=reason,
    )


def _segment_arrays(segments: list[dict], key: str) -> np.ndarray:
    """Concatenate one per-layer array of all segments."""
    return np.concatenate([np.asarray(seg[key], dtype=np.float64) for seg in segments])


def _tstar_factors(segments: list[dict]) -> np.ndarray:
    """Concatenate the quality factors of the phase of each segment."""
    return _segment_arrays(
        [{"q": seg[q_factor_key(seg["phase"])]} for seg in segments], "q"
    )


def _gradient_coefficients(
    p: float,
    segments: list[dict],
    interactions: list[dict],
    method: str,
    needs: _Needs,
    q: float | None,
    vmax: float | None,
) -> tuple[float | None, complex | None]:
    """Interface-coefficient products of a ray with gradient legs."""
    if not (needs.trans_product or needs.complex_product):
        return None, None
    magnitude, product = 1.0, 1.0 + 0.0j
    for seg_i, seg in enumerate(segments):
        n_lay = len(seg["h"])
        going_down = seg["end_z"] >= seg["start_z"]
        for k in range(n_lay - 1) if going_down else range(n_lay - 1, 0, -1):
            coeff = _calc_intra_transmission(
                p, k, k + 1 if going_down else k - 1, seg, method,
                magnitude=False, q=q, vmax=vmax,
            )
            magnitude *= abs(coeff)
            product *= coeff
        for inter in interactions:
            if inter["seg_idx"] == seg_i:
                coeff = _calc_interaction_coeff(
                    p, inter, segments, seg_i, method, magnitude=False, q=q, vmax=vmax
                )
                magnitude *= abs(coeff)
                product *= coeff
    return (
        float(magnitude) if needs.trans_product else None,
        complex(product) if needs.complex_product else None,
    )


def _solve_gradient(
    h: np.ndarray,
    segments: list[dict],
    interactions: list[dict],
    X: float,
    z_src: float,
    z_rcv: float,
    needs: _Needs,
    transcoef_method: str,
    tol: float,
    max_iter: int,
) -> RayResult:
    """Solve a ray whose legs include layers with a velocity gradient.

    Called by :func:`solve`; see its Notes.  The legs, in the order of
    *segments*, run from the velocity 'v' at their top to 'v_bottom' at
    their bottom.
    """
    v_top = _segment_arrays(segments, "v")
    v_bot = _segment_arrays(segments, "v_bottom")
    g = _segment_arrays(segments, "g")
    if not (np.all(v_top > 0.0) and np.all(v_bot > 0.0)):
        raise ValueError(
            "A velocity gradient makes the velocity zero or negative on the path of the ray."
        )
    if len(h) == 1 and X >= 1e-10 and not interactions:
        return _solve_arc(segments[0], X, z_src, z_rcv, needs)

    # Indices of the legs at the source and at the receiver, and whether
    # each endpoint is at the top (a) of its leg.
    sizes = [len(seg["h"]) for seg in segments]
    first_down = _segment_direction(segments[0]) > 0.0
    last_down = _segment_direction(segments[-1]) > 0.0
    i_src = 0 if first_down else sizes[0] - 1
    i_rcv = len(h) - 1 if last_down else len(h) - sizes[-1]
    outgoing = _outgoing_wave(segments, interactions)

    vmax = float(max(np.max(v_top), np.max(v_bot)))
    la, lb = v_top / vmax, v_bot / vmax
    sa, sb = (1.0 - la) * (1.0 + la), (1.0 - lb) * (1.0 + lb)
    terms = (h, la, lb, sa, sb)

    # The offset is bounded unless a constant layer has the largest velocity.
    flat = (sa == 0.0) & (sb == 0.0)
    limits = h * (la + lb) / np.where(flat, 1.0, np.sqrt(sa) + np.sqrt(sb))
    x_inf = np.inf if np.any(flat) else float(np.sum(limits))

    vertical = X < 1e-10
    if vertical:
        q, p, vmax = 0.0, 0.0, None
        diagnostics_fields = dict(
            method="q_newton", iterations=0, initial_q=0.0, final_q=0.0,
            initial_ray_parameter=0.0, ray_parameter=0.0, signed_offset_residual=0.0,
            absolute_offset_residual=0.0, conditioning=1.0, criticality_margin=1.0,
            # A lone leg belongs to the arcs of its layer (see _solve_arc).
            branch_edge_distance=(
                _arc_largest_offset(segments[0]) if len(h) == 1 and not interactions else x_inf
            ),
        )
        ca = cb = np.ones(len(h))
    else:
        if X >= x_inf:
            return _no_ray(
                f"No ray of this itinerary reaches the offset {X:.9g} m: without a "
                f"turning point, its largest offset is {x_inf:.9g} m.",
                needs,
            )

        # Initial estimate: the better of the near-field slope and the far-field
        # asymptote X = X_inf - C/q (bounded) or X = m_inf q + b_inf (unbounded).
        q_near = X / float(np.sum(0.5 * h * (la + lb)))
        if np.isfinite(x_inf):
            ends = (sa == 0.0) | (sb == 0.0)
            other_s = np.where(sa == 0.0, sb, sa)[ends]
            other_l = np.where(sa == 0.0, lb, la)[ends]
            q_far = float(np.sum(h[ends] * (other_l + 1.0) / other_s)) / (x_inf - X)
        else:
            b_inf = float(np.sum(limits[~flat]))
            q_far = (X - b_inf) / float(np.sum(h[flat])) if X > b_inf else q_near
        q = min(
            (q_near, q_far),
            key=lambda qq: abs(_gradient_offset_terms(qq, *terms) - X),
        )
        q_initial = q

        converged = False
        iterations = 0
        for iterations in range(1, max_iter + 1):
            q, X_new = _gradient_newton_step(q, X, *terms)
            if not math.isfinite(q) or q <= 0.0 or not math.isfinite(X_new):
                break
            if abs(X_new - X) < tol:
                converged = True
                break

        method = "q_newton"
        fallback_iterations = 0
        if not converged:
            method = "q_brentq"

            def _signed_residual(qq):
                return _gradient_offset_terms(qq, *terms) - X

            q_hi = max(1.0, float(q) if math.isfinite(q) and q > 0.0 else 1.0)
            for _ in range(256):
                f_hi = _signed_residual(q_hi)
                if math.isfinite(f_hi) and f_hi >= 0.0:
                    break
                q_hi *= 2.0
            else:
                if np.isfinite(x_inf):
                    return _no_ray(
                        f"No ray of this itinerary reaches the offset {X:.9g} m: it is "
                        f"within rounding of the largest offset {x_inf:.9g} m.",
                        needs,
                    )
                raise RuntimeError("Could not bracket the transformed ray-parameter root.")
            if f_hi == 0.0:
                q = q_hi
            else:
                q, fallback_result = opt.brentq(
                    _signed_residual, 0.0, q_hi, xtol=np.finfo(float).tiny,
                    rtol=4.0 * _FLOAT_EPS, maxiter=200, full_output=True, disp=False,
                )
                fallback_iterations = int(fallback_result.iterations)

        signed_residual = _gradient_offset_terms(q, *terms) - X
        roundoff_tol = 64.0 * _FLOAT_EPS * max(X, 1.0)
        if not math.isfinite(signed_residual) or abs(signed_residual) > max(tol, roundoff_tol):
            raise RuntimeError(
                "Two-point ray solve did not meet the requested offset tolerance: "
                f"residual={signed_residual:.6g} m, tolerance={max(tol, roundoff_tol):.6g} m."
            )
        root_q = math.sqrt(1.0 + q * q)
        p = q / (vmax * root_q)
        ra, rb = np.sqrt(1.0 + sa * q * q), np.sqrt(1.0 + sb * q * q)
        ca, cb = ra / root_q, rb / root_q
        diagnostics_fields = dict(
            method=method, iterations=iterations, initial_q=float(q_initial),
            final_q=float(q), initial_ray_parameter=float(p_from_q(q_initial, vmax)),
            ray_parameter=float(p), signed_offset_residual=float(signed_residual),
            absolute_offset_residual=float(abs(signed_residual)),
            conditioning=float(abs(q * _gradient_offset_terms(q, *terms, order=1) / X)),
            criticality_margin=_criticality_margin(float(q)),
            fallback_iterations=fallback_iterations,
            branch_edge_distance=x_inf - X,
        )

    dx = p * h * (v_top + v_bot) / (ca + cb)
    dt, _ = _gradient_leg_times(h, v_top, v_bot, g, ca, cb)
    tt = float(np.sum(dt))
    tstar_val = float(np.sum(dt / _tstar_factors(segments))) if needs.tstar else None

    # Ray path: straight in constant layers, sampled arcs in gradient layers.
    pts = None
    if needs.ray_path:
        pts_list = [[0.0, z_src]]
        x_cum, k0 = 0.0, 0
        for seg in segments:
            n_lay = len(seg["h"])
            going_down = seg["end_z"] >= seg["start_z"]
            sign = 1.0 if going_down else -1.0
            z_cum = seg["start_z"]
            for k in (range(n_lay) if going_down else range(n_lay - 1, -1, -1)):
                i = k0 + k
                if g[i] != 0.0 and p > 0.0:
                    c_in, v_in = (ca[i], v_top[i]) if going_down else (cb[i], v_bot[i])
                    c_out, v_out = (cb[i], v_bot[i]) if going_down else (ca[i], v_top[i])
                    pts_list.extend(_arc_points(
                        x_cum, z_cum,
                        math.atan2(p * v_in, sign * c_in), math.atan2(p * v_out, sign * c_out),
                        p, g[i], at_start=i == i_src, at_end=i == i_rcv,
                    ))
                x_cum += dx[i]
                z_cum += sign * h[i]
                pts_list.append([x_cum, z_cum])
            k0 += n_lay
        pts_list[-1] = [X, z_rcv]
        pts = np.array(pts_list)

    trans_val, complex_val = _gradient_coefficients(
        p, segments, interactions, transcoef_method, needs, None if vertical else q, vmax
    )

    # Spreading and the wavefront at the endpoints.
    xp_legs = h * (v_top + v_bot) / (ca * cb * (ca + cb))
    xp = float(np.sum(xp_legs))
    v_src = v_top[i_src] if first_down else v_bot[i_src]
    v_rcv = v_bot[i_rcv] if last_down else v_top[i_rcv]
    c_src = ca[i_src] if first_down else cb[i_src]
    c_rcv = cb[i_rcv] if last_down else ca[i_rcv]
    if outgoing is not None:
        v_rcv = outgoing[0]
        # Negative for an outgoing wave that is evanescent.
        square = 1.0 if vertical else (
            (1.0 + (1.0 - (v_rcv / vmax) ** 2) * q * q) / (1.0 + q * q)
        )
        c_rcv = math.sqrt(square) if square >= 0.0 else math.nan
    spreading_val = None
    if needs.spreading:
        spreading_val = xp if vertical else float(np.sqrt(X * xp * c_src * c_rcv / p))

    curvatures_val = None
    if needs.curvatures:
        rows = []
        for i, at_top, v_e in ((i_src, first_down, v_src), (i_rcv, not last_down, v_rcv)):
            # The wave arrives at the endpoint along its leg from the far end f.
            v_f, c_f, c_e = (v_bot[i], cb[i], ca[i]) if at_top else (v_top[i], ca[i], cb[i])
            slope = (v_e - v_f) / h[i]
            rest = float(np.sum(np.delete(xp_legs, i)))
            in_plane = (
                v_e * (c_f + c_e) * (1.0 - p * p * slope * rest * c_f)
                / (h[i] * (v_f + v_e) + rest * c_f * c_e * (c_f + c_e))
            )
            rows.append([in_plane, v_e / xp if vertical else p * v_e / X])
        if outgoing is not None:
            _, direction, slope = outgoing
            rows[1][0] = v_rcv / (c_rcv**2 * xp) - direction * p * p * v_rcv * slope / c_rcv
        curvatures_val = np.array(rows)

    diagnostics = SolveDiagnostics(converged=True, **diagnostics_fields) if needs.diagnostics else None
    return RayResult(
        travel_time=tt,
        ray_path=pts,
        ray_parameter=p if needs.ray_parameter else None,
        tstar=tstar_val,
        spreading=spreading_val,
        trans_product=trans_val,
        complex_coefficient_product=complex_val,
        diagnostics=diagnostics,
        q=float(q),
        doffset_dray_parameter=xp if needs.doffset else None,
        endpoint_cosines=np.array([c_src, c_rcv]) if needs.cosines else None,
        wavefront_curvatures=curvatures_val,
        endpoint_directions=(
            _endpoint_directions(segments, interactions) if needs.directions else None
        ),
    )


def _solve_arc(
    seg: dict,
    X: float,
    z_src: float,
    z_rcv: float,
    needs: _Needs,
) -> RayResult:
    r"""Ray between two endpoints in one layer with a velocity gradient.

    In :math:`v(z) = v_1 + g\,(z - z_1)` the ray is an arc of a circle.
    With the distance :math:`r = \sqrt{X^2 + \Delta z^2}`,
    :math:`\Delta z = z_2 - z_1` and
    :math:`W = \sqrt{v_1 v_2 + g^2 r^2/4}`,

    .. math::

       p = \frac{X}{r W}, \qquad
       T = \frac{r}{\sqrt{v_1 v_2}}\,\frac{\operatorname{asinh} s}{s}, \quad
       s = \frac{|g|\,r}{2\sqrt{v_1 v_2}}, \qquad
       \mathcal{L} = r W,

    and the signed cosines of the ray angle, positive downward, are
    :math:`c_1 = (g r^2 + 2 v_1 \Delta z)/(2 r W)` and
    :math:`c_2 = (2 v_2 \Delta z - g r^2)/(2 r W)`.  The arc turns between the
    endpoints if they have opposite signs.  Then
    :math:`X_p = r W/(c_1 c_2)` is negative.  The wavefronts are spheres, so
    both curvatures equal :math:`p\,v_e/X` at each endpoint.
    """
    g = float(seg["g"][0])
    going_down = seg["end_z"] >= seg["start_z"]
    v_top, v_bot = float(seg["v"][0]), float(seg["v_bottom"][0])
    v1, v2 = (v_top, v_bot) if going_down else (v_bot, v_top)
    dz = z_rcv - z_src
    r = math.hypot(X, dz)
    root12 = math.sqrt(v1 * v2)
    W = math.sqrt(v1 * v2 + 0.25 * (g * r) ** 2)
    p = X / (r * W)
    s = abs(g) * r / (2.0 * root12)
    tt = (r / root12) * (math.asinh(s) / s if s > 0.0 else 1.0)
    c1 = (g * r * r + 2.0 * v1 * dz) / (2.0 * r * W)
    c2 = (2.0 * v2 * dz - g * r * r) / (2.0 * r * W)

    turns = c1 * c2 < 0.0
    if turns and X > _arc_largest_offset(seg) * (1.0 + _JUNCTION_RTOL):
        return _no_ray(
            "No ray in the layer: the arc between the endpoints turns outside it.", needs
        )

    # q of the fastest point: the turning point, or the faster endpoint.
    if turns:
        q = np.inf
    else:
        c_fast = abs(c1) if v1 >= v2 else abs(c2)
        q = p * max(v1, v2) / c_fast if c_fast > 0.0 else np.inf
    xp = r * W / (c1 * c2) if c1 * c2 != 0.0 else np.inf

    pts = None
    if needs.ray_path:
        pts_list = [[0.0, z_src]]
        pts_list.extend(_arc_points(
            0.0, z_src, math.atan2(p * v1, c1), math.atan2(p * v2, c2),
            p, g, at_start=True, at_end=True,
        ))
        pts_list.append([X, z_rcv])
        pts = np.array(pts_list)

    tstar_val = None
    if needs.tstar:
        tstar_val = tt / float(np.asarray(seg[q_factor_key(seg["phase"])])[0])

    diagnostics = SolveDiagnostics(
        converged=True,
        method="arc",
        iterations=0,
        initial_q=float(q),
        final_q=float(q),
        initial_ray_parameter=float(p),
        ray_parameter=float(p),
        signed_offset_residual=0.0,
        absolute_offset_residual=0.0,
        conditioning=float(abs(p * xp / X) / (1.0 + q * q)) if math.isfinite(q) else 0.0,
        criticality_margin=_criticality_margin(float(q)),
        branch_edge_distance=max(_arc_largest_offset(seg) - X, 0.0),
    ) if needs.diagnostics else None

    return RayResult(
        travel_time=tt,
        ray_path=pts,
        ray_parameter=p if needs.ray_parameter else None,
        tstar=tstar_val,
        spreading=r * W if needs.spreading else None,
        trans_product=1.0 if needs.trans_product else None,
        complex_coefficient_product=1.0 + 0.0j if needs.complex_product else None,
        diagnostics=diagnostics,
        q=float(q),
        doffset_dray_parameter=xp if needs.doffset else None,
        endpoint_cosines=np.abs([c1, c2]) if needs.cosines else None,
        wavefront_curvatures=np.array([[p * v1 / X] * 2, [p * v2 / X] * 2])
        if needs.curvatures else None,
        endpoint_directions=np.sign([c1, c2]) if needs.directions else None,
        turning_depth=z_src + (1.0 / p - v1) / g if turns else None,
    )


def _arc_largest_offset(seg: dict) -> float:
    r"""Largest offset of the arcs between two endpoints in one gradient layer.

    The arc reaches it when it turns at the velocity :math:`v_l` = 'v_limit'
    of the boundary of the layer:
    :math:`(\sqrt{v_l^2 - v_1^2} + \sqrt{v_l^2 - v_2^2})/|g|`, with the
    velocities :math:`v_1, v_2` at the endpoints.  Infinite where the layer
    has no boundary on its faster side.
    """
    v_limit = float(seg.get("v_limit", np.inf))
    if not math.isfinite(v_limit):
        return math.inf
    v1, v2 = float(seg["v"][0]), float(seg["v_bottom"][0])
    return (
        math.sqrt((v_limit - v1) * (v_limit + v1)) + math.sqrt((v_limit - v2) * (v_limit + v2))
    ) / abs(float(seg["g"][0]))


# =======================================================================
#  Head waves
# =======================================================================

def _head_wave_times(
    depths: np.ndarray,
    velocities: np.ndarray,
    z_src: float,
    z_rcv: float,
    epicentral_dist: float,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Closed-form head-wave times along every model interface.

    A head wave runs along the interface at depth :math:`d` in the layer
    beyond it: the layer below :math:`d` if both endpoints are above it, and
    the layer above :math:`d` if both are below it.  With the thicknesses
    :math:`h_k` and velocities :math:`v_k` of the legs between the endpoints
    and the interface, and the velocity :math:`v_n` beyond it,

    .. math::

       T = \frac{X}{v_n} + \sum_k h_k \sqrt{\frac{1}{v_k^2} - \frac{1}{v_n^2}},
       \qquad
       X_{\mathrm{crit}} = \sum_k \frac{h_k v_k}{\sqrt{v_n^2 - v_k^2}}.

    The head wave exists if every leg is slower than :math:`v_n` and
    :math:`X \ge X_{\mathrm{crit}}`.  An endpoint on the interface has a leg
    of zero length.  If both endpoints are on it, the faster side is taken.
    A layer without thickness, from a repeated depth, carries no head wave.

    Parameters
    ----------
    depths : numpy.ndarray
        Layer-top depths (m, positive downward), shape ``(L,)``.  The first
        layer extends upward and the last downward without limit.
    velocities : numpy.ndarray
        Phase velocity of each layer (m/s), shape ``(L,)``.
    z_src, z_rcv : float
        Endpoint depths (m, positive downward).
    epicentral_dist : float
        Horizontal endpoint distance :math:`X` (m).

    Returns
    -------
    times : numpy.ndarray
        Head-wave time along the interface in each row ``1, ..., L - 1`` of
        *depths* (s), shape ``(L - 1,)``; ``inf`` where no head wave exists.
    glide_layers : numpy.ndarray of int
        Index of the layer that carries each head wave, shape ``(L - 1,)``.
    """
    depths = np.asarray(depths, dtype=np.float64)
    v = np.asarray(velocities, dtype=np.float64)
    rows = np.arange(1, len(depths))
    if rows.size == 0:
        return np.empty(0), np.empty(0, dtype=np.int64)

    tops = depths.copy()
    tops[0] = -np.inf
    bottoms = np.append(depths[1:], np.inf)
    # Endpoints above the interface: the head wave runs in the layer below it.
    below = _head_waves_below_endpoints(tops, bottoms, v, (z_src, z_rcv), epicentral_dist)
    # Endpoints below the interface: the same in the model turned upside down.
    above = _head_waves_below_endpoints(
        -bottoms[::-1], -tops[::-1], v[::-1], (-z_src, -z_rcv), epicentral_dist
    )[::-1]
    return np.minimum(below, above), np.where(above < below, rows - 1, rows)


def _head_waves_below_endpoints(
    tops: np.ndarray,
    bottoms: np.ndarray,
    v: np.ndarray,
    ends: tuple[float, float],
    epicentral_dist: float,
) -> np.ndarray:
    r"""Head-wave times along the interfaces below both endpoints.

    The interface in row ``j`` is the top of layer ``j``, and its head wave
    runs in that layer.  Returns the times for rows ``1, ..., L - 1``, with
    ``inf`` where no head wave exists.  Only the rows that pass these O(L)
    checks are summed: the layer below the interface must have a thickness
    and be faster than every leg, no leg may have zero velocity (S waves in
    a fluid), and the lower bound :math:`\sum_k h_k v_k / v_n` of
    :math:`X_{\mathrm{crit}}` must not exceed the offset.
    """
    depth_tolerance = 1e-9
    roundoff = 64.0 * _FLOAT_EPS * max(epicentral_dist, 1.0)
    # Leg length of both endpoints in each layer k above an interface below them.
    h = sum(np.clip(bottoms[:-1] - np.maximum(z, tops[:-1]), 0.0, None) for z in ends)
    legs = h > depth_tolerance
    h = np.where(legs, h, 0.0)
    v_legs = v[:-1]
    v_n = v[1:]
    fastest_leg = np.maximum.accumulate(np.where(legs, v_legs, 0.0))
    slowest_leg = np.minimum.accumulate(np.where(legs, v_legs, np.inf))
    candidates = np.flatnonzero(
        (max(ends) <= tops[1:] + depth_tolerance)
        & (bottoms[1:] - tops[1:] > depth_tolerance)
        & (v_n > fastest_leg)
        & (slowest_leg > 0.0)
        & (np.cumsum(h * v_legs) <= (epicentral_dist + roundoff) * v_n)
    )
    times = np.full(v_n.size, np.inf)
    if candidates.size == 0:
        return times

    # Rows: candidate interfaces; columns: the layers above the deepest of them.
    # The candidates are taken in blocks, because the arrays of all of them
    # would need about 1 GB for 5000 layers.
    block = max(1, 200_000 // (candidates[-1] + 1))
    for first in range(0, candidates.size, block):
        rows = candidates[first:first + block]
        n_columns = rows[-1] + 1
        v_k = v_legs[:n_columns]
        v_c = v_n[rows][:, None]
        above = np.arange(n_columns) <= rows[:, None]
        h_c = np.where(above, h[:n_columns], 0.0)
        on_leg = h_c > 0.0
        root = np.sqrt(np.where(on_leg, (v_c - v_k) * (v_c + v_k), 1.0))
        x_crit = np.sum(h_c * v_k / root, axis=1)
        intercept = np.sum(h_c * root / (np.where(on_leg, v_k, 1.0) * v_c), axis=1)
        exists = epicentral_dist >= x_crit - roundoff
        times[rows] = np.where(exists, epicentral_dist / v_c[:, 0] + intercept, np.inf)
    return times


@dataclass(frozen=True)
class _HeadWavePath:
    """Legs of a head wave, and the phase that runs along the interface.

    Attributes
    ----------
    phase : str
        Canonical phase of the wave along the interface.
    source_leg, receiver_leg : list of dict
        Segments of :func:`solve` from the source to the interface and from
        the interface to the receiver, in the order of the ray.  A leg goes
        only down or only up, and each of its segments has its own phase.
        An endpoint on the interface has no segments.
    sides : tuple of float
        For the source and the receiver, +1 above the interface and -1 below
        it.  An endpoint on the interface belongs to one of its sides.
    side_waves : tuple of tuple of float
        For the source and the receiver, the velocity (m/s) and the gradient
        (1/s) of the phase that meets the interface, or leaves it, at the
        interface on that side.
    interactions : list of dict
        Conversions on the receiver leg, as in :func:`solve`.
    """

    phase: str
    source_leg: list[dict]
    receiver_leg: list[dict]
    sides: tuple[float, float]
    side_waves: tuple[tuple[float, float], tuple[float, float]]
    interactions: list[dict]


def _in_ray_order(leg: list[dict], key: str) -> np.ndarray:
    """Concatenate one per-layer array of the segments of a leg, in the order of the ray."""
    step = int(_segment_direction(leg[0]))
    return np.concatenate([np.asarray(seg[key], dtype=np.float64)[::step] for seg in leg])


def _leg_velocities(leg: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Velocities where the ray enters and leaves each layer of a leg, and the gradients.

    The gradients are *None* for a leg in layers of constant velocity.
    """
    v_top = _in_ray_order(leg, "v")
    if not any("g" in seg and np.any(np.asarray(seg["g"]) != 0.0) for seg in leg):
        return v_top, v_top, None
    v_bottom, gradients = _in_ray_order(leg, "v_bottom"), _in_ray_order(leg, "g")
    if _segment_direction(leg[0]) > 0.0:
        return v_top, v_bottom, gradients
    return v_bottom, v_top, gradients


def _can_cross(v_a: np.ndarray, v_b: np.ndarray, v_n: float) -> np.ndarray:
    """Return which layers a leg of the wave with the velocity *v_n* along an interface can cross.

    The velocity in a layer is linear between *v_a* and *v_b*.  It can reach
    *v_n* only at one end, where the leg is horizontal, with the tolerance
    ``_TIE_RTOL``.  An S wave does not cross a fluid, where its velocity is 0.
    """
    slowest, fastest = np.minimum(v_a, v_b), np.maximum(v_a, v_b)
    return (slowest > 0.0) & (slowest < v_n) & (fastest <= v_n * (1.0 + _TIE_RTOL))


def _head_wave_exists(path: _HeadWavePath, glide_velocity: float, epicentral_dist: float) -> bool:
    r"""Return whether the head wave of *path* exists at the offset :math:`X`.

    The legs must be able to cross their layers with :math:`v_n`, the
    velocity along the interface (see :func:`_can_cross`), for the phase that
    the wave has there.  An endpoint without a leg of its own must not be
    faster than :math:`v_n` either.  The offset must reach
    :math:`X_{\mathrm{crit}}`, the offset of both legs at :math:`p = 1/v_n`.
    """
    v_n = glide_velocity
    x_crit = 0.0
    for end, leg in enumerate((path.source_leg, path.receiver_leg)):
        if not leg:
            if not 0.0 < path.side_waves[end][0] <= v_n:
                return False
            continue
        v_in, v_out, _ = _leg_velocities(leg)
        if not np.all(_can_cross(v_in, v_out, v_n)):
            return False
        c_in, c_out = (
            np.sqrt(np.maximum((v_n - v) * (v_n + v), 0.0)) / v_n for v in (v_in, v_out)
        )
        x_crit += float(np.sum(_in_ray_order(leg, "h") * (v_in + v_out) / (v_n * (c_in + c_out))))
    outgoing = _outgoing_wave(path.receiver_leg, path.interactions)
    if outgoing is not None and not 0.0 < outgoing[0] < v_n:
        return False
    return epicentral_dist >= x_crit - 64.0 * _FLOAT_EPS * max(epicentral_dist, 1.0)


def _solve_head_wave(
    path: _HeadWavePath,
    glide_velocity: float,
    glide_q: float | None,
    epicentral_dist: float,
    z_src: float,
    z_rcv: float,
    interface_depth: float,
    return_ray_path: bool = True,
    need_ray_parameter: bool = True,
    need_tstar: bool = False,
    need_spreading: bool = False,
    need_trans_product: bool = False,
    need_complex_coefficient_product: bool = False,
    need_diagnostics: bool = False,
    need_doffset_dray_parameter: bool = False,
    need_endpoint_cosines: bool = False,
    need_wavefront_curvatures: bool = False,
    need_endpoint_directions: bool = False,
) -> RayResult:
    r"""Trace a head wave in closed form.

    The ray meets the interface at the critical angle, runs the glide length
    :math:`L = X - X_{\mathrm{crit}}` along it at the velocity :math:`v_n`,
    and leaves it at the critical angle.  With :math:`p = 1/v_n`, the
    velocity :math:`v_k` of the phase that the wave has in a leg layer and
    :math:`r_k = \sqrt{(v_n - v_k)(v_n + v_k)} = v_n\cos\theta_k`, the
    layer adds :math:`h_k v_k / r_k` to the offset and
    :math:`h_k v_n / (v_k r_k)` to the time, so that

    .. math::

       T = \frac{X}{v_n} + \sum_k \frac{h_k r_k}{v_k v_n}, \qquad
       t^* = \sum_k \frac{h_k v_n}{v_k r_k Q_k} + \frac{L}{v_n Q_n}.

    A head wave is not a zero-order ray, so the spreading and the
    coefficient products are NaN.  All its rays have the same :math:`p`:
    :math:`X_p` is infinite, and the curvature of its front across the ray
    plane is :math:`p\,v_e/X`.  In the ray plane, the front is straight in a
    layer of constant velocity; at an endpoint in a layer with the gradient
    :math:`g_e`, its curvature is :math:`\pm p^2 v_e g_e/c_e`, with the plus
    sign above the interface.  The caller checks that the head wave exists
    (see :func:`_head_wave_times` and :func:`_head_wave_exists`).  A leg
    layer with a velocity gradient adds the offset and the intercept time of
    :func:`_gradient_leg_times` at :math:`p = 1/v_n`.

    Parameters
    ----------
    path : _HeadWavePath
        The legs, with keys 'h', 'v', 'phase', 'start_z', 'end_z' and, for
        t*, 'qp' or 'qs' in each segment.  Segments with velocity gradients
        also have 'v_bottom' and 'g', as in :func:`solve`.
    glide_velocity : float
        Velocity :math:`v_n` of the wave along the interface (m/s): the
        larger velocity of its phase at the interface (see
        :func:`~laytracer.turning.interface_glide`).  A leg can reach it
        only at single depths.
    glide_q : float or None
        Quality factor :math:`Q_n` of the layer that carries the wave,
        needed for t*.
    epicentral_dist : float
        Horizontal source-receiver distance :math:`X` (m).
    z_src, z_rcv : float
        Source and receiver depths (m, positive downward).
    interface_depth : float
        Depth of the interface (m, positive downward).
    return_ray_path, need_ray_parameter, need_tstar : bool
        Outputs to compute, as in :func:`solve`.
    need_spreading, need_trans_product, need_complex_coefficient_product : bool
        Outputs returned as NaN.
    need_diagnostics : bool
        Return a :class:`SolveDiagnostics` record with ``method="head_wave"``.
    need_doffset_dray_parameter, need_endpoint_cosines, need_wavefront_curvatures : bool
        Wavefront outputs, as in :func:`solve`.  An endpoint on the interface
        has no leg and takes its velocity from *path*.
    need_endpoint_directions : bool
        Return the vertical direction of the ray at the endpoints, as in
        :func:`solve`; 0 at an endpoint on the interface.

    Returns
    -------
    RayResult
        The head-wave ray.  Outputs that were not requested are *None*.
    """
    v_n = float(glide_velocity)
    if need_tstar:
        _validate_dynamic_inputs(
            path.source_leg + path.receiver_leg, [], need_tstar=True, need_coefficients=False
        )
        if glide_q is None:
            raise ValueError(
                f"{q_factor_key(path.phase).upper()} is required when tstar is requested."
            )
        if not np.isfinite(glide_q) or glide_q <= 0.0:
            raise ValueError("Requested tstar requires finite, positive Q values.")

    tt = epicentral_dist / v_n
    tstar_val = 0.0
    x_legs = 0.0
    pts_list = [[0.0, z_src]]
    # Velocities and gradients at the source and at the receiver; an endpoint
    # without a leg is on the interface.
    v_ends, g_ends = np.array(path.side_waves, dtype=np.float64).T
    directions = [0.0, 0.0]
    for end, leg in enumerate((path.source_leg, path.receiver_leg)):
        if not leg:
            continue
        going_down = _segment_direction(leg[0]) > 0.0
        seg_h = _in_ray_order(leg, "h")
        v_in, v_out, seg_g = _leg_velocities(leg)
        gradient = seg_g is not None
        # The source leg starts at the source, and the receiver leg ends at the receiver.
        v_ends[end] = v_in[0] if end == 0 else v_out[-1]
        g_ends[end] = seg_g[0 if end == 0 else -1] if gradient else 0.0
        directions[end] = 1.0 if going_down else -1.0
        if gradient:
            c_in, c_out = (
                np.sqrt(np.maximum((v_n - v) * (v_n + v), 0.0)) / v_n for v in (v_in, v_out)
            )
            dx = seg_h * (v_in + v_out) / (v_n * (c_in + c_out))
            if going_down:
                dt, dtau = _gradient_leg_times(seg_h, v_in, v_out, seg_g, c_in, c_out)
            else:
                dt, dtau = _gradient_leg_times(seg_h, v_out, v_in, seg_g, c_out, c_in)
            tt += float(np.sum(dtau))
        else:
            root = np.sqrt((v_n - v_in) * (v_n + v_in))
            dx = seg_h * v_in / root
            tt += float(np.sum(seg_h * root / (v_in * v_n)))
        x_legs += float(np.sum(dx))
        if need_tstar:
            seg_q = _in_ray_order(
                [{**seg, "q": seg[q_factor_key(seg["phase"])]} for seg in leg], "q"
            )
            if gradient:
                tstar_val += float(np.sum(dt / seg_q))
            else:
                tstar_val += float(np.sum(seg_h * v_n / (v_in * root * seg_q)))
        if return_ray_path:
            step_z = seg_h if going_down else -seg_h
            z = leg[0]["start_z"] + np.cumsum(step_z)
            z[-1] = leg[-1]["end_z"]
            if end == 0:
                # Source leg: from the source to the start of the glide.
                x = np.cumsum(dx)
            else:
                # Receiver leg: from the end of the glide to the receiver.
                remaining = np.cumsum(dx[::-1])[::-1]
                x = epicentral_dist - np.append(remaining[1:], 0.0)
                pts_list.append([epicentral_dist - remaining[0], interface_depth])
            if gradient:
                sign = 1.0 if going_down else -1.0
                x_start = np.append(pts_list[-1][0], x[:-1])
                z_start = np.append(leg[0]["start_z"], z[:-1])
                for k in range(len(seg_h)):
                    pts_list.extend(_arc_points(
                        x_start[k], z_start[k],
                        math.atan2(v_in[k] / v_n, sign * c_in[k]),
                        math.atan2(v_out[k] / v_n, sign * c_out[k]),
                        1.0 / v_n, seg_g[k], at_start=False, at_end=False,
                    ) if seg_g[k] != 0.0 else [])
                    pts_list.append([x[k], z[k]])
            else:
                pts_list.extend(np.column_stack((x, z)).tolist())

    glide_length = max(epicentral_dist - x_legs, 0.0)
    if need_tstar:
        tstar_val += glide_length / (v_n * glide_q)

    pts = None
    if return_ray_path:
        if not path.receiver_leg:
            # The glide ends at the receiver.
            pts_list.append([epicentral_dist, z_rcv])
        pts = np.array(pts_list)

    p = 1.0 / v_n
    diagnostics = SolveDiagnostics(
        converged=True,
        method="head_wave",
        iterations=0,
        initial_q=np.inf,
        final_q=np.inf,
        initial_ray_parameter=p,
        ray_parameter=p,
        signed_offset_residual=0.0,
        absolute_offset_residual=0.0,
        conditioning=0.0,
        criticality_margin=0.0,
    ) if need_diagnostics else None

    cosines_val = curvatures_val = None
    if need_doffset_dray_parameter or need_endpoint_cosines or need_wavefront_curvatures:
        outgoing = _outgoing_wave(path.receiver_leg, path.interactions)
        if outgoing is not None:
            v_ends[1], _, g_ends[1] = outgoing
        cosines_val = np.sqrt(np.maximum((v_n - v_ends) * (v_n + v_ends), 0.0)) / v_n
        across = p * v_ends / epicentral_dist if epicentral_dist > 0.0 else np.full(2, np.inf)
        # The ray is horizontal at an endpoint on the interface whose phase has v_n there.
        with np.errstate(divide="ignore", invalid="ignore"):
            in_plane = np.where(
                g_ends == 0.0, 0.0, np.array(path.sides) * p * p * v_ends * g_ends / cosines_val
            )
        curvatures_val = np.column_stack((in_plane, across))

    return RayResult(
        travel_time=tt,
        ray_path=pts,
        ray_parameter=p if need_ray_parameter else None,
        tstar=tstar_val if need_tstar else None,
        spreading=np.nan if need_spreading else None,
        trans_product=np.nan if need_trans_product else None,
        complex_coefficient_product=(
            complex(np.nan, 0.0) if need_complex_coefficient_product else None
        ),
        diagnostics=diagnostics,
        q=np.inf,
        doffset_dray_parameter=np.inf if need_doffset_dray_parameter else None,
        endpoint_cosines=cosines_val if need_endpoint_cosines else None,
        wavefront_curvatures=curvatures_val if need_wavefront_curvatures else None,
        endpoint_directions=np.array(directions) if need_endpoint_directions else None,
    )


def transmission_product(
    p: float,
    segments: list[dict],
    interactions: list[dict],
    transcoef_method: str = "standard",
    q: float | None = None,
) -> float:
    """Return the product of interface-coefficient magnitudes.

    When the transformed ray parameter *q* of the ray is given, vertical
    slownesses are evaluated from it, which keeps full precision near
    grazing incidence.
    """
    magnitude_product, _ = _coefficient_products(
        p, segments, interactions, transcoef_method, q
    )
    return magnitude_product


def complex_coefficient_product(
    p: float,
    segments: list[dict],
    interactions: list[dict],
    transcoef_method: str = "standard",
    q: float | None = None,
) -> complex:
    """Return the signed/complex cumulative interface coefficient.

    *q* is used as in :func:`transmission_product`.
    """
    _, complex_product = _coefficient_products(
        p, segments, interactions, transcoef_method, q
    )
    return complex_product


def _coefficient_products(
    p: float,
    segments: list[dict],
    interactions: list[dict],
    transcoef_method: str,
    q: float | None = None,
) -> tuple[float, complex]:
    method = _normalize_transcoef_method(transcoef_method)
    _validate_dynamic_inputs(
        segments,
        interactions,
        need_tstar=False,
        need_coefficients=True,
    )
    vmax = None
    if q is not None:
        vmax = max(float(np.max(seg["v"])) for seg in segments if len(seg["v"]))
        bottoms = [seg["v_bottom"] for seg in segments if len(seg.get("v_bottom", ()))]
        if bottoms:
            vmax = max(vmax, max(float(np.max(v)) for v in bottoms))
    magnitude_product = 1.0
    complex_product = 1.0 + 0.0j

    for seg_i, seg in enumerate(segments):
        n_lay = len(seg["h"])
        z_start = seg["start_z"]
        z_end = seg["end_z"]
        going_down = z_end >= z_start
        range_k = range(n_lay) if going_down else range(n_lay - 1, -1, -1)

        for k in range_k:
            has_next_layer = (k < n_lay - 1) if going_down else (k > 0)
            if has_next_layer:
                k_next = (k + 1) if going_down else (k - 1)
                coeff = _calc_intra_transmission(
                    p, k, k_next, seg, method, magnitude=False, q=q, vmax=vmax
                )
                magnitude_product *= abs(coeff)
                complex_product *= coeff

        for inter in interactions:
            if inter["seg_idx"] == seg_i:
                coeff = _calc_interaction_coeff(
                    p, inter, segments, seg_i, method, magnitude=False, q=q, vmax=vmax
                )
                magnitude_product *= abs(coeff)
                complex_product *= coeff

    return float(magnitude_product), complex(complex_product)

def _calc_interaction_coeff(
    p, inter, segments, seg_idx, method, magnitude: bool = True,
    q: float | None = None, vmax: float | None = None,
):
    from .amplitude import psv_rt_coefficients, sh_rt_coefficients, normalize_rt_coefficient

    # Current segment (incident side)
    seg_in = segments[seg_idx]
    
    vp_in_arr = seg_in["vp"]
    vs_in_arr = seg_in["vs"]
    rho_in_arr = seg_in["rho"]
    
    # Determine direction of incident segment
    going_down = seg_in["end_z"] >= seg_in["start_z"]
    
    # Index of the layer touching the interface
    idx_in = -1 if going_down else 0
    if going_down and "vp_bottom" in seg_in:
        # A layer with a velocity gradient meets the interface with its bottom.
        vp_in_arr = seg_in["vp_bottom"]
        vs_in_arr = seg_in["vs_bottom"]

    vp1 = float(vp_in_arr[idx_in])
    vs1 = float(vs_in_arr[idx_in])
    rho1 = float(rho_in_arr[idx_in]) if rho_in_arr is not None else 0.0
    
    # Material properties of Transmission/Target medium
    vp2 = inter["vp_beyond"]
    vs2 = inter["vs_beyond"]
    rho2 = inter["rho_beyond"]
    
    if rho1 <= 0 or rho2 <= 0:
        raise ValueError("Positive density is required for interface coefficients.")
    
    in_phase = normalize_phase(inter["in_phase"])
    out_phase = normalize_phase(inter["out_phase"])
    itype = inter["type"]

    if "SH" in (in_phase, out_phase) and in_phase != out_phase:
        raise ValueError("SH is decoupled from P-SV in isotropic 1-D media.")

    prefix = "R" if itype == "reflection" else "T"
    if in_phase == "SH":
        RT = sh_rt_coefficients(p, vs1, rho1, vs2, rho2, q=q, vmax=vmax)
        key = f"{prefix}shsh"
        R_bar = RT.get(key, 0.0)
    else:
        key = f"{prefix}{_psv_key_phase(in_phase)}{_psv_key_phase(out_phase)}"
        RT = psv_rt_coefficients(p, vp1, vs1, rho1, vp2, vs2, rho2, q=q, vmax=vmax)
        R_bar = RT.get(key, 0.0)
    
    if method == "normalized":
        v_in = vp1 if in_phase == "P" else vs1
        v_out = vp2 if out_phase == "P" else vs2
        if itype == "reflection":
            v_out = vp1 if out_phase == "P" else vs1
            rho2 = rho1
        value = normalize_rt_coefficient(
            R_bar, p, v_in, rho1, v_out, rho2, q=q, vmax=vmax
        )
    else:
        value = R_bar

    return float(abs(value)) if magnitude else complex(value)


def _calc_intra_transmission(
    p: float,
    k_curr: int,
    k_next: int,
    seg: dict,
    method: str,
    magnitude: bool = True,
    q: float | None = None,
    vmax: float | None = None,
) -> float | complex:
    """Calculate transmission coefficient between two adjacent layers within a monotonic segment."""
    from .amplitude import psv_rt_coefficients, sh_rt_coefficients, normalize_rt_coefficient

    # Material properties
    vp1 = float(seg["vp"][k_curr])
    vs1 = float(seg["vs"][k_curr])
    rho1 = float(seg["rho"][k_curr])

    vp2 = float(seg["vp"][k_next])
    vs2 = float(seg["vs"][k_next])
    rho2 = float(seg["rho"][k_next])

    if "vp_bottom" in seg:
        # With velocity gradients, the upper layer meets the interface with
        # its bottom velocities and the lower layer with its top velocities.
        if k_next > k_curr:
            vp1, vs1 = float(seg["vp_bottom"][k_curr]), float(seg["vs_bottom"][k_curr])
        else:
            vp2, vs2 = float(seg["vp_bottom"][k_next]), float(seg["vs_bottom"][k_next])
    
    ph = normalize_phase(seg["phase"])
    if ph == "SH":
        RT = sh_rt_coefficients(p, vs1, rho1, vs2, rho2, q=q, vmax=vmax)
        R_bar = RT.get("Tshsh", 0.0)
    else:
        key = "Tpp" if ph == "P" else "Tss"
        RT = psv_rt_coefficients(p, vp1, vs1, rho1, vp2, vs2, rho2, q=q, vmax=vmax)
        R_bar = RT.get(key, 0.0)
    
    if method == "normalized":
        v_in = vp1 if ph == "P" else vs1
        v_out = vp2 if ph == "P" else vs2
        value = normalize_rt_coefficient(
            R_bar, p, v_in, rho1, v_out, rho2, q=q, vmax=vmax
        )
    else:
        value = R_bar

    return float(abs(value)) if magnitude else complex(value)
