r"""
Amplitude-related quantities for ray-theory seismograms.

*   Normal-incidence and angle-dependent (Zoeppritz) transmission
    coefficients :cite:p:`LayWallace1995`
*   Geometrical spreading from the ray-tube Jacobian :cite:p:`Cerveny2001`
*   Attenuation operator (global absorbtion factor) :math:`t^*` :cite:p:`Cerveny2001`

References
----------
"""

from __future__ import annotations

import cmath

import numpy as np


def _cosine_from_q(v, q, vmax):
    r"""Return :math:`\sqrt{1 - p^2 v^2}` from the transformed ray parameter.

    With :math:`q = p\,v_{\max}/\sqrt{1 - p^2 v_{\max}^2}`,

    .. math::
        1 - p^2 v^2 = \frac{1 + (1 - v^2/v_{\max}^2)\,q^2}{1 + q^2},

    which keeps its precision as :math:`p\,v_{\max} \to 1`, where the direct
    expression cancels.  The root is imaginary (evanescent) for
    :math:`v > 1/p`.
    """
    s = 1.0 - (v / vmax) ** 2
    if np.ndim(q) == 0:
        # Scalar fast path for ray tracing; same branch as scimath.sqrt.
        q = float(q)
        return cmath.sqrt((1.0 + s * q * q) / (1.0 + q * q))
    q = np.asarray(q, dtype=float)
    return np.asarray(np.lib.scimath.sqrt((1.0 + s * q * q) / (1.0 + q * q)), dtype=complex)


def _check_q_vmax(q, vmax) -> None:
    if (q is None) != (vmax is None):
        raise ValueError("q and vmax must be given together.")


def _check_s_velocities(vs1, vs2) -> None:
    if not (vs1 >= 0.0 and vs2 >= 0.0):
        raise ValueError(
            "Interface coefficients need the S velocity on both sides of the interface, "
            f"positive in a solid and 0 in a fluid, got {vs1} and {vs2} m/s."
        )


# =======================================================================
#  Transmission coefficients
# =======================================================================

def transmission_normal(
    v1: float,
    rho1: float,
    v2: float,
    rho2: float,
) -> float:
    r"""Normal-incidence displacement transmission coefficient.

    .. math::
        T = \frac{2\,Z_1}{Z_1 + Z_2}, \qquad Z_i = \rho_i\,v_i

    Parameters
    ----------
    v1, rho1 : float
        Velocity (m/s) and density (kg/m^3) on the incident side.
    v2, rho2 : float
        Velocity and density on the transmitted side.

    Returns
    -------
    float
        Displacement amplitude transmission coefficient.
    """
    Z1 = rho1 * v1
    Z2 = rho2 * v2
    denom = Z1 + Z2
    if abs(denom) < 1e-30:
        return 1.0
    return 2.0 * Z1 / denom


def sh_rt_coefficients(
    p,
    vs1: float,
    rho1: float,
    vs2: float,
    rho2: float,
    *,
    q=None,
    vmax=None,
) -> dict:
    r"""Compute SH-SH reflection and transmission coefficients.

    The welded solid-solid SH system is decoupled from the P-SV system in
    isotropic layered media.  With vertical slowness
    :math:`\eta_i = \sqrt{1/v_{Si}^2 - p^2}`, the displacement
    coefficients are

    .. math::
        R_{SHSH} = \frac{\rho_1 v_{S1}^2 \eta_1
            - \rho_2 v_{S2}^2 \eta_2}
            {\rho_1 v_{S1}^2 \eta_1 + \rho_2 v_{S2}^2 \eta_2},

    .. math::
        T_{SHSH} = \frac{2 \rho_1 v_{S1}^2 \eta_1}
            {\rho_1 v_{S1}^2 \eta_1 + \rho_2 v_{S2}^2 \eta_2}.

    A boundary with a fluid (:math:`v_{S2} = 0`) reflects the whole wave:
    :math:`R_{SHSH} = 1` and :math:`T_{SHSH} = 0`.

    Parameters
    ----------
    p : float or array_like
        Ray parameter (horizontal slowness, s/m).  Scalar or 1-D array.
    vs1, rho1 : float
        S-wave velocity and density of the incident medium.
    vs2, rho2 : float
        S-wave velocity and density of the transmitted medium.  The S-wave
        velocity of a fluid is 0.
    q, vmax : float or array_like, optional
        Transformed ray parameter
        :math:`q = p\,v_{\max}/\sqrt{1 - p^2 v_{\max}^2}` and the largest
        velocity :math:`v_{\max}` along the ray, given together.  The
        vertical slownesses are then evaluated as
        :math:`\eta_i = v_{Si}^{-1}\sqrt{(1 + (1 - v_{Si}^2/v_{\max}^2)\,q^2)/(1 + q^2)}`,
        which keeps full precision near grazing incidence, where
        :math:`p\,v_{\max} \to 1`.

    Returns
    -------
    dict
        Keys ``'Rshsh'`` and ``'Tshsh'`` with the same shape as *p*.  Both
        are NaN if the incident medium is a fluid, which carries no S wave.

    Raises
    ------
    ValueError
        If an S-wave velocity is negative or NaN, or if only one of *q* and
        *vmax* is given.
    """
    p = np.asarray(p, dtype=complex)
    csqrt = np.lib.scimath.sqrt
    _check_q_vmax(q, vmax)
    _check_s_velocities(vs1, vs2)
    if vs1 == 0.0 or vs2 == 0.0:
        Rshsh = np.full_like(p, 1.0 if vs1 > 0.0 else np.nan)
        return dict(Rshsh=Rshsh, Tshsh=0.0 * Rshsh)

    if q is None:
        eta1 = csqrt(1.0 / (vs1 * vs1) - p * p)
        eta2 = csqrt(1.0 / (vs2 * vs2) - p * p)
    else:
        eta1 = _cosine_from_q(vs1, q, vmax) / vs1
        eta2 = _cosine_from_q(vs2, q, vmax) / vs2
    return _sh_rt_welded(eta1, eta2, vs1, rho1, vs2, rho2)


def _sh_rt_welded(eta1, eta2, vs1, rho1, vs2, rho2) -> dict:
    """SH coefficients between two solids with the vertical slownesses *eta1* and *eta2*.

    All arguments can be arrays, with one entry for each ray and interface.
    """
    zeta1 = rho1 * vs1 * vs1 * eta1
    zeta2 = rho2 * vs2 * vs2 * eta2
    denom = zeta1 + zeta2

    with np.errstate(invalid="ignore", divide="ignore"):
        Rshsh = (zeta1 - zeta2) / denom
        Tshsh = 2.0 * zeta1 / denom

    return dict(Rshsh=Rshsh, Tshsh=Tshsh)


# =======================================================================
#  Full P-SV reflection / transmission matrix
# =======================================================================

def _psv_rt_at_fluid(p, eta, vp1, vs1, rho1, vp2, vs2, rho2) -> dict:
    """P-SV coefficients where medium 1, medium 2 or both are a fluid.

    *eta* returns the vertical slowness of a velocity.  The Notes of
    :func:`psv_rt_coefficients` give the formulas.
    """
    eta_a1, eta_a2 = eta(vp1), eta(vp2)
    zero, none = np.zeros_like(p), np.full_like(p, np.nan)
    vs = max(vs1, vs2)  # that of the solid; 0 for two fluids
    eta_b = eta(vs) if vs > 0.0 else zero
    gamma = 1.0 - 2.0 * vs * vs * p * p
    lam = 4.0 * vs**4 * p * p * (eta_a1 if vs1 > 0.0 else eta_a2) * eta_b
    with np.errstate(invalid="ignore", divide="ignore"):
        if vs1 == 0.0:
            D = rho2 * eta_a1 * (gamma * gamma + lam) + rho1 * eta_a2
            return dict(
                Rpp=(rho2 * eta_a1 * (gamma * gamma + lam) - rho1 * eta_a2) / D,
                Rps=zero, Rss=none, Rsp=none,
                Tpp=2.0 * rho1 * eta_a1 * gamma * (vp1 / vp2) / D,
                Tps=-4.0 * rho1 * vp1 * vs * p * eta_a1 * eta_a2 / D,
                Tss=none, Tsp=none,
            )
        D = rho2 * eta_a1 + rho1 * eta_a2 * (gamma * gamma + lam)
        return dict(
            Rpp=(rho2 * eta_a1 - rho1 * eta_a2 * (gamma * gamma - lam)) / D,
            Rps=4.0 * rho1 * vp1 * vs * p * eta_a1 * eta_a2 * gamma / D,
            Rss=(rho2 * eta_a1 + rho1 * eta_a2 * (gamma * gamma - lam)) / D,
            Rsp=4.0 * rho1 * (vs**3 / vp1) * p * eta_b * eta_a2 * gamma / D,
            Tpp=2.0 * rho1 * eta_a1 * gamma * (vp1 / vp2) / D,
            Tps=zero, Tss=zero,
            Tsp=-4.0 * rho1 * (vs**3 / vp2) * p * eta_a1 * eta_b / D,
        )


def psv_rt_coefficients(
    p,
    vp1: float,
    vs1: float,
    rho1: float,
    vp2: float,
    vs2: float,
    rho2: float,
    *,
    q=None,
    vmax=None,
) -> dict:
    r"""Compute all eight P-SV reflection/transmission coefficients.

    Direct port of the Ammon MATLAB ``PSVRTmatrix`` function
    (Lay & Wallace / Aki & Richards formulation).  A medium with an
    S-velocity of 0 is a fluid; see Notes.

    For an incident P-wave the system unknowns are
    :math:`[R_{PP},\; R_{PS},\; T_{PP},\; T_{PS}]`.
    For an incident SV-wave the unknowns are
    :math:`[R_{SP},\; R_{SS},\; T_{SP},\; T_{SS}]`.

    Parameters
    ----------
    p : float or array_like
        Ray parameter (horizontal slowness, s/m).  Scalar or 1-D array.
    vp1, vs1, rho1 : float
        P-velocity, S-velocity, density of the *incident* medium.  The
        S-velocity of a fluid is 0.
    vp2, vs2, rho2 : float
        Same for the *transmitted* medium.
    q, vmax : float or array_like, optional
        Transformed ray parameter
        :math:`q = p\,v_{\max}/\sqrt{1 - p^2 v_{\max}^2}` and the largest
        velocity :math:`v_{\max}` along the ray, given together.  The four
        vertical slownesses are then evaluated from *q* as in
        :func:`sh_rt_coefficients`, which keeps full precision near grazing
        incidence.

    Returns
    -------
    dict
        Keys ``'Rpp'``, ``'Rps'``, ``'Rss'``, ``'Rsp'``,
        ``'Tpp'``, ``'Tps'``, ``'Tss'``, ``'Tsp'``.
        Each value has the same shape as *p* (complex).  In a fluid, the
        coefficients of an outgoing S wave are 0 and those of an incident S
        wave are NaN.

    Raises
    ------
    ValueError
        If an S-wave velocity is negative or NaN, or if only one of *q* and
        *vmax* is given.

    Notes
    -----
    A fluid can slip along a solid.  At their boundary, the normal
    displacement and the normal traction are continuous, and the shear
    traction on the solid is zero.  With the S velocity :math:`v_S` and the
    vertical slownesses :math:`\eta_\alpha` of P and :math:`\eta_\beta` of S
    in the solid, let

    .. math::

       \Gamma = 1 - 2 v_S^2 p^2, \qquad
       \Lambda = 4 v_S^4 p^2\,\eta_\alpha\,\eta_\beta.

    A P wave in a fluid (:math:`v_{S1} = 0`) then has

    .. math::

       D &= \rho_2\,\eta_{\alpha 1}\,(\Gamma^2 + \Lambda) + \rho_1\,\eta_{\alpha 2}, \\
       R_{PP} &= \frac{\rho_2\,\eta_{\alpha 1}\,(\Gamma^2 + \Lambda)
                 - \rho_1\,\eta_{\alpha 2}}{D}, \\
       T_{PP} &= \frac{2 \rho_1\,\eta_{\alpha 1}\,\Gamma\,(v_{P1}/v_{P2})}{D}, \qquad
       T_{PS} = -\frac{4 \rho_1 v_{P1} v_S\,p\,\eta_{\alpha 1}\,\eta_{\alpha 2}}{D}.

    If medium 2 is a fluid too, :math:`\Gamma = 1` and :math:`\Lambda = 0`.
    A wave in a solid that meets a fluid (:math:`v_{S2} = 0`) has

    .. math::

       D &= \rho_2\,\eta_{\alpha 1} + \rho_1\,\eta_{\alpha 2}\,(\Gamma^2 + \Lambda), \\
       R_{PP} &= \frac{\rho_2\,\eta_{\alpha 1}
                 - \rho_1\,\eta_{\alpha 2}\,(\Gamma^2 - \Lambda)}{D}, \qquad
       R_{SS} = \frac{\rho_2\,\eta_{\alpha 1}
                + \rho_1\,\eta_{\alpha 2}\,(\Gamma^2 - \Lambda)}{D}, \\
       R_{PS} &= \frac{4 \rho_1 v_{P1} v_S\,p\,\eta_{\alpha 1}\,\eta_{\alpha 2}\,\Gamma}{D}, \qquad
       R_{SP} = \frac{4 \rho_1 (v_S^3/v_{P1})\,p\,\eta_\beta\,\eta_{\alpha 2}\,\Gamma}{D}, \\
       T_{PP} &= \frac{2 \rho_1\,\eta_{\alpha 1}\,\Gamma\,(v_{P1}/v_{P2})}{D}, \qquad
       T_{SP} = -\frac{4 \rho_1 (v_S^3/v_{P2})\,p\,\eta_{\alpha 1}\,\eta_\beta}{D}.
    """
    p = np.asarray(p, dtype=complex)
    csqrt = np.lib.scimath.sqrt
    _check_q_vmax(q, vmax)
    _check_s_velocities(vs1, vs2)

    def eta(v):
        """Vertical slowness of a wave with the velocity *v*."""
        if q is None:
            return csqrt(1.0 / (v * v) - p * p)
        return _cosine_from_q(v, q, vmax) / v

    if vs1 == 0.0 or vs2 == 0.0:
        return _psv_rt_at_fluid(p, eta, vp1, vs1, rho1, vp2, vs2, rho2)
    return _psv_rt_welded(p, eta, vp1, vs1, rho1, vp2, vs2, rho2)


def _psv_rt_welded(p, eta, vp1, vs1, rho1, vp2, vs2, rho2) -> dict:
    """P-SV coefficients between two solids; *eta* returns the vertical slowness of a velocity.

    All other arguments can be arrays, with one entry for each ray and interface.
    """
    eta_a1, eta_a2, eta_b1, eta_b2 = eta(vp1), eta(vp2), eta(vs1), eta(vs2)

    a = rho2 * (1.0 - 2.0 * vs2 * vs2 * p * p) - rho1 * (1.0 - 2.0 * vs1 * vs1 * p * p)
    b = rho2 * (1.0 - 2.0 * vs2 * vs2 * p * p) + 2.0 * rho1 * vs1 * vs1 * p * p
    c = rho1 * (1.0 - 2.0 * vs1 * vs1 * p * p) + 2.0 * rho2 * vs2 * vs2 * p * p
    d = 2.0 * (rho2 * vs2 * vs2 - rho1 * vs1 * vs1)

    E = b * eta_a1 + c * eta_a2
    F = b * eta_b1 + c * eta_b2
    G = a - d * eta_a1 * eta_b2
    H = a - d * eta_a2 * eta_b1

    D = E * F + G * H * p * p

    # At exactly critical or grazing angles D -> 0, producing 0/0 (NaN).
    # Suppress the resulting numpy warnings; the NaN values are correct
    # (the coefficients are singular at those isolated ray parameters).
    with np.errstate(invalid="ignore", divide="ignore"):
        # --- Incident P ---
        Rpp =  ((b * eta_a1 - c * eta_a2) * F - (a + d * eta_a1 * eta_b2) * H * p * p) / D
        Rps = -(2.0 * eta_a1 * (a * b + d * c * eta_a2 * eta_b2) * p * (vp1 / vs1)) / D
        Tpp =  (2.0 * rho1 * eta_a1 * F * (vp1 / vp2)) / D
        Tps =  (2.0 * rho1 * eta_a1 * H * p * (vp1 / vs2)) / D

        # --- Incident SV ---
        Rss = -((b * eta_b1 - c * eta_b2) * E - (a + d * eta_a2 * eta_b1) * G * p * p) / D
        Rsp = -(2.0 * eta_b1 * (a * b + d * c * eta_a2 * eta_b2) * p * (vs1 / vp1)) / D
        Tss =  (2.0 * rho1 * eta_b1 * E * (vs1 / vs2)) / D
        Tsp = -(2.0 * rho1 * eta_b1 * G * p * (vs1 / vp2)) / D

    return dict(Rpp=Rpp, Rps=Rps, Rss=Rss, Rsp=Rsp,
                Tpp=Tpp, Tps=Tps, Tss=Tss, Tsp=Tsp)


def critical_angle(
    v_incident: float,
    v_outgoing: float,
) -> float | None:
    r"""Return the critical angle for a faster outgoing wave.

    The critical angle exists only when ``v_outgoing > v_incident`` and is

    .. math::
        \theta_c = \arcsin\left(\frac{v_\mathrm{incident}}{v_\mathrm{outgoing}}\right)

    Parameters
    ----------
    v_incident : float
        Phase velocity of the incident wave.
    v_outgoing : float
        Phase velocity of the reflected or transmitted wave.  It is 0 for an
        S wave in a fluid, which has no critical angle.

    Returns
    -------
    float or None
        Critical angle in degrees, or *None* when the outgoing wave
        remains propagating over the full 0--90 degree incidence range.
    """
    v_incident = float(v_incident)
    v_outgoing = float(v_outgoing)

    if v_incident <= 0.0 or v_outgoing < 0.0:
        raise ValueError(
            "Wave velocities must be positive; only that of an outgoing S wave in a fluid is 0."
        )

    if v_incident >= v_outgoing:
        return None

    ratio = np.clip(v_incident / v_outgoing, -1.0, 1.0)
    return float(np.rad2deg(np.arcsin(ratio)))


def find_critical_angles(
    v_incident: float,
    velocities,
    labels: list[str] | None = None,
    include_none: bool = False,
) -> dict[str, float | None]:
    r"""Find critical angles for one or more outgoing wave speeds.

    Parameters
    ----------
    v_incident : float
        Phase velocity of the incident wave.
    velocities : dict or sequence of float
        Candidate outgoing wave speeds, 0 for an S wave in a fluid. If a
        dictionary is provided, its keys are used as labels.
    labels : list of str, optional
        Labels to use when *velocities* is not a dictionary.
    include_none : bool, optional
        If *True*, keep entries without a critical angle as ``None``.
        Default *False*.

    Returns
    -------
    dict[str, float or None]
        Mapping from label to critical angle in degrees. Entries without
        a critical angle are omitted unless ``include_none=True``.
    """
    if isinstance(velocities, dict):
        items = list(velocities.items())
    else:
        velocities = np.atleast_1d(velocities)
        if labels is None:
            labels = [f"v{i}" for i in range(len(velocities))]
        if len(labels) != len(velocities):
            raise ValueError("labels must have the same length as velocities.")
        items = list(zip(labels, velocities))

    result: dict[str, float | None] = {}
    for label, v_outgoing in items:
        angle = critical_angle(v_incident, float(v_outgoing))
        if angle is not None or include_none:
            result[str(label)] = angle
    return result


# =======================================================================
#  Brewster-angle detection
# =======================================================================

def find_brewster_angles(
    rt_coefficients: dict,
    angles: np.ndarray,
    keys: list[str] | None = None,
    threshold: float = 0.05,
    order: int = 20,
) -> dict[str, list[float]]:
    r"""Find Brewster-like angles (deep minima) in R/T coefficient curves.

    A **Brewster angle** (by analogy with optics) is an incidence angle
    at which a reflection or transmission coefficient passes through
    zero or a deep minimum.  Unlike critical angles, which depend only
    on velocity ratios, Brewster angles depend on *all six* elastic
    parameters (Vp, Vs and density in both media) and arise from destructive
    interference between displacement potentials at the interface.

    Parameters
    ----------
    rt_coefficients : dict
        Output of :func:`psv_rt_coefficients`; each value is a 1-D
        array of complex coefficients.
    angles : array_like
        Incidence angles (degrees) corresponding to the ray-parameter
        samples used in *rt_coefficients*. Must have the same length
        as the coefficient arrays.
    keys : list of str, optional
        Which coefficient keys to search (e.g. ``['Rps', 'Rss']``).
        By default all eight keys are searched.
    threshold : float, optional
        Only report minima whose absolute value is below this value.
        Default 0.05.
    order : int, optional
        Half-window size passed to :func:`scipy.signal.argrelmin`
        for local-minimum detection.  Default 20.

    Returns
    -------
    dict[str, list[float]]
        Mapping from coefficient key to a list of Brewster angles
        (degrees).  Keys with no detected minima are omitted.
    """
    from scipy.signal import argrelmin as _argrelmin

    angles = np.asarray(angles)
    if keys is None:
        keys = list(rt_coefficients.keys())

    result: dict[str, list[float]] = {}
    for key in keys:
        vals = np.abs(rt_coefficients[key])
        if len(vals) != len(angles):
            raise ValueError(
                f"angles has {len(angles)} values, but the {key} coefficients have {len(vals)}."
            )
        idx = _argrelmin(vals, order=order)[0]
        brewster = [float(angles[i]) for i in idx if vals[i] < threshold]
        if brewster:
            result[key] = brewster
    return result


# =======================================================================
#  Cerveny (2001) normalized displacement coefficients
# =======================================================================

def normalize_rt_coefficient(
    R_bar,
    p: float,
    v_in: float,
    rho_in: float,
    v_out: float,
    rho_out: float,
    *,
    q=None,
    vmax=None,
):
    r"""Apply the :cite:t:`Cerveny2001` normalization to a displacement R/T coefficient.

    Eq. 5.3.10:

    .. math::
        R_{mn} = \bar{R}_{mn}
        \left(
          \frac{V(\tilde Q)\,\rho(\tilde Q)\,P(\tilde Q)}
               {V(Q)\,\rho(Q)\,P(Q)}
        \right)^{1/2}

    where :math:`P(Q) = (1 - V^2 p^2)^{1/2}`.

    Parameters
    ----------
    R_bar : complex or float
        Standard (unnormalized) displacement coefficient.
    p : float
        Ray parameter (horizontal slowness, s/m).
    v_in : float
        Phase velocity of the incident wave (m/s).
    rho_in : float
        Density of the incident medium (kg/m^3).
    v_out : float
        Phase velocity of the outgoing (reflected/transmitted) wave (m/s).
    rho_out : float
        Density of the outgoing medium (kg/m^3).
    q, vmax : float or array_like, optional
        Transformed ray parameter
        :math:`q = p\,v_{\max}/\sqrt{1 - p^2 v_{\max}^2}` and the largest
        velocity :math:`v_{\max}` along the ray, given together.  Then
        :math:`P = \sqrt{(1 + (1 - V^2/v_{\max}^2)\,q^2)/(1 + q^2)}`, which
        keeps full precision near grazing incidence.

    Returns
    -------
    complex or float
        Normalized displacement coefficient.
    """
    csqrt = np.lib.scimath.sqrt
    p = np.asarray(p)
    _check_q_vmax(q, vmax)
    if q is None:
        P_in = csqrt(1.0 - v_in**2 * p**2)
        P_out = csqrt(1.0 - v_out**2 * p**2)
    else:
        q = np.broadcast_to(np.asarray(q, dtype=float), p.shape)
        P_in = _cosine_from_q(v_in, q, vmax)
        P_out = _cosine_from_q(v_out, q, vmax)
    denom = v_in * rho_in * P_in
    if p.ndim == 0:
        if abs(denom) < 1e-30:
            return R_bar
        factor = csqrt((v_out * rho_out * P_out) / denom)
        return R_bar * factor
    # Vectorised path
    factor = np.ones_like(R_bar, dtype=complex)
    mask = np.abs(denom) >= 1e-30
    factor[mask] = csqrt(
        (v_out * rho_out * P_out)[mask] / denom[mask]
    )
    return R_bar * factor
