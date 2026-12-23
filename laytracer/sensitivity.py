r"""Analytic fixed-topology traveltime sensitivities.

The routines in this module differentiate a solved, prescribed ray path.
They do not select ray branches or differentiate changes in path topology.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .model import ModelArrays, normalize_phase
from .solver import _outgoing_wave


@dataclass(frozen=True)
class PathLeg:
    """One atomic traversal of a physical model layer."""

    layer_index: int
    phase: str
    z_start: float
    z_end: float
    thickness: float
    velocity: float

    @property
    def direction(self) -> float:
        """Return ``+1`` downward and ``-1`` upward."""
        return 1.0 if self.z_end > self.z_start else -1.0


@dataclass
class RaySensitivity:
    r"""Sparse derivatives for one fixed-topology ray.

    Layer derivative arrays contain values only for the model-layer indices
    listed by the corresponding ``*_layer_indices`` field. Interface indices
    are row indices into the model ``Depth`` array; the surface row is omitted.

    The derivatives are valid while layer membership, prescribed phase
    itinerary, and the propagating branch remain unchanged.

    ``ray_parameter`` and ``doffset_dray_parameter`` retain :math:`p` and
    :math:`X_p=\partial X/\partial p` from the solved ray.  They support the
    optional second-order endpoint predictor without another ray solve.

    Attributes
    ----------
    vp_layer_indices : numpy.ndarray of int
        Model-layer indices with a P-wave velocity derivative.
    dtravel_time_dvp, dray_parameter_dvp : numpy.ndarray
        Derivatives of the traveltime (s^2/m) and of the ray parameter
        (s^2/m^2) with respect to the P-wave velocity of each layer in
        ``vp_layer_indices``.
    vs_layer_indices : numpy.ndarray of int
        Model-layer indices with an S-wave velocity derivative.
    dtravel_time_dvs, dray_parameter_dvs : numpy.ndarray
        The same derivatives with respect to the S-wave velocities.
    interface_indices : numpy.ndarray of int
        Row indices into the model ``Depth`` array of the interfaces that
        bound a leg of the ray.  The ends of the ray move with the source
        and the receiver, not with an interface at their depth.
    dtravel_time_dinterface_depths, dray_parameter_dinterface_depths : numpy.ndarray
        Derivatives of the traveltime (s/m) and of the ray parameter
        (s/m^2) with respect to each interface depth (positive downward).
        Where the model repeats a depth, only the sum over its rows is a
        derivative, that of moving them together.
    dtravel_time_dsource, dtravel_time_dreceiver : numpy.ndarray
        Traveltime gradients (s/m) with respect to the source and receiver
        coordinates ``(x, y, z)``, shape ``(3,)``.
    dray_parameter_dsource, dray_parameter_dreceiver : numpy.ndarray
        Ray-parameter gradients (s/m^2) with respect to the source and
        receiver coordinates, shape ``(3,)``.
    ray_parameter : float
        Horizontal slowness :math:`p` of the solved ray (s/m).
    doffset_dray_parameter : float
        :math:`X_p` of the solved ray (m^2/s); infinite for a horizontal
        ray within one layer and for a head wave.
    valid : bool
        *False* if the ray cannot be differentiated.  The layer and
        interface arrays are then empty, and the endpoint gradients,
        ``ray_parameter`` and ``doffset_dray_parameter`` are NaN.
    reason : str or None
        Why the record is invalid, or *None*.
    """

    vp_layer_indices: np.ndarray
    dtravel_time_dvp: np.ndarray
    dray_parameter_dvp: np.ndarray
    vs_layer_indices: np.ndarray
    dtravel_time_dvs: np.ndarray
    dray_parameter_dvs: np.ndarray
    interface_indices: np.ndarray
    dtravel_time_dinterface_depths: np.ndarray
    dray_parameter_dinterface_depths: np.ndarray
    dtravel_time_dsource: np.ndarray
    dtravel_time_dreceiver: np.ndarray
    dray_parameter_dsource: np.ndarray
    dray_parameter_dreceiver: np.ndarray
    ray_parameter: float = np.nan
    doffset_dray_parameter: float = np.nan
    valid: bool = True
    reason: str | None = None


def _empty_sensitivity(valid: bool, reason: str | None = None) -> RaySensitivity:
    """Return an empty sensitivity record."""
    empty_i = np.empty(0, dtype=np.int64)
    empty_f = np.empty(0, dtype=np.float64)
    endpoint = np.zeros(3, dtype=np.float64) if valid else np.full(3, np.nan)
    return RaySensitivity(
        vp_layer_indices=empty_i.copy(),
        dtravel_time_dvp=empty_f.copy(),
        dray_parameter_dvp=empty_f.copy(),
        vs_layer_indices=empty_i.copy(),
        dtravel_time_dvs=empty_f.copy(),
        dray_parameter_dvs=empty_f.copy(),
        interface_indices=empty_i.copy(),
        dtravel_time_dinterface_depths=empty_f.copy(),
        dray_parameter_dinterface_depths=empty_f.copy(),
        dtravel_time_dsource=endpoint.copy(),
        dtravel_time_dreceiver=endpoint.copy(),
        dray_parameter_dsource=endpoint.copy(),
        dray_parameter_dreceiver=endpoint.copy(),
        ray_parameter=np.nan,
        doffset_dray_parameter=np.nan,
        valid=valid,
        reason=reason,
    )


def _layer_index(depth: float, boundaries: np.ndarray) -> int:
    """Return the physical model-layer index at an interior point."""
    return max(int(np.searchsorted(boundaries, depth, side="right")) - 1, 0)


def compile_path_legs(
    model: ModelArrays,
    segments: Sequence[dict],
) -> list[PathLeg]:
    """Split monotonic phase segments into physical-layer traversals.

    Legs of 1e-9 m or less are left out, as in the solver. An endpoint a
    rounding error beyond an interface thus has no leg in the next layer.
    """
    legs: list[PathLeg] = []
    boundaries = model.depths

    for segment in segments:
        z_start = float(segment["start_z"])
        z_end = float(segment["end_z"])
        phase = normalize_phase(segment["phase"])
        z_lo, z_hi = sorted((z_start, z_end))
        # The first row is no interface: the first layer continues above it.
        internal = boundaries[1:][(boundaries[1:] > z_lo) & (boundaries[1:] < z_hi)]
        if z_end > z_start:
            points = np.concatenate(([z_start], internal, [z_end]))
        else:
            points = np.concatenate(([z_start], internal[::-1], [z_end]))

        for leg_start, leg_end in zip(points[:-1], points[1:]):
            if abs(leg_end - leg_start) <= 1e-9:
                continue
            midpoint = 0.5 * (leg_start + leg_end)
            layer_index = _layer_index(midpoint, boundaries)
            velocity = (
                model.vp[layer_index] if phase == "P" else model.vs[layer_index]
            )
            legs.append(
                PathLeg(
                    layer_index=layer_index,
                    phase=phase,
                    z_start=float(leg_start),
                    z_end=float(leg_end),
                    thickness=float(abs(leg_end - leg_start)),
                    velocity=float(velocity),
                )
            )

    return legs


def _interface_coefficients(legs: Sequence[PathLeg]) -> dict[int, np.ndarray]:
    """Return the derivatives of the leg thicknesses with respect to the interface depths.

    The keys are the rows of the model ``Depth`` array that bound the legs of
    one connected path: a leg in layer *k* lies between the rows *k* and
    *k + 1*.  The two ends of the path are left out, because they move with
    the endpoints.
    """
    coefficients: dict[int, np.ndarray] = {}
    for index, leg in enumerate(legs):
        down = leg.direction > 0.0
        start_row, end_row = leg.layer_index + (not down), leg.layer_index + down
        if index > 0:
            coefficients.setdefault(start_row, np.zeros(len(legs)))[index] -= leg.direction
        if index < len(legs) - 1:
            coefficients.setdefault(end_row, np.zeros(len(legs)))[index] += leg.direction
    return dict(sorted(coefficients.items()))


def _group_layer_derivatives(
    layer_indices: np.ndarray,
    mask: np.ndarray,
    dtime: np.ndarray,
    dparameter: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sum per-leg derivatives into sparse physical-layer arrays."""
    selected = layer_indices[mask]
    if selected.size == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )

    unique, inverse = np.unique(selected, return_inverse=True)
    time_grouped = np.zeros(unique.size, dtype=np.float64)
    parameter_grouped = np.zeros(unique.size, dtype=np.float64)
    np.add.at(time_grouped, inverse, dtime[mask])
    np.add.at(parameter_grouped, inverse, dparameter[mask])
    return unique.astype(np.int64), time_grouped, parameter_grouped


def _horizontal_path_sensitivity(
    model: ModelArrays,
    source: np.ndarray,
    receiver: np.ndarray,
    source_phase: str,
) -> RaySensitivity:
    """Return the same-layer horizontal-ray limit."""
    delta = np.asarray(receiver, dtype=float) - np.asarray(source, dtype=float)
    horizontal = float(np.hypot(delta[0], delta[1]))
    if horizontal <= 1e-12:
        return _empty_sensitivity(False, "Sensitivity is undefined for coincident endpoints.")

    phase = normalize_phase(source_phase)
    # As in the solver, the ray runs in the layer of the shallower endpoint.
    layer_index = _layer_index(min(float(source[2]), float(receiver[2])), model.depths)
    velocity = float(model.vp[layer_index] if phase == "P" else model.vs[layer_index])
    unit = delta[:2] / horizontal
    dtime_source = np.array([-unit[0] / velocity, -unit[1] / velocity, 0.0])
    dtime_receiver = -dtime_source

    kwargs = {
        "vp_layer_indices": np.empty(0, dtype=np.int64),
        "dtravel_time_dvp": np.empty(0),
        "dray_parameter_dvp": np.empty(0),
        "vs_layer_indices": np.empty(0, dtype=np.int64),
        "dtravel_time_dvs": np.empty(0),
        "dray_parameter_dvs": np.empty(0),
    }
    prefix = "vp" if phase == "P" else "vs"
    kwargs[f"{prefix}_layer_indices"] = np.array([layer_index], dtype=np.int64)
    kwargs[f"dtravel_time_d{prefix}"] = np.array([-horizontal / velocity**2])
    kwargs[f"dray_parameter_d{prefix}"] = np.array([-1.0 / velocity**2])

    return RaySensitivity(
        **kwargs,
        interface_indices=np.empty(0, dtype=np.int64),
        dtravel_time_dinterface_depths=np.empty(0),
        dray_parameter_dinterface_depths=np.empty(0),
        dtravel_time_dsource=dtime_source,
        dtravel_time_dreceiver=dtime_receiver,
        dray_parameter_dsource=np.zeros(3),
        dray_parameter_dreceiver=np.zeros(3),
        ray_parameter=1.0 / velocity,
        doffset_dray_parameter=np.inf,
    )


def compute_ray_sensitivity(
    model: ModelArrays,
    source: np.ndarray,
    receiver: np.ndarray,
    source_phase: str,
    segments: Sequence[dict],
    ray_parameter: float | None,
    q: float | None = None,
    interactions: Sequence[dict] = (),
) -> RaySensitivity:
    r"""Differentiate one solved ray at fixed horizontal offset.

    For leg :math:`j`, let :math:`c_j=\sqrt{1-p^2v_j^2}`. When the
    transformed ray parameter :math:`q` of the solved ray is given, the
    cosines are evaluated as
    :math:`c_j=\sqrt{(1+(1-v_j^2/v_{\max}^2)\,q^2)/(1+q^2)}`, which keeps
    full precision near grazing incidence, where :math:`p\,v_{\max}\to 1`.
    The offset derivative is

    .. math::

       X_p = \sum_j h_j v_j / c_j^3.

    Implicit differentiation gives :math:`p_m=-X_m/X_p`, while Fermat
    stationarity reduces the fixed-offset velocity and thickness derivatives
    to :math:`T_{v_j}=-h_j/(v_j^2c_j)` and
    :math:`T_{h_j}=c_j/v_j`, respectively.

    A receiver on the interface of the last of the *interactions* gets a leg
    of zero length for the outgoing wave, which the receiver meets when it
    moves away from the interface.
    """
    source = np.asarray(source, dtype=np.float64)
    receiver = np.asarray(receiver, dtype=np.float64)
    legs = compile_path_legs(model, segments)
    if not legs:
        return _horizontal_path_sensitivity(model, source, receiver, source_phase)
    if ray_parameter is None or not np.isfinite(ray_parameter):
        return _empty_sensitivity(False, "The solved ray parameter is not finite.")
    outgoing = _outgoing_wave(segments, interactions)
    if outgoing is not None:
        velocity, direction = outgoing
        last = legs[-1]
        legs.append(PathLeg(
            # The next layer for a transmission, the same one for a reflection.
            layer_index=last.layer_index + int(0.5 * (last.direction + direction)),
            phase=normalize_phase(interactions[-1]["out_phase"]),
            z_start=last.z_end,
            z_end=float(np.nextafter(last.z_end, direction * np.inf)),
            thickness=0.0,
            velocity=velocity,
        ))

    p = float(ray_parameter)
    h = np.array([leg.thickness for leg in legs], dtype=np.float64)
    v = np.array([leg.velocity for leg in legs], dtype=np.float64)
    if q is not None and np.isfinite(q):
        s = 1.0 - (v / np.max(v[h > 0.0])) ** 2
        c_squared = (1.0 + s * q * q) / (1.0 + q * q)
    else:
        pv = p * v
        c_squared = 1.0 - pv * pv
    if np.any(c_squared <= 0.0):
        return _empty_sensitivity(False, "The ray is critical or evanescent.")
    c = np.sqrt(c_squared)
    x_p = float(np.sum(h * v / c**3))
    if not np.isfinite(x_p) or x_p <= 0.0:
        return _empty_sensitivity(False, "The offset derivative is not positive and finite.")

    layer_indices = np.array([leg.layer_index for leg in legs], dtype=np.int64)
    phases = np.array([leg.phase for leg in legs])
    dtime_dvelocity = -h / (v**2 * c)
    dparameter_dvelocity = -(h * p / c**3) / x_p

    vp_indices, dtime_dvp, dparameter_dvp = _group_layer_derivatives(
        layer_indices, phases == "P", dtime_dvelocity, dparameter_dvelocity
    )
    vs_indices, dtime_dvs, dparameter_dvs = _group_layer_derivatives(
        layer_indices, phases != "P", dtime_dvelocity, dparameter_dvelocity
    )

    interface_indices: list[int] = []
    dtime_interfaces: list[float] = []
    dparameter_interfaces: list[float] = []
    for interface_index, thickness_coeff in _interface_coefficients(legs).items():
        interface_indices.append(interface_index)
        dtime_interfaces.append(float(np.sum(thickness_coeff * c / v)))
        x_interface = float(np.sum(thickness_coeff * p * v / c))
        dparameter_interfaces.append(-x_interface / x_p)

    delta = receiver - source
    horizontal = float(np.hypot(delta[0], delta[1]))
    if horizontal > 1e-12:
        ux, uy = delta[0] / horizontal, delta[1] / horizontal
    else:
        ux, uy = 0.0, 0.0

    first_direction = legs[0].direction
    last_direction = legs[-1].direction
    source_h_coeff = -first_direction
    receiver_h_coeff = last_direction
    source_eta = c[0] / v[0]
    receiver_eta = c[-1] / v[-1]
    source_x_h = source_h_coeff * p * v[0] / c[0]
    receiver_x_h = receiver_h_coeff * p * v[-1] / c[-1]

    dtime_source = np.array([-p * ux, -p * uy, source_h_coeff * source_eta])
    dtime_receiver = np.array([p * ux, p * uy, receiver_h_coeff * receiver_eta])
    dparameter_source = np.array([-ux / x_p, -uy / x_p, -source_x_h / x_p])
    dparameter_receiver = np.array([ux / x_p, uy / x_p, -receiver_x_h / x_p])

    return RaySensitivity(
        vp_layer_indices=vp_indices,
        dtravel_time_dvp=dtime_dvp,
        dray_parameter_dvp=dparameter_dvp,
        vs_layer_indices=vs_indices,
        dtravel_time_dvs=dtime_dvs,
        dray_parameter_dvs=dparameter_dvs,
        interface_indices=np.asarray(interface_indices, dtype=np.int64),
        dtravel_time_dinterface_depths=np.asarray(dtime_interfaces, dtype=np.float64),
        dray_parameter_dinterface_depths=np.asarray(dparameter_interfaces, dtype=np.float64),
        dtravel_time_dsource=dtime_source,
        dtravel_time_dreceiver=dtime_receiver,
        dray_parameter_dsource=dparameter_source,
        dray_parameter_dreceiver=dparameter_receiver,
        ray_parameter=p,
        doffset_dray_parameter=x_p,
    )


def compute_head_wave_sensitivity(
    model: ModelArrays,
    source: np.ndarray,
    receiver: np.ndarray,
    source_phase: str,
    interface_index: int,
    glide_layer: int,
    side_layer: int,
) -> RaySensitivity:
    r"""Differentiate one head wave at fixed horizontal offset.

    The head wave runs along the interface in row *interface_index* of the
    model ``Depth`` array, in *glide_layer*, at the velocity :math:`v_n`.
    Its ray parameter :math:`p = 1/v_n` does not depend on the geometry, so
    :math:`X_p` is infinite and the only ray-parameter derivative is
    :math:`p_{v_n} = -1/v_n^2`.  The time
    :math:`T = pX + \sum_j h_j c_j / v_j`, with
    :math:`c_j = \sqrt{1 - p^2 v_j^2}` on the legs, has the leg derivatives
    :math:`T_{v_j} = -h_j/(v_j^2 c_j)` and :math:`T_{h_j} = c_j/v_j` of
    :func:`compute_ray_sensitivity`, and

    .. math::

       \frac{\partial T}{\partial v_n} = -\frac{L}{v_n^2}, \qquad
       L = X - \sum_j \frac{h_j p v_j}{c_j},

    where :math:`L` is the length of the path along the interface.  An
    endpoint on the interface takes its depth derivative from *side_layer*,
    the layer on the side of the endpoints, where the head wave exists.
    """
    source = np.asarray(source, dtype=np.float64)
    receiver = np.asarray(receiver, dtype=np.float64)
    phase = normalize_phase(source_phase)
    velocities = model.vp if phase == "P" else model.vs
    v_n = float(velocities[glide_layer])
    p = 1.0 / v_n
    depth = float(model.depths[interface_index])
    # +1 if the endpoints are above the interface, -1 if they are below it.
    side = 1.0 if glide_layer == interface_index else -1.0

    def _legs(z_start, z_end):
        segment = {"start_z": z_start, "end_z": z_end, "phase": phase}
        return compile_path_legs(model, [segment])

    source_legs = _legs(float(source[2]), depth)
    receiver_legs = _legs(depth, float(receiver[2]))
    legs = source_legs + receiver_legs
    h = np.array([leg.thickness for leg in legs], dtype=np.float64)
    v = np.array([leg.velocity for leg in legs], dtype=np.float64)
    c = np.sqrt((v_n - v) * (v_n + v)) / v_n

    delta = receiver - source
    horizontal = float(np.hypot(delta[0], delta[1]))
    glide_length = max(horizontal - float(np.sum(h * p * v / c)), 0.0)

    layer_indices = np.array([leg.layer_index for leg in legs] + [glide_layer], dtype=np.int64)
    phases = np.array([leg.phase for leg in legs] + [phase])
    dtime_dvelocity = np.append(-h / (v**2 * c), -glide_length / v_n**2)
    dparameter_dvelocity = np.append(np.zeros(len(legs)), -1.0 / v_n**2)
    vp_indices, dtime_dvp, dparameter_dvp = _group_layer_derivatives(
        layer_indices, phases == "P", dtime_dvelocity, dparameter_dvelocity
    )
    vs_indices, dtime_dvs, dparameter_dvs = _group_layer_derivatives(
        layer_indices, phases != "P", dtime_dvelocity, dparameter_dvelocity
    )

    # The legs of both endpoints end in the layer next to the interface.
    v_end = float(velocities[side_layer])
    eta_end = float(np.sqrt((v_n - v_end) * (v_n + v_end))) / (v_n * v_end)
    # Each endpoint has its own path to the interface.
    dtime_by_row = {interface_index: 2.0 * side * eta_end}
    eta = c / v
    for path, path_eta in ((source_legs, eta[:len(source_legs)]),
                           (receiver_legs, eta[len(source_legs):])):
        for row, thickness_coeff in _interface_coefficients(path).items():
            dtime_by_row[row] = dtime_by_row.get(row, 0.0) + float(
                np.sum(thickness_coeff * path_eta)
            )
    interface_indices = sorted(dtime_by_row)
    dtime_interfaces = [dtime_by_row[row] for row in interface_indices]

    if horizontal > 1e-12:
        ux, uy = delta[0] / horizontal, delta[1] / horizontal
    else:
        ux, uy = 0.0, 0.0
    source_eta = c[0] / v[0] if source_legs else eta_end
    receiver_eta = c[-1] / v[-1] if receiver_legs else eta_end

    return RaySensitivity(
        vp_layer_indices=vp_indices,
        dtravel_time_dvp=dtime_dvp,
        dray_parameter_dvp=dparameter_dvp,
        vs_layer_indices=vs_indices,
        dtravel_time_dvs=dtime_dvs,
        dray_parameter_dvs=dparameter_dvs,
        interface_indices=np.asarray(interface_indices, dtype=np.int64),
        dtravel_time_dinterface_depths=np.asarray(dtime_interfaces, dtype=np.float64),
        dray_parameter_dinterface_depths=np.zeros(len(interface_indices)),
        dtravel_time_dsource=np.array([-p * ux, -p * uy, -side * source_eta]),
        dtravel_time_dreceiver=np.array([p * ux, p * uy, -side * receiver_eta]),
        dray_parameter_dsource=np.zeros(3),
        dray_parameter_dreceiver=np.zeros(3),
        ray_parameter=p,
        doffset_dray_parameter=np.inf,
    )
