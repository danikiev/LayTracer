r"""Analytic fixed-topology traveltime sensitivities.

The routines in this module differentiate a solved, prescribed ray path.
They do not select ray branches or differentiate changes in path topology.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from typing import Sequence

import numpy as np

from .model import ModelArrays, normalize_phase
from .solver import _atanh_remainder, _HeadWavePath, _outgoing_wave
from .turning import TurningBranch


@dataclass(frozen=True)
class PathLeg:
    """One atomic traversal of a physical model layer.

    *velocity* is the velocity at *z_start* and *end_velocity* the velocity
    at *z_end*; they differ only in a layer with the velocity *gradient*
    (1/s).
    """

    layer_index: int
    phase: str
    z_start: float
    z_end: float
    thickness: float
    velocity: float
    end_velocity: float = np.nan
    gradient: float = 0.0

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
    :math:`X_p=\partial X/\partial p` from the solved ray.  With them, the
    traveltime at nearby endpoints follows to second order without another
    ray solve (see :ref:`nearby-endpoints`).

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
    dtravel_time_dvp_gradient, dray_parameter_dvp_gradient : numpy.ndarray
        Derivatives of the traveltime (s^2) and of the ray parameter
        (s^2/m) with respect to the gradient ``dVp_dz`` of each layer in
        ``vp_layer_indices``.  For a layer without a gradient, they give
        the effect of a small gradient.
    dtravel_time_dvs_gradient, dray_parameter_dvs_gradient : numpy.ndarray
        The same derivatives with respect to ``dVs_dz``.
    dtravel_time_ddip, dtravel_time_dazimuth : float
        Derivatives of the traveltime (s/degree) with respect to the dip
        angle and the azimuth of the ``dip`` of :func:`~laytracer.trace_rays`.
        The interfaces turn about the vertical through the origin of the
        dip, where their ``Depth`` values stay fixed.  NaN without ``dip``
        and for an invalid record.
    dray_parameter_ddip, dray_parameter_dazimuth : float
        The same derivatives of the ray parameter (s/m per degree).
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

    Notes
    -----
    In a model with velocity gradients, a velocity derivative moves the
    whole velocity line of the layer, and an interface derivative moves the
    top of the layer below it together with its velocity line.  The first
    row of ``Depth`` sets the line of the first layer, but it is not an
    interface and has no derivative.  A ray that turns has a negative
    ``doffset_dray_parameter``, except where its branch folds back.  At a
    fold, :math:`X_p = 0` and the record is invalid.  The derivatives of
    :math:`p` grow without limit towards a fold; ``branch_edge_distance`` of
    :class:`~laytracer.SolveDiagnostics` gives the distance to it.

    With the ``dip`` of :func:`~laytracer.trace_rays`, the derivatives are
    taken with respect to the inputs of the user: the endpoint coordinates,
    the ``Depth`` values and the vertical gradients.  :math:`p` and
    :math:`X_p` are those of the frame of the layers.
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
    dtravel_time_dvp_gradient: np.ndarray = field(default_factory=lambda: np.empty(0))
    dray_parameter_dvp_gradient: np.ndarray = field(default_factory=lambda: np.empty(0))
    dtravel_time_dvs_gradient: np.ndarray = field(default_factory=lambda: np.empty(0))
    dray_parameter_dvs_gradient: np.ndarray = field(default_factory=lambda: np.empty(0))
    dtravel_time_ddip: float = np.nan
    dtravel_time_dazimuth: float = np.nan
    dray_parameter_ddip: float = np.nan
    dray_parameter_dazimuth: float = np.nan


@dataclass(frozen=True)
class LinearizedRayChange:
    """First-order changes predicted from one ray sensitivity record.

    Attributes
    ----------
    delta_travel_time : float
        Predicted traveltime change (s).
    delta_ray_parameter : float
        Predicted physical horizontal-slowness change (s/m).
    """

    delta_travel_time: float
    delta_ray_parameter: float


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


def _sensitivities_with_dip(
    records: list[RaySensitivity | None],
    dip,
    sources: np.ndarray,
    receivers: np.ndarray,
    model: ModelArrays,
) -> list[RaySensitivity | None]:
    r"""Return the records of the rays in dipping layers in the frame of the user.

    *records* are those of the endpoints and the model in the frame of the
    layers of *dip*, a :class:`~laytracer.LayerDip`; for a dip of zero, they
    are already those of the frame of the user.  *sources* and *receivers*
    are the endpoints and *model* the model of the user.  With the rotation
    :math:`R`, :math:`\zeta_k = D_k\cos\delta` and
    :math:`g'_k = g_k/\cos\delta`, the chain rule gives

    .. math::

       T_{\mathbf{P}} = R^{\mathsf{T}}\,T_{\mathbf{P}'}, \qquad
       T_{D_k} = \cos\delta\,T_{\zeta_k}, \qquad
       T_{g_k} = T_{g'_k}/\cos\delta,

    and, with these derivatives of the frame of the user,

    .. math::

       T_\delta &= \sum_{\mathbf{P}} T_{\mathbf{P}} \cdot
       R^{\mathsf{T}} R_\delta\,(\mathbf{P} - \mathbf{O})
       + \tan\delta\,\Big(-\sum_{k \ge 1} D_k\,T_{D_k}
       + D_0\,g_0\,T_{V_0} + \sum_k g_k\,T_{g_k}\Big), \\
       T_\varphi &= \sum_{\mathbf{P}} T_{\mathbf{P}} \cdot
       R^{\mathsf{T}} R_\varphi\,(\mathbf{P} - \mathbf{O}),

    where the sums over :math:`\mathbf{P}` run over the source and the
    receiver, and :math:`R_\delta` and :math:`R_\varphi` are the
    derivatives of :math:`R`.  The term with :math:`D_0` moves the velocity
    line of the first layer, whose top is not an interface.  The same forms
    give the derivatives of :math:`p`.  The angle derivatives are returned
    per degree.  Invalid records are returned unchanged.
    """
    records = list(records)
    pairs = [k for k, record in enumerate(records) if record is not None and record.valid]
    if not pairs:
        return records
    dip_angle, azimuth = math.radians(dip.angle), math.radians(dip.azimuth)
    cos_dip, sin_dip = math.cos(dip_angle), math.sin(dip_angle)
    cos_azimuth, sin_azimuth = math.cos(azimuth), math.sin(azimuth)
    rotation = dip.rotation()
    rotation_ddip = np.array([
        [-sin_dip * cos_azimuth, -sin_dip * sin_azimuth, cos_dip],
        [0.0, 0.0, 0.0],
        [-cos_dip * cos_azimuth, -cos_dip * sin_azimuth, -sin_dip],
    ])
    rotation_dazimuth = np.array([
        [-cos_dip * sin_azimuth, cos_dip * cos_azimuth, 0.0],
        [-cos_azimuth, -sin_azimuth, 0.0],
        [sin_dip * sin_azimuth, -sin_dip * cos_azimuth, 0.0],
    ])
    origin = np.array([dip.origin[0], dip.origin[1], 0.0])
    per_degree = math.pi / 180.0

    # The values of all valid records, by the names of the fields
    n = len(pairs)
    columns = {
        name: [getattr(records[k], name) for k in pairs]
        for name in (item.name for item in fields(RaySensitivity))
    }
    # For the arrays of each kind: the layer or interface of each value, its ray, and
    # where the values of each ray start and stop
    kinds = {}
    for name in ("interface", "vp_layer", "vs_layer"):
        indices = columns[f"{name}_indices"]
        sizes = [index.size for index in indices]
        kinds[name] = (
            np.concatenate(indices), np.repeat(np.arange(n), sizes),
            np.cumsum([0, *sizes]).tolist(),
        )

    def scaled(name, kind, factor):
        """Multiply a field with arrays of the *kind*, and return the values of all rays."""
        values = np.concatenate(columns[name]) * factor
        stops = kinds[kind][2]
        columns[name] = [values[a:b] for a, b in zip(stops, stops[1:])]
        return values

    i, j = np.divmod(pairs, len(receivers))
    for quantity in ("dtravel_time", "dray_parameter"):
        rows, ray, _ = kinds["interface"]
        values = scaled(f"{quantity}_dinterface_depths", "interface", cos_dip)
        model_term = -np.bincount(ray, model.depths[rows] * values, n)
        for name, gradients in (("vp", model.gp), ("vs", model.gs)):
            values = scaled(f"{quantity}_d{name}_gradient", f"{name}_layer", 1.0 / cos_dip)
            if gradients is not None:
                layer, ray, _ = kinds[f"{name}_layer"]
                top = np.where(layer == 0, model.depths[0], 0.0)
                values = values + top * np.concatenate(columns[f"{quantity}_d{name}"])
                model_term = model_term + np.bincount(ray, gradients[layer] * values, n)
        d_dip, d_azimuth = math.tan(dip_angle) * model_term, np.zeros(n)
        for end, points in (("source", sources[i]), ("receiver", receivers[j])):
            values = np.array(columns[f"{quantity}_d{end}"])
            if dip.angle != 0.0:
                values = columns[f"{quantity}_d{end}"] = values @ rotation
            arms = points - origin
            d_dip += np.sum(values * (arms @ rotation_ddip.T @ rotation), axis=1)
            d_azimuth += np.sum(values * (arms @ rotation_dazimuth.T @ rotation), axis=1)
        columns[f"{quantity}_ddip"] = (d_dip * per_degree).tolist()
        columns[f"{quantity}_dazimuth"] = (d_azimuth * per_degree).tolist()

    for k, values in zip(pairs, zip(*columns.values())):
        records[k] = RaySensitivity(*values)
    return records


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

        gradients = model.gradient(phase) if model.has_gradients else None
        for leg_start, leg_end in zip(points[:-1], points[1:]):
            if abs(leg_end - leg_start) <= 1e-9:
                continue
            midpoint = 0.5 * (leg_start + leg_end)
            layer_index = _layer_index(midpoint, boundaries)
            velocity = (
                model.vp[layer_index] if phase == "P" else model.vs[layer_index]
            )
            gradient = 0.0 if gradients is None else float(gradients[layer_index])
            end_velocity = float(velocity)
            if gradient != 0.0:
                top = float(boundaries[layer_index])
                end_velocity = float(velocity + gradient * (leg_end - top))
                velocity = velocity + gradient * (leg_start - top)
            legs.append(
                PathLeg(
                    layer_index=layer_index,
                    phase=phase,
                    z_start=float(leg_start),
                    z_end=float(leg_end),
                    thickness=float(abs(leg_end - leg_start)),
                    velocity=float(velocity),
                    end_velocity=end_velocity,
                    gradient=gradient,
                )
            )

    return legs


def _outgoing_leg(
    legs: Sequence[PathLeg],
    segments: Sequence[dict],
    interactions: Sequence[dict],
) -> list[PathLeg]:
    """Leg of zero length for the outgoing wave of a receiver on the last interaction.

    *legs* are the legs of the *segments*.  Returns an empty list if the path
    ends with a leg.
    """
    outgoing = _outgoing_wave(segments, interactions)
    if outgoing is None:
        return []
    velocity, direction, gradient = outgoing
    last = legs[-1]
    return [PathLeg(
        # The next layer for a transmission, the same one for a reflection.
        layer_index=last.layer_index + int(0.5 * (last.direction + direction)),
        phase=normalize_phase(interactions[-1]["out_phase"]),
        z_start=last.z_end,
        z_end=float(np.nextafter(last.z_end, direction * np.inf)),
        thickness=0.0,
        velocity=velocity,
        end_velocity=velocity,
        gradient=gradient,
    )]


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
    if horizontal < 1e-10:      # one point for the solver, with the time 0
        return _empty_sensitivity(False, "Sensitivity is undefined for coincident endpoints.")

    phase = normalize_phase(source_phase)
    # As in the solver, the ray runs in the layer of the shallower endpoint.
    layer_index = _layer_index(min(float(source[2]), float(receiver[2])), model.depths)
    gradients = model.gradient(phase) if model.has_gradients else None
    if gradients is not None and gradients[layer_index] != 0.0:
        return _arc_sensitivity(model, source, receiver, phase, layer_index)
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
    lever = float(source[2]) - float(model.depths[layer_index])
    kwargs[f"dtravel_time_d{prefix}_gradient"] = np.array([-lever * horizontal / velocity**2])
    kwargs[f"dray_parameter_d{prefix}_gradient"] = np.array([-lever / velocity**2])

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


def _gradient_fields(
    layer_indices: np.ndarray,
    phases: np.ndarray,
    dtime: np.ndarray,
    dparameter: np.ndarray,
) -> dict[str, np.ndarray]:
    """Group per-leg gradient derivatives into the four gradient fields."""
    fields = {}
    for name, mask in (("vp", phases == "P"), ("vs", phases != "P")):
        _, dtime_grouped, dparameter_grouped = _group_layer_derivatives(
            layer_indices, mask, dtime, dparameter
        )
        fields[f"dtravel_time_d{name}_gradient"] = dtime_grouped
        fields[f"dray_parameter_d{name}_gradient"] = dparameter_grouped
    return fields


def _leg_integrals(
    h: np.ndarray,
    va: np.ndarray,
    vb: np.ndarray,
    g: np.ndarray,
    p: float,
    ca: np.ndarray,
    cb: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r"""Depth integrals of legs with a linear velocity, without division by *g*.

    A leg of thickness :math:`h` runs from the velocity :math:`v_a` and the
    cosine :math:`c_a` at its top to :math:`v_b` and :math:`c_b` at its
    bottom.  With :math:`w` the depth below the top of the leg, the
    function returns

    .. math::

       J_0 = \int \frac{\mathrm{d}w}{v^2 c}, \quad
       M_0 = \int \frac{p\,\mathrm{d}w}{c^3}, \quad
       J_1 = \int \frac{w\,\mathrm{d}w}{v^2 c}, \quad
       M_1 = \int \frac{w\,\mathrm{d}w}{c^3}.

    :math:`-J_0` and :math:`M_0` are the changes of the intercept time and
    of the offset of the leg when its velocity line moves by 1 m/s;
    :math:`J_1` and :math:`M_1` add the lever of a gradient change.
    """
    S = ca * vb + cb * va
    J0 = h * (va + vb) / (va * vb * S)
    M0 = p * h * (va + vb) / (ca * cb * S)
    K = h * (va + vb) / (va * va * cb + vb * vb * ca)
    J1 = K * h * cb * va / (vb * S) + g * K**3 * _atanh_remainder(g * K)
    # 1 - p^2 va vb, written without cancellation near grazing incidence.
    one_minus = 0.5 * (ca * ca + cb * cb) + 0.5 * (p * (va - vb)) ** 2
    M1 = h * h / (cb * (one_minus + ca * cb))
    return J0, M0, J1, M1


def _leg_tops(legs: Sequence[PathLeg]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Velocities at the top and the bottom of each leg, and the depth of its top."""
    down = np.array([leg.direction > 0.0 for leg in legs])
    v_start = np.array([leg.velocity for leg in legs], dtype=np.float64)
    v_end = np.array([leg.end_velocity for leg in legs], dtype=np.float64)
    z_top = np.array([min(leg.z_start, leg.z_end) for leg in legs], dtype=np.float64)
    return np.where(down, v_start, v_end), np.where(down, v_end, v_start), z_top


def _interface_terms(
    model: ModelArrays,
    legs: Sequence[PathLeg],
    eta_start: np.ndarray,
    eta_end: np.ndarray,
    x_start: np.ndarray,
    x_end: np.ndarray,
    dtime_shift: np.ndarray,
    doffset_shift: np.ndarray,
    starts: Sequence[int] = (0,),
) -> tuple[list[int], list[float], list[float]]:
    """Time and offset derivatives with respect to the interface depths.

    Moving an interface changes the length of the legs that end at it, at
    the vertical slowness *eta* and the offset rate *x* of the moving end,
    which are positive where the ray moves downward.  It also moves the
    velocity line of the layer below it, which changes every leg in that
    layer by minus its gradient times *dtime_shift* and *doffset_shift*, the
    changes for a line moved by 1 m/s.

    *starts* holds the indices of the legs that start a connected path.  The
    two ends of each path are left out, because they do not move with an
    interface at their depth.
    """
    depths = model.depths
    layer_indices = np.array([leg.layer_index for leg in legs], dtype=np.int64)
    gradients = np.array([leg.gradient for leg in legs], dtype=np.float64)
    # Rows that bound each leg in the direction of the ray.  A leg can also end
    # inside its layer, where an arc begins at the depth of an endpoint.
    start_rows = np.where(eta_start > 0.0, layer_indices, layer_indices + 1)
    end_rows = np.where(eta_end > 0.0, layer_indices + 1, layer_indices)
    z_start = np.array([leg.z_start for leg in legs], dtype=np.float64)
    z_end = np.array([leg.z_end for leg in legs], dtype=np.float64)
    inner_start, inner_end = np.ones(len(legs), dtype=bool), np.ones(len(legs), dtype=bool)
    for start in starts:
        inner_start[start:start + 1] = False
        inner_end[start - 1:][:1] = False
    rows, dtime, doffset = [], [], []
    for row in range(1, len(depths)):
        at_end = inner_end & (end_rows == row) & (np.abs(z_end - depths[row]) <= 1e-8)
        at_start = inner_start & (start_rows == row) & (np.abs(z_start - depths[row]) <= 1e-8)
        moved = (layer_indices == row) & (gradients != 0.0)
        if not (np.any(at_end) or np.any(at_start) or np.any(moved)):
            continue
        shift = np.where(moved, -gradients, 0.0)
        rows.append(row)
        dtime.append(float(
            np.sum(at_end * eta_end - at_start * eta_start) + np.sum(shift * dtime_shift)
        ))
        doffset.append(float(
            np.sum(at_end * x_end - at_start * x_start) + np.sum(shift * doffset_shift)
        ))
    return rows, dtime, doffset


def _path_sensitivity(
    model: ModelArrays,
    source: np.ndarray,
    receiver: np.ndarray,
    legs: Sequence[PathLeg],
    p: float,
    x_p: float,
    c_start: np.ndarray,
    c_end: np.ndarray,
    J0: np.ndarray,
    M0: np.ndarray,
    J1: np.ndarray,
    M1: np.ndarray,
) -> RaySensitivity:
    r"""Sensitivity record of a path from the depth integrals of its legs.

    *c_start* and *c_end* are the cosines at the start and the end of each
    leg, positive where the ray moves downward, and the integrals are those
    of :func:`_leg_integrals`.  At fixed :math:`p`, a velocity change moves
    the intercept time of a leg by :math:`-J_0` and its offset by
    :math:`M_0`; a gradient change of layer :math:`k` adds the lever
    :math:`z_a - D_k` of the leg top :math:`z_a`, which gives
    :math:`-(z_a - D_k)\,J_0 - J_1` and :math:`(z_a - D_k)\,M_0 + p\,M_1`.
    As in :func:`compute_ray_sensitivity`, these are the changes of the time
    between fixed endpoints, and :math:`p_m = -X_m/X_p`.
    """
    layer_indices = np.array([leg.layer_index for leg in legs], dtype=np.int64)
    phases = np.array([leg.phase for leg in legs])
    lever = _leg_tops(legs)[2] - model.depths[layer_indices]
    vp_indices, dtime_dvp, dparameter_dvp = _group_layer_derivatives(
        layer_indices, phases == "P", -J0, -M0 / x_p
    )
    vs_indices, dtime_dvs, dparameter_dvs = _group_layer_derivatives(
        layer_indices, phases != "P", -J0, -M0 / x_p
    )
    gradient_fields = _gradient_fields(
        layer_indices, phases, -lever * J0 - J1, -(lever * M0 + p * M1) / x_p
    )

    # Vertical slowness and offset rate at the start and the end of each leg.
    v_start = np.array([leg.velocity for leg in legs], dtype=np.float64)
    v_end = np.array([leg.end_velocity for leg in legs], dtype=np.float64)
    eta_start, eta_end = c_start / v_start, c_end / v_end
    x_start, x_end = p * v_start / c_start, p * v_end / c_end
    rows, dtime_interfaces, doffset_interfaces = _interface_terms(
        model, legs, eta_start, eta_end, x_start, x_end, -J0, M0,
    )

    delta = receiver - source
    horizontal = float(np.hypot(delta[0], delta[1]))
    ux, uy = (delta[0] / horizontal, delta[1] / horizontal) if horizontal > 1e-12 else (0.0, 0.0)
    return RaySensitivity(
        vp_layer_indices=vp_indices,
        dtravel_time_dvp=dtime_dvp,
        dray_parameter_dvp=dparameter_dvp,
        vs_layer_indices=vs_indices,
        dtravel_time_dvs=dtime_dvs,
        dray_parameter_dvs=dparameter_dvs,
        interface_indices=np.asarray(rows, dtype=np.int64),
        dtravel_time_dinterface_depths=np.asarray(dtime_interfaces, dtype=np.float64),
        dray_parameter_dinterface_depths=-np.asarray(doffset_interfaces, dtype=np.float64) / x_p,
        dtravel_time_dsource=np.array([-p * ux, -p * uy, -eta_start[0]]),
        dtravel_time_dreceiver=np.array([p * ux, p * uy, eta_end[-1]]),
        dray_parameter_dsource=np.array([-ux / x_p, -uy / x_p, x_start[0] / x_p]),
        dray_parameter_dreceiver=np.array([ux / x_p, uy / x_p, -x_end[-1] / x_p]),
        ray_parameter=p,
        doffset_dray_parameter=x_p,
        **gradient_fields,
    )


def _gradient_ray_sensitivity(
    model: ModelArrays,
    source: np.ndarray,
    receiver: np.ndarray,
    legs: Sequence[PathLeg],
    p: float,
    q: float | None,
) -> RaySensitivity:
    """Differentiate a ray whose legs include layers with velocity gradients."""
    h = np.array([leg.thickness for leg in legs], dtype=np.float64)
    g = np.array([leg.gradient for leg in legs], dtype=np.float64)
    direction = np.array([leg.direction for leg in legs], dtype=np.float64)
    va, vb, _ = _leg_tops(legs)
    if q is not None and np.isfinite(q):
        vmax = max(float(np.max(va[h > 0.0])), float(np.max(vb[h > 0.0])))
        ca_squared = (1.0 + (1.0 - (va / vmax) ** 2) * q * q) / (1.0 + q * q)
        cb_squared = (1.0 + (1.0 - (vb / vmax) ** 2) * q * q) / (1.0 + q * q)
    else:
        ca_squared, cb_squared = 1.0 - (p * va) ** 2, 1.0 - (p * vb) ** 2
    if np.any(ca_squared <= 0.0) or np.any(cb_squared <= 0.0):
        return _empty_sensitivity(False, "The ray is critical or evanescent.")
    ca, cb = np.sqrt(ca_squared), np.sqrt(cb_squared)
    x_p = float(np.sum(h * (va + vb) / (ca * cb * (ca + cb))))
    if not np.isfinite(x_p) or x_p <= 0.0:
        return _empty_sensitivity(False, "The offset derivative is not positive and finite.")
    down = direction > 0.0
    return _path_sensitivity(
        model, source, receiver, legs, p, x_p,
        direction * np.where(down, ca, cb), direction * np.where(down, cb, ca),
        *_leg_integrals(h, va, vb, g, p, ca, cb),
    )


def compute_turning_ray_sensitivity(
    model: ModelArrays,
    source: np.ndarray,
    receiver: np.ndarray,
    branch: TurningBranch,
    s: float,
) -> RaySensitivity:
    r"""Differentiate the ray of a turning *branch* at its variable *s*.

    The path has legs between the endpoints and the edge of the turning
    layer, and an arc from there to the turning point and back (see
    :mod:`laytracer.turning`).  With the velocity :math:`v_e` and the cosine
    :math:`c_e` at the edge, the offset and the intercept time of the arc are

    .. math::

       X_a = \frac{2 u c_e}{|g|}, \qquad
       \tau_a = \frac{2\,(\operatorname{atanh} c_e - c_e)}{|g|}.

    The turning point moves with the velocity, and the integral :math:`M_0`
    of :func:`_leg_integrals` has no finite value up to it.  The derivatives
    of :math:`X_a` and :math:`\tau_a` at fixed :math:`p` give the values that
    take the place of the four integrals, with the edge as the top of the leg:

    .. math::

       J_0 = \frac{2 c_e}{|g|\,v_e}, \quad
       M_0 = -\frac{2 p v_e}{|g|\,c_e}, \quad
       J_1 = \frac{\tau_a}{g}, \quad
       M_1 = -\frac{X_a}{g\,p}.

    The arc adds :math:`-2u^2/(|g|\,c_e)` to :math:`X_p`.  At a fold of the
    branch, :math:`X_p = 0`, and :math:`p` has no derivatives.  The record is
    invalid where the terms of :math:`X_p` cancel to a relative 1e-6, which is
    within nanometres of the offset of the fold.
    """
    source = np.asarray(source, dtype=np.float64)
    receiver = np.asarray(receiver, dtype=np.float64)
    g, z_e, v_e = branch.g, branch.z_edge, branch.v_edge
    gw = g * (s * s)
    u = branch.u0 + gw
    p = 1.0 / u

    def _legs(z_start, z_end):
        segment = {"start_z": z_start, "end_z": z_end, "phase": branch.phase}
        return compile_path_legs(model, [segment])

    def _cosine(v):
        # The velocity of the turning point minus v, as in the branch.
        return np.sqrt((np.maximum(branch.u0 - v, 0.0) + gw) * (u + v)) / u

    legs_before = _legs(float(source[2]), z_e)
    legs = legs_before + _legs(z_e, float(receiver[2]))
    h = np.array([leg.thickness for leg in legs], dtype=np.float64)
    leg_g = np.array([leg.gradient for leg in legs], dtype=np.float64)
    direction = np.array([leg.direction for leg in legs], dtype=np.float64)
    va, vb, _ = _leg_tops(legs)
    ca, cb, c_e = _cosine(va), _cosine(vb), float(_cosine(v_e))
    turn = 2.0 * u * u / (g * c_e)
    x_p = float(np.sum(h * (va + vb) / (ca * cb * (ca + cb)))) - turn
    if not math.isfinite(x_p) or abs(x_p) <= 1e-6 * turn:
        return _empty_sensitivity(
            False, "The ray lies at a fold of its branch, where dX/dp is zero."
        )

    # The arc is one leg from the edge back to the edge, between the others.
    down = direction > 0.0
    sign = 1.0 if branch.below else -1.0
    arc = PathLeg(branch.layer, branch.phase, z_e, z_e, (u - v_e) / g, v_e, v_e, branch.g_signed)
    position = len(legs_before)
    values = (
        direction * np.where(down, ca, cb), direction * np.where(down, cb, ca),
        *_leg_integrals(h, va, vb, leg_g, p, ca, cb),
    )
    arc_values = (
        sign * c_e, -sign * c_e, 2.0 * c_e / (g * v_e), -2.0 * p * v_e / (g * c_e),
        2.0 * c_e**3 * float(_atanh_remainder(c_e)) / (g * branch.g_signed),
        -2.0 * u * u * c_e / (g * branch.g_signed),
    )
    return _path_sensitivity(
        model, source, receiver, legs[:position] + [arc] + legs[position:], p, x_p,
        *(np.insert(value, position, arc_value) for value, arc_value in zip(values, arc_values)),
    )


def _asinh_remainder(s: np.ndarray) -> np.ndarray:
    r"""Return :math:`(1/\sqrt{1+s^2} - \operatorname{asinh}(s)/s)/s^2` without cancellation."""
    small = np.abs(s) < 0.1
    # sum over n >= 1 of (-1)^n binom(2n, n) / 4^n * 2n / (2n + 1) * s^(2n - 2)
    total, a_n, s2 = 0.0, 1.0, np.where(small, s * s, 0.0)
    for n in range(1, 10):
        a_n *= (2 * n - 1) / (2 * n)
        total += (-1) ** n * a_n * (2 * n) / (2 * n + 1) * s2 ** (n - 1)
    s = np.where(small, 1.0, s)
    return np.where(small, total, (1.0 / np.sqrt(1.0 + s * s) - np.arcsinh(s) / s) / (s * s))


def _arc_sensitivity(
    model: ModelArrays,
    source: np.ndarray,
    receiver: np.ndarray,
    phase: str,
    layer_index: int,
) -> RaySensitivity:
    r"""Differentiate the arc between two endpoints in one gradient layer.

    With the endpoint velocities :math:`v_1, v_2`, the distance :math:`r`
    and :math:`W = \sqrt{v_1 v_2 + g^2 r^2/4}` (see :func:`laytracer.solver.solve`),

    .. math::

       \frac{\partial T}{\partial v_i} = -\frac{r}{2 v_i W}, \quad
       \frac{\partial p}{\partial v_1} = -\frac{p\,v_2}{2W^2}, \quad
       \frac{\partial p}{\partial g} = -\frac{p\,g\,r^2}{4W^2},

    and :math:`\partial T/\partial g` at fixed :math:`v_1, v_2` from the
    :math:`\operatorname{asinh}` form of :math:`T`.  The endpoint
    derivatives of :math:`T` are the slowness vectors of the arc, with the
    signed cosines :math:`c_1, c_2` of :func:`laytracer.solver.solve`.  An
    arc that turns has a negative :math:`X_p = r W/(c_1 c_2)`.
    """
    phase = normalize_phase(phase)
    p_wave = phase == "P"
    top = float(model.depths[layer_index])
    g = float(model.gradient(phase)[layer_index])
    velocity = float((model.vp if p_wave else model.vs)[layer_index])
    z1, z2 = float(source[2]), float(receiver[2])
    v1, v2 = velocity + g * (z1 - top), velocity + g * (z2 - top)
    delta = np.asarray(receiver, dtype=np.float64) - np.asarray(source, dtype=np.float64)
    X = float(np.hypot(delta[0], delta[1]))
    dz = z2 - z1
    r = math.hypot(X, dz)
    root12 = math.sqrt(v1 * v2)
    W2 = v1 * v2 + 0.25 * (g * r) ** 2
    W = math.sqrt(W2)
    p = X / (r * W)
    c1 = (g * r * r + 2.0 * v1 * dz) / (2.0 * r * W)
    c2 = (2.0 * v2 * dz - g * r * r) / (2.0 * r * W)
    s = abs(g) * r / (2.0 * root12)

    dt_dv1, dt_dv2 = -r / (2.0 * v1 * W), -r / (2.0 * v2 * W)
    dt_dg = (r / root12) * _asinh_remainder(s) * g * r * r / (4.0 * v1 * v2)
    dp_dv1, dp_dv2 = -p * v2 / (2.0 * W2), -p * v1 / (2.0 * W2)
    dp_dg = -p * g * r * r / (4.0 * W2)
    lever1, lever2 = z1 - top, z2 - top

    prefix = "vp" if p_wave else "vs"
    other = "vs" if p_wave else "vp"
    fields = {
        f"{prefix}_layer_indices": np.array([layer_index], dtype=np.int64),
        f"dtravel_time_d{prefix}": np.array([dt_dv1 + dt_dv2]),
        f"dray_parameter_d{prefix}": np.array([dp_dv1 + dp_dv2]),
        f"dtravel_time_d{prefix}_gradient": np.array([dt_dg + dt_dv1 * lever1 + dt_dv2 * lever2]),
        f"dray_parameter_d{prefix}_gradient": np.array([dp_dg + dp_dv1 * lever1 + dp_dv2 * lever2]),
        f"{other}_layer_indices": np.empty(0, dtype=np.int64),
        f"dtravel_time_d{other}": np.empty(0),
        f"dray_parameter_d{other}": np.empty(0),
    }
    # The top of the layer moves its velocity line; the first row is no interface.
    if layer_index >= 1:
        rows = np.array([layer_index], dtype=np.int64)
        dtime_rows = np.array([-g * (dt_dv1 + dt_dv2)])
        dparameter_rows = np.array([-g * (dp_dv1 + dp_dv2)])
    else:
        rows, dtime_rows, dparameter_rows = np.empty(0, dtype=np.int64), np.empty(0), np.empty(0)

    ux, uy = (delta[0] / X, delta[1] / X) if X > 1e-12 else (0.0, 0.0)
    dp_dx = c1 * c2 / (r * W)
    dp_ddz = -p * dz * (1.0 / (r * r) + g * g / (4.0 * W2))
    return RaySensitivity(
        **fields,
        interface_indices=rows,
        dtravel_time_dinterface_depths=dtime_rows,
        dray_parameter_dinterface_depths=dparameter_rows,
        dtravel_time_dsource=np.array([-p * ux, -p * uy, -c1 / v1]),
        dtravel_time_dreceiver=np.array([p * ux, p * uy, c2 / v2]),
        dray_parameter_dsource=np.array([-ux * dp_dx, -uy * dp_dx, -dp_ddz + g * dp_dv1]),
        dray_parameter_dreceiver=np.array([ux * dp_dx, uy * dp_dx, dp_ddz + g * dp_dv2]),
        ray_parameter=p,
        doffset_dray_parameter=r * W / (c1 * c2) if c1 * c2 != 0.0 else np.inf,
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
    legs += _outgoing_leg(legs, segments, interactions)

    p = float(ray_parameter)
    if model.has_gradients:
        if len(legs) == 1 and legs[0].gradient != 0.0:
            return _arc_sensitivity(model, source, receiver, legs[0].phase, legs[0].layer_index)
        return _gradient_ray_sensitivity(model, source, receiver, legs, p, q)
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
    # A small gradient changes the velocity of a leg by its lever, the depth
    # of the leg midpoint below the top of its layer, times the gradient.
    lever = np.array([0.5 * (leg.z_start + leg.z_end) for leg in legs]) - model.depths[layer_indices]
    gradient_fields = _gradient_fields(
        layer_indices, phases, lever * dtime_dvelocity, lever * dparameter_dvelocity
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
        **gradient_fields,
    )


def compute_head_wave_sensitivity(
    model: ModelArrays,
    source: np.ndarray,
    receiver: np.ndarray,
    path: _HeadWavePath,
    interface_index: int,
    glide_layer: int,
    glide_velocity: float,
) -> RaySensitivity:
    r"""Differentiate one head wave at fixed horizontal offset.

    The head wave of *path* runs along the interface in row
    *interface_index* of the model ``Depth`` array, in *glide_layer*, at the
    velocity :math:`v_n` of its phase there, *glide_velocity*.  Its ray
    parameter :math:`p = 1/v_n` does not depend on the geometry, so
    :math:`X_p` is infinite and the only ray-parameter derivative is
    :math:`p_{v_n} = -1/v_n^2`.  The time
    :math:`T = pX + \sum_j h_j c_j / v_j`, with
    :math:`c_j = \sqrt{1 - p^2 v_j^2}` on the legs, has the leg derivatives
    :math:`T_{v_j} = -h_j/(v_j^2 c_j)` and :math:`T_{h_j} = c_j/v_j` of
    :func:`compute_ray_sensitivity`, and

    .. math::

       \frac{\partial T}{\partial v_n} = -\frac{L}{v_n^2}, \qquad
       L = X - \sum_j \frac{h_j p v_j}{c_j},

    where :math:`L` is the length of the path along the interface and
    :math:`v_j` the velocity of the phase that the wave has in that layer.
    With the vertical slownesses :math:`\eta = \sqrt{1/v^2 - p^2}` of the
    waves that meet and leave the interface, and :math:`s = 1` for a leg
    above it and -1 for a leg below it, the derivative with respect to the
    depth :math:`d` of the interface is

    .. math::

       \frac{\partial T}{\partial d} =
       s_{\mathrm{in}}\,\eta_{\mathrm{in}} + s_{\mathrm{out}}\,\eta_{\mathrm{out}}.

    An endpoint on the interface takes its depth derivative from the layer on
    its side in *path*, where the head wave exists.  Legs in layers with a
    velocity gradient use the integrals of :func:`_leg_integrals` at
    :math:`p = 1/v_n`.

    :math:`v_n` is the velocity line of *glide_layer* at the interface, so
    its derivatives follow from those of that line.  In a model with velocity
    gradients, a layer on the side of the endpoints can carry the wave, at
    the largest velocity of its legs; its legs and the wave then share its
    derivatives.  At an interface without a velocity jump, the derivatives
    with respect to the two velocity lines at the interface are one-sided.
    """
    source = np.asarray(source, dtype=np.float64)
    receiver = np.asarray(receiver, dtype=np.float64)
    v_n = float(glide_velocity)
    p = 1.0 / v_n
    depth = float(model.depths[interface_index])
    side_source, side_receiver = path.sides
    source_legs = compile_path_legs(model, path.source_leg)
    receiver_legs = compile_path_legs(model, path.receiver_leg)
    receiver_legs += _outgoing_leg(receiver_legs, path.receiver_leg, path.interactions)
    legs = source_legs + receiver_legs
    h = np.array([leg.thickness for leg in legs], dtype=np.float64)
    v = np.array([leg.velocity for leg in legs], dtype=np.float64)

    delta = receiver - source
    horizontal = float(np.hypot(delta[0], delta[1]))
    layer_indices = np.array([leg.layer_index for leg in legs] + [glide_layer], dtype=np.int64)
    phases = np.array([leg.phase for leg in legs] + [path.phase])
    # Lever of a gradient change: the depth of the leg midpoint, or of the
    # interface for the layer that carries the head wave, below the layer top.
    lever = np.append(
        [0.5 * (leg.z_start + leg.z_end) for leg in legs], depth
    ) - model.depths[layer_indices]

    if model.has_gradients:
        g = np.array([leg.gradient for leg in legs], dtype=np.float64)
        va, vb, z_top = _leg_tops(legs)
        # A leg in the layer that carries the wave reaches v_n at the interface.
        ca = np.sqrt(np.maximum((v_n - va) * (v_n + va), 0.0)) / v_n
        cb = np.sqrt(np.maximum((v_n - vb) * (v_n + vb), 0.0)) / v_n
        glide_length = max(
            horizontal - float(np.sum(h * (va + vb) / (v_n * (ca + cb)))), 0.0
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            J0, _, J1, _ = _leg_integrals(h, va, vb, g, p, ca, cb)
        dtime_dvelocity = np.append(-J0, -glide_length / v_n**2)
        dparameter_dvelocity = np.append(np.zeros(len(legs)), -1.0 / v_n**2)
        dtime_dgradient = np.append(
            -(z_top - model.depths[layer_indices[:-1]]) * J0 - J1,
            -lever[-1] * glide_length / v_n**2,
        )
        down = np.array([leg.direction > 0.0 for leg in legs], dtype=bool)
        v_end_legs = np.array([leg.end_velocity for leg in legs], dtype=np.float64)
        c_start, c_end = np.where(down, ca, cb), np.where(down, cb, ca)
        eta_start, eta_end_legs = c_start / v, c_end / v_end_legs
    else:
        c = np.sqrt((v_n - v) * (v_n + v)) / v_n
        glide_length = max(horizontal - float(np.sum(h * p * v / c)), 0.0)
        dtime_dvelocity = np.append(-h / (v**2 * c), -glide_length / v_n**2)
        dparameter_dvelocity = np.append(np.zeros(len(legs)), -1.0 / v_n**2)
        dtime_dgradient = lever * dtime_dvelocity
    vp_indices, dtime_dvp, dparameter_dvp = _group_layer_derivatives(
        layer_indices, phases == "P", dtime_dvelocity, dparameter_dvelocity
    )
    vs_indices, dtime_dvs, dparameter_dvs = _group_layer_derivatives(
        layer_indices, phases != "P", dtime_dvelocity, dparameter_dvelocity
    )
    gradient_fields = _gradient_fields(
        layer_indices, phases, dtime_dgradient, lever * dparameter_dvelocity
    )

    # Vertical slownesses of the waves that meet and leave the interface.
    eta_in, eta_out = (
        float(np.sqrt(max((v_n - v_end) * (v_n + v_end), 0.0))) / (v_n * v_end)
        for v_end, _ in path.side_waves
    )
    # Each endpoint has its own path to the interface.
    if model.has_gradients:
        sign = np.where(down, 1.0, -1.0)
        rows, dtime_rows, _ = _interface_terms(
            model, legs, sign * eta_start, sign * eta_end_legs,
            sign * eta_start, sign * eta_end_legs, -J0, -J0, starts=(0, len(source_legs)),
        )
        dtime_by_row = dict(zip(rows, dtime_rows))
        if side_source != side_receiver:
            # The legs end in the layers on the two sides of the interface.
            if source_legs:
                eta_in = eta_end_legs[len(source_legs) - 1]
            if receiver_legs:
                eta_out = eta_start[len(source_legs)]
        # The head interface: both legs reach it, and it moves the velocity
        # line of the layer below it.  A wave in the layer above it runs at
        # the velocity of that layer at the interface: v_n grows with the
        # depth of the interface and falls with the depth of the layer top.
        glide_gradients = model.gradient(path.phase)
        glide_gradient = 0.0
        if glide_layer < interface_index and glide_gradients is not None:
            glide_gradient = float(glide_gradients[glide_layer])
        dtime_glide = glide_length * glide_gradient / v_n**2
        dtime_by_row[interface_index] = (
            dtime_by_row.get(interface_index, 0.0) - dtime_glide
            + float(side_source * eta_in + side_receiver * eta_out)
        )
        dparameter_by_row = {interface_index: -glide_gradient / v_n**2}
        # The first row is no interface.  No leg gives the row of the layer top
        # if the wave runs beyond the interface, or if both endpoints are on it.
        if glide_gradient != 0.0 and glide_layer >= 1:
            dtime_by_row[glide_layer] = dtime_by_row.get(glide_layer, 0.0) + dtime_glide
            dparameter_by_row[glide_layer] = glide_gradient / v_n**2
        source_eta = eta_start[0] if source_legs else eta_in
        receiver_eta = eta_end_legs[-1] if receiver_legs else eta_out
    else:
        dtime_by_row = {interface_index: side_source * eta_in + side_receiver * eta_out}
        eta = c / v
        for leg, leg_eta in ((source_legs, eta[:len(source_legs)]),
                             (receiver_legs, eta[len(source_legs):])):
            for row, thickness_coeff in _interface_coefficients(leg).items():
                dtime_by_row[row] = dtime_by_row.get(row, 0.0) + float(
                    np.sum(thickness_coeff * leg_eta)
                )
        dparameter_by_row = {}
        source_eta = c[0] / v[0] if source_legs else eta_in
        receiver_eta = c[-1] / v[-1] if receiver_legs else eta_out
    interface_indices = sorted(dtime_by_row)
    dtime_interfaces = [dtime_by_row[row] for row in interface_indices]
    dparameter_interfaces = [dparameter_by_row.get(row, 0.0) for row in interface_indices]

    if horizontal > 1e-12:
        ux, uy = delta[0] / horizontal, delta[1] / horizontal
    else:
        ux, uy = 0.0, 0.0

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
        dtravel_time_dsource=np.array([-p * ux, -p * uy, -side_source * source_eta]),
        dtravel_time_dreceiver=np.array([p * ux, p * uy, -side_receiver * receiver_eta]),
        dray_parameter_dsource=np.zeros(3),
        dray_parameter_dreceiver=np.zeros(3),
        ray_parameter=p,
        doffset_dray_parameter=np.inf,
        **gradient_fields,
    )


def _delta_for_indices(values, indices: np.ndarray, name: str) -> np.ndarray:
    """Extract a sparse derivative-compatible perturbation array."""
    if values is None:
        return np.zeros(indices.size, dtype=np.float64)
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional full-model array.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite perturbations.")
    if indices.size and array.size <= int(np.max(indices)):
        raise ValueError(f"{name} does not contain every referenced model index.")
    return array[indices]


def _endpoint_delta(values, name: str) -> np.ndarray:
    """Return one three-component endpoint perturbation."""
    if values is None:
        return np.zeros(3, dtype=np.float64)
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (3,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite three-component vector.")
    return array


def linearized_ray_change(
    sensitivity: RaySensitivity,
    *,
    delta_vp=None,
    delta_vs=None,
    delta_interface_depths=None,
    delta_source=None,
    delta_receiver=None,
) -> LinearizedRayChange:
    r"""Predict first-order output changes for one fixed-topology ray.

    Parameters
    ----------
    sensitivity : RaySensitivity
        Valid sparse sensitivity record returned by :func:`trace_rays`.
    delta_vp, delta_vs : array-like, optional
        Full model-row-indexed velocity perturbations (m/s).
    delta_interface_depths : array-like, optional
        Full model-row-indexed interface-depth perturbations (m).
    delta_source, delta_receiver : array-like, optional
        Three-component endpoint-coordinate perturbations (m).

    Returns
    -------
    LinearizedRayChange
        First-order traveltime and physical ray-parameter changes.

    Notes
    -----
    Omitted perturbations are treated as zero. The calculation is valid only
    while the ray topology represented by ``sensitivity`` remains unchanged.
    """
    if not isinstance(sensitivity, RaySensitivity):
        raise TypeError("sensitivity must be a RaySensitivity object.")
    if not sensitivity.valid:
        reason = sensitivity.reason or "unspecified reason"
        raise ValueError(f"Cannot use an invalid sensitivity: {reason}")

    vp = _delta_for_indices(delta_vp, sensitivity.vp_layer_indices, "delta_vp")
    vs = _delta_for_indices(delta_vs, sensitivity.vs_layer_indices, "delta_vs")
    interfaces = _delta_for_indices(
        delta_interface_depths,
        sensitivity.interface_indices,
        "delta_interface_depths",
    )
    source = _endpoint_delta(delta_source, "delta_source")
    receiver = _endpoint_delta(delta_receiver, "delta_receiver")

    delta_time = (
        np.dot(sensitivity.dtravel_time_dvp, vp)
        + np.dot(sensitivity.dtravel_time_dvs, vs)
        + np.dot(sensitivity.dtravel_time_dinterface_depths, interfaces)
        + np.dot(sensitivity.dtravel_time_dsource, source)
        + np.dot(sensitivity.dtravel_time_dreceiver, receiver)
    )
    delta_parameter = (
        np.dot(sensitivity.dray_parameter_dvp, vp)
        + np.dot(sensitivity.dray_parameter_dvs, vs)
        + np.dot(sensitivity.dray_parameter_dinterface_depths, interfaces)
        + np.dot(sensitivity.dray_parameter_dsource, source)
        + np.dot(sensitivity.dray_parameter_dreceiver, receiver)
    )
    return LinearizedRayChange(float(delta_time), float(delta_parameter))
