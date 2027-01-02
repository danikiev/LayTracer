r"""
High-level multi-ray tracing interface.

Provides :func:`trace_rays`, the main entry point for tracing all
source-receiver pairs through a 1-D layered velocity model, with
optional parallel execution using the ``loky`` backend.
"""

from __future__ import annotations

import math
import sys
import time
import warnings
from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np
import pandas as pd
import psutil
from joblib import Parallel, delayed, parallel_config

from .batch import can_trace, trace_tile
from .model import (
    LayerDip,
    ModelArrays,
    _gradient_keys,
    _lone_leg_layer,
    _segment_between,
    build_layer_stack,
    normalize_phase,
    velocity_key,
)
from .sensitivity import (
    RaySensitivity,
    _empty_sensitivity,
    _sensitivities_with_dip,
    compute_head_wave_sensitivity,
    compute_ray_sensitivity,
    compute_turning_ray_sensitivity,
)
from .solver import (
    _TIE_RTOL,
    SolveDiagnostics,
    _head_wave_exists,
    _head_wave_times,
    _HeadWavePath,
    _Needs,
    _no_ray,
    _normalize_transcoef_method,
    _solve_head_wave,
    solve,
    transmission_product,
)
from .turning import (
    direct_branches,
    direct_channel,
    direct_runs,
    direct_turning_rays,
    interface_glide,
    interface_side,
    interface_waves,
)


TRACE_OUTPUTS = frozenset({
    "travel_times",
    "rays",
    "ray_parameters",
    "tstar",
    "spreading",
    "trans_product",
    "complex_coefficient_product",
    "diagnostics",
    "sensitivities",
    "branches",
    "doffset_dray_parameter",
    "endpoint_cosines",
    "wavefront_curvatures",
    "endpoint_directions",
    "turning_layers",
    "kmah_indices",
})
DEFAULT_REQUESTED = ("travel_times", "rays", "ray_parameters")

# Parallel task sizing (see the Notes of trace_rays). Tasks return compact
# columns that are copied into the output as soon as they finish, so these
# bound the transient memory and the scheduling granularity, not the output.
_TASKS_PER_WORKER = 16
_MAX_RAYS_PER_TASK = 65_536
_MAX_BYTES_PER_TASK = 16 * 2**20

# Default numbers of rays up to which a call runs without workers: for calls
# that the batch solver can trace, and for the others.
_SEQUENTIAL_LIMIT_BATCH = 1_000_000
_SEQUENTIAL_LIMIT = 10_000

# Per-ray result tuple layout shared by _trace_one and _trace_one_many. Head-wave
# and first-arrival tuples append the branch, and the direct wave of a phase with
# velocity gradients appends the branch, the turning layer and the KMAH index; a
# shorter tuple means branch -1, turning layer -1 and KMAH index 0.
_COLUMNS = (
    "tt", "rays", "p", "tstar", "spread", "trans", "complex", "diagnostics", "sensitivities",
    "dxdp", "cosines", "curvatures", "directions", "branch", "turning", "kmah",
)


class _UnreachableError(ValueError):
    """The itinerary cannot connect the endpoints of one pair.

    :func:`_trace_pair` turns it into a ``ValueError`` with the same message
    without ``dip``, and into NaN outputs of the pair with ``dip``.
    """


@dataclass(frozen=True)
class Interaction:
    """One ordered reflection, transmission or head wave in a prescribed itinerary.

    Parameters
    ----------
    depth : float
        Model-interface depth (m, positive downward): its value in the
        ``Depth`` column, also with ``dip`` in :func:`trace_rays`, which
        accepts a depth within 1e-6 m of an interface and moves it onto the
        interface.
    kind : {"reflect", "transmit", "head"}
        Whether propagation reverses or retains its vertical direction.
        ``"head"`` is a head wave: the ray meets the interface at the
        critical angle, runs along it on the side where the phase along the
        interface is faster, and leaves it at the critical angle. In a model
        with velocity gradients, it is any wave along the interface (see the
        Notes of :func:`trace_rays`).
    outgoing_phase : {"P", "SV", "SH", "S"}
        Phase immediately after the interaction. ``"S"`` is normalized to
        ``"SV"``.
    interface_phase : {"P", "SV", "SH", "S"} or None
        Phase along the interface, only for a head wave. *None*, the default,
        is the phase that meets the interface. ``"S"`` is normalized to
        ``"SV"``.
    """

    depth: float
    kind: str
    outgoing_phase: str
    interface_phase: str | None = None

    def __post_init__(self) -> None:
        depth = float(self.depth)
        kind = str(self.kind).lower()
        if not np.isfinite(depth):
            raise ValueError("Interaction depth must be finite.")
        if kind not in {"reflect", "transmit", "head"}:
            raise ValueError("Interaction kind must be 'reflect', 'transmit' or 'head'.")
        object.__setattr__(self, "depth", depth)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "outgoing_phase", normalize_phase(self.outgoing_phase))
        if self.interface_phase is not None:
            if kind != "head":
                raise ValueError("interface_phase applies only to a head wave.")
            object.__setattr__(self, "interface_phase", normalize_phase(self.interface_phase))


@dataclass(frozen=True)
class RayItinerary:
    """An ordered, fixed-topology phase itinerary.

    Parameters
    ----------
    source_phase : {"P", "SV", "SH", "S"}
        Phase leaving the source. ``"S"`` is normalized to ``"SV"``.
    interactions : sequence of Interaction
        Reflections, transmissions and head waves in the order the ray meets
        them, stored as a tuple. An itinerary with a head wave has one head
        wave and no reflections.
    """

    source_phase: str
    interactions: Sequence[Interaction]

    def __post_init__(self) -> None:
        normalized: list[Interaction] = []
        for interaction in self.interactions:
            if not isinstance(interaction, Interaction):
                raise TypeError("RayItinerary interactions must be Interaction objects.")
            normalized.append(interaction)
        kinds = [interaction.kind for interaction in normalized]
        if "head" in kinds and (kinds.count("head") > 1 or "reflect" in kinds):
            raise ValueError(
                "An itinerary with a head wave must have one head wave and no reflections."
            )
        object.__setattr__(self, "source_phase", normalize_phase(self.source_phase))
        object.__setattr__(self, "interactions", tuple(normalized))


@dataclass
class TraceResult:
    r"""Container for multi-ray tracing results.

    Attributes
    ----------
    travel_times : numpy.ndarray
        Travel times (s), shape ``(n_rays,)``.
    rays : list of numpy.ndarray or None
        Ray paths; each element is shape ``(M_i, 3)`` in the original
        3-D coordinate system.  *None* if not requested.
    ray_parameters : numpy.ndarray or None
        Horizontal slowness *p* for each ray, shape ``(n_rays,)``.  With
        ``dip``, the component of the slowness along the layers.
    tstar : numpy.ndarray or None
        Attenuation operator :math:`t^*` for each ray, shape ``(n_rays,)``.
    spreading : numpy.ndarray or None
        Relative geometrical spreading factor for each ray, shape ``(n_rays,)``.
    trans_product : numpy.ndarray or None
        Real, nonnegative product of interface-coefficient magnitudes along
        each ray.
    source_phase : str or None
        Canonical source phase for this result.
    complex_coefficient_product : numpy.ndarray or None
        Signed/complex cumulative interface coefficient for each ray.
    diagnostics : list of SolveDiagnostics or None
        Per-ray numerical certificates, if requested.
    sensitivities : list of RaySensitivity or None
        Per-ray fixed-topology analytic derivatives, if requested.
    branches : numpy.ndarray or None
        Branch of each ray, shape ``(n_rays,)``: the row of the head-wave
        interface in the ``Depth`` column of the model, or -1 for a ray
        that is not a head wave. With ``first_arrival=True`` it names the
        earliest branch. *None* if not requested.
    doffset_dray_parameter : numpy.ndarray or None
        Derivative :math:`X_p = \partial X/\partial p` of the offset with
        respect to the ray parameter (m^2/s), shape ``(n_rays,)``.  With
        ``dip``, :math:`X` is the offset along the layers.
    endpoint_cosines : numpy.ndarray or None
        Cosines of the angle between the ray and the vertical at the source
        and at the receiver, shape ``(n_rays, 2)``.  With ``dip``, the angle
        between the ray and the normal of the layers.  They have no sign, so
        they do not tell whether the ray goes up or down.
    wavefront_curvatures : numpy.ndarray or None
        Principal curvatures of the wavefront (1/m), shape
        ``(n_rays, 2, 2)``: ``[:, 0]`` at the source and ``[:, 1]`` at the
        receiver, each with the curvature in the ray plane first and the
        curvature across it second.  At each endpoint the wave comes from
        the other endpoint (see the Notes of :func:`trace_rays`).
    endpoint_directions : numpy.ndarray or None
        Vertical direction of each ray at the source and at the receiver,
        shape ``(n_rays, 2)``: +1 where the ray moves downward and -1 where
        it moves upward, both in the direction from the source to the
        receiver, and 0 where it is horizontal.  In a layer with a velocity
        gradient, a ray can leave a deep source downward.  With ``dip``, +1
        where the ray moves toward the deeper layers along the normal.
    turning_layers : numpy.ndarray or None
        Layer in which each ray turns, shape ``(n_rays,)``: its row in the
        ``Depth`` column of the model, or -1 for a ray without a turning
        point.  Only a ray of the direct wave in a layer with a velocity
        gradient can turn.  *None* if not requested.
    kmah_indices : numpy.ndarray or None
        KMAH index of each ray, shape ``(n_rays,)``: the number of caustics
        that the ray touches between the source and the receiver.  It is 1
        for a ray that turns in another layer on a piece of its branch where
        :math:`\partial X/\partial p > 0`, and 0 for all other rays and
        where no ray exists.  Each caustic multiplies the amplitude by
        :math:`e^{-i\pi/2}` (see the Notes of :func:`trace_rays`).  *None*
        if not requested.
    dip : LayerDip or None
        Dip of the layers, as given to :func:`trace_rays`, or *None* for
        horizontal layers.  With a dip, ``rays`` are in the frame of the
        user, while ``ray_parameters``, ``doffset_dray_parameter``,
        ``endpoint_cosines`` and ``endpoint_directions`` refer to the frame
        of the layers (see the Notes of :func:`trace_rays`).
    """

    travel_times: np.ndarray
    rays: list[np.ndarray] | None = None
    ray_parameters: np.ndarray | None = None
    tstar: np.ndarray | None = None
    spreading: np.ndarray | None = None
    trans_product: np.ndarray | None = None
    source_phase: str | None = None
    complex_coefficient_product: np.ndarray | None = None
    diagnostics: list[SolveDiagnostics | None] | None = None
    sensitivities: list[RaySensitivity | None] | None = None
    branches: np.ndarray | None = None
    doffset_dray_parameter: np.ndarray | None = None
    endpoint_cosines: np.ndarray | None = None
    wavefront_curvatures: np.ndarray | None = None
    endpoint_directions: np.ndarray | None = None
    turning_layers: np.ndarray | None = None
    kmah_indices: np.ndarray | None = None
    dip: LayerDip | None = None


def _normalize_requested(requested: Sequence[str] | None) -> frozenset[str]:
    """Validate and normalize the requested output names."""
    if requested is None:
        requested = DEFAULT_REQUESTED
    if isinstance(requested, str):
        requested = (requested,)

    normalized = frozenset(str(name) for name in requested)
    invalid = normalized - TRACE_OUTPUTS
    if invalid:
        valid = ", ".join(sorted(TRACE_OUTPUTS))
        invalid_str = ", ".join(sorted(invalid))
        raise ValueError(f"Invalid requested outputs: {invalid_str}. Valid outputs: {valid}")

    if "travel_times" not in normalized:
        raise ValueError("requested must include 'travel_times'")

    return normalized


def _normalize_points(points, name: str) -> np.ndarray:
    """Return finite coordinates with the shape ``(N, 3)``."""
    array = np.atleast_2d(np.asarray(points, dtype=np.float64))
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"{name} must have shape (N, 3) or (3,).")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite coordinates.")
    return array


def _snap_to_interfaces(points: np.ndarray, depths: np.ndarray) -> np.ndarray:
    """Return *points*, with those within 1e-9 m of an interface at one of *depths* on it.

    They then belong to the layer below it, where a rounding error of their
    depth could select the layer above.
    """
    # Rounding may swap two rows of the model.
    tops = np.append(-np.inf, np.maximum.accumulate(depths))
    z = points[:, 2]
    top = tops[np.searchsorted(tops, z + 1e-9, side="right") - 1]
    return np.column_stack([points[:, :2], np.where(z - top <= 1e-9, top, z)])


def _normalize_source_phases(source_phase) -> tuple[tuple[str, ...], bool]:
    """Normalize source_phase while preserving list order and de-duplicating."""
    if isinstance(source_phase, str):
        return (normalize_phase(source_phase),), False

    phases: list[str] = []
    seen = set()
    for phase in source_phase:
        phase_norm = normalize_phase(phase)
        if phase_norm not in seen:
            phases.append(phase_norm)
            seen.add(phase_norm)

    if not phases:
        raise ValueError("source_phase must contain at least one phase.")

    return tuple(phases), True


def _normalize_interaction_phases(
    arg: Sequence[tuple[float, str]] | None,
) -> list[tuple[float, str]]:
    """Normalize interaction phase labels."""
    if arg is None:
        return []
    return [(float(z), normalize_phase(ph)) for z, ph in arg]


def _validate_sh_coupling(source_phase: str, interactions: list[tuple[float, str]]) -> None:
    """Reject SH/P-SV mode conversions in isotropic media."""
    source_is_sh = source_phase == "SH"
    for _, phase in interactions:
        phase_is_sh = phase == "SH"
        if source_is_sh != phase_is_sh:
            raise ValueError("SH is decoupled from P-SV in isotropic 1-D media.")


def _empty_columns(n: int, kw: dict) -> dict:
    """Allocate NaN- or None-filled result columns for ``n`` rays of one phase."""

    def _floats(flag):
        return np.full(n, np.nan) if flag else None

    def _objects(flag):
        return [None] * n if flag else None

    return {
        "tt": np.full(n, np.nan),
        "rays": _objects(kw["need_rays"]),
        "p": _floats(kw["need_ray_parameters"]),
        "tstar": _floats(kw["need_tstar"]),
        "spread": _floats(kw["need_spreading"]),
        "trans": _floats(kw["need_trans_product"]),
        "complex": (
            np.full(n, np.nan + 0.0j) if kw["need_complex_coefficient_product"] else None
        ),
        "diagnostics": _objects(kw["need_diagnostics"]),
        "sensitivities": _objects(kw["need_sensitivities"]),
        "dxdp": _floats(kw.get("need_doffset_dray_parameter")),
        "cosines": np.full((n, 2), np.nan) if kw.get("need_endpoint_cosines") else None,
        "curvatures": (
            np.full((n, 2, 2), np.nan) if kw.get("need_wavefront_curvatures") else None
        ),
        "directions": np.full((n, 2), np.nan) if kw.get("need_endpoint_directions") else None,
        "branch": np.full(n, -1, dtype=np.int64) if kw.get("need_branches") else None,
        "turning": np.full(n, -1, dtype=np.int64) if kw.get("need_turning_layers") else None,
        "kmah": np.zeros(n, dtype=np.int64) if kw.get("need_kmah_indices") else None,
    }


def _store_ray(columns: dict, k: int, values: tuple) -> None:
    """Write one per-ray result tuple into position ``k`` of ``columns``."""
    for key, value in zip(_COLUMNS, values):
        column = columns[key]
        if column is not None and value is not None:
            column[k] = value


def _scatter_tile(out: dict, columns: dict, tile: tuple, n_rcv: int) -> None:
    """Copy one task's columns into the source-major output columns."""
    s0, s1, r0, r1 = tile
    width = r1 - r0
    for key, column in columns.items():
        if column is None:
            continue
        if isinstance(column, np.ndarray):
            tail = column.shape[1:]
            out[key].reshape(-1, n_rcv, *tail)[s0:s1, r0:r1] = column.reshape(
                s1 - s0, width, *tail
            )
        else:
            for row, isrc in enumerate(range(s0, s1)):
                start = isrc * n_rcv + r0
                out[key][start:start + width] = column[row * width:(row + 1) * width]


def _deep_sizeof(obj) -> int:
    """Approximate in-memory bytes of a result object and the objects it owns."""
    size = sys.getsizeof(obj)
    if isinstance(obj, np.ndarray) and obj.base is not None:
        return size + obj.nbytes  # getsizeof() leaves out the values of a view
    if isinstance(obj, dict):
        return size + sum(_deep_sizeof(value) for value in obj.values())
    if isinstance(obj, (list, tuple)):
        return size + sum(_deep_sizeof(value) for value in obj)
    if hasattr(obj, "__dict__"):
        return size + _deep_sizeof(vars(obj))
    return size


def _column_bytes(column) -> int:
    """In-memory bytes of one result column."""
    if column is None:
        return 0
    if isinstance(column, np.ndarray):
        return column.nbytes
    return 8 * len(column) + sum(_deep_sizeof(value) for value in column if value is not None)


def _format_seconds(seconds: float) -> str:
    """Format a duration for progress messages."""
    if seconds >= 3600:
        return f"{seconds / 3600:.1f}h"
    if seconds >= 60:
        return f"{seconds / 60:.1f}m"
    return f"{seconds:.1f}s"


def _format_bytes(n_bytes: float) -> str:
    """Format a memory size for messages."""
    if n_bytes >= 1e9:
        return f"{n_bytes / 1e9:.1f} GB"
    return f"{n_bytes / 1e6:.1f} MB"


def _no_path(reason: str, kw: dict) -> tuple:
    """Per-ray tuple of a pair that the itinerary cannot reach: NaN outputs, an empty path."""
    res = _no_ray(reason, _Needs(
        ray_path=kw["need_rays"],
        ray_parameter=kw["need_ray_parameters"],
        tstar=kw["need_tstar"],
        spreading=kw["need_spreading"],
        trans_product=kw["need_trans_product"],
        complex_product=kw["need_complex_coefficient_product"],
        diagnostics=kw["need_diagnostics"],
        doffset=kw.get("need_doffset_dray_parameter", False),
        cosines=kw.get("need_endpoint_cosines", False),
        curvatures=kw.get("need_wavefront_curvatures", False),
        directions=kw.get("need_endpoint_directions", False),
    ))
    return (
        res.travel_time,
        np.empty((0, 3)) if kw["need_rays"] else None,
        res.ray_parameter,
        res.tstar,
        res.spreading,
        res.trans_product,
        res.complex_coefficient_product,
        res.diagnostics,
        _empty_sensitivity(False, reason) if kw["need_sensitivities"] else None,
        res.doffset_dray_parameter,
        res.endpoint_cosines,
        res.wavefront_curvatures,
        res.endpoint_directions,
    )


def _trace_pair(trace, nan_if_unreachable: bool, **kw):
    """Trace one pair with *trace*, :func:`_trace_one` or :func:`_trace_one_many`.

    With *nan_if_unreachable* (``trace_rays`` with ``dip``), a pair that the
    itinerary cannot reach gets NaN outputs, an empty path and the reason,
    instead of a ``ValueError`` for the whole call.
    """
    try:
        return trace(**kw)
    except _UnreachableError as error:
        if not nan_if_unreachable:
            raise ValueError(str(error)) from None
        if "source_phases" in kw:
            return {phase: _no_path(str(error), kw) for phase in kw["source_phases"]}
        return _no_path(str(error), kw)


def _trace_batch(tile, src_tile, rcv_tile, kw):
    """Worker function: trace every source-receiver pair of one tile.

    The batch solver traces all pairs that it can (see
    :func:`~laytracer.batch.trace_tile`), and a loop traces the others one by
    one. Results are written straight into NumPy columns per phase, so a task
    returns (and pickles to) about 8 bytes per ray and requested float
    output, plus any requested ray paths, diagnostics or sensitivities,
    instead of one Python tuple per ray. Returns ``(tile, columns)``.
    """
    kw = dict(kw)
    source_phases = kw.pop("source_phases")
    return_dict = kw.pop("return_dict")
    first_arrival = kw.pop("first_arrival", False)
    nan_if_unreachable = kw.pop("nan_if_unreachable", False)
    n = len(src_tile) * len(rcv_tile)
    columns = {phase: _empty_columns(n, kw) for phase in source_phases}
    kw.pop("need_branches", None)
    kw.pop("need_turning_layers", None)
    kw.pop("need_kmah_indices", None)

    solved = {phase: np.zeros(n, dtype=bool) for phase in source_phases}
    batch_phases = [phase for phase in source_phases if can_trace(phase, kw)]
    if batch_phases:
        groups = _interaction_groups(src_tile[:, 2], rcv_tile[:, 2], kw)
        solved.update(
            trace_tile(src_tile, rcv_tile, batch_phases, groups, kw, columns, first_arrival)
        )

    for k in np.flatnonzero(~np.all(list(solved.values()), axis=0)).tolist():
        src, rcv = src_tile[k // len(rcv_tile)], rcv_tile[k % len(rcv_tile)]
        left = tuple(phase for phase in source_phases if not solved[phase][k])
        if first_arrival:
            per_phase = {
                phase: _trace_first_arrival(src=src, rcv=rcv, source_phase=phase, **kw)
                for phase in left
            }
        elif return_dict:
            per_phase = _trace_pair(
                _trace_one_many, nan_if_unreachable,
                src=src, rcv=rcv, source_phases=left, **kw
            )
        else:
            per_phase = {
                source_phases[0]: _trace_pair(
                    _trace_one, nan_if_unreachable,
                    src=src, rcv=rcv, source_phase=source_phases[0], **kw
                )
            }
        for phase, values in per_phase.items():
            _store_ray(columns[phase], k, values)
    return tile, columns


def _project_ray_to_3d(
    ray2d: np.ndarray | None,
    sx: float,
    sy: float,
    dx: float,
    dy: float,
    epic: float,
) -> np.ndarray | None:
    """Project a 2-D ray in the epicentral plane back into 3-D."""
    if ray2d is None:
        return None

    mpts = ray2d.shape[0]
    ray3d = np.empty((mpts, 3))
    if epic > 1e-10:
        ux, uy = dx / epic, dy / epic
    else:
        ux, uy = 1.0, 0.0
    ray3d[:, 0] = sx + ray2d[:, 0] * ux
    ray3d[:, 1] = sy + ray2d[:, 0] * uy
    ray3d[:, 2] = ray2d[:, 1]
    return ray3d


def _velocity_limit(ma: ModelArrays, k: int, phase: str) -> float:
    """Largest velocity of *phase* in layer *k*.

    An arc between two points of a layer with a velocity gradient stays in
    the layer only if its turning velocity does not exceed this value.  It
    is infinite where the layer has no boundary on its faster side.
    """
    g = float(ma.gradient(phase)[k])
    v = float((ma.vp if velocity_key(phase) == "Vp" else ma.vs)[k])
    if g > 0.0:
        if k == len(ma.depths) - 1:
            return np.inf
        return v + g * float(ma.depths[k + 1] - ma.depths[k])
    return np.inf if k == 0 else v


def _set_velocity_limit(
    ma: ModelArrays,
    segments: list[dict],
    z_src: float,
    z_rcv: float,
) -> None:
    """Give a lone leg in a gradient layer the velocity limit of its layer.

    Such a leg is solved as an arc, which can turn between its endpoints;
    see :func:`_velocity_limit`.
    """
    if len(segments) == 1 and len(segments[0]["h"]) == 1 and "g" in segments[0]:
        if segments[0]["g"][0] != 0.0:
            segments[0]["v_limit"] = _velocity_limit(
                ma, _lone_leg_layer(ma.depths, z_src, z_rcv), segments[0]["phase"]
            )


def _direct_segments_for_phase(
    ma: ModelArrays,
    z_src: float,
    z_rcv: float,
    source_phase: str,
) -> list[dict] | None:
    """Build direct-path segments for coefficient reuse."""
    stack = build_layer_stack(ma, z_src, z_rcv)
    vel = stack.v(velocity_key(source_phase))
    valid = stack.h > 1e-9
    if not np.any(valid):
        return None

    return [{
        "h": stack.h[valid],
        "v": vel[valid],
        "vp": stack.vp[valid],
        "vs": stack.vs[valid],
        "rho": stack.rho[valid] if stack.rho is not None else None,
        "qp": stack.qp[valid] if stack.qp is not None else None,
        "qs": stack.qs[valid] if stack.qs is not None else None,
        "phase": source_phase,
        "start_z": z_src,
        "end_z": z_rcv,
        **_gradient_keys(stack, valid, source_phase),
    }]


def _direct_trans_product(
    ma: ModelArrays,
    z_src: float,
    z_rcv: float,
    source_phase: str,
    ray_parameter: float | None,
    transcoef_method: str,
    q: float | None = None,
) -> float:
    """Compute direct-path transmission product for a solved ray."""
    if ray_parameter is not None and np.isnan(ray_parameter):
        return np.nan  # No ray exists.
    segments = _direct_segments_for_phase(ma, z_src, z_rcv, source_phase)
    if segments is None:
        return 1.0
    p = 0.0 if ray_parameter is None or not np.isfinite(ray_parameter) else float(ray_parameter)
    q = float(q) if q is not None and np.isfinite(q) else None
    return transmission_product(p, segments, [], transcoef_method, q=q)


def _material_beyond_interaction(
    ma: ModelArrays,
    depth: float,
    going_down: bool,
) -> dict[str, float]:
    """Return material properties immediately beyond an interaction."""
    delta = 1.0
    if going_down:
        stack = build_layer_stack(ma, depth, depth + delta)
    else:
        stack = build_layer_stack(ma, depth - delta, depth)
    # The layer next to the interface: the first row below it, or the last row
    # above it. A window that ends at the interface has one more row, without
    # thickness, for the layer below.
    rows = np.flatnonzero(stack.h > 1e-9)
    row = rows[0] if going_down else rows[-1]
    upper_bottom = not going_down and stack.vp_bottom is not None
    return {
        "vp": float((stack.vp_bottom if upper_bottom else stack.vp)[row]),
        "vs": float((stack.vs_bottom if upper_bottom else stack.vs)[row]),
        "rho": float(stack.rho[row]) if stack.rho is not None else 0.0,
        "vp_gradient": 0.0 if stack.gp is None else float(stack.gp[row]),
        "vs_gradient": 0.0 if stack.gs is None else float(stack.gs[row]),
    }


def _listed_interactions(
    source_depth: float,
    receiver_depth: float,
    refl_list: list[tuple[float, str]],
    refr_list: list[tuple[float, str]],
) -> tuple[Interaction, ...]:
    """Return the ordered interactions of the reflection and refraction lists for one pair.

    The path meets the reflection points in the order of their list.  A
    refraction point acts wherever the path crosses its depth, and is left out
    for a pair whose path does not cross it.
    """
    interactions: list[Interaction] = []
    start = source_depth
    for target, outgoing_phase in [*refl_list, (receiver_depth, None)]:
        top, bottom = min(start, target) + 1e-9, max(start, target) - 1e-9
        crossed = sorted(
            (point for point in refr_list if top < point[0] < bottom),
            key=lambda point: point[0],
            reverse=target < start,
        )
        interactions += [Interaction(depth, "transmit", phase) for depth, phase in crossed]
        if outgoing_phase is not None:
            interactions.append(Interaction(target, "reflect", outgoing_phase))
        start = target
    return tuple(interactions)


def _interaction_groups(
    source_depths: np.ndarray,
    receiver_depths: np.ndarray,
    kw: dict,
) -> list[tuple[np.ndarray, tuple[Interaction, ...]]]:
    """Group the pairs of a tile whose paths have the same interactions.

    Returns the pairs of each group and their interactions. Which points of
    the ``reflection`` and ``refraction`` lists a path meets depends only on
    the side of each point on which its two endpoints lie.
    """
    n_rcv = len(receiver_depths)
    pairs = np.arange(len(source_depths) * n_rcv)
    refl_list, refr_list = kw["refl_list"], kw["refr_list"]
    if not (refl_list or refr_list):
        return [(pairs, kw["ordered_interactions"] or ())]

    points = np.sort([depth for depth, _ in refr_list])

    def _by_side(depths):
        """Indices of the endpoints that have the same points above, on and below them."""
        above = np.searchsorted(points, depths - 1e-9, side="left")
        not_below = np.searchsorted(points, depths + 1e-9, side="right")
        side = above * (len(points) + 1) + not_below
        return [np.flatnonzero(side == value) for value in np.unique(side)]

    groups: dict[tuple[Interaction, ...], list[np.ndarray]] = {}
    for i in _by_side(source_depths):
        for j in _by_side(receiver_depths):
            interactions = _listed_interactions(
                float(source_depths[i[0]]), float(receiver_depths[j[0]]), refl_list, refr_list
            )
            groups.setdefault(interactions, []).append(
                pairs.reshape(-1, n_rcv)[np.ix_(i, j)].ravel()
            )
    return [(np.concatenate(parts), interactions) for interactions, parts in groups.items()]


def _user_depth(ma: ModelArrays, depth: float) -> str:
    """Return the ``Depth`` value of an interface for a message, also for dipping layers."""
    return f"{depth / ma.dip_cosine:.12g}"


def _check_s_leg(ma: ModelArrays, segment: dict | None, start: str, end: str) -> None:
    """Refuse an S leg of an itinerary in a fluid; *start* and *end* name its ends."""
    if segment is None or segment["phase"] == "P":
        return
    fluid = (segment["v"] == 0.0) & (np.asarray(segment.get("g", 0.0)) == 0.0)
    if not np.any(fluid):
        return
    # The number of layers that the leg crosses before the fluid.
    step = 1 if segment["end_z"] > segment["start_z"] else -1
    n_before = int(np.argmax(fluid[::step]))
    phase, advice = segment["phase"], ""
    if n_before == 0:
        place = "starts in a fluid layer (Vs = 0)"
    else:
        depth = segment["start_z"] + step * float(np.sum(segment["h"][::step][:n_before]))
        place = f"enters a fluid layer (Vs = 0) at {_user_depth(ma, depth)} m"
        if phase == "SV":
            advice = " Convert the wave to P there."
    raise _UnreachableError(
        f"The {phase} leg from {start} to {end} {place}. A fluid carries only P waves.{advice}"
    )


def _compile_ordered_itinerary(
    ma: ModelArrays,
    source_depth: float,
    receiver_depth: float,
    source_phase: str,
    interactions: tuple[Interaction, ...],
    start: str = "the source",
) -> tuple[list[dict], list[dict]]:
    """Compile an explicit ordered itinerary into solver metadata.

    *start* names the point at *source_depth* in the message on an S leg in
    a fluid.
    """
    ray_segments: list[dict] = []
    interaction_metadata: list[dict] = []
    current_depth = source_depth
    current_phase = source_phase
    direction: float | None = None
    depth_tolerance = 1e-9

    for interaction in interactions:
        action = "run a head wave" if interaction.kind == "head" else interaction.kind
        delta = interaction.depth - current_depth
        if abs(delta) <= depth_tolerance:
            raise _UnreachableError(
                f"Cannot {action} at the starting depth "
                f"{_user_depth(ma, interaction.depth)} immediately."
            )
        incoming_direction = 1.0 if delta > 0.0 else -1.0
        if direction is not None and incoming_direction != direction:
            raise _UnreachableError(
                f"Interaction at depth {_user_depth(ma, interaction.depth)} is not reachable "
                "in the current vertical direction."
            )
        direction = incoming_direction

        segment = _segment_between(
            ma, current_depth, interaction.depth, current_phase
        )
        if segment is None:
            raise _UnreachableError(
                f"Cannot {action} at the starting depth "
                f"{_user_depth(ma, interaction.depth)} immediately."
            )
        end = f"the interface at {_user_depth(ma, interaction.depth)} m"
        _check_s_leg(ma, segment, start, end)
        start = end
        ray_segments.append(segment)
        properties = _material_beyond_interaction(
            ma, interaction.depth, going_down=direction > 0.0
        )
        interaction_metadata.append(
            {
                "type": "reflection" if interaction.kind == "reflect" else "refraction",
                "depth": interaction.depth,
                "in_phase": current_phase,
                "out_phase": interaction.outgoing_phase,
                "seg_idx": len(ray_segments) - 1,
                **{f"{name}_beyond": value for name, value in properties.items()},
            }
        )
        current_depth = interaction.depth
        current_phase = interaction.outgoing_phase
        if interaction.kind == "reflect":
            direction *= -1.0

    receiver_delta = receiver_depth - current_depth
    if abs(receiver_delta) > depth_tolerance:
        receiver_direction = 1.0 if receiver_delta > 0.0 else -1.0
        if direction is not None and receiver_direction != direction:
            raise _UnreachableError(
                "Receiver depth is not reachable after the final itinerary interaction."
            )
        segment = _segment_between(ma, current_depth, receiver_depth, current_phase)
        if segment is not None:
            _check_s_leg(ma, segment, start, "the receiver")
            ray_segments.append(segment)
    elif current_phase != "P" and interactions and interactions[-1].kind != "head":
        # The receiver is on the last interface, where it meets the wave that leaves it.
        leaving = _segment_between(
            ma, current_depth, current_depth + 1e-6 * direction, current_phase
        )
        _check_s_leg(ma, leaving, start, "the receiver")

    return ray_segments, interaction_metadata


def _head_wave_phases(
    source_phase: str,
    interactions: tuple[Interaction, ...],
) -> tuple[int, tuple[str, str, str]]:
    """Position of the head wave in its itinerary, and its phases.

    The phases are the one that meets the interface, the one along it and the
    one that leaves it.
    """
    position = next(k for k, item in enumerate(interactions) if item.kind == "head")
    head = interactions[position]
    incoming = interactions[position - 1].outgoing_phase if position else source_phase
    return position, (incoming, head.interface_phase or incoming, head.outgoing_phase)


def _converted_head_wave(
    ma: ModelArrays,
    source_depth: float,
    receiver_depth: float,
    epicentral_dist: float,
    source_phase: str,
    interactions: tuple[Interaction, ...],
    rows: np.ndarray,
) -> tuple[int, int | None, float, _HeadWavePath]:
    """Select the head wave with conversions along the interface in *rows* for one pair.

    Returns the row of the interface, the layer that carries the wave, its
    velocity there and its path, as :func:`_trace_head_wave` takes them.  The
    layer is *None* if the wave does not exist.  *rows* holds more than one
    row for a repeated depth.

    The wave runs on the side of the interface where its phase there is
    faster.  Without a velocity jump, it runs below the interface, or above it
    if the endpoints lie below.  An endpoint on the interface takes the side
    of the other endpoint, or of the layer beyond the wave if both are on it;
    where its phase is not slower than the wave on that side but on the other,
    it takes the other.
    """
    position, (incoming, along, outgoing) = _head_wave_phases(source_phase, interactions)
    depth = float(ma.depths[rows[0]])
    source_leg: list[dict] = []
    if position > 0 or abs(source_depth - depth) > 1e-9:
        source_leg, _ = _compile_ordered_itinerary(
            ma, source_depth, depth, source_phase, interactions[:position + 1]
        )
    receiver_leg, conversions = _compile_ordered_itinerary(
        ma, depth, receiver_depth, outgoing, interactions[position + 1:],
        start=f"the interface at {_user_depth(ma, depth)} m",
    )

    # +1 above the interface, -1 below it, 0 on it.
    sides = [
        0.0 if not leg else 1.0 if z < depth else -1.0
        for leg, z in ((source_leg, source_depth), (receiver_leg, receiver_depth))
    ]
    layer, velocity = interface_glide(ma, along, rows[0], 1.0 in sides or -1.0 not in sides)
    beyond = 1.0 if layer >= rows[0] else -1.0
    defaults = [side or beyond for side in reversed(sides)]
    side_waves = []
    for end, phase in enumerate((incoming, outgoing)):
        waves = {side: interface_side(ma, phase, rows[0], side > 0.0) for side in (1.0, -1.0)}
        if sides[end] == 0.0:
            # The first of the slower sides, else the first where the phase has the same velocity.
            sides[end] = min(
                (defaults[end], -defaults[end]),
                key=lambda side: (
                    not 0.0 < waves[side][0] < velocity, waves[side][0] != velocity
                ),
            )
        side_waves.append(waves[sides[end]])
    path = _HeadWavePath(
        along, source_leg, receiver_leg, tuple(sides), tuple(side_waves), conversions
    )
    exists = _head_wave_exists(path, velocity, epicentral_dist)
    row = int(rows[-1] if 1.0 in sides else rows[0])
    return row, layer if exists else None, velocity, path


def _ray_sensitivity(
    ma: ModelArrays,
    src: np.ndarray,
    rcv: np.ndarray,
    source_phase: str,
    segments: list[dict],
    interactions: list[dict],
    res,
) -> RaySensitivity:
    """Sensitivity record of a solved ray; invalid, with the reason, if no ray exists."""
    if res.failure_reason is not None:
        return _empty_sensitivity(False, res.failure_reason)
    return compute_ray_sensitivity(
        ma, src, rcv, source_phase, segments, res.ray_parameter, q=res.q,
        interactions=interactions,
    )


def _trace_one_many(
    ma: ModelArrays,
    src: np.ndarray,
    rcv: np.ndarray,
    source_phases: tuple[str, ...],
    refl_list: list[tuple[float, str]],
    refr_list: list[tuple[float, str]],
    ordered_interactions: tuple[Interaction, ...] | None,
    need_rays: bool,
    need_ray_parameters: bool,
    need_tstar: bool,
    need_spreading: bool,
    need_trans_product: bool,
    need_complex_coefficient_product: bool,
    need_diagnostics: bool,
    need_sensitivities: bool,
    transcoef_method: str,
    tol: float,
    max_iter: int,
    need_doffset_dray_parameter: bool = False,
    need_endpoint_cosines: bool = False,
    need_wavefront_curvatures: bool = False,
    need_endpoint_directions: bool = False,
) -> dict[str, tuple]:
    """Trace one source-receiver pair for multiple source phases."""
    sz = float(src[2])
    rz = float(rcv[2])
    can_share_direct = (
        not refl_list
        and not refr_list
        and not ordered_interactions
        and not need_complex_coefficient_product
    )
    cache: dict[str, tuple] = {}
    results = {}

    for source_phase in source_phases:
        _validate_sh_coupling(source_phase, refl_list + refr_list)
        family = velocity_key(source_phase)
        # A turning ray has its own path, so it cannot reuse the direct path.
        share = can_share_direct and ma.gradient(source_phase) is None

        if share and family in cache:
            base, q_val = cache[family]
            (tt, ray3d, p_val, tstar, spreading, _, complex_product, diagnostics, sensitivity,
             *wavefront) = base
            trans = (
                _direct_trans_product(ma, sz, rz, source_phase, p_val, transcoef_method, q_val)
                if need_trans_product else None
            )
            results[source_phase] = (
                tt,
                ray3d,
                p_val if need_ray_parameters else None,
                tstar,
                spreading,
                trans,
                complex_product,
                diagnostics,
                sensitivity,
                *wavefront,
            )
            continue

        base = _trace_one(
            ma=ma,
            src=src,
            rcv=rcv,
            source_phase=source_phase,
            refl_list=refl_list,
            refr_list=refr_list,
            ordered_interactions=ordered_interactions,
            need_rays=need_rays,
            need_ray_parameters=(
                need_ray_parameters or need_trans_product or need_sensitivities
            ),
            need_tstar=need_tstar,
            need_spreading=need_spreading,
            need_trans_product=False if share else need_trans_product,
            need_complex_coefficient_product=need_complex_coefficient_product,
            need_diagnostics=need_diagnostics,
            need_sensitivities=need_sensitivities,
            transcoef_method=transcoef_method,
            tol=tol,
            max_iter=max_iter,
            need_doffset_dray_parameter=need_doffset_dray_parameter,
            need_endpoint_cosines=need_endpoint_cosines,
            need_wavefront_curvatures=need_wavefront_curvatures,
            need_endpoint_directions=need_endpoint_directions,
            return_q=share,
        )

        if share:
            cache[family] = base
            base, q_val = base
            (tt, ray3d, p_val, tstar, spreading, _, complex_product, diagnostics, sensitivity,
             *wavefront) = base
            trans = (
                _direct_trans_product(ma, sz, rz, source_phase, p_val, transcoef_method, q_val)
                if need_trans_product else None
            )
            results[source_phase] = (
                tt,
                ray3d,
                p_val if need_ray_parameters else None,
                tstar,
                spreading,
                trans,
                complex_product,
                diagnostics,
                sensitivity,
                *wavefront,
            )
        else:
            results[source_phase] = base

    return results


def _direct_rays(
    ma: ModelArrays,
    src: np.ndarray,
    rcv: np.ndarray,
    source_phase: str,
    epic: float,
    values: tuple,
    q: float | None,
    turned: bool,
    needs: _Needs,
    need_sensitivities: bool,
    transcoef_method: str,
    all_rays: bool = False,
) -> list[tuple[tuple, float | None]]:
    """Rays of the direct wave of a phase with velocity gradients, sorted by time.

    *values* and *q* describe the ray without a turning point, or the arc
    between two endpoints in one layer, which turns if *turned*.  The turning
    rays of :func:`~laytracer.turning.direct_turning_rays` join it, and come
    after it on a tie, in the order of that function (see ``_TIE_RTOL``).
    Returns ``(values, q)`` for each ray, with the branch
    (none), the turning layer and the KMAH index appended to the per-ray
    tuple.  Unless *all_rays*, only the earliest ray is returned.  Where no
    ray exists, the list is empty with *all_rays*, and otherwise holds the
    ray without a turning point, whose outputs are NaN.
    """
    sz, rz = float(src[2]), float(rcv[2])
    own = math.isfinite(values[0])
    turning = direct_turning_rays(ma, sz, rz, source_phase, epic, own) if epic >= 1e-10 else []
    n_rays = int(own) + len(turning)
    runs = direct_runs(ma, sz, rz, source_phase) if needs.diagnostics else None
    channel = needs.diagnostics and direct_channel(ma, sz, rz, source_phase)
    own_layer = _lone_leg_layer(ma.depths, sz, rz) if turned else -1
    waiting = ([(values[0], None)] if own else []) + [(ray[0], ray) for ray in turning]

    rays = []
    while waiting and (all_rays or not rays):
        latest = min(time for time, _ in waiting) * (1.0 + _TIE_RTOL)
        _, ray = waiting.pop([time <= latest for time, _ in waiting].index(True))
        if ray is None:
            diagnostics = values[7]
            if diagnostics is not None:
                diagnostics = replace(
                    diagnostics, n_rays=n_rays,
                    branch_edge_distance=runs.own(epic, diagnostics.branch_edge_distance),
                    channel=channel,
                )
            rays.append((values[:7] + (diagnostics,) + values[8:] + (None, own_layer, 0), q))
            continue
        _, branch, s, iterations, s_initial, piece = ray
        res = branch.ray(s, epic, sz, rz, needs, transcoef_method, iterations, s_initial)
        sx, sy = float(src[0]), float(src[1])
        ray3d = _project_ray_to_3d(
            res.ray_path, sx, sy, float(rcv[0]) - sx, float(rcv[1]) - sy, epic
        )
        diagnostics = (
            replace(
                res.diagnostics, n_rays=n_rays,
                branch_edge_distance=runs.turning(branch, piece, epic),
                channel=channel,
            )
            if res.diagnostics is not None else None
        )
        sensitivity = (
            compute_turning_ray_sensitivity(ma, src, rcv, branch, s)
            if need_sensitivities else None
        )
        rays.append(((
            res.travel_time,
            ray3d,
            res.ray_parameter,
            res.tstar,
            res.spreading,
            res.trans_product,
            res.complex_coefficient_product,
            diagnostics,
            sensitivity,
            res.doffset_dray_parameter,
            res.endpoint_cosines,
            res.wavefront_curvatures,
            res.endpoint_directions,
            None,
            branch.layer,
            branch.kmah(piece),
        ), res.q))

    if not rays and not all_rays:
        # No ray: the outputs of the ray without a turning point are NaN.
        diagnostics, sensitivity = values[7], values[8]
        if direct_branches(ma, sz, rz, source_phase):
            reason = None
            if diagnostics is not None:
                reason = f"{diagnostics.failure_reason} No turning ray reaches it either."
                diagnostics = replace(diagnostics, failure_reason=reason, channel=channel)
            if sensitivity is not None:
                sensitivity = _empty_sensitivity(False, reason or sensitivity.reason)
        rays.append((values[:7] + (diagnostics, sensitivity) + values[9:] + (None, -1, 0), q))
    return rays


def _trace_one(
    ma: ModelArrays,
    src: np.ndarray,
    rcv: np.ndarray,
    source_phase: str,
    refl_list: list[tuple[float, str]],
    refr_list: list[tuple[float, str]],
    ordered_interactions: tuple[Interaction, ...] | None,
    need_rays: bool,
    need_ray_parameters: bool,
    need_tstar: bool,
    need_spreading: bool,
    need_trans_product: bool,
    need_complex_coefficient_product: bool,
    need_diagnostics: bool,
    need_sensitivities: bool,
    transcoef_method: str,
    tol: float,
    max_iter: int,
    need_doffset_dray_parameter: bool = False,
    need_endpoint_cosines: bool = False,
    need_wavefront_curvatures: bool = False,
    need_endpoint_directions: bool = False,
    return_q: bool = False,
    all_rays: bool = False,
) -> tuple:
    """Trace a single source->receiver ray.

    With ``return_q=True`` the per-ray tuple is returned together with the
    transformed ray parameter *q* of the solved ray, as ``(values, q)``.
    With ``all_rays=True``, for the direct wave only, a list of the per-ray
    tuples of all its rays is returned, sorted by time (see
    :func:`_direct_rays`).
    """

    def _result(values: tuple, q: float | None) -> tuple:
        return (values, q) if return_q else values

    def _direct(values: tuple, q: float | None, turned: bool = False) -> tuple | list:
        """Return the direct wave; with velocity gradients, the earliest of its rays."""
        if ma.gradient(source_phase) is None:
            if all_rays:
                return [values] if math.isfinite(values[0]) else []
        else:
            needs = _Needs(
                ray_path=need_rays,
                ray_parameter=need_ray_parameters or need_sensitivities,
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
            rays = _direct_rays(
                ma, src, rcv, source_phase, epic, values, q, turned, needs,
                need_sensitivities, transcoef_method, all_rays,
            )
            if all_rays:
                return [ray_values for ray_values, _ in rays]
            values, q = rays[0]
        return _result(values, q)

    source_phase = normalize_phase(source_phase)
    _validate_sh_coupling(source_phase, refl_list + refr_list)
    sx, sy, sz = float(src[0]), float(src[1]), float(src[2])
    rx, ry, rz = float(rcv[0]), float(rcv[1]), float(rcv[2])

    dx, dy = rx - sx, ry - sy
    epic = np.sqrt(dx * dx + dy * dy)

    if refl_list or refr_list:
        ordered_interactions = _listed_interactions(sz, rz, refl_list, refr_list)

    if not ordered_interactions:
        stack = build_layer_stack(ma, sz, rz)
        vel = stack.v(velocity_key(source_phase))

        valid = stack.h > 1e-9
        gradient = _gradient_keys(stack, slice(None), source_phase)
        if not np.any(valid) and epic >= 1e-10 and (
            vel[0] == 0.0 or (gradient and gradient["g"][0] != 0.0)
        ):
            # Endpoints at one depth: in a layer with a gradient, the ray is an
            # arc, and solve returns that no S wave runs in a fluid.
            valid = np.arange(len(stack.h)) == 0
        if not np.any(valid):
            ray3d = np.array([[sx, sy, sz], [rx, ry, rz]]) if need_rays else None

            if epic < 1e-10:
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
                sensitivity = (
                    compute_ray_sensitivity(
                        ma, src, rcv, source_phase, [], 0.0
                    )
                    if need_sensitivities else None
                )
                return _direct((
                    0.0,
                    ray3d,
                    0.0 if need_ray_parameters else None,
                    0.0 if need_tstar else None,
                    0.0 if need_spreading else None,
                    1.0 if need_trans_product else None,
                    1.0 + 0.0j if need_complex_coefficient_product else None,
                    diagnostics,
                    sensitivity,
                    np.nan if need_doffset_dray_parameter else None,
                    np.full(2, np.nan) if need_endpoint_cosines else None,
                    np.full((2, 2), np.nan) if need_wavefront_curvatures else None,
                    np.full(2, np.nan) if need_endpoint_directions else None,
                ), 0.0)

            v_hz = float(vel[0])
            tt_hz = epic / v_hz
            p_hz = 1.0 / v_hz

            q_arr = stack.qp if source_phase == "P" else stack.qs
            if need_tstar:
                q_name = "Qp" if source_phase == "P" else "Qs"
                if (
                    q_arr is None
                    or not np.isfinite(q_arr[0])
                    or q_arr[0] <= 0.0
                ):
                    raise ValueError(
                        f"{q_name} is required and must be positive when tstar "
                        "is requested."
                    )
                tstar_hz = float(epic / (v_hz * q_arr[0]))
            else:
                tstar_hz = None
            spreading_hz = epic * v_hz if need_spreading else None
            trans_hz = 1.0 if need_trans_product else None
            complex_hz = 1.0 + 0.0j if need_complex_coefficient_product else None
            diagnostics_hz = SolveDiagnostics(
                converged=True,
                method="q_newton",
                iterations=0,
                initial_q=np.inf,
                final_q=np.inf,
                initial_ray_parameter=p_hz,
                ray_parameter=p_hz,
                signed_offset_residual=0.0,
                absolute_offset_residual=0.0,
                conditioning=0.0,
                criticality_margin=0.0,
            ) if need_diagnostics else None
            sensitivity_hz = (
                compute_ray_sensitivity(
                    ma, src, rcv, source_phase, [], p_hz
                )
                if need_sensitivities else None
            )

            return _direct((
                tt_hz,
                ray3d,
                p_hz if need_ray_parameters else None,
                tstar_hz,
                spreading_hz,
                trans_hz,
                complex_hz,
                diagnostics_hz,
                sensitivity_hz,
                np.inf if need_doffset_dray_parameter else None,
                np.zeros(2) if need_endpoint_cosines else None,
                np.full((2, 2), 1.0 / epic) if need_wavefront_curvatures else None,
                np.zeros(2) if need_endpoint_directions else None,
            ), np.inf)

        h_f = stack.h[valid]
        v_f = vel[valid]

        seg = {
            "h": h_f,
            "v": v_f,
            "vp": stack.vp[valid],
            "vs": stack.vs[valid],
            "rho": stack.rho[valid] if stack.rho is not None else None,
            "qp": stack.qp[valid] if stack.qp is not None else None,
            "qs": stack.qs[valid] if stack.qs is not None else None,
            "phase": source_phase,
            "start_z": sz,
            "end_z": rz,
            **_gradient_keys(stack, valid, source_phase),
        }
        _set_velocity_limit(ma, [seg], sz, rz)

        res = solve(
            h=h_f,
            v=v_f,
            segments=[seg],
            interactions=[],
            epicentral_dist=epic,
            z_src=sz,
            z_rcv=rz,
            return_ray_path=need_rays,
            need_ray_parameter=need_ray_parameters or need_sensitivities,
            need_tstar=need_tstar,
            need_spreading=need_spreading,
            need_trans_product=need_trans_product,
            need_complex_coefficient_product=need_complex_coefficient_product,
            need_diagnostics=need_diagnostics,
            transcoef_method=transcoef_method,
            tol=tol,
            max_iter=max_iter,
            need_doffset_dray_parameter=need_doffset_dray_parameter,
            need_endpoint_cosines=need_endpoint_cosines,
            need_wavefront_curvatures=need_wavefront_curvatures,
            need_endpoint_directions=need_endpoint_directions,
        )

        ray3d = _project_ray_to_3d(res.ray_path, sx, sy, dx, dy, epic)
        sensitivity = (
            _ray_sensitivity(ma, src, rcv, source_phase, [seg], [], res)
            if need_sensitivities else None
        )
        return _direct((
            res.travel_time,
            ray3d,
            res.ray_parameter,
            res.tstar,
            res.spreading,
            res.trans_product,
            res.complex_coefficient_product,
            res.diagnostics,
            sensitivity,
            res.doffset_dray_parameter,
            res.endpoint_cosines,
            res.wavefront_curvatures,
            res.endpoint_directions,
        ), res.q, res.turning_depth is not None)

    if ordered_interactions and any(item.kind == "head" for item in ordered_interactions):
        position, phases = _head_wave_phases(source_phase, ordered_interactions)
        # A repeated depth gives several rows for one interface.
        distance = np.abs(ma.depths[1:] - ordered_interactions[position].depth)
        rows = 1 + np.flatnonzero(distance == distance.min())
        glide_velocity = above = path = None
        between = False
        if len(ordered_interactions) > 1 or len(set(phases)) > 1:
            row, glide_layer, glide_velocity, path = _converted_head_wave(
                ma, sz, rz, epic, source_phase, ordered_interactions, rows
            )
        elif ma.has_gradients:
            waves = interface_waves(ma, sz, rz, source_phase, epic, rows=rows)
            wave = min(waves, key=lambda candidate: candidate.time, default=None)
            row, glide_layer = int(rows[0]), None
            if wave is not None:
                row, glide_layer = wave.row, wave.glide_layer
                glide_velocity, above, between = wave.velocity, wave.above, wave.between
        else:
            velocities = ma.vp if source_phase == "P" else ma.vs
            times, glide_layers = _head_wave_times(ma.depths, velocities, sz, rz, epic)
            row = int(rows[np.argmin(times[rows - 1])])
            glide_layer = int(glide_layers[row - 1]) if np.isfinite(times[row - 1]) else None
        if glide_layer is None and path is None and source_phase != "P":
            depth = float(ma.depths[row])
            interface = f"the interface at {_user_depth(ma, depth)} m"
            for leg, start, end in (
                (_segment_between(ma, sz, depth, source_phase), "the source", interface),
                (_segment_between(ma, depth, rz, source_phase), interface, "the receiver"),
            ):
                _check_s_leg(ma, leg, start, end)
        return _result(_trace_head_wave(
            ma=ma,
            src=src,
            rcv=rcv,
            source_phase=source_phase,
            interface_index=row,
            glide_layer=glide_layer,
            glide_velocity=glide_velocity,
            above=above,
            between=between,
            path=path,
            need_rays=need_rays,
            need_ray_parameters=need_ray_parameters,
            need_tstar=need_tstar,
            need_spreading=need_spreading,
            need_trans_product=need_trans_product,
            need_complex_coefficient_product=need_complex_coefficient_product,
            need_diagnostics=need_diagnostics,
            need_sensitivities=need_sensitivities,
            need_doffset_dray_parameter=need_doffset_dray_parameter,
            need_endpoint_cosines=need_endpoint_cosines,
            need_wavefront_curvatures=need_wavefront_curvatures,
            need_endpoint_directions=need_endpoint_directions,
        ), None)

    ray_segments, inter_meta = _compile_ordered_itinerary(
        ma, sz, rz, source_phase, ordered_interactions
    )
    if not ray_segments:
        raise ValueError("The itinerary does not contain a finite-length path.")

    all_h = np.concatenate([segment["h"] for segment in ray_segments])
    all_v = np.concatenate([segment["v"] for segment in ray_segments])
    res = solve(
        h=all_h,
        v=all_v,
        segments=ray_segments,
        interactions=inter_meta,
        epicentral_dist=epic,
        z_src=sz,
        z_rcv=rz,
        return_ray_path=need_rays,
        need_ray_parameter=need_ray_parameters or need_sensitivities,
        need_tstar=need_tstar,
        need_spreading=need_spreading,
        need_trans_product=need_trans_product,
        need_complex_coefficient_product=need_complex_coefficient_product,
        need_diagnostics=need_diagnostics,
        transcoef_method=transcoef_method,
        tol=tol,
        max_iter=max_iter,
        need_doffset_dray_parameter=need_doffset_dray_parameter,
        need_endpoint_cosines=need_endpoint_cosines,
        need_wavefront_curvatures=need_wavefront_curvatures,
        need_endpoint_directions=need_endpoint_directions,
    )
    ray3d = _project_ray_to_3d(res.ray_path, sx, sy, dx, dy, epic)
    sensitivity = (
        _ray_sensitivity(ma, src, rcv, source_phase, ray_segments, inter_meta, res)
        if need_sensitivities else None
    )
    return _result((
        res.travel_time,
        ray3d,
        res.ray_parameter,
        res.tstar,
        res.spreading,
        res.trans_product,
        res.complex_coefficient_product,
        res.diagnostics,
        sensitivity,
        res.doffset_dray_parameter,
        res.endpoint_cosines,
        res.wavefront_curvatures,
        res.endpoint_directions,
    ), res.q)


def _trace_head_wave(
    ma: ModelArrays,
    src: np.ndarray,
    rcv: np.ndarray,
    source_phase: str,
    interface_index: int,
    glide_layer: int | None,
    need_rays: bool,
    need_ray_parameters: bool,
    need_tstar: bool,
    need_spreading: bool,
    need_trans_product: bool,
    need_complex_coefficient_product: bool,
    need_diagnostics: bool,
    need_sensitivities: bool,
    need_doffset_dray_parameter: bool = False,
    need_endpoint_cosines: bool = False,
    need_wavefront_curvatures: bool = False,
    need_endpoint_directions: bool = False,
    glide_velocity: float | None = None,
    above: bool | None = None,
    between: bool = False,
    path: _HeadWavePath | None = None,
) -> tuple:
    """Trace the head wave along the interface in row *interface_index*.

    *glide_layer* is the layer that carries the head wave, or *None* if no
    head wave exists; every output is then NaN and the ray path is empty.
    The per-ray tuple ends with the branch, *interface_index*.  In a model
    with velocity gradients, *glide_velocity* is the velocity of the wave
    along the interface and *above* whether the endpoints lie above it (see
    :func:`~laytracer.turning.interface_waves`); by default, the wave runs
    at the velocity of *glide_layer*, beyond the interface.  With *between*,
    the interface lies between the endpoints.  A head wave with conversions
    has its own *path*; by default, every part has the source phase.
    """
    if glide_layer is None:
        return (
            np.nan,
            np.empty((0, 3)) if need_rays else None,
            np.nan if need_ray_parameters else None,
            np.nan if need_tstar else None,
            np.nan if need_spreading else None,
            np.nan if need_trans_product else None,
            np.nan + 0.0j if need_complex_coefficient_product else None,
            None,
            _empty_sensitivity(False, "No head wave exists for these endpoints.")
            if need_sensitivities else None,
            np.nan if need_doffset_dray_parameter else None,
            np.full(2, np.nan) if need_endpoint_cosines else None,
            np.full((2, 2), np.nan) if need_wavefront_curvatures else None,
            np.full(2, np.nan) if need_endpoint_directions else None,
            interface_index,
        )

    sx, sy, sz = float(src[0]), float(src[1]), float(src[2])
    rx, ry, rz = float(rcv[0]), float(rcv[1]), float(rcv[2])
    dx, dy = rx - sx, ry - sy
    epic = np.sqrt(dx * dx + dy * dy)
    depth = float(ma.depths[interface_index])
    if path is None:
        if above is None:
            above = glide_layer == interface_index
        sides = (1.0, 1.0) if above else (-1.0, -1.0)
        if between:
            sides = (1.0, -1.0) if sz < depth else (-1.0, 1.0)
        legs = (
            _segment_between(ma, sz, depth, source_phase),
            _segment_between(ma, depth, rz, source_phase),
        )
        side_waves = {
            side: interface_side(ma, source_phase, interface_index, side > 0.0)
            for side in (1.0, -1.0)
        }
        if side_waves[sides[0]][0] == 0.0:
            # An S wave between two points on the boundary of a fluid: they belong to the solid.
            sides = (-sides[0], -sides[1])
        path = _HeadWavePath(
            source_phase,
            *([] if segment is None else [segment] for segment in legs),
            sides,
            tuple(side_waves[side] for side in sides),
            [],
        )
    if glide_velocity is None:
        glide_velocity = float((ma.vp if path.phase == "P" else ma.vs)[glide_layer])
    q_factors = ma.qp if path.phase == "P" else ma.qs
    res = _solve_head_wave(
        path,
        glide_velocity=glide_velocity,
        glide_q=None if q_factors is None else float(q_factors[glide_layer]),
        epicentral_dist=epic,
        z_src=sz,
        z_rcv=rz,
        interface_depth=depth,
        return_ray_path=need_rays,
        need_ray_parameter=need_ray_parameters,
        need_tstar=need_tstar,
        need_spreading=need_spreading,
        need_trans_product=need_trans_product,
        need_complex_coefficient_product=need_complex_coefficient_product,
        need_diagnostics=need_diagnostics,
        need_doffset_dray_parameter=need_doffset_dray_parameter,
        need_endpoint_cosines=need_endpoint_cosines,
        need_wavefront_curvatures=need_wavefront_curvatures,
        need_endpoint_directions=need_endpoint_directions,
    )
    sensitivity = (
        compute_head_wave_sensitivity(
            ma, src, rcv, path, interface_index, glide_layer, glide_velocity
        )
        if need_sensitivities else None
    )
    return (
        res.travel_time,
        _project_ray_to_3d(res.ray_path, sx, sy, dx, dy, epic),
        res.ray_parameter,
        res.tstar,
        res.spreading,
        res.trans_product,
        res.complex_coefficient_product,
        res.diagnostics,
        sensitivity,
        res.doffset_dray_parameter,
        res.endpoint_cosines,
        res.wavefront_curvatures,
        res.endpoint_directions,
        interface_index,
    )


def _trace_first_arrival(
    ma: ModelArrays,
    src: np.ndarray,
    rcv: np.ndarray,
    source_phase: str,
    refl_list: list[tuple[float, str]],
    refr_list: list[tuple[float, str]],
    ordered_interactions: tuple[Interaction, ...] | None,
    need_rays: bool,
    need_ray_parameters: bool,
    need_tstar: bool,
    need_spreading: bool,
    need_trans_product: bool,
    need_complex_coefficient_product: bool,
    need_diagnostics: bool,
    need_sensitivities: bool,
    transcoef_method: str,
    tol: float,
    max_iter: int,
    need_doffset_dray_parameter: bool = False,
    need_endpoint_cosines: bool = False,
    need_wavefront_curvatures: bool = False,
    need_endpoint_directions: bool = False,
) -> tuple:
    """Trace the earliest of the direct wave and the head waves of one pair.

    The per-ray tuple of the earliest branch ends with the branch: -1 for
    the direct wave, or the row of the head-wave interface. The direct wave
    wins a tie, and then the deepest interface (see ``_TIE_RTOL``).  For a
    phase with velocity gradients, the direct wave is the
    earliest of its rays, and the waves along interfaces of
    :func:`~laytracer.turning.interface_waves` replace the head waves; their
    per-ray tuple then has the branch in its usual position.
    """
    flags = dict(
        need_rays=need_rays,
        need_ray_parameters=need_ray_parameters,
        need_tstar=need_tstar,
        need_spreading=need_spreading,
        need_trans_product=need_trans_product,
        need_complex_coefficient_product=need_complex_coefficient_product,
        need_diagnostics=need_diagnostics,
        need_sensitivities=need_sensitivities,
        need_doffset_dray_parameter=need_doffset_dray_parameter,
        need_endpoint_cosines=need_endpoint_cosines,
        need_wavefront_curvatures=need_wavefront_curvatures,
        need_endpoint_directions=need_endpoint_directions,
    )
    direct = _trace_one(
        ma=ma,
        src=src,
        rcv=rcv,
        source_phase=source_phase,
        refl_list=refl_list,
        refr_list=refr_list,
        ordered_interactions=ordered_interactions,
        transcoef_method=transcoef_method,
        tol=tol,
        max_iter=max_iter,
        **flags,
    )
    dx, dy = float(rcv[0]) - float(src[0]), float(rcv[1]) - float(src[1])
    if ma.gradient(source_phase) is not None:
        sz, rz = float(src[2]), float(rcv[2])
        waves = interface_waves(ma, sz, rz, source_phase, np.sqrt(dx * dx + dy * dy))
        latest = min((wave.time for wave in waves), default=np.inf) * (1.0 + _TIE_RTOL)
        if not waves or direct[0] <= latest:
            return direct[:13] + (-1,) + direct[14:]
        wave = [wave for wave in waves if wave.time <= latest][-1]
        head = _trace_head_wave(
            ma=ma,
            src=src,
            rcv=rcv,
            source_phase=source_phase,
            interface_index=wave.row,
            glide_layer=wave.glide_layer,
            glide_velocity=wave.velocity,
            above=wave.above,
            between=wave.between,
            **flags,
        )
        if head[7] is not None and direct_channel(ma, sz, rz, source_phase):
            head = head[:7] + (replace(head[7], channel=True),) + head[8:]
        return head
    velocities = ma.vp if source_phase == "P" else ma.vs
    times, glide_layers = _head_wave_times(
        ma.depths, velocities, float(src[2]), float(rcv[2]), np.sqrt(dx * dx + dy * dy)
    )
    if times.size:
        latest = times.min() * (1.0 + _TIE_RTOL)
        # The direct time is NaN for S waves in a fluid.
        if np.isfinite(latest) and not direct[0] <= latest:
            row = int(np.flatnonzero(times <= latest)[-1])
            return _trace_head_wave(
                ma=ma,
                src=src,
                rcv=rcv,
                source_phase=source_phase,
                interface_index=row + 1,
                glide_layer=int(glide_layers[row]),
                **flags,
            )
    return direct + (-1,)


def _unpack_results(
    results: list,
    requested: frozenset[str],
    source_phase: str | None = None,
) -> TraceResult:
    """Unpack a flat list of per-ray result tuples into a TraceResult."""

    def _maybe_array(values):
        if values and all(v is None for v in values):
            return None
        return np.array([np.nan if v is None else v for v in values], dtype=float)

    def _value(result, index):
        return result[index] if len(result) > index else None

    def _stacked(index, shape):
        values = [_value(r, index) for r in results]
        return np.array(
            [np.full(shape, np.nan) if v is None else v for v in values], dtype=float
        ).reshape((len(values),) + shape)

    tt = np.array([r[0] for r in results], dtype=float)
    rays = [r[1] for r in results] if "rays" in requested else None
    p_arr = _maybe_array([r[2] for r in results]) if "ray_parameters" in requested else None
    tstar = _maybe_array([r[3] for r in results]) if "tstar" in requested else None
    spreading = _maybe_array([r[4] for r in results]) if "spreading" in requested else None
    trans_product = _maybe_array([r[5] for r in results]) if "trans_product" in requested else None
    complex_product = (
        np.array(
            [np.nan + 0.0j if _value(r, 6) is None else _value(r, 6) for r in results],
            dtype=np.complex128,
        )
        if "complex_coefficient_product" in requested else None
    )
    diagnostics = (
        [_value(r, 7) for r in results] if "diagnostics" in requested else None
    )
    sensitivities = (
        [_value(r, 8) for r in results] if "sensitivities" in requested else None
    )
    doffset = (
        _maybe_array([_value(r, 9) for r in results])
        if "doffset_dray_parameter" in requested else None
    )
    cosines = _stacked(10, (2,)) if "endpoint_cosines" in requested else None
    curvatures = _stacked(11, (2, 2)) if "wavefront_curvatures" in requested else None
    directions = _stacked(12, (2,)) if "endpoint_directions" in requested else None
    branches = (
        np.array(
            [-1 if _value(r, 13) is None else _value(r, 13) for r in results], dtype=np.int64
        )
        if "branches" in requested else None
    )
    turning_layers = (
        np.array(
            [-1 if _value(r, 14) is None else _value(r, 14) for r in results], dtype=np.int64
        )
        if "turning_layers" in requested else None
    )
    kmah_indices = (
        np.array(
            [0 if _value(r, 15) is None else _value(r, 15) for r in results], dtype=np.int64
        )
        if "kmah_indices" in requested else None
    )

    return TraceResult(
        travel_times=tt,
        rays=rays,
        ray_parameters=p_arr,
        tstar=tstar,
        spreading=spreading,
        trans_product=trans_product,
        source_phase=source_phase,
        complex_coefficient_product=complex_product,
        diagnostics=diagnostics,
        sensitivities=sensitivities,
        branches=branches,
        doffset_dray_parameter=doffset,
        endpoint_cosines=cosines,
        wavefront_curvatures=curvatures,
        endpoint_directions=directions,
        turning_layers=turning_layers,
        kmah_indices=kmah_indices,
    )


def _column_results(columns: dict[str, dict]) -> dict[str, TraceResult]:
    """Return the TraceResult of each phase from its result columns."""
    return {
        phase: TraceResult(
            travel_times=arr["tt"],
            rays=arr["rays"],
            ray_parameters=arr["p"],
            tstar=arr["tstar"],
            spreading=arr["spread"],
            trans_product=arr["trans"],
            source_phase=phase,
            complex_coefficient_product=arr["complex"],
            diagnostics=arr["diagnostics"],
            sensitivities=arr["sensitivities"],
            branches=arr["branch"],
            doffset_dray_parameter=arr["dxdp"],
            endpoint_cosines=arr["cosines"],
            wavefront_curvatures=arr["curvatures"],
            endpoint_directions=arr["directions"],
            turning_layers=arr["turning"],
            kmah_indices=arr["kmah"],
        )
        for phase, arr in columns.items()
    }


def _check_velocities(velocity_df: pd.DataFrame, phases: Sequence[str]) -> None:
    """Refuse velocities that no layer can have, in the columns that *phases* use."""
    for name in sorted({velocity_key(phase) for phase in phases}):
        v = velocity_df[name].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(v) & (v >= 0.0 if name == "Vs" else v > 0.0)):
            raise ValueError(
                "The Vs column must hold finite values, positive in a solid and 0 in a fluid."
                if name == "Vs" else "The Vp column must hold finite, positive values."
            )


def _check_head_waves(
    ma: ModelArrays,
    source_phases: tuple[str, ...],
    ordered_interactions: tuple[Interaction, ...] | None,
    source_depths: np.ndarray,
    receiver_depths: np.ndarray,
) -> None:
    """Reject the head waves that cannot be traced.

    No S wave runs along the boundary of two fluids.  In a model with velocity
    gradients, a wave along an interface runs on the side that has the larger
    velocity at the interface (see
    :func:`~laytracer.turning.interface_glide`).  It is rejected where the
    velocity on that side increases away from the interface, for the sides of
    the interface that the pairs use, or for both sides if the wave has
    conversions.
    """
    tolerance = 1e-9
    for interaction in ordered_interactions or ():
        if interaction.kind != "head":
            continue
        row = 1 + int(np.argmin(np.abs(ma.depths[1:] - interaction.depth)))
        depth = float(ma.depths[row])
        sides = []
        if min(source_depths) <= depth + tolerance and min(receiver_depths) <= depth + tolerance:
            sides.append(True)
        if max(source_depths) >= depth - tolerance and max(receiver_depths) >= depth - tolerance:
            sides.append(False)
        for source_phase in source_phases:
            _, phases = _head_wave_phases(source_phase, ordered_interactions)
            if len(ordered_interactions) > 1 or len(set(phases)) > 1:
                sides = [True, False]
            phase = phases[1]
            if all(interface_side(ma, phase, row, above) == (0.0, 0.0) for above in (True, False)):
                raise ValueError(
                    f"No {phase} wave runs along the interface at depth "
                    f"{_user_depth(ma, depth)}: both sides are fluids (Vs = 0)."
                )
            if any(interface_glide(ma, phase, row, above) is None for above in sides):
                raise ValueError(
                    f"A wave along the interface at depth {_user_depth(ma, depth)} would run "
                    "where the velocity increases away from the interface. A path a little "
                    "farther from the interface is always faster."
                )


def _origin(dip: LayerDip) -> np.ndarray:
    """The point O = (x0, y0, 0) of *dip*."""
    return np.array([dip.origin[0], dip.origin[1], 0.0])


def _to_layer_frame(dip: LayerDip, points: np.ndarray) -> np.ndarray:
    """Coordinates P' = R (P - O) of points, shape ``(n, 3)``, in the frame of the layers."""
    return (np.asarray(points, dtype=float) - _origin(dip)) @ dip.rotation().T


def _to_user_frame(dip: LayerDip, points: np.ndarray) -> np.ndarray:
    """Coordinates P = O + R^T P' of points of the frame of the layers, shape ``(n, 3)``."""
    return np.asarray(points, dtype=float) @ dip.rotation() + _origin(dip)


def _layer_frame_model(velocity_df: pd.DataFrame, cos_dip: float) -> pd.DataFrame:
    """The model along the normal of the layers: depths times cos(dip), gradients over it."""
    model = velocity_df.copy()
    model["Depth"] = velocity_df["Depth"].to_numpy(dtype=float) * cos_dip
    for name in ("dVp_dz", "dVs_dz"):
        if name in model.columns:
            model[name] = velocity_df[name].to_numpy(dtype=float) / cos_dip
    return model


def _in_user_frame(
    traced,
    dip: LayerDip,
    sources: np.ndarray,
    receivers: np.ndarray,
    velocity_df: pd.DataFrame,
):
    """Record *dip* in the results, and return their paths and sensitivities to the user.

    *sources*, *receivers* and *velocity_df* are the inputs of the user.
    The sensitivity records get the derivatives with respect to the angles
    of *dip*, also for a dip of zero (see :func:`_sensitivities_with_dip`).
    """
    model = None
    for result in traced.values() if isinstance(traced, dict) else (traced,):
        result.dip = dip
        if dip.angle != 0.0 and result.rays is not None:
            result.rays = [
                None if ray is None else _to_user_frame(dip, ray) for ray in result.rays
            ]
        if result.sensitivities is not None:
            model = model or ModelArrays.from_dataframe(velocity_df)
            result.sensitivities = _sensitivities_with_dip(
                result.sensitivities, dip, sources, receivers, model
            )
    return traced


def trace_rays(
    sources: np.ndarray,
    receivers: np.ndarray,
    velocity_df: pd.DataFrame,
    source_phase: str | Sequence[str] = "P",
    reflection: Sequence[tuple[float, str]] | None = None,
    refraction: Sequence[tuple[float, str]] | None = None,
    requested: Sequence[str] | None = DEFAULT_REQUESTED,
    transcoef_method: str = "standard",
    n_jobs: int = -1,
    backend: str = "loky",
    sequential_limit: int | None = None,
    rays_per_chunk: int | None = None,
    tol: float = 1e-4,
    max_iter: int = 10,
    verbose: bool = True,
    itinerary: RayItinerary | None = None,
    first_arrival: bool = False,
    dip: LayerDip | None = None,
) -> TraceResult | dict[str, TraceResult]:
    r"""Trace rays for all source-receiver pairs.

    Every source is paired with every receiver, producing
    ``n_src x n_rcv`` rays (each source traced to all receivers).

    Parameters
    ----------
    sources : numpy.ndarray
        Source coordinates, shape ``(n_src, 3)`` or ``(3,)``.
    receivers : numpy.ndarray
        Receiver coordinates, shape ``(n_rcv, 3)`` or ``(3,)``.
    velocity_df : pandas.DataFrame
        Velocity model with columns ``Depth``, ``Vp``, ``Vs`` and
        optionally ``Rho``, ``Qp``, ``Qs``, ``dVp_dz`` and ``dVs_dz``.
        ``Vs`` = 0 marks a fluid layer, such as water (see Notes).
        The gradient columns (1/s) give a velocity that changes linearly
        with depth in each layer (see Notes).
    source_phase : str or sequence of str
        Initial wave phase(s) at source: ``'P'``, ``'SV'``, ``'SH'``,
        or legacy ``'S'`` (alias for ``'SV'``). If a sequence is
        provided, a dictionary of ``TraceResult`` objects keyed by
        canonical phase is returned.
    reflection : list of (depth, phase), optional
        Reflection points as ``(depth, out_phase)`` tuples, in the order the
        ray meets them.
    refraction : list of (depth, phase), optional
        Refraction / mode-conversion points as ``(depth, out_phase)`` tuples.
        Each acts wherever the path of a pair crosses its depth.
    requested : sequence of str, optional
        Explicit set of requested outputs. Valid names are
        ``travel_times``, ``rays``, ``ray_parameters``, ``tstar``,
        ``spreading``, ``trans_product``, ``complex_coefficient_product``,
        ``diagnostics``, ``sensitivities``, ``branches``,
        ``doffset_dray_parameter``, ``endpoint_cosines``,
        ``wavefront_curvatures``, ``endpoint_directions``,
        ``turning_layers`` and ``kmah_indices``. The set must include
        ``travel_times``.
        Diagnostic and sensitivity records are allocated only when
        explicitly requested.
    transcoef_method : str
        ``'standard'`` (Zoeppritz) or ``'normalized'``. The legacy
        spelling ``'angle'`` is an alias for ``'standard'``.
    n_jobs : int
        Number of parallel jobs (``-1`` = all physical cores).
    backend : str
        Joblib parallel backend (default ``'loky'``).
    sequential_limit : int or None
        Number of rays up to which the call runs in this process, without
        parallel workers. *None*, the default, means 1,000,000 rays if the
        batch solver can trace the call, and 10,000 rays if not. A call of
        the batch solver with ``diagnostics`` or ``sensitivities`` then never
        uses workers (see Notes).
    rays_per_chunk : int or None
        Maximum number of rays per task above ``sequential_limit``. It
        bounds the memory a task holds while it runs, not the size of the
        output. If *None*, it is chosen from the number of rays and workers
        and from the measured output size per ray (see Notes).
    tol : float
        Newton convergence tolerance (m).
    max_iter : int
        Maximum Newton iterations.
    verbose : bool
        If *True*, print the task plan, the estimated output size and the
        progress of tracing above ``sequential_limit``.
    itinerary : RayItinerary, optional
        Explicit ordered interaction sequence. It cannot be combined with
        legacy ``reflection`` or ``refraction`` arguments. The itinerary's
        source phase is authoritative; a non-default explicit
        ``source_phase`` must agree with it.
    first_arrival : bool
        If *True*, return for each pair the earliest of the direct wave and
        all head waves. This is the first-arrival time that an eikonal
        solver computes on a grid; here it comes from rays, without a grid.
        Each phase is traced on its own velocity, without mode conversion.
        It cannot be combined with ``itinerary``, ``reflection`` or
        ``refraction``. The ``branches`` output names the earliest branch.
        If waves have the same time, the direct wave comes first, and then
        the wave along the deepest interface.
        In a model with velocity gradients, the direct wave includes the
        rays that turn, and the head waves include the other waves along
        interfaces (see Notes).
    dip : LayerDip, optional
        Common dip of all interfaces.  The model is then the log of a
        vertical well at the origin of the dip (see Notes).  *None*, the
        default, means horizontal layers.

    Returns
    -------
    TraceResult or dict of TraceResult

    Notes
    -----
    The path must exist: without *dip*, a ``ValueError`` is raised if a pair
    cannot be connected in the prescribed order, for example a receiver below
    the reflector of a reflected wave from above.

    An interface belongs to the layer below it. A point within 1e-9 m of an
    interface counts as a point on it, so that a rounding error of its depth
    does not select its layer. If both points lie on the same interface, a
    horizontal ray between them therefore runs in the layer below. For the
    ray in the layer above, move both points up, for example by 1 mm.

    A layer with ``Vs`` = 0 is a fluid, such as water. It carries only P
    waves, so a wave that is an S wave in a solid needs a conversion to P
    where it enters the fluid. An itinerary, or a ``reflection`` or
    ``refraction`` list, with an S leg in a fluid has no path, and the
    ``ValueError`` names the leg. A direct S wave through a fluid has NaN
    outputs, an empty ray path and a ``failure_reason`` in its diagnostics.
    The coefficients at the boundary of a fluid are those of a boundary that
    can slip (see :func:`psv_rt_coefficients`).

    With the gradient columns, the velocity in layer :math:`k` is
    :math:`v(z) = V_k + g_k\,(z - D_k)`, where :math:`V_k` is the ``Vp`` or
    ``Vs`` value and :math:`D_k` the ``Depth`` of the layer; the first layer
    continues the same line above its top. ``Rho``, ``Qp`` and ``Qs`` stay
    constant in each layer. A missing gradient column, or zero gradients
    only, gives the constant-velocity results unchanged. Each leg in a
    gradient layer is an arc of a circle. An itinerary without a ray, for
    example a reflection beyond the largest offset of a leg that would turn
    before its interface, gives NaN outputs, an empty ray path and a
    ``failure_reason`` in its diagnostics. ``endpoint_directions`` shows the
    vertical direction of the ray at each endpoint, which
    ``endpoint_cosines`` does not: a ray that turns leaves a deep source
    downward.

    The direct wave in a model with gradients is the earliest of its rays,
    the first one of :func:`trace_all_direct_rays`. These are the ray of the
    constant-velocity case, which can turn only as an arc in the layer of
    both endpoints, and the rays that turn in another layer: below the
    deeper endpoint where :math:`g_k > 0`, or above the shallower endpoint
    where :math:`g_k < 0`. A turning ray
    crosses each layer between its endpoints once and each layer between
    them and its turning point twice. More than one ray connects the
    endpoints where the ranges of offsets of two layers overlap, or where
    the rays of one layer fold back (a triplication). ``n_rays`` in the
    diagnostics counts these rays, ``turning_layers`` gives the layer in
    which the returned ray turns, and :func:`trace_all_direct_rays` returns
    all of them. Where no ray exists, for example in a shadow zone, the
    outputs are NaN.

    Where the rays of a branch fold back, they touch a caustic. A ray that
    turns in another layer has touched one if :math:`X_p > 0`, and its
    ``kmah_indices`` is then 1. For the time dependence
    :math:`e^{-i\omega t}` with :math:`\omega > 0`, as in
    :cite:t:`AkiRichards2002` and :cite:t:`Cerveny2001`, each caustic
    multiplies the amplitude by :math:`e^{-i\pi/2}`, and
    ``complex_coefficient_product`` takes the vertical slowness beyond the
    critical angle with a positive imaginary part. For the time dependence
    :math:`e^{i\omega t}`, take the complex conjugate of both. The
    ``spreading`` uses :math:`|X_p|`. Zero-order ray theory fails near a
    caustic and where a ray grazes an interface. ``branch_edge_distance``
    in the diagnostics gives the offset distance from the ray to the nearest
    such edge of its family of rays; the junction where a turning ray
    continues the ray without a turning point is an edge only if the ray
    there is horizontal at two points. At a fold,
    :math:`X_p = 0` and the sensitivity record is invalid; towards it, the
    derivatives of the ray parameter grow without limit.

    In a model with gradients, a wave runs along an interface on the side
    with the larger velocity :math:`v_i` of its phase there, or on the side
    beyond it if the velocity has no jump. This is a head wave, a wave along
    an interface without a velocity jump, or a wave along the largest
    velocity of a gradient layer next to a slower layer. Its legs can cross
    layers with a gradient, but not where the velocity is larger than
    :math:`v_i`. The interface can also lie between the endpoints, if
    :math:`v_i` is the largest velocity between them.
    ``Interaction(depth, "head", phase)`` and ``first_arrival=True`` trace
    these waves as head waves. ``Interaction(depth, "head", phase)`` raises
    a ``ValueError`` where the velocity on the side with :math:`v_i`
    increases away from the interface: a path a little farther from the
    interface is always faster. LayTracer traces rays with at most one
    turning point.
    For a pair in a low-velocity channel, where one ray parameter turns a
    ray both above and below the endpoints, ``channel`` in the diagnostics
    is True. The rays with more turning points are later arrivals, never the
    first.

    A head wave (``Interaction(depth, "head", phase)`` or a first arrival
    with ``branches >= 0``) has a closed-form time, :math:`p = 1/v_n` and
    path. Where it does not exist, its outputs are NaN and its ray path is
    empty. Its amplitude is not that of a zero-order ray: it has an extra
    factor of order :math:`1/\omega` and fails near the critical distance.
    Its ``spreading``, ``trans_product`` and ``complex_coefficient_product``
    are therefore NaN.

    A head wave can change between P and SV. The phase that meets the
    interface, the phase along it (``interface_phase``) and the phase that
    leaves it (``outgoing_phase``) can differ, and ``"transmit"``
    interactions convert the wave at other interfaces before and after it.
    Such a wave runs on the side of the interface where its phase along it
    is faster, at the velocity :math:`v_n` there. It exists if its phase in
    each layer of the legs is slower than :math:`v_n` and the offset reaches
    the critical distance. The endpoints can lie on the same side of the
    interface or on different sides. Along the boundary of a fluid, an S wave
    runs only in the solid.

    ``doffset_dray_parameter``, ``endpoint_cosines`` and
    ``wavefront_curvatures`` describe the wavefront where the ray meets an
    endpoint, for a wave that comes from the other endpoint. With the
    velocity :math:`v_e` and the cosine :math:`c_e` of the ray angle from the
    vertical at the endpoint, the principal curvatures are

    .. math::

       \kappa_{\mathrm{in}} = \frac{v_e}{c_e^2\,X_p}, \qquad
       \kappa_{\mathrm{out}} = \frac{p\,v_e}{X}

    in the ray plane and across it, where :math:`X_p = \partial X/\partial p`
    and :math:`X` is the epicentral distance. Where the endpoint lies in a layer with
    the velocity gradient :math:`g_e`, :math:`\kappa_{\mathrm{in}}` has the
    extra term :math:`-\sigma_e\,p^2 v_e g_e/c_e`, with :math:`\sigma_e = 1`
    for a wave that arrives at the endpoint moving downward and -1 for one
    that arrives moving upward. :math:`X_p` and the cosines
    keep full precision near grazing incidence. A vertical ray has
    :math:`X_p = \sum_k h_k v_k`, and both curvatures equal :math:`v_e/X_p`.
    A horizontal ray within one layer has an infinite :math:`X_p`, zero
    cosines and both curvatures equal to :math:`1/X`. A head wave has an
    infinite :math:`X_p`, which leaves only the gradient term of
    :math:`\kappa_{\mathrm{in}}`. An endpoint on its interface takes the
    velocity on a side where the wave exists: the side of the other endpoint,
    if possible, or, for two endpoints on it, the side that does not carry
    the wave (the solid side for an S wave along the boundary of a fluid).
    For a converted head wave, a side where the phase of the leg is slower
    than the phase along the interface takes precedence. A
    receiver on the interface of the last interaction meets
    the outgoing wave there. The three outputs are NaN for coincident
    endpoints.

    With ``dip``, all interfaces are parallel planes with the dip
    :math:`\delta`. In the frame of the layers of :class:`LayerDip`, the
    model is horizontally layered, so every ray stays in one plane and every
    wave type of horizontal layers applies. LayTracer rotates the endpoints
    into that frame, traces the rays there, and returns the paths in the
    frame of the user. The ``Depth`` column gives the vertical depths of the
    interfaces at the origin of the dip, so that an interface lies at the
    distance ``Depth`` :math:`\cos\delta` from it along the normal. The
    depths of an ``Interaction`` and of ``reflection`` and ``refraction``
    are ``Depth`` values. The gradient columns are vertical gradients along
    the vertical through the origin; along the normal, the gradient is
    ``dVp_dz`` :math:`/\cos\delta`. Travel times, :math:`t^*`, amplitudes,
    curvatures, branches and diagnostics do not depend on the frame.
    ``ray_parameters`` is the component of the slowness along the layers,
    :math:`X` in ``doffset_dray_parameter`` is the offset along them, and
    ``endpoint_cosines`` and ``endpoint_directions`` refer to the normal. A
    pair that an itinerary cannot reach, for example a receiver beyond the
    line where an interface reaches the surface, gets NaN outputs, an empty
    ray path and a ``failure_reason`` in its diagnostics; without ``dip``,
    such a pair raises a ``ValueError``. As for horizontal layers, the model
    continues above the ground, so a path can leave the ground where an
    interface crops out between the endpoints. A dip of zero gives the
    results of horizontal layers. The sensitivities are derivatives with
    respect to the inputs of the user: the endpoint coordinates, the
    ``Depth`` values and the vertical gradients. Their fields
    ``dtravel_time_ddip`` and ``dtravel_time_dazimuth`` give the
    derivatives with respect to the angles of the dip (s per degree), also
    for a dip of zero; the interfaces then turn about the vertical through
    the origin of the dip.

    A batch solver traces many rays in one calculation (see
    :ref:`batch-solver`). Only special rays are traced one by one, for example
    those that need more than ``max_iter`` iterations, and all rays of a model
    in which a gradient makes a velocity zero or negative inside a layer. For
    the travel times of direct waves in 10 layers, the batch solver needs about
    0.5 microseconds per ray and the other way about 150; with
    ``sensitivities``, they need about 7 and 350. In 10 layers with a gradient,
    they need about 5 and at least 350, and with ``sensitivities`` about 14 and
    at least 800. The fixed cost of a call is about 0.3 ms, or 0.6 ms with
    ``sensitivities`` and 1.3 ms with a gradient, so one call with all sources
    and receivers is much faster than one call for each pair. The results of
    the two ways agree within rounding, but not always to the last digit.

    ``diagnostics`` and ``sensitivities`` are lists with one Python object
    per ray. A worker needs longer to return these objects than the batch
    solver to calculate them. With ``sequential_limit=None``, such a call of
    the batch solver therefore uses no workers. Above 10,000 rays, this
    process traces the tiles described below one after the other.

    Above ``sequential_limit`` the source-receiver matrix is split into
    tiles of at most ``rays_per_chunk`` rays. This division does not change
    the results. Each task writes its rays into NumPy columns, and the
    columns are copied into the preallocated output as soon as the task
    finishes. Memory use is therefore the output itself plus a few tiles per
    worker, independent of the number of rays. In a model with velocity
    gradients, each process that traces rays one by one also keeps up to
    about 256 MB for the turning rays of the pairs of depths that it has met.
    With the ``loky`` backend each worker gets one BLAS/OpenMP thread, because
    tracing makes no BLAS calls and OpenBLAS on Windows commits a buffer for
    every thread when NumPy is imported.

    The output size per ray is measured on a probe of up to 64 rays: exactly
    for array outputs and approximately for ray paths, diagnostics and
    sensitivities. With ``rays_per_chunk=None`` a tile holds at most 65,536
    rays and 16 MiB of results, and each worker gets at least 16 tasks. A
    ``RuntimeWarning`` is issued if the estimated output exceeds the
    available memory.
    """
    if first_arrival and (
        itinerary is not None or reflection is not None or refraction is not None
    ):
        raise ValueError(
            "first_arrival cannot be combined with itinerary, reflection or refraction."
        )
    if dip is not None and not isinstance(dip, LayerDip):
        raise TypeError("dip must be a LayerDip object.")
    ordered_interactions: tuple[Interaction, ...] | None = None
    if itinerary is not None:
        if not isinstance(itinerary, RayItinerary):
            raise TypeError("itinerary must be a RayItinerary object.")
        if reflection is not None or refraction is not None:
            raise ValueError(
                "itinerary cannot be combined with reflection or refraction."
            )
        if not isinstance(source_phase, str):
            raise ValueError("itinerary cannot be combined with multiple source phases.")
        supplied_phase = normalize_phase(source_phase)
        if supplied_phase != "P" and supplied_phase != itinerary.source_phase:
            raise ValueError("source_phase must agree with itinerary.source_phase.")
        source_phase = itinerary.source_phase
        ordered_interactions = tuple(itinerary.interactions)

    source_phases, return_dict = _normalize_source_phases(source_phase)
    transcoef_method = _normalize_transcoef_method(transcoef_method)
    requested_set = _normalize_requested(requested)
    need_rays = "rays" in requested_set
    need_ray_parameters = "ray_parameters" in requested_set
    need_tstar = "tstar" in requested_set
    need_spreading = "spreading" in requested_set
    need_trans_product = "trans_product" in requested_set
    need_complex_coefficient_product = "complex_coefficient_product" in requested_set
    need_diagnostics = "diagnostics" in requested_set
    need_sensitivities = "sensitivities" in requested_set
    need_branches = "branches" in requested_set
    need_doffset_dray_parameter = "doffset_dray_parameter" in requested_set
    need_endpoint_cosines = "endpoint_cosines" in requested_set
    need_wavefront_curvatures = "wavefront_curvatures" in requested_set
    need_endpoint_directions = "endpoint_directions" in requested_set
    need_turning_layers = "turning_layers" in requested_set
    need_kmah_indices = "kmah_indices" in requested_set

    sources = _normalize_points(sources, "sources")
    receivers = _normalize_points(receivers, "receivers")
    n_src = sources.shape[0]
    n_rcv = receivers.shape[0]
    n_rays = n_src * n_rcv

    refl_list = _normalize_interaction_phases(reflection)
    refr_list = _normalize_interaction_phases(refraction)

    ma = ModelArrays.from_dataframe(velocity_df)
    model_depths = ma.depths
    tol_depth = 1e-6

    def _validate_depths(interactions, name):
        for z, ph in interactions:
            if not np.any(np.abs(model_depths - z) < tol_depth):
                raise ValueError(
                    f"Invalid {name} depth {z}. Must match a model interface: {model_depths}"
                )
            if name == "reflection" and abs(z - model_depths[0]) < tol_depth:
                raise ValueError(
                    f"Reflection at the surface (z={z}), the top of the model, is not "
                    "currently supported for physical amplitude calculations. Please "
                    "use a shallow internal interface instead."
                )
            normalize_phase(ph)

    _validate_depths(refl_list, "reflection")
    _validate_depths(refr_list, "refraction")
    if ordered_interactions is not None:
        explicit_reflections = [
            (interaction.depth, interaction.outgoing_phase)
            for interaction in ordered_interactions
            if interaction.kind == "reflect"
        ]
        explicit_transmissions = [
            (interaction.depth, interaction.outgoing_phase)
            for interaction in ordered_interactions
            if interaction.kind == "transmit"
        ]
        _validate_depths(explicit_reflections, "reflection")
        _validate_depths(explicit_transmissions, "transmission")
        for interaction in ordered_interactions:
            if interaction.kind == "head" and not np.any(
                np.abs(model_depths[1:] - interaction.depth) < tol_depth
            ):
                raise ValueError(
                    f"Invalid head-wave depth {interaction.depth}. Must match a model "
                    f"interface below the top of the model: {model_depths[1:]}"
                )

    # A depth that is only close to its interface would leave a thin leg beyond
    # it, or read the material on the wrong side.
    def _on_interface(depth):
        return float(model_depths[np.argmin(np.abs(model_depths - depth))])

    refl_list = [(_on_interface(z), ph) for z, ph in refl_list]
    refr_list = [(_on_interface(z), ph) for z, ph in refr_list]
    if ordered_interactions is not None:
        ordered_interactions = tuple(
            replace(interaction, depth=_on_interface(interaction.depth))
            for interaction in ordered_interactions
        )

    phase_changes = refl_list + refr_list + [
        (item.depth, phase)
        for item in ordered_interactions or ()
        for phase in (item.interface_phase, item.outgoing_phase)
        if phase is not None
    ]
    for phase in source_phases:
        _validate_sh_coupling(phase, phase_changes)
    _check_velocities(velocity_df, [*source_phases, *(phase for _, phase in phase_changes)])

    refl_z = {z for z, _ in refl_list}
    refr_z = {z for z, _ in refr_list}
    common = refl_z.intersection(refr_z)
    if common:
        raise ValueError(f"Cannot strictly reflect and refract at the same depth(s): {common}")
    if len(refr_z) < len(refr_list):
        raise ValueError("A refraction depth can be given only once.")

    user_inputs = (sources, receivers, velocity_df)
    if dip is not None and dip.angle != 0.0:
        # Trace in the frame of the layers; _finish returns the results to the user.
        cos_dip = math.cos(math.radians(dip.angle))
        model = ModelArrays.from_dataframe(_layer_frame_model(velocity_df, cos_dip))
        ma = replace(model, dip_cosine=cos_dip)
        sources = _to_layer_frame(dip, sources)
        receivers = _to_layer_frame(dip, receivers)
        refl_list = [(z * cos_dip, phase) for z, phase in refl_list]
        refr_list = [(z * cos_dip, phase) for z, phase in refr_list]
        if ordered_interactions is not None:
            ordered_interactions = tuple(
                replace(interaction, depth=interaction.depth * cos_dip)
                for interaction in ordered_interactions
            )
    sources = _snap_to_interfaces(sources, ma.depths)
    receivers = _snap_to_interfaces(receivers, ma.depths)

    def _finish(columns):
        results = _column_results(columns)
        traced = results if return_dict else results[source_phases[0]]
        return traced if dip is None else _in_user_frame(traced, dip, *user_inputs)

    _check_head_waves(
        ma, source_phases, ordered_interactions, sources[:, 2], receivers[:, 2]
    )

    common_kw = dict(
        ma=ma,
        source_phases=source_phases,
        return_dict=return_dict,
        refl_list=refl_list,
        refr_list=refr_list,
        ordered_interactions=ordered_interactions,
        need_rays=need_rays,
        need_ray_parameters=need_ray_parameters,
        need_tstar=need_tstar,
        need_spreading=need_spreading,
        need_trans_product=need_trans_product,
        need_complex_coefficient_product=need_complex_coefficient_product,
        need_diagnostics=need_diagnostics,
        need_sensitivities=need_sensitivities,
        need_branches=need_branches,
        need_doffset_dray_parameter=need_doffset_dray_parameter,
        need_endpoint_cosines=need_endpoint_cosines,
        need_wavefront_curvatures=need_wavefront_curvatures,
        need_endpoint_directions=need_endpoint_directions,
        need_turning_layers=need_turning_layers,
        need_kmah_indices=need_kmah_indices,
        transcoef_method=transcoef_method,
        tol=tol,
        max_iter=max_iter,
        first_arrival=first_arrival,
        nan_if_unreachable=dip is not None,
    )

    if sequential_limit is None:
        batch = all(can_trace(phase, common_kw) for phase in source_phases)
        sequential_limit = _SEQUENTIAL_LIMIT_BATCH if batch else _SEQUENTIAL_LIMIT
        if batch and (need_diagnostics or need_sensitivities):
            # A worker needs longer to return a record than this process to calculate it.
            n_jobs, sequential_limit = 1, _SEQUENTIAL_LIMIT
    if n_rays <= sequential_limit:
        return _finish(_trace_batch(None, sources, receivers, common_kw)[1])

    if n_jobs == 0:
        raise ValueError("n_jobs must not be 0.")
    if n_jobs == -1:
        n_workers = min(psutil.cpu_count(logical=False) or 4, n_rays)
    elif n_jobs < 0:
        n_workers = max(1, (psutil.cpu_count(logical=False) or 4) + n_jobs + 1)
    else:
        n_workers = n_jobs

    # Measure the output size per ray on a small probe: exact for arrays,
    # approximate for ray paths, diagnostics and sensitivities.
    probe_src = sources[np.unique(np.linspace(0, n_src - 1, min(n_src, 8)).astype(int))]
    probe_rcv = receivers[np.unique(np.linspace(0, n_rcv - 1, min(n_rcv, 8)).astype(int))]
    _, probe = _trace_batch(None, probe_src, probe_rcv, common_kw)
    bytes_per_ray = sum(
        _column_bytes(column) for columns in probe.values() for column in columns.values()
    ) / (len(probe_src) * len(probe_rcv))

    if rays_per_chunk is None:
        rays_per_task = min(
            _MAX_RAYS_PER_TASK,
            -(-n_rays // (_TASKS_PER_WORKER * n_workers)),
            max(1, int(_MAX_BYTES_PER_TASK // bytes_per_ray)),
        )
    else:
        rays_per_task = max(1, int(rays_per_chunk))

    # Near-square tiles keep the source and receiver slices sent to workers small.
    src_per_tile = min(n_src, max(1, math.isqrt(rays_per_task)))
    rcv_per_tile = min(n_rcv, max(1, rays_per_task // src_per_tile))
    src_per_tile = min(n_src, max(1, rays_per_task // rcv_per_tile))
    tiles = [
        (s0, min(s0 + src_per_tile, n_src), r0, min(r0 + rcv_per_tile, n_rcv))
        for s0 in range(0, n_src, src_per_tile)
        for r0 in range(0, n_rcv, rcv_per_tile)
    ]

    output_bytes = n_rays * bytes_per_ray
    transient_bytes = (2 * n_workers + 1) * rays_per_task * bytes_per_ray
    available_mem = psutil.virtual_memory().available
    if output_bytes + transient_bytes > available_mem:
        warnings.warn(
            f"trace_rays: the requested outputs for {n_rays:,} rays need about "
            f"{_format_bytes(output_bytes)}, but only {_format_bytes(available_mem)} "
            "of memory is available; expect heavy swapping or a MemoryError. "
            "Request fewer outputs or trace the receivers in parts.",
            RuntimeWarning,
            stacklevel=2,
        )
    if verbose:
        print(
            f"Tracing {n_rays:,} rays in {len(tiles):,} tasks of up to "
            f"{rays_per_task:,} rays (n_jobs={n_workers}; output "
            f"{_format_bytes(output_bytes)}, {_format_bytes(available_mem)} available)..."
        )

    out = {phase: _empty_columns(n_rays, common_kw) for phase in source_phases}
    # Tracing makes no BLAS calls, so loky workers get one BLAS/OpenMP thread:
    # OpenBLAS on Windows commits a buffer per thread when NumPy is imported.
    worker_threads = {"inner_max_num_threads": 1} if backend == "loky" else {}
    total_start = time.time()
    n_done = 0
    reported = 0
    with parallel_config(backend=backend, **worker_threads):
        tile_results = Parallel(
            n_jobs=n_workers,
            return_as="generator_unordered",
            max_nbytes=None,
        )(
            delayed(_trace_batch)(
                tile, sources[tile[0]:tile[1]], receivers[tile[2]:tile[3]], common_kw
            )
            for tile in tiles
        )
        for tile, columns in tile_results:
            for phase, phase_columns in columns.items():
                _scatter_tile(out[phase], phase_columns, tile, n_rcv)
            n_done += (tile[1] - tile[0]) * (tile[3] - tile[2])
            if verbose and 10 * n_done // n_rays > reported:
                reported = 10 * n_done // n_rays
                elapsed = time.time() - total_start
                print(
                    f"  {10 * reported}% done ({_format_seconds(elapsed)}) - "
                    f"ETA: {_format_seconds(elapsed * (n_rays - n_done) / n_done)}"
                )

    if verbose:
        print(f"All tasks complete. Total time: {_format_seconds(time.time() - total_start)}")

    return _finish(out)


def trace_all_direct_rays(
    source: np.ndarray,
    receiver: np.ndarray,
    velocity_df: pd.DataFrame,
    source_phase: str = "P",
    requested: Sequence[str] | None = DEFAULT_REQUESTED,
    transcoef_method: str = "standard",
    tol: float = 1e-4,
    max_iter: int = 10,
) -> TraceResult:
    r"""Trace all rays of the direct wave between one source and one receiver.

    In a model with velocity gradients, more than one ray of the direct wave
    can connect two points: the ray without a turning point and the rays
    that turn in other layers (see the Notes of :func:`trace_rays`).
    :func:`trace_rays` returns the earliest of them. This function returns
    all of them, which gives the later arrivals of a triplication.

    Parameters
    ----------
    source, receiver : numpy.ndarray
        Coordinates of the source and of the receiver, shape ``(3,)``.
    velocity_df : pandas.DataFrame
        Velocity model, as in :func:`trace_rays`.
    source_phase : str
        Wave phase: ``'P'``, ``'SV'``, ``'SH'``, or ``'S'`` (alias for
        ``'SV'``).
    requested : sequence of str, optional
        Requested outputs, as in :func:`trace_rays`.
    transcoef_method : str
        ``'standard'`` (Zoeppritz) or ``'normalized'``.
    tol : float
        Newton convergence tolerance (m) for the ray without a turning point.
    max_iter : int
        Maximum Newton iterations for the ray without a turning point.

    Returns
    -------
    TraceResult
        One entry for each ray, sorted by travel time. If rays have the same
        time, the ray without a turning point, or the arc in the layer of both
        endpoints, comes first, then a ray with the KMAH index 0, and then a
        ray that turns below the endpoints. The ``n_rays`` of the diagnostics
        is the number of entries. Empty where no ray exists, as in a shadow
        zone: :func:`trace_rays` then gives the reason in its diagnostics. In
        a model without velocity gradients, the only entry is the ray of
        :func:`trace_rays`.
    """
    source = np.asarray(source, dtype=float).reshape(-1)
    receiver = np.asarray(receiver, dtype=float).reshape(-1)
    if source.shape != (3,) or receiver.shape != (3,):
        raise ValueError("source and receiver must each have three coordinates.")
    _normalize_points([source, receiver], "source and receiver")
    if not isinstance(source_phase, str):
        raise ValueError("source_phase must be one phase.")
    phase = normalize_phase(source_phase)
    _check_velocities(velocity_df, [phase])
    requested_set = _normalize_requested(requested)
    ma = ModelArrays.from_dataframe(velocity_df)
    source, receiver = _snap_to_interfaces(np.array([source, receiver]), ma.depths)
    rays = _trace_one(
        ma=ma,
        src=source,
        rcv=receiver,
        source_phase=phase,
        refl_list=[],
        refr_list=[],
        ordered_interactions=None,
        need_rays="rays" in requested_set,
        need_ray_parameters="ray_parameters" in requested_set,
        need_tstar="tstar" in requested_set,
        need_spreading="spreading" in requested_set,
        need_trans_product="trans_product" in requested_set,
        need_complex_coefficient_product="complex_coefficient_product" in requested_set,
        need_diagnostics="diagnostics" in requested_set,
        need_sensitivities="sensitivities" in requested_set,
        transcoef_method=transcoef_method,
        tol=tol,
        max_iter=max_iter,
        need_doffset_dray_parameter="doffset_dray_parameter" in requested_set,
        need_endpoint_cosines="endpoint_cosines" in requested_set,
        need_wavefront_curvatures="wavefront_curvatures" in requested_set,
        need_endpoint_directions="endpoint_directions" in requested_set,
        all_rays=True,
    )
    return _unpack_results(rays, requested_set, phase)
