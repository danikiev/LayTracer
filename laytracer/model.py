r"""
Velocity model representation and layer geometry for 1-D layered media.

This module provides a :class:`LayerStack` data structure that encapsulates
the sequence of layers traversed by a ray between a source and receiver,
and a helper :func:`build_layer_stack` to extract this structure from a
velocity model (DataFrame or :class:`ModelArrays`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Union

import numpy as np
import pandas as pd


def normalize_phase(phase: str) -> str:
    """Return the canonical body-wave phase name."""
    phase_norm = str(phase).upper()
    if phase_norm == "S":
        return "SV"
    if phase_norm in ("P", "SV", "SH"):
        return phase_norm
    raise ValueError(f"Invalid phase '{phase}'. Must be 'P', 'SV', 'SH', or 'S'.")


def velocity_key(phase: str) -> str:
    """Return the velocity column key used by *phase*."""
    return "Vp" if normalize_phase(phase) == "P" else "Vs"


def q_factor_key(phase: str) -> str:
    """Return the Q-factor key used by *phase*."""
    return "qp" if normalize_phase(phase) == "P" else "qs"


@dataclass
class LayerStack:
    r"""Layers traversed by a ray between source and receiver depths.

    Parameters
    ----------
    h : numpy.ndarray
        Layer thicknesses (m), shape ``(N,)``.  Ordered from the
        shallowest traversed depth to the deepest.
    vp : numpy.ndarray
        P-wave velocities (m/s), shape ``(N,)``.
    vs : numpy.ndarray
        S-wave velocities (m/s), shape ``(N,)``.
    rho : numpy.ndarray or None
        Densities (kg/m^3), shape ``(N,)``, or *None*.
    qp : numpy.ndarray or None
        P-wave quality factors, shape ``(N,)``, or *None*.
    qs : numpy.ndarray or None
        S-wave quality factors, shape ``(N,)``, or *None*.
    vp_bottom, vs_bottom : numpy.ndarray or None
        P- and S-wave velocities (m/s) at the bottom of each layer of the
        stack, shape ``(N,)``.  *None* if the model has no velocity
        gradients; ``vp`` and ``vs`` then hold the velocity of each layer,
        and otherwise its velocity at the top.
    gp, gs : numpy.ndarray or None
        Gradients :math:`\mathrm{d}V_P/\mathrm{d}z` and
        :math:`\mathrm{d}V_S/\mathrm{d}z` (1/s) of each layer of the stack,
        shape ``(N,)``, or *None* if the model has no velocity gradients.
    """

    h: np.ndarray
    vp: np.ndarray
    vs: np.ndarray
    rho: np.ndarray | None = None
    qp: np.ndarray | None = None
    qs: np.ndarray | None = None
    vp_bottom: np.ndarray | None = None
    vs_bottom: np.ndarray | None = None
    gp: np.ndarray | None = None
    gs: np.ndarray | None = None

    @property
    def n_layers(self) -> int:
        """Number of layers in the stack."""
        return len(self.h)

    def v(self, vel_type: str = "Vp") -> np.ndarray:
        """Return the velocity array for the requested wave type.

        Parameters
        ----------
        vel_type : str
            ``'Vp'``, ``'Vs'``, ``'P'``, ``'SV'``, ``'SH'``, or ``'S'``.
        """
        vel_type_norm = str(vel_type).lower()
        if vel_type_norm in ("vp", "p"):
            return self.vp
        elif vel_type_norm in ("vs", "s", "sv", "sh"):
            return self.vs
        raise ValueError(
            f"vel_type must be 'Vp', 'Vs', 'P', 'SV', 'SH', or 'S', got '{vel_type}'"
        )

    def q_factor(self, vel_type: str = "Vp") -> np.ndarray | None:
        """Return the Q-factor array for the requested wave type."""
        vel_type_norm = str(vel_type).lower()
        if vel_type_norm in ("vp", "p"):
            return self.qp
        if vel_type_norm not in ("vs", "s", "sv", "sh"):
            raise ValueError(
                f"vel_type must be 'Vp', 'Vs', 'P', 'SV', 'SH', or 'S', got '{vel_type}'"
            )
        return self.qs


@dataclass
class ModelArrays:
    r"""Pre-extracted numpy arrays from a velocity DataFrame.

    Use :meth:`from_dataframe` to construct once and pass to
    :func:`build_layer_stack` to avoid repeated DataFrame
    column access when tracing many rays.

    Parameters
    ----------
    depths : numpy.ndarray
        Layer-top depths (m, positive downward), shape ``(L,)``, from the
        ``Depth`` column.  The last layer extends to infinite depth.
    vp, vs : numpy.ndarray
        P- and S-wave velocities (m/s), shape ``(L,)``.
    rho : numpy.ndarray or None
        Densities (kg/m^3), shape ``(L,)``, or *None* if the model has no
        ``Rho`` column.
    qp, qs : numpy.ndarray or None
        P- and S-wave quality factors, shape ``(L,)``, or *None* if the
        model has no ``Qp`` or ``Qs`` column.
    gp, gs : numpy.ndarray or None
        Velocity gradients :math:`\mathrm{d}V_P/\mathrm{d}z` and
        :math:`\mathrm{d}V_S/\mathrm{d}z` (1/s), shape ``(L,)``, from the
        optional ``dVp_dz`` and ``dVs_dz`` columns.  *None* if the column is
        missing or holds zeros only.  In layer :math:`k` the velocity is
        :math:`v(z) = V_k + g_k\,(z - D_k)`, where :math:`V_k` is the
        velocity in the ``Vp`` or ``Vs`` column and :math:`D_k` the
        ``Depth`` of the layer.  The first layer continues the same line
        above its top.
    dip_cosine : float
        Cosine of the common dip of the layers, 1 for horizontal ones.  For
        dipping layers, ``depths`` holds the distances along their normal,
        which are the ``Depth`` values times this cosine.
    """

    depths: np.ndarray
    vp: np.ndarray
    vs: np.ndarray
    rho: np.ndarray | None = None
    qp: np.ndarray | None = None
    qs: np.ndarray | None = None
    gp: np.ndarray | None = None
    gs: np.ndarray | None = None
    dip_cosine: float = 1.0

    @classmethod
    def from_dataframe(cls, vel_df: pd.DataFrame) -> "ModelArrays":
        """Extract arrays once from *vel_df*."""
        depths = vel_df["Depth"].values.astype(np.float64)
        # Layers of 1e-9 m or less do not count, so rounding may swap two rows.
        if not np.all(np.isfinite(depths)) or np.any(np.diff(depths) < -1e-9):
            raise ValueError(
                "The Depth column must hold finite values that do not decrease from row to row."
            )
        return cls(
            depths=depths,
            vp=vel_df["Vp"].values.astype(np.float64),
            vs=vel_df["Vs"].values.astype(np.float64),
            rho=vel_df["Rho"].values.astype(np.float64) if "Rho" in vel_df.columns else None,
            qp=vel_df["Qp"].values.astype(np.float64) if "Qp" in vel_df.columns else None,
            qs=vel_df["Qs"].values.astype(np.float64) if "Qs" in vel_df.columns else None,
            gp=_gradient_column(vel_df, "dVp_dz"),
            gs=_gradient_column(vel_df, "dVs_dz"),
        )

    @property
    def has_gradients(self) -> bool:
        """Whether a velocity of the model varies with depth within a layer."""
        return self.gp is not None or self.gs is not None

    def gradient(self, phase: str) -> np.ndarray | None:
        """Return the velocity gradients of *phase*, or *None* if they are all zero."""
        return self.gp if normalize_phase(phase) == "P" else self.gs


def _gradient_column(vel_df: pd.DataFrame, name: str) -> np.ndarray | None:
    """Return a gradient column as floats, or *None* if it is missing or all zero."""
    if name not in vel_df.columns:
        return None
    values = vel_df[name].values.astype(np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"The {name} column must hold finite values.")
    return values if np.any(values != 0.0) else None


@dataclass(frozen=True)
class LayerDip:
    r"""Common dip of all interfaces of a layered model.

    The layers are parallel planes that dip by ``angle`` toward
    ``azimuth``.  The velocity model is then the log of a vertical well at
    ``origin``: its ``Depth`` column gives the vertical depth of the top of
    each layer there, and its ``dVp_dz`` and ``dVs_dz`` columns the
    vertical gradients along that well.  :func:`~laytracer.trace_rays`
    takes it as ``dip``.

    Parameters
    ----------
    angle : float
        Dip of the layers (degrees), at least 0 and less than 90.
    azimuth : float
        Horizontal direction (degrees) in which the layers get deeper,
        from the +x axis toward the +y axis.  0, the default, means deeper
        toward +x, and 180 deeper toward -x.
    origin : tuple of float
        Horizontal point :math:`(x_0, y_0)` (m) where the ``Depth`` column
        gives the vertical depths of the interfaces.  Default ``(0, 0)``.

    Notes
    -----
    With the dip :math:`\delta` and the azimuth :math:`\varphi`, the unit
    vectors of the frame of the layers are

    .. math::

       \mathbf{e}_1 &= (\cos\delta\cos\varphi,\ \cos\delta\sin\varphi,\ \sin\delta), \\
       \mathbf{e}_2 &= (-\sin\varphi,\ \cos\varphi,\ 0), \\
       \mathbf{n} &= (-\sin\delta\cos\varphi,\ -\sin\delta\sin\varphi,\ \cos\delta),

    down the dip along the layers, along the strike, and normal to the
    layers toward the deeper ones.  A point :math:`\mathbf{P}` has the
    coordinates :math:`\mathbf{P}' = R\,(\mathbf{P} - \mathbf{O})` in this
    frame, where the rows of :math:`R` are :math:`\mathbf{e}_1`,
    :math:`\mathbf{e}_2` and :math:`\mathbf{n}`, and
    :math:`\mathbf{O} = (x_0, y_0, 0)`.  The interface with the ``Depth``
    value :math:`D` lies at the distance :math:`D\cos\delta` from
    :math:`\mathbf{O}` along the normal; see :meth:`vertical_depth`.
    """

    angle: float
    azimuth: float = 0.0
    origin: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        angle = float(self.angle)
        azimuth = float(self.azimuth)
        origin = tuple(float(value) for value in np.ravel(self.origin))
        if not (math.isfinite(angle) and 0.0 <= angle < 90.0):
            raise ValueError("The dip angle must be at least 0 and less than 90 degrees.")
        if not math.isfinite(azimuth):
            raise ValueError("The dip azimuth must be finite.")
        if len(origin) != 2 or not all(math.isfinite(value) for value in origin):
            raise ValueError("The dip origin must hold two finite coordinates (x0, y0).")
        object.__setattr__(self, "angle", angle)
        object.__setattr__(self, "azimuth", azimuth)
        object.__setattr__(self, "origin", origin)

    def rotation(self) -> np.ndarray:
        r"""Return the rotation :math:`R` into the frame of the layers.

        Returns
        -------
        numpy.ndarray
            Shape ``(3, 3)``.  Its rows are the unit vectors
            :math:`\mathbf{e}_1`, :math:`\mathbf{e}_2` and :math:`\mathbf{n}`
            of the frame of the layers (see Notes).
        """
        dip, azimuth = math.radians(self.angle), math.radians(self.azimuth)
        cos_dip, sin_dip = math.cos(dip), math.sin(dip)
        cos_azimuth, sin_azimuth = math.cos(azimuth), math.sin(azimuth)
        return np.array([
            [cos_dip * cos_azimuth, cos_dip * sin_azimuth, sin_dip],
            [-sin_azimuth, cos_azimuth, 0.0],
            [-sin_dip * cos_azimuth, -sin_dip * sin_azimuth, cos_dip],
        ])

    def vertical_depth(self, depth, x, y):
        r"""Return the vertical depth of an interface at horizontal points.

        Parameters
        ----------
        depth : float or array_like
            ``Depth`` value of the interface: its vertical depth at
            ``origin`` (m).
        x, y : float or array_like
            Horizontal coordinates of the points (m).

        Returns
        -------
        float or numpy.ndarray
            :math:`D + \tan\delta\,((x - x_0)\cos\varphi +
            (y - y_0)\sin\varphi)` (m), positive downward.
        """
        dip, azimuth = math.radians(self.angle), math.radians(self.azimuth)
        along_dip = (
            (np.asarray(x, dtype=float) - self.origin[0]) * math.cos(azimuth)
            + (np.asarray(y, dtype=float) - self.origin[1]) * math.sin(azimuth)
        )
        return np.asarray(depth, dtype=float) + math.tan(dip) * along_dip


def _layer_index(depth: float, boundaries: np.ndarray) -> int:
    """Return the index of the layer containing *depth*.

    Layer *k* spans from ``boundaries[k]`` (inclusive) to
    ``boundaries[k+1]`` (exclusive).  The last layer extends to
    infinity.

    Parameters
    ----------
    depth : float
        Query depth (positive downward).
    boundaries : numpy.ndarray
        Sorted layer-top depths from the velocity model.

    Returns
    -------
    int
        Layer index (0-based).
    """
    idx = int(np.searchsorted(boundaries, depth, side="right")) - 1
    return max(idx, 0)


def _extract_arrays(
    vel_model: Union[pd.DataFrame, ModelArrays],
) -> ModelArrays:
    """Return the model arrays of either input type."""
    if isinstance(vel_model, ModelArrays):
        return vel_model
    return ModelArrays.from_dataframe(vel_model)


def build_layer_stack(
    vel_model: Union[pd.DataFrame, ModelArrays],
    z_src: float,
    z_rcv: float,
) -> LayerStack:
    r"""Extract the layer stack between source and receiver depths.

    The returned :class:`LayerStack` contains the layers traversed by a
    ray connecting *z_src* and *z_rcv*, with partial thicknesses at the
    source and receiver layers.  Layers are always ordered from the
    shallowest point to the deepest, regardless of which endpoint is the
    source.

    Parameters
    ----------
    vel_model : pandas.DataFrame or ModelArrays
        Velocity model.  A DataFrame must have columns ``Depth``,
        ``Vp``, ``Vs`` (optional: ``Rho``, ``Qp``, ``Qs``, ``dVp_dz``,
        ``dVs_dz``).  A :class:`ModelArrays` instance avoids repeated
        column extraction when tracing many rays.
    z_src : float
        Source depth (positive downward, m).
    z_rcv : float
        Receiver depth (positive downward, m).

    Returns
    -------
    LayerStack
        In a model with velocity gradients, ``vp`` and ``vs`` are the
        velocities at the top of each layer of the stack, and ``vp_bottom``
        and ``vs_bottom`` those at its bottom.
    """
    model = _extract_arrays(vel_model)
    depths, vp_all, vs_all = model.depths, model.vp, model.vs
    rho_all, qp_all, qs_all = model.rho, model.qp, model.qs

    has_rho = rho_all is not None
    has_qp = qp_all is not None
    has_qs = qs_all is not None

    z_top = min(z_src, z_rcv)
    z_bot = max(z_src, z_rcv)

    i_top = _layer_index(z_top, depths)
    i_bot = _layer_index(z_bot, depths)

    # -- Single-layer case --
    if i_top == i_bot:
        h_arr = np.array([z_bot - z_top])
        slc = slice(i_top, i_top + 1)
        stack = LayerStack(
            h=h_arr,
            vp=vp_all[slc].copy(),
            vs=vs_all[slc].copy(),
            rho=rho_all[slc].copy() if has_rho else None,
            qp=qp_all[slc].copy() if has_qp else None,
            qs=qs_all[slc].copy() if has_qs else None,
        )
        if model.has_gradients:
            _add_gradients(stack, model, slc, np.array([z_top]), np.array([z_bot]))
        return stack

    # -- Multi-layer case --
    n = i_bot - i_top + 1
    h_arr = np.empty(n)

    # First (shallowest) layer: partial
    if i_top + 1 < len(depths):
        h_arr[0] = depths[i_top + 1] - z_top
    else:
        h_arr[0] = z_bot - z_top  # only layer

    # Middle layers: full thickness
    for k in range(1, n - 1):
        idx = i_top + k
        if idx + 1 < len(depths):
            h_arr[k] = depths[idx + 1] - depths[idx]
        else:
            h_arr[k] = z_bot - depths[idx]

    # Last (deepest) layer: partial
    h_arr[n - 1] = z_bot - depths[i_bot]

    slc = slice(i_top, i_bot + 1)
    stack = LayerStack(
        h=h_arr,
        vp=vp_all[slc].copy(),
        vs=vs_all[slc].copy(),
        rho=rho_all[slc].copy() if has_rho else None,
        qp=qp_all[slc].copy() if has_qp else None,
        qs=qs_all[slc].copy() if has_qs else None,
    )
    if model.has_gradients:
        tops = np.concatenate(([z_top], depths[i_top + 1:i_bot + 1]))
        bottoms = np.concatenate((depths[i_top + 1:i_bot + 1], [z_bot]))
        _add_gradients(stack, model, slc, tops, bottoms)
    return stack


def _add_gradients(
    stack: LayerStack,
    model: ModelArrays,
    slc: slice,
    tops: np.ndarray,
    bottoms: np.ndarray,
) -> None:
    """Set the velocities at the top and bottom of each layer of *stack*.

    *tops* and *bottoms* are the depths of the top and bottom of each layer
    of the stack.  The velocity is :math:`v(z) = V_k + g_k (z - D_k)`.
    """
    depths = model.depths[slc]
    for name, velocities, gradients in (
        ("p", model.vp[slc], model.gp),
        ("s", model.vs[slc], model.gs),
    ):
        g = np.zeros(len(depths)) if gradients is None else gradients[slc].copy()
        setattr(stack, f"v{name}", velocities + g * (tops - depths))
        setattr(stack, f"v{name}_bottom", velocities + g * (bottoms - depths))
        setattr(stack, f"g{name}", g)


def _gradient_keys(stack: LayerStack, valid, phase: str) -> dict:
    """Velocity-gradient keys of a solver segment; none for a model without gradients.

    'v_bottom' and 'g' are the velocity at the bottom of each layer and the
    gradient of *phase*; 'vp_bottom' and 'vs_bottom' serve the interface
    coefficients.
    """
    if stack.gp is None:
        return {}
    p_wave = velocity_key(phase) == "Vp"
    return {
        "v_bottom": (stack.vp_bottom if p_wave else stack.vs_bottom)[valid],
        "g": (stack.gp if p_wave else stack.gs)[valid],
        "vp_bottom": stack.vp_bottom[valid],
        "vs_bottom": stack.vs_bottom[valid],
    }


def _layer_with_thickness(depths: np.ndarray, layer: int, step: int) -> int:
    """Return the first layer with a thickness from row *layer* on, going in steps of *step*.

    A repeated depth gives a layer without thickness, which no ray enters.
    The first and the last layer have no outer limit.
    """
    while 0 < layer < len(depths) - 1 and depths[layer + 1] - depths[layer] <= 1e-9:
        layer += step
    return layer


def _lone_leg_layer(depths: np.ndarray, z_src: float, z_rcv: float) -> int:
    """Return the layer of a ray that runs in one layer between two depths.

    An endpoint can lie on the interface at the end of the layer, or a
    rounding error beyond it, so the middle of the leg decides.  Between
    endpoints at one depth, the ray runs in the layer of the shallower one.
    """
    level = abs(z_rcv - z_src) <= 1e-9
    return _layer_index(min(z_src, z_rcv) if level else 0.5 * (z_src + z_rcv), depths)


def _segment_between(
    ma: ModelArrays,
    start_z: float,
    end_z: float,
    phase: str,
) -> dict | None:
    """Build one monotonic solver segment."""
    stack = build_layer_stack(ma, start_z, end_z)
    valid = stack.h > 1e-9
    if not np.any(valid):
        return None
    velocity = stack.v(velocity_key(phase))
    return {
        "h": stack.h[valid],
        "v": velocity[valid],
        "vp": stack.vp[valid],
        "vs": stack.vs[valid],
        "rho": stack.rho[valid] if stack.rho is not None else None,
        "qp": stack.qp[valid] if stack.qp is not None else None,
        "qs": stack.qs[valid] if stack.qs is not None else None,
        "phase": phase,
        "start_z": start_z,
        "end_z": end_z,
        **_gradient_keys(stack, valid, phase),
    }


# Backward-compatible alias
build_layer_stack_fast = build_layer_stack


def discretize_gradient_layer(
    z_top: float, 
    z_bot: float, 
    v_func: Callable[[float], float], 
    dz: float = 2.0,
) -> pd.DataFrame:
    """
    Discretize a gradient layer into thin constant-velocity layers.

    Each thin layer has the velocity at its middle depth.  The last one ends at
    *z_bot* and is thinner than *dz* if *dz* does not divide the thickness.
    The ``dVp_dz`` and ``dVs_dz`` columns of a velocity model describe a linear
    gradient exactly; thin layers approximate it, for example to compare with
    it.

    Parameters
    ----------
    z_top : float
        Top depth of the gradient layer.
    z_bot : float
        Bottom depth of the gradient layer.
    v_func : Callable[[float], float]
        Function that returns the velocity at a given depth.
    dz : float, optional
        Thickness of each discretized layer, by default 2.0.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ``Depth``, ``Vp``, ``Vs``, ``Rho``.
    """
    # A rounding error must not add a layer without thickness at z_bot.
    n_layers = int(np.ceil((z_bot - z_top) / dz - 1e-9))
    edges = np.append(z_top + dz * np.arange(n_layers), z_bot)
    depths = edges[:-1]
    v_vals = np.array([float(v_func(z)) for z in 0.5 * (depths + edges[1:])])

    df = pd.DataFrame({
        "Depth": depths,
        "Vp": v_vals,
        "Vs": v_vals / 1.732,
        "Rho": 2500.0
    })
    return df
