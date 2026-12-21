r"""
Interactive ray explorer: a self-contained HTML app for a line of receivers.

:func:`laytracer.plot.ray_explorer` is the public entry point.  This module
builds the data of the app from traced rays and holds its HTML, CSS and
JavaScript.  The app needs no external files: it works in the HTML
documentation, in Jupyter and as a saved HTML file.
"""

from __future__ import annotations

import html
import json
import uuid
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

# Largest number of waves that the app shows side by side.
MAX_WAVES = 4

# Vertical exaggerations that the automatic choice can take.
_EXAGGERATIONS = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 20.0)


class RayExplorer:
    r"""Interactive HTML app made by :func:`laytracer.plot.ray_explorer`.

    In Jupyter and in a Sphinx-Gallery example, the app shows when the
    object is the last expression of a cell or code block.  In a script,
    :meth:`save` writes it to an HTML file.

    Attributes
    ----------
    data : dict
        Model, geometry, ray paths and outputs that the app shows.
    """

    def __init__(self, data: dict):
        self.data = data

    def to_html(self) -> str:
        """Return the app as an HTML fragment with its style and script."""
        uid = "lt-rx-" + uuid.uuid4().hex[:12]
        payload = json.dumps(self.data, separators=(",", ":"), allow_nan=False)
        payload = payload.replace("</", "<\\/")
        return (
            f'<div class="lt-rx" id="{uid}">'
            f"<style>{_CSS}</style>"
            f'<script type="application/json" class="lt-rx-data">{payload}</script>'
            f"<script>{_JS.replace('__ID__', uid)}</script>"
            "</div>"
        )

    def _repr_html_(self) -> str:
        return self.to_html()

    def save(self, path, title: str = "LayTracer ray explorer") -> None:
        """Write the app to a standalone HTML file.

        Parameters
        ----------
        path : str or os.PathLike
            Output file.
        title : str, optional
            Title of the page.
        """
        page = (
            "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
            f"<title>{html.escape(title)}</title>\n<style>{_PAGE_CSS}</style>\n</head>\n"
            f"<body>\n<h1>{html.escape(title)}</h1>\n{self.to_html()}\n</body>\n</html>\n"
        )
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(page)


def build(
    vel_df: pd.DataFrame,
    source,
    receivers,
    results,
    vel_type: str = "Vp",
    unit: str | None = None,
    vertical_exaggeration: float | None = None,
    markers: Mapping[str, float] | None = None,
    presets: Sequence[float] | None = None,
    start: float | None = None,
    fan: int = 10,
) -> RayExplorer:
    """Collect the data of the app; see :func:`laytracer.plot.ray_explorer`."""
    src = np.asarray(source, dtype=float)
    if src.ndim == 2:
        if not np.allclose(src, src[0]):
            raise ValueError("ray_explorer needs one source; the given sources differ.")
        src = src[0]
    if src.shape != (3,):
        raise ValueError(f"source must have shape (3,), got {np.asarray(source).shape}.")
    rec = np.asarray(receivers, dtype=float)
    if rec.ndim == 1:
        rec = rec[np.newaxis, :]
    if rec.ndim != 2 or rec.shape[1] != 3:
        raise ValueError(f"receivers must have shape (N, 3), got {np.asarray(receivers).shape}.")
    n = len(rec)
    if vel_type not in ("Vp", "Vs"):
        raise ValueError(f"vel_type must be 'Vp' or 'Vs', got {vel_type!r}.")
    if vel_type not in vel_df.columns:
        raise ValueError(f"vel_df has no {vel_type!r} column.")
    if unit not in (None, "m", "km"):
        raise ValueError(f"unit must be 'm', 'km' or None, got {unit!r}.")

    waves = _waves(results)
    dips = []
    for label, result in waves:
        if len(result.travel_times) != n:
            raise ValueError(
                f"{label!r} has {len(result.travel_times)} rays, but there are {n} receivers."
            )
        if result.rays is None:
            raise ValueError(f"{label!r} was traced without ray paths: request 'rays'.")
        dip = getattr(result, "dip", None)
        dips.append(None if dip is None or dip.angle == 0.0 else dip)
    dip = dips[0]
    if any(other != dip for other in dips[1:]):
        raise ValueError("ray_explorer needs all waves traced with the same dip.")

    # Signed horizontal coordinate along the receiver line.
    horizontal = rec[:, :2] - src[:2]
    distance = np.hypot(horizontal[:, 0], horizontal[:, 1])
    farthest = int(np.argmax(distance))
    down = None
    if dip is not None:
        # A ray in dipping layers stays in the plane of its endpoints and the normal
        # of the layers, which is the drawn section only along the dip direction.
        azimuth = np.radians(dip.azimuth)
        down = np.array([np.cos(azimuth), np.sin(azimuth)])
        across = horizontal @ np.array([-down[1], down[0]])
        if np.any(np.abs(across) > 1e-6 * max(float(distance[farthest]), 1.0)):
            raise ValueError(
                "With dipping layers, ray_explorer needs the receivers in the vertical "
                "plane through the source along the dip direction."
            )
    if distance[farthest] > 0.0:
        direction = horizontal[farthest] / distance[farthest]
    else:
        direction = np.array([1.0, 0.0]) if down is None else down
    sign = np.where(horizontal @ direction < 0.0, -1.0, 1.0)
    offset = sign * distance
    order = np.lexsort((rec[:, 2], offset))

    line = None if dip is None else direction
    paths = [[_project(result.rays[k], src, sign[k], line) for k in order]
             for _, result in waves]

    xs = [offset, [0.0]]
    zs = [rec[:, 2], [src[2], 0.0]]
    for wave_paths in paths:
        for path in wave_paths:
            if path is not None:
                xs.append(path[:, 0])
                zs.append(path[:, 1])
    x_lo, x_hi = float(np.min(np.concatenate(xs))), float(np.max(np.concatenate(xs)))
    z_lo, z_hi = float(np.min(np.concatenate(zs))), float(np.max(np.concatenate(zs)))
    depth_span = max(z_hi - z_lo, 1e-6 * max(abs(z_hi), 1.0))
    width = x_hi - x_lo
    pad = 0.03 * width if width > 0.0 else 0.5 * depth_span
    x0, x1 = x_lo - pad, x_hi + pad
    z0, z1 = z_lo - 0.04 * depth_span, z_hi + 0.08 * depth_span

    interfaces = np.asarray(vel_df["Depth"], dtype=float)
    # Dipping interfaces lie at Depth + slope * offset + shift in the section.
    tilt = None
    window = (z0, z1)
    if dip is not None:
        tilt = (np.tan(np.radians(dip.angle)) * float(direction @ down),
                float(dip.vertical_depth(0.0, src[0], src[1])))
        edges = (tilt[1] + tilt[0] * x0, tilt[1] + tilt[0] * x1)
        window = (z0 - max(edges), z1 - min(edges))

    if unit is None:
        unit = "km" if x1 - x0 >= 20000.0 else "m"
    if vertical_exaggeration is None:
        ratio = (z1 - z0) / (x1 - x0)
        target = 0.35 / ratio if ratio > 0.0 else 1.0
        vertical_exaggeration = max(e for e in _EXAGGERATIONS if e <= max(target, 1.0))
    if not vertical_exaggeration > 0.0:
        raise ValueError("vertical_exaggeration must be positive.")
    # Paths are thinned on the screen, where depths are stretched by the exaggeration
    stretch = float(vertical_exaggeration)
    tolerance = 5e-4 * max(x1 - x0, stretch * (z1 - z0))
    quantum = 10.0 ** np.floor(np.log10(0.2 * tolerance / stretch))

    sorted_offsets = offset[order]
    preset_offsets = [] if presets is None else [float(v) for v in np.ravel(presets)]
    if start is not None:
        first = _nearest(sorted_offsets, start)
    else:
        first = _nearest(sorted_offsets, preset_offsets[0]) if preset_offsets else n // 2
    data = {
        "unit": unit,
        "ve": float(vertical_exaggeration),
        "view": [_r(x0), _r(x1), _r(z0), _r(z1)],
        "vel": vel_type,
        "layers": _layers(vel_df, vel_type, window[1]),
        "source": [0.0, _r(src[2])],
        "receivers": [[_r(sorted_offsets[i]), _r(rec[order[i], 2])] for i in range(n)],
        "markers": [[str(label), _r(value)] for label, value in (markers or {}).items()],
        "presets": [_nearest(sorted_offsets, value) for value in preset_offsets],
        "start": first,
        "fan": _fan(paths[0], fan),
        "waves": [],
    }
    lo, hi = _velocity_range(data["layers"], *window, open_top=tilt is not None)
    data["vrange"] = [_r(lo), _r(hi)]
    if tilt is not None:
        data["tilt"] = [_r(tilt[0]), _r(tilt[1])]

    for (label, result), wave_paths in zip(waves, paths):
        wave = {"label": str(label), "paths": [], "turn": [], "fields": {}}
        for path in wave_paths:
            if path is None:
                wave["paths"].append(None)
                wave["turn"].append(None)
                continue
            wave["turn"].append(_turning_point(path, interfaces, tolerance / stretch, tilt))
            wave["paths"].append(_quantize(_thin(path, tolerance, stretch).ravel(), quantum))
        wave["fields"] = _fields(result, order)
        data["waves"].append(wave)
    return RayExplorer(data)


def _waves(results) -> list:
    if isinstance(results, Mapping):
        waves = list(results.items())
    else:
        waves = [("Ray", results)]
    if not waves:
        raise ValueError("results is empty.")
    if len(waves) > MAX_WAVES:
        raise ValueError(f"ray_explorer shows at most {MAX_WAVES} waves, got {len(waves)}.")
    return waves


def _project(ray, src: np.ndarray, sign: float, line=None) -> np.ndarray | None:
    """Ray path as signed horizontal distance from the source and depth.

    Without *line*, the path is unfolded about the vertical through the source
    and takes the sign of its receiver.  *line* is the horizontal unit vector of
    a vertical section that holds the whole path; the distance is then the
    projection on it, which is negative where the path passes behind the source.
    """
    if ray is None:
        return None
    ray = np.asarray(ray, dtype=float)
    if ray.ndim != 2 or len(ray) == 0 or not np.all(np.isfinite(ray)):
        return None
    if line is None:
        r = sign * np.hypot(ray[:, 0] - src[0], ray[:, 1] - src[1])
    else:
        r = (ray[:, :2] - src[:2]) @ line
    return np.column_stack([r, ray[:, 2]])


def _thin(path: np.ndarray, tolerance: float, stretch: float = 1.0) -> np.ndarray:
    """Ramer-Douglas-Peucker simplification that keeps every corner.

    The depths are multiplied by stretch before the deviations are measured.
    """
    if len(path) <= 2:
        return path
    screen = path * np.array([1.0, stretch])
    keep = np.zeros(len(path), dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(path) - 1)]
    while stack:
        first, last = stack.pop()
        if last - first < 2:
            continue
        a, b = screen[first], screen[last]
        chord = b - a
        length = np.hypot(chord[0], chord[1])
        segment = screen[first + 1:last] - a
        if length > 0.0:
            deviation = np.abs(segment[:, 0] * chord[1] - segment[:, 1] * chord[0]) / length
        else:
            deviation = np.hypot(segment[:, 0], segment[:, 1])
        worst = int(np.argmax(deviation))
        if deviation[worst] > tolerance:
            middle = first + 1 + worst
            keep[middle] = True
            stack.append((first, middle))
            stack.append((middle, last))
    return path[keep]


def _turning_point(path: np.ndarray, interfaces: np.ndarray, tolerance: float, tilt=None):
    """Deepest or shallowest point of a path when it lies inside a layer, else None.

    With the *tilt* of dipping layers, the depths are taken from the plane of the
    layers through the origin of the dip, so that the point is where the ray runs
    parallel to the layers.
    """
    depths = path[:, 1] if tilt is None else path[:, 1] - (tilt[0] * path[:, 0] + tilt[1])
    for index in (int(np.argmax(depths)), int(np.argmin(depths))):
        if index == 0 or index == len(path) - 1:
            continue
        if np.any(np.abs(interfaces - depths[index]) <= tolerance):
            continue
        return [_r(path[index, 0]), _r(path[index, 1])]
    return None


def _layers(vel_df: pd.DataFrame, vel_type: str, z_bottom: float) -> list:
    frame = vel_df.sort_values("Depth")
    tops = frame["Depth"].to_numpy(dtype=float)
    velocities = frame[vel_type].to_numpy(dtype=float)
    column = f"d{vel_type}_dz"
    gradients = (
        frame[column].to_numpy(dtype=float) if column in frame.columns else np.zeros_like(tops)
    )
    layers = []
    for k, top in enumerate(tops):
        if top >= z_bottom:
            break
        bottom = tops[k + 1] if k + 1 < len(tops) else None
        layers.append([_r(top), None if bottom is None else _r(bottom),
                       _r(velocities[k]), _r(gradients[k])])
    return layers


def _velocity_range(layers: list, z0: float, z1: float,
                    open_top: bool = False) -> tuple[float, float]:
    """Smallest and largest velocity between z0 and z1; with *open_top*, the
    first layer continues upward with its gradient, as it does in dipping layers."""
    values = []
    for k, (top, bottom, velocity, gradient) in enumerate(layers):
        upper = z0 if open_top and k == 0 else max(top, z0)
        lower = z1 if bottom is None else min(bottom, z1)
        if lower < upper:
            continue
        values += [velocity + gradient * (upper - top), velocity + gradient * (lower - top)]
    if not values:
        return 0.0, 1.0
    return min(values), max(values)


def _fan(paths: list, count: int) -> list:
    """Indices of evenly spaced receivers whose rays form the faint background."""
    usable = [i for i, path in enumerate(paths) if path is not None]
    if count <= 0 or not usable:
        return []
    picks = np.unique(np.round(np.linspace(0, len(usable) - 1, min(count, len(usable)))))
    return [usable[int(i)] for i in picks]


def _fields(result, order: np.ndarray) -> dict:
    fields = {"T": [_r(result.travel_times[k]) for k in order]}
    if result.ray_parameters is not None:
        fields["p"] = [_r(result.ray_parameters[k]) for k in order]
    for key, name in (("xp", "doffset_dray_parameter"), ("L", "spreading"), ("tstar", "tstar")):
        values = getattr(result, name, None)
        if values is not None:
            fields[key] = [_r(values[k]) for k in order]
    for key, name in (("dirs", "endpoint_directions"), ("cos", "endpoint_cosines")):
        values = getattr(result, name, None)
        if values is not None:
            fields[key] = [
                None if not np.all(np.isfinite(values[k])) else [_r(v) for v in values[k]]
                for k in order
            ]
    if getattr(result, "turning_layers", None) is not None:
        fields["layer"] = [int(result.turning_layers[k]) for k in order]
    if getattr(result, "kmah_indices", None) is not None:
        fields["kmah"] = [int(result.kmah_indices[k]) for k in order]
    if result.diagnostics is not None:
        diagnostics = [result.diagnostics[k] for k in order]
        # A turning ray has q = inf: its largest velocity is 1/p itself.
        q = [None if d is None else "inf" if d.final_q == np.inf else _r(d.final_q)
             for d in diagnostics]
        if any(value is not None for value in q):
            fields["q"] = q
        edge = [None if d is None else "inf" if d.branch_edge_distance == np.inf
                else _r(d.branch_edge_distance) for d in diagnostics]
        if any(value not in (None, "inf") for value in edge):
            fields["edge"] = edge
        fields["method"] = [None if d is None else d.method for d in diagnostics]
        fields["reason"] = [None if d is None else d.failure_reason for d in diagnostics]
    return fields


def _quantize(values: np.ndarray, quantum: float) -> list:
    """Values rounded to a multiple of quantum, a power of ten, as short JSON numbers."""
    decimals = -int(round(np.log10(quantum)))
    rounded = np.round(values, decimals)
    if decimals <= 0:
        return [int(v) for v in rounded]
    return [float(v) for v in rounded]


def _nearest(offsets: np.ndarray, value) -> int:
    return int(np.argmin(np.abs(offsets - float(value))))


def _r(value):
    """Float rounded to 7 significant digits, or None when not finite."""
    if value is None:
        return None
    value = float(value)
    if not np.isfinite(value):
        return None
    return float(f"{value:.7g}")


_PAGE_CSS = (
    ":root{color-scheme:light dark}"
    "body{margin:24px auto;max-width:1100px;padding:0 16px;"
    "font-family:system-ui,-apple-system,'Segoe UI',Roboto,sans-serif;"
    "background:#ffffff;color:#1b1b1b}"
    "h1{font-size:22px;font-weight:600}"
    "@media (prefers-color-scheme:dark){body{background:#14181e;color:#e6e6e6}}"
)

_CSS = r"""
.lt-rx{--lt-bg:var(--pst-color-background,var(--jp-layout-color0,var(--vscode-editor-background,#ffffff)));
--lt-ink:var(--pst-color-text-base,var(--jp-ui-font-color1,var(--vscode-editor-foreground,#1b1b1b)));
--lt-ink2:var(--pst-color-text-muted,var(--jp-ui-font-color2,#62666b));
--lt-grid:rgba(128,128,128,.22);--lt-axis:rgba(128,128,128,.55);--lt-soft:rgba(128,128,128,.14);
--lt-v0:#f8f4eb;--lt-v1:#d6c29a;
--lt-w0:#1f6fd1;--lt-w1:#d9581a;--lt-w2:#00916d;--lt-w3:#7d43c9;
color:var(--lt-ink);font-family:inherit;margin:12px 0 20px;max-width:100%}
html[data-theme="dark"] .lt-rx{--lt-bg:var(--pst-color-background,#14181e);
--lt-ink:var(--pst-color-text-base,#e6e6e6);--lt-ink2:var(--pst-color-text-muted,#a5aab0);--lt-v0:#25221c;--lt-v1:#584a31;--lt-w0:#5aa2f0;--lt-w1:#f08445;--lt-w2:#2cc79f;--lt-w3:#b48af2}
body[data-jp-theme-light="false"] .lt-rx{--lt-bg:var(--jp-layout-color0,#111111);
--lt-ink:var(--jp-ui-font-color1,#e6e6e6);--lt-ink2:var(--jp-ui-font-color2,#a5aab0);--lt-v0:#25221c;--lt-v1:#584a31;--lt-w0:#5aa2f0;--lt-w1:#f08445;--lt-w2:#2cc79f;--lt-w3:#b48af2}
body.vscode-dark .lt-rx{--lt-bg:var(--vscode-editor-background,#1e1e1e);
--lt-ink:var(--vscode-editor-foreground,#d4d4d4);--lt-ink2:#a5aab0;--lt-v0:#25221c;--lt-v1:#584a31;--lt-w0:#5aa2f0;--lt-w1:#f08445;--lt-w2:#2cc79f;--lt-w3:#b48af2}
@media (prefers-color-scheme:dark){
html:not([data-theme]) body:not([data-jp-theme-light]):not(.vscode-light):not(.vscode-dark) .lt-rx{
--lt-bg:#14181e;--lt-ink:#e6e6e6;--lt-ink2:#a5aab0;--lt-v0:#25221c;--lt-v1:#584a31;--lt-w0:#5aa2f0;--lt-w1:#f08445;--lt-w2:#2cc79f;--lt-w3:#b48af2}}
.lt-rx svg{display:block;width:100%;height:auto;overflow:visible}
.lt-rx svg text{font-family:inherit}
.lt-rx .lt-rx-tk{font-size:12px;fill:var(--lt-ink2)}
.lt-rx .lt-rx-lb{font-size:12px;fill:var(--lt-ink);paint-order:stroke;stroke:var(--lt-bg);stroke-width:3px;stroke-linejoin:round}
.lt-rx .lt-rx-ctl{display:flex;flex-wrap:wrap;gap:6px 8px;align-items:center;margin:10px 0 6px}
.lt-rx .lt-rx-ctl label{flex:1 1 100%;font-weight:600;font-size:14px;margin:0}
.lt-rx .lt-rx-ctl input[type=range]{flex:1 1 100%;width:100%;height:30px;margin:0;accent-color:var(--lt-w1)}
.lt-rx .lt-rx-ctl button{font:inherit;font-size:14px;line-height:1;min-height:36px;padding:0 12px;border:1px solid var(--lt-axis);border-radius:6px;background:transparent;color:var(--lt-ink);cursor:pointer}
.lt-rx .lt-rx-ctl button:hover{background:var(--lt-soft)}
.lt-rx .lt-rx-ctl button.lt-rx-play{background:var(--lt-ink);color:var(--lt-bg);border-color:var(--lt-ink);min-width:72px}
.lt-rx .lt-rx-ctl button:focus-visible,.lt-rx input:focus-visible{outline:2px solid var(--lt-w0);outline-offset:2px}
.lt-rx .lt-rx-scroll{overflow-x:auto}
.lt-rx table.lt-rx-t{table-layout:auto !important;border-collapse:collapse !important;border:0 !important;width:100%;margin:4px 0 0 !important;font-size:14px;font-variant-numeric:tabular-nums;background:transparent !important}
.lt-rx table.lt-rx-t tr{background:transparent !important}
.lt-rx table.lt-rx-t th,.lt-rx table.lt-rx-t td{padding:5px 8px !important;border:0 !important;border-bottom:1px solid var(--lt-grid) !important;text-align:right !important;background:transparent !important;color:inherit;white-space:nowrap;font-weight:400}
.lt-rx table.lt-rx-t th{font-weight:600}
.lt-rx table.lt-rx-t th:first-child,.lt-rx table.lt-rx-t td:first-child{text-align:left !important;color:var(--lt-ink2)}
.lt-rx table.lt-rx-t td:first-child{font-family:var(--pst-font-family-monospace,ui-monospace,SFMono-Regular,Consolas,monospace);font-size:13px}
.lt-rx .lt-rx-key{display:inline-block;width:16px;height:3px;border-radius:2px;vertical-align:middle;margin-right:6px}
.lt-rx .lt-rx-first{font-size:11px;font-weight:600;margin-left:6px;padding:1px 5px;border-radius:4px;background:var(--lt-soft)}
.lt-rx .lt-rx-st{font-size:14px;color:var(--lt-ink2);margin:6px 0 0;min-height:1.4em}
"""

_JS = r"""
(function(){
"use strict";
var root=document.getElementById("__ID__");
if(!root||root.getAttribute("data-lt-ready"))return;
root.setAttribute("data-lt-ready","1");
var D=JSON.parse(root.querySelector("script.lt-rx-data").textContent);
var NS="http://www.w3.org/2000/svg",MINUS="\u2212",TIMES="\u00d7",NDASH="\u2013";
var SUP={"-":"\u207b","0":"\u2070","1":"\u00b9","2":"\u00b2","3":"\u00b3","4":"\u2074","5":"\u2075","6":"\u2076","7":"\u2077","8":"\u2078","9":"\u2079"};
var N=D.receivers.length,W=D.waves,KM=D.unit==="km",SC=KM?1000:1,UN=KM?"km":"m";
var VIEW=D.view,cur=Math.min(Math.max(D.start||0,0),N-1),lastW=0,T=D.tilt||null;
function zi(d,x){return d+T[0]*x+T[1];}
function sup(s){s=String(s);var o="";for(var i=0;i<s.length;i++){o+=SUP[s.charAt(i)]||s.charAt(i);}return o;}
function neg(s){s=String(s);return s.charAt(0)==="-"?MINUS+s.slice(1):s;}
function fin(v){return v!==null&&v!==undefined&&isFinite(v);}
function grp(v,d){return neg(Number(v).toLocaleString("en-US",{minimumFractionDigits:d,maximumFractionDigits:d}));}
function sci(v,d){if(!fin(v))return "NaN";if(v===0)return "0";var a=Math.abs(v);
 if(a>=0.1&&a<10000)return neg(v.toPrecision(d+1));
 var e=Math.floor(Math.log10(a)),m=v/Math.pow(10,e);
 if(Math.abs(Number(m.toFixed(d)))>=10){e+=1;m=v/Math.pow(10,e);}
 return neg(m.toFixed(d))+" "+TIMES+" 10"+sup(e);}
function fix(v,d){return fin(v)?neg(Number(v).toFixed(d)):"NaN";}
function dsign(x){return x>0?"+1":(x<0?MINUS+"1":"0");}
function dist(v){var x=v/SC,d=KM?(Math.abs(x)<10?2:1):0;return grp(x,d)+" "+UN;}
function vel(v){return KM?grp(v/1000,2):grp(v,0);}
function el(tag,attrs,parent){var e=document.createElementNS(NS,tag);for(var k in attrs){e.setAttribute(k,attrs[k]);}if(parent){parent.appendChild(e);}return e;}
function txt(parent,x,y,s,cls,anchor){var t=el("text",{x:x,y:y,"class":cls,"text-anchor":anchor||"start"},parent);t.textContent=s;return t;}
function step(span,n){var raw=span/n,p=Math.pow(10,Math.floor(Math.log10(raw))),f=raw/p;return (f<1.5?1:(f<3?2:(f<7?5:10)))*p;}
function ticks(a,b,n){var s=step(b-a,n),out=[];for(var v=Math.ceil(a/s)*s;v<=b+1e-9*s;v+=s){out.push(Math.abs(v)<1e-9*s?0:v);}return out;}
function vcol(v){var lo=D.vrange[0],hi=D.vrange[1],f=hi>lo?(v-lo)/(hi-lo):0.5;f=Math.max(0,Math.min(1,f));
 return "color-mix(in oklab, var(--lt-v1) "+Math.round(100*f)+"%, var(--lt-v0))";}
function wcol(k){return "var(--lt-w"+k+")";}

var box=document.createElement("div");root.appendChild(box);
var svg=el("svg",{role:"img"},box);
var ctl=document.createElement("div");ctl.className="lt-rx-ctl";box.appendChild(ctl);
var lab=document.createElement("label");ctl.appendChild(lab);
var rng=document.createElement("input");rng.type="range";rng.min="0";rng.max=String(Math.max(N-1,0));rng.step="1";
rng.id=root.id+"-r";lab.htmlFor=rng.id;ctl.appendChild(rng);
var play=document.createElement("button");play.type="button";play.className="lt-rx-play";play.textContent="Play";ctl.appendChild(play);
if(N<2){play.disabled=true;}
(D.presets||[]).forEach(function(i){var b=document.createElement("button");b.type="button";b.textContent=dist(D.receivers[i][0]);
 b.addEventListener("click",function(){stop();set(i);});ctl.appendChild(b);});
var tw=document.createElement("div");tw.className="lt-rx-scroll";box.appendChild(tw);
var tbl=document.createElement("table");tbl.className="lt-rx-t";tw.appendChild(tbl);
var st=document.createElement("p");st.className="lt-rx-st";st.setAttribute("aria-live","polite");box.appendChild(st);
var depthsVary=D.receivers.some(function(r){return Math.abs(r[1]-D.receivers[0][1])>1e-9;});

var ROWS=[
 ["T","travel_times (s)",function(v){return fix(v,4);}],
 ["p","ray_parameters (s/m)",function(v){return sci(v,4);}],
 ["q","diagnostics.final_q",function(v){return v==="inf"?"\u221e":sci(v,4);}],
 ["dirs","endpoint_directions",function(v){return v?dsign(v[0])+", "+dsign(v[1]):"NaN";}],
 ["layer","turning_layers",function(v){return fin(v)?(v<0?MINUS+"1":String(v)):"NaN";}],
 ["kmah","kmah_indices",function(v){return fin(v)?String(v):"NaN";}],
 ["cos","endpoint_cosines",function(v){return v?fix(v[0],4)+", "+fix(v[1],4):"NaN";}],
 ["xp","doffset_dray_parameter (m\u00b2/s)",function(v){return sci(v,4);}],
 ["L","spreading",function(v){return sci(v,4);}],
 ["tstar","tstar (s)",function(v){return sci(v,4);}],
 ["edge","diagnostics.branch_edge_distance (m)",function(v){return v==="inf"?"\u221e":fix(v,1);}],
 ["method","diagnostics.method",function(v){return v||"";}]
];

function earliest(i){var best=-1,bt=Infinity;
 W.forEach(function(w,k){var t=w.fields.T[i];if(fin(t)&&t<bt){bt=t;best=k;}});return best;}

function draw(){
 var Wd=Math.max(300,box.clientWidth||root.clientWidth||700);lastW=box.clientWidth||0;
 var ml=58,mr=12,mt=30,mb=42,pw=Wd-ml-mr;
 var x0=VIEW[0],x1=VIEW[1],z0=VIEW[2],z1=VIEW[3];
 var sx=pw/(x1-x0),ve=D.ve,ph=(z1-z0)*sx*ve,cap=0.85*pw;
 if(ph>cap){ve=ve*cap/ph;ph=cap;}
 var sz=sx*ve,H=Math.round(mt+ph+mb);
 function px(x){return ml+(x-x0)*sx;}
 function pz(z){return mt+(z-z0)*sz;}
 svg.setAttribute("viewBox","0 0 "+Wd+" "+H);svg.setAttribute("height",H);
 while(svg.firstChild){svg.removeChild(svg.firstChild);}
 var defs=el("defs",{},svg),clip=root.id+"-c";
 var cp=el("clipPath",{id:clip},defs);el("rect",{x:ml,y:mt,width:pw,height:ph},cp);
 var g=el("g",{"clip-path":"url(#"+clip+")"},svg);
 if(T){var W0=z0-Math.max(zi(0,x0),zi(0,x1)),W1=z1-Math.min(zi(0,x0),zi(0,x1));
  D.layers.forEach(function(L,k){
  var t=L[0],last=L[1]===null,ct=k?t:Math.min(t,W0),cb=last?Math.max(t,W1):L[1];
  var va=L[2]+L[3]*(ct-t),vb=L[2]+L[3]*(cb-t),fill;
  var tl=k?zi(t,x0):z0,tr=k?zi(t,x1):z0,bl=last?z1:zi(L[1],x0),br=last?z1:zi(L[1],x1);
  if(Math.abs(vb-va)>1e-9*Math.abs(va)){
   var X=px(x0),Y=pz(zi(ct,x0)),dy=pz(zi(ct,x1))-Y,len=Math.sqrt(pw*pw+dy*dy);
   var ux=pw/len,uy=dy/len,d=(cb-ct)*sz*ux,gid=root.id+"-g"+k;
   var lg=el("linearGradient",{id:gid,gradientUnits:"userSpaceOnUse",
    x1:X,y1:Y,x2:X-uy*d,y2:Y+ux*d},defs);
   el("stop",{offset:0,style:"stop-color:"+vcol(va)},lg);
   el("stop",{offset:1,style:"stop-color:"+vcol(vb)},lg);fill="url(#"+gid+")";}
  else{fill=vcol(va);}
  var q=[[x0,tl],[x1,tr],[x1,br],[x0,bl]].map(function(c){
   return px(c[0]).toFixed(1)+","+pz(c[1]).toFixed(1);});
  var p=el("polygon",{points:q.join(" ")},g);p.style.fill=fill;
  if(k){el("line",{x1:px(x0),x2:px(x1),y1:pz(tl),y2:pz(tr),
   style:"stroke:var(--lt-axis);stroke-width:1"},g);}
 });}
 else{D.layers.forEach(function(L,k){
  var top=L[0],bot=L[1]===null?z1:L[1];var a=Math.max(top,z0),b=Math.min(bot,z1);if(b<=a){return;}
  var va=L[2]+L[3]*(a-top),vb=L[2]+L[3]*(b-top),fill;
  if(Math.abs(vb-va)>1e-9*Math.abs(va)){var gid=root.id+"-g"+k;var lg=el("linearGradient",{id:gid,x1:0,y1:0,x2:0,y2:1},defs);
   el("stop",{offset:0,style:"stop-color:"+vcol(va)},lg);el("stop",{offset:1,style:"stop-color:"+vcol(vb)},lg);fill="url(#"+gid+")";}
  else{fill=vcol(va);}
  var r=el("rect",{x:ml,y:pz(a),width:pw,height:Math.max(0,pz(b)-pz(a))},g);r.style.fill=fill;
  if(top>z0&&top<z1){el("line",{x1:ml,x2:ml+pw,y1:pz(top),y2:pz(top),style:"stroke:var(--lt-axis);stroke-width:1"},g);}
 });}
 if(0>z0&&0<z1){el("line",{x1:ml,x2:ml+pw,y1:pz(0),y2:pz(0),style:"stroke:var(--lt-axis);stroke-width:1"},g);}
 (D.fan||[]).forEach(function(i){var P=W[0].paths[i];if(!P){return;}
  el("polyline",{points:pts(P),style:"fill:none;stroke:var(--lt-ink2);stroke-width:1;opacity:.35"},g);});
 (D.markers||[]).forEach(function(m){if(m[1]<x0||m[1]>x1){return;}
  el("line",{x1:px(m[1]),x2:px(m[1]),y1:mt,y2:mt+ph,style:"stroke:var(--lt-ink2);stroke-width:1.5;stroke-dasharray:6 4"},g);});
 var first=W.length>1?earliest(cur):-1;
 W.forEach(function(w,k){var P=w.paths[cur];if(!P){return;}
  el("polyline",{points:pts(P),style:"fill:none;stroke:"+wcol(k)+";stroke-width:"+(k===first?3.5:2.5)+";stroke-linejoin:round;stroke-linecap:round"},g);
  var tp=w.turn[cur];if(tp){el("circle",{cx:px(tp[0]),cy:pz(tp[1]),r:4.5,style:"fill:"+wcol(k)+";stroke:var(--lt-bg);stroke-width:2"},g);}});
 D.layers.forEach(function(L,k){var best=null;
  (T?[x1,x0]:[x1]).forEach(function(xe){
   var top=T?zi(L[0],xe):L[0],bot=L[1]===null?z1:(T?zi(L[1],xe):L[1]);
   var a=Math.max(T&&!k?z0:top,z0),b=Math.min(bot,z1),h=pz(b)-pz(a);
   if(!best||h>best[3]+0.5){best=[xe,a,b,h,top];}});
  if(best[3]<15){return;}var a=best[1],b=best[2],top=best[4],right=best[0]===x1;
  var va=L[2]+L[3]*(a-top),vb=L[2]+L[3]*(b-top);
  var s=Math.abs(vb-va)>1e-9*Math.abs(va)?vel(va)+NDASH+vel(vb):vel(va);
  txt(svg,right?ml+pw-6:ml+6,(pz(a)+pz(b))/2+4,s+" "+UN+"/s","lt-rx-lb",right?"end":"start");});
 (D.markers||[]).forEach(function(m){if(m[1]<x0||m[1]>x1){return;}txt(svg,px(m[1]),mt-8,m[0],"lt-rx-lb","middle");});
 el("rect",{x:ml,y:mt,width:pw,height:ph,style:"fill:none;stroke:var(--lt-axis);stroke-width:1"},svg);
 ticks(z0,z1,5).forEach(function(z){txt(svg,ml-6,pz(z)+4,grp(z/SC,KM&&step(z1-z0,5)<SC?1:0),"lt-rx-tk","end");});
 ticks(x0,x1,Math.max(3,Math.round(pw/110))).forEach(function(x){txt(svg,px(x),mt+ph+16,grp(x/SC,KM&&step(x1-x0,6)<SC?1:0),"lt-rx-tk","middle");});
 txt(svg,ml+pw/2,H-4,"Offset ("+UN+")","lt-rx-tk","middle");
 var yl=txt(svg,14,mt+ph/2,"Depth ("+UN+")","lt-rx-tk","middle");yl.setAttribute("transform","rotate(-90 14 "+(mt+ph/2)+")");
 if(Math.abs(ve-1)>0.01){txt(svg,ml+pw,H-4,"Vertical scale "+TIMES+(Math.round(ve*10)/10),"lt-rx-tk","end");}
 D.receivers.forEach(function(r){el("circle",{cx:px(r[0]),cy:pz(r[1]),r:1.4,style:"fill:var(--lt-ink2)"},svg);});
 var R=D.receivers[cur],rx=px(R[0]),rz=pz(R[1]);
 el("polygon",{points:(rx-7)+","+(rz-13)+" "+(rx+7)+","+(rz-13)+" "+rx+","+(rz-1),style:"fill:var(--lt-ink)"},svg);
 var sxp=px(D.source[0]),szp=pz(D.source[1]),star=[];
 for(var i=0;i<10;i++){var rr=i%2?4.5:11,an=Math.PI*i/5-Math.PI/2;star.push((sxp+rr*Math.cos(an)).toFixed(1)+","+(szp+rr*Math.sin(an)).toFixed(1));}
 el("polygon",{points:star.join(" "),style:"fill:var(--lt-ink);stroke:var(--lt-bg);stroke-width:1.5"},svg);
 svg.setAttribute("aria-label","Ray paths to the receiver at offset "+dist(R[0]));
 function pts(P){var o=[];for(var j=0;j<P.length;j+=2){o.push(px(P[j]).toFixed(1)+","+pz(P[j+1]).toFixed(1));}return o.join(" ");}
}

function table(){
 var first=W.length>1?earliest(cur):-1;
 while(tbl.firstChild){tbl.removeChild(tbl.firstChild);}
 var head=tbl.createTHead().insertRow(),th=document.createElement("th");head.appendChild(th);
 W.forEach(function(w,k){var c=document.createElement("th"),key=document.createElement("span");key.className="lt-rx-key";key.style.background=wcol(k);
  c.appendChild(key);c.appendChild(document.createTextNode(w.label));
  if(k===first){var b=document.createElement("span");b.className="lt-rx-first";b.textContent="first";c.appendChild(b);}head.appendChild(c);});
 var body=tbl.createTBody();
 ROWS.forEach(function(row){if(!W.some(function(w){return row[0] in w.fields;})){return;}
  var tr=body.insertRow(),c0=tr.insertCell();c0.textContent=row[1];
  W.forEach(function(w){var c=tr.insertCell(),vals=w.fields[row[0]];c.textContent=vals?row[2](vals[cur]):"";});});
 var notes=[];W.forEach(function(w){if(w.paths[cur]===null){var r=w.fields.reason?w.fields.reason[cur]:null;notes.push((W.length>1?w.label+": ":"")+(r||"no ray to this receiver."));}});
 st.textContent=notes.join(" ");
 var R=D.receivers[cur];lab.textContent="Receiver offset "+dist(R[0])+(depthsVary?", depth "+dist(R[1]):"");
}

function set(i){cur=Math.max(0,Math.min(N-1,i));rng.value=String(cur);draw();table();}
var playing=false,raf=0,t0=0,i0=0,dur=Math.min(12000,Math.max(4000,N*70));
function stop(){playing=false;cancelAnimationFrame(raf);play.textContent="Play";}
function frame(t){if(!playing){return;}if(!t0){t0=t;}
 var k=Math.min(N-1,Math.floor(i0+(t-t0)*(N-1)/dur));if(k!==cur){set(k);}
 if(k>=N-1){stop();return;}raf=requestAnimationFrame(frame);}
play.addEventListener("click",function(){if(playing){stop();return;}
 playing=true;t0=0;i0=cur>=N-1?0:cur;if(i0===0){set(0);}play.textContent="Pause";raf=requestAnimationFrame(frame);});
rng.addEventListener("input",function(){stop();set(Number(rng.value));});
var rz=0;if(window.ResizeObserver){new ResizeObserver(function(){cancelAnimationFrame(rz);rz=requestAnimationFrame(function(){if((box.clientWidth||0)!==lastW){draw();}});}).observe(box);}
set(cur);
})();
"""
