"""Turning rays of the direct wave in layers with velocity gradients (#29)."""

import math
from decimal import Decimal, getcontext

import numpy as np
import pandas as pd
import pytest

import laytracer
from laytracer.amplitude import psv_rt_coefficients
from laytracer.model import ModelArrays
from laytracer.turning import direct_branches, direct_turning_rays

ALL_OUTPUTS = [
    "travel_times", "rays", "ray_parameters", "tstar", "spreading", "trans_product",
    "complex_coefficient_product", "diagnostics", "doffset_dray_parameter",
    "endpoint_cosines", "wavefront_curvatures", "endpoint_directions", "turning_layers",
]


def _model(depths, vp, gradients, q=100.0):
    vp = np.asarray(vp, dtype=float)
    gradients = np.asarray(gradients, dtype=float)
    return pd.DataFrame({
        "Depth": np.asarray(depths, dtype=float), "Vp": vp, "Vs": vp / 1.732,
        "Rho": 2500.0, "Qp": q, "Qs": q / 2.0,
        "dVp_dz": gradients, "dVs_dz": gradients / 1.732,
    })


def _trace(source, receivers, model, **kw):
    kw.setdefault("verbose", False)
    kw.setdefault("n_jobs", 1)
    kw.setdefault("tol", 1e-11)
    kw.setdefault("requested", ALL_OUTPUTS)
    return laytracer.trace_rays(
        np.asarray(source, dtype=float), np.atleast_2d(np.asarray(receivers, dtype=float)),
        model, **kw,
    )


# The models of Tables 1 and 3 of #29: Figure 9 of Fang and Chen (2019), and a
# transition zone whose branch runs backward.
FANG_CHEN = _model([0, 100, 200, 300, 400, 500], [1800, 2400, 2600, 2700, 2850, 2000],
                   [4.0, 0.0, 1.0, 0.0, 1.5, 0.0])
TRANSITION = _model([0, 1000, 1100], [2000, 2300, 2600], [0.3, 3.0, 0.3])

# All rays of the direct wave from an independent prototype, sorted by time:
# (turning row, turning depth (m), travel time (s), ray parameter (s/m)).
TABLE_RAYS = [
    (FANG_CHEN, 10.0, 300.0, [(0, 29.4, 0.1620830098199, 5.215354933273259e-04)]),
    (FANG_CHEN, 10.0, 650.0, []),
    (FANG_CHEN, 10.0, 1000.0, [(2, 204.1, 0.4767243207324, 3.840166731233536e-04)]),
    (FANG_CHEN, 10.0, 1800.0, [(2, 264.3, 0.7811664689835, 3.753310157584422e-04),
                               (4, 403.0, 0.7951768160020, 3.503291638659554e-04)]),
    (FANG_CHEN, 10.0, 2300.0, [(4, 458.7, 0.9684866081354, 3.403686618812271e-04)]),
    (FANG_CHEN, 10.0, 2600.0, []),
    (TRANSITION, 100.0, 3000.0, [(0, 219.3, 1.4775751135431, 4.840778390503684e-04)]),
    (TRANSITION, 100.0, 5000.0, [(0, 501.6, 2.4279267320218, 4.650119666300373e-04),
                                 (2, 1132.1, 2.4399448700867, 3.831969049804441e-04),
                                 (1, 1020.4, 2.4728328225677, 4.235273057463000e-04)]),
    (TRANSITION, 100.0, 7000.0, [(2, 1309.0, 3.1997835399632, 3.755581550855941e-04),
                                 (0, 908.0, 3.3337123916091, 4.400643552462894e-04),
                                 (1, 1000.3, 3.3347694820920, 4.345966784627535e-04)]),
    (TRANSITION, 100.0, 8000.0, [(2, 1455.6, 3.5724033765475, 3.694550287079872e-04)]),
]


@pytest.mark.parametrize("model, depth, offset, rays", TABLE_RAYS)
def test_rays_of_the_tables(model, depth, offset, rays):
    result = _trace([0.0, 0.0, depth], [offset, 0.0, 0.0], model)
    diagnostics = result.diagnostics[0]
    assert diagnostics.n_rays == len(rays)
    if not rays:
        assert np.isnan(result.travel_times[0])
        assert "No turning ray reaches it either." in diagnostics.failure_reason
        return
    row, _, time, p = rays[0]
    assert abs(result.travel_times[0] - time) < 1e-12
    assert abs(result.ray_parameters[0] / p - 1.0) < 1e-12
    assert result.turning_layers[0] == row
    # The rays that turn below the layer of both endpoints, which holds the arc.
    turning = sorted(direct_turning_rays(ModelArrays.from_dataframe(model), depth, 0.0, "P", offset),
                     key=lambda ray: ray[0])
    expected = [ray for ray in rays if ray[0] > 0]
    assert len(turning) == len(expected)
    for (time_i, branch, s, _, _), (row_i, z_t, time_ref, _) in zip(turning, expected):
        assert branch.layer == row_i
        assert abs(branch.z_start + s * s - z_t) < 0.051
        assert abs(time_i - time_ref) < 1e-12


def test_branches_of_the_fang_chen_model():
    """Offsets of the branches of Table 2 and Figure 14 of Fang and Chen (2019)."""
    ma = ModelArrays.from_dataframe(FANG_CHEN)
    ranges = [(branch.layer, branch.pieces()[0][2], branch.pieces()[-1][3])
              for branch in direct_branches(ma, 10.0, 0.0, "P")]
    np.testing.assert_allclose([r[1:] for r in ranges], [[715.5, 2058.6], [1604.5, 2479.2]],
                               atol=0.05)
    assert [r[0] for r in ranges] == [2, 4]
    # Source and receivers at the surface: rays that turn at 401 m and 499 m.
    surface = [branch for branch in direct_branches(ma, 0.0, 0.0, "P") if branch.layer == 4][0]
    offsets = surface.offset(np.sqrt([1.0, 99.0]))
    np.testing.assert_allclose(offsets, [1730.2, 2482.9], atol=0.05)


# -- Split medium: the exact arcs of a constant gradient ----------------------

V0, G = 2000.0, 0.8
SPLIT = pd.DataFrame({
    "Depth": [0.0, 1500.0, 2600.0], "Vp": [V0, V0 + G * 1500.0, V0 + G * 2600.0],
    "Vs": 1000.0, "Rho": 2500.0, "Qp": 80.0, "Qs": 40.0, "dVp_dz": G, "dVs_dz": 0.0,
})


def _arc(z1, z2, X):
    """Outputs of the circular ray of v = V0 + G z between two points."""
    v1, v2 = V0 + G * z1, V0 + G * z2
    dz = z2 - z1
    r = math.hypot(X, dz)
    W = math.sqrt(v1 * v2 + 0.25 * (G * r) ** 2)
    p = X / (r * W)
    c1 = (G * r * r + 2.0 * v1 * dz) / (2.0 * r * W)
    c2 = (2.0 * v2 * dz - G * r * r) / (2.0 * r * W)
    return {
        "time": 2.0 * math.asinh(G * r / (2.0 * math.sqrt(v1 * v2))) / G,
        "p": p, "spreading": r * W, "xp": r * W / (c1 * c2),
        "cosines": np.abs([c1, c2]), "directions": np.sign([c1, c2]),
        "curvature": np.array([p * v1 / X, p * v2 / X]),
    }


@pytest.mark.parametrize("source, receiver", [
    (1200.0, 0.0), (0.0, 1200.0), (2000.0, 0.0), (3000.0, 0.0), (3000.0, 500.0),
    (1700.0, 1700.0), (100.0, 2300.0),
])
def test_split_medium_equals_the_arc_forms(source, receiver):
    offsets = np.linspace(25.0, 8000.0, 120)
    result = _trace([0.0, 0.0, source], np.column_stack(
        [offsets, np.zeros_like(offsets), np.full_like(offsets, receiver)]), SPLIT)
    for i, X in enumerate(offsets):
        arc = _arc(source, receiver, X)
        assert result.diagnostics[i].n_rays == 1
        assert abs(result.travel_times[i] / arc["time"] - 1.0) < 1e-12
        assert abs(result.ray_parameters[i] / arc["p"] - 1.0) < 1e-11
        assert abs(result.spreading[i] / arc["spreading"] - 1.0) < 1e-10
        assert abs(result.doffset_dray_parameter[i] / arc["xp"] - 1.0) < 1e-10
        np.testing.assert_allclose(result.endpoint_cosines[i], arc["cosines"], rtol=1e-10)
        np.testing.assert_array_equal(result.endpoint_directions[i], arc["directions"])
        np.testing.assert_allclose(result.wavefront_curvatures[i][:, 0], arc["curvature"],
                                   rtol=1e-10)
        np.testing.assert_allclose(result.wavefront_curvatures[i][:, 1], arc["curvature"],
                                   rtol=1e-10)
        assert abs(result.tstar[i] / (arc["time"] / 80.0) - 1.0) < 1e-12
        assert abs(result.trans_product[i] - 1.0) < 1e-14


def _acosh(y):
    return (y + (y * y - 1).sqrt()).ln()


def test_branch_start_against_a_50_digit_reference():
    """Rays that turn 1 mm and 1 um below the start of each branch of the split medium."""
    getcontext().prec = 50
    v0, g = Decimal(2000), Decimal("0.8")
    request = ["travel_times", "ray_parameters", "spreading", "doffset_dray_parameter",
               "wavefront_curvatures", "turning_layers"]
    for z1, z2 in ((0, 1200), (1200, 0), (300, 1700), (0, 2000), (1000, 1500), (1500, 0)):
        z1, z2 = Decimal(z1), Decimal(z2)
        z_d = max(z1, z2)
        starts = sorted({z_d} | {Decimal(d) for d in (1500, 2600) if d > z_d})
        for start in starts:
            for w in ("1e-3", "1e-6"):
                v1, v2, u = v0 + g * z1, v0 + g * z2, v0 + g * (start + Decimal(w))
                X = float(((u * u - v1 * v1).sqrt() + (u * u - v2 * v2).sqrt()) / g)
                x = Decimal(X)
                dz = z2 - z1
                r = (x * x + dz * dz).sqrt()
                W = (v1 * v2 + (g * r) ** 2 / 4).sqrt()
                p = x / (r * W)
                c1 = (g * r * r + 2 * v1 * dz) / (2 * r * W)
                c2 = (2 * v2 * dz - g * r * r) / (2 * r * W)
                reference = [_acosh(1 + g * g * r * r / (2 * v1 * v2)) / g, p, r * W,
                             r * W / (c1 * c2), p * v1 / x, p * v2 / x]
                result = _trace([0.0, 0.0, float(z1)], [X, 0.0, float(z2)], SPLIT,
                                requested=request)
                values = [result.travel_times[0], result.ray_parameters[0], result.spreading[0],
                          result.doffset_dray_parameter[0], *result.wavefront_curvatures[0][:, 0]]
                for value, ref in zip(values, reference):
                    assert abs(value / float(ref) - 1.0) < 1e-10, (z1, z2, start, w)


def test_rays_continue_across_the_junction():
    """The ray without a turning point and the turning ray meet smoothly at X_inf."""
    ma = ModelArrays.from_dataframe(FANG_CHEN)
    branch = direct_branches(ma, 450.0, 0.0, "P")[0]
    assert branch.layer == 4 and branch.z_start == 450.0
    x_inf = branch.pieces()[0][2]
    before, after = (_trace([0.0, 0.0, 450.0], [x_inf * (1.0 + sign * 1e-9), 0.0, 0.0], FANG_CHEN)
                     for sign in (-1.0, 1.0))
    assert before.turning_layers[0] == -1 and after.turning_layers[0] == 4
    step = 2e-9 * x_inf
    assert abs(after.travel_times[0] - before.travel_times[0]
               - before.ray_parameters[0] * step) < 1e-12
    assert abs(after.ray_parameters[0] / before.ray_parameters[0] - 1.0) < 1e-12
    assert abs(after.spreading[0] / before.spreading[0] - 1.0) < 1e-6


# -- Symmetry, directions and coefficients ------------------------------------

@pytest.mark.parametrize("model, depth, offsets", [
    (FANG_CHEN, 10.0, [300.0, 1000.0, 1800.0, 2300.0]),
    (TRANSITION, 100.0, [3000.0, 5000.0, 7000.0, 8000.0]),
    (FANG_CHEN, 450.0, [1200.0, 1600.0]),
])
def test_reciprocity(model, depth, offsets):
    offsets = np.asarray(offsets)
    forward = _trace([0.0, 0.0, depth], np.column_stack(
        [offsets, np.zeros_like(offsets), np.zeros_like(offsets)]), model)
    for i, X in enumerate(offsets):
        back = _trace([X, 0.0, 0.0], [0.0, 0.0, depth], model)
        assert back.turning_layers[0] == forward.turning_layers[i]
        assert back.diagnostics[0].n_rays == forward.diagnostics[i].n_rays
        assert abs(back.travel_times[0] / forward.travel_times[i] - 1.0) < 1e-13
        assert abs(back.ray_parameters[0] / forward.ray_parameters[i] - 1.0) < 1e-12
        assert abs(back.spreading[0] / forward.spreading[i] - 1.0) < 1e-10
        np.testing.assert_allclose(back.endpoint_cosines[0], forward.endpoint_cosines[i][::-1],
                                   rtol=1e-10)
        np.testing.assert_array_equal(back.endpoint_directions[0],
                                      -forward.endpoint_directions[i][::-1])
        np.testing.assert_allclose(back.wavefront_curvatures[0],
                                   forward.wavefront_curvatures[i][::-1], rtol=1e-9)


def test_endpoint_directions_follow_the_path():
    result = _trace([0.0, 0.0, 450.0], [[1500.0, 0.0, 0.0], [600.0, 0.0, 0.0]], FANG_CHEN)
    for i in range(2):
        path = result.rays[i]
        first = np.sign(path[1, 2] - path[0, 2])
        last = np.sign(path[-1, 2] - path[-2, 2])
        np.testing.assert_array_equal(result.endpoint_directions[i], [first, last])
    # A deep source emits a ray that turns below it downward.
    assert result.turning_layers[0] == 4
    np.testing.assert_array_equal(result.endpoint_directions[0], [1.0, -1.0])
    # Without a turning point, the ray leaves the deep source upward.
    assert result.turning_layers[1] == -1
    np.testing.assert_array_equal(result.endpoint_directions[1], [-1.0, -1.0])


def test_transmission_products_count_each_crossing():
    """Products of Tpp over the interface crossings of the path, counted from the path."""
    depth, offset = 10.0, 1800.0
    result = _trace([0.0, 0.0, depth], [offset, 0.0, 0.0], FANG_CHEN)
    p = result.ray_parameters[0]
    z = result.rays[0][:, 2]
    tops = FANG_CHEN["Depth"].to_numpy()
    vp, gp, rho = (FANG_CHEN[c].to_numpy() for c in ("Vp", "dVp_dz", "Rho"))
    vs, gs = FANG_CHEN["Vs"].to_numpy(), FANG_CHEN["dVs_dz"].to_numpy()
    expected, crossings = 1.0 + 0.0j, 0
    for k in range(1, len(tops)):
        bottom = (vp[k - 1] + gp[k - 1] * (tops[k] - tops[k - 1]),
                  vs[k - 1] + gs[k - 1] * (tops[k] - tops[k - 1]))
        for a, b in zip(z[:-1], z[1:]):
            if min(a, b) < tops[k] <= max(a, b):
                crossings += 1
                upper, lower = (bottom, (vp[k], vs[k]))
                incident, beyond = (upper, lower) if b > a else (lower, upper)
                expected *= psv_rt_coefficients(p, *incident, rho[0], *beyond, rho[0])["Tpp"]
    assert crossings == 4  # 100 m and 200 m, down and up
    assert abs(result.complex_coefficient_product[0] - expected) < 1e-13
    assert abs(result.trans_product[0] - abs(expected)) < 1e-13


def test_turning_layers_in_every_mode():
    receivers = np.column_stack([np.linspace(100.0, 3000.0, 30), np.zeros(30), np.zeros(30)])
    sequential = _trace([0.0, 0.0, 10.0], receivers, FANG_CHEN)
    parallel = _trace([0.0, 0.0, 10.0], receivers, FANG_CHEN, n_jobs=2, sequential_limit=1,
                      backend="threading")
    phases = _trace([0.0, 0.0, 10.0], receivers, FANG_CHEN, source_phase=["P", "SV", "SH"])
    np.testing.assert_array_equal(parallel.turning_layers, sequential.turning_layers)
    np.testing.assert_array_equal(parallel.travel_times, sequential.travel_times)
    np.testing.assert_array_equal(phases["P"].turning_layers, sequential.turning_layers)
    np.testing.assert_array_equal(phases["SV"].turning_layers, phases["SH"].turning_layers)
    np.testing.assert_array_equal(phases["SV"].travel_times, phases["SH"].travel_times)
    assert set(sequential.turning_layers) == {-1, 0, 2, 4}
    without = _trace([0.0, 0.0, 10.0], receivers,
                     FANG_CHEN.drop(columns=["dVp_dz", "dVs_dz"]))
    assert np.all(without.turning_layers == -1)


# -- Number of rays: a dense scan of random models ----------------------------

def _random_model(rng):
    """Layers with weak and strong gradients and velocity jumps, as in a
    transition zone.  The first gradient is not negative and the last layer
    is constant, so that every branch is bounded."""
    n = int(rng.integers(5, 9))
    depths = np.concatenate([[0.0], np.cumsum(rng.uniform(100.0, 600.0, n - 1))])
    gradients = rng.choice([0.0, -0.8, 0.2, 0.5, 1.0, 3.0, 5.0], n, p=[0.1, 0.1, 0.2, 0.2, 0.15, 0.15, 0.1])
    gradients[0], gradients[-1] = abs(gradients[0]), 0.0
    vp = np.empty(n)
    vp[0] = rng.uniform(1500.0, 2500.0)
    for k in range(1, n):
        bottom = vp[k - 1] + gradients[k - 1] * (depths[k] - depths[k - 1])
        vp[k] = max(bottom + rng.uniform(-300.0, 400.0), 1200.0)
    return _model(depths, vp, gradients)


def _dense_turning_offsets(model, z1, z2, n=200_000):
    """X(u) of every branch on a dense grid, from a direct p-domain implementation."""
    depths = model["Depth"].to_numpy()
    v_top, g = model["Vp"].to_numpy(), model["dVp_dz"].to_numpy()
    bottoms = np.append(depths[1:], np.inf)

    def velocity(k, z):
        return v_top[k] + g[k] * (z - depths[k])

    def legs(za, zb):
        cuts = np.unique(np.clip(np.concatenate([[za, zb], depths]), za, zb))
        mids = 0.5 * (cuts[:-1] + cuts[1:])
        layer = np.searchsorted(depths, mids, side="right") - 1
        return (np.diff(cuts), velocity(layer, cuts[:-1]), velocity(layer, cuts[1:]))

    z_s, z_d = min(z1, z2), max(z1, z2)
    l_s = np.searchsorted(depths, z_s, side="right") - 1
    l_d = np.searchsorted(depths, z_d, side="right") - 1
    curves = []
    for m in range(len(depths)):
        below, above = g[m] > 0.0 and m >= l_d, g[m] < 0.0 and m <= l_s
        if not (below or above) or m == l_s == l_d:
            continue
        edge = max(depths[m], z_d) if g[m] > 0.0 else min(bottoms[m], z_s)
        once, twice = legs(z_s, z_d), legs(*sorted((z_d, edge) if g[m] > 0.0 else (edge, z_s)))
        h = np.concatenate([once[0], twice[0]])
        va = np.concatenate([once[1], twice[1]])
        vb = np.concatenate([once[2], twice[2]])
        weight = np.concatenate([np.ones(len(once[0])), 2.0 * np.ones(len(twice[0]))])
        v_edge = velocity(m, edge)
        u_start = max(np.max(np.concatenate([va, vb]), initial=0.0), v_edge)
        u_end = velocity(m, bottoms[m] if g[m] > 0.0 else depths[m])
        if u_end <= u_start:
            continue
        t = (np.arange(1, n + 1) / n) ** 2
        offsets = np.empty(n)
        for chunk in range(0, n, 100_000):
            u = u_start + (u_end - u_start) * t[chunk:chunk + 100_000, None]
            p = 1.0 / u
            ca, cb = np.sqrt(1.0 - (p * va) ** 2), np.sqrt(1.0 - (p * vb) ** 2)
            leg_x = weight * p * h * (va + vb) / (ca + cb)
            offsets[chunk:chunk + 100_000] = (np.sum(leg_x, axis=1)
                                              + 2.0 * np.sqrt(u[:, 0] ** 2 - v_edge ** 2) / abs(g[m]))
        curves.append(offsets)
    return curves


def test_number_of_rays_matches_a_dense_scan():
    rng = np.random.default_rng(29)
    checked = 0
    for _ in range(6):
        model = _random_model(rng)
        ma = ModelArrays.from_dataframe(model)
        depths = model["Depth"].to_numpy()
        pairs = [(0.0, rng.uniform(0.0, depths[1])), tuple(rng.uniform(0.0, depths[2], 2)),
                 tuple(rng.uniform(depths[-3], depths[-1], 2))]
        for z1, z2 in pairs:
            curves = _dense_turning_offsets(model, z1, z2)
            for X in np.linspace(50.0, 12000.0, 120):
                dense = 0
                for offsets in curves:
                    side = offsets > X
                    dense += int(np.count_nonzero(side[1:] != side[:-1]))
                found = len(direct_turning_rays(ma, z1, z2, "P", X))
                assert found == dense, (model, z1, z2, X)
                checked += found
    assert checked > 20
