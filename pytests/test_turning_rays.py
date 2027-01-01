"""Turning rays of the direct wave in layers with velocity gradients (#29)."""

import math
from decimal import Decimal, getcontext

import numpy as np
import pandas as pd
import pytest
from test_batch import _assert_records_agree

import laytracer
from laytracer import turning
from laytracer.amplitude import psv_rt_coefficients
from laytracer.model import ModelArrays
from laytracer.turning import direct_branches, direct_turning_rays

ALL_OUTPUTS = [
    "travel_times", "rays", "ray_parameters", "tstar", "spreading", "trans_product",
    "complex_coefficient_product", "diagnostics", "doffset_dray_parameter",
    "endpoint_cosines", "wavefront_curvatures", "endpoint_directions", "turning_layers",
    "kmah_indices",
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
# A fast constant layer over a slower gradient layer: the rays that turn in
# the gradient layer run backward on their whole branch, from an infinite
# offset at 650 m down to the offset of the ray that turns at 800 m.
WAVEGUIDE = _model([0, 200, 400, 800], [2000, 3000, 2500, 2000], [0.0, 0.0, 2.0, 0.0])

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
    for (time_i, branch, s, *_), (row_i, z_t, time_ref, _) in zip(turning, expected):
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


def _arc(z1, z2, X, v0=V0, g=G):
    """Outputs of the circular ray of v = v0 + g z between two points."""
    v1, v2 = v0 + g * z1, v0 + g * z2
    dz = z2 - z1
    r = math.hypot(X, dz)
    W = math.sqrt(v1 * v2 + 0.25 * (g * r) ** 2)
    p = X / (r * W)
    c1 = (g * r * r + 2.0 * v1 * dz) / (2.0 * r * W)
    c2 = (2.0 * v2 * dz - g * r * r) / (2.0 * r * W)
    return {
        "time": 2.0 * math.asinh(g * r / (2.0 * math.sqrt(v1 * v2))) / g,
        "p": p, "spreading": r * W, "xp": r * W / (c1 * c2) if c1 * c2 else math.inf,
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
    # X_inf is not an edge: the nearest edge is the end of the branch at 500 m.
    end = branch.pieces()[-1][3]
    for result, sign in ((before, -1.0), (after, 1.0)):
        X = x_inf * (1.0 + sign * 1e-9)
        assert abs(result.diagnostics[0].branch_edge_distance - (end - X)) < 1e-9


# Models whose rays turn exactly at a junction: v = v0 + g z reaches the
# velocity u at the depth z_u, and v0, u and sqrt(u^2 - v0^2) are integers.
# The rounding errors of the three models differ, so that a strict comparison
# with the last offset of a family of rays finds two copies of the ray in the
# first model and none in the other two.
@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("v0, u, g", [(1500.0, 2500.0, 0.5), (3600.0, 3900.0, 0.4),
                                      (1875.0, 2125.0, 0.6)])
@pytest.mark.parametrize("tops, deep", [
    ([1.0], False),        # the arc of the first layer turns at its bottom
    ([0.5, 1.0], False),   # the branch of the second layer ends at its bottom
    ([0.5], True),         # X_inf of an endpoint inside the second layer
    ([1.0], True),         # X_inf of an endpoint on an interface
    ([0.5, 1.0], True),
])
def test_one_exact_ray_at_a_junction(v0, u, g, tops, deep):
    z_u = (u - v0) / g
    depths = np.concatenate([[0.0], np.array(tops) * z_u])
    split = pd.DataFrame({"Depth": depths, "Vp": v0 + g * depths, "Vs": 1000.0, "Rho": 2500.0,
                          "Qp": 80.0, "Qs": 40.0, "dVp_dz": g, "dVs_dz": 0.0})
    # The same medium upside down: its rays turn above the endpoints.
    bottom = 2.0 * z_u
    flipped = np.concatenate([[0.0], bottom - depths[:0:-1]])
    upside_down = split.iloc[:len(flipped)].assign(
        Depth=flipped, Vp=v0 + g * (bottom - flipped), dVp_dz=-g)
    z_deep = z_u if deep else 0.0
    X = (1.0 if deep else 2.0) * math.sqrt((u - v0) * (u + v0)) / g
    for z1, z2 in ((z_deep, 0.0), (0.0, z_deep)):
        arc = _arc(z1, z2, X, v0, g)
        for model, sign, d1, d2 in ((split, 1.0, z1, z2),
                                    (upside_down, -1.0, bottom - z1, bottom - z2)):
            result = _all_rays([0.0, 0.0, d1], [X, 0.0, d2], model)
            assert len(result.travel_times) == 1 and result.diagnostics[0].n_rays == 1
            assert abs(result.travel_times[0] / arc["time"] - 1.0) < 1e-13
            assert abs(result.ray_parameters[0] / arc["p"] - 1.0) < 1e-13
            assert abs(result.spreading[0] / arc["spreading"] - 1.0) < 1e-12
            np.testing.assert_allclose(result.endpoint_cosines[0], arc["cosines"], atol=1e-13)
            np.testing.assert_allclose(result.wavefront_curvatures[0],
                                       np.repeat(arc["curvature"][:, None], 2, axis=1), rtol=1e-12)
            # The direction is not defined where the ray is horizontal.
            inclined = arc["cosines"] > 1e-6
            np.testing.assert_array_equal(result.endpoint_directions[0][inclined],
                                          sign * arc["directions"][inclined])


@pytest.mark.parametrize("deep_source", [True, False])
def test_spreading_within_micrometres_of_a_junction(deep_source):
    """The turning point rounds to the depth of the endpoint, whose cosine stays finite."""
    model = pd.DataFrame({"Depth": [0.0, 2000.0], "Vp": [1500.0, 2500.0], "Vs": 1000.0,
                          "Rho": 2500.0, "Qp": 80.0, "Qs": 40.0, "dVp_dz": 0.5, "dVs_dz": 0.0})
    z1, z2 = (2000.0, 0.0) if deep_source else (0.0, 2000.0)
    for dx in (1e-8, 1e-6, 1e-4):
        result = _all_rays([0.0, 0.0, z1], [4000.0 + dx, 0.0, z2], model)
        arc = _arc(z1, z2, 4000.0 + dx, 1500.0, 0.5)
        assert len(result.travel_times) == 1 and result.turning_layers[0] == 1
        assert abs(result.spreading[0] / arc["spreading"] - 1.0) < 1e-12
        np.testing.assert_array_equal(result.endpoint_directions[0], [1.0, -1.0])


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
        assert back.kmah_indices[0] == forward.kmah_indices[i]
        assert back.diagnostics[0].n_rays == forward.diagnostics[i].n_rays
        assert abs(back.diagnostics[0].branch_edge_distance
                   - forward.diagnostics[i].branch_edge_distance) < 1e-9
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


@pytest.mark.parametrize("model, depth, kmah", [(FANG_CHEN, 10.0, {0}), (WAVEGUIDE, 100.0, {0, 1})])
def test_turning_layers_in_every_mode(model, depth, kmah):
    receivers = np.column_stack([np.linspace(100.0, 6000.0, 60), np.zeros(60), np.zeros(60)])
    sequential = _trace([0.0, 0.0, depth], receivers, model)
    parallel = _trace([0.0, 0.0, depth], receivers, model, n_jobs=2, sequential_limit=1,
                      backend="threading")
    phases = _trace([0.0, 0.0, depth], receivers, model, source_phase=["P", "SV", "SH"])
    for name in ("turning_layers", "kmah_indices", "travel_times"):
        np.testing.assert_array_equal(getattr(parallel, name), getattr(sequential, name))
        np.testing.assert_array_equal(getattr(phases["P"], name), getattr(sequential, name))
        np.testing.assert_array_equal(getattr(phases["SV"], name), getattr(phases["SH"], name))
    edges = [d.branch_edge_distance for d in sequential.diagnostics]
    np.testing.assert_array_equal([d.branch_edge_distance for d in parallel.diagnostics], edges)
    assert set(sequential.kmah_indices) == kmah
    if model is FANG_CHEN:
        assert set(sequential.turning_layers) == {-1, 0, 2, 4}
    without = _trace([0.0, 0.0, depth], receivers, model.drop(columns=["dVp_dz", "dVs_dz"]))
    assert np.all(without.turning_layers == -1)
    assert np.all(without.kmah_indices == 0)
    assert all(d.branch_edge_distance == np.inf for d in without.diagnostics)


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
    """X(u) of every branch on a dense grid, from a direct p-domain implementation.

    Returns a dict for each branch with its layer, the grid of u, the offsets
    and whether the branch continues the ray without a turning point at an
    endpoint inside the layer (a junction)."""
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
        inside = depths[m] < edge < bottoms[m]
        curves.append({"layer": m, "u": u_start + (u_end - u_start) * t, "x": offsets,
                       "junction": inside and edge in (z_s, z_d) and u_start == v_edge})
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
                for curve in curves:
                    side = curve["x"] > X
                    dense += int(np.count_nonzero(side[1:] != side[:-1]))
                found = len(direct_turning_rays(ma, z1, z2, "P", X))
                assert found == dense, (model, z1, z2, X)
                checked += found
    assert checked > 20


# -- All rays of a pair, KMAH indices and edges ------------------------------

def _all_rays(source, receiver, model, **kw):
    kw.setdefault("tol", 1e-11)
    kw.setdefault("requested", ALL_OUTPUTS)
    return laytracer.trace_all_direct_rays(
        np.asarray(source, dtype=float), np.asarray(receiver, dtype=float), model, **kw
    )


@pytest.mark.parametrize("error", [0.0, 2e-10, -2e-10])
@pytest.mark.parametrize("model, z_src, layer", [
    (_model([0, 300], [3000, 4000], [-1.0, 0.0]), 100.0, 0),
    (_model([0, 300, 700], [2000, 2600, 3000], [0.0, 1.5, 0.0]), 500.0, 1),
])
def test_a_ray_that_ends_at_an_interface_is_found_once(model, z_src, layer, error):
    """The arc in the layer of the leg covers the rays that turn there, so it is their only copy."""
    rays = _all_rays([0.0, 0.0, z_src], [1500.0, 0.0, 300.0 + error], model)
    inside = _all_rays([0.0, 0.0, z_src], [1500.0, 0.0, 299.999 if layer == 0 else 300.001], model)
    assert rays.turning_layers.tolist() == inside.turning_layers.tolist() == [layer]
    assert rays.diagnostics[0].n_rays == 1
    np.testing.assert_allclose(rays.travel_times, inside.travel_times, atol=1e-6)


def test_all_rays_between_points_a_rounding_error_above_an_interface():
    """One runs along the top of the layer below it, and one turns in the layer above it."""
    model = _model([0, 1000], [3000, 2700], [-0.5, 0.0])
    on, above = (_all_rays([0.0, 0.0, depth], [3000.0, 0.0, depth], model)
                 for depth in (1000.0, np.nextafter(1000.0, 0.0)))
    assert on.turning_layers.tolist() == above.turning_layers.tolist() == [-1, 0]
    assert on.travel_times[0] == pytest.approx(3000.0 / 2700.0, rel=1e-14)
    np.testing.assert_array_equal(above.travel_times, on.travel_times)


@pytest.mark.parametrize("error", [2e-10, -2e-10])
def test_a_turning_ray_that_ends_a_rounding_error_from_an_interface(error):
    """Its outputs are those of a ray that ends on the interface."""
    model = _model([0, 300, 700], [2000, 2600, 3800], [1.0, 1.5, 0.0])
    result, expected = (
        _trace([0.0, 0.0, 100.0], [1800.0, 0.0, depth], model) for depth in (300.0 + error, 300.0)
    )
    assert expected.turning_layers[0] == 1
    for name in ("travel_times", "ray_parameters", "spreading", "tstar", "doffset_dray_parameter",
                 "endpoint_cosines", "wavefront_curvatures", "turning_layers", "kmah_indices"):
        np.testing.assert_allclose(getattr(result, name), getattr(expected, name), rtol=1e-8,
                                   err_msg=name)
    assert result.diagnostics[0].branch_edge_distance == pytest.approx(
        expected.diagnostics[0].branch_edge_distance, rel=1e-4)


@pytest.mark.parametrize("error", [5e-10, -5e-10, 2e-9, -2e-9])
@pytest.mark.parametrize("distance", [-1.0, -0.01, 0.01, 1.0])
def test_a_ray_that_is_almost_horizontal_next_to_an_interface(distance, error):
    """Its time is that of a receiver on the interface, where the ray at 3000 m is horizontal."""
    model = _model([0, 1000], [2000, 2500], [0.5, 0.8])
    near, on = (_all_rays([0.0, 0.0, 0.0], [3000.0 + distance, 0.0, depth], model)
                for depth in (1000.0 + error, 1000.0))
    assert len(near.travel_times) == len(on.travel_times) == 1
    np.testing.assert_allclose(near.travel_times, on.travel_times, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("offset", [1.0, 10.0, 100.0])
def test_time_in_a_leg_that_is_too_thin_for_the_path(offset):
    """An almost horizontal ray runs far between two depths that differ by 8e-10 m."""
    model = _model([0, 1000], [2000, 2500], [0.5, 0.8])
    near, level = (_all_rays([0.0, 0.0, 999.999999], [offset, 0.0, depth], model)
                   for depth in (999.999999 + 8e-10, 999.999999))
    assert near.turning_layers.tolist() == level.turning_layers.tolist() == [1]
    np.testing.assert_allclose(near.travel_times, level.travel_times, rtol=0.0, atol=1e-13)


@pytest.mark.parametrize("model, depth, offset, rays", TABLE_RAYS)
def test_all_rays_of_the_tables(model, depth, offset, rays):
    """All rays of Tables 2 and 3, sorted by time; the first is the ray of trace_rays."""
    result = _all_rays([0.0, 0.0, depth], [offset, 0.0, 0.0], model)
    assert len(result.travel_times) == len(rays)
    for k, (row, _, time, p) in enumerate(rays):
        assert abs(result.travel_times[k] - time) < 1e-12
        assert abs(result.ray_parameters[k] / p - 1.0) < 1e-12
        assert result.turning_layers[k] == row
        assert result.diagnostics[k].n_rays == len(rays)
        # In the transition zone, the branch of 1000-1100 m runs backward.
        assert result.kmah_indices[k] == int(model is TRANSITION and row == 1)
        assert (result.doffset_dray_parameter[k] > 0.0) == (result.kmah_indices[k] == 1)
    if not rays:
        assert result.rays == [] and result.endpoint_cosines.shape == (0, 2)
        assert result.ray_parameters.shape == (0,) and result.kmah_indices.shape == (0,)
        return
    first = _trace([0.0, 0.0, depth], [offset, 0.0, 0.0], model)
    for name in ("travel_times", "ray_parameters", "spreading", "tstar", "turning_layers",
                 "kmah_indices", "doffset_dray_parameter", "endpoint_directions"):
        # The batch solver traces the single ray.
        np.testing.assert_allclose(getattr(first, name)[0], getattr(result, name)[0], rtol=1e-12)
    np.testing.assert_allclose(first.rays[0], result.rays[0], rtol=0.0, atol=1e-9)
    ours, other = first.diagnostics[0], result.diagnostics[0]
    assert (ours.method, ours.n_rays, ours.channel) == (other.method, other.n_rays, other.channel)
    assert ours.branch_edge_distance == pytest.approx(other.branch_edge_distance, rel=1e-9)


def test_all_rays_without_gradients():
    model = FANG_CHEN.drop(columns=["dVp_dz", "dVs_dz"])
    result = _all_rays([0.0, 0.0, 10.0], [1800.0, 0.0, 0.0], model)
    single = _trace([0.0, 0.0, 10.0], [1800.0, 0.0, 0.0], model)
    assert len(result.travel_times) == 1
    for name in ("travel_times", "ray_parameters", "spreading", "complex_coefficient_product"):
        # The batch solver traces the single ray.
        np.testing.assert_allclose(getattr(result, name), getattr(single, name), rtol=1e-12)
    assert result.kmah_indices[0] == 0 and result.turning_layers[0] == -1
    assert result.diagnostics[0].branch_edge_distance == np.inf


def test_all_rays_check_their_input():
    with pytest.raises(ValueError, match="three coordinates"):
        laytracer.trace_all_direct_rays([0.0, 0.0], [1.0, 0.0, 0.0], FANG_CHEN)
    with pytest.raises(ValueError, match="one phase"):
        laytracer.trace_all_direct_rays([0.0, 0.0, 10.0], [1.0, 0.0, 0.0], FANG_CHEN,
                                        source_phase=["P", "SV"])


def test_kmah_indices_mark_the_backward_branch():
    """Only the rays that turn in 1000-1100 m of the transition zone touch a caustic."""
    for X in np.linspace(1200.0, 9000.0, 53):
        result = _all_rays([0.0, 0.0, 100.0], [X, 0.0, 0.0], TRANSITION)
        np.testing.assert_array_equal(result.kmah_indices, result.turning_layers == 1)
        turning = result.turning_layers >= 0
        np.testing.assert_array_equal((result.doffset_dray_parameter > 0.0)[turning],
                                      result.kmah_indices[turning] == 1)
        assert np.all(np.diff(result.travel_times) >= 0.0)


@pytest.mark.parametrize("offset", [5000.0, 7000.0])
def test_all_rays_are_reciprocal(offset):
    forward = _all_rays([0.0, 0.0, 100.0], [offset, 0.0, 0.0], TRANSITION)
    back = _all_rays([offset, 0.0, 0.0], [0.0, 0.0, 100.0], TRANSITION)
    np.testing.assert_allclose(back.travel_times, forward.travel_times, rtol=1e-13)
    np.testing.assert_array_equal(back.turning_layers, forward.turning_layers)
    np.testing.assert_array_equal(back.kmah_indices, forward.kmah_indices)
    np.testing.assert_allclose(back.spreading, forward.spreading, rtol=1e-10)


def _arc_end(model, z1, z2):
    """Offset of the arc in the first layer that turns at the bottom of the layer."""
    v0, g, bottom = model["Vp"][0], model["dVp_dz"][0], model["Depth"][1]
    v1, v2, v_limit = v0 + g * z1, v0 + g * z2, v0 + g * bottom
    return (math.sqrt(v_limit ** 2 - v1 ** 2) + math.sqrt(v_limit ** 2 - v2 ** 2)) / g


@pytest.mark.parametrize("model, depth, edges", [
    (FANG_CHEN, 10.0, {0: [617.7], 2: [715.5, 2058.6], 4: [1604.5, 2479.2]}),
    (TRANSITION, 100.0, {0: [7390.1], 1: [7390.1, 3678.2], 2: [3678.2]}),
])
def test_edges_of_the_tables(model, depth, edges):
    """branch_edge_distance is the distance to the ends of the arc and of the branches.

    Every interface that bounds a branch in Tables 2 and 3 has a jump in the
    velocity or in its gradient, so each branch, and the arc in the first
    layer, is one family of rays with an edge at each end.
    """
    ends = {0: [_arc_end(model, depth, 0.0)]}
    for branch in direct_branches(ModelArrays.from_dataframe(model), depth, 0.0, "P"):
        pieces = branch.pieces()
        ends[branch.layer] = [pieces[0][2]] + ([pieces[-1][3]] if branch.bounded else [])
    assert ends.keys() == edges.keys()
    for layer in edges:
        np.testing.assert_allclose(ends[layer], edges[layer], atol=0.05)
    every_end = sorted({x for values in ends.values() for x in values})
    offsets = np.concatenate([np.linspace(50.0, 9000.0, 90),
                              [x + d for x in every_end for d in (-1e-3, 1e-3)]])
    near = 0
    for X in offsets:
        result = _all_rays([0.0, 0.0, depth], [X, 0.0, 0.0], model)
        for k in range(len(result.travel_times)):
            layer = max(int(result.turning_layers[k]), 0)
            expected = min(abs(X - x) for x in ends[layer])
            assert abs(result.diagnostics[k].branch_edge_distance - expected) < 1e-6
            near += expected < 2e-3
    # Each end has a ray within 1 mm of it, on one side or on both.
    assert near >= len(every_end)


@pytest.mark.parametrize("source, receiver", [(1200.0, 0.0), (2000.0, 0.0), (3000.0, 500.0)])
def test_split_medium_has_no_edge(source, receiver):
    """A constant gradient split into layers: one family of rays without an edge."""
    offsets = np.linspace(25.0, 8000.0, 40)
    result = _trace([0.0, 0.0, source], np.column_stack(
        [offsets, np.zeros_like(offsets), np.full_like(offsets, receiver)]), SPLIT)
    assert all(d.branch_edge_distance == np.inf for d in result.diagnostics)
    assert np.all(result.kmah_indices == 0)


def test_waveguide_branch_runs_backward():
    """Rays below a fast constant layer touch a caustic, and they arrive first."""
    offsets = np.array([3500.0, 6000.0])
    result = _trace([0.0, 0.0, 100.0], np.column_stack(
        [offsets, np.zeros(2), np.zeros(2)]), WAVEGUIDE)
    np.testing.assert_array_equal(result.turning_layers, [2, 2])
    np.testing.assert_array_equal(result.kmah_indices, [1, 1])
    assert np.all(result.doffset_dray_parameter > 0.0)
    # The branch runs from an infinite offset to the ray that turns at 800 m.
    branch = direct_branches(ModelArrays.from_dataframe(WAVEGUIDE), 100.0, 0.0, "P")[0]
    (_, _, start, end), = branch.pieces()
    assert start == np.inf
    np.testing.assert_allclose([d.branch_edge_distance for d in result.diagnostics],
                               offsets - end, rtol=1e-12)


def test_kmah_and_edges_match_a_dense_scan():
    """KMAH indices and edge distances of turning rays in the random models.

    In the dense scan, the folds are the local extrema of X(u), and every end
    of a branch is an edge, except a junction with the ray without a turning
    point.  The interfaces of the random models all have a velocity jump.
    The samples are uniform in the square root of u - u_start, in which X is
    smooth, so X at the start of a branch follows from the first two samples.
    """
    rng = np.random.default_rng(29)
    checked = 0
    for _ in range(6):
        model = _random_model(rng)
        depths = model["Depth"].to_numpy()
        pairs = [(0.0, rng.uniform(0.0, depths[1])), tuple(rng.uniform(0.0, depths[2], 2)),
                 tuple(rng.uniform(depths[-3], depths[-1], 2))]
        for z1, z2 in pairs:
            curves = {curve["layer"]: curve for curve in _dense_turning_offsets(model, z1, z2)}
            offsets = np.linspace(50.0, 12000.0, 60)
            names = ["travel_times", "ray_parameters", "diagnostics", "turning_layers",
                     "kmah_indices"]
            # The batch solver traces the earliest ray of each pair.
            earliest = _trace([0.0, 0.0, z1], np.column_stack(
                [offsets, np.zeros(60), np.full(60, z2)]), model, requested=names)
            for n, X in enumerate(offsets):
                result = _all_rays([0.0, 0.0, z1], [X, 0.0, z2], model, requested=names)
                for k in np.flatnonzero(result.turning_layers >= 0):
                    if result.diagnostics[k].method != "turning":
                        continue
                    curve = curves[int(result.turning_layers[k])]
                    u, x = curve["u"], curve["x"]
                    i = int(np.clip(np.searchsorted(u, 1.0 / result.ray_parameters[k]),
                                    1, len(u) - 2))
                    folds = np.flatnonzero(np.diff(np.sign(np.diff(x)))) + 1
                    lo = folds[folds <= i].max(initial=0)
                    hi = folds[folds > i].min(initial=len(u) - 1)
                    assert result.kmah_indices[k] == int(x[hi] < x[lo])
                    x_lo = 2.0 * x[0] - x[1] if lo == 0 else x[lo]
                    left = math.inf if lo == 0 and curve["junction"] else abs(X - x_lo)
                    expected = min(left, abs(X - x[hi]))
                    assert abs(result.diagnostics[k].branch_edge_distance - expected) < 1e-3
                    if k == 0:
                        assert earliest.kmah_indices[n] == result.kmah_indices[0]
                        assert abs(earliest.diagnostics[n].branch_edge_distance - expected) < 1e-3
                    checked += 1
    assert checked > 100


# -- Sensitivities -----------------------------------------------------------

# One branch with two folds: three rays reach the offsets between them.
TRIPLICATION = _model([0, 1000, 2000], [2000, 2300, 5500], [0.0, 3.0, 0.0])
# The velocity decreases with depth: the rays turn above the endpoints.
INVERTED = _model([0, 400, 900, 1300], [3600, 3400, 2600, 2900], [0.0, -1.2, -0.4, 0.0])


@pytest.mark.parametrize("model, source, receiver, phase, layers", [
    (FANG_CHEN, [0.0, 0.0, 10.0], [1800.0, 0.0, 0.0], "P", [2, 4]),
    (FANG_CHEN, [20.0, -30.0, 10.0], [1700.0, 600.0, 0.0], "SV", [2, 4]),
    (FANG_CHEN, [0.0, 0.0, 450.0], [1500.0, 0.0, 0.0], "P", [4]),
    (FANG_CHEN, [0.0, 0.0, 0.0], [1200.0, 900.0, 450.0], "P", [4]),
    (TRANSITION, [0.0, 0.0, 100.0], [5000.0, 0.0, 0.0], "P", [1, 2]),
    (WAVEGUIDE, [0.0, 0.0, 100.0], [3500.0, 0.0, 0.0], "P", [2]),
    (TRIPLICATION, [0.0, 0.0, 0.0], [3560.0, 0.0, 0.0], "P", [1, 1, 1]),
    (INVERTED, [0.0, 0.0, 1100.0], [1500.0, 0.0, 1250.0], "P", [1]),
    (INVERTED, [0.0, 0.0, 700.0], [1600.0, 1200.0, 1200.0], "SH", [1]),
    (INVERTED, [0.0, 0.0, 1350.0], [3000.0, 0.0, 1000.0], "P", [1, 1]),
], ids=["two_branches", "S", "source_inside", "receiver_inside", "backward", "waveguide",
        "folds", "above", "above_inside", "above_folds"])
def test_sensitivities_match_differences(model, source, receiver, phase, layers):
    """Every derivative of every turning ray of the pair, against 5-point differences."""
    base = _all_rays(source, receiver, model, source_phase=phase,
                     requested=ALL_OUTPUTS + ["sensitivities"])
    speed, slope = ("Vp", "dVp_dz") if phase == "P" else ("Vs", "dVs_dz")
    tops = model["Depth"].to_numpy()
    bottoms = np.append(tops[1:], np.inf)
    turning = [k for k, d in enumerate(base.diagnostics) if d.method == "turning"]
    assert sorted(base.turning_layers[turning]) == layers
    for k in turning:
        record, layer, p0 = base.sensitivities[k], base.turning_layers[k], base.ray_parameters[k]
        assert record.valid and record.ray_parameter == p0
        assert record.doffset_dray_parameter == pytest.approx(base.doffset_dray_parameter[k],
                                                              rel=1e-12)

        def trace(frame, ends):
            """The same ray in a changed problem: the one with the closest ray parameter."""
            result = _all_rays(*ends, frame, source_phase=phase,
                               requested=["travel_times", "ray_parameters", "turning_layers"])
            same = np.flatnonzero(result.turning_layers == layer)
            near = same[np.argmin(np.abs(result.ray_parameters[same] - p0))]
            return np.array([result.travel_times[near], result.ray_parameters[near]])

        def check(dtime, dparameter, changed, step, label):
            one, two = changed(step) - changed(-step), changed(2.0 * step) - changed(-2.0 * step)
            numeric = (8.0 * one - two) / (12.0 * step)
            assert dtime == pytest.approx(numeric[0], rel=1e-6, abs=1e-12), label
            assert dparameter == pytest.approx(numeric[1], rel=1e-6, abs=1e-16), label

        def model_change(column, row):
            def changed(step):
                frame = model.copy()
                frame.loc[row, column] += step
                return trace(frame, (source, receiver))
            return changed

        def endpoint_change(end, axis):
            def changed(step):
                ends = np.array([source, receiver])
                ends[end, axis] += step
                return trace(model, ends)
            return changed

        name = speed.lower()
        z_turn = tops[layer] + (1.0 / p0 - model[speed][layer]) / model[slope][layer]
        span = [min(source[2], receiver[2], z_turn), max(source[2], receiver[2], z_turn)]
        for j, row in enumerate(getattr(record, f"{name}_layer_indices")):
            check(getattr(record, f"dtravel_time_d{name}")[j],
                  getattr(record, f"dray_parameter_d{name}")[j],
                  model_change(speed, row), 0.01, (speed, row))
            # The step of the gradient changes the velocity on the ray by 0.01 m/s.
            reach = np.max(np.clip(span, tops[row], bottoms[row]) - tops[row])
            check(getattr(record, f"dtravel_time_d{name}_gradient")[j],
                  getattr(record, f"dray_parameter_d{name}_gradient")[j],
                  model_change(slope, row), 0.01 / reach, (slope, row))
        for j, row in enumerate(record.interface_indices):
            check(record.dtravel_time_dinterface_depths[j],
                  record.dray_parameter_dinterface_depths[j],
                  model_change("Depth", row), 0.01, ("Depth", row))
        for end, name in enumerate(("source", "receiver")):
            for axis in range(3):
                check(getattr(record, f"dtravel_time_d{name}")[axis],
                      getattr(record, f"dray_parameter_d{name}")[axis],
                      endpoint_change(end, axis), 0.01, (name, axis))
    # trace_rays returns the record of the earliest ray, from the batch solver.
    first = _trace(source, receiver, model, source_phase=phase,
                   requested=["travel_times", "sensitivities"]).sensitivities
    _assert_records_agree(first, base.sensitivities[:1])


def test_sensitivities_satisfy_the_scaling_laws():
    """Three exact identities for all rays of random models, also at the interfaces they miss.

    The time T and the ray parameter p do not change if the whole problem
    moves down.  If all lengths grow by a factor, T grows by it and p does
    not change; the gradients fall by it.  If all velocities grow by a
    factor, T and p fall by it.
    """
    rng = np.random.default_rng(41)
    turning = 0
    for _ in range(8):
        model = _random_model(rng)
        depths, v, g = (model[c].to_numpy() for c in ("Depth", "Vp", "dVp_dz"))
        for z1, z2 in (rng.uniform(0.0, depths[1], 2), rng.uniform(0.0, depths[-1], 2)):
            for X in rng.uniform(100.0, 9000.0, 20):
                source, receiver = np.array([40.0, 30.0, z1]), np.array([40.0 + X, 30.0, z2])
                result = _all_rays(source, receiver, model, requested=[
                    "travel_times", "ray_parameters", "diagnostics", "sensitivities"])
                for k, record in enumerate(result.sensitivities):
                    assert record.valid
                    turning += result.diagnostics[k].method == "turning"
                    for name, value, power in (("travel_time", result.travel_times[k], 1.0),
                                               ("ray_parameter", result.ray_parameters[k], 0.0)):
                        dv, dg, dz = np.zeros((3, len(model)))
                        dv[record.vp_layer_indices] = getattr(record, f"d{name}_dvp")
                        dg[record.vp_layer_indices] = getattr(record, f"d{name}_dvp_gradient")
                        dz[record.interface_indices] = getattr(record, f"d{name}_dinterface_depths")
                        # The first row moves the velocity line of the first layer.
                        dz[0] = -g[0] * dv[0]
                        d_src, d_rcv = (getattr(record, f"d{name}_d{end}")
                                        for end in ("source", "receiver"))
                        for terms in (
                            [*dz, d_src[2], d_rcv[2]],
                            [*(depths * dz), *(-g * dg), *(source * d_src), *(receiver * d_rcv),
                             -power * value],
                            [*(v * dv), *(g * dg), value],
                        ):
                            assert abs(math.fsum(terms)) <= 1e-11 * np.max(np.abs(terms))
    assert turning > 100


@pytest.mark.parametrize("tops", [[0.0, 2000.0], [0.0, 1000.0, 2000.0],
                                  [0.0, 700.0, 1400.0, 2100.0]])
@pytest.mark.parametrize("z1, z2", [(0.0, 0.0), (1800.0, 300.0), (300.0, 1800.0), (1200.0, 1150.0)])
def test_split_medium_sensitivities_equal_those_of_the_arc(tops, z1, z2):
    """v = v0 + g z in one layer and split into layers, also where a ray turns at an interface.

    The same change of all velocity lines is a change of v0, and the same
    change of all gradients is a change of g.  Moving an interface along the
    common velocity line has no effect.
    """
    v0, g = 1500.0, 0.5

    def record(depths, X):
        depths = np.array(depths)
        model = pd.DataFrame({"Depth": depths, "Vp": v0 + g * depths, "Vs": 1000.0, "Rho": 2500.0,
                              "dVp_dz": g, "dVs_dz": 0.0})
        result = _all_rays([0.0, 0.0, z1], [X, 0.0, z2], model,
                           requested=["travel_times", "sensitivities"])
        assert len(result.travel_times) == 1 and result.sensitivities[0].valid
        return result.sensitivities[0]

    # Offsets of the rays that turn at the interfaces and at the deeper endpoint.
    ends = v0 + g * np.array([z1, z2])
    special = [np.sum(np.sqrt(np.maximum((v0 + g * z) ** 2 - ends ** 2, 0.0))) / g
               for z in [*tops, z1, z2] if z >= max(z1, z2)]
    offsets = [*np.linspace(100.0, 11000.0, 8),
               *(X * (1.0 + d) for X in special for d in (0.0, 1e-13, -1e-9, 1e-9) if X > 0.0)]
    tops = np.array(tops)
    for X in offsets:
        arc, split = record([0.0], X), record(tops, X)
        for name in ("travel_time", "ray_parameter"):
            dv, dg, dz = np.zeros((3, len(tops)))
            dv[split.vp_layer_indices] = getattr(split, f"d{name}_dvp")
            dg[split.vp_layer_indices] = getattr(split, f"d{name}_dvp_gradient")
            dz[split.interface_indices] = getattr(split, f"d{name}_dinterface_depths")
            scale = np.sum(np.abs(dv))
            assert abs(np.sum(dv) - getattr(arc, f"d{name}_dvp")[0]) < 1e-10 * scale
            assert (abs(np.sum(dg + tops * dv) - getattr(arc, f"d{name}_dvp_gradient")[0])
                    < 1e-10 * np.sum(np.abs(dg) + tops * np.abs(dv)))
            assert np.max(np.abs(dz + g * dv)[1:]) < 1e-12 * scale
            for end in ("source", "receiver"):
                np.testing.assert_allclose(getattr(split, f"d{name}_d{end}"),
                                           getattr(arc, f"d{name}_d{end}"), rtol=1e-10,
                                           atol=1e-10 * g * scale)


def test_sensitivities_continue_across_the_junction():
    """The derivatives before, at and after X_inf, where dX/dp changes its sign at infinity.

    There, the ray is horizontal at the source, and p = 1/v depends only on
    the velocity v = V + g (z - D) at the source, 50 m below the layer top.
    """
    branch = direct_branches(ModelArrays.from_dataframe(FANG_CHEN), 450.0, 0.0, "P")[0]
    x_inf = branch.pieces()[0][2]
    before, at, after = (
        _trace([0.0, 0.0, 450.0], [X, 0.0, 0.0], FANG_CHEN,
               requested=["travel_times", "sensitivities"]).sensitivities[0]
        for X in (x_inf * (1.0 - 1e-9), x_inf, x_inf * (1.0 + 1e-9)))
    assert before.doffset_dray_parameter > 0.0 > after.doffset_dray_parameter
    dp_dv = -1.0 / (2850.0 + 1.5 * 50.0) ** 2
    for record in (before, at, after):
        np.testing.assert_array_equal(record.vp_layer_indices, [0, 1, 2, 3, 4])
        np.testing.assert_array_equal(record.interface_indices, [1, 2, 3, 4])
        for name, value in (
            ("dvp", [0.0, 0.0, 0.0, 0.0, dp_dv]),
            ("dvp_gradient", [0.0, 0.0, 0.0, 0.0, 50.0 * dp_dv]),
            ("dinterface_depths", [0.0, 0.0, 0.0, -1.5 * dp_dv]),
            ("dsource", [0.0, 0.0, 1.5 * dp_dv]), ("dreceiver", [0.0, 0.0, 0.0]),
        ):
            np.testing.assert_allclose(getattr(record, f"dray_parameter_{name}"), value,
                                       rtol=1e-7, atol=-1e-7 * dp_dv)
            np.testing.assert_allclose(getattr(record, f"dtravel_time_{name}"),
                                       getattr(at, f"dtravel_time_{name}"), rtol=1e-7, atol=1e-12)


def test_sensitivities_at_a_fold():
    """At a fold, dX/dp is zero and the record is invalid; 1 mm from it, the record is accurate."""
    branch = direct_branches(ModelArrays.from_dataframe(TRIPLICATION), 0.0, 0.0, "P")[0]
    (_, _, _, x_far), (_, _, _, x_near), _ = branch.pieces()
    for x_fold, inside in ((x_far, -1e-3), (x_near, 1e-3)):
        at_fold = _all_rays([0.0, 0.0, 0.0], [x_fold, 0.0, 0.0], TRIPLICATION,
                            requested=["travel_times", "sensitivities"])
        invalid = [record for record in at_fold.sensitivities if not record.valid]
        assert len(invalid) == 1 and "fold" in invalid[0].reason
        near_fold = _all_rays([0.0, 0.0, 0.0], [x_fold + inside, 0.0, 0.0], TRIPLICATION,
                              requested=["ray_parameters", "travel_times", "diagnostics",
                                         "sensitivities"])
        pair = [k for k, d in enumerate(near_fold.diagnostics)
                if abs(d.branch_edge_distance - 1e-3) < 1e-6]
        assert len(pair) == 2
        for k in pair:
            # The ray goes down through 1000 m at 2000 m/s, turns, and comes up.
            p, record = near_fold.ray_parameters[k], near_fold.sensitivities[k]
            c, c_e = math.sqrt(1.0 - (2000.0 * p) ** 2), math.sqrt(1.0 - (2300.0 * p) ** 2)
            x_p = 2.0 * 1000.0 * 2000.0 / c ** 3 - 2.0 / (3.0 * p ** 2 * c_e)
            assert record.valid
            assert record.dtravel_time_dvp[0] == pytest.approx(-1.0 / (2000.0 * c), rel=1e-12)
            assert record.dray_parameter_dvp[0] == pytest.approx(-2000.0 * p / (c ** 3 * x_p),
                                                                 rel=1e-9)


def test_all_rays_need_finite_coordinates():
    with pytest.raises(ValueError, match="finite"):
        laytracer.trace_all_direct_rays([0.0, 0.0, np.nan], [1000.0, 0.0, 0.0], TRANSITION)


@pytest.mark.parametrize("below", [True, False], ids=["below", "above"])
@pytest.mark.parametrize("seed", range(3))
def test_line_split_with_rounded_velocities_has_no_edge(seed, below):
    """A jump of one rounding unit at a cut is not an edge."""
    rng = np.random.default_rng(seed)
    for _ in range(40):
        v0, g = rng.uniform(1500.0, 2500.0), rng.uniform(0.3, 0.9)
        cuts = np.sort(rng.uniform(300.0, 2500.0, 3))
        z1, z2, offset = rng.uniform(0.0, 300.0), rng.uniform(0.0, 300.0), rng.uniform(1500.0, 9000.0)
        if not below:       # the model turned upside down
            v0, g, cuts, z1, z2 = v0 + 3000.0 * g, -g, 3000.0 - cuts[::-1], 3000.0 - z1, 3000.0 - z2
        split = _model([0.0, *cuts], [v0, *(v0 + g * cuts)], [g] * 4)
        whole, parts = (
            _trace([0.0, 0.0, z1], [offset, 0.0, z2], model, requested=ALL_OUTPUTS + ["sensitivities"])
            for model in (_model([0.0], [v0], [g]), split)
        )
        assert math.isinf(parts.diagnostics[0].branch_edge_distance)
        assert parts.kmah_indices[0] == 0 and parts.diagnostics[0].n_rays == 1
        for name in ("travel_times", "ray_parameters", "spreading", "doffset_dray_parameter"):
            np.testing.assert_allclose(getattr(parts, name), getattr(whole, name), rtol=1e-9)
        np.testing.assert_allclose(parts.sensitivities[0].dtravel_time_dsource,
                                   whole.sensitivities[0].dtravel_time_dsource, rtol=1e-9, atol=1e-15)


@pytest.mark.parametrize("offset", [5000.0, 6000.0])
def test_line_split_with_rounded_velocities_has_no_fold(offset):
    """The cuts do not change the edges of a branch that runs backward."""
    whole, parts = (
        _all_rays([0.0, 0.0, 50.0], [offset, 0.0, 0.0], _model(*columns)) for columns in (
            ([0, 1000, 1400], [2000, 2300, 3200], [0.3, 1.7, 0.3]),
            ([0, 1000, 1018, 1054, 1400], [2000, 2300, 2300 + 1.7 * 18, 2300 + 1.7 * 54, 3200],
             [0.3, 1.7, 1.7, 1.7, 0.3]),
        )
    )
    assert parts.kmah_indices.tolist() == whole.kmah_indices.tolist() and whole.kmah_indices.any()
    np.testing.assert_allclose([d.branch_edge_distance for d in parts.diagnostics],
                               [d.branch_edge_distance for d in whole.diagnostics], rtol=1e-6)


def test_caches_of_the_model_have_a_limit(monkeypatch):
    """Old depth pairs are dropped, also with several threads, and the rays do not change."""
    monkeypatch.setattr(turning, "_CACHE_BYTES", 0)         # leaves the smallest size, 64 pairs
    receivers = np.column_stack([np.linspace(900.0, 2300.0, 300), np.zeros(300),
                                 np.linspace(0.0, 90.0, 300)])
    expected = _trace([0.0, 0.0, 10.0], receivers, FANG_CHEN)
    model = ModelArrays.from_dataframe(FANG_CHEN)
    for z in receivers[:, 2]:
        direct_branches(model, 10.0, z, "P")
    assert len(model._turning_branches) == 64
    threads = _trace([0.0, 0.0, 10.0], receivers, FANG_CHEN, n_jobs=4, backend="threading",
                     sequential_limit=0, rays_per_chunk=20)
    np.testing.assert_array_equal(threads.travel_times, expected.travel_times)
