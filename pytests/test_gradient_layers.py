r"""Tests of layers with a linear velocity gradient against closed-form solutions."""

import decimal
import math

import numpy as np
import pandas as pd
import pytest

import laytracer
from laytracer.solver import _gradient_leg_times, _gradient_offset_terms

V0, G = 2000.0, 0.8
ALL_RAY_OUTPUTS = [
    "travel_times", "rays", "ray_parameters", "tstar", "spreading", "trans_product",
    "complex_coefficient_product", "diagnostics", "sensitivities", "doffset_dray_parameter",
    "endpoint_cosines", "wavefront_curvatures", "endpoint_directions",
]


def _linear_model(tops, g=G):
    """The medium v = V0 + g z, split into layers with the tops *tops*."""
    vp = [V0 + g * depth for depth in tops]
    n = len(tops)
    return pd.DataFrame({
        "Depth": tops, "Vp": vp, "Vs": [v / 1.8 for v in vp], "Rho": [2300.0] * n,
        "Qp": [100.0] * n, "Qs": [50.0] * n, "dVp_dz": [g] * n, "dVs_dz": [g / 1.8] * n,
    })


def _fang_chen_figure9():
    """The model of Figure 9 of Fang and Chen (2019), with a half-space at 500 m."""
    model = pd.DataFrame({
        "Depth": [0.0, 100.0, 200.0, 300.0, 400.0, 500.0],
        "Vp": [1800.0, 2400.0, 2600.0, 2700.0, 2850.0, 2000.0],
        "Rho": [2500.0] * 6,
        "Qp": [100.0] * 6,
        "Qs": [50.0] * 6,
        "dVp_dz": [4.0, 0.0, 1.0, 0.0, 1.5, 0.0],
    })
    model["Vs"] = model["Vp"] / 1.732
    model["dVs_dz"] = model["dVp_dz"] / 1.732
    return model


def _fast_lid():
    """Gradient layers above and below a fast constant layer between 150 and 400 m."""
    return pd.DataFrame({
        "Depth": [0.0, 150.0, 400.0, 900.0],
        "Vp": [1800.0, 3000.0, 2000.0, 3500.0],
        "Vs": [800.0, 1700.0, 1100.0, 2000.0],
        "Rho": [2000.0, 2400.0, 2200.0, 2500.0],
        "Qp": [80.0, 200.0, 100.0, 300.0],
        "Qs": [40.0, 100.0, 50.0, 150.0],
        "dVp_dz": [1.0, 0.0, 1.4, 0.0],
        "dVs_dz": [0.5, 0.0, 0.6, 0.0],
    })


def _trace(source, receiver, model, **kw):
    kw.setdefault("verbose", False)
    kw.setdefault("tol", 1e-11)
    kw.setdefault("requested", ALL_RAY_OUTPUTS)
    return laytracer.trace_rays(
        np.asarray(source, dtype=float), np.asarray(receiver, dtype=float), model, **kw
    )


def _acosh_time(X, z1, z2, g=G):
    """Exact time between two points of the medium v = V0 + g z."""
    v1, v2 = V0 + g * z1, V0 + g * z2
    return math.acosh(1.0 + g * g * (X * X + (z2 - z1) ** 2) / (2.0 * v1 * v2)) / g


def _relative(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.max(np.abs(a - b) / np.abs(b)))


# -- Model input --------------------------------------------------------------

def test_zero_gradients_give_identical_results():
    """Gradient columns with zeros only give the results of the model without them."""
    model = pd.DataFrame({
        "Depth": [0.0, 200.0, 500.0],
        "Vp": [2000.0, 2600.0, 3400.0],
        "Vs": [1000.0, 1400.0, 1900.0],
        "Rho": [2100.0, 2300.0, 2500.0],
        "Qp": [80.0, 150.0, 300.0],
        "Qs": [40.0, 75.0, 150.0],
    })
    zero = model.assign(dVp_dz=0.0, dVs_dz=0.0)
    sources = np.array([[0.0, 0.0, 50.0], [0.0, 0.0, 600.0]])
    receivers = np.array([[0.0, 0.0, 600.0], [900.0, 100.0, 0.0], [700.0, 0.0, 600.0]])
    reflection = {"reflection": [(500.0, "SV")]}
    for src, rcv, kwargs in (
        (sources, receivers, {"source_phase": ["P", "SV"]}),
        (sources[0], receivers[1], reflection),             # from above
        (sources[1], receivers[[0, 2]], reflection),        # from below
    ):
        a = _trace(src, rcv, model, **kwargs)
        b = _trace(src, rcv, zero, **kwargs)
        for phase in (a if isinstance(a, dict) else {None: a}):
            ra = a[phase] if phase else a
            rb = b[phase] if phase else b
            for name in ("travel_times", "ray_parameters", "tstar", "spreading", "trans_product",
                         "complex_coefficient_product", "doffset_dray_parameter",
                         "endpoint_cosines", "wavefront_curvatures", "endpoint_directions"):
                np.testing.assert_array_equal(getattr(ra, name), getattr(rb, name))
            for path_a, path_b in zip(ra.rays, rb.rays):
                np.testing.assert_array_equal(path_a, path_b)
            for sa, sb in zip(ra.sensitivities, rb.sensitivities):
                np.testing.assert_array_equal(sa.dtravel_time_dvp, sb.dtravel_time_dvp)
                np.testing.assert_array_equal(
                    sa.dtravel_time_dinterface_depths, sb.dtravel_time_dinterface_depths
                )


def test_velocity_that_is_not_positive_raises():
    model = pd.DataFrame({
        "Depth": [0.0, 500.0], "Vp": [1500.0, 2000.0], "Vs": [800.0, 1000.0],
        "dVp_dz": [-4.0, 0.0],
    })
    with pytest.raises(ValueError, match="zero or negative"):
        _trace([0.0, 0.0, 450.0], [100.0, 0.0, 0.0], model, requested=["travel_times"])


# -- Exact solutions ----------------------------------------------------------

def test_arc_in_one_layer_matches_the_acosh_form():
    """Below and beyond the largest offset of a ray without a turning point,
    and between endpoints at one depth."""
    one = _linear_model([0.0])
    v1 = V0 + G * 1200.0
    x_inf = math.sqrt((v1 - V0) * (v1 + V0)) / G
    assert x_inf == pytest.approx(2727.6, abs=0.05)

    cases = [(1200.0, 0.0, X) for X in (1.0, 500.0, 2000.0, 2727.0, 3000.0, 6000.0)]
    cases += [(500.0, 500.0, 800.0), (500.0, 500.0, 5000.0)]
    for z1, z2, X in cases:
        result = _trace([0.0, 0.0, z1], [X, 0.0, z2], one)
        assert result.diagnostics[0].method == "arc"
        assert _relative(result.travel_times[0], _acosh_time(X, z1, z2)) < 1e-13
        # The wavefront of a point source in a constant gradient is a sphere.
        curvatures = result.wavefront_curvatures[0]
        np.testing.assert_allclose(curvatures[:, 0], curvatures[:, 1], rtol=1e-13)
        # L = r sqrt(v1 v2 + g^2 r^2 / 4)
        r = math.hypot(X, z2 - z1)
        va, vb = V0 + G * z1, V0 + G * z2
        assert _relative(result.spreading[0], r * math.sqrt(va * vb + (G * r) ** 2 / 4)) < 1e-13
        turns = X > x_inf if z1 != z2 else True
        expected = [1.0, -1.0] if turns else [-1.0, -1.0]
        np.testing.assert_array_equal(result.endpoint_directions[0], expected)
        assert (result.doffset_dray_parameter[0] < 0.0) == turns


def test_split_medium_matches_one_layer():
    """Rays without a turning point from the q-solver equal the closed-form arcs."""
    one = _linear_model([0.0])
    split = _linear_model([0.0, 1500.0, 2600.0])
    for z1, z2 in ((3000.0, 100.0), (2000.0, 0.0), (0.0, 3500.0)):
        for X in (1e-3, 1.0, 100.0, 1000.0, 2000.0, 3000.0):
            a = _trace([0.0, 0.0, z1], [X, 0.0, z2], one)
            b = _trace([0.0, 0.0, z1], [X, 0.0, z2], split)
            assert a.diagnostics[0].method == "arc"
            assert b.diagnostics[0].method == "q_newton"
            for name in ("travel_times", "ray_parameters", "tstar", "spreading",
                         "doffset_dray_parameter", "endpoint_cosines", "wavefront_curvatures"):
                assert _relative(getattr(b, name), getattr(a, name)) < 1e-13, (z1, X, name)
            np.testing.assert_array_equal(b.endpoint_directions, a.endpoint_directions)


def test_vertical_ray_has_the_logarithmic_time():
    one = _linear_model([0.0])
    result = _trace([0.0, 0.0, 300.0], [0.0, 0.0, 1700.0], one)
    va, vb = V0 + G * 300.0, V0 + G * 1700.0
    assert _relative(result.travel_times[0], math.log(vb / va) / G) < 1e-14
    assert _relative(result.doffset_dray_parameter[0], 1400.0 * (va + vb) / 2.0) < 1e-14
    np.testing.assert_array_equal(result.endpoint_directions[0], [1.0, 1.0])


@pytest.mark.parametrize("g", [1.0, 1e-3, 1e-6, 1e-9, 1e-12])
def test_leg_forms_keep_full_precision_for_small_gradients(g):
    """Without a division by g, the leg forms keep full precision as g -> 0."""
    h, va = 100.0, 3000.0
    vb = va + g * h
    p = 0.7 / vb
    with decimal.localcontext() as ctx:
        ctx.prec = 60
        D = decimal.Decimal
        dh, dva, dvb, dp = D(h), D(va), D(vb), D(p)
        dg = (dvb - dva) / dh
        dca = (1 - dp * dp * dva * dva).sqrt()
        dcb = (1 - dp * dp * dvb * dvb).sqrt()
        time_ref = ((dvb * (1 + dca)) / (dva * (1 + dcb))).ln() / dg
        tau_ref = time_ref - dp * dp * dh * (dva + dvb) / (dca + dcb)
        ca, cb, g_leg = float(dca), float(dcb), float(dg)

        time, tau = _gradient_leg_times(
            np.array([h]), np.array([va]), np.array([vb]), np.array([g_leg]),
            np.array([ca]), np.array([cb]),
        )
        assert abs(D(float(time[0])) / time_ref - 1) < D("4.5e-16")
        assert abs(D(float(tau[0])) / tau_ref - 1) < D("4.5e-16")

        # The offset in q, with the inputs of the solver.
        vmax = vb
        q = p * vmax / math.sqrt((1.0 - p * vmax) * (1.0 + p * vmax))
        la, lb = va / vmax, 1.0
        sa, sb = (1.0 - la) * (1.0 + la), 0.0
        x = _gradient_offset_terms(q, np.array([h]), np.array([la]), np.array([lb]),
                                   np.array([sa]), np.array([sb]))
        dq = D(q)
        x_ref = dq * dh * (D(la) + D(lb)) / ((1 + D(sa) * dq * dq).sqrt() + 1)
        assert abs(D(x) / x_ref - 1) < D("4.5e-16")


def test_thin_layers_converge_as_dz_squared():
    """Thin constant layers approach the gradient result at the rate dz^2."""
    exact = _linear_model([0.0])
    offsets = np.array([500.0, 1500.0, 2500.0])
    receivers = np.column_stack([offsets, np.zeros(3), np.zeros(3)])
    reference = _trace([0.0, 0.0, 1200.0], receivers, exact).travel_times
    errors = []
    for dz in (20.0, 10.0, 5.0):
        thin = laytracer.model.discretize_gradient_layer(
            0.0, 1300.0, lambda z: V0 + G * z, dz=dz
        )
        result = laytracer.trace_rays(
            np.array([0.0, 0.0, 1200.0]), receivers, thin, verbose=False, tol=1e-11
        )
        errors.append(np.abs(result.travel_times - reference))
    ratios = np.array(errors[:-1]) / np.array(errors[1:])
    assert np.all((ratios > 3.5) & (ratios < 4.5)), ratios


def test_head_wave_with_gradient_legs_matches_the_closed_form():
    r"""T = X/v_n + sum of the intercept times of the legs, from Equations
    (A1) and (A2) of Fang and Chen (2019)."""
    model = _fast_lid()

    def intercept(z_a, z_b, v_top, g, v_n):
        va, vb = v_top + g * z_a, v_top + g * z_b
        p = 1.0 / v_n
        ca, cb = math.sqrt(1 - (p * va) ** 2), math.sqrt(1 - (p * vb) ** 2)
        time = math.log(vb * (1 + ca) / (va * (1 + cb))) / g
        offset = (ca - cb) / (p * g)
        return time - p * offset, offset

    # Endpoints above the fast layer: legs in v = 1800 + z.
    X = 1500.0
    tau_s, x_s = intercept(20.0, 150.0, 1800.0, 1.0, 3000.0)
    tau_r, x_r = intercept(80.0, 150.0, 1800.0, 1.0, 3000.0)
    result = _trace([0.0, 0.0, 20.0], [X, 0.0, 80.0], model,
                    itinerary=laytracer.RayItinerary("P", (laytracer.Interaction(150.0, "head", "P"),)))
    assert _relative(result.travel_times[0], X / 3000.0 + tau_s + tau_r) < 1e-13
    np.testing.assert_array_equal(result.endpoint_directions[0], [1.0, -1.0])
    short = _trace([0.0, 0.0, 20.0], [0.99 * (x_s + x_r), 0.0, 80.0], model,
                   itinerary=laytracer.RayItinerary("P", (laytracer.Interaction(150.0, "head", "P"),)))
    assert np.isnan(short.travel_times[0])

    # Endpoints below it: legs in v = 2000 + 1.4 (z - 400), up to the bottom of the lid.
    X = 2500.0
    tau_s, _ = intercept(0.0, 400.0, 2000.0, 1.4, 3000.0)
    tau_r, _ = intercept(0.0, 200.0, 2000.0, 1.4, 3000.0)
    result = _trace([0.0, 0.0, 800.0], [X, 0.0, 600.0], model,
                    itinerary=laytracer.RayItinerary("P", (laytracer.Interaction(400.0, "head", "P"),)))
    assert _relative(result.travel_times[0], X / 3000.0 + tau_s + tau_r) < 1e-13
    np.testing.assert_array_equal(result.endpoint_directions[0], [-1.0, 1.0])


def test_continuous_interfaces_transmit_fully():
    """The coefficients use the velocities on the two sides of each interface."""
    model = pd.DataFrame({
        "Depth": [0.0, 300.0, 700.0], "Vp": [2000.0, 2300.0, 2700.0],
        "Vs": [1000.0, 1150.0, 1350.0], "Rho": [2200.0] * 3,
        "dVp_dz": [1.0, 1.0, 0.0], "dVs_dz": [0.5, 0.5, 0.0],
    })
    result = _trace([0.0, 0.0, 50.0], [[800.0, 0.0, 650.0], [400.0, 0.0, 900.0]], model,
                    requested=["travel_times", "trans_product", "complex_coefficient_product"])
    np.testing.assert_allclose(result.trans_product, 1.0, rtol=1e-14)
    np.testing.assert_allclose(result.complex_coefficient_product, 1.0, rtol=1e-14)


# -- No ray -------------------------------------------------------------------

def test_itineraries_without_a_ray_give_nan_and_a_reason():
    # Fang and Chen's model has gaps between the branches of the direct wave,
    # where no ray of the direct wave exists, also no turning ray (#29).
    cases = [
        # Beyond the largest offset of the ray without a turning point, and
        # beyond the end of the branch that turns in the layer 400-500 m.
        (_fang_chen_figure9(), [0.0, 0.0, 450.0], [2000.0, 0.0, 0.0], {}, "largest offset"),
        # An arc that would turn below its layer, in the gap 617.7-715.5 m.
        (_fang_chen_figure9(), [0.0, 0.0, 10.0], [650.0, 0.0, 0.0], {}, "turns outside"),
        # The reflection at 500 m of Fang and Chen's model exists up to 2479.2 m.
        (_fang_chen_figure9(), [0.0, 0.0, 10.0], [2479.3, 0.0, 0.0],
         {"reflection": [(500.0, "P")]}, "2479.165"),
    ]
    for model, source, receiver, kwargs, reason in cases:
        result = _trace(source, receiver, model, **kwargs)
        assert np.isnan(result.travel_times[0])
        assert result.rays[0].shape == (0, 3)
        for name in ("ray_parameters", "tstar", "spreading", "trans_product",
                     "doffset_dray_parameter", "endpoint_cosines", "wavefront_curvatures",
                     "endpoint_directions"):
            assert np.all(np.isnan(getattr(result, name)[0])), name
        assert not result.diagnostics[0].converged
        assert reason in result.diagnostics[0].failure_reason
        assert not result.sensitivities[0].valid
        assert result.sensitivities[0].reason == result.diagnostics[0].failure_reason

    exists = _trace([0.0, 0.0, 10.0], [2479.1, 0.0, 0.0], _fang_chen_figure9(),
                    reflection=[(500.0, "P")])
    assert np.isfinite(exists.travel_times[0])


def test_restricted_modes_raise_value_error():
    model = _fang_chen_figure9()
    source, receiver = np.array([0.0, 0.0, 10.0]), np.array([1000.0, 0.0, 0.0])
    # Below 400 m the velocity increases away from the interface (#29).
    with pytest.raises(ValueError, match="increases away"):
        _trace(source, receiver, model,
               itinerary=laytracer.RayItinerary("P", (laytracer.Interaction(400.0, "head", "P"),)))
    with pytest.raises(ValueError, match="gradients"):
        laytracer.TravelTimeApproximator.fit(
            source, receiver, model, source_max_distance=None, receiver_max_distance=None
        )


# -- Symmetry, paths and wavefronts --------------------------------------------

@pytest.mark.parametrize(
    "receiver, kwargs",
    [([700.0, 0.0, 250.0], {}), ([700.0, 0.0, 250.0], {"source_phase": "SV"}),
     ([1700.0, 0.0, 30.0], {"reflection": [(500.0, "P")]})],
    ids=["direct_P", "direct_SV", "reflection"],
)
def test_reciprocity(receiver, kwargs):
    model = _fang_chen_figure9()
    source = [0.0, 0.0, 10.0]
    forward = _trace(source, receiver, model, **kwargs)
    backward = _trace(receiver, source, model, **kwargs)
    assert np.isfinite(forward.travel_times[0])
    for name in ("travel_times", "ray_parameters", "tstar", "spreading", "doffset_dray_parameter"):
        assert _relative(getattr(backward, name), getattr(forward, name)) < 1e-12, name


def test_path_follows_the_end_tangents_and_directions():
    one = _linear_model([0.0])
    split = _linear_model([0.0, 600.0, 1500.0, 2600.0])
    cases = [(one, 1200.0, 0.0, 2000.0), (one, 1200.0, 0.0, 4000.0), (one, 500.0, 500.0, 800.0),
             (split, 2000.0, 0.0, 2500.0), (split, 100.0, 2000.0, 1500.0)]
    for model, z1, z2, X in cases:
        result = _trace([0.0, 0.0, z1], [X, 0.0, z2], model)
        path, p = result.rays[0], result.ray_parameters[0]
        np.testing.assert_allclose(path[0], [0.0, 0.0, z1], atol=1e-9)
        np.testing.assert_allclose(path[-1], [X, 0.0, z2], atol=1e-9)
        ends = ((path[0], path[1], V0 + G * z1, 0), (path[-2], path[-1], V0 + G * z2, 1))
        for start, end, v, k in ends:
            chord = end - start
            direction = result.endpoint_directions[0][k]
            cosine = result.endpoint_cosines[0][k]
            tangent = math.atan2(p * v, direction * cosine)
            assert abs(math.atan2(chord[0], chord[2]) - tangent) < 1e-4
            assert np.sign(chord[2]) == direction


def test_curvatures_are_equal_in_a_constant_gradient_up_to_grazing():
    """kappa_in = kappa_out at both endpoints, from the rearranged kappa_in."""
    split = _linear_model([0.0, 600.0, 1500.0, 2600.0])
    v_s = V0 + G * 2000.0
    x_inf = math.sqrt((v_s - V0) * (v_s + V0)) / G
    for fraction in (0.5, 0.999, 1.0 - 1e-6, 1.0 - 1e-12):
        result = _trace([0.0, 0.0, 2000.0], [fraction * x_inf, 0.0, 0.0], split)
        curvatures = result.wavefront_curvatures[0]
        np.testing.assert_allclose(curvatures[:, 0], curvatures[:, 1], rtol=1e-12)


def test_endpoint_directions_without_gradients():
    model = pd.DataFrame({
        "Depth": [0.0, 500.0], "Vp": [2000.0, 4000.0], "Vs": [1100.0, 2200.0],
        "Rho": [2000.0, 2400.0],
    })
    request = ["travel_times", "endpoint_directions"]
    down = _trace([0.0, 0.0, 10.0], [300.0, 0.0, 700.0], model, requested=request)
    up = _trace([0.0, 0.0, 700.0], [300.0, 0.0, 10.0], model, requested=request)
    flat = _trace([0.0, 0.0, 100.0], [300.0, 0.0, 100.0], model, requested=request)
    reflected = _trace([0.0, 0.0, 10.0], [300.0, 0.0, 20.0], model, requested=request,
                       reflection=[(500.0, "P")])
    head = _trace([0.0, 0.0, 500.0], [3000.0, 0.0, 20.0], model, requested=request,
                  itinerary=laytracer.RayItinerary("P", (laytracer.Interaction(500.0, "head", "P"),)))
    np.testing.assert_array_equal(down.endpoint_directions[0], [1.0, 1.0])
    np.testing.assert_array_equal(up.endpoint_directions[0], [-1.0, -1.0])
    np.testing.assert_array_equal(flat.endpoint_directions[0], [0.0, 0.0])
    np.testing.assert_array_equal(reflected.endpoint_directions[0], [1.0, -1.0])
    np.testing.assert_array_equal(head.endpoint_directions[0], [0.0, -1.0])


# -- Sensitivities --------------------------------------------------------------

def _central_difference_check(model, source, receiver, kwargs, skip=()):
    """Compare every derivative of the sensitivity record with central differences."""
    base = _trace(source, receiver, model, **kwargs)
    record = base.sensitivities[0]
    assert record.valid, record.reason

    def times(frame, src, rcv, kw):
        result = _trace(src, rcv, frame, requested=["travel_times", "ray_parameters"], **kw)
        return result.travel_times[0], result.ray_parameters[0]

    def moved(column, row, step):
        frame = model.copy()
        frame.loc[row, column] += step
        kw = dict(kwargs)
        if column == "Depth":
            old = float(model.loc[row, "Depth"])
            if "reflection" in kw:
                kw["reflection"] = [(d + step if d == old else d, ph) for d, ph in kw["reflection"]]
            if "itinerary" in kw:
                kw["itinerary"] = laytracer.RayItinerary(kw["itinerary"].source_phase, tuple(
                    laytracer.Interaction(i.depth + step if i.depth == old else i.depth,
                                          i.kind, i.outgoing_phase)
                    for i in kw["itinerary"].interactions))
        return times(frame, source, receiver, kw)

    def check(analytic_time, analytic_parameter, plus, minus, step, label):
        fd_time = (plus[0] - minus[0]) / (2.0 * step)
        fd_parameter = (plus[1] - minus[1]) / (2.0 * step)
        assert analytic_time == pytest.approx(fd_time, rel=1e-6, abs=1e-12), label
        assert analytic_parameter == pytest.approx(fd_parameter, rel=1e-6, abs=1e-15), label

    fields = (
        ("Vp", "vp_layer_indices", "dtravel_time_dvp", "dray_parameter_dvp", 1e-3),
        ("Vs", "vs_layer_indices", "dtravel_time_dvs", "dray_parameter_dvs", 1e-3),
        ("dVp_dz", "vp_layer_indices", "dtravel_time_dvp_gradient", "dray_parameter_dvp_gradient", 1e-6),
        ("dVs_dz", "vs_layer_indices", "dtravel_time_dvs_gradient", "dray_parameter_dvs_gradient", 1e-6),
    )
    for column, indices, time_field, parameter_field, step in fields:
        for j, row in enumerate(getattr(record, indices)):
            if (column, row) in skip:
                continue
            check(getattr(record, time_field)[j], getattr(record, parameter_field)[j],
                  moved(column, row, step), moved(column, row, -step), step, (column, row))
    for j, row in enumerate(record.interface_indices):
        check(record.dtravel_time_dinterface_depths[j], record.dray_parameter_dinterface_depths[j],
              moved("Depth", row, 1e-3), moved("Depth", row, -1e-3), 1e-3, ("Depth", row))
    for point, time_field, parameter_field in (
        (0, record.dtravel_time_dsource, record.dray_parameter_dsource),
        (1, record.dtravel_time_dreceiver, record.dray_parameter_dreceiver),
    ):
        for axis in range(3):
            shifted = []
            for step in (1e-3, -1e-3):
                ends = [np.array(source, dtype=float), np.array(receiver, dtype=float)]
                ends[point][axis] += step
                shifted.append(times(model, ends[0], ends[1], kwargs))
            check(time_field[axis], parameter_field[axis], shifted[0], shifted[1], 1e-3,
                  (point, axis))


SENSITIVITY_MODEL = pd.DataFrame({
    "Depth": [0.0, 150.0, 400.0, 700.0, 1000.0],
    "Vp": [1800.0, 2300.0, 2600.0, 3000.0, 3600.0],
    "Vs": [800.0, 1250.0, 1400.0, 1650.0, 2000.0],
    "Rho": [2000.0, 2200.0, 2300.0, 2400.0, 2500.0],
    "Qp": [80.0, 120.0, 150.0, 200.0, 300.0],
    "Qs": [40.0, 60.0, 75.0, 100.0, 150.0],
    "dVp_dz": [1.2, 0.0, 0.9, 0.5, 0.3],
    "dVs_dz": [0.7, 0.0, 0.5, 0.0, 0.2],
})


@pytest.mark.parametrize(
    "source, receiver, kwargs",
    [
        ([0.0, 0.0, 900.0], [1500.0, 300.0, 20.0], {}),
        ([0.0, 0.0, 900.0], [1200.0, 0.0, 20.0], {"source_phase": "SV"}),
        ([0.0, 0.0, 50.0], [1800.0, 0.0, 0.0], {"reflection": [(700.0, "P")]}),
        ([0.0, 0.0, 50.0], [1500.0, 0.0, 10.0], {"itinerary": laytracer.RayItinerary("P", (
            laytracer.Interaction(400.0, "transmit", "SV"),
            laytracer.Interaction(1000.0, "reflect", "SV")))}),
        ([0.0, 0.0, 450.0], [300.0, 100.0, 650.0], {}),
        # At 700 m the arc that turns in its layer arrives first; at larger
        # offsets a ray that turns below 700 m arrives earlier (#29).
        ([0.0, 0.0, 640.0], [700.0, 0.0, 600.0], {}),
        ([0.0, 0.0, 500.0], [800.0, 0.0, 500.0], {}),
        ([5.0, 5.0, 420.0], [5.0, 5.0, 690.0], {}),
    ],
    ids=["direct", "direct_S", "reflection", "conversion", "arc", "turning_arc",
         "same_depth", "vertical"],
)
def test_sensitivities_match_central_differences(source, receiver, kwargs):
    _central_difference_check(SENSITIVITY_MODEL, source, receiver, kwargs)


@pytest.mark.parametrize(
    "model, source, receiver, depth, glide",
    [
        (SENSITIVITY_MODEL, [0.0, 0.0, 20.0], [1500.0, 0.0, 80.0], 150.0, 1),
        (_fast_lid(), [0.0, 0.0, 800.0], [2500.0, 0.0, 600.0], 400.0, 1),
    ],
    ids=["legs_above", "legs_below"],
)
def test_head_wave_sensitivities_match_central_differences(model, source, receiver, depth, glide):
    """The gradient of the layer that carries the head wave cannot change: it is skipped."""
    itinerary = laytracer.RayItinerary("P", (laytracer.Interaction(depth, "head", "P"),))
    _central_difference_check(model, source, receiver, {"itinerary": itinerary},
                              skip={("dVp_dz", glide), ("dVs_dz", glide)})


def test_gradient_fields_of_a_constant_model_give_the_effect_of_a_small_gradient():
    model = SENSITIVITY_MODEL.drop(columns=["dVp_dz", "dVs_dz"])
    source, receiver = [0.0, 0.0, 900.0], [1500.0, 300.0, 20.0]
    record = _trace(source, receiver, model).sensitivities[0]
    for j, row in enumerate(record.vp_layer_indices):
        values = []
        for step in (1e-6, -1e-6):
            frame = model.assign(dVp_dz=0.0, dVs_dz=0.0)
            frame.loc[row, "dVp_dz"] = step
            result = _trace(source, receiver, frame, requested=["travel_times", "ray_parameters"])
            values.append((result.travel_times[0], result.ray_parameters[0]))
        fd_time = (values[0][0] - values[1][0]) / 2e-6
        fd_parameter = (values[0][1] - values[1][1]) / 2e-6
        assert record.dtravel_time_dvp_gradient[j] == pytest.approx(fd_time, rel=1e-6)
        assert record.dray_parameter_dvp_gradient[j] == pytest.approx(fd_parameter, rel=1e-6)


@pytest.mark.parametrize("phase, kind, out", [
    ("P", "reflect", "P"), ("SV", "reflect", "P"),
    ("P", "transmit", "SV"), ("SH", "transmit", "SH"),
])
@pytest.mark.parametrize("thickness", [0.4, 60.0])
def test_interaction_from_below_a_gradient_layer_matches_the_mirrored_model(
    thickness, phase, kind, out
):
    """In the model turned upside down, the same ray meets the interface from above."""
    edges = np.array([0.0, 200.0, 200.0 + thickness, 500.0, 700.0])
    h = np.diff(edges)
    # The thin layer has a strong gradient: 0.4 m change its velocity by 120 m/s
    columns = {"Vp": np.array([2000.0, 3500.0, 2600.0, 4000.0]),
               "Vs": np.array([1100.0, 1900.0, 1450.0, 2200.0])}
    gradients = {"Vp": np.array([0.8, 120.0 / thickness, -0.6, 0.5]),
                 "Vs": np.array([0.4, 70.0 / thickness, -0.3, 0.2])}
    rho = np.array([2000.0, 2500.0, 2250.0, 2600.0])
    model = pd.DataFrame({"Depth": edges[:-1], "Rho": rho})
    mirrored = pd.DataFrame({"Depth": edges[-1] - edges[:0:-1], "Rho": rho[::-1]})
    for name, top in columns.items():
        model[name], model[f"d{name}_dz"] = top, gradients[name]
        mirrored[name] = (top + gradients[name] * h)[::-1]
        mirrored[f"d{name}_dz"] = -gradients[name][::-1]
    z_src, z_rcv = 350.0, 400.0 if kind == "reflect" else 80.0

    def trace(model, z_src, z_rcv, row):
        itinerary = laytracer.RayItinerary(
            phase, [laytracer.Interaction(model["Depth"].iat[row], kind, out)]
        )
        return _trace(
            [0.0, 0.0, z_src], [150.0, 0.0, z_rcv], model, source_phase=phase,
            itinerary=itinerary, requested=["travel_times", "complex_coefficient_product"],
        )

    up, down = trace(model, z_src, z_rcv, 2), trace(mirrored, 700.0 - z_src, 700.0 - z_rcv, 2)
    np.testing.assert_allclose(up.travel_times, down.travel_times, rtol=1e-12)
    modulus = np.abs(down.complex_coefficient_product)
    assert modulus[0] > 0.01
    np.testing.assert_allclose(np.abs(up.complex_coefficient_product), modulus, rtol=1e-9)


@pytest.mark.parametrize("z_other", [40.0, 700.0])
@pytest.mark.parametrize("error", [np.spacing(400.0), 8e-10])
def test_endpoint_a_rounding_error_from_an_interface_of_gradient_layers(error, z_other):
    """The sensitivities are those of an endpoint on the interface, on both sides of it."""
    model = _fast_lid()
    source = [0.0, 0.0, z_other]

    def record(depth):
        return _trace(source, [250.0, 0.0, depth], model,
                      requested=["travel_times", "sensitivities"]).sensitivities[0]

    expected = record(400.0)
    for depth in (400.0 - error, 400.0 + error):
        result = record(depth)
        assert result.valid
        for name in ("vp_layer_indices", "dtravel_time_dvp", "dray_parameter_dvp",
                     "dtravel_time_dvp_gradient", "dtravel_time_dsource",
                     "dtravel_time_dreceiver", "dtravel_time_dinterface_depths"):
            np.testing.assert_allclose(getattr(result, name), getattr(expected, name),
                                       rtol=1e-9, atol=1e-15, err_msg=name)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("gradient, method", [(-1.0, "arc"), (0.0, "q_newton")])
def test_level_endpoints_on_both_sides_of_an_interface(gradient, method, reverse):
    """Rounding puts one endpoint above the interface: the ray runs in the upper layer."""
    model = pd.DataFrame({
        "Depth": [0.0, 300.0], "Vp": [3000.0, 2200.0], "Vs": [1700.0, 1250.0],
        "dVp_dz": [gradient, 0.5], "dVs_dz": [0.5 * gradient, 0.3],
    })
    above = np.nextafter(300.0, 0.0)
    names = ["travel_times", "ray_parameters", "doffset_dray_parameter", "wavefront_curvatures",
             "endpoint_directions", "turning_layers"]

    def trace(z_src, z_rcv):
        return _trace([0.0, 0.0, z_src], [300.0, 0.0, z_rcv], model,
                      requested=names + ["sensitivities", "diagnostics"])

    result = trace(above, 300.0 + 2e-10) if reverse else trace(300.0 + 2e-10, above)
    expected = trace(above, above)
    assert result.diagnostics[0].method == expected.diagnostics[0].method == method
    assert result.diagnostics[0].n_rays == expected.diagnostics[0].n_rays
    for name in names:
        np.testing.assert_allclose(getattr(result, name), getattr(expected, name),
                                   rtol=1e-11, err_msg=name)
    record, reference = result.sensitivities[0], expected.sensitivities[0]
    assert record.valid
    for name in ("vp_layer_indices", "dtravel_time_dvp", "dray_parameter_dvp",
                 "dtravel_time_dvp_gradient", "ray_parameter"):
        np.testing.assert_allclose(getattr(record, name), getattr(reference, name),
                                   rtol=1e-11, err_msg=name)


# -- Endpoints on an interface, repeated depths and fluid layers in gradient models --------

LAST_INTERACTIONS = [("reflect", "P"), ("reflect", "SV"), ("transmit", "P"), ("transmit", "SV")]


@pytest.mark.parametrize("p_gradient", [True, False])
@pytest.mark.parametrize("z_src", [450.0, 50.0], ids=["one_leg", "three_legs"])
@pytest.mark.parametrize("kind, out", LAST_INTERACTIONS)
def test_receiver_on_the_interface_of_the_last_interaction(kind, out, z_src, p_gradient):
    """The wave at the receiver is the outgoing one, with the gradient of its layer."""
    model = SENSITIVITY_MODEL if p_gradient else SENSITIVITY_MODEL.assign(dVp_dz=0.0)
    itinerary = laytracer.RayItinerary("P", [laytracer.Interaction(700.0, kind, out)])
    beyond = 700.0 + (-1e-5 if kind == "reflect" else 1e-5)
    on, off = (
        _trace([0.0, 0.0, z_src], [250.0, 0.0, z], model, itinerary=itinerary)
        for z in (700.0, beyond)
    )
    assert abs(on.trans_product[0] - 1.0) > 1e-3
    for name in ("travel_times", "trans_product", "complex_coefficient_product", "spreading",
                 "endpoint_cosines", "endpoint_directions", "wavefront_curvatures"):
        np.testing.assert_allclose(getattr(on, name), getattr(off, name), rtol=1e-6, err_msg=name)
    record, expected = on.sensitivities[0], off.sensitivities[0]
    np.testing.assert_array_equal(record.interface_indices, expected.interface_indices)
    for name in ("dtravel_time_dsource", "dtravel_time_dreceiver", "dray_parameter_dreceiver",
                 "dtravel_time_dinterface_depths", "dray_parameter_dinterface_depths"):
        desired = getattr(expected, name)
        np.testing.assert_allclose(getattr(record, name), desired, rtol=1e-5,
                                   atol=1e-7 * np.max(np.abs(desired)), err_msg=name)


@pytest.mark.parametrize("z_src, z_rcv, offset, step, turns", [
    (50.0, 700.0, 300.0, 1e-4, -1),       # the path ends above the interface at 700 m
    (900.0, 700.0, 300.0, -1e-4, -1),     # below it, in the layer whose top moves
    (700.0, 50.0, 300.0, 1e-4, -1),
    (50.0, 400.0, 2000.0, -1e-4, 2),      # turns below 400 m and comes back to it
])
def test_interface_at_the_depth_of_an_endpoint(z_src, z_rcv, offset, step, turns):
    """The end of the ray moves with the endpoint, not with the interface.

    The interface moves to the side on which the endpoint keeps its layer.
    """
    source, receiver = [0.0, 0.0, z_src], [offset, 0.0, z_rcv]
    base = _trace(source, receiver, SENSITIVITY_MODEL,
                  requested=ALL_RAY_OUTPUTS + ["turning_layers"])
    assert base.turning_layers[0] == turns
    record = base.sensitivities[0]
    derivatives = dict(zip(record.interface_indices, record.dtravel_time_dinterface_depths))
    for row in range(1, len(SENSITIVITY_MODEL)):
        moved = SENSITIVITY_MODEL.copy()
        moved.loc[row, "Depth"] += step
        change = _trace(source, receiver, moved).travel_times[0] - base.travel_times[0]
        assert derivatives.get(row, 0.0) == pytest.approx(change / step, rel=1e-4, abs=1e-10), row


@pytest.mark.parametrize("source, receiver, kwargs", [
    ([0.0, 0.0, 900.0], [600.0, 0.0, 20.0], {}),
    ([0.0, 0.0, 450.0], [2500.0, 0.0, 500.0], {"itinerary": laytracer.RayItinerary(
        "P", [laytracer.Interaction(700.0, "head", "P")])}),
    ([0.0, 0.0, 50.0], [1500.0, 0.0, 0.0], {"reflection": [(1000.0, "P")]}),
], ids=["direct", "interface_wave", "reflection"])
def test_rows_with_one_depth_share_the_derivative(source, receiver, kwargs):
    """The derivatives of the rows at a repeated depth add up to that of the single row."""
    extra = SENSITIVITY_MODEL.iloc[[2]].assign(Depth=700.0)
    double = pd.concat([SENSITIVITY_MODEL.iloc[:3], extra, SENSITIVITY_MODEL.iloc[3:]],
                       ignore_index=True)
    model = SENSITIVITY_MODEL.copy()
    model.loc[3:, ["dVp_dz", "dVs_dz"]] = 0.0          # no layer beyond carries a turning ray
    double.loc[4:, ["dVp_dz", "dVs_dz"]] = 0.0
    single, both = (
        _trace(source, receiver, m, **kwargs).sensitivities[0] for m in (model, double)
    )
    for name in ("dtravel_time_dinterface_depths", "dray_parameter_dinterface_depths"):
        expected = dict(zip(single.interface_indices, getattr(single, name)))
        actual = dict(zip(both.interface_indices, getattr(both, name)))
        pair = actual.get(3, 0.0) + actual.get(4, 0.0)
        assert pair == pytest.approx(expected[3], rel=1e-9, abs=1e-18), name


def test_ray_that_turns_between_endpoints_on_both_sides_of_the_first_row():
    """The first row is no interface: the arc across it stays one arc."""
    model = _linear_model([0.0, 5000.0])
    for source, receiver in (([0.0, 0.0, 100.0], [4000.0, 0.0, -100.0]),
                             ([0.0, 0.0, -80.0], [3000.0, 500.0, 60.0])):
        result = _trace(source, receiver, model)
        offset = math.hypot(receiver[0], receiver[1])
        exact = _acosh_time(offset, source[2], receiver[2])
        assert result.travel_times[0] == pytest.approx(exact, rel=1e-13)
        record = result.sensitivities[0]
        assert record.doffset_dray_parameter == pytest.approx(result.doffset_dray_parameter[0])
        _central_difference_check(model, source, receiver, {})


def test_refraction_list_that_the_path_does_not_cross_keeps_the_turning_rays():
    model = _linear_model([0.0, 1000.0])
    receivers = [[x, 0.0, 400.0] for x in (3000.0, 6000.0, 9000.0)]
    kw = dict(requested=["travel_times", "turning_layers", "kmah_indices", "spreading"])
    expected = _trace([0.0, 0.0, 300.0], receivers, model, **kw)
    actual = _trace([0.0, 0.0, 300.0], receivers, model, refraction=[(1000.0, "SV")], **kw)
    np.testing.assert_array_equal(expected.turning_layers, [0, 1, 1])
    for name in kw["requested"]:
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))


def test_s_wave_across_a_fluid_keeps_the_other_pairs():
    """Only the pairs on both sides of the water get NaN, with the reason."""
    model = pd.DataFrame({
        "Depth": [0.0, 1000.0, 1500.0], "Vp": [2000.0, 1500.0, 3000.0],
        "Vs": [1100.0, 0.0, 1700.0], "dVp_dz": [0.2, 0.0, 0.0], "dVs_dz": [0.1, 0.0, 0.0],
    })
    requested = ["travel_times", "rays", "diagnostics", "sensitivities"]
    with np.errstate(all="raise"):
        result = _trace([0.0, 0.0, 200.0], [[900.0, 0.0, 400.0], [900.0, 0.0, 1800.0],
                                            [900.0, 0.0, 1200.0]],
                        model, source_phase="SV", requested=requested)
        in_water = _trace([0.0, 0.0, 1200.0], [900.0, 0.0, 1200.0], model, source_phase="SV",
                          requested=requested)
    np.testing.assert_array_equal(np.isfinite(result.travel_times), [True, False, False])
    for traced, k in ((result, 1), (result, 2), (in_water, 0)):
        assert "fluid" in traced.diagnostics[k].failure_reason
        assert traced.rays[k].shape == (0, 3) and not traced.sensitivities[k].valid


def test_zero_tolerance_in_gradient_layers():
    receivers = [[x, 0.0, 20.0] for x in np.geomspace(1e-3, 300.0, 40)]
    result = _trace([0.0, 0.0, 900.0], receivers, SENSITIVITY_MODEL, tol=0.0)
    for record in result.diagnostics:
        assert record.converged and record.absolute_offset_residual <= 1e-13 * 300.0
