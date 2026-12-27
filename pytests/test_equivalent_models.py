r"""
Equivalent models: two descriptions of one medium or of one wave must agree.

The first class tests that a two-layer model with identical parameters matches the homogeneous solution.
It compares three approaches for every computed quantity
(travel time, t*, geometrical spreading, transmission coefficient, and their product):

    a) Analytical homogeneous solution (closed-form formulas)
    b) Homogeneous solution using LayTracer (single-layer model)
    c) Layered solution using LayTracer (two layers with identical parameters)

If the code is correct, all three must agree to high precision.

The tests after it compare other equivalent models (#42).
"""

import numpy as np
import pandas as pd
import pytest

import laytracer


# Model parameters (shared by all three approaches)

VP = 5000.0          # P-wave velocity  (m/s)
VS = VP / 1.732      # S-wave velocity   (m/s)
RHO = 2700.0         # density           (kg/m³)
QP = 500.0           # P-wave quality factor
QS = 250.0           # S-wave quality factor

# Geometry
SRC = np.array([0.0, 0.0, 500.0])       # source  (x, y, z) — 500 m depth
RCV = np.array([5000.0, 0.0, 2500.0])   # receiver (x, y, z) — 2500 m depth

EPIC = np.sqrt((RCV[0] - SRC[0]) ** 2 + (RCV[1] - SRC[1]) ** 2)  # 5000 m
DZ = abs(RCV[2] - SRC[2])                                          # 2000 m
DIST = np.sqrt(EPIC ** 2 + DZ ** 2)                                # ~5385 m


# Model DataFrames

def _homo_model() -> pd.DataFrame:
    """Single-layer (homogeneous) model."""
    return pd.DataFrame({
        "Depth": [0.0],
        "Vp":    [VP],
        "Vs":    [VS],
        "Rho":   [RHO],
        "Qp":    [QP],
        "Qs":    [QS],
    })


def _two_layer_identical_model() -> pd.DataFrame:
    """Two-layer model where both layers have exactly the same properties."""
    return pd.DataFrame({
        "Depth": [0.0, 1500.0],
        "Vp":    [VP, VP],
        "Vs":    [VS, VS],
        "Rho":   [RHO, RHO],
        "Qp":    [QP, QP],
        "Qs":    [QS, QS],
    })


# (a) Analytical homogeneous formulas

def _analytical_solution():
    """Closed-form quantities for a straight ray in a homogeneous medium.

    Returns
    -------
    dict with keys: travel_time, tstar, spreading, trans_product, combined
    """
    # Straight-ray distance
    R = DIST

    # Travel time
    tt = R / VP

    # t* (attenuation operator)
    tstar = tt / QP

    # Ray parameter  p = sin(θ) / V = X / (V * R)
    p = EPIC / (VP * R)

    # Geometrical spreading (relative, Červený convention used in LayTracer)
    #   For a homogeneous medium: L = R * V
    spreading = R * VP

    # Transmission coefficient product (no interfaces → 1.0)
    trans_product = 1.0

    # Combined amplitude factor  (T / L) * exp(-pi * f * tstar)
    # We store the deterministic part: trans_product / spreading
    # (frequency-dependent exp term excluded)
    combined = trans_product / spreading

    return dict(
        travel_time=tt,
        ray_parameter=p,
        tstar=tstar,
        spreading=spreading,
        trans_product=trans_product,
        combined=combined,
    )


# (b) & (c) Code-based solutions

def _run_code(vel_df: pd.DataFrame):
    """Trace one ray through *vel_df* and return the same dict as _analytical_solution."""
    result = laytracer.trace_rays(
        sources=SRC,
        receivers=RCV,
        velocity_df=vel_df,
        source_phase="P",
        requested={"travel_times", "rays", "ray_parameters", "tstar", "spreading", "trans_product"},
        transcoef_method="standard",
    )
    tt = float(result.travel_times[0])
    p = float(result.ray_parameters[0])
    tstar = float(result.tstar[0])
    spreading = float(result.spreading[0])
    trans_product = float(result.trans_product[0])
    combined = trans_product / spreading

    return dict(
        travel_time=tt,
        ray_parameter=p,
        tstar=tstar,
        spreading=spreading,
        trans_product=trans_product,
        combined=combined,
    )


# =====================================================================================================================================================================================================================
#  Test class
# =====================================================================================================================================================================================================================

class TestHomogeneousEquivalence:
    """All three approaches must agree on every computed quantity."""

    # fixtures

    @pytest.fixture(scope="class")
    @classmethod
    def analytical(cls):
        return _analytical_solution()

    @pytest.fixture(scope="class")
    @classmethod
    def homo_code(cls):
        return _run_code(_homo_model())

    @pytest.fixture(scope="class")
    @classmethod
    def layered_code(cls):
        return _run_code(_two_layer_identical_model())

    # travel time

    def test_travel_time_analytical_vs_homo(self, analytical, homo_code):
        """(a) vs (b): travel time."""
        assert homo_code["travel_time"] == pytest.approx(
            analytical["travel_time"], rel=1e-6
        )

    def test_travel_time_analytical_vs_layered(self, analytical, layered_code):
        """(a) vs (c): travel time."""
        assert layered_code["travel_time"] == pytest.approx(
            analytical["travel_time"], rel=1e-6
        )

    def test_travel_time_homo_vs_layered(self, homo_code, layered_code):
        """(b) vs (c): travel time."""
        assert layered_code["travel_time"] == pytest.approx(
            homo_code["travel_time"], rel=1e-6
        )

    # ray parameter 

    def test_ray_parameter_analytical_vs_homo(self, analytical, homo_code):
        """(a) vs (b): ray parameter."""
        assert homo_code["ray_parameter"] == pytest.approx(
            analytical["ray_parameter"], rel=1e-6
        )

    def test_ray_parameter_analytical_vs_layered(self, analytical, layered_code):
        """(a) vs (c): ray parameter."""
        assert layered_code["ray_parameter"] == pytest.approx(
            analytical["ray_parameter"], rel=1e-6
        )

    # t*

    def test_tstar_analytical_vs_homo(self, analytical, homo_code):
        """(a) vs (b): t*."""
        assert homo_code["tstar"] == pytest.approx(
            analytical["tstar"], rel=1e-6
        )

    def test_tstar_analytical_vs_layered(self, analytical, layered_code):
        """(a) vs (c): t*."""
        assert layered_code["tstar"] == pytest.approx(
            analytical["tstar"], rel=1e-6
        )

    def test_tstar_homo_vs_layered(self, homo_code, layered_code):
        """(b) vs (c): t*."""
        assert layered_code["tstar"] == pytest.approx(
            homo_code["tstar"], rel=1e-6
        )

    # geometrical spreading

    def test_spreading_analytical_vs_homo(self, analytical, homo_code):
        """(a) vs (b): geometrical spreading."""
        assert homo_code["spreading"] == pytest.approx(
            analytical["spreading"], rel=1e-6
        )

    def test_spreading_analytical_vs_layered(self, analytical, layered_code):
        """(a) vs (c): geometrical spreading."""
        assert layered_code["spreading"] == pytest.approx(
            analytical["spreading"], rel=1e-6
        )

    def test_spreading_homo_vs_layered(self, homo_code, layered_code):
        """(b) vs (c): geometrical spreading."""
        assert layered_code["spreading"] == pytest.approx(
            homo_code["spreading"], rel=1e-6
        )

    # transmission coefficient product

    def test_trans_product_analytical_vs_homo(self, analytical, homo_code):
        """(a) vs (b): transmission coefficient product."""
        assert homo_code["trans_product"] == pytest.approx(
            analytical["trans_product"], rel=1e-6
        )

    def test_trans_product_analytical_vs_layered(self, analytical, layered_code):
        """(a) vs (c): transmission coefficient product = 1.0 (identical layers)."""
        assert layered_code["trans_product"] == pytest.approx(
            analytical["trans_product"], rel=1e-6
        )

    def test_trans_product_homo_vs_layered(self, homo_code, layered_code):
        """(b) vs (c): transmission coefficient product."""
        assert layered_code["trans_product"] == pytest.approx(
            homo_code["trans_product"], rel=1e-6
        )

    # combined amplitude factor (T / L)

    def test_combined_analytical_vs_homo(self, analytical, homo_code):
        """(a) vs (b): combined deterministic amplitude factor."""
        assert homo_code["combined"] == pytest.approx(
            analytical["combined"], rel=1e-6
        )

    def test_combined_analytical_vs_layered(self, analytical, layered_code):
        """(a) vs (c): combined deterministic amplitude factor."""
        assert layered_code["combined"] == pytest.approx(
            analytical["combined"], rel=1e-6
        )

    def test_combined_homo_vs_layered(self, homo_code, layered_code):
        """(b) vs (c): combined deterministic amplitude factor."""
        assert layered_code["combined"] == pytest.approx(
            homo_code["combined"], rel=1e-6
        )

    # summary print (always runs last)

    def test_zz_summary(self, analytical, homo_code, layered_code):
        """Print a comparison table (always passes)."""
        keys = ["travel_time", "ray_parameter", "tstar",
                "spreading", "trans_product", "combined"]
        header = f"{'Quantity':<20s} {'Analytical':>14s} {'Homo code':>14s} {'Layered code':>14s}"
        sep = "-" * len(header)
        lines = [sep, header, sep]
        for k in keys:
            lines.append(
                f"{k:<20s} {analytical[k]:>14.8g} {homo_code[k]:>14.8g} {layered_code[k]:>14.8g}"
            )
        lines.append(sep)
        print("\n" + "\n".join(lines))


# =====================================================================================================================================================================================================================
#  Other equivalent models (#42)
# =====================================================================================================================================================================================================================

STACK = pd.DataFrame({
    "Depth": [0.0, 500.0, 1200.0, 2000.0, 3000.0],
    "Vp":    [2000.0, 2800.0, 3600.0, 4300.0, 5200.0],
    "Vs":    [1000.0, 1550.0, 2050.0, 2480.0, 3000.0],
    "Rho":   [2100.0, 2250.0, 2400.0, 2500.0, 2650.0],
    "Qp":    [80.0, 120.0, 200.0, 300.0, 500.0],
    "Qs":    [40.0, 60.0, 100.0, 150.0, 250.0],
})
DEEP, SHALLOW = np.array([0.0, 0.0, 2600.0]), np.array([0.0, 0.0, 800.0])
OFFSETS = np.array([10.0, 500.0, 2000.0, 5000.0, 10000.0])
OUTPUTS = ["travel_times", "ray_parameters", "tstar", "spreading", "trans_product",
           "wavefront_curvatures", "doffset_dray_parameter"]


def _line(depth):
    """Receivers at one depth, along a direction that is not an axis."""
    return np.column_stack([0.8 * OFFSETS, -0.6 * OFFSETS, np.full_like(OFFSETS, depth)])


def _trace(source, receivers, model, **kw):
    """Trace a wave with all outputs and a small tolerance."""
    kw = {"requested": [*OUTPUTS, "sensitivities"], "tol": 1e-9} | kw
    return laytracer.trace_rays(source, receivers, model, max_iter=50, n_jobs=1, verbose=False,
                                **kw)


def _assert_equivalent(expected, result, skip=(), **factors):
    """Compare all outputs, after the *factors* by which they must differ."""
    for name in OUTPUTS:
        if name not in skip:
            right = getattr(expected, name) * factors.get(name, 1.0)
            np.testing.assert_allclose(getattr(result, name), right, rtol=1e-10, err_msg=name)


def _itinerary(depth, kind, phase):
    """A P wave with one interaction at *depth*."""
    return laytracer.RayItinerary("P", [laytracer.Interaction(depth, kind, phase)])


@pytest.mark.parametrize("dip", [None, laytracer.LayerDip(25.0, 40.0)],
                         ids=["horizontal", "dipping"])
@pytest.mark.parametrize("phase", ["P", "SV", "SH"])
def test_identical_layers(phase, dip):
    """Layers that cut a homogeneous medium change no output, and their derivatives add up."""
    one = STACK.iloc[[2]].assign(Depth=0.0)
    many = one.iloc[[0] * 30].assign(Depth=100.0 * np.arange(30))
    expected = _trace(DEEP, _line(100.0), one, source_phase=phase)
    result = _trace(DEEP, _line(100.0), many, source_phase=phase, dip=dip)
    # With a dip, p and dX/dp refer to the direction of the layers.
    _assert_equivalent(expected, result,
                       skip=["ray_parameters", "doffset_dray_parameter"] if dip else [])
    velocity = "dtravel_time_dvp" if phase == "P" else "dtravel_time_dvs"
    for a, b in zip(expected.sensitivities, result.sensitivities):
        assert len(getattr(b, velocity)) >= 25
        assert getattr(b, velocity).sum() == pytest.approx(getattr(a, velocity).sum(), rel=1e-12)
        assert not b.dtravel_time_dinterface_depths.any()


@pytest.mark.parametrize("phase", ["P", "SV"])
def test_unfolded_reflection(phase):
    """A reflection is the direct wave in the model unfolded at the reflector."""
    above = STACK.iloc[:3]
    unfolded = pd.concat([above, above.iloc[::-1].assign(Depth=[2000.0, 2800.0, 3500.0])],
                         ignore_index=True)
    direct = _trace(SHALLOW, _line(3900.0), unfolded,
                    itinerary=_itinerary(2000.0, "transmit", phase))
    reflected = _trace(SHALLOW, _line(100.0), STACK,
                       itinerary=_itinerary(2000.0, "reflect", phase))
    _assert_equivalent(direct, reflected, skip=["trans_product"])
    if phase == "P":
        media = STACK[["Vp", "Vs", "Rho"]].to_numpy()
        r_pp = laytracer.psv_rt_coefficients(direct.ray_parameters, *media[2], *media[3])["Rpp"]
        np.testing.assert_allclose(reflected.trans_product, np.abs(r_pp) * direct.trans_product,
                                   rtol=1e-10)
    else:       # The interface without a contrast converts no P wave to S.
        np.testing.assert_allclose(direct.trans_product, 0.0, atol=1e-12)


@pytest.mark.parametrize("length, speed", [(1e-3, 1e-3), (1e-4, 0.5)],
                         ids=["kilometres", "laboratory"])
@pytest.mark.parametrize("source, kind, phase", [
    (DEEP, None, None), (SHALLOW, "reflect", "P"), (SHALLOW, "reflect", "SV"), (SHALLOW, "head", "P"),
], ids=["direct", "PP", "PS", "head"])
def test_scale_and_units(source, kind, phase, length, speed):
    """Other units of length, velocity and density change each output by a known factor."""
    scaled = STACK.assign(Depth=length * STACK["Depth"], Vp=speed * STACK["Vp"],
                          Vs=speed * STACK["Vs"], Rho=1e-3 * STACK["Rho"])
    expected, result = (
        _trace(a * source, a * _line(100.0), model, tol=a * 1e-9,
               itinerary=kind and _itinerary(a * 2000.0, kind, phase))
        for a, model in ((1.0, STACK), (length, scaled)))
    # The head wave starts at the critical offset.
    assert np.isfinite(expected.travel_times).sum() >= 2
    _assert_equivalent(expected, result, travel_times=length / speed, tstar=length / speed,
                       ray_parameters=1 / speed, spreading=length * speed,
                       wavefront_curvatures=1 / length, doffset_dray_parameter=length * speed)


def test_order_of_the_layers():
    """Layers between the endpoints can change places: only the coefficients change."""
    order = [0, 2, 1, 3, 4]
    exchanged = STACK.iloc[order].assign(Depth=[0.0, 500.0, 1300.0, 2000.0, 3000.0])
    expected, result = (_trace(DEEP, _line(100.0), model) for model in (STACK, exchanged))
    _assert_equivalent(expected, result, skip=["trans_product"])
    assert np.all(np.abs(result.trans_product / expected.trans_product - 1.0) > 0.05)
    for a, b in zip(expected.sensitivities, result.sensitivities):
        np.testing.assert_allclose(b.dtravel_time_dvp, a.dtravel_time_dvp[order[:4]], rtol=1e-10)


def test_hidden_layer():
    """Two layers give the first arrivals of three if the head wave of the second is never first."""
    v1, v2, v3, h1, h2 = 800.0, 1600.0, 3500.0, 15.0, 12.0
    h = h1 + h2 * np.sqrt((v2**-2 - v3**-2) / (v1**-2 - v3**-2))
    three = pd.DataFrame({"Depth": [0.0, h1, h1 + h2], "Vp": [v1, v2, v3],
                          "Vs": [400.0, 800.0, 1900.0]})
    two = three.iloc[[0, 2]].assign(Depth=[0.0, h])
    geophones = np.arange(1.0, 151.0)[:, None] * [1.0, 0.0, 0.0]
    expected, result, thicker = (
        _trace(np.zeros(3), geophones, model, first_arrival=True,
               requested=["travel_times", "branches"])
        for model in (three, two, three.assign(Depth=[0.0, h1, h1 + 13.0])))
    np.testing.assert_allclose(result.travel_times, expected.travel_times, rtol=1e-12)
    assert set(expected.branches) == {-1, 2} and set(result.branches) == {-1, 1}
    # The second layer is hidden up to a thickness of 12.2 m.
    assert set(thicker.branches) == {-1, 1, 2}


def test_rms_velocity():
    """Near zero offset, layers act like one with their vertical time and rms velocity."""
    paths, speeds = np.diff([100.0, 500.0, 1200.0, 2000.0, 2600.0]), STACK["Vp"].to_numpy()[:4]
    t0 = np.sum(paths / speeds)
    rms = np.sqrt(np.sum(paths * speeds) / t0)
    vertical = _trace(DEEP, [0.0, 0.0, 100.0], STACK)
    assert vertical.travel_times[0] == pytest.approx(t0, rel=1e-12)
    assert vertical.doffset_dray_parameter[0] == pytest.approx(rms**2 * t0, rel=1e-12)
    assert vertical.spreading[0] == pytest.approx(rms**2 * t0, rel=1e-12)
    # The error of the time grows with the fourth power of the offset.
    offsets = np.array([100.0, 200.0])
    receivers = offsets[:, None] * [1.0, 0.0, 0.0] + [0.0, 0.0, 100.0]
    error = np.hypot(t0, offsets / rms) / _trace(DEEP, receivers, STACK).travel_times - 1.0
    assert error[1] / error[0] == pytest.approx(16.0, rel=0.02)
