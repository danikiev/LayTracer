r"""Tests for the high-level trace_rays() API."""

import inspect
import pickle
import numpy as np
import pandas as pd
import psutil
import pytest
from dataclasses import fields
from types import SimpleNamespace
from scipy.optimize import brentq

import laytracer
from laytracer.api import TRACE_OUTPUTS, _trace_batch, _unpack_results
from laytracer.model import ModelArrays


def _simple_model():
    return pd.DataFrame({
        "Depth": [0.0, 1000.0, 2000.0],
        "Vp":    [3000.0, 4500.0, 6000.0],
        "Vs":    [1500.0, 2250.0, 3000.0],
        "Rho":   [2200.0, 2500.0, 2800.0],
        "Qp":    [200.0,  400.0,  600.0],
        "Qs":    [100.0,  200.0,  300.0],
    })


class TestTraceRays:
    def test_single_pair(self):
        """One source → one receiver."""
        df = _simple_model()
        src = np.array([0.0, 0.0, 500.0])
        rcv = np.array([5000.0, 0.0, 2500.0])
        result = laytracer.trace_rays(src, rcv, df)

        assert result.travel_times.shape == (1,)
        assert result.travel_times[0] > 0
        assert len(result.rays) == 1
        assert result.rays[0].shape[1] == 3
        assert result.source_phase == "P"

    def test_s_alias_matches_sv(self):
        """Legacy S phase is treated as SV."""
        df = _simple_model()
        src = np.array([0.0, 0.0, 500.0])
        rcv = np.array([5000.0, 0.0, 2500.0])
        requested = {"travel_times", "rays", "ray_parameters", "tstar", "spreading", "trans_product"}

        result_s = laytracer.trace_rays(src, rcv, df, source_phase="S", requested=requested)
        result_sv = laytracer.trace_rays(src, rcv, df, source_phase="SV", requested=requested)

        assert result_s.source_phase == "SV"
        np.testing.assert_allclose(result_s.travel_times, result_sv.travel_times)
        np.testing.assert_allclose(result_s.ray_parameters, result_sv.ray_parameters)
        np.testing.assert_allclose(result_s.tstar, result_sv.tstar)
        np.testing.assert_allclose(result_s.spreading, result_sv.spreading)
        np.testing.assert_allclose(result_s.trans_product, result_sv.trans_product)

    def test_multi_phase_returns_phase_results(self):
        """A phase list returns one TraceResult per canonical source phase."""
        df = _simple_model()
        src = np.array([0.0, 0.0, 500.0])
        rcv = np.array([5000.0, 0.0, 2500.0])
        requested = {"travel_times", "rays", "ray_parameters", "tstar", "spreading", "trans_product"}

        multi = laytracer.trace_rays(
            src,
            rcv,
            df,
            source_phase=["P", "SH", "SV", "S"],
            requested=requested,
        )

        assert set(multi) == {"P", "SH", "SV"}
        assert multi["P"].source_phase == "P"
        assert multi["SH"].source_phase == "SH"
        assert multi["SV"].source_phase == "SV"

        single_sv = laytracer.trace_rays(
            src, rcv, df, source_phase="SV", requested=requested
        )
        np.testing.assert_allclose(multi["SV"].travel_times, single_sv.travel_times)
        np.testing.assert_allclose(multi["SV"].ray_parameters, single_sv.ray_parameters)
        np.testing.assert_allclose(multi["SV"].trans_product, single_sv.trans_product)

    def test_sv_and_sh_share_kinematics_but_not_coefficients(self):
        """SV and SH share Vs kinematics but use different coefficient families."""
        df = _simple_model()
        src = np.array([0.0, 0.0, 500.0])
        rcv = np.array([5000.0, 0.0, 2500.0])
        requested = {"travel_times", "rays", "ray_parameters", "tstar", "spreading", "trans_product"}

        result = laytracer.trace_rays(
            src, rcv, df, source_phase=["SV", "SH"], requested=requested
        )

        np.testing.assert_allclose(result["SV"].travel_times, result["SH"].travel_times)
        np.testing.assert_allclose(result["SV"].ray_parameters, result["SH"].ray_parameters)
        np.testing.assert_allclose(result["SV"].tstar, result["SH"].tstar)
        np.testing.assert_allclose(result["SV"].spreading, result["SH"].spreading)
        np.testing.assert_allclose(result["SV"].rays[0], result["SH"].rays[0])
        assert not np.isclose(result["SV"].trans_product[0], result["SH"].trans_product[0])

    def test_upward_sv_and_sh_share_tstar_and_spreading(self):
        """Upward SV and SH direct rays share Vs/Qs attenuation and spreading."""
        df = _simple_model()
        src = np.array([0.0, 0.0, 2500.0])
        rcv = np.array([5000.0, 0.0, 500.0])
        requested = {"travel_times", "rays", "ray_parameters", "tstar", "spreading"}

        result = laytracer.trace_rays(
            src, rcv, df, source_phase=["SV", "SH"], requested=requested
        )

        np.testing.assert_allclose(result["SV"].travel_times, result["SH"].travel_times)
        np.testing.assert_allclose(result["SV"].ray_parameters, result["SH"].ray_parameters)
        np.testing.assert_allclose(result["SV"].tstar, result["SH"].tstar)
        np.testing.assert_allclose(result["SV"].spreading, result["SH"].spreading)
        np.testing.assert_allclose(result["SV"].rays[0], result["SH"].rays[0])

    def test_shared_sh_coefficients_use_q_near_grazing(self):
        """SH reuses the SV solve, including its q, for a grazing coefficient product."""
        df = pd.DataFrame({
            "Depth": [0.0, 1000.0, 2000.0],
            "Vp":    [1500.0, 5000.0, 7000.0],
            "Vs":    [857.0, 2857.0, 4000.0],
            "Rho":   [2000.0, 2400.0, 2700.0],
        })
        src = np.array([0.0, 0.0, 2000.1])
        rcv = np.array([21000.0, 0.0, 0.0])
        kwargs = {"requested": {"travel_times", "trans_product"}, "tol": 1e-9, "verbose": False}

        multi = laytracer.trace_rays(src, rcv, df, source_phase=["SV", "SH"], **kwargs)
        single = laytracer.trace_rays(src, rcv, df, source_phase="SH", **kwargs)

        # Reference: SH transmissions at 2000 m and 1000 m, evaluated from q
        vs = np.array([857.0, 2857.0, 4000.0])
        rho = np.array([2000.0, 2400.0, 2700.0])
        h = np.array([1000.0, 1000.0, 0.1])
        lmd = vs / vs.max()
        s = 1.0 - lmd**2
        q = brentq(
            lambda q: np.sum(h * lmd * q / np.sqrt(1.0 + s * q * q)) - rcv[0],
            0.0, 1e15, xtol=1e-300, rtol=4 * np.finfo(float).eps, maxiter=500,
        )
        p = q / (vs.max() * np.sqrt(1.0 + q * q))
        expected = 1.0
        for k in (2, 1):
            RT = laytracer.sh_rt_coefficients(
                p, vs[k], rho[k], vs[k - 1], rho[k - 1], q=q, vmax=vs.max()
            )
            expected *= abs(RT["Tshsh"])

        assert q > 1e5
        assert multi["SH"].trans_product[0] == pytest.approx(expected, rel=1e-10)
        assert single.trans_product[0] == pytest.approx(expected, rel=1e-10)

    def test_multi_phase_duplicate_alias_returns_one_entry(self):
        """Duplicate canonical phases are de-duplicated."""
        df = _simple_model()
        src = np.array([0.0, 0.0, 500.0])
        rcv = np.array([5000.0, 0.0, 2500.0])
        result = laytracer.trace_rays(src, rcv, df, source_phase=["S", "SV"])

        assert set(result) == {"SV"}
        assert result["SV"].source_phase == "SV"

    def test_invalid_source_phase(self):
        """Invalid source phases fail explicitly."""
        df = _simple_model()
        src = np.array([0.0, 0.0, 500.0])
        rcv = np.array([5000.0, 0.0, 2500.0])
        with pytest.raises(ValueError, match="Invalid phase"):
            laytracer.trace_rays(src, rcv, df, source_phase="X")

    def test_multiple_receivers(self):
        """One source → multiple receivers."""
        df = _simple_model()
        src = np.array([0.0, 0.0, 500.0])
        rcvs = np.array([
            [3000.0, 0.0, 0.0],
            [5000.0, 0.0, 0.0],
            [7000.0, 0.0, 0.0],
        ])
        result = laytracer.trace_rays(src, rcvs, df)
        assert result.travel_times.shape == (3,)
        assert len(result.rays) == 3

    def test_multiple_sources(self):
        """Multiple sources × multiple receivers."""
        df = _simple_model()
        srcs = np.array([[0.0, 0.0, 2500.0], [1000.0, 0.0, 1500.0]])
        rcvs = np.array([[3000.0, 0.0, 0.0], [6000.0, 0.0, 0.0]])
        result = laytracer.trace_rays(srcs, rcvs, df)
        # 2 sources × 2 receivers = 4 rays
        assert result.travel_times.shape == (4,)
        assert len(result.rays) == 4

    def test_parallel_matches_sequential(self):
        """Parallel and sequential produce the same results."""
        df = _simple_model()
        src = np.array([0.0, 0.0, 500.0])
        rcvs = np.array([
            [3000.0, 0.0, 0.0],
            [5000.0, 1000.0, 0.0],
            [7000.0, -2000.0, 0.0],
        ])
        r_seq = laytracer.trace_rays(src, rcvs, df, n_jobs=1)
        try:
            r_par = laytracer.trace_rays(
                src, rcvs, df, n_jobs=2, backend="threading", sequential_limit=0
            )
        except PermissionError:
            pytest.skip("Parallel worker creation is blocked in this environment")

        np.testing.assert_allclose(
            r_seq.travel_times, r_par.travel_times, rtol=1e-10
        )

    def test_with_amplitude(self):
        """Amplitude computation returns t*, spreading, trans_product."""
        df = _simple_model()
        src = np.array([0.0, 0.0, 500.0])
        rcv = np.array([5000.0, 0.0, 2500.0])
        result = laytracer.trace_rays(
            src, rcv, df, requested={"travel_times", "rays", "ray_parameters", "tstar", "spreading", "trans_product"}
        )
        assert result.tstar is not None
        assert result.spreading is not None
        assert result.trans_product is not None

    def test_same_depth_horizontal_ray(self):
        """Source and receiver at the same depth must produce valid results."""
        df = _simple_model()
        # Station at z=0, grid point at z=0 with horizontal offset
        src = np.array([0.0, 0.0, 0.0])
        rcv = np.array([5000.0, 0.0, 0.0])
        result = laytracer.trace_rays(
            src, rcv, df, requested={"travel_times", "rays", "ray_parameters", "tstar", "spreading", "trans_product"}
        )
        # Travel time must be finite and positive
        assert np.isfinite(result.travel_times[0])
        assert result.travel_times[0] > 0
        # Expected: epic / Vp(layer 0)
        expected_tt = 5000.0 / 3000.0
        assert result.travel_times[0] == pytest.approx(expected_tt, rel=1e-6)
        # Amplitude quantities must be finite
        assert np.isfinite(result.tstar[0])
        assert np.isfinite(result.spreading[0])
        assert np.isfinite(result.trans_product[0])
        # Spreading = epic * v for homogeneous medium
        assert result.spreading[0] == pytest.approx(5000.0 * 3000.0, rel=1e-6)
        # No interface crossed → T = 1
        assert result.trans_product[0] == pytest.approx(1.0)

    def test_same_depth_no_amplitude(self):
        """Same-depth ray without amplitude computation."""
        df = _simple_model()
        src = np.array([0.0, 0.0, 1500.0])
        rcv = np.array([3000.0, 4000.0, 1500.0])
        result = laytracer.trace_rays(src, rcv, df, requested={"travel_times", "rays", "ray_parameters"})
        epic = 5000.0
        expected_tt = epic / 4500.0  # layer 1 velocity
        assert result.travel_times[0] == pytest.approx(expected_tt, rel=1e-6)
        assert result.tstar is None
        assert result.spreading is None

    def test_zero_offset_vertical_ray_has_finite_amplitudes(self):
        """Zero-offset direct rays through multiple layers must keep finite amplitudes."""
        df = _simple_model()
        src = np.array([0.0, 0.0, 500.0])
        rcv = np.array([0.0, 0.0, 1500.0])
        result = laytracer.trace_rays(
            src, rcv, df, requested={"travel_times", "rays", "ray_parameters", "tstar", "spreading", "trans_product"}, n_jobs=1
        )

        expected_tt = 500.0 / 3000.0 + 500.0 / 4500.0
        expected_tstar = 500.0 / (3000.0 * 200.0) + 500.0 / (4500.0 * 400.0)
        expected_spreading = 500.0 * 3000.0 + 500.0 * 4500.0
        expected_trans = abs(
            laytracer.transmission_normal(3000.0, 2200.0, 4500.0, 2500.0)
        )

        assert result.travel_times[0] == pytest.approx(expected_tt, rel=1e-6)
        assert result.tstar[0] == pytest.approx(expected_tstar, rel=1e-6)
        assert result.spreading[0] == pytest.approx(expected_spreading, rel=1e-6)
        assert result.trans_product[0] == pytest.approx(expected_trans, rel=1e-6)
        assert np.isfinite(result.tstar[0])
        assert np.isfinite(result.spreading[0])
        assert np.isfinite(result.trans_product[0])

    @pytest.mark.parametrize("offset", [1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-3])
    @pytest.mark.parametrize("reflection", [None, [(2000.0, "P")]])
    def test_spreading_with_a_rounding_error_offset(self, reflection, offset):
        """An almost vertical ray has the spreading of the vertical ray."""
        model = _simple_model()
        z_src, z_rcv = (2500.0, 0.0) if reflection is None else (100.0, 0.0)
        source = np.array([0.0, 0.0, z_src])

        def spreading(*offsets):
            receivers = np.array([[x, 0.0, z_rcv] for x in offsets])
            return laytracer.trace_rays(
                source, receivers, model, reflection=reflection, verbose=False,
                requested={"travel_times", "spreading"},
            ).spreading

        vertical = spreading(0.0)[0]
        assert vertical > 0.0
        np.testing.assert_allclose(spreading(offset), [vertical], rtol=1e-9)
        # The same in one call with other rays
        np.testing.assert_allclose(spreading(offset, 500.0)[0], vertical, rtol=1e-9)

    def test_spreading_below_a_receiver_in_utm_coordinates(self):
        """Large coordinates turn a zero offset into a rounding error."""
        model = _simple_model()
        north = 5_543_210.1 + 0.1 * 3
        source = np.array([432_100.0, 5_543_210.4, 2500.0])
        receiver = np.array([432_100.0, north, 0.0])
        assert 1e-10 < abs(north - source[1]) < 1e-8
        result = laytracer.trace_rays(
            source, receiver, model, verbose=False,
            requested={"travel_times", "spreading"},
        )
        expected = 1000.0 * 3000.0 + 1000.0 * 4500.0 + 500.0 * 6000.0      # sum of h v
        assert result.spreading[0] == pytest.approx(expected, rel=1e-12)

    def test_same_point_degenerate(self):
        """Source and receiver at the exact same point."""
        df = _simple_model()
        src = np.array([100.0, 200.0, 500.0])
        rcv = np.array([100.0, 200.0, 500.0])
        result = laytracer.trace_rays(
            src, rcv, df, requested={"travel_times", "rays", "ray_parameters", "tstar", "spreading", "trans_product"}
        )
        assert result.travel_times[0] == pytest.approx(0.0)
        assert result.tstar[0] == pytest.approx(0.0)
        assert result.spreading[0] == pytest.approx(0.0)
        assert result.trans_product[0] == pytest.approx(1.0)
        assert np.isfinite(result.spreading[0])

    def test_3d_ray_path_coords(self):
        """3-D ray path starts at source and ends at receiver."""
        df = _simple_model()
        src = np.array([1000.0, 2000.0, 500.0])
        rcv = np.array([4000.0, 5000.0, 2500.0])
        result = laytracer.trace_rays(src, rcv, df)
        ray = result.rays[0]
        # Start point
        np.testing.assert_allclose(ray[0], src, atol=1.0)
        # End point z
        assert ray[-1, 2] == pytest.approx(rcv[2], abs=1.0)


def test_unpack_results_handles_mixed_none_amplitudes():
    """Mixed finite/None amplitude values should unpack to arrays with NaNs."""
    results = [
        (1.0, np.array([[0.0, 0.0, 0.0]]), 0.1, 0.2, None, 1.0),
        (2.0, np.array([[1.0, 0.0, 0.0]]), 0.2, 0.3, 4.5, None),
    ]

    unpacked = _unpack_results(results, requested={"travel_times", "rays", "ray_parameters", "tstar", "spreading", "trans_product"})

    np.testing.assert_allclose(unpacked.travel_times, [1.0, 2.0])
    np.testing.assert_allclose(unpacked.tstar, [0.2, 0.3])
    assert np.isnan(unpacked.spreading[0])
    assert unpacked.spreading[1] == pytest.approx(4.5)
    assert unpacked.trans_product[0] == pytest.approx(1.0)
    assert np.isnan(unpacked.trans_product[1])


def test_legacy_040_contract_is_preserved():
    """Additive outputs do not change the legacy result layout or ordering."""
    model = pd.DataFrame({
        "Depth": [0.0],
        "Vp": [2000.0],
        "Vs": [1000.0],
    })
    sources = np.array([[0.0, 0.0, 100.0], [100.0, 0.0, 100.0]])
    receivers = np.array([[300.0, 400.0, 100.0], [600.0, 800.0, 100.0]])

    result = laytracer.trace_rays(sources, receivers, model, verbose=False)
    legacy_fields = [
        "travel_times",
        "rays",
        "ray_parameters",
        "tstar",
        "spreading",
        "trans_product",
        "source_phase",
    ]
    assert [field.name for field in fields(result)][:7] == legacy_fields
    assert result.travel_times.dtype == np.float64
    assert result.ray_parameters.dtype == np.float64
    assert result.travel_times.shape == (4,)
    assert result.ray_parameters.shape == (4,)
    assert isinstance(result.rays, list)
    assert all(ray.dtype == np.float64 and ray.shape == (2, 3) for ray in result.rays)
    assert result.tstar is None
    assert result.spreading is None
    assert result.trans_product is None
    assert result.complex_coefficient_product is None
    assert result.diagnostics is None
    assert result.sensitivities is None
    assert result.source_phase == "P"

    expected = np.array([500.0, 1000.0, np.sqrt(200.0**2 + 400.0**2),
                         np.sqrt(500.0**2 + 800.0**2)]) / 2000.0
    np.testing.assert_allclose(result.travel_times, expected, rtol=0.0, atol=1e-15)
    for flat_index, ray in enumerate(result.rays):
        source_index = flat_index // len(receivers)
        receiver_index = flat_index % len(receivers)
        np.testing.assert_array_equal(ray[0], sources[source_index])
        np.testing.assert_array_equal(ray[-1], receivers[receiver_index])

    scalar = laytracer.trace_rays(sources[0], receivers[0], model, source_phase="S")
    sequence = laytracer.trace_rays(
        sources[0], receivers[0], model, source_phase=["S"], verbose=False
    )
    assert isinstance(scalar, laytracer.TraceResult)
    assert list(sequence) == ["SV"]
    assert sequence["SV"].source_phase == "SV"

    parameter_names = list(inspect.signature(laytracer.trace_rays).parameters)
    assert parameter_names[:-3] == [
        "sources",
        "receivers",
        "velocity_df",
        "source_phase",
        "reflection",
        "refraction",
        "requested",
        "transcoef_method",
        "n_jobs",
        "backend",
        "sequential_limit",
        "rays_per_chunk",
        "tol",
        "max_iter",
        "verbose",
    ]
    assert parameter_names[-3:] == ["itinerary", "first_arrival", "dip"]


def test_explicit_itinerary_matches_legacy_reflection():
    """The ordered API is additive over the established reflection path."""
    model = _simple_model()
    source = np.array([0.0, 0.0, 100.0])
    receiver = np.array([1200.0, 300.0, 100.0])
    itinerary = laytracer.RayItinerary(
        "P", [laytracer.Interaction(1000.0, "reflect", "S")]
    )
    requested = {"travel_times", "rays", "ray_parameters"}

    explicit = laytracer.trace_rays(
        source, receiver, model, itinerary=itinerary,
        requested=requested, tol=1e-10, max_iter=50, verbose=False,
    )
    legacy = laytracer.trace_rays(
        source, receiver, model, reflection=[(1000.0, "S")],
        requested=requested, tol=1e-10, max_iter=50, verbose=False,
    )

    assert explicit.source_phase == "P"
    np.testing.assert_allclose(explicit.travel_times, legacy.travel_times, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(explicit.ray_parameters, legacy.ray_parameters, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(explicit.rays[0], legacy.rays[0], rtol=0.0, atol=1e-12)


def test_itinerary_rejects_legacy_interactions_and_unreachable_order():
    """An itinerary is exclusive and its vertical directions are explicit."""
    model = _simple_model()
    source = np.array([0.0, 0.0, 100.0])
    receiver = np.array([1000.0, 0.0, 100.0])
    itinerary = laytracer.RayItinerary(
        "P", [laytracer.Interaction(1000.0, "reflect", "P")]
    )
    with pytest.raises(ValueError, match="cannot be combined"):
        laytracer.trace_rays(
            source, receiver, model, itinerary=itinerary,
            reflection=[(1000.0, "P")], verbose=False,
        )

    unreachable = laytracer.RayItinerary(
        "P",
        [
            laytracer.Interaction(1000.0, "transmit", "P"),
            laytracer.Interaction(0.0, "transmit", "P"),
        ],
    )
    with pytest.raises(ValueError, match="not reachable"):
        laytracer.trace_rays(
            source, np.array([1000.0, 0.0, 2500.0]), model,
            itinerary=unreachable, verbose=False,
        )


def test_explicit_transmission_matches_legacy_mode_conversion():
    """Legacy ``refraction`` remains a wrapper for prescribed transmission."""
    model = _simple_model()
    source = np.array([0.0, 0.0, 100.0])
    receiver = np.array([1600.0, -200.0, 2500.0])
    itinerary = laytracer.RayItinerary(
        "P", [laytracer.Interaction(1000.0, "transmit", "SV")]
    )
    requested = {"travel_times", "rays", "ray_parameters"}

    explicit = laytracer.trace_rays(
        source,
        receiver,
        model,
        itinerary=itinerary,
        requested=requested,
        tol=1e-10,
        max_iter=50,
        verbose=False,
    )
    legacy = laytracer.trace_rays(
        source,
        receiver,
        model,
        refraction=[(1000.0, "SV")],
        requested=requested,
        tol=1e-10,
        max_iter=50,
        verbose=False,
    )

    np.testing.assert_allclose(explicit.travel_times, legacy.travel_times, atol=1e-12)
    np.testing.assert_allclose(explicit.ray_parameters, legacy.ray_parameters, atol=1e-15)
    np.testing.assert_allclose(explicit.rays[0], legacy.rays[0], atol=1e-12)


INTERACTIONS = [
    ("P", "reflect", "P"), ("P", "reflect", "SV"), ("SH", "reflect", "SH"),
    ("P", "transmit", "SV"), ("SV", "transmit", "P"), ("SH", "transmit", "SH"),
]


@pytest.mark.parametrize("from_below", [False, True])
@pytest.mark.parametrize("phase, kind, out", INTERACTIONS)
def test_interaction_depth_slightly_off_its_interface(phase, kind, out, from_below):
    """An accepted depth gives the same outputs as the exact depth of its interface."""
    model = pd.DataFrame({
        "Depth": [0.0, 120.0, 300.0, 480.0],
        "Vp": [2000.0, 3100.0, 4300.0, 3600.0],
        "Vs": [1100.0, 1650.0, 2500.0, 1900.0],
        "Rho": [2000.0, 2300.0, 2600.0, 2400.0],
    })
    above, below = 40.0, 400.0
    z_src = below if from_below else above
    z_rcv = z_src + 20.0 if kind == "reflect" else (above if from_below else below)
    source, receiver = np.array([0.0, 0.0, z_src]), np.array([900.0, 0.0, z_rcv])
    legacy = {"reflect": "reflection", "transmit": "refraction"}[kind]

    def trace(**interaction):
        return laytracer.trace_rays(
            source, receiver, model, source_phase=phase, verbose=False, **interaction,
            requested={"travel_times", "rays", "trans_product", "complex_coefficient_product"},
        )

    exact = trace(**{legacy: [(300.0, out)]})
    assert np.isfinite(exact.travel_times[0])
    assert exact.trans_product[0] > 0.0
    # From the round-off of 300 m to the largest accepted error, on both sides
    errors = np.array([np.spacing(300.0), 1e-11, 1e-7, 9e-7])
    for depth in 300.0 + np.concatenate((-errors, errors)):
        itinerary = laytracer.RayItinerary(phase, [laytracer.Interaction(depth, kind, out)])
        for result in (trace(**{legacy: [(depth, out)]}), trace(itinerary=itinerary)):
            assert result.travel_times[0] == exact.travel_times[0]
            assert result.trans_product[0] == exact.trans_product[0]
            assert result.complex_coefficient_product[0] == exact.complex_coefficient_product[0]
            np.testing.assert_array_equal(result.rays[0], exact.rays[0])


@pytest.mark.parametrize("thickness", [0.3, 40.0])
@pytest.mark.parametrize("phase, kind, out", INTERACTIONS)
def test_interaction_from_below_matches_the_mirrored_model(phase, kind, out, thickness):
    """In the model turned upside down, the same ray meets the interface from above."""
    rng = np.random.default_rng(33)
    # The interface lies below a layer of the given thickness
    edges = np.array([0.0, 200.0, 200.0 + thickness, 500.0, 700.0])
    for _ in range(10):
        vp = rng.uniform(1500.0, 6000.0, 4)
        columns = {"Vp": vp, "Vs": vp / rng.uniform(1.6, 2.4, 4),
                   "Rho": rng.uniform(1900.0, 2900.0, 4)}
        model = pd.DataFrame({"Depth": edges[:-1], **columns})
        mirrored = pd.DataFrame({
            "Depth": edges[-1] - edges[:0:-1],
            **{name: values[::-1] for name, values in columns.items()},
        })
        z_src, z_rcv = 350.0, 400.0 if kind == "reflect" else 80.0
        offset = rng.uniform(50.0, 900.0)

        def trace(model, z_src, z_rcv, depth):
            itinerary = laytracer.RayItinerary(phase, [laytracer.Interaction(depth, kind, out)])
            return laytracer.trace_rays(
                np.array([0.0, 0.0, z_src]), np.array([offset, 0.0, z_rcv]), model,
                source_phase=phase, itinerary=itinerary, tol=1e-9, verbose=False,
                requested={"travel_times", "trans_product", "complex_coefficient_product"},
            )

        up = trace(model, z_src, z_rcv, model["Depth"][2])
        down = trace(mirrored, edges[-1] - z_src, edges[-1] - z_rcv, mirrored["Depth"][2])
        np.testing.assert_allclose(up.travel_times, down.travel_times, rtol=1e-12)
        np.testing.assert_allclose(up.trans_product, down.trans_product, rtol=1e-9)
        # The sign of a converted wave depends on the vertical direction, its modulus does not
        np.testing.assert_allclose(
            np.abs(up.complex_coefficient_product), np.abs(down.complex_coefficient_product),
            rtol=1e-9,
        )


def test_converted_reflection_obeys_reverse_itinerary_reciprocity():
    """Reversing endpoint phases and conversion direction preserves kinematics."""
    model = _simple_model()
    source = np.array([100.0, -300.0, 200.0])
    receiver = np.array([2400.0, 500.0, 600.0])
    forward = laytracer.RayItinerary(
        "P", [laytracer.Interaction(2000.0, "reflect", "SV")]
    )
    reverse = laytracer.RayItinerary(
        "SV", [laytracer.Interaction(2000.0, "reflect", "P")]
    )
    requested = {"travel_times", "ray_parameters", "rays"}
    result_forward = laytracer.trace_rays(
        source, receiver, model, itinerary=forward, requested=requested,
        tol=1e-10, max_iter=50, verbose=False,
    )
    result_reverse = laytracer.trace_rays(
        receiver, source, model, itinerary=reverse, requested=requested,
        tol=1e-10, max_iter=50, verbose=False,
    )

    np.testing.assert_allclose(
        result_forward.travel_times, result_reverse.travel_times, rtol=0.0, atol=1e-12
    )
    np.testing.assert_allclose(
        result_forward.ray_parameters, result_reverse.ray_parameters, rtol=0.0, atol=1e-15
    )
    np.testing.assert_allclose(
        result_forward.rays[0], result_reverse.rays[0][::-1], rtol=0.0, atol=1e-10
    )


def test_explicit_converted_multiple_keeps_endpoints_and_phase_topology():
    """A prescribed converted down-and-up path supports repeated traversals."""
    model = _simple_model()
    source = np.array([0.0, 0.0, 100.0])
    receiver = np.array([1800.0, 600.0, 100.0])
    itinerary = laytracer.RayItinerary(
        "P",
        [
            laytracer.Interaction(1000.0, "transmit", "SV"),
            laytracer.Interaction(2000.0, "reflect", "SV"),
            laytracer.Interaction(1000.0, "transmit", "P"),
        ],
    )
    result = laytracer.trace_rays(
        source,
        receiver,
        model,
        itinerary=itinerary,
        requested={"travel_times", "rays", "ray_parameters", "sensitivities"},
        tol=1e-10,
        max_iter=50,
        verbose=False,
    )

    assert np.isfinite(result.travel_times[0])
    assert np.isfinite(result.ray_parameters[0])
    np.testing.assert_allclose(result.rays[0][0], source, atol=1e-12)
    np.testing.assert_allclose(result.rays[0][-1], receiver, atol=1e-9)
    assert result.sensitivities[0].valid
    np.testing.assert_array_equal(result.sensitivities[0].vp_layer_indices, [0])
    np.testing.assert_array_equal(result.sensitivities[0].vs_layer_indices, [1])


def _tile_geometry():
    """Three sources and seven receivers, so tiles of four rays are ragged."""
    sources = np.array([
        [0.0, 0.0, 500.0],
        [300.0, -200.0, 1500.0],
        [-400.0, 100.0, 2500.0],
    ])
    receivers = np.array([
        [3000.0, 0.0, 0.0],
        [5000.0, 1000.0, 100.0],
        [-2000.0, 700.0, 800.0],
        [1000.0, -3000.0, 1200.0],
        [0.0, 0.0, 1800.0],
        [2500.0, 2500.0, 2200.0],
        [-1500.0, -500.0, 2900.0],
    ])
    return sources, receivers


def _assert_same_trace(actual, expected):
    for name in (
        "travel_times",
        "ray_parameters",
        "tstar",
        "spreading",
        "trans_product",
        "complex_coefficient_product",
        "doffset_dray_parameter",
        "endpoint_cosines",
        "wavefront_curvatures",
    ):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))
    assert actual.source_phase == expected.source_phase
    assert len(actual.rays) == len(expected.rays)
    for ray, expected_ray in zip(actual.rays, expected.rays):
        np.testing.assert_array_equal(ray, expected_ray)
    assert [repr(d) for d in actual.diagnostics] == [repr(d) for d in expected.diagnostics]
    assert len(actual.sensitivities) == len(expected.sensitivities)
    for sensitivity, expected_sensitivity in zip(actual.sensitivities, expected.sensitivities):
        for name, value in vars(expected_sensitivity).items():
            np.testing.assert_array_equal(getattr(sensitivity, name), value)


@pytest.mark.parametrize("source_phase", ["P", ["P", "SV", "SH"]])
@pytest.mark.parametrize(
    "n_jobs, backend, rays_per_chunk",
    [(2, "threading", 4), (2, "threading", None), (1, "loky", 4), (2, "loky", 4)],
)
def test_tiled_tracing_matches_sequential(source_phase, n_jobs, backend, rays_per_chunk):
    """Tiles copied into the output reproduce the sequential result exactly."""
    df = _simple_model()
    sources, receivers = _tile_geometry()
    kwargs = dict(source_phase=source_phase, requested=TRACE_OUTPUTS, verbose=False)
    expected = laytracer.trace_rays(sources, receivers, df, **kwargs)
    try:
        actual = laytracer.trace_rays(
            sources,
            receivers,
            df,
            n_jobs=n_jobs,
            backend=backend,
            sequential_limit=0,
            rays_per_chunk=rays_per_chunk,
            **kwargs,
        )
    except PermissionError:
        pytest.skip("Parallel worker creation is blocked in this environment")

    if isinstance(expected, dict):
        assert list(actual) == list(expected)
        for phase in expected:
            _assert_same_trace(actual[phase], expected[phase])
    else:
        _assert_same_trace(actual, expected)


def test_loky_workers_trace_with_one_blas_thread():
    """Loky workers get one BLAS thread, since tracing makes no BLAS calls."""
    df = _simple_model()
    sources, receivers = _tile_geometry()
    try:
        laytracer.trace_rays(
            sources, receivers, df, n_jobs=2, backend="loky",
            sequential_limit=0, rays_per_chunk=4, verbose=False,
        )
    except PermissionError:
        pytest.skip("Parallel worker creation is blocked in this environment")

    # The reusable loky workers stay alive after the call; read their environment.
    blas_threads = []
    for child in psutil.Process().children(recursive=True):
        try:
            blas_threads.append(child.environ().get("OPENBLAS_NUM_THREADS"))
        except psutil.Error:
            continue
    assert blas_threads.count("1") >= 2


def test_tile_worker_returns_compact_columns():
    """A task returns NumPy columns, not one Python object per ray."""
    df = _simple_model()
    sources = np.column_stack([np.zeros(4), np.zeros(4), np.linspace(500.0, 2500.0, 4)])
    receivers = np.column_stack(
        [np.linspace(-3000.0, 3000.0, 100), np.zeros(100), np.full(100, 100.0)]
    )
    kw = dict(
        ma=ModelArrays.from_dataframe(df),
        source_phases=("P", "SV"),
        return_dict=True,
        refl_list=[],
        refr_list=[],
        ordered_interactions=None,
        need_rays=False,
        need_ray_parameters=False,
        need_tstar=False,
        need_spreading=False,
        need_trans_product=False,
        need_complex_coefficient_product=False,
        need_diagnostics=False,
        need_sensitivities=False,
        transcoef_method="standard",
        tol=1e-4,
        max_iter=10,
    )
    tile = (0, 4, 0, 100)

    returned_tile, columns = _trace_batch(tile, sources, receivers, kw)

    assert returned_tile == tile
    n_rays = len(sources) * len(receivers)
    for phase in ("P", "SV"):
        assert columns[phase]["tt"].dtype == np.float64
        assert columns[phase]["tt"].shape == (n_rays,)
        assert np.all(np.isfinite(columns[phase]["tt"]))
    # About 8 bytes per ray and phase plus a fixed pickle overhead; the 0.4
    # per-ray tuples pickled to roughly 60 bytes per ray for two phases.
    assert len(pickle.dumps(columns)) < 2 * 8 * n_rays + 2048


def test_warns_when_output_exceeds_available_memory(monkeypatch):
    """The estimated output size is checked against available memory up front."""
    monkeypatch.setattr(
        laytracer.api.psutil, "virtual_memory", lambda: SimpleNamespace(available=1)
    )
    df = _simple_model()
    sources, receivers = _tile_geometry()
    with pytest.warns(RuntimeWarning, match="memory is available"):
        laytracer.trace_rays(
            sources, receivers, df, n_jobs=1, sequential_limit=0, verbose=False
        )


def test_size_of_a_view_includes_its_values():
    """The arrays of the records of the batch solver are views."""
    values = np.arange(1000.0)
    assert laytracer.api._deep_sizeof(values[:500]) >= 4000
    assert laytracer.api._deep_sizeof(values) >= 8000


def test_verbose_reports_task_plan_and_progress(capsys):
    """Verbose tracing prints the task plan and reaches 100 percent."""
    df = _simple_model()
    sources, receivers = _tile_geometry()
    laytracer.trace_rays(
        sources, receivers, df, n_jobs=1, sequential_limit=0, rays_per_chunk=4
    )
    out = capsys.readouterr().out
    assert "Tracing 21 rays in 8 tasks of up to 4 rays" in out
    assert "100% done" in out


ALL_OUTPUTS = sorted(TRACE_OUTPUTS)
LAST_INTERACTIONS = [("reflect", "P"), ("reflect", "SV"), ("transmit", "P"), ("transmit", "SV")]


@pytest.mark.parametrize("above_reflector", [True, False])
def test_reflection_list_rejects_a_receiver_behind_the_reflector(above_reflector):
    """No reflected wave exists there, and the time of the direct wave is not returned."""
    source, receiver = (500.0, 1500.0) if above_reflector else (1500.0, 500.0)
    with pytest.raises(ValueError, match="not reachable"):
        laytracer.trace_rays(
            [0.0, 0.0, source], [800.0, 0.0, receiver], _simple_model(),
            reflection=[(1000.0, "P")],
        )
    with pytest.raises(ValueError, match="not reachable"):
        laytracer.trace_rays(
            [0.0, 0.0, 500.0], [800.0, 0.0, 500.0], _simple_model(),
            reflection=[(1000.0, "P"), (2000.0, "P")],
        )


def test_lists_give_the_itinerary_of_each_pair():
    """A refraction depth acts at every crossing, and not for a pair that does not cross it."""
    model = _simple_model()
    source = [0.0, 0.0, 300.0]
    receivers = np.array([[2500.0, 0.0, 400.0], [2500.0, 0.0, 1400.0]])
    kw = dict(requested=ALL_OUTPUTS, verbose=False)
    actual = laytracer.trace_rays(
        source, receivers, model, reflection=[(2000.0, "P")], refraction=[(1000.0, "SV")], **kw
    )
    convert = laytracer.Interaction(1000.0, "transmit", "SV")
    reflect = laytracer.Interaction(2000.0, "reflect", "P")
    for index, interactions in enumerate(([convert, reflect, convert], [convert, reflect])):
        expected = laytracer.trace_rays(
            source, receivers[index], model, itinerary=laytracer.RayItinerary("P", interactions),
            **kw,
        )
        for name in ("travel_times", "ray_parameters", "tstar", "spreading", "trans_product",
                     "complex_coefficient_product", "wavefront_curvatures"):
            np.testing.assert_array_equal(getattr(actual, name)[index], getattr(expected, name)[0])
        np.testing.assert_array_equal(actual.rays[index], expected.rays[0])


@pytest.mark.parametrize("z_rcv", [500.0, 700.0])
def test_refraction_list_that_the_path_does_not_cross(z_rcv):
    """The direct wave is returned, also between endpoints at one depth."""
    source, receiver = [0.0, 0.0, 500.0], [900.0, 0.0, z_rcv]
    kw = dict(requested=ALL_OUTPUTS, verbose=False)
    actual = laytracer.trace_rays(
        source, receiver, _simple_model(), refraction=[(1000.0, "SV")], **kw
    )
    expected = laytracer.trace_rays(source, receiver, _simple_model(), **kw)
    for name in ("travel_times", "ray_parameters", "tstar", "spreading", "trans_product"):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))
    assert actual.diagnostics[0] == expected.diagnostics[0]


@pytest.mark.parametrize("layers", [1, 2])
@pytest.mark.parametrize("kind, out", LAST_INTERACTIONS)
def test_receiver_on_the_interface_of_the_last_interaction(kind, out, layers):
    """The wave at the receiver is the outgoing one, as for a receiver just beyond it."""
    model = _simple_model()
    if layers == 2:
        extra = model.iloc[[0]].assign(Depth=400.0, Vp=3300.0, Vs=1700.0)
        model = pd.concat([model.iloc[[0]], extra, model.iloc[1:]])
    itinerary = laytracer.RayItinerary("P", [laytracer.Interaction(1000.0, kind, out)])
    beyond = 1000.0 + (-1e-6 if kind == "reflect" else 1e-6)
    on, off = (
        laytracer.trace_rays(
            [0.0, 0.0, 200.0], [600.0, 0.0, z], model, itinerary=itinerary, tol=1e-10,
            requested=ALL_OUTPUTS,
        )
        for z in (1000.0, beyond)
    )
    assert abs(on.complex_coefficient_product[0]) < 0.99
    for name in ("trans_product", "complex_coefficient_product", "spreading",
                 "endpoint_cosines", "wavefront_curvatures", "doffset_dray_parameter"):
        np.testing.assert_allclose(getattr(on, name), getattr(off, name), rtol=1e-5)
    record, expected = on.sensitivities[0], off.sensitivities[0]
    np.testing.assert_array_equal(record.interface_indices, expected.interface_indices)
    for name in ("dtravel_time_dreceiver", "dray_parameter_dreceiver", "dtravel_time_dsource",
                 "dtravel_time_dinterface_depths", "dray_parameter_dinterface_depths"):
        np.testing.assert_allclose(
            getattr(record, name), getattr(expected, name), rtol=1e-5, atol=1e-18
        )


def test_evanescent_wave_at_a_receiver_on_the_last_interaction():
    """Beyond the critical angle, the transmitted wave has no cosine and no derivatives."""
    itinerary = laytracer.RayItinerary("P", [laytracer.Interaction(1000.0, "transmit", "P")])
    result = laytracer.trace_rays(
        [0.0, 0.0, 200.0], [4000.0, 0.0, 1000.0], _simple_model(), itinerary=itinerary,
        requested=ALL_OUTPUTS,
    )
    assert result.travel_times[0] == pytest.approx(np.hypot(4000.0, 800.0) / 3000.0)
    assert np.isfinite(result.endpoint_cosines[0, 0]) and np.isnan(result.endpoint_cosines[0, 1])
    assert np.isnan(result.spreading[0])
    assert not result.sensitivities[0].valid and "evanescent" in result.sensitivities[0].reason


@pytest.mark.parametrize("bad", [
    [0.0, 0.0, np.nan], [np.nan, 0.0, 100.0], [0.0, np.inf, 100.0],
])
def test_coordinates_must_be_finite(bad):
    """A missing depth raises, and does not give the time of a horizontal ray."""
    good = [600.0, 0.0, 50.0]
    with pytest.raises(ValueError, match="sources must contain only finite"):
        laytracer.trace_rays(bad, good, _simple_model())
    with pytest.raises(ValueError, match="receivers must contain only finite"):
        laytracer.trace_rays(good, [good, bad], _simple_model())


@pytest.mark.parametrize("points", [[0.0, 100.0], [0.0, 0.0, 100.0, 1.0]])
def test_coordinates_need_three_columns(points):
    with pytest.raises(ValueError, match=r"shape \(N, 3\)"):
        laytracer.trace_rays(points, [600.0, 0.0, 50.0], _simple_model())


def _around_an_interface(depths, vp, gradients=None):
    """A model with an interface at 1000 m, where its rows from the second one on lie."""
    model = pd.DataFrame({"Depth": depths, "Vp": vp, "Vs": np.array(vp) / 1.8})
    model["Rho"], model["Qp"], model["Qs"] = 2400.0, 100.0, 50.0
    return model if gradients is None else model.assign(dVp_dz=gradients)


@pytest.mark.parametrize("first_arrival", [False, True])
@pytest.mark.parametrize("batch", [True, False], ids=["batch", "one ray"])
@pytest.mark.parametrize("model", [
    _around_an_interface([0.0, 1000.0], [2000.0, 3000.0]),
    _around_an_interface([0.0, 1000.0], [3500.0, 3000.0]),
    _around_an_interface([0.0, 1000.0], [2000.0, 3000.0], [0.0, 0.8]),
    # A layer of 1e-9 m or less does not count, and rounding may swap two rows.
    _around_an_interface([0.0, 1000.0, 1000.0 + 2e-10], [2000.0, 4000.0, 3000.0]),
    _around_an_interface([0.0, 1000.0 + 2e-10, 1000.0], [2000.0, 4000.0, 3000.0]),
], ids=["slow over fast", "fast over slow", "gradient", "thin layer", "swapped rows"])
def test_rounding_errors_of_points_on_an_interface(model, batch, first_arrival, monkeypatch):
    """The points still belong to the layer below it, so no output changes."""
    if not batch:
        monkeypatch.setattr(laytracer.api, "can_trace", lambda *args: False)
    errors = np.array([-7e-10, -np.spacing(1000.0), 0.0, np.spacing(1000.0), 7e-10])

    def trace(depths):
        sources = np.column_stack([np.zeros(5), np.zeros(5), depths])
        return laytracer.trace_rays(
            sources, sources + [4000.0, 0.0, 0.0], model, first_arrival=first_arrival,
            requested=TRACE_OUTPUTS, verbose=False,
        )

    expected, result = trace(np.full(5, model["Depth"].max())), trace(1000.0 + errors)
    _assert_same_trace(result, expected)
    np.testing.assert_array_equal(result.branches, expected.branches)
    if "dVp_dz" not in model:
        fastest = max(3000.0, model["Vp"][0]) if first_arrival else 3000.0
        np.testing.assert_allclose(result.travel_times, 4000.0 / fastest, rtol=1e-12)
        # A point farther away belongs to the layer above.
        if not first_arrival:
            above = trace(np.full(5, 1000.0 - 2e-9)).travel_times
            np.testing.assert_allclose(above, 4000.0 / model["Vp"][0], rtol=1e-12)


def test_reflector_at_or_above_depth_zero():
    """Only the top of the model is the surface, wherever its depth is."""
    model = _simple_model()
    expected = laytracer.trace_rays(
        [0.0, 0.0, 200.0], [600.0, 0.0, 300.0], model, reflection=[(1000.0, "P")]
    )
    for shift in (-1000.0, -5000.0):
        moved = laytracer.trace_rays(
            [0.0, 0.0, 200.0 + shift], [600.0, 0.0, 300.0 + shift],
            model.assign(Depth=model["Depth"] + shift), reflection=[(1000.0 + shift, "P")],
        )
        assert moved.travel_times[0] == pytest.approx(expected.travel_times[0], rel=1e-12)
    with pytest.raises(ValueError, match="top of the model"):
        laytracer.trace_rays(
            [0.0, 0.0, 700.0], [600.0, 0.0, 800.0], model.assign(Depth=model["Depth"] + 500.0),
            reflection=[(500.0, "P")],
        )


def test_refraction_depth_given_twice():
    with pytest.raises(ValueError, match="only once"):
        laytracer.trace_rays(
            [0.0, 0.0, 200.0], [600.0, 0.0, 1500.0], _simple_model(),
            refraction=[(1000.0, "SV"), (1000.0, "P")],
        )


def test_small_input_checks():
    """One output name, no receivers, no jobs, and an unknown coefficient convention."""
    pair = ([0.0, 0.0, 200.0], [600.0, 0.0, 300.0], _simple_model())
    assert laytracer.trace_rays(*pair, requested="travel_times").rays is None
    empty = laytracer.trace_rays(pair[0], np.empty((0, 3)), pair[2])
    assert empty.travel_times.shape == empty.ray_parameters.shape == (0,)
    with pytest.raises(ValueError, match="n_jobs"):
        laytracer.trace_rays(*pair, n_jobs=0, sequential_limit=0)
    with pytest.raises(ValueError, match="transcoef_method"):
        laytracer.trace_rays(*pair, transcoef_method="energy")


WATER = pd.DataFrame({
    "Depth": [0.0, 500.0, 1200.0],
    "Vp": [1500.0, 2200.0, 3500.0],
    "Vs": [0.0, 800.0, 1900.0],
    "Rho": [1000.0, 2000.0, 2400.0],
    "Qp": [1000.0, 100.0, 200.0],
    "Qs": [0.0, 50.0, 100.0],
})


@pytest.mark.parametrize("phase", ["SV", "SH", ["P", "SV", "SH"]])
@pytest.mark.parametrize("z_rcv", [100.0, 300.0, 900.0])
def test_no_s_wave_crosses_a_fluid(phase, z_rcv):
    """The outputs are NaN, with the reason, and the other pairs of the call keep their rays."""
    receivers = [[600.0, 0.0, z_rcv], [600.0, 0.0, 1500.0]]
    outputs = {"travel_times", "rays", "tstar", "spreading", "diagnostics", "sensitivities"}
    with np.errstate(all="raise"):
        result = laytracer.trace_rays(
            [[0.0, 0.0, 100.0], [0.0, 0.0, 800.0]], receivers, WATER, source_phase=phase,
            requested=outputs,
        )
    if isinstance(result, dict):
        assert np.all(np.isfinite(result["P"].travel_times))
        result = result["SH"]
    assert np.all(np.isnan(result.travel_times[:2]))
    assert np.isnan(result.tstar[0]) and np.isnan(result.spreading[0])
    assert result.rays[0].shape == (0, 3)
    assert not result.diagnostics[0].converged
    assert "fluid" in result.diagnostics[0].failure_reason
    assert not result.sensitivities[0].valid and "fluid" in result.sensitivities[0].reason
    assert np.isfinite(result.travel_times[3])


def test_multi_phase_coefficients_without_an_s_ray():
    """The shared SV and SH ray of a fluid has a NaN product, and the P ray in it has 1."""
    result = laytracer.trace_rays(
        [0.0, 0.0, 100.0], [[600.0, 0.0, 100.0], [600.0, 0.0, 300.0]], WATER,
        source_phase=["P", "SV", "SH"], requested={"travel_times", "trans_product"},
    )
    np.testing.assert_array_equal(result["P"].trans_product, 1.0)
    for phase in ("SV", "SH"):
        assert np.all(np.isnan(result[phase].trans_product))


def test_direct_p_ray_through_the_sea_floor():
    """Its product is the coefficient of the boundary between the water and the solid."""
    names = ("trans_product", "complex_coefficient_product")
    result = laytracer.trace_rays(
        [0.0, 0.0, 100.0], [600.0, 0.0, 900.0], WATER,
        requested={"travel_times", "ray_parameters", *names},
    )
    expected = np.sum(_two_point_leg_times([400.0, 400.0], [1500.0, 2200.0], 600.0))
    assert result.travel_times[0] == pytest.approx(expected, rel=1e-6)
    coefficients = laytracer.psv_rt_coefficients(
        result.ray_parameters, 1500.0, 0.0, 1000.0, 2200.0, 800.0, 2000.0,
    )
    for name in names:
        np.testing.assert_allclose(getattr(result, name), coefficients["Tpp"], rtol=1e-13)


def _two_point_leg_times(h, v, offset):
    """Times of the legs of the ray with the horizontal *offset*, from its ray parameter."""
    h, v = np.asarray(h), np.asarray(v)
    p = brentq(
        lambda p: np.sum(h * p * v / np.sqrt(1.0 - (p * v) ** 2)) - offset,
        0.0, (1.0 - 1e-12) / v.max(), xtol=1e-18, rtol=1e-14,
    )
    return h / (v * np.sqrt(1.0 - (p * v) ** 2))
