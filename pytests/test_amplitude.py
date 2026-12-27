r"""Tests for amplitude computation: t*, spreading, and transmission coefficients."""

import numpy as np
import pandas as pd
import pytest

import laytracer
from laytracer.solver import offset, offset_dq, offset_dq2, q_from_p


def _simple_model():
    return pd.DataFrame({
        "Depth": [0.0, 1000.0, 2000.0],
        "Vp":    [3000.0, 4500.0, 6000.0],
        "Vs":    [1500.0, 2250.0, 3000.0],
        "Rho":   [2200.0, 2500.0, 2800.0],
        "Qp":    [200.0,  400.0,  600.0],
        "Qs":    [100.0,  200.0,  300.0],
    })

# =====================================================================================================================================================================================================================
#  Theory Verification
# =====================================================================================================================================================================================================================

class TestTheoryVerification:
    """Rigorous quantitative verification of mathematical theory for t* and spreading."""
    
    def test_tstar_theoretical_formula(self):
        """t* must exactly match the mathematical sum of layer-by-layer attenuation dt / Q."""
        h = np.array([500.0, 1000.0, 1500.0])
        v = np.array([3000.0, 4500.0, 6000.0])
        Q = np.array([100.0, 200.0, 300.0])
        
        # Pick an arbitrary valid ray parameter (must be < 1/6000)
        p = 0.0001
        
        # 1. Theoretical calculation exactly per formula
        eta = np.sqrt(1.0 / v**2 - p**2)
        dt = h / (v**2 * eta)
        tstar_theory = float(np.sum(dt / Q))
        
        # 2. Recreate condition for the solver
        X_target = float(np.sum(h * p / eta))
        
        segments = [{
            "h": h, "v": v, "vp": v, "vs": v/1.732, "rho": v*0.5+1000.0,
            "qp": Q, "qs": Q/2.0, "phase": "P", 
            "start_z": 0.0, "end_z": 3000.0
        }]
        
        # Run solver exactly to the target X
        res = laytracer.solve(
            h, v, segments, [], epicentral_dist=X_target, z_src=0.0, z_rcv=3000.0,
            requested={"travel_times", "rays", "ray_parameters", "tstar", "spreading", "trans_product"}, tol=1e-10
        )
        
        # Verify it matched the expected parameter and the theoretical tstar formula exactly
        assert res.ray_parameter == pytest.approx(p, rel=1e-5)
        assert res.tstar == pytest.approx(tstar_theory, rel=1e-6)

    def test_spreading_analytical_derivative(self):
        """Spreading relies on analytical dX/dp. Verify perfectly matches finite difference."""
        h = np.array([500.0, 1000.0, 1500.0])
        v = np.array([3000.0, 4500.0, 6000.0])
        
        # Arbitrary valid p
        p = 0.0001
        
        # Definition of X(p)
        def X_of_p(p_val):
            eta = np.sqrt(1.0 / v**2 - p_val**2)
            return np.sum(h * p_val / eta)
            
        X_target = X_of_p(p)
        
        # 1. Central finite difference for true dX/dp
        eps = 1e-8
        dXdp_fd = (X_of_p(p + eps) - X_of_p(p - eps)) / (2 * eps)
        
        # 2. Analytical dX/dp using internal q-derivatives
        vmax = float(np.max(v))
        lmd = v / vmax
        q = p * vmax / np.sqrt(1.0 - (p * vmax)**2)
        
        dXdq = offset_dq(q, h, lmd)
        dqdp = vmax / (1.0 - (p * vmax)**2)**1.5
        dXdp_analytic = dXdq * dqdp
        
        # Prove the code's analytical derivatives precisely match numerical math
        assert dXdp_analytic == pytest.approx(dXdp_fd, rel=1e-5)
        
        # 3. Verify the final spreading factor formula computes correctly
        # The current implementation produces spreading = distance * velocity in homogeneous media.
        cos_is = np.sqrt(1.0 - (p * v[0])**2)
        cos_ir = np.sqrt(1.0 - (p * v[-1])**2)
        L_theory = np.sqrt(X_target * abs(dXdp_analytic) * cos_is * cos_ir / max(p, 1e-15))
        
        segments = [{
            "h": h, "v": v, "vp": v, "vs": v/1.732, "rho": v*0.5+1000.0,
            "qp": v*0 + 500.0, "qs": v*0 + 250.0, "phase": "P", 
            "start_z": 0.0, "end_z": 3000.0
        }]
        
        # Run solver exactly to the target X
        res = laytracer.solve(
            h, v, segments, [], epicentral_dist=X_target, z_src=0.0, z_rcv=3000.0,
            requested={"travel_times", "rays", "ray_parameters", "tstar", "spreading", "trans_product"}, tol=1e-10
        )
        
        assert res.ray_parameter == pytest.approx(p, rel=1e-5)
        assert res.spreading == pytest.approx(L_theory, rel=1e-6)

    def test_offset_residual_matches_target(self):
        """After solving, verify the returned ray parameter reproduces the target offset."""
        h = np.array([500.0, 1000.0, 1500.0])
        v = np.array([3000.0, 4500.0, 6000.0])
        X_target = 7000.0
        
        vmax = float(v.max())
        lmd = v / vmax
        
        segments = [{
            "h": h, "v": v, "vp": v, "vs": v/1.732, "rho": np.ones_like(v)*2500.,
            "qp": np.ones_like(v)*300., "qs": np.ones_like(v)*150., "phase": "P",
            "start_z": 0.0, "end_z": 3000.0
        }]
        
        res = laytracer.solve(
            h, v, segments, [], X_target, 0.0, 3000.0,
            requested={"travel_times", "rays", "ray_parameters"}, tol=1e-10
        )
        
        # Recompute offset from returned p using internal q logic
        q_back = q_from_p(res.ray_parameter, vmax)
        X_back = offset(q_back, h, lmd)
        assert X_back == pytest.approx(X_target, rel=1e-10, abs=1e-6)

    def test_offset_derivatives_fd(self):
        """Direct finite-difference test for X'(q) and X''(q)."""
        rng = np.random.default_rng(0)
        h = rng.uniform(100, 2000, size=5)
        lmd = rng.uniform(0.4, 1.0, size=5)
        q = 2.3
        eps = 1e-4  # larger step for more stable second derivative FD
        
        Xp = offset(q + eps, h, lmd)
        Xm = offset(q - eps, h, lmd)
        X0 = offset(q, h, lmd)
        
        d1_fd = (Xp - Xm) / (2 * eps)
        d2_fd = (Xp - 2*X0 + Xm) / (eps**2)
        
        assert offset_dq(q, h, lmd) == pytest.approx(d1_fd, rel=1e-5)
        # Second derivative FD is less accurate; loosen tolerance slightly
        assert offset_dq2(q, h, lmd) == pytest.approx(d2_fd, rel=1e-2)


# =====================================================================================================================================================================================================================
#  Transmission coefficients
# =====================================================================================================================================================================================================================

class TestTransmission:
    def test_normal_same_medium(self):
        """T = 1 when both sides are identical."""
        T = laytracer.transmission_normal(5000.0, 2700.0, 5000.0, 2700.0)
        assert T == pytest.approx(1.0)

    def test_normal_known_value(self):
        """Check against hand-computed impedance ratio."""
        v1, rho1 = 3000.0, 2200.0
        v2, rho2 = 5000.0, 2700.0
        Z1 = rho1 * v1
        Z2 = rho2 * v2
        expected = 2 * Z1 / (Z1 + Z2)
        T = laytracer.transmission_normal(v1, rho1, v2, rho2)
        assert T == pytest.approx(expected, rel=1e-10)

    def test_angle_reduces_to_normal_at_p0(self):
        """Angle-dependent RT coefficients at normal incidence (p=0) match simple theory."""
        vp1, vs1, rho1 = 4000.0, 2000.0, 2500.0
        vp2, vs2, rho2 = 5000.0, 2800.0, 2700.0
        
        # At exactly p=0, Zoeppritz reduces to simple impedance ratios
        RT = laytracer.psv_rt_coefficients(0.0, vp1, vs1, rho1, vp2, vs2, rho2)
        
        # 1. Tpp must match the P-wave impedance-based formula
        T_normal_p = laytracer.transmission_normal(vp1, rho1, vp2, rho2)
        assert abs(RT["Tpp"]) == pytest.approx(T_normal_p, rel=1e-10)

        # 2. Tss must match the S-wave impedance-based formula
        T_normal_s = laytracer.transmission_normal(vs1, rho1, vs2, rho2)
        assert abs(RT["Tss"]) == pytest.approx(T_normal_s, rel=1e-10)

        # 3. Converted modes (P<->SV) must vanish exactly (at numerical precision)
        for key in ["Rps", "Tps", "Rsp", "Tsp"]:
            assert abs(RT[key]) == pytest.approx(0.0, abs=1e-15)

    def test_transmission_positive(self):
        """Transmission coefficient magnitude is positive."""
        RT = laytracer.psv_rt_coefficients(
            0.0001, 3000.0, 1500.0, 2200.0, 5000.0, 2800.0, 2700.0
        )
        assert abs(RT["Tpp"]) > 0

    def test_zoeppritz_converted_modes_vanish_at_normal_incidence(self):
        """At p=0, Rps, Tps, Rsp, Tsp must be exactly zero."""
        vp1, vs1, rho1 = 4000.0, 2000.0, 2500.0
        vp2, vs2, rho2 = 5000.0, 2800.0, 2700.0
        RTp = laytracer.psv_rt_coefficients(0.0, vp1, vs1, rho1, vp2, vs2, rho2)
        assert abs(RTp["Rps"]) == pytest.approx(0.0, abs=1e-8)
        assert abs(RTp["Tps"]) == pytest.approx(0.0, abs=1e-8)
        assert abs(RTp["Rsp"]) == pytest.approx(0.0, abs=1e-8)
        assert abs(RTp["Tsp"]) == pytest.approx(0.0, abs=1e-8)

    def test_sh_angle_reduces_to_normal_at_p0(self):
        """SH coefficients at normal incidence match shear impedance theory."""
        vs1, rho1 = 2000.0, 2500.0
        vs2, rho2 = 2800.0, 2700.0

        RT = laytracer.sh_rt_coefficients(0.0, vs1, rho1, vs2, rho2)
        expected_t = laytracer.transmission_normal(vs1, rho1, vs2, rho2)
        expected_r = (rho1 * vs1 - rho2 * vs2) / (rho1 * vs1 + rho2 * vs2)

        assert abs(RT["Tshsh"]) == pytest.approx(expected_t, rel=1e-10)
        assert abs(RT["Rshsh"]) == pytest.approx(abs(expected_r), rel=1e-10)

    def test_sh_normalized_energy_conservation_subcritical(self):
        """Normalized SH coefficients conserve normal energy flux below critical."""
        vs1, rho1 = 2000.0, 2500.0
        vs2, rho2 = 2800.0, 2700.0
        angles = np.deg2rad([0.0, 15.0, 30.0, 40.0])
        p = np.sin(angles) / vs1

        RT = laytracer.sh_rt_coefficients(p, vs1, rho1, vs2, rho2)
        R_norm = laytracer.normalize_rt_coefficient(
            RT["Rshsh"], p, vs1, rho1, vs1, rho1,
        )
        T_norm = laytracer.normalize_rt_coefficient(
            RT["Tshsh"], p, vs1, rho1, vs2, rho2,
        )

        energy_sum = np.abs(R_norm) ** 2 + np.abs(T_norm) ** 2
        np.testing.assert_allclose(energy_sum, np.ones_like(energy_sum), rtol=1e-10)

    def test_sh_postcritical_reflection_and_transmitted_flux(self):
        """Post-critical transmitted SH is evanescent: |R|=1 and normal flux is zero."""
        vs1, rho1 = 2000.0, 2500.0
        vs2, rho2 = 4000.0, 2700.0
        p = 0.35e-3  # between 1/vs2 and 1/vs1

        RT = laytracer.sh_rt_coefficients(p, vs1, rho1, vs2, rho2)
        eta1 = np.lib.scimath.sqrt(1.0 / vs1**2 - p**2)
        eta2 = np.lib.scimath.sqrt(1.0 / vs2**2 - p**2)
        zeta1 = rho1 * vs1**2 * eta1
        zeta2 = rho2 * vs2**2 * eta2

        assert abs(RT["Rshsh"]) == pytest.approx(1.0, rel=1e-12)
        transmitted_flux_ratio = np.real(zeta2) / np.real(zeta1) * abs(RT["Tshsh"]) ** 2
        assert transmitted_flux_ratio == pytest.approx(0.0, abs=1e-14)

    def test_q_form_matches_p_form_away_from_grazing(self):
        """Coefficients evaluated from q agree with the p form where p does not cancel."""
        vp1, vs1, rho1 = 5000.0, 2900.0, 2600.0
        vp2, vs2, rho2 = 3500.0, 2000.0, 2300.0
        vmax = vp1
        q = np.array([0.0, 0.1, 1.0, 10.0])
        p = q / (vmax * np.sqrt(1.0 + q * q))

        RT_p = laytracer.psv_rt_coefficients(p, vp1, vs1, rho1, vp2, vs2, rho2)
        RT_q = laytracer.psv_rt_coefficients(
            p, vp1, vs1, rho1, vp2, vs2, rho2, q=q, vmax=vmax
        )
        for key in RT_p:
            np.testing.assert_allclose(RT_q[key], RT_p[key], rtol=1e-12, atol=1e-15)

        SH_p = laytracer.sh_rt_coefficients(p, vs1, rho1, vs2, rho2)
        SH_q = laytracer.sh_rt_coefficients(p, vs1, rho1, vs2, rho2, q=q, vmax=vmax)
        for key in SH_p:
            np.testing.assert_allclose(SH_q[key], SH_p[key], rtol=1e-12, atol=1e-15)

        N_p = laytracer.normalize_rt_coefficient(RT_p["Tps"], p, vp1, rho1, vs2, rho2)
        N_q = laytracer.normalize_rt_coefficient(
            RT_q["Tps"], p, vp1, rho1, vs2, rho2, q=q, vmax=vmax
        )
        np.testing.assert_allclose(N_q, N_p, rtol=1e-12, atol=1e-15)

    @pytest.mark.parametrize("q", [1e3, 1e6, 1e8])
    def test_psv_normalized_energy_conservation_near_grazing(self, q):
        """Normalized P-SV coefficients from q conserve energy flux near grazing."""
        vp1, vs1, rho1 = 5000.0, 2900.0, 2600.0  # fastest medium, grazing P
        vp2, vs2, rho2 = 3500.0, 2000.0, 2300.0
        p = q / (vp1 * np.sqrt(1.0 + q * q))
        kw = {"q": q, "vmax": vp1}

        RT = laytracer.psv_rt_coefficients(p, vp1, vs1, rho1, vp2, vs2, rho2, **kw)
        normalized = [
            laytracer.normalize_rt_coefficient(RT["Rpp"], p, vp1, rho1, vp1, rho1, **kw),
            laytracer.normalize_rt_coefficient(RT["Rps"], p, vp1, rho1, vs1, rho1, **kw),
            laytracer.normalize_rt_coefficient(RT["Tpp"], p, vp1, rho1, vp2, rho2, **kw),
            laytracer.normalize_rt_coefficient(RT["Tps"], p, vp1, rho1, vs2, rho2, **kw),
        ]
        energy_sum = sum(abs(value) ** 2 for value in normalized)
        assert energy_sum == pytest.approx(1.0, abs=1e-12)

    def test_q_and_vmax_must_be_given_together(self):
        """q without vmax, or vmax without q, is rejected."""
        with pytest.raises(ValueError, match="together"):
            laytracer.psv_rt_coefficients(
                1e-4, 5000.0, 2900.0, 2600.0, 3500.0, 2000.0, 2300.0, q=1.0
            )
        with pytest.raises(ValueError, match="together"):
            laytracer.sh_rt_coefficients(1e-4, 2900.0, 2600.0, 2000.0, 2300.0, vmax=5000.0)


# =====================================================================================================================================================================================================================
#  t* computation
# =====================================================================================================================================================================================================================


class TestTstar:
    def test_tstar_single_layer_vertical(self):
        """t* = h / (v * Q) for a vertical ray in a single layer."""
        df = pd.DataFrame({
            "Depth": [0.0], "Vp": [5000.0], "Vs": [2887.0],
            "Rho": [2700.0], "Qp": [500.0], "Qs": [250.0],
        })
        stack = laytracer.build_layer_stack(df, z_src=0.0, z_rcv=3000.0)
        h = stack.h
        v = stack.vp
        segments = [{
            "h": h, "v": v, "vp": stack.vp, "vs": stack.vs, "rho": stack.rho,
            "qp": stack.qp, "qs": stack.qs, "phase": "P", 
            "start_z": 0.0, "end_z": 3000.0
        }]
        
        res = laytracer.solve(
            h, v, segments, [], epicentral_dist=0.0, z_src=0.0, z_rcv=3000.0,
            requested={"travel_times", "rays", "ray_parameters", "tstar", "spreading", "trans_product"},
        )
        expected = 3000.0 / 5000.0 / 500.0  # h / v / Q = tt / Q
        assert res.tstar == pytest.approx(expected, rel=1e-4)

    def test_tstar_uniform_Q(self):
        """When Q is constant everywhere, t* = tt / Q."""
        Q = 300.0
        df = pd.DataFrame({
            "Depth": [0.0, 1000.0, 2000.0],
            "Vp": [3000.0, 4500.0, 6000.0],
            "Vs": [1500.0, 2250.0, 3000.0],
            "Rho": [2200.0, 2500.0, 2800.0],
            "Qp": [Q, Q, Q],
            "Qs": [Q / 2, Q / 2, Q / 2],
        })
        stack = laytracer.build_layer_stack(df, z_src=100.0, z_rcv=2500.0)
        
        h = stack.h
        v = stack.vp
        segments = [{
            "h": h, "v": v, "vp": stack.vp, "vs": stack.vs, "rho": stack.rho,
            "qp": stack.qp, "qs": stack.qs, "phase": "P", 
            "start_z": 100.0, "end_z": 2500.0
        }]
        
        res = laytracer.solve(
            h, v, segments, [], epicentral_dist=5000.0, z_src=100.0, z_rcv=2500.0,
            requested={"travel_times", "rays", "ray_parameters", "tstar", "spreading", "trans_product"},
        )
        assert res.tstar == pytest.approx(res.travel_time / Q, rel=1e-4)


# =====================================================================================================================================================================================================================
#  Geometrical spreading
# =====================================================================================================================================================================================================================

class TestSpreading:
    def test_spreading_homogeneous(self):
        """In a homogeneous medium, relative geometrical spreading = distance (ray path length) * velocity."""
        df = pd.DataFrame({
            "Depth": [0.0], "Vp": [5000.0], "Vs": [2887.0],
            "Rho": [2700.0], "Qp": [500.0], "Qs": [250.0],
        })
        stack = laytracer.build_layer_stack(df, z_src=0.0, z_rcv=3000.0)
        
        h = stack.h
        v = stack.vp
        segments = [{
            "h": h, "v": v, "vp": stack.vp, "vs": stack.vs, "rho": stack.rho,
            "qp": stack.qp, "qs": stack.qs, "phase": "P", 
            "start_z": 0.0, "end_z": 3000.0
        }]
        
        X = 4000.0
        z_src, z_rcv = 0.0, 3000.0
        res = laytracer.solve(
            h, v, segments, [], epicentral_dist=X, z_src=z_src, z_rcv=z_rcv,
            requested={"travel_times", "rays", "ray_parameters", "tstar", "spreading", "trans_product"},
        )
        dist = np.sqrt(X**2 + (z_rcv - z_src)**2)
        # Definition: relative spreading = distance * velocity (formally at receiver)
        assert res.spreading == pytest.approx(dist * v[-1], rel=1e-5)

    def test_spreading_equals_distance_in_homogeneous_multilayer(self):
        """Force the solver through multi-layer logic and verify relative geometrical spreading still reduces to distance * velocity."""
        # Build 3 identical layers so it uses general logic (N > 1)
        h = np.array([1000.0, 1000.0, 1000.0])
        v = np.array([5000.0, 5000.0, 5000.0])
        X = 4000.0
        z_src, z_rcv = 0.0, 3000.0

        segments = [{
            "h": h, "v": v, "vp": v, "vs": v/1.732, "rho": np.ones_like(v)*2700.0,
            "qp": np.ones_like(v)*500.0, "qs": np.ones_like(v)*250.0, "phase": "P",
            "start_z": z_src, "end_z": z_rcv,
        }]

        res = laytracer.solve(
            h, v, segments, [], X, z_src, z_rcv, 
            requested={"travel_times", "rays", "ray_parameters", "tstar", "spreading", "trans_product"}, tol=1e-10
        )

        dist = np.sqrt(X**2 + (z_rcv - z_src)**2)
        # Formally use v[-1] at receiver, but all layers have same velocity
        assert res.spreading == pytest.approx(dist * v[-1], rel=1e-5)

    def test_spreading_positive_multilayer(self):
        """Spreading is positive for a multi-layer model."""
        df = _simple_model()
        stack = laytracer.build_layer_stack(df, z_src=500.0, z_rcv=2500.0)
        
        h = stack.h
        v = stack.vp
        segments = [{
            "h": h, "v": v, "vp": stack.vp, "vs": stack.vs, "rho": stack.rho,
            "qp": stack.qp, "qs": stack.qs, "phase": "P", 
            "start_z": 500.0, "end_z": 2500.0
        }]
        
        res = laytracer.solve(
            h, v, segments, [], epicentral_dist=5000.0, z_src=500.0, z_rcv=2500.0,
            requested={"travel_times", "rays", "ray_parameters", "tstar", "spreading", "trans_product"},
        )
        assert res.spreading is not None
        assert res.spreading > 0

    def test_reflected_spreading_uses_receiver_side_velocity(self):
        """An upgoing final leg must use its shallow receiver velocity."""
        h_leg = np.array([1000.0, 1000.0])
        v_leg = np.array([3000.0, 5000.0])
        common = {
            "h": h_leg,
            "v": v_leg,
            "vp": v_leg,
            "vs": v_leg / 1.732,
            "rho": np.array([2200.0, 2500.0]),
            "qp": np.array([200.0, 300.0]),
            "qs": np.array([100.0, 150.0]),
            "phase": "P",
        }
        segments = [
            {**common, "start_z": 0.0, "end_z": 2000.0},
            {**common, "start_z": 2000.0, "end_z": 0.0},
        ]
        h = np.concatenate([h_leg, h_leg])
        v = np.concatenate([v_leg, v_leg])
        target = 5000.0
        res = laytracer.solve(
            h,
            v,
            segments,
            [],
            target,
            z_src=0.0,
            z_rcv=0.0,
            requested={"travel_times", "ray_parameters", "spreading"},
            tol=1e-10,
        )

        p = res.ray_parameter
        vmax = float(v.max())
        q = q_from_p(p, vmax)
        dxdq = offset_dq(q, h, v / vmax)
        dxdp = dxdq * vmax / (1.0 - (p * vmax) ** 2) ** 1.5
        endpoint_cosine = np.sqrt(1.0 - (p * 3000.0) ** 2)
        expected = np.sqrt(target * abs(dxdp) * endpoint_cosine**2 / p)
        assert res.spreading == pytest.approx(expected, rel=1e-10)


class TestRequestedPropertyValidation:
    def test_tstar_requires_q_for_traversed_phase(self):
        h = np.array([500.0, 500.0])
        v = np.array([3000.0, 4000.0])
        segment = {
            "h": h, "v": v, "vp": v, "vs": v / 1.732,
            "rho": np.array([2200.0, 2400.0]),
            "qp": None, "qs": None, "phase": "P",
            "start_z": 0.0, "end_z": 1000.0,
        }
        with pytest.raises(ValueError, match="QP is required"):
            laytracer.solve(
                h, v, [segment], [], 1000.0, 0.0, 1000.0,
                requested={"travel_times", "tstar"},
            )

    def test_horizontal_fast_path_requires_q_when_tstar_requested(self):
        model = pd.DataFrame({
            "Depth": [0.0],
            "Vp": [3000.0],
            "Vs": [1700.0],
        })
        with pytest.raises(ValueError, match="Qp is required"):
            laytracer.trace_rays(
                np.array([0.0, 0.0, 100.0]),
                np.array([1000.0, 0.0, 100.0]),
                model,
                requested={"travel_times", "tstar"},
                verbose=False,
            )

    def test_coefficients_require_density_only_when_requested(self):
        h = np.array([500.0, 500.0])
        v = np.array([3000.0, 4000.0])
        segment = {
            "h": h, "v": v, "vp": v, "vs": v / 1.732,
            "rho": None, "qp": np.array([200.0, 200.0]),
            "qs": np.array([100.0, 100.0]), "phase": "P",
            "start_z": 0.0, "end_z": 1000.0,
        }
        result = laytracer.solve(
            h, v, [segment], [], 1000.0, 0.0, 1000.0,
            requested={"travel_times"},
        )
        assert np.isfinite(result.travel_time)
        with pytest.raises(ValueError, match="Rho is required"):
            laytracer.solve(
                h, v, [segment], [], 1000.0, 0.0, 1000.0,
                requested={"travel_times", "trans_product"},
            )

    def test_complex_product_preserves_phase_and_legacy_magnitude(self):
        h = np.array([500.0, 500.0])
        vp = np.array([3000.0, 4500.0])
        segment = {
            "h": h, "v": vp, "vp": vp,
            "vs": np.array([1700.0, 2500.0]),
            "rho": np.array([2200.0, 2500.0]),
            "qp": np.array([200.0, 300.0]),
            "qs": np.array([100.0, 150.0]),
            "phase": "P", "start_z": 0.0, "end_z": 1000.0,
        }
        result = laytracer.solve(
            h,
            vp,
            [segment],
            [],
            1200.0,
            0.0,
            1000.0,
            requested={
                "travel_times", "trans_product",
                "complex_coefficient_product",
            },
        )
        assert np.iscomplexobj(result.complex_coefficient_product)
        assert result.trans_product == pytest.approx(
            abs(result.complex_coefficient_product), rel=1e-12
        )

# =====================================================================================================================================================================================================================
#  Brewster-angle detection
# =====================================================================================================================================================================================================================

def _ammon_model_rt(n=1000):
    """Compute RT coefficients for Ammon's crust/mantle test case.

    Returns (RT_P, angle_P, RT_SV, angle_SV).
    """
    # Parameters in m/s and kg/m^3
    mi_vp, mi_vs, mi_rho = 4.98e3, 2.9e3, 2667.0
    mt_vp, mt_vs, mt_rho = 8.00e3, 4.6e3, 3380.0

    # Ray parameters in s/m
    p_P = np.linspace(0, 1.0 / mi_vp, n + 1)
    p_SV = np.linspace(0, 1.0 / mi_vs, n + 1)

    RT_P = laytracer.psv_rt_coefficients(
        p_P, mi_vp, mi_vs, mi_rho, mt_vp, mt_vs, mt_rho,
    )
    RT_SV = laytracer.psv_rt_coefficients(
        p_SV, mi_vp, mi_vs, mi_rho, mt_vp, mt_vs, mt_rho,
    )
    angle_P = np.rad2deg(np.arcsin(np.clip(p_P * mi_vp, -1, 1)))
    angle_SV = np.rad2deg(np.arcsin(np.clip(p_SV * mi_vs, -1, 1)))
    return RT_P, angle_P, RT_SV, angle_SV


class TestBrewsterAngles:
    """Tests for :func:`laytracer.find_brewster_angles`."""

    def test_no_brewster_for_identical_media(self):
        """Identical half-spaces produce no Brewster angles."""
        n = 500
        p = np.linspace(0, 1.0 / 5000.0, n + 1)
        RT = laytracer.psv_rt_coefficients(
            p, 5000.0, 2887.0, 2700.0, 5000.0, 2887.0, 2700.0,
        )
        angles = np.rad2deg(np.arcsin(np.clip(p * 5000.0, -1, 1)))
        result = laytracer.find_brewster_angles(RT, angles)
        assert result == {}

    def test_p_incident_rps_brewster(self):
        """For Ammon model, |Rps| has a Brewster angle near 37.9°."""
        RT_P, angle_P, _, _ = _ammon_model_rt()
        result = laytracer.find_brewster_angles(RT_P, angle_P, keys=["Rps"])
        assert "Rps" in result
        assert len(result["Rps"]) == 1
        assert result["Rps"][0] == pytest.approx(37.9, abs=0.5)

    def test_sv_incident_rss_brewster(self):
        """For Ammon model, |Rss| has a Brewster angle near 19.8°."""
        _, _, RT_SV, angle_SV = _ammon_model_rt()
        result = laytracer.find_brewster_angles(RT_SV, angle_SV, keys=["Rss"])
        assert "Rss" in result
        assert len(result["Rss"]) == 1
        assert result["Rss"][0] == pytest.approx(19.8, abs=0.5)

    def test_sv_incident_rsp_two_brewsters(self):
        """For Ammon model, |Rsp| has two Brewster angles near 21° and 40°."""
        _, _, RT_SV, angle_SV = _ammon_model_rt()
        result = laytracer.find_brewster_angles(RT_SV, angle_SV, keys=["Rsp"])
        assert "Rsp" in result
        assert len(result["Rsp"]) == 2
        assert result["Rsp"][0] == pytest.approx(21.0, abs=1.0)
        assert result["Rsp"][1] == pytest.approx(40.0, abs=1.0)

    def test_sh_reflection_zero_matches_oblique_impedance(self):
        """For Ammon model, |Rshsh| vanishes where oblique SH impedances match."""
        vs1, rho1 = 2.9e3, 2667.0
        vs2, rho2 = 4.6e3, 3380.0
        z1 = rho1 * vs1
        z2 = rho2 * vs2
        p_zero = np.sqrt(
            (z2**2 - z1**2) / (z2**2 * vs2**2 - z1**2 * vs1**2)
        )
        angle_zero = np.rad2deg(np.arcsin(p_zero * vs1))

        RT = laytracer.sh_rt_coefficients(p_zero, vs1, rho1, vs2, rho2)

        assert angle_zero == pytest.approx(35.17, abs=0.01)
        assert abs(RT["Rshsh"]) == pytest.approx(0.0, abs=1e-12)

    def test_sh_reflection_brewster_detected(self):
        """For Ammon model, |Rshsh| has a Brewster-like zero near 35.17°."""
        vs1, rho1 = 2.9e3, 2667.0
        vs2, rho2 = 4.6e3, 3380.0
        p = np.linspace(0, 1.0 / vs1, 5000 + 1)
        RT = laytracer.sh_rt_coefficients(p, vs1, rho1, vs2, rho2)
        angles = np.rad2deg(np.arcsin(np.clip(p * vs1, -1, 1)))

        result = laytracer.find_brewster_angles(RT, angles, keys=["Rshsh"])

        assert "Rshsh" in result
        assert len(result["Rshsh"]) == 1
        assert result["Rshsh"][0] == pytest.approx(35.17, abs=0.2)

    def test_keys_filter(self):
        """Only requested keys appear in the output."""
        RT_P, angle_P, _, _ = _ammon_model_rt()
        result = laytracer.find_brewster_angles(RT_P, angle_P, keys=["Tpp"])
        # Tpp has no Brewster minimum below 0.05, so it should be absent
        assert "Tpp" not in result
        assert "Rps" not in result  # not requested

    def test_threshold_controls_sensitivity(self):
        """Raising the threshold may detect more minima."""
        RT_P, angle_P, _, _ = _ammon_model_rt()
        strict = laytracer.find_brewster_angles(
            RT_P, angle_P, keys=["Rps"], threshold=0.001,
        )
        loose = laytracer.find_brewster_angles(
            RT_P, angle_P, keys=["Rps"], threshold=0.1,
        )
        # Loose threshold should find at least as many as strict
        n_strict = len(strict.get("Rps", []))
        n_loose = len(loose.get("Rps", []))
        assert n_loose >= n_strict

    def test_angles_must_match_the_coefficients(self):
        coefficients, angles = _ammon_model_rt()[:2]
        with pytest.raises(ValueError, match="angles has 1000 values"):
            laytracer.find_brewster_angles(coefficients, angles[:-1])


class TestCriticalAngles:
    """Tests for :func:`laytracer.critical_angle` and :func:`laytracer.find_critical_angles`."""

    def test_critical_angle_known_value(self):
        """A faster outgoing wave must yield the textbook critical angle."""
        angle = laytracer.critical_angle(2.9, 8.0)
        assert angle == pytest.approx(np.rad2deg(np.arcsin(2.9 / 8.0)))

    def test_critical_angle_none_when_outgoing_is_slower(self):
        """No critical angle exists when the outgoing wave is not faster."""
        assert laytracer.critical_angle(4.98, 4.6) is None
        assert laytracer.critical_angle(4.98, 4.98) is None

    def test_find_critical_angles_mapping(self):
        """Dictionary input should preserve labels and omit absent angles by default."""
        result = laytracer.find_critical_angles(
            2.9,
            {"T(P)": 8.0, "R(P)": 4.98, "T(SV)": 4.6},
        )
        assert set(result) == {"T(P)", "R(P)", "T(SV)"}
        assert result["T(P)"] == pytest.approx(np.rad2deg(np.arcsin(2.9 / 8.0)))
        assert result["R(P)"] == pytest.approx(np.rad2deg(np.arcsin(2.9 / 4.98)))
        assert result["T(SV)"] == pytest.approx(np.rad2deg(np.arcsin(2.9 / 4.6)))

    def test_find_critical_angles_include_none(self):
        """include_none should keep labels without a critical angle."""
        result = laytracer.find_critical_angles(
            4.98,
            {"T(P)": 8.0, "T(SV)": 4.6},
            include_none=True,
        )
        assert result["T(P)"] == pytest.approx(np.rad2deg(np.arcsin(4.98 / 8.0)))
        assert result["T(SV)"] is None


UPPER, LOWER = (3000.0, 1700.0, 2300.0), (4500.0, 2600.0, 2600.0)


def _welded_contact(p, upper, lower, incident):
    """Reflected P and SV and transmitted P and SV of a plane wave from above.

    Solves the continuity of displacement and traction.  The media are
    ``(vp, vs, rho)``.  A P displacement is positive along the ray and an SV
    displacement where its horizontal part points forward; the vertical
    slowness of an evanescent wave is imaginary and positive.
    """
    def wave(medium, phase, down):
        vp, vs, rho = medium
        mu = rho * vs**2
        lam = rho * vp**2 - 2.0 * mu
        v = vp if phase == "P" else vs
        sign = 1.0 if down else -1.0
        eta = np.sqrt(complex(1.0 / v**2 - p**2))
        ux, uz = (p * v, sign * eta * v) if phase == "P" else (eta * v, -sign * p * v)
        return np.array([
            ux, uz,
            lam * (p * ux + sign * eta * uz) + 2.0 * mu * sign * eta * uz,
            mu * (sign * eta * ux + p * uz),
        ])

    matrix = np.column_stack([
        wave(upper, "P", False), wave(upper, "SV", False),
        -wave(lower, "P", True), -wave(lower, "SV", True),
    ])
    scale = np.abs(matrix).max(axis=1)
    return np.linalg.solve(matrix / scale[:, None], -wave(upper, incident, True) / scale)


class TestSignsAndPhases:
    """The signs that the magnitudes and the energy balance do not show."""

    @pytest.mark.parametrize("p", [0.0, 1e-4, 2e-4, 2.6e-4])     # 1/4500 s/m is critical
    @pytest.mark.parametrize("upper, lower", [(UPPER, LOWER), (LOWER, UPPER)])
    def test_psv_coefficients_solve_the_boundary_conditions(self, p, upper, lower):
        actual = laytracer.psv_rt_coefficients(p, *upper, *lower)
        vmax = max(upper[0], lower[0])
        from_q = actual if p * vmax >= 1.0 else laytracer.psv_rt_coefficients(
            p, *upper, *lower, q=p * vmax / np.sqrt(1.0 - (p * vmax) ** 2), vmax=vmax
        )
        for incident, v, keys in (("P", upper[0], ("Rpp", "Rps", "Tpp", "Tps")),
                                  ("SV", upper[1], ("Rsp", "Rss", "Tsp", "Tss"))):
            if p * v >= 1.0:
                continue                                        # no incident wave
            expected = _welded_contact(p, upper, lower, incident)
            for result in (actual, from_q):
                np.testing.assert_allclose(
                    [complex(result[key]) for key in keys], expected, rtol=1e-9, atol=1e-12
                )

    @pytest.mark.parametrize("kind, out, z_rcv", [
        ("reflect", "P", 700.0), ("reflect", "SV", 700.0),
        ("transmit", "P", 1300.0), ("transmit", "SV", 1300.0),
    ])
    def test_normalized_interaction(self, kind, out, z_rcv):
        """The energy-flux factor uses the velocity and density on the side of each wave."""
        model = _simple_model()
        itinerary = laytracer.RayItinerary("P", [laytracer.Interaction(1000.0, kind, out)])
        standard, normalized = (
            laytracer.trace_rays(
                [0.0, 0.0, 200.0], [600.0, 0.0, z_rcv], model, itinerary=itinerary,
                transcoef_method=method,
                requested={"travel_times", "ray_parameters", "complex_coefficient_product"},
            )
            for method in ("standard", "normalized")
        )
        layer = model.iloc[0 if kind == "reflect" else 1]
        p, v = standard.ray_parameters[0], layer["Vp" if out == "P" else "Vs"]

        def flux(velocity, density):
            return velocity * density * np.sqrt(1.0 - (p * velocity) ** 2)

        factor = np.sqrt(flux(v, layer["Rho"]) / flux(3000.0, 2200.0))
        np.testing.assert_allclose(
            normalized.complex_coefficient_product,
            standard.complex_coefficient_product * factor, rtol=1e-12,
        )

    def test_vertical_reflection(self):
        result = laytracer.trace_rays(
            [0.0, 0.0, 200.0], [0.0, 0.0, 300.0], _simple_model(), reflection=[(1000.0, "P")],
            requested={"travel_times", "trans_product", "complex_coefficient_product"},
        )
        z1, z2 = 3000.0 * 2200.0, 4500.0 * 2500.0
        expected = (z2 - z1) / (z2 + z1)
        assert result.complex_coefficient_product[0] == pytest.approx(expected, rel=1e-12)
        assert result.trans_product[0] == pytest.approx(expected, rel=1e-12)


def test_tstar_of_a_horizontal_s_ray_uses_qs():
    result = laytracer.trace_rays(
        [0.0, 0.0, 500.0], [900.0, 0.0, 500.0], _simple_model(), source_phase="SV",
        requested={"travel_times", "tstar"},
    )
    assert result.tstar[0] == pytest.approx(900.0 / 1500.0 / 100.0)


@pytest.mark.parametrize("vs", [-800.0, np.nan])
def test_coefficients_need_the_s_velocity_of_both_sides(vs):
    medium = (3000.0, vs, 2200.0)
    for (vp1, vs1, rho1), (vp2, vs2, rho2) in ((medium, UPPER), (UPPER, medium)):
        with pytest.raises(ValueError, match="positive in a solid and 0 in a fluid"):
            laytracer.psv_rt_coefficients(1e-4, vp1, vs1, rho1, vp2, vs2, rho2)
        with pytest.raises(ValueError, match="positive in a solid and 0 in a fluid"):
            laytracer.sh_rt_coefficients(1e-4, vs1, rho1, vs2, rho2)
