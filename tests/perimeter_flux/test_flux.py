"""Pytest test suite for Stage 2 per-period convex-hull ACPF flux computation."""

from __future__ import annotations

import math

import pytest

from perimeter_flux.config import (
    DEFAULT_P_ATM_PA,
    DEFAULT_T_AIR_K,
    KG_PER_S_TO_T_PER_HR,
    ACPFConfig,
    ErrorBar,
    WindMode,
)
from perimeter_flux.flux import (
    ASVObservation,
    co2_mass_per_ppm_kg_m3,
    compute_period_flux,
    effective_mblh_m,
)
from perimeter_flux.geodesy import project_latlon_to_local_en
from perimeter_flux.sample_data import ACAPULCO_EDDY_VERTICES, IDL_EQUATOR_EDDY_VERTICES


def _make_acapulco_observations(
    *,
    u_wind: float = 6.5,
    v_wind: float = -3.2,
    base_co2: float = 420.0,
    grad_x_ppm_per_m: float = -1.5e-5,
    grad_y_ppm_per_m: float = 0.8e-5,
) -> list[ASVObservation]:
    """Build 6 Oshen ASV observations on the Acapulco eddy with an exact linear EN CO2 field."""
    lats = [p[0] for p in ACAPULCO_EDDY_VERTICES]
    lons = [p[1] for p in ACAPULCO_EDDY_VERTICES]
    xy_m, _, _ = project_latlon_to_local_en(lats, lons)

    obs: list[ASVObservation] = []
    for idx, (lat, lon) in enumerate(ACAPULCO_EDDY_VERTICES):
        c = base_co2 + grad_x_ppm_per_m * float(xy_m[idx, 0]) + grad_y_ppm_per_m * float(xy_m[idx, 1])
        obs.append(
            ASVObservation(
                asv_id=f"Oshen{idx + 1}",
                latitude=lat,
                longitude=lon,
                u_wind=u_wind,
                v_wind=v_wind,
                co2_1=c,
                co2_2=c,
            )
        )
    return obs


class TestThermodynamics:
    """Verify hydrostatic effective MBLH and ideal-gas CO2 mass scaling."""

    def test_effective_mblh_hydrostatic_and_small_limit(self):
        h_eff_1000 = effective_mblh_m(1000.0, DEFAULT_T_AIR_K)
        assert h_eff_1000 < 1000.0
        assert math.isclose(h_eff_1000, 943.9, rel_tol=1e-3)

        # Small-H_MBL linear limit: H_eff / H_MBL -> 1 accurately (expm1 stability)
        h_small = 1e-4
        assert math.isclose(effective_mblh_m(h_small, DEFAULT_T_AIR_K) / h_small, 1.0, rel_tol=1e-8)

        with pytest.raises(ValueError):
            effective_mblh_m(0.0)
        with pytest.raises(ValueError):
            effective_mblh_m(-100.0)
        with pytest.raises(ValueError):
            effective_mblh_m(1000.0, t_air_k=0.0)
        with pytest.raises(ValueError):
            effective_mblh_m(float("nan"))

    def test_co2_mass_per_ppm_ideal_gas_scaling(self):
        kappa_std = co2_mass_per_ppm_kg_m3(DEFAULT_T_AIR_K, DEFAULT_P_ATM_PA)
        assert math.isclose(kappa_std, 1.8297e-6, rel_tol=1e-3)

        # Linear in pressure, inverse in temperature
        assert math.isclose(
            co2_mass_per_ppm_kg_m3(DEFAULT_T_AIR_K, 2.0 * DEFAULT_P_ATM_PA),
            2.0 * kappa_std,
            rel_tol=1e-12,
        )
        assert math.isclose(
            co2_mass_per_ppm_kg_m3(2.0 * DEFAULT_T_AIR_K, DEFAULT_P_ATM_PA),
            0.5 * kappa_std,
            rel_tol=1e-12,
        )

        with pytest.raises(ValueError):
            co2_mass_per_ppm_kg_m3(t_air_k=-10.0)
        with pytest.raises(ValueError):
            co2_mass_per_ppm_kg_m3(p_atm_pa=0.0)


class TestAnalyticalBoxFluxAndInvariants:
    """Verify exact Divergence Theorem flux, sign convention, background invariance, and closure."""

    def test_exact_analytical_linear_gradient_on_acapulco_hexagon(self):
        u, v = 6.5, -3.2
        gx, gy = -1.5e-5, 0.8e-5  # grad(c) dot w = -9.75e-5 - 2.56e-5 = -1.231e-4 < 0 -> net uptake (+)
        mblh = 900.0
        obs = _make_acapulco_observations(u_wind=u, v_wind=v, grad_x_ppm_per_m=gx, grad_y_ppm_per_m=gy)

        res = compute_period_flux(obs, mblh_m=mblh)
        assert res.error_bar is ErrorBar.STABLE
        assert res.n_asvs_total == 6
        assert res.n_asvs_hull == 6
        assert len(res.edges) == 6

        kappa = co2_mass_per_ppm_kg_m3(DEFAULT_T_AIR_K, DEFAULT_P_ATM_PA)
        h_eff = effective_mblh_m(mblh, DEFAULT_T_AIR_K)
        expected_cdrr = KG_PER_S_TO_T_PER_HR * kappa * h_eff * (-(gx * u + gy * v)) * res.hull_area_m2

        assert expected_cdrr > 0.0  # Positive = net ocean CO2 removal/uptake
        assert math.isclose(res.lateral_cdrr_tco2_hr, expected_cdrr, rel_tol=1e-10)
        assert math.isclose(
            res.lateral_cdrr_tco2_km2_hr,
            expected_cdrr / (res.hull_area_m2 * 1e-6),
            rel_tol=1e-12,
        )

        # Reversing wind reverses sign (outgassing < 0)
        obs_rev = _make_acapulco_observations(u_wind=-u, v_wind=-v, grad_x_ppm_per_m=gx, grad_y_ppm_per_m=gy)
        res_rev = compute_period_flux(obs_rev, mblh_m=mblh)
        assert math.isclose(res_rev.lateral_cdrr_tco2_hr, -expected_cdrr, rel_tol=1e-10)

        # Wind orthogonal to CO2 gradient yields zero net flux
        obs_orth = _make_acapulco_observations(
            u_wind=-gy * 1e5, v_wind=gx * 1e5, grad_x_ppm_per_m=gx, grad_y_ppm_per_m=gy
        )
        res_orth = compute_period_flux(obs_orth, mblh_m=mblh)
        assert abs(res_orth.lateral_cdrr_tco2_hr) < 1e-10

    def test_exact_analytical_flux_on_square_and_closure_identity(self):
        # 4-ASV square around (13.4 N, -101.7 W)
        coords = [(13.0, -102.1), (13.0, -101.3), (13.8, -101.3), (13.8, -102.1)]
        lats = [c[0] for c in coords]
        lons = [c[1] for c in coords]
        xy_m, _, _ = project_latlon_to_local_en(lats, lons)
        u, v = 8.0, 2.0
        gx, gy = -2.0e-5, -0.5e-5
        obs = [
            ASVObservation(
                asv_id=f"Oshen{i + 1}",
                latitude=lat,
                longitude=lon,
                u_wind=u,
                v_wind=v,
                co2_1=415.0 + gx * float(xy_m[i, 0]) + gy * float(xy_m[i, 1]),
                co2_2=415.0 + gx * float(xy_m[i, 0]) + gy * float(xy_m[i, 1]),
            )
            for i, (lat, lon) in enumerate(coords)
        ]

        res = compute_period_flux(obs, mblh_m=1000.0)
        kappa = co2_mass_per_ppm_kg_m3()
        h_eff = effective_mblh_m(1000.0)
        expected = KG_PER_S_TO_T_PER_HR * kappa * h_eff * (-(gx * u + gy * v)) * res.hull_area_m2
        assert math.isclose(res.lateral_cdrr_tco2_hr, expected, rel_tol=1e-10)

        # Closure identity: sum(L_e * n_e) == (0, 0)
        closure_x = sum(e.edge_length_m * e.normal_x for e in res.edges)
        closure_y = sum(e.edge_length_m * e.normal_y for e in res.edges)
        assert abs(closure_x) < 1e-9
        assert abs(closure_y) < 1e-9

        # Every normal is unit length, orthogonal to edge, and points outward from centroid
        cx = sum(e.x1_m for e in res.edges) / len(res.edges)
        cy = sum(e.y1_m for e in res.edges) / len(res.edges)
        for edge in res.edges:
            assert math.isclose(math.hypot(edge.normal_x, edge.normal_y), 1.0, rel_tol=1e-12)
            dx = edge.x2_m - edge.x1_m
            dy = edge.y2_m - edge.y1_m
            assert abs(dx * edge.normal_x + dy * edge.normal_y) < 1e-9
            mid_x = 0.5 * (edge.x1_m + edge.x2_m)
            mid_y = 0.5 * (edge.y1_m + edge.y2_m)
            assert (mid_x - cx) * edge.normal_x + (mid_y - cy) * edge.normal_y > 0.0

    def test_background_invariance_adding_1000_ppm(self):
        obs_base = _make_acapulco_observations(base_co2=420.0)
        obs_shifted = _make_acapulco_observations(base_co2=1420.0)

        res_base = compute_period_flux(obs_base, mblh_m=1000.0)
        res_shifted = compute_period_flux(obs_shifted, mblh_m=1000.0)

        assert math.isclose(res_shifted.lateral_cdrr_tco2_hr, res_base.lateral_cdrr_tco2_hr, rel_tol=1e-10)
        assert math.isclose(res_shifted.co2_ref_ppm - res_base.co2_ref_ppm, 1000.0, abs_tol=1e-10)
        for e0, e1 in zip(res_base.edges, res_shifted.edges, strict=True):
            assert math.isclose(e1.edge_outward_flux_tco2_hr, e0.edge_outward_flux_tco2_hr, rel_tol=1e-10)


class TestCanonicalHullOrderingAndInteriorASVs:
    """Verify alphabetical CCW hull anchoring and interior ASV handling."""

    def test_shuffled_inputs_start_at_alphabetically_smallest_hull_asv(self):
        obs = _make_acapulco_observations()
        shuffled = [obs[3], obs[0], obs[5], obs[2], obs[4], obs[1]]

        res = compute_period_flux(shuffled, mblh_m=1000.0)
        assert res.hull_start_asv_id == "Oshen1"
        assert res.edges[0].start_asv_id == "Oshen1"
        # Closed CCW chain: end of edge e == start of edge (e + 1) % N
        for idx, edge in enumerate(res.edges):
            nxt = res.edges[(idx + 1) % len(res.edges)]
            assert edge.end_asv_id == nxt.start_asv_id
        # Signed shoelace area of edge vertices is positive (CCW)
        signed_area2 = sum(e.x1_m * e.y2_m - e.x2_m * e.y1_m for e in res.edges)
        assert signed_area2 > 0.0

    def test_interior_asv_excluded_from_hull_but_included_in_mean_wind_and_box_co2(self):
        # Place Oshen1 at the center of the Acapulco eddy; Oshen2..Oshen6 form the 5-vertex hull
        obs = _make_acapulco_observations(u_wind=5.0, v_wind=0.0, grad_x_ppm_per_m=0.0, grad_y_ppm_per_m=0.0)
        center_lat = sum(p[0] for p in ACAPULCO_EDDY_VERTICES) / 6.0
        center_lon = sum(p[1] for p in ACAPULCO_EDDY_VERTICES) / 6.0
        obs[0] = ASVObservation(
            asv_id="Oshen1",
            latitude=center_lat,
            longitude=center_lon,
            u_wind=11.0,  # Pulls mean wind from 5.0 to (11 + 5*5)/6 = 6.0
            v_wind=0.0,
            co2_1=426.0,  # Pulls box_mean_co2 from 420.0 to 421.0, while co2_ref on hull stays 420.0
            co2_2=426.0,
        )

        res = compute_period_flux(obs, mblh_m=1000.0)
        assert res.error_bar is ErrorBar.STABLE
        assert res.n_asvs_total == 6
        assert res.n_asvs_hull == 5
        assert res.hull_start_asv_id == "Oshen2"
        assert res.edges[0].start_asv_id == "Oshen2"
        assert all(e.start_asv_id != "Oshen1" and e.end_asv_id != "Oshen1" for e in res.edges)

        # Interior ASV contributes to polygon-mean wind & box mean CO2, but not hull co2_ref
        assert math.isclose(res.mean_wind_u, 6.0, abs_tol=1e-12)
        assert math.isclose(res.box_mean_co2_ppm, 421.0, abs_tol=1e-12)
        assert math.isclose(res.co2_ref_ppm, 420.0, abs_tol=1e-12)

        by_id = {d.asv_id: d for d in res.asv_details}
        assert by_id["Oshen1"].on_hull is False
        for k in range(2, 7):
            assert by_id[f"Oshen{k}"].on_hull is True


class TestWindModesAndDivergenceDiagnostic:
    """Verify UNIFORM_MEAN, EXTERNAL, PER_ASV modes and raw wind divergence D_w."""

    def test_biased_anemometer_divergence_diagnostic_and_background_suppression(self):
        # Uniform 420 ppm CO2 everywhere; Oshen1 (furthest North) has a +3 m/s outward North wind bias
        obs = _make_acapulco_observations(
            u_wind=5.0, v_wind=0.0, base_co2=420.0, grad_x_ppm_per_m=0.0, grad_y_ppm_per_m=0.0
        )
        obs[0] = ASVObservation(
            asv_id=obs[0].asv_id,
            latitude=obs[0].latitude,
            longitude=obs[0].longitude,
            u_wind=5.0,
            v_wind=3.0,  # Outward bias on Northernmost vertex -> D_w > 0
            co2_1=420.0,
            co2_2=420.0,
        )

        res_unif = compute_period_flux(obs, 1000.0, config=ACPFConfig(wind_mode=WindMode.UNIFORM_MEAN))
        res_per = compute_period_flux(obs, 1000.0, config=ACPFConfig(wind_mode=WindMode.PER_ASV))
        res_ext = compute_period_flux(
            obs,
            1000.0,
            config=ACPFConfig(wind_mode=WindMode.EXTERNAL),
            external_wind=(4.0, -1.0),
        )

        # Raw local divergence D_w > 0 is identical across all wind modes
        assert res_unif.wind_divergence_m2_s > 1e4
        assert math.isclose(res_per.wind_divergence_m2_s, res_unif.wind_divergence_m2_s, rel_tol=1e-12)
        assert math.isclose(res_ext.wind_divergence_m2_s, res_unif.wind_divergence_m2_s, rel_tol=1e-12)

        # Because c_ref is subtracted, all three modes give exact zero flux on a uniform 420 ppm field
        assert abs(res_unif.lateral_cdrr_tco2_hr) < 1e-12
        assert abs(res_per.lateral_cdrr_tco2_hr) < 1e-12
        assert abs(res_ext.lateral_cdrr_tco2_hr) < 1e-12

    def test_external_wind_mode_uses_external_vector_and_validates_presence(self):
        gx, gy = -1.5e-5, 0.5e-5
        obs = _make_acapulco_observations(u_wind=1.0, v_wind=1.0, grad_x_ppm_per_m=gx, grad_y_ppm_per_m=gy)
        ext_u, ext_v = 10.0, -4.0
        cfg = ACPFConfig(wind_mode=WindMode.EXTERNAL)

        res = compute_period_flux(obs, 1000.0, config=cfg, external_wind=(ext_u, ext_v))
        kappa = co2_mass_per_ppm_kg_m3()
        h_eff = effective_mblh_m(1000.0)
        expected = KG_PER_S_TO_T_PER_HR * kappa * h_eff * (-(gx * ext_u + gy * ext_v)) * res.hull_area_m2
        assert math.isclose(res.lateral_cdrr_tco2_hr, expected, rel_tol=1e-10)

        with pytest.raises(ValueError, match="external_wind"):
            compute_period_flux(obs, 1000.0, config=cfg)

    def test_per_asv_wind_differs_from_uniform_under_spatial_shear(self):
        obs = _make_acapulco_observations(u_wind=5.0, v_wind=0.0, grad_x_ppm_per_m=-2e-5, grad_y_ppm_per_m=0.0)
        # Shear wind strongly on Oshen2 (West) vs Oshen5 (East)
        obs[1] = ASVObservation(
            asv_id=obs[1].asv_id,
            latitude=obs[1].latitude,
            longitude=obs[1].longitude,
            u_wind=9.0,
            v_wind=0.0,
            co2_1=obs[1].co2_1,
            co2_2=obs[1].co2_2,
        )
        res_unif = compute_period_flux(obs, 1000.0, config=ACPFConfig(wind_mode=WindMode.UNIFORM_MEAN))
        res_per = compute_period_flux(obs, 1000.0, config=ACPFConfig(wind_mode=WindMode.PER_ASV))
        assert not math.isclose(res_per.lateral_cdrr_tco2_hr, res_unif.lateral_cdrr_tco2_hr, rel_tol=1e-3)


class TestDualSensorCO2Reconciliation:
    """Verify dual-sensor averaging, discrepancy flagging, fallback, and omission."""

    def test_discrepant_co2_sensors_flag_and_preserve_hull(self):
        obs = _make_acapulco_observations()
        # Inject a 4.5 ppm discrepancy on Oshen3 (> default 2.0 ppm threshold)
        c_mid = obs[2].co2_1
        assert c_mid is not None
        obs[2] = ASVObservation(
            asv_id="Oshen3",
            latitude=obs[2].latitude,
            longitude=obs[2].longitude,
            u_wind=obs[2].u_wind,
            v_wind=obs[2].v_wind,
            co2_1=c_mid - 2.25,
            co2_2=c_mid + 2.25,
        )

        res = compute_period_flux(obs, 1000.0)
        assert res.error_bar is ErrorBar.CO2_SENSOR_DISCREPANCY
        assert res.n_asvs_hull == 6
        assert math.isclose(res.max_co2_sensor_diff_ppm, 4.5, abs_tol=1e-12)
        assert res.flagged_co2_asv_ids == ("Oshen3",)
        assert math.isfinite(res.lateral_cdrr_tco2_hr)

    def test_single_sensor_is_typical_unflagged_and_both_nan_omits_asv(self):
        obs = _make_acapulco_observations()
        # Oshen3 has only co2_1 -> stays in hull as STABLE, diff NaN, not flagged
        obs[2] = ASVObservation(
            asv_id="Oshen3",
            latitude=obs[2].latitude,
            longitude=obs[2].longitude,
            u_wind=obs[2].u_wind,
            v_wind=obs[2].v_wind,
            co2_1=obs[2].co2_1,
            co2_2=None,
        )
        res_mixed = compute_period_flux(obs, 1000.0)
        assert res_mixed.error_bar is ErrorBar.STABLE
        assert res_mixed.n_asvs_total == 6
        assert res_mixed.n_asvs_hull == 6
        assert res_mixed.flagged_co2_asv_ids == ()
        # max_co2_sensor_diff_ppm reflects only finite dual-sensor diffs (0.0 on the other 5 ASVs)
        assert math.isclose(res_mixed.max_co2_sensor_diff_ppm, 0.0, abs_tol=1e-12)
        oshen3_detail = next(d for d in res_mixed.asv_details if d.asv_id == "Oshen3")
        assert math.isnan(oshen3_detail.co2_sensor_diff_ppm)
        assert oshen3_detail.co2_sensor_flagged is False

        # All ASVs single-sensor (3-ASV triangle): STABLE, max_co2_sensor_diff_ppm is NaN
        tri_obs = [
            ASVObservation(
                asv_id=o.asv_id,
                latitude=o.latitude,
                longitude=o.longitude,
                u_wind=o.u_wind,
                v_wind=o.v_wind,
                co2_1=o.co2_1,
                co2_2=None,
            )
            for o in (obs[0], obs[2], obs[4])
        ]
        res_tri = compute_period_flux(tri_obs, 1000.0)
        assert res_tri.error_bar is ErrorBar.STABLE
        assert res_tri.n_asvs_total == 3
        assert res_tri.n_asvs_hull == 3
        assert math.isnan(res_tri.max_co2_sensor_diff_ppm)
        assert res_tri.flagged_co2_asv_ids == ()
        assert math.isfinite(res_tri.lateral_cdrr_tco2_hr)

        # Mixed fleet where a 2-sensor ASV actually disagrees still flags CO2_SENSOR_DISCREPANCY
        c_mid = obs[0].co2_1
        assert c_mid is not None
        obs[0] = ASVObservation(
            asv_id="Oshen1",
            latitude=obs[0].latitude,
            longitude=obs[0].longitude,
            u_wind=obs[0].u_wind,
            v_wind=obs[0].v_wind,
            co2_1=c_mid - 1.5,
            co2_2=c_mid + 1.5,
        )
        res_mixed_fault = compute_period_flux(obs, 1000.0)
        assert res_mixed_fault.error_bar is ErrorBar.CO2_SENSOR_DISCREPANCY
        assert math.isclose(res_mixed_fault.max_co2_sensor_diff_ppm, 3.0, abs_tol=1e-12)
        assert res_mixed_fault.flagged_co2_asv_ids == ("Oshen1",)

        # Oshen3 loses BOTH sensors -> omitted from period, remaining 5 ASVs are checked normally
        obs[2] = ASVObservation(
            asv_id="Oshen3",
            latitude=obs[2].latitude,
            longitude=obs[2].longitude,
            u_wind=obs[2].u_wind,
            v_wind=obs[2].v_wind,
            co2_1=float("nan"),
            co2_2=float("nan"),
        )
        obs[0] = _make_acapulco_observations()[0]
        res_omitted = compute_period_flux(obs, 1000.0)
        assert res_omitted.error_bar is ErrorBar.STABLE
        assert res_omitted.n_asvs_total == 5
        assert res_omitted.n_asvs_hull == 5
        assert res_omitted.flagged_co2_asv_ids == ()


class TestDegenerateGeometryAndInsufficientInputs:
    """Verify 2-ASV diamond extrapolation, collinear/sliver fallback, wind alignment, and tiny clusters."""

    def test_two_asv_diamond_exact_analytical_flux_geometry_and_offset_invariance(self):
        # Opposite West/East vertices across Acapulco eddy (~255 km chord), passed in shuffled order
        lat1, lon1 = ACAPULCO_EDDY_VERTICES[1]  # Oshen1 (West)
        lat2, lon2 = ACAPULCO_EDDY_VERTICES[4]  # Oshen2 (East)
        xy_m, _, _ = project_latlon_to_local_en([lat1, lat2], [lon1, lon2])
        dx = float(xy_m[1, 0] - xy_m[0, 0])
        dy = float(xy_m[1, 1] - xy_m[0, 1])
        d12 = math.hypot(dx, dy)
        tx, ty = dx / d12, dy / d12

        # Wind aligned with chord p1 -> p2, downwind CO2 depleted by 0.40 ppm -> positive uptake
        speed = 7.5
        u_w, v_w = speed * tx, speed * ty
        c1, c2 = 420.20, 419.80
        mblh = 950.0

        obs_shuffled = [
            ASVObservation("Oshen2", lat2, lon2, u_w, v_w, c2, c2),
            ASVObservation("Oshen1", lat1, lon1, u_w, v_w, c1, c1),
        ]
        res = compute_period_flux(obs_shuffled, mblh_m=mblh)

        assert res.error_bar is ErrorBar.TWO_ASV_EXTRAPOLATED
        assert res.n_asvs_total == 2
        assert res.n_asvs_hull == 4
        assert res.hull_start_asv_id == "Oshen1"

        # Exact CCW diamond edge traversal starting at Oshen1
        assert [(e.start_asv_id, e.end_asv_id) for e in res.edges] == [
            ("Oshen1", "*Oshen1-Oshen2"),
            ("*Oshen1-Oshen2", "Oshen2"),
            ("Oshen2", "*Oshen2-Oshen1"),
            ("*Oshen2-Oshen1", "Oshen1"),
        ]

        # At xi_diam = 0.5, the diamond is a square of area 0.5 * d12^2 and compactness pi / 4
        assert math.isclose(res.hull_area_m2, 0.5 * d12 * d12, rel_tol=1e-12)
        assert math.isclose(res.hull_perimeter_m, 4.0 * d12 * math.sqrt(0.5), rel_tol=1e-12)
        assert math.isclose(res.hull_compactness, math.pi / 4.0, rel_tol=1e-12)

        # Outward unit normals and exact closure sum(L_e * n_e) == 0
        closure_x = sum(e.edge_length_m * e.normal_x for e in res.edges)
        closure_y = sum(e.edge_length_m * e.normal_y for e in res.edges)
        assert abs(closure_x) < 1e-9
        assert abs(closure_y) < 1e-9
        cx = sum(e.x1_m for e in res.edges) / 4.0
        cy = sum(e.y1_m for e in res.edges) / 4.0
        for edge in res.edges:
            assert math.isclose(math.hypot(edge.normal_x, edge.normal_y), 1.0, rel_tol=1e-12)
            assert (0.5 * (edge.x1_m + edge.x2_m) - cx) * edge.normal_x + (
                0.5 * (edge.y1_m + edge.y2_m) - cy
            ) * edge.normal_y > 0.0

        # Closed-form lateral CDRR: gamma * kappa * H_eff * (c1 - c2) * (w . t12) * (xi * d12)
        kappa = co2_mass_per_ppm_kg_m3(DEFAULT_T_AIR_K, DEFAULT_P_ATM_PA)
        h_eff = effective_mblh_m(mblh, DEFAULT_T_AIR_K)
        expected_cdrr = KG_PER_S_TO_T_PER_HR * kappa * h_eff * (c1 - c2) * speed * (0.5 * d12)
        assert expected_cdrr > 0.0
        assert math.isclose(res.lateral_cdrr_tco2_hr, expected_cdrr, rel_tol=1e-10)

        # Reversing wind (anti-parallel, beta_w = 0 deg wrt chord axis) reverses flux sign
        obs_rev = [
            ASVObservation("Oshen1", lat1, lon1, -u_w, -v_w, c1, c1),
            ASVObservation("Oshen2", lat2, lon2, -u_w, -v_w, c2, c2),
        ]
        res_rev = compute_period_flux(obs_rev, mblh_m=mblh)
        assert math.isclose(res_rev.lateral_cdrr_tco2_hr, -expected_cdrr, rel_tol=1e-10)

        # Varying diamond_offset_ratio scales Phi_lat linearly while leaving areal psi_lat invariant
        for ratio in (0.15, 0.30, 0.50):
            res_r = compute_period_flux(obs_shuffled, mblh_m=mblh, config=ACPFConfig(diamond_offset_ratio=ratio))
            assert math.isclose(res_r.lateral_cdrr_tco2_hr, expected_cdrr * (ratio / 0.5), rel_tol=1e-10)
            assert math.isclose(res_r.lateral_cdrr_tco2_km2_hr, res.lateral_cdrr_tco2_km2_hr, rel_tol=1e-11)

        # Inspect pseudo-ASVs in asv_details
        by_id = {d.asv_id: d for d in res.asv_details}
        assert set(by_id) == {"Oshen1", "Oshen2", "*Oshen1-Oshen2", "*Oshen2-Oshen1"}
        for pid in ("*Oshen1-Oshen2", "*Oshen2-Oshen1"):
            p_det = by_id[pid]
            assert p_det.on_hull is True
            assert math.isfinite(p_det.latitude) and math.isfinite(p_det.longitude)
            assert math.isclose(p_det.co2_ppm, 0.5 * (c1 + c2), abs_tol=1e-12)
            assert math.isnan(p_det.co2_sensor_diff_ppm)
            assert p_det.co2_sensor_flagged is False
            assert math.isnan(p_det.wind_constancy)
            assert math.isnan(p_det.asv_drift_speed_m_s)

    def test_two_asv_diamond_per_asv_equals_uniform_mean_and_divergence_diagnostic(self):
        # West -> East chord with sheared winds still within 45 deg of chord
        obs = [
            ASVObservation("Oshen1", 13.4, -102.5, 6.0, 1.0, 420.3, 420.3),
            ASVObservation("Oshen2", 13.4, -100.9, 8.0, -0.5, 419.9, 419.9),
        ]
        xy_m, _, _ = project_latlon_to_local_en([13.4, 13.4], [-102.5, -100.9])
        dx = float(xy_m[1, 0] - xy_m[0, 0])
        dy = float(xy_m[1, 1] - xy_m[0, 1])
        d12 = math.hypot(dx, dy)
        tx, ty = dx / d12, dy / d12

        res_unif = compute_period_flux(obs, 1000.0, config=ACPFConfig(wind_mode=WindMode.UNIFORM_MEAN))
        res_per = compute_period_flux(obs, 1000.0, config=ACPFConfig(wind_mode=WindMode.PER_ASV))
        res_ext = compute_period_flux(
            obs,
            1000.0,
            config=ACPFConfig(wind_mode=WindMode.EXTERNAL),
            external_wind=(7.0, 0.25),
        )

        # Symmetric diamond + midpoint c_ref makes PER_ASV and UNIFORM_MEAN identical for N_tot = 2
        assert math.isclose(res_per.lateral_cdrr_tco2_hr, res_unif.lateral_cdrr_tco2_hr, rel_tol=1e-11)
        assert math.isclose(res_ext.lateral_cdrr_tco2_hr, res_unif.lateral_cdrr_tco2_hr, rel_tol=1e-11)

        # Raw 1D divergence D_w = xi * d12 * (w2 - w1) . t12
        expected_dw = 0.5 * d12 * ((8.0 - 6.0) * tx + (-0.5 - 1.0) * ty)
        assert math.isclose(res_unif.wind_divergence_m2_s, expected_dw, rel_tol=1e-11)

    def test_two_asv_wind_misalignment_cos2_attenuation_and_cutoff(self):
        # West -> East chord along 13.4 N
        lat1, lon1 = 13.4, -102.5
        lat2, lon2 = 13.4, -100.9
        xy_m, _, _ = project_latlon_to_local_en([lat1, lat2], [lon1, lon2])
        dx = float(xy_m[1, 0] - xy_m[0, 0])
        dy = float(xy_m[1, 1] - xy_m[0, 1])
        chord_angle = math.atan2(dy, dx)

        speed = 8.0
        grad_mag = 1.5e-5  # Drawdown gradient aligned with wind direction

        def _eval_at_misalignment(beta_deg: float, max_angle_deg: float = 45.0):
            theta = chord_angle + math.radians(beta_deg)
            u_w, v_w = speed * math.cos(theta), speed * math.sin(theta)
            gx, gy = -grad_mag * math.cos(theta), -grad_mag * math.sin(theta)
            c1 = 420.0 + gx * float(xy_m[0, 0]) + gy * float(xy_m[0, 1])
            c2 = 420.0 + gx * float(xy_m[1, 0]) + gy * float(xy_m[1, 1])
            obs = [
                ASVObservation("Oshen1", lat1, lon1, u_w, v_w, c1, c1),
                ASVObservation("Oshen2", lat2, lon2, u_w, v_w, c2, c2),
            ]
            return compute_period_flux(
                obs,
                1000.0,
                config=ACPFConfig(max_extrapolated_wind_angle_deg=max_angle_deg),
            )

        res_0 = _eval_at_misalignment(0.0)
        res_30 = _eval_at_misalignment(30.0)
        assert math.isfinite(res_0.lateral_cdrr_tco2_hr)
        # Under a wind-aligned plume, 2-ASV diamond flux attenuates as cos^2(beta)
        assert math.isclose(
            res_30.lateral_cdrr_tco2_hr / res_0.lateral_cdrr_tco2_hr,
            math.cos(math.radians(30.0)) ** 2,
            rel_tol=1e-10,
        )

        # Beyond default 45 deg cutoff (46 deg and 90 deg cross-wind): NaN flux, diamond retained
        for bad_angle in (46.0, 90.0):
            res_bad = _eval_at_misalignment(bad_angle)
            assert res_bad.error_bar is ErrorBar.TWO_ASV_EXTRAPOLATED
            assert math.isnan(res_bad.lateral_cdrr_tco2_hr)
            assert math.isnan(res_bad.lateral_cdrr_tco2_km2_hr)
            assert res_bad.n_asvs_hull == 4
            assert len(res_bad.edges) == 4
            assert all(math.isnan(e.edge_outward_flux_tco2_hr) for e in res_bad.edges)
            assert len(res_bad.asv_details) == 4

        # Widening cutoff to 60 deg allows 46 deg wind misalignment to produce finite flux
        res_46_allowed = _eval_at_misalignment(46.0, max_angle_deg=60.0)
        assert math.isfinite(res_46_allowed.lateral_cdrr_tco2_hr)

        # Calm zero wind (u = v = 0) produces finite 0.0 lateral flux rather than misalignment NaN
        calm_obs = [
            ASVObservation("Oshen1", lat1, lon1, 0.0, 0.0, 420.2, 420.2),
            ASVObservation("Oshen2", lat2, lon2, 0.0, 0.0, 419.8, 419.8),
        ]
        res_calm = compute_period_flux(calm_obs, 1000.0)
        assert res_calm.error_bar is ErrorBar.TWO_ASV_EXTRAPOLATED
        assert math.isclose(res_calm.lateral_cdrr_tco2_hr, 0.0, abs_tol=1e-12)

    def test_collinear_and_sliver_three_plus_asvs_extrapolate_diamond_from_furthest_pair(self):
        # 1. Strictly collinear 3 ASVs along -101.7 E (Northward wind aligned with chord)
        # Intermediate Oshen2 has a CO2 sensor discrepancy and shifted CO2 to verify real-only stats
        collinear = [
            ASVObservation("Oshen1", 13.0, -101.7, 0.0, 6.0, 415.0, 415.0, wind_constancy=0.95),
            ASVObservation("Oshen2", 13.5, -101.7, 0.0, 9.0, 416.0, 420.0, wind_constancy=0.70),
            ASVObservation("Oshen3", 14.0, -101.7, 0.0, 6.0, 414.0, 414.0, wind_constancy=0.95),
        ]
        res_col = compute_period_flux(collinear, 1000.0)
        assert res_col.error_bar is ErrorBar.TWO_ASV_EXTRAPOLATED
        assert math.isfinite(res_col.lateral_cdrr_tco2_hr)
        assert res_col.lateral_cdrr_tco2_hr > 0.0
        assert res_col.n_asvs_total == 3
        assert res_col.n_asvs_hull == 4
        assert res_col.hull_start_asv_id == "Oshen1"
        assert [(e.start_asv_id, e.end_asv_id) for e in res_col.edges] == [
            ("Oshen1", "*Oshen1-Oshen3"),
            ("*Oshen1-Oshen3", "Oshen3"),
            ("Oshen3", "*Oshen3-Oshen1"),
            ("*Oshen3-Oshen1", "Oshen1"),
        ]

        # Real-ASV-only physical averages and QA diagnostics (Oshen2 included, pseudo-ASVs excluded)
        assert math.isclose(res_col.mean_wind_v, (6.0 + 9.0 + 6.0) / 3.0, abs_tol=1e-12)
        assert math.isclose(res_col.box_mean_co2_ppm, (415.0 + 418.0 + 414.0) / 3.0, abs_tol=1e-12)
        assert math.isclose(res_col.wind_constancy_min, 0.70, abs_tol=1e-12)
        assert res_col.flagged_co2_asv_ids == ("Oshen2",)
        assert math.isclose(res_col.max_co2_sensor_diff_ppm, 4.0, abs_tol=1e-12)

        by_id = {d.asv_id: d for d in res_col.asv_details}
        assert set(by_id) == {"Oshen1", "Oshen2", "Oshen3", "*Oshen1-Oshen3", "*Oshen3-Oshen1"}
        assert by_id["Oshen2"].on_hull is False
        assert by_id["Oshen1"].on_hull is True
        assert by_id["Oshen3"].on_hull is True

        # 2. Razor-thin sliver (~111 km long, ~100 m wide -> Q_iso << 0.05)
        sliver = [
            ASVObservation("Oshen1", 13.0, -101.7, 0.0, 6.0, 415.0, 415.0),
            ASVObservation("Oshen2", 13.5, -101.699, 0.0, 6.0, 414.5, 414.5),
            ASVObservation("Oshen3", 14.0, -101.7, 0.0, 6.0, 414.0, 414.0),
        ]
        res_sliver = compute_period_flux(sliver, 1000.0)
        assert res_sliver.error_bar is ErrorBar.TWO_ASV_EXTRAPOLATED
        assert math.isfinite(res_sliver.lateral_cdrr_tco2_hr)
        assert res_sliver.n_asvs_hull == 4
        assert math.isclose(res_sliver.hull_compactness, math.pi / 4.0, rel_tol=1e-12)

        # 3. Ultra-thin ~111 km sliver with raw hull area < 1 km^2 (~1 m cross-track offset)
        ultra_thin = [
            ASVObservation("Oshen1", 13.0, -101.7, 0.0, 6.0, 415.0, 415.0),
            ASVObservation("Oshen2", 13.5, -101.69999, 0.0, 6.0, 414.5, 414.5),
            ASVObservation("Oshen3", 14.0, -101.7, 0.0, 6.0, 414.0, 414.0),
        ]
        res_ultra = compute_period_flux(ultra_thin, 1000.0)
        assert res_ultra.error_bar is ErrorBar.TWO_ASV_EXTRAPOLATED
        assert math.isfinite(res_ultra.lateral_cdrr_tco2_hr)
        assert res_ultra.hull_area_m2 > 1e9  # Diamond area ~ 0.5 * (111 km)^2 >> 1 km^2

    def test_colocated_and_tiny_cluster_asvs_return_insufficient_asvs(self):
        # 1. Exactly co-located 2 ASVs (d_12 == 0)
        colocated = [
            ASVObservation("Oshen1", 13.4, -101.7, 5.0, 0.0, 415.0, 415.0),
            ASVObservation("Oshen2", 13.4, -101.7, 5.0, 0.0, 415.0, 415.0),
        ]
        res_same = compute_period_flux(colocated, 1000.0)
        assert res_same.error_bar is ErrorBar.INSUFFICIENT_ASVS
        assert math.isnan(res_same.lateral_cdrr_tco2_hr)
        assert res_same.n_asvs_hull == 0
        assert res_same.edges == ()

        # 2. Calibration rendezvous: 2 ASVs ~55 m apart (A_diam << 1 km^2)
        group_2 = [
            ASVObservation("Oshen1", 13.4000, -101.7000, 5.0, 0.0, 415.0, 415.0),
            ASVObservation("Oshen2", 13.4000, -101.6995, 5.0, 0.0, 415.0, 415.0),
        ]
        res_group = compute_period_flux(group_2, 1000.0)
        assert res_group.error_bar is ErrorBar.INSUFFICIENT_ASVS
        assert math.isnan(res_group.lateral_cdrr_tco2_hr)

        # 3. Tiny 3-ASV triangle (~540 m span -> A_diam ~ 0.15 km^2 < 1 km^2)
        tiny = [
            ASVObservation("Oshen1", 13.4000, -101.7000, 5.0, 0.0, 415.0, 415.0),
            ASVObservation("Oshen2", 13.4000, -101.6950, 5.0, 0.0, 414.9, 414.9),
            ASVObservation("Oshen3", 13.4040, -101.6975, 5.0, 0.0, 414.8, 414.8),
        ]
        res_tiny = compute_period_flux(tiny, 1000.0)
        assert res_tiny.error_bar is ErrorBar.INSUFFICIENT_ASVS
        assert math.isnan(res_tiny.lateral_cdrr_tco2_hr)
        assert res_tiny.n_asvs_hull == 0

    def test_idl_equator_two_asv_diamond_and_reserved_star_prefix_rejected(self):
        # Straddle +/-180 deg International Date Line and Equator
        lat1, lon1 = IDL_EQUATOR_EDDY_VERTICES[1]  # +178.92 E
        lat2, lon2 = IDL_EQUATOR_EDDY_VERTICES[4]  # -178.90 E
        obs_idl = [
            ASVObservation("Oshen1", lat1, lon1, 7.0, -2.5, 420.3, 420.3),
            ASVObservation("Oshen2", lat2, lon2, 7.0, -2.5, 419.9, 419.9),
        ]
        res_idl = compute_period_flux(obs_idl, 1000.0)
        assert res_idl.error_bar is ErrorBar.TWO_ASV_EXTRAPOLATED
        assert math.isfinite(res_idl.lateral_cdrr_tco2_hr)
        assert res_idl.lateral_cdrr_tco2_hr > 0.0
        for d in res_idl.asv_details:
            assert -5.0 < d.latitude < 5.0
            assert abs(d.longitude) > 175.0

        with pytest.raises(ValueError, match="reserved"):
            compute_period_flux(
                [
                    ASVObservation("*Oshen1", 13.4, -102.0, 5.0, 0.0, 420.0, 420.0),
                    ASVObservation("Oshen2", 13.4, -101.0, 5.0, 0.0, 419.8, 419.8),
                ],
                1000.0,
            )

    def test_insufficient_asvs_and_invalid_mblh(self):
        obs = _make_acapulco_observations()

        res_empty = compute_period_flux([], 1000.0)
        assert res_empty.error_bar is ErrorBar.INSUFFICIENT_ASVS
        assert math.isnan(res_empty.lateral_cdrr_tco2_hr)
        assert math.isnan(res_empty.origin_lat_deg)
        assert math.isnan(res_empty.origin_lon_deg)

        res_one = compute_period_flux(obs[:1], 1000.0)
        assert res_one.error_bar is ErrorBar.INSUFFICIENT_ASVS
        assert math.isnan(res_one.lateral_cdrr_tco2_hr)
        assert math.isfinite(res_one.origin_lat_deg)
        assert math.isfinite(res_one.origin_lon_deg)

        for bad_mblh in (0.0, -50.0, float("nan")):
            res_bad_mblh = compute_period_flux(obs, bad_mblh)
            assert res_bad_mblh.error_bar is ErrorBar.INSUFFICIENT_ASVS
            assert math.isnan(res_bad_mblh.lateral_cdrr_tco2_hr)

    def test_low_wind_constancy_and_duplicate_asv_id(self):
        obs = _make_acapulco_observations()
        obs[0] = ASVObservation(
            asv_id=obs[0].asv_id,
            latitude=obs[0].latitude,
            longitude=obs[0].longitude,
            u_wind=obs[0].u_wind,
            v_wind=obs[0].v_wind,
            co2_1=obs[0].co2_1,
            co2_2=obs[0].co2_2,
            wind_constancy=0.5,
        )
        res = compute_period_flux(obs, 1000.0)
        assert res.error_bar is ErrorBar.UNSTABLE_WIND_OR_MBLH
        assert math.isclose(res.wind_constancy_min, 0.5, abs_tol=1e-12)
        assert math.isfinite(res.lateral_cdrr_tco2_hr)

        dup = _make_acapulco_observations()
        dup.append(dup[0])
        with pytest.raises(ValueError, match="Duplicate asv_id"):
            compute_period_flux(dup, 1000.0)
