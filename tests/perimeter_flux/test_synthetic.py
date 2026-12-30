"""Pytest test suite for synthetic Oshen ASV scenario data generators."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from perimeter_flux.config import (
    DEFAULT_P_ATM_PA,
    DEFAULT_T_AIR_K,
    KG_PER_S_TO_T_PER_HR,
    ACPFConfig,
    ErrorBar,
    FluxMethod,
    is_pseudo_asv_id,
)
from perimeter_flux.flux import co2_mass_per_ppm_kg_m3, effective_mblh_m
from perimeter_flux.geodesy import project_latlon_to_fixed_en, project_latlon_to_local_en
from perimeter_flux.pipeline import compute_acpf
from perimeter_flux.sample_data import ACAPULCO_EDDY_VERTICES, IDL_EQUATOR_EDDY_VERTICES
from perimeter_flux.synthetic import (
    CAROUSEL_BIAS_MODES,
    CAROUSEL_ENV_MODES,
    CAROUSEL_POS_MODES,
    DEFAULT_CAROUSEL_SENSOR_DRIFT,
    SCENARIO_NAMES,
    SHUTTLE_POS_MODES,
    ScenarioMetadata,
    SensorBiasDrift,
    benchmark_table_config,
    calibrate_relay_rendezvous_co2,
    generate_carousel_case,
    generate_scenario,
    generate_shuttle_rover_case,
    print_benchmark_metrics,
    print_bias_benchmark_metrics,
    run_carousel_bias_benchmark,
    run_shuttle_rover_bias_benchmark,
)

EXPECTED_ASV_COLUMNS = {
    "asv_id": pl.String,
    "timestamp": pl.Datetime("us", "UTC"),
    "latitude": pl.Float64,
    "longitude": pl.Float64,
    "co2_1": pl.Float64,
    "co2_2": pl.Float64,
    "u_wind": pl.Float64,
    "v_wind": pl.Float64,
}


class TestSyntheticRegistryAndSchemas:
    """Verify all 12 scenarios exist, obey Polars schemas, use Oshen1..N, and are deterministic."""

    def test_expected_scenario_names_present(self):
        assert set(SCENARIO_NAMES) == {
            "steady_drawdown",
            "three_asv_single_sensor",
            "two_asv_diamond",
            "async_sailboat_motion",
            "synoptic_front_storage",
            "sharp_front_7asv",
            "unstable_wind_and_mblh",
            "dual_co2_sensor_fault",
            "degraded_geometry_and_outages",
            "combined_showcase",
            "multiday_ship_upwind",
            "multiday_ship_interior",
        }

    @pytest.mark.parametrize("scenario_name", SCENARIO_NAMES)
    def test_schema_naming_and_deterministic_reproducibility(self, scenario_name: str):
        asv1, met1, meta1 = generate_scenario(scenario_name, seed=42)
        asv2, met2, meta2 = generate_scenario(scenario_name, seed=42)

        assert isinstance(meta1, ScenarioMetadata)
        assert meta1 == meta2
        if meta1.ground_truth_hourly is not None:
            assert meta2.ground_truth_hourly is not None
            assert meta1.ground_truth_hourly.equals(meta2.ground_truth_hourly)
        assert asv1.equals(asv2)
        assert met1.equals(met2)

        for col, dtype in EXPECTED_ASV_COLUMNS.items():
            assert col in asv1.columns
            assert asv1.schema[col] == dtype

        assert "timestamp" in met1.columns
        assert met1.schema["timestamp"] == pl.Datetime("us", "UTC")
        assert "mblh_m" in met1.columns
        assert met1.schema["mblh_m"] == pl.Float64

        asv_ids = sorted(asv1["asv_id"].unique().to_list())
        if scenario_name == "two_asv_diamond":
            expected_count = 2
        elif scenario_name == "three_asv_single_sensor":
            expected_count = 3
        elif scenario_name == "sharp_front_7asv":
            expected_count = 7
        else:
            expected_count = 6
        assert asv_ids == [f"Oshen{i}" for i in range(1, expected_count + 1)]

    def test_unknown_scenario_raises_value_error(self):
        with pytest.raises(ValueError, match="Unknown scenario"):
            generate_scenario("nonexistent_scenario")


class TestSyntheticPhysicsAndTargets:
    """Verify each scenario reproduces its analytical physics and triggers target ErrorBars."""

    @pytest.mark.parametrize(
        "vertices",
        [ACAPULCO_EDDY_VERTICES, IDL_EQUATOR_EDDY_VERTICES],
        ids=["acapulco", "idl_equator"],
    )
    def test_steady_drawdown_recovers_exact_ground_truth_including_idl_equator(self, vertices):
        asv_df, met_df, meta = generate_scenario("steady_drawdown", vertices=vertices)
        assert meta.expected_cdrr_tco2_hr is not None
        assert meta.expected_cdrr_tco2_hr > 0.0

        res_wtt = compute_acpf(asv_df, met_df)
        assert res_wtt.hourly.height == meta.n_hours
        assert set(res_wtt.hourly["error_bar"].to_list()) == {ErrorBar.STABLE.value}

        np.testing.assert_allclose(
            res_wtt.hourly["lateral_cdrr_tco2_hr"].to_numpy(),
            meta.expected_cdrr_tco2_hr,
            rtol=1e-9,
        )
        wtt_net = res_wtt.hourly["net_cdrr_tco2_hr"].to_numpy()
        valid_wtt = np.isfinite(wtt_net)
        assert np.count_nonzero(valid_wtt) >= 12
        np.testing.assert_allclose(wtt_net[valid_wtt], meta.expected_cdrr_tco2_hr, rtol=1e-9)

        res_stor = compute_acpf(asv_df, met_df, config=ACPFConfig(flux_method=FluxMethod.COLUMN_STORAGE))
        np.testing.assert_allclose(
            res_stor.hourly["net_cdrr_tco2_hr"].to_numpy(),
            meta.expected_cdrr_tco2_hr,
            rtol=1e-9,
        )

    @pytest.mark.parametrize(
        "vertices",
        [ACAPULCO_EDDY_VERTICES, IDL_EQUATOR_EDDY_VERTICES],
        ids=["acapulco", "idl_equator"],
    )
    def test_two_asv_diamond_recovers_exact_diamond_ground_truth_and_pseudo_asvs(self, vertices):
        asv_df, met_df, meta = generate_scenario("two_asv_diamond", vertices=vertices)
        assert meta.expected_cdrr_tco2_hr is not None
        assert meta.expected_cdrr_tco2_hr > 0.0

        res_wtt = compute_acpf(asv_df, met_df)
        assert res_wtt.hourly.height == meta.n_hours
        assert set(res_wtt.hourly["error_bar"].to_list()) == {ErrorBar.TWO_ASV_EXTRAPOLATED.value}
        assert (res_wtt.hourly["n_asvs_total"] == 2).all()
        assert (res_wtt.hourly["n_asvs_hull"] == 4).all()

        pseudo_ids = (
            res_wtt.aligned_asvs.filter(pl.col("asv_id").map_elements(is_pseudo_asv_id, return_dtype=pl.Boolean))[
                "asv_id"
            ]
            .unique()
            .sort()
            .to_list()
        )
        assert pseudo_ids == ["*Oshen1-Oshen2", "*Oshen2-Oshen1"]

        np.testing.assert_allclose(
            res_wtt.hourly["lateral_cdrr_tco2_hr"].to_numpy(),
            meta.expected_cdrr_tco2_hr,
            rtol=1e-9,
        )
        wtt_net = res_wtt.hourly["net_cdrr_tco2_hr"].to_numpy()
        valid_wtt = np.isfinite(wtt_net)
        assert np.count_nonzero(valid_wtt) >= 12
        np.testing.assert_allclose(wtt_net[valid_wtt], meta.expected_cdrr_tco2_hr, rtol=1e-9)

        res_stor = compute_acpf(asv_df, met_df, config=ACPFConfig(flux_method=FluxMethod.COLUMN_STORAGE))
        np.testing.assert_allclose(
            res_stor.hourly["net_cdrr_tco2_hr"].to_numpy(),
            meta.expected_cdrr_tco2_hr,
            rtol=1e-9,
        )

    def test_async_sailboat_motion_shows_constancy_drop_drift_and_mean_recovery(self):
        asv_df, met_df, meta = generate_scenario("async_sailboat_motion", seed=7)
        asv_df_alt, _, _ = generate_scenario("async_sailboat_motion", seed=99)
        assert not asv_df.equals(asv_df_alt)

        res = compute_acpf(asv_df, met_df)
        assert res.hourly.height == meta.n_hours
        # Bobbing/turning noise lowers intra-period constancy below 1.0
        assert float(res.hourly["wind_constancy_min"].to_numpy().min()) < 0.98
        # Orbital eddy swirl produces measurable positive drift speed (~0.5 m/s)
        drifts = res.hourly["max_asv_drift_speed_m_s"].to_numpy()
        valid_drifts = drifts[np.isfinite(drifts)]
        assert valid_drifts.size > 0
        assert float(np.mean(valid_drifts)) > 0.2

        # Mean CDRR recovers analytical ground truth closely despite async jitter & bobbing
        assert meta.expected_cdrr_tco2_hr is not None
        mean_cdrr = float(np.nanmean(res.hourly["lateral_cdrr_tco2_hr"].to_numpy()))
        assert math.isclose(mean_cdrr, meta.expected_cdrr_tco2_hr, rel_tol=0.08)

    def test_synoptic_front_storage_cancels_transient_lateral_spike(self):
        asv_df, met_df, meta = generate_scenario("synoptic_front_storage")
        assert meta.expected_cdrr_tco2_hr == 0.0

        res_stor = compute_acpf(asv_df, met_df, config=ACPFConfig(flux_method=FluxMethod.COLUMN_STORAGE))
        lat = res_stor.hourly["lateral_cdrr_tco2_hr"].to_numpy()
        net_stor = res_stor.hourly["net_cdrr_tco2_hr"].to_numpy()

        max_lat = float(np.nanmax(np.abs(lat)))
        max_net_stor = float(np.nanmax(np.abs(net_stor)))
        assert max_lat > 100.0  # Strong transient fake uptake spike during front passage
        assert max_net_stor < 0.15 * max_lat  # Storage term cancels > 85% of transient spike

        res_wtt = compute_acpf(asv_df, met_df)
        net_wtt = res_wtt.hourly["net_cdrr_tco2_hr"].to_numpy()
        valid_wtt = np.isfinite(net_wtt)
        assert np.any(valid_wtt)
        assert float(np.max(np.abs(net_wtt[valid_wtt]))) < 0.15 * max_lat

    @pytest.mark.parametrize(
        "scenario_name",
        [
            "three_asv_single_sensor",
            "unstable_wind_and_mblh",
            "dual_co2_sensor_fault",
            "degraded_geometry_and_outages",
            "combined_showcase",
            "multiday_ship_upwind",
            "multiday_ship_interior",
        ],
    )
    def test_scenarios_trigger_all_expected_error_bar_categories(self, scenario_name: str):
        asv_df, met_df, meta = generate_scenario(scenario_name)
        res = compute_acpf(asv_df, met_df)
        observed = set(res.hourly["error_bar"].to_list())
        for expected_eb in meta.expected_error_bars:
            assert expected_eb.value in observed, (
                f"Scenario {scenario_name!r} did not trigger {expected_eb.value}; got {observed}"
            )

    def test_dual_co2_sensor_fault_preserves_hull_and_includes_spike_and_null(self):
        asv_df, met_df, _ = generate_scenario("dual_co2_sensor_fault")
        res = compute_acpf(asv_df, met_df)

        # Hull geometry preserved at 6 ASVs across all hours
        assert (res.hourly["n_asvs_hull"] == 6).all()
        diffs = res.hourly["max_co2_sensor_diff_ppm"].to_numpy()
        assert np.any(np.isfinite(diffs) & (diffs > 4.0))  # +6 ppm spike triggers discrepancy
        assert not np.any(np.isinf(diffs))  # Single-sensor periods use NaN, not inf
        single_rows = res.aligned_asvs.filter(pl.col("co2_1").is_finite() ^ pl.col("co2_2").is_finite())
        assert single_rows.height > 0
        assert single_rows["co2_sensor_diff_ppm"].is_nan().all()
        assert not single_rows["co2_sensor_flagged"].any()

    def test_three_asv_single_sensor_recovers_exact_ground_truth_and_handles_outage(self):
        asv_df, met_df, meta = generate_scenario("three_asv_single_sensor")
        assert meta.expected_cdrr_tco2_hr is not None
        assert meta.expected_cdrr_tco2_hr > 0.0
        assert asv_df["co2_2"].is_null().all()

        res_wtt = compute_acpf(asv_df, met_df)
        assert res_wtt.hourly.height == meta.n_hours
        assert res_wtt.hourly["max_co2_sensor_diff_ppm"].is_nan().all()
        assert (res_wtt.hourly["n_co2_flagged_asvs"] == 0).all()
        assert ErrorBar.CO2_SENSOR_DISCREPANCY.value not in set(res_wtt.hourly["error_bar"].to_list())

        stable_rows = res_wtt.hourly.filter(pl.col("error_bar") == ErrorBar.STABLE.value)
        assert stable_rows.height > 0
        assert (stable_rows["n_asvs_total"] == 3).all()
        assert (stable_rows["n_asvs_hull"] == 3).all()
        np.testing.assert_allclose(
            stable_rows["lateral_cdrr_tco2_hr"].to_numpy(),
            meta.expected_cdrr_tco2_hr,
            rtol=1e-9,
        )

        # Direct outage hours drop 3 -> 2 ASVs (4-vertex diamond extrapolation), then recover to 3 ASVs.
        # WTT also propagates TWO_ASV_EXTRAPOLATED forward while parcels transit the historical outage hull.
        # Outage gap (10.75 -> 15.75 hr) overlaps open interiors of hours 10..15 (6 periods)
        outage_rows = res_wtt.hourly.filter(pl.col("n_asvs_total") == 2)
        assert outage_rows.height == 6
        assert (outage_rows["n_asvs_hull"] == 4).all()
        assert (outage_rows["error_bar"] == ErrorBar.TWO_ASV_EXTRAPOLATED.value).all()

        recovered_rows = res_wtt.hourly.filter(pl.col("n_asvs_total") == 3)
        assert recovered_rows.height == meta.n_hours - 6
        assert (recovered_rows["n_asvs_hull"] == 3).all()
        np.testing.assert_allclose(
            recovered_rows["lateral_cdrr_tco2_hr"].to_numpy(),
            meta.expected_cdrr_tco2_hr,
            rtol=1e-9,
        )
        # Forward-propagated WTT flag appears on post-outage 3-ASV hours until parcels clear the outage window
        propagated_rows = recovered_rows.filter(pl.col("error_bar") == ErrorBar.TWO_ASV_EXTRAPOLATED.value)
        assert propagated_rows.height > 0

    def test_sharp_front_7th_interior_asv_improves_storage_cancellation(self):
        asv_df_7, met_df, meta = generate_scenario("sharp_front_7asv")
        assert meta.expected_cdrr_tco2_hr == 0.0

        stor_cfg = ACPFConfig(flux_method=FluxMethod.COLUMN_STORAGE)
        res_7 = compute_acpf(asv_df_7, met_df, config=stor_cfg)
        # Perimeter-only 6-ASV comparison (excluding interior Oshen7)
        res_6 = compute_acpf(asv_df_7.filter(pl.col("asv_id") != "Oshen7"), met_df, config=stor_cfg)

        assert (res_7.hourly["n_asvs_total"] == 7).all()
        assert (res_7.hourly["n_asvs_hull"] == 6).all()
        oshen7_rows = res_7.aligned_asvs.filter(pl.col("asv_id") == "Oshen7")
        assert oshen7_rows.height == meta.n_hours
        assert not oshen7_rows["on_hull"].any()

        # Lateral perimeter flux is identical (uniform wind + identical 6-ASV hull)
        np.testing.assert_allclose(
            res_7.hourly["lateral_cdrr_tco2_hr"].to_numpy(),
            res_6.hourly["lateral_cdrr_tco2_hr"].to_numpy(),
            rtol=1e-10,
        )

        # Adding interior Oshen7 improves box-mean CO2 sampling and lowers peak residual |Phi_net|
        max_lat = float(np.nanmax(np.abs(res_7.hourly["lateral_cdrr_tco2_hr"].to_numpy())))
        max_net_7 = float(np.nanmax(np.abs(res_7.hourly["net_cdrr_tco2_hr"].to_numpy())))
        max_net_6 = float(np.nanmax(np.abs(res_6.hourly["net_cdrr_tco2_hr"].to_numpy())))
        assert max_lat > 100.0
        assert max_net_7 < max_net_6

    def test_degraded_geometry_includes_interior_asv_and_outages(self):
        asv_df, met_df, _ = generate_scenario("degraded_geometry_and_outages")
        for cfg in (
            ACPFConfig(flux_method=FluxMethod.WIND_TRAVEL_TIME),
            ACPFConfig(flux_method=FluxMethod.COLUMN_STORAGE),
        ):
            res = compute_acpf(asv_df, met_df, config=cfg)
            interior_hours = res.hourly.filter((pl.col("n_asvs_total") == 6) & (pl.col("n_asvs_hull") == 5))
            assert interior_hours.height > 0
            assert (interior_hours["error_bar"] == ErrorBar.STABLE.value).all()


EXPECTED_CAROUSEL_BENCHMARK_SCHEMA = pl.Schema(
    {
        "env": pl.String,
        "bias": pl.String,
        "pos": pl.String,
        "total_cdr_tco2": pl.Float64,
        "cdr_err_pct": pl.Float64,
        "rmse_tco2_hr": pl.Float64,
        "mean_bias_tco2_hr": pl.Float64,
        "err_vs_p1_ratio": pl.Float64,
        "err_drift_slope_tco2_hr_day": pl.Float64,
        "wtt_lag_visible": pl.String,
    }
)


def _carousel_ref_constants(vertices=ACAPULCO_EDDY_VERTICES) -> tuple[float, float, float]:
    """Return (c_col, ring_radius_m, tri_area_m2) for test assertions."""
    lats = np.array([v[0] for v in vertices], dtype=np.float64)
    lons = np.array([v[1] for v in vertices], dtype=np.float64)
    xy_base, _, _ = project_latlon_to_local_en(lats, lons)
    ring_radius_m = float(np.mean(np.linalg.norm(xy_base, axis=1)))
    tri_area_m2 = (3.0 * math.sqrt(3.0) / 4.0) * ring_radius_m * ring_radius_m
    c_col = (
        KG_PER_S_TO_T_PER_HR
        * co2_mass_per_ppm_kg_m3(DEFAULT_T_AIR_K, DEFAULT_P_ATM_PA)
        * effective_mblh_m(950.0, DEFAULT_T_AIR_K)
    )
    return c_col, ring_radius_m, tri_area_m2


class TestCarouselBiasBenchmark:
    """Verify the 3-ASV 2x2x3 carousel bias-drift benchmark generator, physics, and CLI."""

    def test_modes_and_default_drifts(self):
        assert CAROUSEL_ENV_MODES == ("e1_steady", "e2_var_wind")
        assert CAROUSEL_BIAS_MODES == ("b1_clean", "b2_bias_drift")
        assert CAROUSEL_POS_MODES == ("p1_static", "p2_step120", "p3_cont360")
        assert len(DEFAULT_CAROUSEL_SENSOR_DRIFT) == 3
        assert all(isinstance(d, SensorBiasDrift) for d in DEFAULT_CAROUSEL_SENSOR_DRIFT)

    @pytest.mark.parametrize("env_mode", CAROUSEL_ENV_MODES)
    @pytest.mark.parametrize("bias_mode", CAROUSEL_BIAS_MODES)
    @pytest.mark.parametrize("pos_mode", CAROUSEL_POS_MODES)
    def test_all_12_cases_schema_hourly_sampling_and_determinism(self, env_mode: str, bias_mode: str, pos_mode: str):
        asv1, met1, meta1 = generate_carousel_case(env_mode, bias_mode, pos_mode)
        asv2, met2, meta2 = generate_carousel_case(env_mode, bias_mode, pos_mode)

        assert isinstance(meta1, ScenarioMetadata)
        assert meta1 == meta2
        assert asv1.equals(asv2)
        assert met1.equals(met2)
        assert meta1.ground_truth_hourly is not None
        assert meta2.ground_truth_hourly is not None
        assert meta1.ground_truth_hourly.equals(meta2.ground_truth_hourly)

        for col, dtype in EXPECTED_ASV_COLUMNS.items():
            assert col in asv1.columns
            assert asv1.schema[col] == dtype
        assert met1.schema == pl.Schema(
            {
                "timestamp": pl.Datetime("us", "UTC"),
                "mblh_m": pl.Float64,
                "t_air_k": pl.Float64,
                "p_atm_pa": pl.Float64,
            }
        )

        assert sorted(asv1["asv_id"].unique().to_list()) == ["Oshen1", "Oshen2", "Oshen3"]
        assert asv1["co2_2"].is_null().all()
        assert meta1.n_hours == 264
        assert met1.height == 264
        assert asv1.height == 3 * 265
        for asv_id in ("Oshen1", "Oshen2", "Oshen3"):
            ts = asv1.filter(pl.col("asv_id") == asv_id).sort("timestamp")["timestamp"]
            diffs_us = ts.diff().drop_nulls().dt.total_microseconds().to_numpy()
            assert np.all(diffs_us == 3_600_000_000)

        # Ground-truth hourly integral matches exact exponential decay
        gt_df = meta1.ground_truth_hourly
        assert gt_df.height == 264
        assert gt_df.columns == ["period_start", "expected_cdrr_tco2_hr"]
        c_col, _, tri_area_m2 = _carousel_ref_constants()
        phi_0 = c_col * tri_area_m2 * 7.0 * 1.0e-5
        tau_s = 10.0 * 86_400.0
        t_h = np.arange(264, dtype=np.float64) * 3600.0
        expected_gt = phi_0 * (tau_s / 3600.0) * (np.exp(-t_h / tau_s) - np.exp(-(t_h + 3600.0) / tau_s))
        np.testing.assert_allclose(gt_df["expected_cdrr_tco2_hr"].to_numpy(), expected_gt, rtol=1e-10)

        # Initial wind heading misaligned from 0 deg apex
        row0 = asv1.filter((pl.col("timestamp") == meta1.start_time) & (pl.col("asv_id") == "Oshen1"))
        heading_deg = math.degrees(math.atan2(float(row0["v_wind"][0]), float(row0["u_wind"][0])))
        if env_mode == "e1_steady":
            assert math.isclose(heading_deg, 10.0, abs_tol=1e-9)
        else:
            expected_e2_h0 = 10.0 + 15.0 * math.sin(0.6)
            assert math.isclose(heading_deg, expected_e2_h0, abs_tol=1e-9)

    def test_triangle_kinematics_for_p1_p2_p3(self):
        _, ring_radius_m, _ = _carousel_ref_constants()
        lats_v = np.array([v[0] for v in ACAPULCO_EDDY_VERTICES], dtype=np.float64)
        lons_v = np.array([v[1] for v in ACAPULCO_EDDY_VERTICES], dtype=np.float64)
        _, origin_lat, origin_lon = project_latlon_to_local_en(lats_v, lons_v)

        for pos_mode in CAROUSEL_POS_MODES:
            asv_df, _, _ = generate_carousel_case("e1_steady", "b1_clean", pos_mode)
            df_o1 = asv_df.filter(pl.col("asv_id") == "Oshen1").sort("timestamp")
            radii = []
            angles_o1_deg = []
            for ts in df_o1["timestamp"].to_list():
                snap = asv_df.filter(pl.col("timestamp") == ts).sort("asv_id")
                xy_snap = project_latlon_to_fixed_en(
                    snap["latitude"].to_numpy(),
                    snap["longitude"].to_numpy(),
                    origin_lat,
                    origin_lon,
                )
                r_snap = np.linalg.norm(xy_snap, axis=1)
                radii.append(r_snap)
                ang = math.degrees(math.atan2(float(xy_snap[0, 1]), float(xy_snap[0, 0]))) % 360.0
                angles_o1_deg.append(ang)

            radii_arr = np.vstack(radii)
            # Re-projecting sea-level WGS 84 lat/lon back onto the origin tangent plane shrinks
            # horizontal radius by ~R^2 / (2 * a_wgs^2) (~1.9e-4 at R = 123 km).
            np.testing.assert_allclose(radii_arr, ring_radius_m, rtol=5e-4)
            ang_arr = np.array(angles_o1_deg, dtype=np.float64)
            # Wrap values very close to 360 back to 0 only for p1/p3 start comparison
            ang_arr_wrapped = np.where(ang_arr > 359.5, ang_arr - 360.0, ang_arr)

            if pos_mode == "p1_static":
                np.testing.assert_allclose(ang_arr_wrapped, 0.0, atol=0.1)
            elif pos_mode == "p2_step120":
                np.testing.assert_allclose(ang_arr_wrapped[:73], 0.0, atol=0.1)
                np.testing.assert_allclose(ang_arr[96:169], 120.0, atol=0.1)
                np.testing.assert_allclose(ang_arr[192:265], 240.0, atol=0.1)
                expected_r1 = np.linspace(0.0, 120.0, 25)[1:-1]
                expected_r2 = np.linspace(120.0, 240.0, 25)[1:-1]
                np.testing.assert_allclose(ang_arr[73:96], expected_r1, atol=0.1)
                np.testing.assert_allclose(ang_arr[169:192], expected_r2, atol=0.1)
            else:
                expected_p3 = np.linspace(0.0, 360.0, 265) % 360.0
                diff = (ang_arr - expected_p3 + 180.0) % 360.0 - 180.0
                np.testing.assert_allclose(diff, 0.0, atol=0.1)

    def test_idl_equator_antimeridian_continuity(self):
        asv_df, met_df, meta = generate_carousel_case(
            "e1_steady", "b1_clean", "p3_cont360", vertices=IDL_EQUATOR_EDDY_VERTICES
        )
        res = compute_acpf(asv_df, met_df, config=ACPFConfig(flux_method=FluxMethod.WIND_TRAVEL_TIME))
        assert res.hourly.height == meta.n_hours
        assert set(res.hourly["error_bar"].to_list()) == {ErrorBar.STABLE.value}
        net = res.hourly["net_cdrr_tco2_hr"].to_numpy()
        assert np.count_nonzero(np.isfinite(net)) > 240
        _, _, tri_area_m2 = _carousel_ref_constants(IDL_EQUATOR_EDDY_VERTICES)
        np.testing.assert_allclose(res.hourly["hull_area_km2"].to_numpy(), tri_area_m2 * 1e-6, rtol=1e-3)

    @pytest.mark.parametrize(
        "call",
        [
            lambda: generate_carousel_case("bad_env", "b1_clean", "p1_static"),
            lambda: generate_carousel_case("e1_steady", "bad_bias", "p1_static"),
            lambda: generate_carousel_case("e1_steady", "b1_clean", "bad_pos"),
            lambda: generate_carousel_case("e1_steady", "b1_clean", "p1_static", hold_hours=0),
            lambda: generate_carousel_case("e1_steady", "b1_clean", "p1_static", transit_hours=-1),
            lambda: generate_carousel_case("e1_steady", "b1_clean", "p1_static", decay_tau_days=0.0),
            lambda: generate_carousel_case(
                "e1_steady",
                "b1_clean",
                "p1_static",
                sensor_drifts=(SensorBiasDrift(0.0, 0.0),),  # ty: ignore[invalid-argument-type]
            ),
            lambda: generate_carousel_case("e1_steady", "b1_clean", "p1_static", vertices=ACAPULCO_EDDY_VERTICES[:2]),
        ],
    )
    def test_invalid_parameters_raise_value_error(self, call):
        with pytest.raises(ValueError):
            call()

    def test_all_12_cases_remain_stable_under_wtt(self):
        cfg = ACPFConfig(flux_method=FluxMethod.WIND_TRAVEL_TIME, startup_backfill_window=None)
        for env_mode in CAROUSEL_ENV_MODES:
            for bias_mode in CAROUSEL_BIAS_MODES:
                for pos_mode in CAROUSEL_POS_MODES:
                    asv_df, met_df, _ = generate_carousel_case(env_mode, bias_mode, pos_mode)
                    res = compute_acpf(asv_df, met_df, config=cfg)
                    observed = set(res.hourly["error_bar"].to_list())
                    assert observed == {ErrorBar.STABLE.value}, (
                        f"Case {(env_mode, bias_mode, pos_mode)} triggered non-STABLE bars: {observed}"
                    )

    def test_decay_lag_identity_in_e1_b1_p1(self):
        asv_df, met_df, meta = generate_carousel_case("e1_steady", "b1_clean", "p1_static")
        assert meta.ground_truth_hourly is not None
        res = compute_acpf(
            asv_df, met_df, config=ACPFConfig(flux_method=FluxMethod.WIND_TRAVEL_TIME, startup_backfill_window=None)
        )
        est = res.hourly["net_cdrr_tco2_hr"].to_numpy()
        tau_hr = res.hourly["mean_transit_hours"].to_numpy()
        gt = meta.ground_truth_hourly["expected_cdrr_tco2_hr"].to_numpy()
        valid = np.isfinite(est) & np.isfinite(tau_hr) & np.isfinite(gt)
        obs_mean_bias = float(np.mean(est[valid] - gt[valid]))
        expected_lag = float(np.mean(gt[valid] * np.expm1((2.0 * tau_hr[valid]) / (3.0 * 240.0))))
        assert expected_lag > 0.0
        assert math.isclose(obs_mean_bias, expected_lag, rel_tol=0.05)

        bench_df = run_carousel_bias_benchmark()
        row = bench_df.filter(
            (pl.col("env") == "e1_steady") & (pl.col("bias") == "b1_clean") & (pl.col("pos") == "p1_static")
        )
        assert row["wtt_lag_visible"][0] == "yes (hr+mean)"

    def test_pure_common_mode_drift_lag_identity(self):
        drift_ppm_day = 0.012
        drifts = (
            SensorBiasDrift(0.0, drift_ppm_day),
            SensorBiasDrift(0.0, drift_ppm_day),
            SensorBiasDrift(0.0, drift_ppm_day),
        )
        c_col, _, tri_area_m2 = _carousel_ref_constants()
        expected_drift_lag = -c_col * tri_area_m2 * (drift_ppm_day / 86_400.0)
        cfg = ACPFConfig(flux_method=FluxMethod.WIND_TRAVEL_TIME, startup_backfill_window=None)

        for pos_mode in CAROUSEL_POS_MODES:
            asv_b1, met_b1, _ = generate_carousel_case("e1_steady", "b1_clean", pos_mode, sensor_drifts=drifts)
            asv_b2, met_b2, _ = generate_carousel_case("e1_steady", "b2_bias_drift", pos_mode, sensor_drifts=drifts)
            res_b1 = compute_acpf(asv_b1, met_b1, config=cfg)
            res_b2 = compute_acpf(asv_b2, met_b2, config=cfg)
            e1 = res_b1.hourly["net_cdrr_tco2_hr"].to_numpy()
            e2 = res_b2.hourly["net_cdrr_tco2_hr"].to_numpy()
            valid = np.isfinite(e1) & np.isfinite(e2)
            mean_diff = float(np.mean(e2[valid] - e1[valid]))
            assert math.isclose(mean_diff, expected_drift_lag, rel_tol=0.01)

        bench_df = run_carousel_bias_benchmark(sensor_drifts=drifts)
        rows = bench_df.filter((pl.col("env") == "e1_steady") & (pl.col("bias") == "b2_bias_drift"))
        assert rows["wtt_lag_visible"].to_list() == ["yes (hr+mean)", "yes (hr+mean)", "yes (hr+mean)"]

    def test_pure_static_differential_bias_attenuation(self):
        static_only = (
            SensorBiasDrift(0.25, 0.0),
            SensorBiasDrift(-0.15, 0.0),
            SensorBiasDrift(-0.05, 0.0),
        )
        bench_df = run_carousel_bias_benchmark(sensor_drifts=static_only)
        p3_row = bench_df.filter(
            (pl.col("env") == "e1_steady") & (pl.col("bias") == "b2_bias_drift") & (pl.col("pos") == "p3_cont360")
        )
        assert float(p3_row["err_vs_p1_ratio"][0]) < 0.15

        # Also check p2_step120 holds-only CDR error vs p1_static
        cfg = ACPFConfig(flux_method=FluxMethod.WIND_TRAVEL_TIME, startup_backfill_window=None)
        asv_p1, met_p1, meta_p1 = generate_carousel_case(
            "e1_steady", "b2_bias_drift", "p1_static", sensor_drifts=static_only
        )
        asv_p2, met_p2, meta_p2 = generate_carousel_case(
            "e1_steady", "b2_bias_drift", "p2_step120", sensor_drifts=static_only
        )
        assert meta_p1.ground_truth_hourly is not None and meta_p2.ground_truth_hourly is not None
        res_p1 = compute_acpf(asv_p1, met_p1, config=cfg)
        res_p2 = compute_acpf(asv_p2, met_p2, config=cfg)

        est1 = res_p1.hourly["net_cdrr_tco2_hr"].to_numpy()
        gt1 = meta_p1.ground_truth_hourly["expected_cdrr_tco2_hr"].to_numpy()
        v1 = np.isfinite(est1) & np.isfinite(gt1)
        p1_err_pct = 100.0 * float(np.sum(est1[v1] - gt1[v1])) / float(np.sum(gt1[v1]))

        est2 = res_p2.hourly["net_cdrr_tco2_hr"].to_numpy()
        gt2 = meta_p2.ground_truth_hourly["expected_cdrr_tco2_hr"].to_numpy()
        hold_mask = np.array(
            [(0 <= h < 72) or (96 <= h < 168) or (192 <= h < 264) for h in range(264)],
            dtype=bool,
        )
        v2 = np.isfinite(est2) & np.isfinite(gt2) & hold_mask
        p2_holds_err_pct = 100.0 * float(np.sum(est2[v2] - gt2[v2])) / float(np.sum(gt2[v2]))
        assert abs(p2_holds_err_pct) / abs(p1_err_pct) < 0.15

    def test_full_12_row_benchmark_schema_and_attenuation(self):
        df = run_carousel_bias_benchmark()
        assert df.height == 12
        assert df.schema == EXPECTED_CAROUSEL_BENCHMARK_SCHEMA

        p1_rows = df.filter(pl.col("pos") == "p1_static")
        np.testing.assert_allclose(p1_rows["err_vs_p1_ratio"].to_numpy(), 1.0, rtol=1e-12)

        for env_mode in CAROUSEL_ENV_MODES:
            b2_non_p1 = df.filter(
                (pl.col("env") == env_mode) & (pl.col("bias") == "b2_bias_drift") & (pl.col("pos") != "p1_static")
            )
            assert b2_non_p1.height == 2
            assert (b2_non_p1["err_vs_p1_ratio"] < 1.0).all()

    def test_benchmark_table_config_and_cli_printers(self, capsys):
        cfg = benchmark_table_config()
        assert isinstance(cfg, pl.Config)
        before_state = pl.Config.state(if_set=True)
        with cfg:
            inside_state = pl.Config.state(if_set=True)
            assert inside_state.get("POLARS_FMT_MAX_COLS") == "-1"
            assert inside_state.get("POLARS_FMT_MAX_ROWS") == "-1"
        after_state = pl.Config.state(if_set=True)
        assert after_state == before_state

        print_bias_benchmark_metrics()
        out_bias = capsys.readouterr().out
        assert "e1_steady" in out_bias
        assert "e2_var_wind" in out_bias
        assert "p1_static" in out_bias
        assert "p2_step120" in out_bias
        assert "p3_cont360" in out_bias
        assert "s1_raw_vtack" in out_bias
        assert "s2_cal_vtack" in out_bias
        assert "s3_cal_pair" in out_bias
        assert "…" not in out_bias
        assert "holds-only" in out_bias.lower()
        assert "wtt_lag_visible" in out_bias

        print_benchmark_metrics()
        out_bench = capsys.readouterr().out
        assert "multiday_ship_upwind" in out_bench
        assert "multiday_ship_interior" in out_bench


EXPECTED_SHUTTLE_BENCHMARK_SCHEMA = pl.Schema(
    {
        "env": pl.String,
        "bias": pl.String,
        "pos": pl.String,
        "cdr_err_pct": pl.Float64,
        "areal_rmse_tco2_km2_hr": pl.Float64,
        "areal_mean_bias_tco2_km2_hr": pl.Float64,
        "rmse_vs_p1_ratio": pl.Float64,
        "rmse_vs_p2_ratio": pl.Float64,
        "valid_hours": pl.Int64,
        "hull_3asv_hours": pl.Int64,
        "diamond_2asv_hours": pl.Int64,
    }
)


class TestShuttleRoverBiasBenchmark:
    """Verify the 3-ASV Hybrid Shuttle-Rover Relay-Swap benchmark, calibration, and carousel comparison."""

    def test_modes_schema_and_determinism(self):
        assert SHUTTLE_POS_MODES == ("s1_raw_vtack", "s2_cal_vtack", "s3_cal_pair")

        for env_mode in CAROUSEL_ENV_MODES:
            for bias_mode in CAROUSEL_BIAS_MODES:
                for pos_mode in SHUTTLE_POS_MODES:
                    asv1, met1, meta1 = generate_shuttle_rover_case(env_mode, bias_mode, pos_mode)
                    asv2, met2, meta2 = generate_shuttle_rover_case(env_mode, bias_mode, pos_mode)
                    assert meta1 == meta2
                    assert asv1.equals(asv2)
                    assert met1.equals(met2)
                    assert meta1.ground_truth_hourly is not None
                    assert meta1.ground_truth_hourly.columns == ["period_start", "expected_cdrr_tco2_km2_hr"]
                    for col, dtype in EXPECTED_ASV_COLUMNS.items():
                        assert asv1.schema[col] == dtype
                    assert sorted(asv1["asv_id"].unique().to_list()) == ["Oshen1", "Oshen2", "Oshen3"]
                    assert asv1["co2_2"].is_null().all()
                    assert meta1.n_hours == 288  # 6 * (36 + 12)
                    assert met1.height == 288
                    expected_rows = 2 * 289 if pos_mode == "s3_cal_pair" else 3 * 289
                    assert asv1.height == expected_rows

    def test_kinematics_downwind_diamond_and_upwind_vtack_hull(self):
        asv_df, met_df, _ = generate_shuttle_rover_case("e1_steady", "b1_clean", "s1_raw_vtack")
        res = compute_acpf(
            asv_df,
            met_df,
            config=ACPFConfig(flux_method=FluxMethod.WIND_TRAVEL_TIME, startup_backfill_window=None),
        )
        bars = res.hourly["error_bar"].to_list()
        # Downwind legs & endpoint swaps trigger 2-ASV diamond extrapolation; bowed upwind legs form 3-ASV hulls
        n_stable = sum(b == ErrorBar.STABLE.value for b in bars)
        n_diamond = sum(b == ErrorBar.TWO_ASV_EXTRAPOLATED.value for b in bars)
        assert n_stable > 60
        assert n_diamond > 120
        assert n_stable + n_diamond == res.hourly.height
        # Peak compactness on V-tack upwind legs exceeds 0.35
        stable_comp = res.hourly.filter(pl.col("error_bar") == ErrorBar.STABLE.value)["hull_compactness"].to_numpy()
        assert float(np.max(stable_comp)) > 0.35

    def test_relay_calibration_recovers_relative_biases_and_drifts(self):
        asv_raw, _, _ = generate_shuttle_rover_case("e1_steady", "b2_bias_drift", "s1_raw_vtack")
        asv_cal, est_drifts = calibrate_relay_rendezvous_co2(asv_raw)

        mean_b0 = sum(d.static_bias_ppm for d in DEFAULT_CAROUSEL_SENSOR_DRIFT) / 3.0
        mean_bd = sum(d.linear_drift_ppm_day for d in DEFAULT_CAROUSEL_SENSOR_DRIFT) / 3.0
        for idx, true_d in enumerate(DEFAULT_CAROUSEL_SENSOR_DRIFT):
            est = est_drifts[f"Oshen{idx + 1}"]
            assert math.isclose(est.static_bias_ppm, true_d.static_bias_ppm - mean_b0, abs_tol=1e-5)
            assert math.isclose(est.linear_drift_ppm_day, true_d.linear_drift_ppm_day - mean_bd, abs_tol=1e-5)

        # Calibrated CO2 matches b1_clean + pure fleet-mean common-mode drift
        asv_clean, _, _ = generate_shuttle_rover_case("e1_steady", "b1_clean", "s1_raw_vtack")
        joined = asv_cal.join(
            asv_clean.select(["asv_id", "timestamp", pl.col("co2_1").alias("c_clean")]), on=["asv_id", "timestamp"]
        )
        t0 = joined["timestamp"].min()
        t_days = (joined["timestamp"] - t0).dt.total_seconds().to_numpy() / 86_400.0
        expected_common = mean_b0 + mean_bd * t_days
        diff = joined["co2_1"].to_numpy() - joined["c_clean"].to_numpy()
        np.testing.assert_allclose(diff, expected_common, atol=1e-4)

    @pytest.mark.parametrize(
        "call",
        [
            lambda: generate_shuttle_rover_case("bad_env", "b1_clean", "s1_raw_vtack"),
            lambda: generate_shuttle_rover_case("e1_steady", "bad_bias", "s1_raw_vtack"),
            lambda: generate_shuttle_rover_case("e1_steady", "b1_clean", "bad_pos"),
            lambda: generate_shuttle_rover_case("e1_steady", "b1_clean", "s1_raw_vtack", leg_hours=0),
            lambda: generate_shuttle_rover_case("e1_steady", "b1_clean", "s1_raw_vtack", swap_hours=0),
            lambda: generate_shuttle_rover_case("e1_steady", "b1_clean", "s1_raw_vtack", n_swaps=0),
            lambda: generate_shuttle_rover_case("e1_steady", "b1_clean", "s1_raw_vtack", tack_offset_ratio=-0.1),
            lambda: generate_shuttle_rover_case(
                "e1_steady",
                "b1_clean",
                "s1_raw_vtack",
                sensor_drifts=(SensorBiasDrift(0.0, 0.0),),  # ty: ignore[invalid-argument-type]
            ),
            lambda: generate_shuttle_rover_case(
                "e1_steady", "b1_clean", "s1_raw_vtack", vertices=ACAPULCO_EDDY_VERTICES[:2]
            ),
        ],
    )
    def test_invalid_parameters_raise_value_error(self, call):
        with pytest.raises(ValueError):
            call()

    def test_shuttle_benchmark_quantifies_rmse_vs_carousel(self):
        df = run_shuttle_rover_bias_benchmark()
        assert df.height == 12
        assert df.schema == EXPECTED_SHUTTLE_BENCHMARK_SCHEMA

        # Under e1_steady + b2_bias_drift:
        # 1) Raw 6-swap shuttle-rover reduces RMSE vs static p1
        # 2) Relay-calibrated mixed 3-ASV stream (s2_cal_vtack) improves further over p1 & p2 despite
        #    diamond <-> sliver hull transitions at V-tack leg boundaries
        # 3) Relay-calibrated 2-ASV station-pair stream (s3_cal_pair) eliminates hull-switch transients
        #    and beats both p1_static and p2_step120 carousel RMSE by > 20x
        row_raw = df.filter(
            (pl.col("env") == "e1_steady") & (pl.col("bias") == "b2_bias_drift") & (pl.col("pos") == "s1_raw_vtack")
        )
        row_cal = df.filter(
            (pl.col("env") == "e1_steady") & (pl.col("bias") == "b2_bias_drift") & (pl.col("pos") == "s2_cal_vtack")
        )
        row_pair = df.filter(
            (pl.col("env") == "e1_steady") & (pl.col("bias") == "b2_bias_drift") & (pl.col("pos") == "s3_cal_pair")
        )
        assert float(row_raw["rmse_vs_p1_ratio"][0]) < 1.0
        assert float(row_cal["rmse_vs_p1_ratio"][0]) < 0.65
        assert float(row_cal["rmse_vs_p2_ratio"][0]) < 0.65
        assert float(row_pair["rmse_vs_p1_ratio"][0]) < 0.05
        assert float(row_pair["rmse_vs_p2_ratio"][0]) < 0.05
        assert abs(float(row_pair["cdr_err_pct"][0])) < 2.0
        assert int(row_cal["hull_3asv_hours"][0]) > 60
        assert int(row_cal["diamond_2asv_hours"][0]) > 120
        assert int(row_pair["hull_3asv_hours"][0]) == 0
        # 288 hr minus up to 6 single-hour role-handoff boundary transitions
        assert int(row_pair["diamond_2asv_hours"][0]) >= 275
