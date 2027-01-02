"""Pytest test suite for Stage 3L Lagrangian wind-travel-time back-trajectory kernel."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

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
)
from perimeter_flux.flux import PeriodFluxResult, co2_mass_per_ppm_kg_m3, effective_mblh_m
from perimeter_flux.geodesy import local_en_to_latlon, project_latlon_to_local_en
from perimeter_flux.lagrangian import (
    PeriodHullCache,
    ProjectedHull,
    StepPointEvaluator,
    StepSignedDistance,
    signed_inward_distance,
)
from perimeter_flux.pipeline import compute_acpf, compute_acpf_from_aligned
from perimeter_flux.sample_data import ACAPULCO_EDDY_VERTICES, IDL_EQUATOR_EDDY_VERTICES
from perimeter_flux.synthetic import generate_scenario


def _build_aligned_polygon(
    vertices: list[tuple[float, float]],
    n_hours: int,
    *,
    u_by_hour: list[float],
    v_by_hour: list[float],
    mblh_by_hour: list[float] | None = None,
    co2_fn=None,
    start: datetime | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    base = start or datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
    lats = [p[0] for p in vertices]
    lons = [p[1] for p in vertices]
    xy_m, _, _ = project_latlon_to_local_en(lats, lons)
    mblh_seq = mblh_by_hour if mblh_by_hour is not None else [1000.0] * n_hours

    asv_rows: list[dict[str, object]] = []
    met_rows: list[dict[str, object]] = []
    for h in range(n_hours):
        ts = base + timedelta(hours=h)
        met_rows.append({"period_start": ts, "mblh_m": float(mblh_seq[h])})
        for idx, (lat, lon) in enumerate(vertices):
            x_m = float(xy_m[idx, 0])
            y_m = float(xy_m[idx, 1])
            if co2_fn is None:
                c1, c2 = 420.0, 420.0
            else:
                c1, c2 = co2_fn(h, idx, x_m, y_m)
            asv_rows.append(
                {
                    "period_start": ts,
                    "asv_id": f"Oshen{idx + 1}",
                    "latitude": lat,
                    "longitude": lon,
                    "u_wind": float(u_by_hour[h]),
                    "v_wind": float(v_by_hour[h]),
                    "wind_constancy": 1.0,
                    "co2_1": c1,
                    "co2_2": c2,
                    "asv_drift_speed_m_s": 0.0 if h > 0 else float("nan"),
                }
            )

    aligned_asvs = pl.DataFrame(
        asv_rows,
        schema={
            "period_start": pl.Datetime("us", "UTC"),
            "asv_id": pl.String,
            "latitude": pl.Float64,
            "longitude": pl.Float64,
            "u_wind": pl.Float64,
            "v_wind": pl.Float64,
            "wind_constancy": pl.Float64,
            "co2_1": pl.Float64,
            "co2_2": pl.Float64,
            "asv_drift_speed_m_s": pl.Float64,
        },
    )
    aligned_met = pl.DataFrame(
        met_rows,
        schema={"period_start": pl.Datetime("us", "UTC"), "mblh_m": pl.Float64},
    )
    return aligned_asvs, aligned_met


class TestStreamtubeQuadrature:
    """Verify composite Gauss-Legendre vertex-shadow sub-edge quadrature."""

    def test_quadrature_nodes_include_vertex_shadow_knots_and_sum_to_one(self):
        from perimeter_flux.lagrangian import compute_streamtube_quadrature_nodes

        # Triangle with upwind vertex at (-50 km, +20 km) casting shadow onto downwind edge
        hull_xy = np.array(
            [
                [-50_000.0, 20_000.0],
                [50_000.0, -40_000.0],
                [50_000.0, 60_000.0],
            ],
            dtype=np.float64,
        )
        edge_v0 = hull_xy[1]
        edge_v1 = hull_xy[2]
        wind_vec = np.array([8.0, 0.0], dtype=np.float64)

        s_nodes, w_nodes = compute_streamtube_quadrature_nodes(edge_v0, edge_v1, hull_xy, wind_vec)
        assert s_nodes.shape == w_nodes.shape
        # Upwind vertex splits [0, 1] into 2 sub-intervals -> 2 * 4 = 8 nodes
        assert s_nodes.size == 8
        assert np.all((s_nodes > 0.0) & (s_nodes < 1.0))
        assert np.all(w_nodes > 0.0)
        assert math.isclose(float(np.sum(w_nodes)), 1.0, rel_tol=0.0, abs_tol=1e-14)


class TestSteadyStateDivergenceTheoremEquivalence:
    """Verify exact steady linear-gradient CDRR across polygons, wind angles, and IDL."""

    @pytest.mark.parametrize("angle_deg", [0.0, 37.0, 125.0, -65.0])
    @pytest.mark.parametrize("polygon_kind", ["triangle", "pentagon", "hexagon", "idl_hexagon"])
    def test_steady_linear_gradient_matches_divergence_theorem_exactly(
        self,
        polygon_kind: str,
        angle_deg: float,
    ):
        if polygon_kind == "triangle":
            vertices = [ACAPULCO_EDDY_VERTICES[0], ACAPULCO_EDDY_VERTICES[2], ACAPULCO_EDDY_VERTICES[4]]
        elif polygon_kind == "pentagon":
            vertices = [
                ACAPULCO_EDDY_VERTICES[0],
                ACAPULCO_EDDY_VERTICES[1],
                ACAPULCO_EDDY_VERTICES[2],
                ACAPULCO_EDDY_VERTICES[4],
                ACAPULCO_EDDY_VERTICES[5],
            ]
        elif polygon_kind == "hexagon":
            vertices = list(ACAPULCO_EDDY_VERTICES)
        else:
            vertices = list(IDL_EQUATOR_EDDY_VERTICES)

        n_hours = 18
        speed = 9.0  # Max transit <= 220 km / 9 m/s ~ 6.8 hr -> hours 8..17 post-warmup
        u_w = speed * math.cos(math.radians(angle_deg))
        v_w = speed * math.sin(math.radians(angle_deg))
        gx, gy = -1.2e-5, 0.4e-5
        mblh = 950.0

        def co2_fn(_h: int, _idx: int, x_m: float, y_m: float) -> tuple[float, float]:
            c = 420.0 + gx * x_m + gy * y_m
            return (c, c)

        aligned_asvs, aligned_met = _build_aligned_polygon(
            vertices,
            n_hours,
            u_by_hour=[u_w] * n_hours,
            v_by_hour=[v_w] * n_hours,
            mblh_by_hour=[mblh] * n_hours,
            co2_fn=co2_fn,
        )
        res = compute_acpf_from_aligned(
            aligned_asvs,
            aligned_met,
            config=ACPFConfig(flux_method=FluxMethod.WIND_TRAVEL_TIME),
        )

        area_m2 = float(res.hourly["hull_area_km2"][0]) * 1e6
        kappa = co2_mass_per_ppm_kg_m3(DEFAULT_T_AIR_K, DEFAULT_P_ATM_PA)
        h_eff = effective_mblh_m(mblh, DEFAULT_T_AIR_K)
        expected_cdrr = KG_PER_S_TO_T_PER_HR * kappa * h_eff * (-(gx * u_w + gy * v_w)) * area_m2

        net = res.hourly["net_cdrr_tco2_hr"].to_numpy()
        valid = np.isfinite(net)
        assert np.count_nonzero(valid) >= 8
        assert np.all(np.isnan(net[:4]))  # Early warm-up hours must be NaN
        np.testing.assert_allclose(net[valid], expected_cdrr, rtol=1e-10, atol=1e-8)

    def test_two_asv_diamond_matches_analytical_cdrr_post_warmup(self):
        asv_df, met_df, meta = generate_scenario("two_asv_diamond")
        res = compute_acpf(asv_df, met_df, config=ACPFConfig(flux_method=FluxMethod.WIND_TRAVEL_TIME))
        net = res.hourly["net_cdrr_tco2_hr"].to_numpy()
        valid = np.isfinite(net)
        assert np.count_nonzero(valid) >= 10
        assert meta.expected_cdrr_tco2_hr is not None
        np.testing.assert_allclose(net[valid], meta.expected_cdrr_tco2_hr, rtol=1e-9)


class TestStartupWarmupVsDiagnosticBackfill:
    """Verify strict NaN warm-up vs. per-period-only opt-in startup diagnostic backfill."""

    def test_strict_warmup_vs_per_period_only_backfill_flag_and_error_bar(self):
        vertices = list(ACAPULCO_EDDY_VERTICES)
        n_hours = 18
        u_w, v_w = 8.0, 0.0  # ~220 km / 8 m/s ~ 7.6 hr transit -> hours 0..7 need pre-t0 lookback
        gx = -1.0e-5

        def co2_fn(_h: int, _idx: int, x_m: float, _y_m: float) -> tuple[float, float]:
            c = 420.0 + gx * x_m
            return (c, c)

        aligned_asvs, aligned_met = _build_aligned_polygon(
            vertices, n_hours, u_by_hour=[u_w] * n_hours, v_by_hour=[v_w] * n_hours, co2_fn=co2_fn
        )

        # 1. Strict warm-up (default): startup hours are NaN while keeping native STABLE ErrorBar
        strict_res = compute_acpf_from_aligned(
            aligned_asvs,
            aligned_met,
            config=ACPFConfig(flux_method=FluxMethod.WIND_TRAVEL_TIME, startup_backfill_window=None),
        )
        strict_net = strict_res.hourly["net_cdrr_tco2_hr"].to_numpy()
        assert np.all(np.isnan(strict_net[:6]))
        assert np.all(np.isfinite(strict_net[9:]))
        assert not strict_res.hourly["is_startup_backfilled"].any()
        assert set(strict_res.hourly["error_bar"].to_list()) == {ErrorBar.STABLE.value}

        # 2. Opt-in 2-hr diagnostic backfill: ONLY affected startup periods are flagged & elevated
        bf_res = compute_acpf_from_aligned(
            aligned_asvs,
            aligned_met,
            config=ACPFConfig(
                flux_method=FluxMethod.WIND_TRAVEL_TIME,
                startup_backfill_window=timedelta(hours=2),
            ),
        )
        bf_net = bf_res.hourly["net_cdrr_tco2_hr"].to_numpy()
        assert np.all(np.isfinite(bf_net))

        backfilled_flags = bf_res.hourly["is_startup_backfilled"].to_list()
        ebs = bf_res.hourly["error_bar"].to_list()
        for h in range(n_hours):
            if np.isnan(strict_net[h]):
                assert backfilled_flags[h] is True
                assert ebs[h] == ErrorBar.UNSTABLE_WIND_OR_MBLH.value
            else:
                assert backfilled_flags[h] is False
                assert ebs[h] == ErrorBar.STABLE.value
                assert math.isclose(float(bf_net[h]), float(strict_net[h]), rel_tol=1e-12)


class TestNonlinearFrontsCurvedWindsAndQAPropagation:
    """Verify nonlinear front cancellation, curved perimeter trajectories, stagnation cutoff, MBLH, and QA."""

    def test_sharp_nonlinear_front_without_interior_asvs_beats_column_storage(self):
        # Sharp 60 km Gaussian CO2 ridge advecting across 6 perimeter ASVs with zero ocean uptake
        vertices = list(ACAPULCO_EDDY_VERTICES)
        n_hours = 24
        u_w = 8.0
        sigma_m = 30_000.0
        dt_sec = 3600.0

        def ridge_co2(h: int, _idx: int, x_m: float, _y_m: float) -> tuple[float, float]:
            t_mid = (h + 0.5) * dt_sec
            x_center = -150_000.0 + u_w * t_mid
            c = 420.0 + 2.0 * math.exp(-0.5 * ((x_m - x_center) / sigma_m) ** 2)
            return (c, c)

        aligned_asvs, aligned_met = _build_aligned_polygon(
            vertices, n_hours, u_by_hour=[u_w] * n_hours, v_by_hour=[0.0] * n_hours, co2_fn=ridge_co2
        )
        wtt = compute_acpf_from_aligned(
            aligned_asvs, aligned_met, config=ACPFConfig(flux_method=FluxMethod.WIND_TRAVEL_TIME)
        )
        stor = compute_acpf_from_aligned(
            aligned_asvs, aligned_met, config=ACPFConfig(flux_method=FluxMethod.COLUMN_STORAGE)
        )

        wtt_net = wtt.hourly["net_cdrr_tco2_hr"].to_numpy()
        stor_net = stor.hourly["net_cdrr_tco2_hr"].to_numpy()
        valid = np.isfinite(wtt_net)
        assert np.count_nonzero(valid) >= 14

        wtt_rmse = float(np.sqrt(np.mean(wtt_net[valid] ** 2)))
        stor_rmse = float(np.sqrt(np.mean(stor_net[valid] ** 2)))
        # Even for a narrow 60 km sub-chord ridge (sigma = 30 km < L_edge ~ 110 km), WTT reduces RMSE > 5x
        assert wtt_rmse < 0.25 * stor_rmse

    def test_curved_perimeter_wind_rotation_tracks_passive_advected_field(self):
        # Smoothly rotating wind (0 -> 60 deg over 24 hr) computed strictly from perimeter ASV winds
        vertices = list(ACAPULCO_EDDY_VERTICES)
        n_hours = 24
        dt_sec = 3600.0
        speed = 8.0
        headings = [math.radians(60.0 * h / (n_hours - 1)) for h in range(n_hours)]
        u_seq = [speed * math.cos(a) for a in headings]
        v_seq = [speed * math.sin(a) for a in headings]

        # Exact cumulative displacement D(t_mid) for trapezoidal midpoint wind integration
        dx_mid = [0.0]
        dy_mid = [0.0]
        for h in range(1, n_hours):
            dx_mid.append(dx_mid[-1] + 0.5 * (u_seq[h - 1] + u_seq[h]) * dt_sec)
            dy_mid.append(dy_mid[-1] + 0.5 * (v_seq[h - 1] + v_seq[h]) * dt_sec)

        # 1. Plane-linear passive advected field cancels to machine precision under curved trajectory
        def linear_advected_co2(h: int, _idx: int, x_m: float, y_m: float) -> tuple[float, float]:
            c = 420.0 + 1.2e-5 * (x_m - dx_mid[h]) - 0.5e-5 * (y_m - dy_mid[h])
            return (c, c)

        aligned_lin, aligned_met = _build_aligned_polygon(
            vertices, n_hours, u_by_hour=u_seq, v_by_hour=v_seq, co2_fn=linear_advected_co2
        )
        res_lin = compute_acpf_from_aligned(
            aligned_lin, aligned_met, config=ACPFConfig(flux_method=FluxMethod.WIND_TRAVEL_TIME)
        )
        net_lin = res_lin.hourly["net_cdrr_tco2_hr"].to_numpy()
        valid_lin = np.isfinite(net_lin)
        assert np.count_nonzero(valid_lin) >= 12
        np.testing.assert_allclose(net_lin[valid_lin], 0.0, atol=1e-7)

        # 2. Nonlinear tanh passive advected front cancels > 98% of lateral spike
        def tanh_advected_co2(h: int, _idx: int, x_m: float, y_m: float) -> tuple[float, float]:
            arg = ((x_m - dx_mid[h]) + 0.4 * (y_m - dy_mid[h])) / 180_000.0
            c = 420.0 + 1.5 * math.tanh(arg)
            return (c, c)

        aligned_tanh, aligned_met2 = _build_aligned_polygon(
            vertices, n_hours, u_by_hour=u_seq, v_by_hour=v_seq, co2_fn=tanh_advected_co2
        )
        res_tanh = compute_acpf_from_aligned(
            aligned_tanh, aligned_met2, config=ACPFConfig(flux_method=FluxMethod.WIND_TRAVEL_TIME)
        )
        net_tanh = res_tanh.hourly["net_cdrr_tco2_hr"].to_numpy()
        lat_tanh = res_tanh.hourly["lateral_cdrr_tco2_hr"].to_numpy()
        valid_tanh = np.isfinite(net_tanh)
        assert float(np.max(np.abs(net_tanh[valid_tanh]))) < 0.02 * float(np.max(np.abs(lat_tanh[valid_tanh])))

    def test_calm_or_stagnant_wind_exceeding_max_transit_time_outputs_nan_and_unstable(self):
        vertices = list(ACAPULCO_EDDY_VERTICES)
        n_hours = 16
        # Very weak 1.0 m/s wind takes ~60 hr across 220 km eddy -> exceeds max_transit_time=12 hr
        aligned_asvs, aligned_met = _build_aligned_polygon(
            vertices, n_hours, u_by_hour=[1.0] * n_hours, v_by_hour=[0.0] * n_hours
        )
        res = compute_acpf_from_aligned(
            aligned_asvs,
            aligned_met,
            config=ACPFConfig(flux_method=FluxMethod.WIND_TRAVEL_TIME, max_transit_time=timedelta(hours=12)),
        )
        assert res.hourly["net_cdrr_tco2_hr"].is_nan().all()
        # Later hours definitely exceed max_transit_time before reaching t_0 -> UNSTABLE_WIND_OR_MBLH
        assert res.hourly["error_bar"][15] == ErrorBar.UNSTABLE_WIND_OR_MBLH.value

        # Zero wind at hour 10 also returns NaN with UNSTABLE_WIND_OR_MBLH
        u_zero = [8.0] * n_hours
        u_zero[10] = 0.0
        aligned_zero, aligned_met2 = _build_aligned_polygon(
            vertices, n_hours, u_by_hour=u_zero, v_by_hour=[0.0] * n_hours
        )
        res_zero = compute_acpf_from_aligned(
            aligned_zero, aligned_met2, config=ACPFConfig(flux_method=FluxMethod.WIND_TRAVEL_TIME)
        )
        assert math.isnan(float(res_zero.hourly["net_cdrr_tco2_hr"][10]))
        assert res_zero.hourly["error_bar"][10] == ErrorBar.UNSTABLE_WIND_OR_MBLH.value

    def test_moving_drifting_hull_recovers_steady_linear_gradient(self):
        # Orbiting ASVs at ~0.5 m/s across 24 hr with steady linear CO2 gradient
        base = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
        xy_base, origin_lat, origin_lon = project_latlon_to_local_en(
            [p[0] for p in ACAPULCO_EDDY_VERTICES],
            [p[1] for p in ACAPULCO_EDDY_VERTICES],
        )
        n_hours = 24
        u_w, v_w = 8.0, -2.0
        gx, gy = -1.2e-5, 0.3e-5
        mblh = 950.0
        omega = -0.5 / float(np.mean(np.linalg.norm(xy_base, axis=1)))

        asv_rows: list[dict[str, object]] = []
        met_rows: list[dict[str, object]] = []
        for h in range(n_hours):
            ts = base + timedelta(hours=h)
            t_mid = (h + 0.5) * 3600.0
            met_rows.append({"period_start": ts, "mblh_m": mblh})
            ang = omega * t_mid
            ca, sa = math.cos(ang), math.sin(ang)
            for idx in range(6):
                x_m = float(xy_base[idx, 0] * ca - xy_base[idx, 1] * sa)
                y_m = float(xy_base[idx, 0] * sa + xy_base[idx, 1] * ca)
                lat_arr, lon_arr = local_en_to_latlon(np.array([[x_m, y_m]]), origin_lat, origin_lon)
                c = 420.0 + gx * x_m + gy * y_m
                asv_rows.append(
                    {
                        "period_start": ts,
                        "asv_id": f"Oshen{idx + 1}",
                        "latitude": float(lat_arr[0]),
                        "longitude": float(lon_arr[0]),
                        "u_wind": u_w,
                        "v_wind": v_w,
                        "wind_constancy": 1.0,
                        "co2_1": c,
                        "co2_2": c,
                        "asv_drift_speed_m_s": 0.5 if h > 0 else float("nan"),
                    }
                )

        aligned_asvs = pl.DataFrame(asv_rows).with_columns(pl.col("period_start").cast(pl.Datetime("us", "UTC")))
        aligned_met = pl.DataFrame(met_rows).with_columns(pl.col("period_start").cast(pl.Datetime("us", "UTC")))
        res = compute_acpf_from_aligned(
            aligned_asvs, aligned_met, config=ACPFConfig(flux_method=FluxMethod.WIND_TRAVEL_TIME)
        )
        area_m2 = float(res.hourly["hull_area_km2"][15]) * 1e6
        kappa = co2_mass_per_ppm_kg_m3(DEFAULT_T_AIR_K, DEFAULT_P_ATM_PA)
        h_eff = effective_mblh_m(mblh, DEFAULT_T_AIR_K)
        expected_cdrr = KG_PER_S_TO_T_PER_HR * kappa * h_eff * (-(gx * u_w + gy * v_w)) * area_m2

        net = res.hourly["net_cdrr_tco2_hr"].to_numpy()
        valid = np.isfinite(net)
        assert np.count_nonzero(valid) >= 14
        # Moving-boundary swept area differs from instantaneous hull area by O(v_asv / w) (~0.4%)
        np.testing.assert_allclose(net[valid], expected_cdrr, rtol=5e-3)

    def test_trajectory_mblh_averaging_and_upwind_sensor_flag_propagation(self):
        # 20 hours with steady wind and linear MBLH ramp (800 -> 1180 m);
        # plus an upwind sensor discrepancy on Oshen2 (West vertex) ONLY at hour 5.
        vertices = list(ACAPULCO_EDDY_VERTICES)
        n_hours = 20
        u_w = 8.0
        gx = -1.0e-5
        mblhs = [800.0 + 20.0 * h for h in range(n_hours)]

        def co2_fn(h: int, idx: int, x_m: float, _y_m: float) -> tuple[float, float]:
            c = 420.0 + gx * x_m
            if h == 5 and idx == 1:  # Oshen2 is the upwind West vertex
                return (c, c + 4.0)
            return (c, c)

        aligned_asvs, aligned_met = _build_aligned_polygon(
            vertices, n_hours, u_by_hour=[u_w] * n_hours, v_by_hour=[0.0] * n_hours, mblh_by_hour=mblhs, co2_fn=co2_fn
        )
        res = compute_acpf_from_aligned(
            aligned_asvs, aligned_met, config=ACPFConfig(flux_method=FluxMethod.WIND_TRAVEL_TIME)
        )
        ebs = res.hourly["error_bar"].to_list()
        # Around hours 12..14 (~7-8 hr downwind of hour 5), upwind Oshen2 discrepancy propagates forward
        assert ErrorBar.CO2_SENSOR_DISCREPANCY.value in ebs[10:16]
        # Far later hours (e.g. hour 19, ~14 hr after hour 5) are unaffected -> STABLE
        assert ebs[19] == ErrorBar.STABLE.value

        # At hour 19, mean_transit_hours ~ 6-7 hr -> trajectory-averaged H_eff uses earlier shallower MBLH
        # so net CDRR is strictly less than exit-only MBLH scaling at hour 19
        area_m2 = float(res.hourly["hull_area_km2"][19]) * 1e6
        kappa = co2_mass_per_ppm_kg_m3(DEFAULT_T_AIR_K, DEFAULT_P_ATM_PA)
        exit_only_cdrr = (
            KG_PER_S_TO_T_PER_HR * kappa * effective_mblh_m(mblhs[19], DEFAULT_T_AIR_K) * (-gx * u_w) * area_m2
        )
        net_19 = float(res.hourly["net_cdrr_tco2_hr"][19])
        assert 0.85 * exit_only_cdrr < net_19 < 0.99 * exit_only_cdrr

    def test_grazing_flank_edge_crossing_returns_finite_stable_flux(self):
        # Hour 19 has w_19 . n_north = +0.10 m/s while hour 18 has w_18 . n_north = -0.15 m/s
        # (-w_bar . n_north = +0.025 >= 0, which must NOT trigger a false stagnant cutoff).
        vertices = [
            (-0.9, -1.0),
            (0.9, -1.0),
            (0.9, 1.0),
            (-0.9, 1.0),
        ]
        n_hours = 20
        u_seq = [8.0] * n_hours
        v_seq = [-0.15] * (n_hours - 1) + [0.10]
        gx = -1.0e-5

        def co2_fn(_h: int, _idx: int, x_m: float, _y_m: float) -> tuple[float, float]:
            c = 420.0 + gx * x_m
            return (c, c)

        aligned_asvs, aligned_met = _build_aligned_polygon(
            vertices, n_hours, u_by_hour=u_seq, v_by_hour=v_seq, co2_fn=co2_fn
        )
        res = compute_acpf_from_aligned(
            aligned_asvs, aligned_met, config=ACPFConfig(flux_method=FluxMethod.WIND_TRAVEL_TIME)
        )
        net_19 = float(res.hourly["net_cdrr_tco2_hr"][19])
        assert math.isfinite(net_19)
        assert net_19 > 0.0
        assert res.hourly["error_bar"][19] == ErrorBar.STABLE.value

    def test_historical_wind_instability_masked_by_sensor_discrepancy_propagates(self):
        # At hour 5, wind speed jumps 8 -> 13 m/s (unstable) AND downwind East vertex Oshen4
        # has a co2_1/co2_2 discrepancy so final_error_bars[5] == CO2_SENSOR_DISCREPANCY.
        # Later hour 10 parcels transit through hour 5 over the polygon without touching
        # hour 5's downwind vertex, so hour 10 must still inherit UNSTABLE_WIND_OR_MBLH.
        vertices = list(ACAPULCO_EDDY_VERTICES)
        n_hours = 16
        u_seq = [8.0] * 5 + [13.0] * (n_hours - 5)
        gx = -1.0e-5

        def co2_fn(h: int, idx: int, x_m: float, _y_m: float) -> tuple[float, float]:
            c = 420.0 + gx * x_m
            # Oshen5 (idx 4) is the downwind East vertex of Acapulco polygon
            if h == 5 and idx == 4:
                return (c, c + 5.0)
            return (c, c)

        aligned_asvs, aligned_met = _build_aligned_polygon(
            vertices, n_hours, u_by_hour=u_seq, v_by_hour=[0.0] * n_hours, co2_fn=co2_fn
        )
        res = compute_acpf_from_aligned(
            aligned_asvs, aligned_met, config=ACPFConfig(flux_method=FluxMethod.WIND_TRAVEL_TIME)
        )
        assert res.hourly["error_bar"][5] == ErrorBar.CO2_SENSOR_DISCREPANCY.value
        assert res.hourly["error_bar"][10] == ErrorBar.UNSTABLE_WIND_OR_MBLH.value

    def test_single_sensor_upwind_triangle_stays_stable_without_false_discrepancy(self):
        # 3-ASV triangle with single active CO2 sensor (co2_2 = NaN) throughout
        vertices = [ACAPULCO_EDDY_VERTICES[0], ACAPULCO_EDDY_VERTICES[2], ACAPULCO_EDDY_VERTICES[4]]
        n_hours = 20
        gx = -1.2e-5

        def co2_fn(_h: int, _idx: int, x_m: float, _y_m: float) -> tuple[float, float]:
            return (420.0 + gx * x_m, float("nan"))

        aligned_asvs, aligned_met = _build_aligned_polygon(
            vertices, n_hours, u_by_hour=[8.0] * n_hours, v_by_hour=[0.0] * n_hours, co2_fn=co2_fn
        )
        res = compute_acpf_from_aligned(
            aligned_asvs, aligned_met, config=ACPFConfig(flux_method=FluxMethod.WIND_TRAVEL_TIME)
        )
        assert set(res.hourly["error_bar"].to_list()) == {ErrorBar.STABLE.value}
        assert res.hourly["max_co2_sensor_diff_ppm"].is_nan().all()
        post = res.hourly["net_cdrr_tco2_hr"].to_numpy()
        valid = np.isfinite(post)
        assert np.count_nonzero(valid) >= 8
        assert np.all(post[valid] > 0.0)


def _make_square_hull(half_width: float) -> ProjectedHull:
    verts = np.array(
        [[-half_width, -half_width], [half_width, -half_width], [half_width, half_width], [-half_width, half_width]],
        dtype=np.float64,
    )
    edges_d = np.roll(verts, -1, axis=0) - verts
    edges_len2 = np.sum(edges_d * edges_d, axis=1)
    lengths = np.sqrt(edges_len2)
    normals = np.column_stack((edges_d[:, 1] / lengths, -edges_d[:, 0] / lengths))
    return ProjectedHull(
        vertices_xy=verts,
        edges_v0=verts,
        edges_d=edges_d,
        edges_len2=edges_len2,
        normals=normals,
        vertex_co2=np.full(4, 420.0, dtype=np.float64),
        vertex_co2_flagged=np.zeros(4, dtype=bool),
        is_extrapolated=False,
    )


class TestCallableHelpers:
    """Focused tests for slotted callable helpers extracted from nested closures."""

    def test_step_point_evaluator_linear_and_quadratic(self) -> None:
        x_curr = np.array([10.0, 20.0], dtype=np.float64)
        w_hi = np.array([2.0, 0.0], dtype=np.float64)
        w_lo = np.array([4.0, -2.0], dtype=np.float64)
        dw = w_lo - w_hi
        w_bar = 0.5 * (w_hi + w_lo)
        step_dt = 10.0

        lin = StepPointEvaluator(x_curr, w_hi, dw, w_bar, step_dt, use_quadratic_grazing=False)
        np.testing.assert_allclose(lin(0.5), x_curr - 5.0 * w_bar, atol=1e-12)

        quad = StepPointEvaluator(x_curr, w_hi, dw, w_bar, step_dt, use_quadratic_grazing=True)
        expected_quad = x_curr - step_dt * (0.5 * w_hi + 0.125 * dw)
        np.testing.assert_allclose(quad(0.5), expected_quad, atol=1e-12)

    def test_step_signed_distance_stationary_and_moving(self) -> None:
        x_curr = np.array([0.0, 0.0], dtype=np.float64)
        zero = np.zeros(2, dtype=np.float64)
        pt_at = StepPointEvaluator(x_curr, zero, zero, zero, 1.0, use_quadratic_grazing=False)
        hull_hi = _make_square_hull(10.0)
        hull_lo = _make_square_hull(20.0)

        stat = StepSignedDistance(pt_at, hull_hi, hull_lo, is_stationary=True)
        assert math.isclose(stat(0.5), signed_inward_distance(x_curr, hull_hi), abs_tol=1e-12)

        moving = StepSignedDistance(pt_at, hull_hi, hull_lo, is_stationary=False)
        expected = 0.25 * signed_inward_distance(x_curr, hull_hi) + 0.75 * signed_inward_distance(x_curr, hull_lo)
        assert math.isclose(moving(0.75), expected, abs_tol=1e-12)

    def test_period_hull_cache_memoizes_and_isolates_instances(self) -> None:
        def _make_period_result(origin_lat_deg: float, origin_lon_deg: float) -> PeriodFluxResult:
            return PeriodFluxResult(
                lateral_cdrr_tco2_hr=0.0,
                lateral_cdrr_tco2_km2_hr=0.0,
                error_bar=ErrorBar.STABLE,
                n_asvs_total=0,
                n_asvs_hull=0,
                hull_start_asv_id=None,
                origin_lat_deg=origin_lat_deg,
                origin_lon_deg=origin_lon_deg,
                hull_area_m2=1.0,
                hull_perimeter_m=4.0,
                hull_compactness=1.0,
                mblh_m=1000.0,
                effective_mblh_m=1000.0,
                t_air_k=290.0,
                p_atm_pa=101325.0,
                box_mean_co2_ppm=420.0,
                co2_ref_ppm=420.0,
                mean_wind_u=1.0,
                mean_wind_v=0.0,
                mean_wind_speed_m_s=1.0,
                wind_divergence_m2_s=0.0,
                wind_constancy_min=1.0,
                max_co2_sensor_diff_ppm=0.0,
                flagged_co2_asv_ids=(),
                max_asv_drift_speed_m_s=0.0,
                edges=(),
                asv_details=(),
            )

        r0 = _make_period_result(16.0, -100.0)
        r1 = _make_period_result(16.1, -100.1)
        sentinel_0 = _make_square_hull(5.0)
        sentinel_1 = _make_square_hull(8.0)

        with patch("perimeter_flux.lagrangian._project_hull_to_origin", side_effect=[sentinel_0, sentinel_1]) as mock_proj:
            cache_a = PeriodHullCache([r0, r1], period_idx=0, period_result=r0)
            cache_b = PeriodHullCache([r0, r1], period_idx=1, period_result=r1)

            assert cache_a(0) is sentinel_0
            assert cache_a(0) is sentinel_0
            assert cache_b(0) is sentinel_1
            assert mock_proj.call_count == 2
            assert mock_proj.call_args_list[0].kwargs["is_same_origin"] is True
            assert mock_proj.call_args_list[1].kwargs["is_same_origin"] is False
