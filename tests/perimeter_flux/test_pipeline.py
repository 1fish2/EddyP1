"""Pytest test suite for Stage 3 multi-period ACPF orchestration, storage term, and window summaries."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from perimeter_flux.config import (
    DEFAULT_P_ATM_PA,
    DEFAULT_T_AIR_K,
    ERROR_BAR_DTYPE,
    KG_PER_S_TO_T_PER_HR,
    ACPFConfig,
    ErrorBar,
    FluxMethod,
    is_pseudo_asv_id,
)
from perimeter_flux.flux import co2_mass_per_ppm_kg_m3, effective_mblh_m
from perimeter_flux.geodesy import local_en_to_latlon, project_latlon_to_local_en
from perimeter_flux.pipeline import (
    ACPFResult,
    MethodComparisonResult,
    compare_flux_methods,
    compute_acpf,
    compute_acpf_from_aligned,
    summarize_acpf_totals,
    summarize_window,
)
from perimeter_flux.rendezvous import RENDEZVOUS_SCHEMA
from perimeter_flux.sample_data import ACAPULCO_EDDY_VERTICES


def _build_aligned_acapulco_inputs(
    n_hours: int,
    *,
    start: datetime | None = None,
    u_by_hour: list[float] | None = None,
    v_by_hour: list[float] | None = None,
    mblh_by_hour: list[float] | None = None,
    co2_fn=None,
    active_asv_counts: list[int] | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Helper producing pre-aligned Stage 1 DataFrames on ACAPULCO_EDDY_VERTICES."""
    base = start or datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
    lats = [p[0] for p in ACAPULCO_EDDY_VERTICES]
    lons = [p[1] for p in ACAPULCO_EDDY_VERTICES]
    xy_m, _, _ = project_latlon_to_local_en(lats, lons)

    u_seq = u_by_hour if u_by_hour is not None else [6.0] * n_hours
    v_seq = v_by_hour if v_by_hour is not None else [0.0] * n_hours
    mblh_seq = mblh_by_hour if mblh_by_hour is not None else [1000.0] * n_hours
    counts = active_asv_counts if active_asv_counts is not None else [6] * n_hours

    asv_rows: list[dict[str, object]] = []
    met_rows: list[dict[str, object]] = []
    for h in range(n_hours):
        ts = base + timedelta(hours=h)
        met_rows.append({"period_start": ts, "mblh_m": float(mblh_seq[h])})
        for idx in range(counts[h]):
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
                    "latitude": lats[idx],
                    "longitude": lons[idx],
                    "u_wind": float(u_seq[h]),
                    "v_wind": float(v_seq[h]),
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


class TestEndToEndAsyncPipeline:
    """Verify full Stage 1 -> Stage 2 -> Stage 3 async pipeline and output schemas."""

    def test_async_steady_drawdown_exact_flux_and_schemas(self):
        base = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
        lats = [p[0] for p in ACAPULCO_EDDY_VERTICES]
        lons = [p[1] for p in ACAPULCO_EDDY_VERTICES]
        xy_m, _, _ = project_latlon_to_local_en(lats, lons)

        u_wind, v_wind = 7.0, -2.5
        gx, gy = -1.2e-5, 0.4e-5
        mblh = 950.0

        # Irregular asynchronous timestamps per ASV spanning [0, 5 hr]
        asv_rows: list[dict[str, object]] = []
        for idx in range(6):
            c = 418.0 + gx * float(xy_m[idx, 0]) + gy * float(xy_m[idx, 1])
            # Different irregular spacing per ASV covering [0, 300 min]
            minute_marks = sorted({0, 300, *(range(7 * (idx + 1), 300, 17 + idx * 3))})
            for m in minute_marks:
                asv_rows.append(
                    {
                        "asv_id": f"Oshen{idx + 1}",
                        "timestamp": base + timedelta(minutes=m),
                        "latitude": lats[idx],
                        "longitude": lons[idx],
                        "co2_1": c,
                        "co2_2": c + 0.1,
                        "u_wind": u_wind,
                        "v_wind": v_wind,
                    }
                )

        asv_df = pl.DataFrame(asv_rows).with_columns(pl.col("timestamp").cast(pl.Datetime("us", "UTC")))
        met_df = pl.DataFrame(
            {
                "timestamp": [base + timedelta(hours=h) for h in range(5)],
                "mblh_m": [mblh] * 5,
            }
        ).with_columns(pl.col("timestamp").cast(pl.Datetime("us", "UTC")))

        result = compute_acpf(
            asv_df,
            met_df,
            config=ACPFConfig(flux_method=FluxMethod.COLUMN_STORAGE),
        )
        assert isinstance(result, ACPFResult)
        assert result.hourly.height == 5
        assert result.edges.height == 5 * 6
        assert result.aligned_asvs.height == 5 * 6

        # Verify ErrorBar Polars Enum dtype & ordering
        assert result.hourly.schema["error_bar"] == ERROR_BAR_DTYPE
        assert result.hourly.filter(pl.col("error_bar") == ErrorBar.STABLE).height == 5

        # Verify exact analytical CDRR and zero storage flux in steady state
        area_m2 = float(result.hourly["hull_area_km2"][0]) * 1e6
        kappa = co2_mass_per_ppm_kg_m3(DEFAULT_T_AIR_K, DEFAULT_P_ATM_PA)
        h_eff = effective_mblh_m(mblh, DEFAULT_T_AIR_K)
        expected_cdrr = KG_PER_S_TO_T_PER_HR * kappa * h_eff * (-(gx * u_wind + gy * v_wind)) * area_m2

        np.testing.assert_allclose(result.hourly["lateral_cdrr_tco2_hr"].to_numpy(), expected_cdrr, rtol=1e-10)
        # 1 ULP on ~420 ppm over a ~38,000 km^2 MBL column is ~4e-9 tCO2/hr
        np.testing.assert_allclose(result.hourly["storage_flux_tco2_hr"].to_numpy(), 0.0, atol=1e-7)
        np.testing.assert_allclose(result.hourly["net_cdrr_tco2_hr"].to_numpy(), expected_cdrr, rtol=1e-10)

        # Verify canonical hull start in hourly and edges tables
        assert result.hourly["hull_start_asv_id"].to_list() == ["Oshen1"] * 5
        first_edges = result.edges.filter(pl.col("edge_idx") == 0)
        assert first_edges["start_asv_id"].to_list() == ["Oshen1"] * 5
        assert result.aligned_asvs["on_hull"].all()

    def test_async_two_asv_diamond_end_to_end_storage_and_window_summary(self):
        base = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
        pair_coords = [ACAPULCO_EDDY_VERTICES[1], ACAPULCO_EDDY_VERTICES[4]]  # West -> East chord
        lats = [p[0] for p in pair_coords]
        lons = [p[1] for p in pair_coords]
        xy_m, _, _ = project_latlon_to_local_en(lats, lons)
        dx = float(xy_m[1, 0] - xy_m[0, 0])
        dy = float(xy_m[1, 1] - xy_m[0, 1])
        d12 = math.hypot(dx, dy)
        tx, ty = dx / d12, dy / d12

        speed = 7.5
        u_wind, v_wind = speed * tx, speed * ty
        # Steady drawdown along chord (-1.2e-5 ppm/m) + advecting synoptic front (-0.8e-5 ppm/m)
        g_steady = -1.2e-5
        g_front = -0.8e-5
        mblh = 950.0

        asv_rows: list[dict[str, object]] = []
        for idx in range(2):
            s_coord = float(xy_m[idx, 0]) * tx + float(xy_m[idx, 1]) * ty
            minute_marks = sorted({0, 300, *(range(6 * (idx + 1), 300, 15 + idx * 4))})
            for m in minute_marks:
                t_sec = m * 60.0
                c = 419.0 + g_steady * s_coord + g_front * (s_coord - speed * t_sec)
                asv_rows.append(
                    {
                        "asv_id": f"Oshen{idx + 1}",
                        "timestamp": base + timedelta(minutes=m),
                        "latitude": lats[idx],
                        "longitude": lons[idx],
                        "co2_1": c,
                        "co2_2": c,
                        "u_wind": u_wind,
                        "v_wind": v_wind,
                    }
                )

        asv_df = pl.DataFrame(asv_rows).with_columns(pl.col("timestamp").cast(pl.Datetime("us", "UTC")))
        met_df = pl.DataFrame(
            {
                "timestamp": [base + timedelta(hours=h) for h in range(5)],
                "mblh_m": [mblh] * 5,
            }
        ).with_columns(pl.col("timestamp").cast(pl.Datetime("us", "UTC")))

        result = compute_acpf(
            asv_df,
            met_df,
            config=ACPFConfig(flux_method=FluxMethod.COLUMN_STORAGE),
        )
        assert result.hourly.height == 5
        assert result.edges.height == 5 * 4
        assert result.aligned_asvs.height == 5 * 4
        assert result.hourly["n_asvs_total"].to_list() == [2] * 5
        assert result.hourly["n_asvs_hull"].to_list() == [4] * 5
        assert result.hourly["error_bar"].to_list() == [ErrorBar.TWO_ASV_EXTRAPOLATED.value] * 5

        # Pseudo-ASVs present in aligned_asvs with * prefix and NaN sensor/constancy fields
        pseudo_rows = result.aligned_asvs.filter(
            pl.col("asv_id").map_elements(is_pseudo_asv_id, return_dtype=pl.Boolean)
        )
        assert pseudo_rows.height == 5 * 2
        assert set(pseudo_rows["asv_id"].unique().to_list()) == {
            "*Oshen1-Oshen2",
            "*Oshen2-Oshen1",
        }
        assert pseudo_rows["co2_sensor_diff_ppm"].is_nan().all()
        assert pseudo_rows["wind_constancy"].is_nan().all()

        # Storage term cancels the advecting front on the 2-ASV diamond, isolating steady CDRR
        area_m2 = 0.5 * d12 * d12
        kappa = co2_mass_per_ppm_kg_m3(DEFAULT_T_AIR_K, DEFAULT_P_ATM_PA)
        h_eff = effective_mblh_m(mblh, DEFAULT_T_AIR_K)
        expected_steady_cdrr = KG_PER_S_TO_T_PER_HR * kappa * h_eff * (-g_steady * speed) * area_m2
        np.testing.assert_allclose(
            result.hourly["net_cdrr_tco2_hr"].to_numpy(),
            expected_steady_cdrr,
            rtol=1e-9,
        )

        # Rolling window summary with max_error_bar=TWO_ASV_EXTRAPOLATED includes all 5 periods
        win = summarize_window(
            result.hourly,
            timedelta(hours=3),
            max_error_bar=ErrorBar.TWO_ASV_EXTRAPOLATED,
        )
        assert win["n_periods_valid"].to_list() == [1, 2, 3, 3, 3]
        np.testing.assert_allclose(
            win["mean_net_cdrr_tco2_hr"].to_numpy(),
            expected_steady_cdrr,
            rtol=1e-9,
        )

    def test_empty_inputs_return_empty_typed_frames(self):
        empty_asv = pl.DataFrame(
            schema={
                "asv_id": pl.String,
                "timestamp": pl.Datetime("us", "UTC"),
                "latitude": pl.Float64,
                "longitude": pl.Float64,
                "co2_1": pl.Float64,
                "co2_2": pl.Float64,
                "u_wind": pl.Float64,
                "v_wind": pl.Float64,
            }
        )
        empty_met = pl.DataFrame(schema={"timestamp": pl.Datetime("us", "UTC"), "mblh_m": pl.Float64})
        res = compute_acpf(empty_asv, empty_met)
        assert res.hourly.height == 0
        assert res.edges.height == 0
        assert res.aligned_asvs.height == 0
        assert res.hourly.schema["error_bar"] == ERROR_BAR_DTYPE


class TestInterPeriodStabilityAndPrecedence:
    """Verify circular wind wrap-around, MBLH/wind shifts, and ErrorBar precedence."""

    def test_circular_wrap_safe_wind_shift_350_to_10_degrees(self):
        speed = 6.0
        headings_deg = [350.0, 10.0, 350.0]
        u_seq = [speed * math.cos(math.radians(a)) for a in headings_deg]
        v_seq = [speed * math.sin(math.radians(a)) for a in headings_deg]
        aligned_asvs, aligned_met = _build_aligned_acapulco_inputs(3, u_by_hour=u_seq, v_by_hour=v_seq)

        res = compute_acpf_from_aligned(aligned_asvs, aligned_met)
        deltas = res.hourly["wind_dir_delta_deg"].to_numpy()
        assert np.isnan(deltas[0])
        assert math.isclose(deltas[1], 20.0, abs_tol=1e-9)
        assert math.isclose(deltas[2], -20.0, abs_tol=1e-9)
        assert res.hourly["error_bar"].to_list() == [ErrorBar.STABLE.value] * 3

    def test_wind_shift_speed_jump_mblh_ramp_and_worst_case_precedence(self):
        # Hour 0: baseline (heading 0 deg, speed 5 m/s, mblh 1000 m) -> STABLE
        # Hour 1: +50 deg wind shift (> 30 deg) -> UNSTABLE_WIND_OR_MBLH
        # Hour 2: speed jump 5 -> 10 m/s (rel delta = +0.5 > 0.35) -> UNSTABLE_WIND_OR_MBLH
        # Hour 3: MBLH ramp 1000 -> 1500 m (rel delta = +0.333 > 0.25) -> UNSTABLE_WIND_OR_MBLH
        # Hour 4: +60 deg wind shift AND Oshen3 4.0 ppm CO2 discrepancy -> CO2_SENSOR_DISCREPANCY wins!
        # Hour 5: +60 deg wind shift AND only 2 ASVs (aligned ~21 deg with Oshen1->Oshen2) -> finite TWO_ASV_EXTRAPOLATED!
        # Hour 6: cross-wind (~89 deg to Oshen1->Oshen2) AND only 2 ASVs -> NaN TWO_ASV_EXTRAPOLATED!
        headings = [0.0, 50.0, 50.0, 50.0, 110.0, 180.0, 110.0]
        speeds = [5.0, 5.0, 10.0, 10.0, 10.0, 10.0, 10.0]
        mblhs = [1000.0, 1000.0, 1000.0, 1500.0, 1500.0, 1500.0, 1500.0]
        counts = [6, 6, 6, 6, 6, 2, 2]
        u_seq = [s * math.cos(math.radians(a)) for s, a in zip(speeds, headings, strict=True)]
        v_seq = [s * math.sin(math.radians(a)) for s, a in zip(speeds, headings, strict=True)]

        def co2_fn(h: int, idx: int, _x: float, _y: float) -> tuple[float, float]:
            if h == 4 and idx == 2:  # Oshen3 sensor discrepancy during wind shift
                return (418.0, 422.0)
            return (420.0, 420.0)

        aligned_asvs, aligned_met = _build_aligned_acapulco_inputs(
            7,
            u_by_hour=u_seq,
            v_by_hour=v_seq,
            mblh_by_hour=mblhs,
            co2_fn=co2_fn,
            active_asv_counts=counts,
        )
        res = compute_acpf_from_aligned(aligned_asvs, aligned_met)

        assert res.hourly["error_bar"].to_list() == [
            ErrorBar.STABLE.value,
            ErrorBar.UNSTABLE_WIND_OR_MBLH.value,
            ErrorBar.UNSTABLE_WIND_OR_MBLH.value,
            ErrorBar.UNSTABLE_WIND_OR_MBLH.value,
            ErrorBar.CO2_SENSOR_DISCREPANCY.value,
            ErrorBar.TWO_ASV_EXTRAPOLATED.value,
            ErrorBar.TWO_ASV_EXTRAPOLATED.value,
        ]
        # Diagnostics preserved even when higher-severity ErrorBar wins in Hour 4
        assert math.isclose(float(res.hourly["wind_dir_delta_deg"][4]), 60.0, abs_tol=1e-9)
        assert math.isclose(float(res.hourly["max_co2_sensor_diff_ppm"][4]), 4.0, abs_tol=1e-9)
        assert int(res.hourly["n_co2_flagged_asvs"][4]) == 1
        # Hour 5 is chord-aligned (~21 deg <= 45 deg) -> finite 0.0 flux; Hour 6 is cross-wind -> NaN
        assert math.isclose(float(res.hourly["lateral_cdrr_tco2_hr"][5]), 0.0, abs_tol=1e-12)
        assert math.isnan(float(res.hourly["lateral_cdrr_tco2_hr"][6]))


class TestStorageTermAndSynopticFrontCancellation:
    """Verify synoptic front cancellation, zero-wind pure storage, and gapped stencils."""

    def test_propagating_linear_synoptic_front_cancels_to_zero_net_cdrr(self):
        # Passive tracer c(x, t) = 420 + gx * (x - u * t) with zero ocean uptake.
        # Advection causes a large transient lateral flux, canceled exactly by storage flux.
        u = 8.0
        gx = -1.5e-5  # ppm / m -> dc/dt = -gx * u = +1.2e-4 ppm / s
        dt_sec = 3600.0

        def front_co2(h: int, _idx: int, x_m: float, _y_m: float) -> tuple[float, float]:
            t_mid = (h + 0.5) * dt_sec
            c = 420.0 + gx * (x_m - u * t_mid)
            return (c, c)

        aligned_asvs, aligned_met = _build_aligned_acapulco_inputs(
            6, u_by_hour=[u] * 6, v_by_hour=[0.0] * 6, co2_fn=front_co2
        )
        res = compute_acpf_from_aligned(
            aligned_asvs,
            aligned_met,
            config=ACPFConfig(flux_method=FluxMethod.COLUMN_STORAGE),
        )

        lat_flux = res.hourly["lateral_cdrr_tco2_hr"].to_numpy()
        stor_flux = res.hourly["storage_flux_tco2_hr"].to_numpy()
        net_flux = res.hourly["net_cdrr_tco2_hr"].to_numpy()

        # Lateral spike is substantially non-zero (positive fake uptake)
        assert np.all(lat_flux > 100.0)
        # Storage flux is equal and opposite; net CDRR cancels to zero within float64 ULP (~1e-8 tCO2/hr)
        np.testing.assert_allclose(stor_flux, -lat_flux, rtol=1e-10)
        np.testing.assert_allclose(net_flux, 0.0, atol=1e-7)

    def test_zero_wind_pure_storage_drawdown(self):
        # Zero wind => Phi_lat == 0; uniform box CO2 drops at -0.5 ppm/hr => positive storage CDRR
        rate_ppm_per_hr = -0.5

        def drawdown_co2(h: int, _idx: int, _x_m: float, _y_m: float) -> tuple[float, float]:
            c = 420.0 + rate_ppm_per_hr * h
            return (c, c)

        aligned_asvs, aligned_met = _build_aligned_acapulco_inputs(
            5, u_by_hour=[0.0] * 5, v_by_hour=[0.0] * 5, co2_fn=drawdown_co2
        )
        res = compute_acpf_from_aligned(
            aligned_asvs,
            aligned_met,
            config=ACPFConfig(flux_method=FluxMethod.COLUMN_STORAGE),
        )

        area_m2 = float(res.hourly["hull_area_km2"][0]) * 1e6
        kappa = co2_mass_per_ppm_kg_m3(DEFAULT_T_AIR_K, DEFAULT_P_ATM_PA)
        h_eff = effective_mblh_m(1000.0, DEFAULT_T_AIR_K)
        expected_stor = -KG_PER_S_TO_T_PER_HR * kappa * area_m2 * h_eff * (rate_ppm_per_hr / 3600.0)
        assert expected_stor > 0.0

        np.testing.assert_allclose(res.hourly["lateral_cdrr_tco2_hr"].to_numpy(), 0.0, atol=1e-12)
        np.testing.assert_allclose(res.hourly["storage_flux_tco2_hr"].to_numpy(), expected_stor, rtol=1e-10)
        np.testing.assert_allclose(res.hourly["net_cdrr_tco2_hr"].to_numpy(), expected_stor, rtol=1e-10)

    def test_contiguous_boundary_centered_and_isolated_storage_stencils(self):
        # 8 hours with quadratic box CO2 c(h) = 420 + 0.2 * h^2 so forward/centered/backward differ!
        # Valid pattern: [V, V, V, X, V, X, V, V]
        #   h=0: start of run -> forward  (c[1] - c[0]) / dt
        #   h=1: interior     -> centered (c[2] - c[0]) / (2 dt)
        #   h=2: end of run   -> backward (c[2] - c[1]) / dt
        #   h=3: invalid (1 ASV) -> NaN
        #   h=4: isolated valid  -> NaN
        #   h=5: invalid (1 ASV) -> NaN
        #   h=6: start of run -> forward  (c[7] - c[6]) / dt
        #   h=7: end of run   -> backward (c[7] - c[6]) / dt
        counts = [6, 6, 6, 1, 6, 1, 6, 6]
        c_vals = [420.0 + 0.2 * (h**2) for h in range(8)]

        def quad_co2(h: int, _idx: int, _x_m: float, _y_m: float) -> tuple[float, float]:
            return (c_vals[h], c_vals[h])

        aligned_asvs, aligned_met = _build_aligned_acapulco_inputs(
            8, u_by_hour=[0.0] * 8, v_by_hour=[0.0] * 8, co2_fn=quad_co2, active_asv_counts=counts
        )
        res = compute_acpf_from_aligned(
            aligned_asvs,
            aligned_met,
            config=ACPFConfig(flux_method=FluxMethod.COLUMN_STORAGE),
        )

        area_m2 = float(res.hourly["hull_area_km2"][0]) * 1e6
        kappa = co2_mass_per_ppm_kg_m3(DEFAULT_T_AIR_K, DEFAULT_P_ATM_PA)
        h_eff = effective_mblh_m(1000.0, DEFAULT_T_AIR_K)
        scale = -KG_PER_S_TO_T_PER_HR * kappa * area_m2 * h_eff / 3600.0

        stor = res.hourly["storage_flux_tco2_hr"].to_numpy()
        assert math.isclose(stor[0], scale * (c_vals[1] - c_vals[0]), rel_tol=1e-10)
        assert math.isclose(stor[1], scale * (c_vals[2] - c_vals[0]) / 2.0, rel_tol=1e-10)
        assert math.isclose(stor[2], scale * (c_vals[2] - c_vals[1]), rel_tol=1e-10)
        assert np.isnan(stor[3])
        assert np.isnan(stor[4])  # Isolated valid period
        assert np.isnan(stor[5])
        assert math.isclose(stor[6], scale * (c_vals[7] - c_vals[6]), rel_tol=1e-10)
        assert math.isclose(stor[7], scale * (c_vals[7] - c_vals[6]), rel_tol=1e-10)


class TestSummarizeWindow:
    """Verify multi-period rolling tau_win summaries with ErrorBar severity filtering."""

    def test_rolling_window_filtering_and_worst_error_bar(self):
        base = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
        hourly = pl.DataFrame(
            {
                "period_start": [base + timedelta(hours=h) for h in range(6)],
                "lateral_cdrr_tco2_hr": [10.0, 20.0, 999.0, float("nan"), 40.0, 50.0],
                "storage_flux_tco2_hr": [1.0, 2.0, -50.0, float("nan"), 4.0, 5.0],
                "net_cdrr_tco2_hr": [11.0, 22.0, 949.0, float("nan"), 44.0, 55.0],
                "net_cdrr_tco2_km2_hr": [0.11, 0.22, 9.49, float("nan"), 0.44, 0.55],
                "error_bar": pl.Series(
                    [
                        ErrorBar.STABLE,
                        ErrorBar.UNSTABLE_WIND_OR_MBLH,
                        ErrorBar.CO2_SENSOR_DISCREPANCY,
                        ErrorBar.TWO_ASV_EXTRAPOLATED,
                        ErrorBar.STABLE,
                        ErrorBar.STABLE,
                    ],
                    dtype=ERROR_BAR_DTYPE,
                ),
            }
        ).with_columns(pl.col("period_start").cast(pl.Datetime("us", "UTC")))

        # 3-hour rolling window accepting <= UNSTABLE_WIND_OR_MBLH
        summary = summarize_window(hourly, timedelta(hours=3), max_error_bar=ErrorBar.UNSTABLE_WIND_OR_MBLH)
        assert summary.height == 6
        assert summary.schema["worst_error_bar"] == ERROR_BAR_DTYPE

        # Windows:
        # h=0: {0}       -> valid {0}: mean_net = 11.0, n_valid = 1, worst = STABLE
        # h=1: {0,1}     -> valid {0,1}: mean_net = 16.5, n_valid = 2, worst = UNSTABLE
        # h=2: {0,1,2}   -> valid {0,1} (2 excluded): mean_net = 16.5, n_valid = 2, worst = CO2_DISCREPANCY
        # h=3: {1,2,3}   -> valid {1}: mean_net = 22.0, n_valid = 1, worst = TWO_ASV
        # h=4: {2,3,4}   -> valid {4}: mean_net = 44.0, n_valid = 1, worst = TWO_ASV
        # h=5: {3,4,5}   -> valid {4,5}: mean_net = 49.5, n_valid = 2, worst = TWO_ASV
        assert summary["n_periods_valid"].to_list() == [1, 2, 2, 1, 1, 2]
        np.testing.assert_allclose(
            summary["mean_net_cdrr_tco2_hr"].to_numpy(),
            [11.0, 16.5, 16.5, 22.0, 44.0, 49.5],
            atol=1e-12,
        )
        assert summary["worst_error_bar"].to_list() == [
            ErrorBar.STABLE.value,
            ErrorBar.UNSTABLE_WIND_OR_MBLH.value,
            ErrorBar.CO2_SENSOR_DISCREPANCY.value,
            ErrorBar.TWO_ASV_EXTRAPOLATED.value,
            ErrorBar.TWO_ASV_EXTRAPOLATED.value,
            ErrorBar.TWO_ASV_EXTRAPOLATED.value,
        ]

        # Strict STABLE-only filter leaves hour 3 ({1,2,3}) with 0 valid periods -> NaN
        strict = summarize_window(hourly, timedelta(hours=3), max_error_bar=ErrorBar.STABLE)
        assert strict["n_periods_valid"].to_list() == [1, 1, 1, 0, 1, 2]
        assert math.isnan(float(strict["mean_net_cdrr_tco2_hr"][3]))

    def test_invalid_window_duration_raises_value_error(self):
        # base = datetime(2026, 6, 1, 0, 0, tzinfo=timezone.utc)
        empty = pl.DataFrame(
            schema={
                "period_start": pl.Datetime("us", "UTC"),
                "lateral_cdrr_tco2_hr": pl.Float64,
                "storage_flux_tco2_hr": pl.Float64,
                "net_cdrr_tco2_hr": pl.Float64,
                "net_cdrr_tco2_km2_hr": pl.Float64,
                "error_bar": ERROR_BAR_DTYPE,
            }
        )
        with pytest.raises(ValueError, match="window_duration"):
            summarize_window(empty, timedelta(0))
        with pytest.raises(ValueError, match="window_duration"):
            summarize_window(empty, timedelta(hours=-1))


class TestCompareFluxMethods:
    """Verify dual-scope comparison runner across strict post-warmup and full-duration backfill."""

    def test_compare_flux_methods_dual_scopes_and_cumulative_cdr(self):
        base = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
        lats = [p[0] for p in ACAPULCO_EDDY_VERTICES]
        lons = [p[1] for p in ACAPULCO_EDDY_VERTICES]
        xy_m, _, _ = project_latlon_to_local_en(lats, lons)

        u_w, v_w = 8.5, 0.0
        gx = -1.2e-5
        mblh = 950.0
        n_hours = 18

        asv_rows: list[dict[str, object]] = []
        for idx, (lat, lon) in enumerate(ACAPULCO_EDDY_VERTICES):
            c = 419.0 + gx * float(xy_m[idx, 0])
            for m in range(0, n_hours * 60 + 1, 15):
                asv_rows.append(
                    {
                        "asv_id": f"Oshen{idx + 1}",
                        "timestamp": base + timedelta(minutes=m),
                        "latitude": lat,
                        "longitude": lon,
                        "co2_1": c,
                        "co2_2": c,
                        "u_wind": u_w,
                        "v_wind": v_w,
                    }
                )

        asv_df = pl.DataFrame(asv_rows).with_columns(pl.col("timestamp").cast(pl.Datetime("us", "UTC")))
        met_df = pl.DataFrame(
            {
                "timestamp": [base + timedelta(hours=h) for h in range(n_hours)],
                "mblh_m": [mblh] * n_hours,
            }
        ).with_columns(pl.col("timestamp").cast(pl.Datetime("us", "UTC")))

        area_m2 = (
            float(
                compute_acpf(asv_df, met_df, config=ACPFConfig(flux_method=FluxMethod.COLUMN_STORAGE)).hourly[
                    "hull_area_km2"
                ][0]
            )
            * 1e6
        )
        expected_cdrr = (
            KG_PER_S_TO_T_PER_HR
            * co2_mass_per_ppm_kg_m3(DEFAULT_T_AIR_K, DEFAULT_P_ATM_PA)
            * effective_mblh_m(mblh, DEFAULT_T_AIR_K)
            * (-gx * u_w)
            * area_m2
        )
        gt_df = pl.DataFrame(
            {
                "period_start": [base + timedelta(hours=h) for h in range(n_hours)],
                "expected_cdrr_tco2_hr": [expected_cdrr] * n_hours,
            }
        ).with_columns(pl.col("period_start").cast(pl.Datetime("us", "UTC")))

        comp = compare_flux_methods(asv_df, met_df, ground_truth_df=gt_df)
        assert isinstance(comp, MethodComparisonResult)
        assert comp.wtt_strict.hourly.height == n_hours
        assert comp.wtt_backfill.hourly.height == n_hours
        assert comp.column_storage.hourly.height == n_hours

        post_rows = comp.metrics_df.filter(pl.col("scope") == "post_warmup")
        full_rows = comp.metrics_df.filter(pl.col("scope") == "full_duration")
        assert post_rows.height == 3
        assert full_rows.height == 3

        wtt_post = post_rows.filter(pl.col("method") == "wind_travel_time")
        assert int(wtt_post["n_hours"][0]) == int(wtt_post["n_valid_hours"][0])
        assert int(wtt_post["n_hours"][0]) < n_hours
        assert abs(float(wtt_post["rmse_tco2_hr"][0])) < 1e-6
        assert abs(float(wtt_post["total_cdr_error_tco2"][0])) < 1e-5

        wtt_full = full_rows.filter(pl.col("method") == "wind_travel_time_backfill")
        assert int(wtt_full["n_hours"][0]) == n_hours
        assert int(wtt_full["n_valid_hours"][0]) == n_hours
        assert int(wtt_full["n_backfilled_hours"][0]) > 0
        assert abs(float(wtt_full["rmse_tco2_hr"][0])) < 1e-6

    def test_three_asv_single_sensor_pipeline_with_omitted_co2_2(self):
        base = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
        tri_vertices = [ACAPULCO_EDDY_VERTICES[0], ACAPULCO_EDDY_VERTICES[2], ACAPULCO_EDDY_VERTICES[4]]
        lats = [p[0] for p in tri_vertices]
        lons = [p[1] for p in tri_vertices]
        xy_m, _, _ = project_latlon_to_local_en(lats, lons)

        u_w, v_w = 8.5, 0.0
        gx = -1.2e-5
        mblh = 950.0
        n_hours = 18

        asv_rows: list[dict[str, object]] = []
        for idx, (lat, lon) in enumerate(tri_vertices):
            c = 419.0 + gx * float(xy_m[idx, 0])
            for m in range(0, n_hours * 60 + 1, 15):
                asv_rows.append(
                    {
                        "asv_id": f"Oshen{idx + 1}",
                        "timestamp": base + timedelta(minutes=m),
                        "latitude": lat,
                        "longitude": lon,
                        "co2_1": c,
                        "u_wind": u_w,
                        "v_wind": v_w,
                    }
                )

        asv_df = pl.DataFrame(asv_rows).with_columns(pl.col("timestamp").cast(pl.Datetime("us", "UTC")))
        met_df = pl.DataFrame(
            {
                "timestamp": [base + timedelta(hours=h) for h in range(n_hours)],
                "mblh_m": [mblh] * n_hours,
            }
        ).with_columns(pl.col("timestamp").cast(pl.Datetime("us", "UTC")))

        comp = compare_flux_methods(asv_df, met_df)
        assert set(comp.wtt_strict.hourly["error_bar"].to_list()) == {ErrorBar.STABLE.value}
        assert set(comp.column_storage.hourly["error_bar"].to_list()) == {ErrorBar.STABLE.value}
        assert comp.wtt_strict.hourly["max_co2_sensor_diff_ppm"].is_nan().all()
        assert (comp.wtt_strict.hourly["n_asvs_total"] == 3).all()
        assert (comp.wtt_strict.hourly["n_asvs_hull"] == 3).all()
        wtt_net = comp.wtt_strict.hourly["net_cdrr_tco2_hr"].to_numpy()
        valid_wtt = np.isfinite(wtt_net)
        stor_net = comp.column_storage.hourly["net_cdrr_tco2_hr"].to_numpy()
        assert np.any(valid_wtt)
        np.testing.assert_allclose(wtt_net[valid_wtt], stor_net[valid_wtt], rtol=1e-9)


class TestRoverIntegrationAndTotals:
    """Verify full-time rover exclusion, ENU projection, default met, and summarize_acpf_totals."""

    def test_optional_met_series_uses_default_mblh_700m(self):
        base = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
        tri = [ACAPULCO_EDDY_VERTICES[0], ACAPULCO_EDDY_VERTICES[2], ACAPULCO_EDDY_VERTICES[4]]
        rows: list[dict[str, object]] = []
        for idx, (lat, lon) in enumerate(tri):
            for h in range(7):
                rows.append(
                    {
                        "asv_id": f"Oshen{idx + 1}",
                        "timestamp": base + timedelta(hours=h),
                        "latitude": lat,
                        "longitude": lon,
                        "co2_1": 420.0 - 0.1 * idx,
                        "co2_2": None,
                        "u_wind": 7.0,
                        "v_wind": 0.0,
                    }
                )
        asv_df = pl.DataFrame(rows).with_columns(pl.col("timestamp").cast(pl.Datetime("us", "UTC")))
        res = compute_acpf(asv_df)
        assert res.rover_asv_id is None
        assert res.rendezvous.height == 0
        assert res.rendezvous.schema == RENDEZVOUS_SCHEMA
        assert "is_rover" in res.aligned_asvs.columns
        assert not res.aligned_asvs["is_rover"].any()
        np.testing.assert_allclose(res.hourly["mblh_m"].to_numpy(), 700.0, rtol=1e-12)
        np.testing.assert_allclose(res.hourly["t_air_k"].to_numpy(), DEFAULT_T_AIR_K, rtol=1e-12)
        np.testing.assert_allclose(res.hourly["p_atm_pa"].to_numpy(), DEFAULT_P_ATM_PA, rtol=1e-12)

        # compare_flux_methods also accepts met_series=None
        comp = compare_flux_methods(asv_df)
        np.testing.assert_allclose(comp.wtt_strict.hourly["mblh_m"].to_numpy(), 700.0, rtol=1e-12)

    def test_rover_excluded_from_hull_and_appended_with_enu_track(self):
        base = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
        tri = [ACAPULCO_EDDY_VERTICES[0], ACAPULCO_EDDY_VERTICES[2], ACAPULCO_EDDY_VERTICES[4]]
        lats = [p[0] for p in tri]
        lons = [p[1] for p in tri]
        _, origin_lat, origin_lon = project_latlon_to_local_en(lats, lons)
        # Rover visits Oshen1 (close rendezvous) then moves to eddy center (0, 0)
        n_hours = 16
        rows: list[dict[str, object]] = []
        for idx, (lat, lon) in enumerate(tri):
            for h in range(n_hours + 1):
                rows.append(
                    {
                        "asv_id": f"Oshen{idx + 1}",
                        "timestamp": base + timedelta(hours=h),
                        "latitude": lat,
                        "longitude": lon,
                        "co2_1": 420.0 - 0.1 * idx,
                        "co2_2": None,
                        "u_wind": 7.0,
                        "v_wind": 0.0,
                    }
                )
        center_lat, center_lon = local_en_to_latlon(np.zeros((1, 2)), origin_lat, origin_lon)
        for h in range(n_hours + 1):
            r_lat, r_lon = (tri[0][0], tri[0][1]) if h < 4 else (float(center_lat[0]), float(center_lon[0]))
            rows.append(
                {
                    "asv_id": "Oshen4",
                    "timestamp": base + timedelta(hours=h),
                    "latitude": r_lat,
                    "longitude": r_lon,
                    "co2_1": 420.6,
                    "co2_2": None,
                    "u_wind": 7.0,
                    "v_wind": 0.0,
                }
            )
        asv_df = pl.DataFrame(rows).with_columns(pl.col("timestamp").cast(pl.Datetime("us", "UTC")))
        sk_only_df = asv_df.filter(pl.col("asv_id") != "Oshen4")

        res_with_rover = compute_acpf(asv_df, config=ACPFConfig(rover_asv_id="auto"))
        res_sk_only = compute_acpf(sk_only_df, config=ACPFConfig(rover_asv_id="none"))

        assert res_with_rover.rover_asv_id == "Oshen4"
        assert res_with_rover.hourly.equals(res_sk_only.hourly)
        assert res_with_rover.edges.equals(res_sk_only.edges)

        rover_rows = res_with_rover.aligned_asvs.filter(pl.col("is_rover"))
        assert rover_rows.height == n_hours
        assert (rover_rows["asv_id"] == "Oshen4").all()
        assert not rover_rows["on_hull"].any()
        assert res_with_rover.rendezvous.height == 1
        assert res_with_rover.rendezvous["station_keeper_asv_id"][0] == "Oshen1"
        assert math.isclose(float(res_with_rover.rendezvous["mean_co2_diff_ppm"][0]), -0.6, abs_tol=1e-9)

        # Invalid rover configuration raises ValueError
        two_asvs = asv_df.filter(pl.col("asv_id").is_in(["Oshen1", "Oshen2"]))
        with pytest.raises(ValueError, match="at least 3"):
            compute_acpf(two_asvs, config=ACPFConfig(rover_asv_id="last"))

    def test_summarize_acpf_totals_measured_vs_duration_scaled_and_empty(self):
        base = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
        hourly = pl.DataFrame(
            {
                "period_start": [base + timedelta(hours=h) for h in range(4)],
                "net_cdrr_tco2_hr": [float("nan"), 100.0, 200.0, 300.0],
                "net_cdrr_tco2_km2_hr": [float("nan"), 1.0, 2.0, 3.0],
                "hull_area_km2": [100.0, 100.0, 100.0, 100.0],
                "error_bar": pl.Series(
                    [
                        ErrorBar.STABLE,
                        ErrorBar.STABLE,
                        ErrorBar.TWO_ASV_EXTRAPOLATED,
                        ErrorBar.INSUFFICIENT_ASVS,
                    ],
                    dtype=ERROR_BAR_DTYPE,
                ),
            }
        )
        summary = summarize_acpf_totals(
            hourly,
            time_interval=timedelta(hours=1),
            max_error_bar=ErrorBar.TWO_ASV_EXTRAPOLATED,
            n_rendezvous=3,
        )
        assert summary.height == 1
        row = summary.row(0, named=True)
        # Valid hours: h=1 (100) and h=2 (200); h=0 is NaN, h=3 exceeds max_error_bar
        assert row["n_periods_total"] == 4
        assert row["n_periods_valid"] == 2
        assert math.isclose(row["total_duration_hours"], 4.0)
        assert math.isclose(row["valid_duration_hours"], 2.0)
        assert math.isclose(row["coverage_pct"], 50.0)
        assert math.isclose(row["measured_cdr_tco2"], 300.0)
        assert math.isclose(row["measured_cdr_tco2_km2"], 3.0)
        assert math.isclose(row["mean_net_cdrr_tco2_hr"], 150.0)
        assert math.isclose(row["mean_net_cdrr_tco2_km2_hr"], 1.5)
        assert math.isclose(row["duration_scaled_cdr_tco2"], 600.0)
        assert math.isclose(row["duration_scaled_cdr_tco2_km2"], 6.0)
        assert row["n_stable_periods"] == 2
        assert row["n_two_asv_extrapolated_periods"] == 1
        assert row["n_rendezvous"] == 3
        assert math.isclose(row["mean_hull_area_km2"], 100.0)

        empty_summary = summarize_acpf_totals(hourly.clear())
        assert empty_summary.height == 1
        assert empty_summary["n_periods_total"][0] == 0
        assert empty_summary["n_periods_valid"][0] == 0
        assert math.isnan(float(empty_summary["measured_cdr_tco2"][0]))
        assert math.isnan(float(empty_summary["duration_scaled_cdr_tco2"][0]))
