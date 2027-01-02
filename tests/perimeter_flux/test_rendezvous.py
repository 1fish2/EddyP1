"""Pytest test suite for one-pass rover rendezvous detection and bias-drift fitting."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from perimeter_flux.config import ACPFConfig
from perimeter_flux.geodesy import local_en_to_latlon
from perimeter_flux.rendezvous import (
    RENDEZVOUS_SCHEMA,
    SensorBiasDrift,
    apply_rover_bias_drifts,
    detect_rover_rendezvous,
    fit_rover_bias_drifts,
)

_T0 = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)
_ASV_SCHEMA = pl.Schema(
    {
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


def _xy_to_latlon(x_m: float, y_m: float, origin_lat: float = 13.4, origin_lon: float = -101.7) -> tuple[float, float]:
    lats, lons = local_en_to_latlon(np.array([[x_m, y_m]], dtype=np.float64), origin_lat, origin_lon)
    return float(lats[0]), float(lons[0])


class TestDetectRoverRendezvous:
    """Verify raw-timestamp rendezvous detection, interval splitting, and diff sign conventions."""

    def test_returns_empty_with_schema_when_no_rover_or_empty_input(self):
        df = pl.DataFrame(schema=_ASV_SCHEMA)
        out = detect_rover_rendezvous(df, "Oshen3", config=ACPFConfig())
        assert out.height == 0
        assert out.schema == RENDEZVOUS_SCHEMA

        lat, lon = _xy_to_latlon(0.0, 0.0)
        nonempty = pl.DataFrame(
            [
                {
                    "asv_id": "Oshen1",
                    "timestamp": _T0,
                    "latitude": lat,
                    "longitude": lon,
                    "co2_1": 420.0,
                    "co2_2": None,
                    "u_wind": 5.0,
                    "v_wind": 0.0,
                }
            ],
            schema=_ASV_SCHEMA,
        )
        out_none = detect_rover_rendezvous(nonempty, None, config=ACPFConfig())
        assert out_none.height == 0
        assert out_none.schema == RENDEZVOUS_SCHEMA

    def test_async_interpolation_exact_station_keeper_minus_rover_and_idl_wrap(self):
        # Cross the International Date Line (0 N, +/-180 E)
        sk_lat, sk_lon = _xy_to_latlon(0.0, 0.0, origin_lat=0.0, origin_lon=180.0)
        # Rover 5 km west across antimeridian (within 20 km gate)
        rv_lat, rv_lon = _xy_to_latlon(-5_000.0, 0.0, origin_lat=0.0, origin_lon=180.0)

        rows: list[dict[str, object]] = []
        # Station-keeper at 0, 2, 4, 6 hr with dual CO2 sensors averaging 420.5 ppm
        # Wind blowing at +170 deg CCW from East: speed 6.0 m/s
        sk_ang = math.radians(170.0)
        sk_u, sk_v = 6.0 * math.cos(sk_ang), 6.0 * math.sin(sk_ang)
        for h in (0, 2, 4, 6):
            rows.append(
                {
                    "asv_id": "Oshen1",
                    "timestamp": _T0 + timedelta(hours=h),
                    "latitude": sk_lat,
                    "longitude": sk_lon,
                    "co2_1": 420.0,
                    "co2_2": 421.0,
                    "u_wind": sk_u,
                    "v_wind": sk_v,
                }
            )
        # Rover at irregular raw timestamps 1.0, 2.5, 3.5 hr with CO2=421.5 ppm
        # Wind blowing at -170 deg CCW from East: speed 4.0 m/s
        # Heading difference (sk - rover) = 170 - (-170) = 340 -> wrapped to -20 deg
        rv_ang = math.radians(-170.0)
        rv_u, rv_v = 4.0 * math.cos(rv_ang), 4.0 * math.sin(rv_ang)
        for hr in (1.0, 2.5, 3.5):
            rows.append(
                {
                    "asv_id": "Oshen2",
                    "timestamp": _T0 + timedelta(hours=hr),
                    "latitude": rv_lat,
                    "longitude": rv_lon,
                    "co2_1": 421.5,
                    "co2_2": None,
                    "u_wind": rv_u,
                    "v_wind": rv_v,
                }
            )

        df = pl.DataFrame(rows, schema=_ASV_SCHEMA)
        rdv = detect_rover_rendezvous(df, "Oshen2", config=ACPFConfig(rendezvous_max_distance_m=20_000.0))

        assert rdv.schema == RENDEZVOUS_SCHEMA
        assert rdv.height == 1
        row = rdv.row(0, named=True)
        assert row["station_keeper_asv_id"] == "Oshen1"
        assert row["rover_asv_id"] == "Oshen2"
        assert row["start_time"] == _T0 + timedelta(hours=1)
        assert row["end_time"] == _T0 + timedelta(hours=3, minutes=30)
        assert math.isclose(row["duration_hours"], 2.5, abs_tol=1e-9)
        assert row["n_samples"] == 3
        assert math.isclose(row["min_distance_km"], 5.0, abs_tol=0.05)
        assert math.isclose(row["mean_distance_km"], 5.0, abs_tol=0.05)
        # station_keeper (420.5) - rover (421.5) = -1.0 ppm
        assert math.isclose(row["mean_co2_diff_ppm"], -1.0, abs_tol=1e-9)
        assert math.isclose(row["std_co2_diff_ppm"], 0.0, abs_tol=1e-9)
        assert math.isclose(row["mean_u_wind_diff_m_s"], sk_u - rv_u, abs_tol=1e-9)
        assert math.isclose(row["mean_v_wind_diff_m_s"], sk_v - rv_v, abs_tol=1e-9)
        assert math.isclose(row["mean_wind_speed_diff_m_s"], 2.0, abs_tol=1e-9)
        assert math.isclose(row["mean_wind_dir_diff_deg"], -20.0, abs_tol=1e-9)

    def test_splits_intervals_on_distance_excursion_and_time_gap(self):
        sk_lat, sk_lon = _xy_to_latlon(0.0, 0.0)
        near_lat, near_lon = _xy_to_latlon(5_000.0, 0.0)
        far_lat, far_lon = _xy_to_latlon(35_000.0, 0.0)  # > 20 km

        rows: list[dict[str, object]] = []
        for h in range(15):
            rows.append(
                {
                    "asv_id": "Oshen1",
                    "timestamp": _T0 + timedelta(hours=h),
                    "latitude": sk_lat,
                    "longitude": sk_lon,
                    "co2_1": 420.0,
                    "co2_2": None,
                    "u_wind": 5.0,
                    "v_wind": 0.0,
                }
            )
        # Rover schedule:
        # Interval 1: h=0,1 (near)
        # Excursion:  h=2 (far -> breaks interval)
        # Interval 2: h=3,4 (near)
        # Gap > 3hr:  next sample at h=9 (5 hr gap -> breaks interval)
        # Interval 3: h=9 (single sample -> std_co2_diff_ppm is NaN)
        for h, (lat, lon, c) in [
            (0, (near_lat, near_lon, 419.0)),
            (1, (near_lat, near_lon, 419.4)),
            (2, (far_lat, far_lon, 419.0)),
            (3, (near_lat, near_lon, 420.0)),
            (4, (near_lat, near_lon, 420.0)),
            (9, (near_lat, near_lon, 421.0)),
        ]:
            rows.append(
                {
                    "asv_id": "Oshen2",
                    "timestamp": _T0 + timedelta(hours=h),
                    "latitude": lat,
                    "longitude": lon,
                    "co2_1": c,
                    "co2_2": None,
                    "u_wind": 5.0,
                    "v_wind": 0.0,
                }
            )

        df = pl.DataFrame(rows, schema=_ASV_SCHEMA)
        rdv = detect_rover_rendezvous(
            df,
            "Oshen2",
            config=ACPFConfig(max_interp_gap=timedelta(hours=3), rendezvous_max_distance_m=20_000.0),
        )
        assert rdv.height == 3
        assert rdv["n_samples"].to_list() == [2, 2, 1]
        assert rdv["duration_hours"].to_list() == pytest.approx([1.0, 1.0, 0.0], abs=1e-9)
        assert rdv["mean_co2_diff_ppm"].to_list() == pytest.approx([0.8, 0.0, -1.0], abs=1e-9)
        # Sample std (ddof=1) of [1.0, 0.6] is sqrt(0.08)
        assert math.isclose(float(rdv["std_co2_diff_ppm"][0]), math.sqrt(0.08), abs_tol=1e-9)
        assert math.isnan(float(rdv["std_co2_diff_ppm"][2]))

    def test_simultaneous_three_way_rendezvous_emits_row_per_station_keeper(self):
        lat1, lon1 = _xy_to_latlon(0.0, 0.0)
        lat2, lon2 = _xy_to_latlon(10_000.0, 0.0)
        latr, lonr = _xy_to_latlon(5_000.0, 0.0)

        rows: list[dict[str, object]] = []
        for h in (0, 1):
            ts = _T0 + timedelta(hours=h)
            for aid, lat, lon, c in (
                ("Oshen1", lat1, lon1, 420.0),
                ("Oshen2", lat2, lon2, 421.0),
                ("Oshen3", latr, lonr, 420.2),
            ):
                rows.append(
                    {
                        "asv_id": aid,
                        "timestamp": ts,
                        "latitude": lat,
                        "longitude": lon,
                        "co2_1": c,
                        "co2_2": None,
                        "u_wind": 5.0,
                        "v_wind": 0.0,
                    }
                )
        rdv = detect_rover_rendezvous(pl.DataFrame(rows, schema=_ASV_SCHEMA), "Oshen3", config=ACPFConfig())
        assert rdv.height == 2
        assert rdv["station_keeper_asv_id"].to_list() == ["Oshen1", "Oshen2"]
        assert rdv["mean_co2_diff_ppm"].to_list() == pytest.approx([-0.2, 0.8], abs=1e-9)


class TestFitAndApplyRoverBiasDrifts:
    """Verify relative bias & drift fitting from rendezvous intervals."""

    @pytest.mark.parametrize(
        ("sk_ids", "rover_id", "true_drifts"),
        [
            (
                ["Oshen1", "Oshen2"],
                "Oshen3",
                {
                    "Oshen1": SensorBiasDrift(0.25, 0.024),
                    "Oshen2": SensorBiasDrift(-0.15, -0.006),
                    "Oshen3": SensorBiasDrift(-0.05, 0.018),
                },
            ),
            (
                ["Oshen1", "Oshen2", "Oshen3"],
                "Oshen4",
                {
                    "Oshen1": SensorBiasDrift(0.25, 0.024),
                    "Oshen2": SensorBiasDrift(-0.15, -0.006),
                    "Oshen3": SensorBiasDrift(-0.05, 0.018),
                    "Oshen4": SensorBiasDrift(0.10, -0.012),
                },
            ),
        ],
        ids=["3asv", "4asv"],
    )
    def test_exact_recovery_of_relative_biases_and_drifts(self, sk_ids, rover_id, true_drifts):
        rows: list[dict[str, object]] = []
        visit_days = [0.5, 4.5, 8.5]
        for idx, sk_id in enumerate(sk_ids):
            for v_day in visit_days:
                t_day = v_day + 0.5 * idx
                ts = _T0 + timedelta(days=t_day)
                d_sk = true_drifts[sk_id]
                d_rv = true_drifts[rover_id]
                diff = (d_sk.static_bias_ppm - d_rv.static_bias_ppm) + (
                    d_sk.linear_drift_ppm_day - d_rv.linear_drift_ppm_day
                ) * t_day
                rows.append(
                    {
                        "station_keeper_asv_id": sk_id,
                        "rover_asv_id": rover_id,
                        "start_time": ts,
                        "end_time": ts,
                        "duration_hours": 0.0,
                        "n_samples": 1,
                        "min_distance_km": 1.0,
                        "mean_distance_km": 1.0,
                        "mean_co2_diff_ppm": diff,
                        "std_co2_diff_ppm": float("nan"),
                        "mean_u_wind_diff_m_s": 0.0,
                        "mean_v_wind_diff_m_s": 0.0,
                        "mean_wind_speed_diff_m_s": 0.0,
                        "mean_wind_dir_diff_deg": 0.0,
                    }
                )
        rdv_df = pl.DataFrame(rows, schema=RENDEZVOUS_SCHEMA)
        est = fit_rover_bias_drifts(rdv_df, sk_ids, rover_id, _T0)

        all_ids = [*sk_ids, rover_id]
        mean_b0 = sum(true_drifts[a].static_bias_ppm for a in all_ids) / len(all_ids)
        mean_bd = sum(true_drifts[a].linear_drift_ppm_day for a in all_ids) / len(all_ids)
        for aid in all_ids:
            assert math.isclose(est[aid].static_bias_ppm, true_drifts[aid].static_bias_ppm - mean_b0, abs_tol=1e-9)
            assert math.isclose(
                est[aid].linear_drift_ppm_day, true_drifts[aid].linear_drift_ppm_day - mean_bd, abs_tol=1e-9
            )

        # Applying drifts preserves only the common-mode fleet mean offset & drift
        asv_rows = [
            {
                "asv_id": aid,
                "timestamp": _T0 + timedelta(days=5.0),
                "latitude": 13.4,
                "longitude": -101.7,
                "co2_1": 420.0 + true_drifts[aid].static_bias_ppm + true_drifts[aid].linear_drift_ppm_day * 5.0,
                "co2_2": 420.0 + true_drifts[aid].static_bias_ppm + true_drifts[aid].linear_drift_ppm_day * 5.0,
                "u_wind": 5.0,
                "v_wind": 0.0,
            }
            for aid in all_ids
        ]
        corrected = apply_rover_bias_drifts(pl.DataFrame(asv_rows, schema=_ASV_SCHEMA), est, _T0)
        expected = 420.0 + mean_b0 + mean_bd * 5.0
        np.testing.assert_allclose(corrected["co2_1"].to_numpy(), expected, atol=1e-9)
        np.testing.assert_allclose(corrected["co2_2"].to_numpy(), expected, atol=1e-9)

    def test_raises_on_empty_or_unvisited_station_keeper(self):
        empty = pl.DataFrame(schema=RENDEZVOUS_SCHEMA)
        with pytest.raises(ValueError, match="no finite CO2 difference rows"):
            fit_rover_bias_drifts(empty, ["Oshen1", "Oshen2"], "Oshen3", _T0)

        only_oshen1 = pl.DataFrame(
            [
                {
                    "station_keeper_asv_id": "Oshen1",
                    "rover_asv_id": "Oshen3",
                    "start_time": _T0,
                    "end_time": _T0 + timedelta(hours=1),
                    "duration_hours": 1.0,
                    "n_samples": 2,
                    "min_distance_km": 1.0,
                    "mean_distance_km": 1.0,
                    "mean_co2_diff_ppm": 0.2,
                    "std_co2_diff_ppm": 0.0,
                    "mean_u_wind_diff_m_s": 0.0,
                    "mean_v_wind_diff_m_s": 0.0,
                    "mean_wind_speed_diff_m_s": 0.0,
                    "mean_wind_dir_diff_deg": 0.0,
                }
            ],
            schema=RENDEZVOUS_SCHEMA,
        )
        with pytest.raises(ValueError, match="Oshen2"):
            fit_rover_bias_drifts(only_oshen1, ["Oshen1", "Oshen2"], "Oshen3", _T0)
