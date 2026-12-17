"""Pytest test suite for the 96-hour Hybrid 2D Plume-in-Grid MBL simulator."""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta
from typing import Literal

import numpy as np
import polars as pl
import pytest

from perimeter_flux.config import ACPFConfig, FluxMethod
from perimeter_flux.pipeline import compare_flux_methods, compute_acpf
from perimeter_flux.simulator import simulate_multiday_eddy_benchmark


class TestMultiDaySimulator:
    """Verify 96-hour hybrid 2D advection-diffusion + Gaussian ship-puff simulator."""

    def test_deterministic_schemas_runtime_and_three_ship_transits(self):
        t0 = time.perf_counter()
        asv1, met1, gt1 = simulate_multiday_eddy_benchmark(n_hours=96, seed=42, ship_track="upwind")
        elapsed = time.perf_counter() - t0
        assert elapsed < 3.0, f"Simulator took too long: {elapsed:.2f}s"

        asv2, met2, gt2 = simulate_multiday_eddy_benchmark(n_hours=96, seed=42, ship_track="upwind")
        assert asv1.equals(asv2)
        assert met1.equals(met2)
        assert gt1.equals(gt2)

        assert met1.height == 96
        assert gt1.height == 96
        assert sorted(asv1["asv_id"].unique().to_list()) == [f"Oshen{i}" for i in range(1, 7)]
        assert (gt1["expected_cdrr_tco2_hr"] > 200.0).all()
        assert (gt1["ship_emission_inside_tco2_hr"] == 0.0).all()

        # Verify 3 distinct diesel-ship CO2 plume spikes relative to ship_track="none"
        # around hours 12, 42, and 72 (cadence <= 32 hr)
        asv_no_ship, _, _ = simulate_multiday_eddy_benchmark(n_hours=96, seed=42, ship_track="none")
        diff_df = asv1.join(
            asv_no_ship.select(["asv_id", "timestamp", pl.col("co2_1").alias("co2_1_clean")]),
            on=["asv_id", "timestamp"],
            how="inner",
        ).with_columns(
            (pl.col("co2_1") - pl.col("co2_1_clean")).alias("ship_delta_ppm"),
            ((pl.col("timestamp") - datetime(2026, 6, 1, 0, 0, tzinfo=UTC)).dt.total_seconds() / 3600.0).alias(
                "hour_float"
            ),
        )
        for ship_hr in (12.0, 42.0, 72.0):
            win = diff_df.filter((pl.col("hour_float") >= ship_hr - 6.0) & (pl.col("hour_float") <= ship_hr + 12.0))
            max_spike = float(win["ship_delta_ppm"].max())  # ty: ignore[invalid-argument-type]
            assert max_spike > 0.3, f"Expected ship plume spike near hour {ship_hr}, got {max_spike:.3f} ppm"

    def test_interior_ship_track_reports_positive_inside_emissions(self):
        _, _, gt_int = simulate_multiday_eddy_benchmark(n_hours=96, seed=42, ship_track="interior")
        assert float(gt_int["ship_emission_inside_tco2_hr"].max()) > 10.0  # ty: ignore[invalid-argument-type]

    @pytest.mark.parametrize("ship_track", ["upwind", "interior"])
    def test_compare_flux_methods_on_96hr_benchmark(self, ship_track: Literal["upwind", "interior"]):
        asv_df, met_df, gt_df = simulate_multiday_eddy_benchmark(
            n_hours=96,
            seed=42,
            ship_track=ship_track,
        )
        comp = compare_flux_methods(
            asv_df,
            met_df,
            ground_truth_df=gt_df,
            config=ACPFConfig(flux_method=FluxMethod.WIND_TRAVEL_TIME),
            backfill_window=timedelta(hours=2),
        )
        assert comp.metrics_df.height == 6

        post = comp.metrics_df.filter(pl.col("scope") == "post_warmup")
        full = comp.metrics_df.filter(pl.col("scope") == "full_duration")
        assert post.height == 3
        assert full.height == 3

        wtt_post = post.filter(pl.col("method") == "wind_travel_time")
        stor_post = post.filter(pl.col("method") == "column_storage")
        assert int(wtt_post["n_valid_hours"][0]) >= 80
        assert np.isfinite(float(wtt_post["rmse_tco2_hr"][0]))
        assert np.isfinite(float(stor_post["rmse_tco2_hr"][0]))

        wtt_full = full.filter(pl.col("method") == "wind_travel_time_backfill")
        assert int(wtt_full["n_valid_hours"][0]) == 96
        assert int(wtt_full["n_backfilled_hours"][0]) > 0

        if ship_track == "upwind":
            # In upwind ship lane with changing weather and fronts, WTT should beat COLUMN_STORAGE on post-warmup RMSE
            assert float(wtt_post["rmse_tco2_hr"][0]) < float(stor_post["rmse_tco2_hr"][0])

        # Also check standalone compute_acpf default matches wtt_strict
        res_default = compute_acpf(asv_df, met_df)
        assert res_default.hourly.equals(comp.wtt_strict.hourly)
