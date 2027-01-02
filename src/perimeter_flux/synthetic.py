"""Synthetic multi-ASV telemetry scenario generators for ACPF testing and exploration.

Generates realistic synchronous and asynchronous telemetry for `"Oshen1"`..`"Oshen6"`
around an Acapulco-scale (~200 km) ocean eddy (or any custom vertex set such as
``IDL_EQUATOR_EDDY_VERTICES``), returning ``(asv_telemetry_df, met_df, metadata)``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
lazy import shutil

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.spatial import ConvexHull

from perimeter_flux.config import (
    DEFAULT_DIAMOND_OFFSET_RATIO,
    DEFAULT_P_ATM_PA,
    DEFAULT_T_AIR_K,
    KG_PER_S_TO_T_PER_HR,
    ACPFConfig,
    ErrorBar,
    FluxMethod,
)
from perimeter_flux.flux import co2_mass_per_ppm_kg_m3, effective_mblh_m
from perimeter_flux.geodesy import (
    local_en_to_latlon,
    project_latlon_to_local_en,
)
from perimeter_flux.rendezvous import (
    SensorBiasDrift,
    apply_rover_bias_drifts,
    detect_rover_rendezvous,
    fit_rover_bias_drifts,
)
from perimeter_flux.sample_data import ACAPULCO_EDDY_VERTICES
from perimeter_flux.simulator import simulate_multiday_eddy_benchmark
lazy from perimeter_flux.pipeline import compare_flux_methods, compute_acpf

SCENARIO_NAMES: tuple[str, ...] = (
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
    "rover_rendezvous",
)

_DEFAULT_START = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)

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
"""Schema for synthetic raw asynchronous ASV telemetry.

Fields:
    asv_id (String): Platform identifier [identifier].
    timestamp (Datetime[us, UTC]): Observation UTC timestamp.
    latitude (Float64): Geodetic latitude (North positive) [deg].
    longitude (Float64): Geodetic longitude (East positive) [deg].
    co2_1 (Float64): Sensor 1 dry-air CO2 mole fraction [ppm].
    co2_2 (Float64): Optional sensor 2 dry-air CO2 mole fraction [ppm].
    u_wind (Float64): Eastward horizontal wind component (flow toward East) [m s^-1].
    v_wind (Float64): Northward horizontal wind component (flow toward North) [m s^-1].
"""

_MET_SCHEMA = pl.Schema(
    {
        "timestamp": pl.Datetime("us", "UTC"),
        "mblh_m": pl.Float64,
        "t_air_k": pl.Float64,
        "p_atm_pa": pl.Float64,
    }
)
"""Schema for synthetic meteorological time series.

Fields:
    timestamp (Datetime[us, UTC]): Observation UTC timestamp.
    mblh_m (Float64): Marine Boundary Layer Height [m].
    t_air_k (Float64): Near-surface air temperature [K].
    p_atm_pa (Float64): Surface barometric pressure [Pa].
"""


@dataclass(frozen=True, slots=True)
class ScenarioMetadata:
    """Ground-truth and expected QA characteristics for a synthetic ACPF scenario."""

    name: str
    """Scenario identifier name."""
    description: str
    """Short summary of the synthetic scenario physics and artifacts."""
    expected_cdrr_tco2_hr: float | None
    """Expected constant true ocean CDRR [tCO2 hr^-1], or ``None`` if time-varying."""
    expected_error_bars: tuple[ErrorBar, ...]
    """Expected ``ErrorBar`` classifications occurring in the scenario."""
    start_time: datetime
    """Scenario start UTC timestamp."""
    n_hours: int
    """Total scenario duration [hr]."""
    seed: int
    """Random number generator seed used to synthesize the scenario."""
    ground_truth_hourly: pl.DataFrame | None = field(default=None, compare=False)
    """Optional hourly ground-truth DataFrame aligned on ``period_start``."""


def _prepare_frame(
    vertices: Sequence[tuple[float, float]],
) -> tuple[NDArray[np.float64], float, float]:
    """Compute base local EN meters and sea-level origin (lat_deg, lon_deg) for an eddy vertex ring."""
    lats = np.array([v[0] for v in vertices], dtype=np.float64)
    lons = np.array([v[1] for v in vertices], dtype=np.float64)
    return project_latlon_to_local_en(lats, lons)


def _analytical_linear_cdrr(
    xy_m: NDArray[np.float64],
    u_wind: float,
    v_wind: float,
    gx: float,
    gy: float,
    mblh_m: float,
    t_air_k: float = DEFAULT_T_AIR_K,
    p_atm_pa: float = DEFAULT_P_ATM_PA,
) -> float:
    area_m2 = float(ConvexHull(xy_m).volume)
    kappa = co2_mass_per_ppm_kg_m3(t_air_k, p_atm_pa)
    h_eff = effective_mblh_m(mblh_m, t_air_k)
    return KG_PER_S_TO_T_PER_HR * kappa * h_eff * (-(gx * u_wind + gy * v_wind)) * area_m2


def _regular_times_sec(n_hours: int, step_minutes: float = 15.0) -> NDArray[np.float64]:
    n_steps = round(n_hours * 60.0 / step_minutes)
    return np.linspace(0.0, n_hours * 3600.0, n_steps + 1, dtype=np.float64)


def _async_times_sec(
    n_hours: int,
    rng: np.random.Generator,
    min_step_min: float = 5.0,
    max_step_min: float = 12.0,
) -> NDArray[np.float64]:
    """Generate strictly increasing irregular timestamps spanning [0, n_hours * 3600]."""
    end_sec = n_hours * 3600.0
    times = [0.0]
    curr = 0.0
    while True:
        step = float(rng.uniform(min_step_min * 60.0, max_step_min * 60.0))
        nxt = curr + step
        if nxt >= end_sec - 60.0:
            break
        times.append(nxt)
        curr = nxt
    times.append(end_sec)
    return np.array(times, dtype=np.float64)


def _hourly_met(
    start_time: datetime,
    mblh_values: Sequence[float],
    t_air_k: float = DEFAULT_T_AIR_K,
    p_atm_pa: float = DEFAULT_P_ATM_PA,
) -> pl.DataFrame:
    n = len(mblh_values)
    return pl.DataFrame(
        {
            "timestamp": [start_time + timedelta(hours=h) for h in range(n)],
            "mblh_m": [float(v) for v in mblh_values],
            "t_air_k": [t_air_k] * n,
            "p_atm_pa": [p_atm_pa] * n,
        },
        schema=_MET_SCHEMA,
    )


def _build_asv_df(rows: list[dict[str, object]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=_ASV_SCHEMA).sort(["timestamp", "asv_id"])


def _scenario_steady_drawdown(
    start_time: datetime,
    seed: int,
    vertices: Sequence[tuple[float, float]],
) -> tuple[pl.DataFrame, pl.DataFrame, ScenarioMetadata]:
    n_hours = 24
    xy_m, _, _ = _prepare_frame(vertices)
    u_wind, v_wind = 6.5, -2.0
    gx, gy = -1.2e-5, 0.3e-5
    mblh = 950.0
    expected_cdrr = _analytical_linear_cdrr(xy_m, u_wind, v_wind, gx, gy, mblh)

    times_sec = _regular_times_sec(n_hours, step_minutes=15.0)
    rows: list[dict[str, object]] = []
    for idx, (lat, lon) in enumerate(vertices):
        c = 418.0 + gx * float(xy_m[idx, 0]) + gy * float(xy_m[idx, 1])
        asv_id = f"Oshen{idx + 1}"
        for t_s in times_sec:
            rows.append(
                {
                    "asv_id": asv_id,
                    "timestamp": start_time + timedelta(seconds=float(t_s)),
                    "latitude": float(lat),
                    "longitude": float(lon),
                    "co2_1": c,
                    "co2_2": c,
                    "u_wind": u_wind,
                    "v_wind": v_wind,
                }
            )

    met_df = _hourly_met(start_time, [mblh] * n_hours)
    meta = ScenarioMetadata(
        name="steady_drawdown",
        description="Steady uniform wind, constant MBLH, and linear spatial CO2 drawdown gradient.",
        expected_cdrr_tco2_hr=expected_cdrr,
        expected_error_bars=(ErrorBar.STABLE,),
        start_time=start_time,
        n_hours=n_hours,
        seed=seed,
    )
    return _build_asv_df(rows), met_df, meta


def _scenario_three_asv_single_sensor(
    start_time: datetime,
    seed: int,
    vertices: Sequence[tuple[float, float]],
) -> tuple[pl.DataFrame, pl.DataFrame, ScenarioMetadata]:
    """Phase 1 3-ASV triangle with a single CO2 sensor per ASV and a temporary 1-ASV outage."""
    n_hours = 24
    n_v = len(vertices)
    tri_vertices = (vertices[0], vertices[n_v // 3], vertices[(2 * n_v) // 3])
    xy_m, _, _ = _prepare_frame(tri_vertices)

    # Align wind with the Oshen1 -> Oshen3 chord so the 2-ASV outage period stays wind-aligned
    dx = float(xy_m[2, 0] - xy_m[0, 0])
    dy = float(xy_m[2, 1] - xy_m[0, 1])
    d13 = math.hypot(dx, dy)
    tx, ty = dx / d13, dy / d13

    speed = 7.0
    u_wind, v_wind = speed * tx, speed * ty
    gx, gy = -1.2e-5 * tx, -1.2e-5 * ty
    mblh = 950.0
    expected_cdrr = _analytical_linear_cdrr(xy_m, u_wind, v_wind, gx, gy, mblh)

    times_sec = _regular_times_sec(n_hours, step_minutes=15.0)
    rows: list[dict[str, object]] = []
    for idx, (lat, lon) in enumerate(tri_vertices):
        c = 418.0 + gx * float(xy_m[idx, 0]) + gy * float(xy_m[idx, 1])
        asv_id = f"Oshen{idx + 1}"
        for t_s in times_sec:
            hr = float(t_s) / 3600.0
            # Brief Oshen2 telemetry outage (5 hr gap > 3 hr max_interp_gap) drops 3 -> 2 -> 3 ASVs
            if asv_id == "Oshen2" and 11.0 <= hr <= 15.5:
                continue
            rows.append(
                {
                    "asv_id": asv_id,
                    "timestamp": start_time + timedelta(seconds=float(t_s)),
                    "latitude": float(lat),
                    "longitude": float(lon),
                    "co2_1": c,
                    "co2_2": None,
                    "u_wind": u_wind,
                    "v_wind": v_wind,
                }
            )

    met_df = _hourly_met(start_time, [mblh] * n_hours)
    meta = ScenarioMetadata(
        name="three_asv_single_sensor",
        description=(
            "Phase 1 3-ASV triangle (Oshen1-Oshen3) with 1 CO2 sensor per ASV (co2_2 null) "
            "and a temporary Oshen2 outage demonstrating 3->2->3 ASV diamond fallback."
        ),
        expected_cdrr_tco2_hr=expected_cdrr,
        expected_error_bars=(ErrorBar.STABLE, ErrorBar.TWO_ASV_EXTRAPOLATED),
        start_time=start_time,
        n_hours=n_hours,
        seed=seed,
    )
    return _build_asv_df(rows), met_df, meta


def _scenario_two_asv_diamond(
    start_time: datetime,
    seed: int,
    vertices: Sequence[tuple[float, float]],
) -> tuple[pl.DataFrame, pl.DataFrame, ScenarioMetadata]:
    """Two-ASV upwind/downwind deployment extrapolated via a symmetric 4-vertex diamond."""
    n_hours = 24
    idx_a = 1 if len(vertices) >= 5 else 0
    idx_b = (idx_a + len(vertices) // 2) % len(vertices)
    pair_vertices = (vertices[idx_a], vertices[idx_b])
    xy_m, _, _ = _prepare_frame(pair_vertices)

    dx = float(xy_m[1, 0] - xy_m[0, 0])
    dy = float(xy_m[1, 1] - xy_m[0, 1])
    d12 = math.hypot(dx, dy)
    tx, ty = dx / d12, dy / d12

    speed = 7.0
    u_wind, v_wind = speed * tx, speed * ty
    g_chord = -1.2e-5  # Linear CO2 drawdown along wind-aligned Oshen1 -> Oshen2 chord
    gx, gy = g_chord * tx, g_chord * ty
    mblh = 950.0

    diamond_area_m2 = DEFAULT_DIAMOND_OFFSET_RATIO * d12 * d12
    kappa = co2_mass_per_ppm_kg_m3(DEFAULT_T_AIR_K, DEFAULT_P_ATM_PA)
    h_eff = effective_mblh_m(mblh, DEFAULT_T_AIR_K)
    expected_cdrr = KG_PER_S_TO_T_PER_HR * kappa * h_eff * (-g_chord * speed) * diamond_area_m2

    times_sec = _regular_times_sec(n_hours, step_minutes=15.0)
    rows: list[dict[str, object]] = []
    for idx, (lat, lon) in enumerate(pair_vertices):
        c = 418.0 + gx * float(xy_m[idx, 0]) + gy * float(xy_m[idx, 1])
        asv_id = f"Oshen{idx + 1}"
        for t_s in times_sec:
            rows.append(
                {
                    "asv_id": asv_id,
                    "timestamp": start_time + timedelta(seconds=float(t_s)),
                    "latitude": float(lat),
                    "longitude": float(lon),
                    "co2_1": c,
                    "co2_2": c,
                    "u_wind": u_wind,
                    "v_wind": v_wind,
                }
            )

    met_df = _hourly_met(start_time, [mblh] * n_hours)
    meta = ScenarioMetadata(
        name="two_asv_diamond",
        description=(
            "2-ASV upwind/downwind deployment (Oshen1 & Oshen2) with chord-aligned wind and "
            "extrapolated diamond pseudo-ASVs (*Oshen1-Oshen2, *Oshen2-Oshen1)."
        ),
        expected_cdrr_tco2_hr=expected_cdrr,
        expected_error_bars=(ErrorBar.TWO_ASV_EXTRAPOLATED,),
        start_time=start_time,
        n_hours=n_hours,
        seed=seed,
    )
    return _build_asv_df(rows), met_df, meta


def _scenario_async_sailboat_motion(
    start_time: datetime,
    seed: int,
    vertices: Sequence[tuple[float, float]],
) -> tuple[pl.DataFrame, pl.DataFrame, ScenarioMetadata]:
    n_hours = 24
    rng = np.random.default_rng(seed)
    xy_base, origin_lat_deg, origin_lon_deg = _prepare_frame(vertices)
    u_mean, v_mean = 6.5, -2.0
    speed_mean = math.hypot(u_mean, v_mean)
    # Unit vector perpendicular to mean wind for cross-wind yaw/bobbing noise
    perp_u, perp_v = -v_mean / speed_mean, u_mean / speed_mean

    gx, gy = -1.2e-5, 0.3e-5
    mblh = 950.0
    expected_cdrr = _analytical_linear_cdrr(xy_base, u_mean, v_mean, gx, gy, mblh)

    # Anticyclonic (clockwise) orbital swirl at ~0.5 m/s around eddy radius (~110 km)
    mean_radius_m = float(np.mean(np.linalg.norm(xy_base, axis=1)))
    omega_rad_s = -0.5 / mean_radius_m

    rows: list[dict[str, object]] = []
    for idx in range(len(vertices)):
        asv_id = f"Oshen{idx + 1}"
        t_sec = _async_times_sec(n_hours, rng, min_step_min=5.0, max_step_min=12.0)
        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        bob_period_sec = float(rng.uniform(14.0 * 60.0, 22.0 * 60.0))

        # Rotate base vertex slowly around eddy center
        angles = omega_rad_s * t_sec
        cos_a = np.cos(angles)
        sin_a = np.sin(angles)
        x_t = xy_base[idx, 0] * cos_a - xy_base[idx, 1] * sin_a
        y_t = xy_base[idx, 0] * sin_a + xy_base[idx, 1] * cos_a
        lats_t, lons_t = local_en_to_latlon(np.column_stack((x_t, y_t)), origin_lat_deg, origin_lon_deg)

        bob = 2.8 * np.sin(2.0 * math.pi * t_sec / bob_period_sec + phase)
        u_t = u_mean + bob * perp_u
        v_t = v_mean + bob * perp_v
        c_true = 418.0 + gx * x_t + gy * y_t
        c1_t = c_true + rng.normal(0.0, 0.05, size=t_sec.size)
        c2_t = c_true + rng.normal(0.0, 0.05, size=t_sec.size)

        for k in range(t_sec.size):
            rows.append(
                {
                    "asv_id": asv_id,
                    "timestamp": start_time + timedelta(seconds=float(t_sec[k])),
                    "latitude": float(lats_t[k]),
                    "longitude": float(lons_t[k]),
                    "co2_1": float(c1_t[k]),
                    "co2_2": float(c2_t[k]),
                    "u_wind": float(u_t[k]),
                    "v_wind": float(v_t[k]),
                }
            )

    met_df = _hourly_met(start_time, [mblh] * n_hours)
    meta = ScenarioMetadata(
        name="async_sailboat_motion",
        description="Irregular 5-12 min async timestamps, sailboat turning/bobbing wind noise, and ~0.5 m/s orbital drift.",
        expected_cdrr_tco2_hr=expected_cdrr,
        expected_error_bars=(ErrorBar.STABLE,),
        start_time=start_time,
        n_hours=n_hours,
        seed=seed,
    )
    return _build_asv_df(rows), met_df, meta


def _scenario_synoptic_front_storage(
    start_time: datetime,
    seed: int,
    vertices: Sequence[tuple[float, float]],
) -> tuple[pl.DataFrame, pl.DataFrame, ScenarioMetadata]:
    n_hours = 24
    xy_m, _, _ = _prepare_frame(vertices)
    u_wind, v_wind = 8.0, 0.0
    mblh = 1000.0
    t_center_sec = 12.0 * 3600.0
    front_width_m = 200_000.0  # Synoptic-scale +2.0 ppm front sweeping across the eddy

    times_sec = _regular_times_sec(n_hours, step_minutes=15.0)
    rows: list[dict[str, object]] = []
    for idx, (lat, lon) in enumerate(vertices):
        x_i = float(xy_m[idx, 0])
        asv_id = f"Oshen{idx + 1}"
        for t_s in times_sec:
            # Passive advection solution c(x, t) = f(u * (t - t_center) - x) -> dc/dt + u dc/dx = 0
            arg = (u_wind * (float(t_s) - t_center_sec) - x_i) / front_width_m
            c = 418.0 + 1.0 * (1.0 + math.tanh(arg))
            rows.append(
                {
                    "asv_id": asv_id,
                    "timestamp": start_time + timedelta(seconds=float(t_s)),
                    "latitude": float(lat),
                    "longitude": float(lon),
                    "co2_1": c,
                    "co2_2": c,
                    "u_wind": u_wind,
                    "v_wind": v_wind,
                }
            )

    met_df = _hourly_met(start_time, [mblh] * n_hours)
    meta = ScenarioMetadata(
        name="synoptic_front_storage",
        description="Zero ocean uptake with a +2.0 ppm synoptic CO2 front advecting eastward across the eddy.",
        expected_cdrr_tco2_hr=0.0,
        expected_error_bars=(ErrorBar.STABLE,),
        start_time=start_time,
        n_hours=n_hours,
        seed=seed,
    )
    return _build_asv_df(rows), met_df, meta


def _scenario_sharp_front_7asv(
    start_time: datetime,
    seed: int,
    vertices: Sequence[tuple[float, float]],
) -> tuple[pl.DataFrame, pl.DataFrame, ScenarioMetadata]:
    """Sharp +2.0 ppm synoptic front (100 km width) with a 7th interior ASV at the eddy center."""
    n_hours = 20
    xy_hull, origin_lat_deg, origin_lon_deg = _prepare_frame(vertices)
    u_wind, v_wind = 8.0, 0.0
    mblh = 1000.0
    t_center_sec = 10.0 * 3600.0
    front_width_m = 100_000.0  # Sharp 100 km front where interior sampling helps box-mean CO2

    # 7th interior ASV placed at local EN origin (0, 0) -> sea-level WGS 84 centroid
    center_lat_arr, center_lon_arr = local_en_to_latlon(
        np.zeros((1, 2), dtype=np.float64), origin_lat_deg, origin_lon_deg
    )
    all_vertices = [*vertices, (float(center_lat_arr[0]), float(center_lon_arr[0]))]
    all_x_m = [*xy_hull[:, 0].tolist(), 0.0]

    times_sec = _regular_times_sec(n_hours, step_minutes=15.0)
    rows: list[dict[str, object]] = []
    for idx, ((lat, lon), x_i) in enumerate(zip(all_vertices, all_x_m, strict=True)):
        asv_id = f"Oshen{idx + 1}"
        for t_s in times_sec:
            arg = (u_wind * (float(t_s) - t_center_sec) - x_i) / front_width_m
            c = 418.0 + 1.0 * (1.0 + math.tanh(arg))
            rows.append(
                {
                    "asv_id": asv_id,
                    "timestamp": start_time + timedelta(seconds=float(t_s)),
                    "latitude": float(lat),
                    "longitude": float(lon),
                    "co2_1": c,
                    "co2_2": c,
                    "u_wind": u_wind,
                    "v_wind": v_wind,
                }
            )

    met_df = _hourly_met(start_time, [mblh] * n_hours)
    meta = ScenarioMetadata(
        name="sharp_front_7asv",
        description=(
            "Sharp +2.0 ppm synoptic front (100 km width, zero ocean uptake) with a 7th interior "
            "ASV (Oshen7) at the eddy center to improve box-mean CO2 storage cancellation."
        ),
        expected_cdrr_tco2_hr=0.0,
        expected_error_bars=(ErrorBar.STABLE,),
        start_time=start_time,
        n_hours=n_hours,
        seed=seed,
    )
    return _build_asv_df(rows), met_df, meta


def _scenario_unstable_wind_and_mblh(
    start_time: datetime,
    seed: int,
    vertices: Sequence[tuple[float, float]],
) -> tuple[pl.DataFrame, pl.DataFrame, ScenarioMetadata]:
    n_hours = 16
    xy_m, _, _ = _prepare_frame(vertices)
    gx, gy = -1.0e-5, 0.2e-5

    # Sudden +60 deg wind shift at hour 5; rapid MBLH ramp 900 -> 1350 m at hour 10
    times_sec = _regular_times_sec(n_hours, step_minutes=15.0)
    rows: list[dict[str, object]] = []
    for idx, (lat, lon) in enumerate(vertices):
        c = 419.0 + gx * float(xy_m[idx, 0]) + gy * float(xy_m[idx, 1])
        asv_id = f"Oshen{idx + 1}"
        for t_s in times_sec:
            hr = float(t_s) / 3600.0
            heading_deg = 0.0 if hr < 5.0 else 60.0
            speed = 6.0
            u_w = speed * math.cos(math.radians(heading_deg))
            v_w = speed * math.sin(math.radians(heading_deg))
            rows.append(
                {
                    "asv_id": asv_id,
                    "timestamp": start_time + timedelta(seconds=float(t_s)),
                    "latitude": float(lat),
                    "longitude": float(lon),
                    "co2_1": c,
                    "co2_2": c,
                    "u_wind": u_w,
                    "v_wind": v_w,
                }
            )

    mblh_seq = [900.0 if h < 10 else 1350.0 for h in range(n_hours)]
    met_df = _hourly_met(start_time, mblh_seq)
    meta = ScenarioMetadata(
        name="unstable_wind_and_mblh",
        description="Sudden +60 deg wind direction shift at hour 5 and +50% morning MBLH ramp at hour 10.",
        expected_cdrr_tco2_hr=None,
        expected_error_bars=(ErrorBar.STABLE, ErrorBar.UNSTABLE_WIND_OR_MBLH),
        start_time=start_time,
        n_hours=n_hours,
        seed=seed,
    )
    return _build_asv_df(rows), met_df, meta


def _scenario_dual_co2_sensor_fault(
    start_time: datetime,
    seed: int,
    vertices: Sequence[tuple[float, float]],
) -> tuple[pl.DataFrame, pl.DataFrame, ScenarioMetadata]:
    n_hours = 16
    xy_m, _, _ = _prepare_frame(vertices)
    u_wind, v_wind = 6.5, -1.5
    gx, gy = -1.1e-5, 0.2e-5
    mblh = 950.0

    times_sec = _regular_times_sec(n_hours, step_minutes=15.0)
    rows: list[dict[str, object]] = []
    for idx, (lat, lon) in enumerate(vertices):
        c_base = 418.5 + gx * float(xy_m[idx, 0]) + gy * float(xy_m[idx, 1])
        asv_id = f"Oshen{idx + 1}"
        for t_s in times_sec:
            hr = float(t_s) / 3600.0
            c1 = c_base
            c2: float | None = c_base + 0.08
            if asv_id == "Oshen3":
                if 4.0 <= hr < 7.0:
                    # Gradual drift approaching warning threshold (+0.5 to +1.7 ppm)
                    c2 = c_base + 0.5 + 0.4 * (hr - 4.0)
                elif 7.0 <= hr < 10.5:
                    # +6.0 ppm sensor spike (> 2.0 ppm threshold)
                    c2 = c_base + 6.0
                elif 10.5 <= hr <= 14.0:
                    # 3.5-hour null dropout (> 3 hr max_interp_gap) -> single-sensor fallback
                    c2 = None
            rows.append(
                {
                    "asv_id": asv_id,
                    "timestamp": start_time + timedelta(seconds=float(t_s)),
                    "latitude": float(lat),
                    "longitude": float(lon),
                    "co2_1": c1,
                    "co2_2": c2,
                    "u_wind": u_wind,
                    "v_wind": v_wind,
                }
            )

    met_df = _hourly_met(start_time, [mblh] * n_hours)
    meta = ScenarioMetadata(
        name="dual_co2_sensor_fault",
        description="Oshen3 co2_2 drifts, spikes by +6 ppm, and drops to null while preserving 6-ASV hull.",
        expected_cdrr_tco2_hr=None,
        expected_error_bars=(ErrorBar.STABLE, ErrorBar.CO2_SENSOR_DISCREPANCY),
        start_time=start_time,
        n_hours=n_hours,
        seed=seed,
    )
    return _build_asv_df(rows), met_df, meta


def _scenario_degraded_geometry_and_outages(
    start_time: datetime,
    seed: int,
    vertices: Sequence[tuple[float, float]],
) -> tuple[pl.DataFrame, pl.DataFrame, ScenarioMetadata]:
    n_hours = 20
    xy_base, origin_lat_deg, origin_lon_deg = _prepare_frame(vertices)
    u_wind, v_wind = 6.0, -1.0
    gx, gy = -1.2e-5, 0.2e-5
    mblh = 950.0

    # Compute interior coordinates for Oshen5 (idx 4) near eddy centroid (15% of radial offset)
    xy_interior = (0.15 * xy_base[4]).reshape(1, 2)
    lat_int_arr, lon_int_arr = local_en_to_latlon(xy_interior, origin_lat_deg, origin_lon_deg)
    lat_int, lon_int = float(lat_int_arr[0]), float(lon_int_arr[0])

    times_sec = _regular_times_sec(n_hours, step_minutes=15.0)
    rows: list[dict[str, object]] = []
    for idx, (lat, lon) in enumerate(vertices):
        asv_id = f"Oshen{idx + 1}"
        for t_s in times_sec:
            hr = float(t_s) / 3600.0
            # Outages longer than 3 hr max_interp_gap:
            # - Oshen3..6 absent for hr in (7.75, 16.0) -> hours 8..15 (8.25 hr gap)
            # - Oshen2 absent for hr in (11.75, 16.0) -> hours 12..15 (4.25 hr gap)
            if idx >= 2 and 7.75 < hr < 16.0:
                continue
            if idx == 1 and 11.75 < hr < 16.0:
                continue

            if idx == 4 and 4.0 <= hr <= 7.75:
                cur_lat, cur_lon = lat_int, lon_int
                x_cur, y_cur = float(xy_interior[0, 0]), float(xy_interior[0, 1])
            else:
                cur_lat, cur_lon = float(lat), float(lon)
                x_cur, y_cur = float(xy_base[idx, 0]), float(xy_base[idx, 1])

            c = 418.0 + gx * x_cur + gy * y_cur
            rows.append(
                {
                    "asv_id": asv_id,
                    "timestamp": start_time + timedelta(seconds=float(t_s)),
                    "latitude": cur_lat,
                    "longitude": cur_lon,
                    "co2_1": c,
                    "co2_2": c,
                    "u_wind": u_wind,
                    "v_wind": v_wind,
                }
            )

    met_df = _hourly_met(start_time, [mblh] * n_hours)
    meta = ScenarioMetadata(
        name="degraded_geometry_and_outages",
        description="6-ASV hull -> interior Oshen5 (5 hull ASVs) -> 2-ASV outage -> 1-ASV outage -> recovery.",
        expected_cdrr_tco2_hr=None,
        expected_error_bars=(
            ErrorBar.STABLE,
            ErrorBar.TWO_ASV_EXTRAPOLATED,
            ErrorBar.INSUFFICIENT_ASVS,
        ),
        start_time=start_time,
        n_hours=n_hours,
        seed=seed,
    )
    return _build_asv_df(rows), met_df, meta


def _scenario_combined_showcase(
    start_time: datetime,
    seed: int,
    vertices: Sequence[tuple[float, float]],
) -> tuple[pl.DataFrame, pl.DataFrame, ScenarioMetadata]:
    n_hours = 48
    rng = np.random.default_rng(seed)
    xy_base, _, _ = _prepare_frame(vertices)

    gx_bg, gy_bg = -1.0e-5, 0.2e-5  # Steady ocean uptake (~200 tCO2/hr)
    front_center_sec = 15.0 * 3600.0
    front_width_m = 200_000.0

    rows: list[dict[str, object]] = []
    for idx, (lat, lon) in enumerate(vertices):
        asv_id = f"Oshen{idx + 1}"
        t_sec = _async_times_sec(n_hours, rng, min_step_min=6.0, max_step_min=11.0)
        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        x_i, y_i = float(xy_base[idx, 0]), float(xy_base[idx, 1])

        for t_s in t_sec:
            hr = float(t_s) / 3600.0
            # Brief 4-hour 2-ASV outage during hours 38..41 (Oshen3..6 silent on (37.75, 42.0))
            if idx >= 2 and 37.75 < hr < 42.0:
                continue

            # Wind heading shifts +55 deg at hour 22, relaxes smoothly back by hour 28
            heading_deg = 0.0 if hr < 22.0 else (55.0 if hr < 28.0 else 15.0)
            u_base = 7.5 * math.cos(math.radians(heading_deg))
            v_base = 7.5 * math.sin(math.radians(heading_deg))
            # Mild sailboat bobbing
            bob = 1.5 * math.sin(2.0 * math.pi * float(t_s) / 1080.0 + phase)
            u_w = u_base - bob * math.sin(math.radians(heading_deg))
            v_w = v_base + bob * math.cos(math.radians(heading_deg))

            # Background linear drawdown + propagating +2.0 ppm synoptic front around hr 10..20
            c_drawdown = 418.0 + gx_bg * x_i + gy_bg * y_i
            front_arg = (7.5 * (float(t_s) - front_center_sec) - x_i) / front_width_m
            c_front = 1.0 * (1.0 + math.tanh(front_arg))
            c_true = c_drawdown + c_front

            c1 = c_true + float(rng.normal(0.0, 0.04))
            c2: float | None = c_true + float(rng.normal(0.0, 0.04))
            if asv_id == "Oshen3":
                if 28.0 <= hr < 30.0:
                    c2 = c_true + 1.0 + 0.8 * (hr - 28.0)
                elif 30.0 <= hr < 33.0:
                    c2 = c_true + 5.5
                elif 33.0 <= hr <= 36.5:
                    c2 = None

            rows.append(
                {
                    "asv_id": asv_id,
                    "timestamp": start_time + timedelta(seconds=float(t_s)),
                    "latitude": float(lat),
                    "longitude": float(lon),
                    "co2_1": c1,
                    "co2_2": c2,
                    "u_wind": u_w,
                    "v_wind": v_w,
                }
            )

    # Morning MBLH ramp at hour 24 (900 -> 1300 m)
    mblh_seq = [900.0 if h < 24 else (1300.0 if h < 34 else 1050.0) for h in range(n_hours)]
    met_df = _hourly_met(start_time, mblh_seq)
    meta = ScenarioMetadata(
        name="combined_showcase",
        description=(
            "48-hour multi-phase mission combining steady drawdown, a passing synoptic front, "
            "wind/MBLH shifts, Oshen3 dual-sensor drift/spike/dropout, and a 2-ASV outage."
        ),
        expected_cdrr_tco2_hr=None,
        expected_error_bars=(
            ErrorBar.STABLE,
            ErrorBar.UNSTABLE_WIND_OR_MBLH,
            ErrorBar.CO2_SENSOR_DISCREPANCY,
            ErrorBar.TWO_ASV_EXTRAPOLATED,
        ),
        start_time=start_time,
        n_hours=n_hours,
        seed=seed,
    )
    return _build_asv_df(rows), met_df, meta


def _scenario_multiday_ship_upwind(
    start_time: datetime,
    seed: int,
    vertices: Sequence[tuple[float, float]],
) -> tuple[pl.DataFrame, pl.DataFrame, ScenarioMetadata]:
    n_hours = 96
    asv_df, met_df, gt_df = simulate_multiday_eddy_benchmark(
        n_hours=n_hours,
        seed=seed,
        vertices=vertices,
        start_time=start_time,
        ship_track="upwind",
    )
    meta = ScenarioMetadata(
        name="multiday_ship_upwind",
        description=(
            "96-hour 2D MBL simulation with changing winds, evolving MBLH, synoptic fronts, "
            "and 3 upwind passing diesel ships (hours 12, 42, 72)."
        ),
        expected_cdrr_tco2_hr=None,
        expected_error_bars=(ErrorBar.STABLE,),
        start_time=start_time,
        n_hours=n_hours,
        seed=seed,
        ground_truth_hourly=gt_df,
    )
    return asv_df, met_df, meta


def _scenario_multiday_ship_interior(
    start_time: datetime,
    seed: int,
    vertices: Sequence[tuple[float, float]],
) -> tuple[pl.DataFrame, pl.DataFrame, ScenarioMetadata]:
    n_hours = 96
    asv_df, met_df, gt_df = simulate_multiday_eddy_benchmark(
        n_hours=n_hours,
        seed=seed,
        vertices=vertices,
        start_time=start_time,
        ship_track="interior",
    )
    meta = ScenarioMetadata(
        name="multiday_ship_interior",
        description=(
            "96-hour 2D MBL simulation with changing winds, evolving MBLH, synoptic fronts, "
            "and 3 interior passing diesel ships emitting inside the eddy perimeter."
        ),
        expected_cdrr_tco2_hr=None,
        expected_error_bars=(ErrorBar.STABLE,),
        start_time=start_time,
        n_hours=n_hours,
        seed=seed,
        ground_truth_hourly=gt_df,
    )
    return asv_df, met_df, meta


def _scenario_rover_rendezvous(
    start_time: datetime,
    seed: int,
    vertices: Sequence[tuple[float, float]],
) -> tuple[pl.DataFrame, pl.DataFrame, ScenarioMetadata]:
    """4-ASV scenario: 3 station-keepers (Oshen1..3) + 1 full-time rover (Oshen4) with +0.6 ppm offset."""
    n_hours = 48
    n_v = len(vertices)
    tri_vertices = (vertices[0], vertices[n_v // 3], vertices[(2 * n_v) // 3])
    xy_tri, origin_lat_deg, origin_lon_deg = _prepare_frame(tri_vertices)

    u_wind, v_wind = 7.0, 0.0
    gx, gy = -1.0e-5, 0.0
    mblh = 950.0
    rover_offset_ppm = 0.6
    expected_cdrr = _analytical_linear_cdrr(xy_tri, u_wind, v_wind, gx, gy, mblh)

    times_sec = _regular_times_sec(n_hours, step_minutes=30.0)
    rows: list[dict[str, object]] = []
    for idx, (lat, lon) in enumerate(tri_vertices):
        c = 418.0 + gx * float(xy_tri[idx, 0]) + gy * float(xy_tri[idx, 1])
        asv_id = f"Oshen{idx + 1}"
        for t_s in times_sec:
            rows.append(
                {
                    "asv_id": asv_id,
                    "timestamp": start_time + timedelta(seconds=float(t_s)),
                    "latitude": float(lat),
                    "longitude": float(lon),
                    "co2_1": c,
                    "co2_2": None,
                    "u_wind": u_wind,
                    "v_wind": v_wind,
                }
            )

    # Rover tours Oshen1 (0-4 hr) -> eddy center (12-16 hr) -> Oshen2 (20-24 hr) ->
    # beyond rim of Oshen2 (32 hr) -> Oshen3 (40-48 hr)
    p0 = xy_tri[0]
    p1 = xy_tri[1]
    p2 = xy_tri[2]
    p_center = np.array([0.0, 0.0], dtype=np.float64)
    p_beyond = 1.25 * p1
    waypoints: list[tuple[float, NDArray[np.float64]]] = [
        (0.0, p0),
        (4.0, p0),
        (12.0, p_center),
        (20.0, p1),
        (24.0, p1),
        (30.0, p_beyond),
        (38.0, p2),
        (48.0, p2),
    ]
    wp_t = np.array([t_hr * 3600.0 for t_hr, _ in waypoints], dtype=np.float64)
    wp_xy = np.array([pt for _, pt in waypoints], dtype=np.float64)
    wp_x = wp_xy[:, 0]
    wp_y = wp_xy[:, 1]

    rx = np.interp(times_sec, wp_t, wp_x)
    ry = np.interp(times_sec, wp_t, wp_y)
    r_lats, r_lons = local_en_to_latlon(np.column_stack((rx, ry)), origin_lat_deg, origin_lon_deg)
    for k, t_s in enumerate(times_sec):
        c_rover = 418.0 + gx * float(rx[k]) + gy * float(ry[k]) + rover_offset_ppm
        rows.append(
            {
                "asv_id": "Oshen4",
                "timestamp": start_time + timedelta(seconds=float(t_s)),
                "latitude": float(r_lats[k]),
                "longitude": float(r_lons[k]),
                "co2_1": c_rover,
                "co2_2": None,
                "u_wind": u_wind,
                "v_wind": v_wind,
            }
        )

    met_df = _hourly_met(start_time, [mblh] * n_hours)
    meta = ScenarioMetadata(
        name="rover_rendezvous",
        description=(
            "4-ASV no-swap rover deployment: 3 station-keepers (Oshen1-Oshen3) hold the perimeter "
            "triangle while full-time rover Oshen4 (+0.6 ppm offset) tours interior, rim, and beyond."
        ),
        expected_cdrr_tco2_hr=expected_cdrr,
        expected_error_bars=(ErrorBar.STABLE,),
        start_time=start_time,
        n_hours=n_hours,
        seed=seed,
    )
    return _build_asv_df(rows), met_df, meta


_SCENARIO_BUILDERS = {
    "steady_drawdown": _scenario_steady_drawdown,
    "three_asv_single_sensor": _scenario_three_asv_single_sensor,
    "two_asv_diamond": _scenario_two_asv_diamond,
    "async_sailboat_motion": _scenario_async_sailboat_motion,
    "synoptic_front_storage": _scenario_synoptic_front_storage,
    "sharp_front_7asv": _scenario_sharp_front_7asv,
    "unstable_wind_and_mblh": _scenario_unstable_wind_and_mblh,
    "dual_co2_sensor_fault": _scenario_dual_co2_sensor_fault,
    "degraded_geometry_and_outages": _scenario_degraded_geometry_and_outages,
    "combined_showcase": _scenario_combined_showcase,
    "multiday_ship_upwind": _scenario_multiday_ship_upwind,
    "multiday_ship_interior": _scenario_multiday_ship_interior,
    "rover_rendezvous": _scenario_rover_rendezvous,
}


def generate_scenario(
    scenario_name: str,
    *,
    seed: int = 42,
    vertices: Sequence[tuple[float, float]] = ACAPULCO_EDDY_VERTICES,
    start_time: datetime | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, ScenarioMetadata]:
    """Generate ``(asv_telemetry_df, met_df, metadata)`` for a named synthetic scenario."""
    builder = _SCENARIO_BUILDERS.get(scenario_name)
    if builder is None:
        valid = ", ".join(SCENARIO_NAMES)
        raise ValueError(f"Unknown scenario {scenario_name!r}; expected one of: {valid}.")
    t0 = _DEFAULT_START if start_time is None else start_time.astimezone(UTC)
    return builder(t0, seed, vertices)


def benchmark_table_config() -> pl.Config:
    """Return a reusable Polars table formatting context for CLI benchmark tables."""
    return pl.Config(
        apply_on_context_enter=True,
        tbl_cols=-1,
        tbl_rows=-1,
        thousands_separator=",",
        tbl_cell_numeric_alignment="RIGHT",
        tbl_hide_column_data_types=True,
        tbl_hide_dataframe_shape=True,
        tbl_width_chars=shutil.get_terminal_size(fallback=(200, 24)).columns,
        float_precision=3,
    )


def print_benchmark_metrics() -> None:
    """pyproject.toml script [project.scripts]: `uv run acpf-benchmark`.
    Print CDR and hourly error metrics for wind_travel_time, column_storage, and
    lateral_only methods over post_warmup and full_duration scopes.
    """
    scenario_names = ("multiday_ship_upwind", "multiday_ship_interior")
    with benchmark_table_config():
        for name in scenario_names:
            asv, met, meta = generate_scenario(name, seed=42)
            comp = compare_flux_methods(asv, met, ground_truth_df=meta.ground_truth_hourly)
            print(f"=== {name} ===")
            print(meta.description)
            print(comp.metrics_df)


# ---------------------------------------------------------------------------
# 3-ASV Carousel Synthetic Bias-Drift Benchmark (2 x 2 x 3 factorial)
# ---------------------------------------------------------------------------

CAROUSEL_ENV_MODES: tuple[str, ...] = ("e1_steady", "e2_var_wind")
CAROUSEL_BIAS_MODES: tuple[str, ...] = ("b1_clean", "b2_bias_drift")
CAROUSEL_POS_MODES: tuple[str, ...] = (
    "p1_static",  # fixed 3-ASV triangle
    "p2_step120",  # 120° step 3-ASV carousel
    "p3_cont360",  # continuous 3-ASV carousel
)

_CAROUSEL_MBLH_M = 950.0
_CAROUSEL_U0_M_S = 7.0
_CAROUSEL_G_C0_PPM_M = -1.0e-5
_CAROUSEL_BASE_CO2_PPM = 418.0


DEFAULT_CAROUSEL_SENSOR_DRIFT: tuple[SensorBiasDrift, SensorBiasDrift, SensorBiasDrift] = (
    SensorBiasDrift(0.25, 0.024),
    SensorBiasDrift(-0.15, -0.006),
    SensorBiasDrift(-0.05, 0.018),
)

DEFAULT_ROVER_4ASV_SENSOR_DRIFT: tuple[SensorBiasDrift, SensorBiasDrift, SensorBiasDrift, SensorBiasDrift] = (
    *DEFAULT_CAROUSEL_SENSOR_DRIFT,
    SensorBiasDrift(0.10, -0.012),
)

_CAROUSEL_GT_SCHEMA = pl.Schema(
    {
        "period_start": pl.Datetime("us", "UTC"),
        "expected_cdrr_tco2_hr": pl.Float64,
    }
)
"""Schema for hourly ground-truth CDRR in the 3-ASV Carousel bias-drift benchmark.

Fields:
    period_start (Datetime[us, UTC]): Start timestamp of the hourly period.
    expected_cdrr_tco2_hr (Float64): Analytical ocean CO2 uptake rate [tCO2 hr^-1].
"""

_CAROUSEL_BENCHMARK_SCHEMA = pl.Schema(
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
"""Schema for the 3-ASV Carousel bias-drift benchmark metrics DataFrame.

Fields:
    env (String): Environmental forcing case label [label].
    bias (String): Sensor bias/drift case label [label].
    pos (String): Positioning/rotation mode label (``p1_static``, ``p2_step120``, ``p3_cont360``) [label].
    total_cdr_tco2 (Float64): Cumulative estimated CDR over the benchmark [tCO2].
    cdr_err_pct (Float64): Relative cumulative CDR error vs. ground truth [percent].
    rmse_tco2_hr (Float64): Root-mean-square error of hourly CDRR [tCO2 hr^-1].
    mean_bias_tco2_hr (Float64): Mean signed hourly CDRR error (estimated minus truth) [tCO2 hr^-1].
    err_vs_p1_ratio (Float64): Ratio of RMSE to the static ``p1_static`` baseline [dimensionless].
    err_drift_slope_tco2_hr_day (Float64): Linear temporal slope of hourly CDRR error [tCO2 hr^-1 d^-1].
    wtt_lag_visible (String): Diagnostic indicator of analytical WTT transit lag [label].
"""


@dataclass(frozen=True, slots=True)
class _CarouselBenchmarkSummary:
    """Full result bundle used by run_carousel_bias_benchmark and print_bias_benchmark_metrics."""

    metrics_df: pl.DataFrame
    p2_holds_only_err_pct: dict[tuple[str, str], float]
    ring_radius_km: float
    tri_area_km2: float
    phi_start_tco2_hr: float
    phi_end_tco2_hr: float
    gt_total_tco2: float
    hold_hours: int
    transit_hours: int
    decay_tau_days: float
    sensor_drifts: tuple[SensorBiasDrift, SensorBiasDrift, SensorBiasDrift]
    ref_decay_lag_tco2_hr: float
    ref_drift_lag_tco2_hr: float


def _carousel_geometry(
    vertices: Sequence[tuple[float, float]],
) -> tuple[float, float, float, float]:
    """Return (ring_radius_m, tri_area_m2, origin_lat_deg, origin_lon_deg) for equilateral ring."""
    if len(vertices) < 3:
        raise ValueError(f"Expected at least 3 vertices to define the eddy ring, got {len(vertices)}.")
    xy_base, origin_lat_deg, origin_lon_deg = _prepare_frame(vertices)
    ring_radius_m = float(np.mean(np.linalg.norm(xy_base, axis=1)))
    if not math.isfinite(ring_radius_m) or ring_radius_m <= 0.0:
        raise ValueError(f"Computed ring_radius_m must be finite and positive, got {ring_radius_m}.")
    tri_area_m2 = (3.0 * math.sqrt(3.0) / 4.0) * ring_radius_m * ring_radius_m
    return ring_radius_m, tri_area_m2, origin_lat_deg, origin_lon_deg


def _carousel_column_factor() -> float:
    """Return C_col = gamma_unit * kappa_CO2 * H_eff in (tCO2 hr^-1) / (ppm m^2 s^-1)."""
    return (
        KG_PER_S_TO_T_PER_HR
        * co2_mass_per_ppm_kg_m3(DEFAULT_T_AIR_K, DEFAULT_P_ATM_PA)
        * effective_mblh_m(_CAROUSEL_MBLH_M, DEFAULT_T_AIR_K)
    )


def _carousel_rotation_deg(
    t_hr: float,
    pos_mode: str,
    *,
    hold_hours: int,
    transit_hours: int,
) -> float:
    """Return CCW triangle rotation alpha_rot(t_hr) in degrees."""
    total_hours = 3 * hold_hours + 2 * transit_hours
    if pos_mode == "p1_static":
        return 0.0
    if pos_mode == "p2_step120":
        t1 = float(hold_hours)
        t2 = float(hold_hours + transit_hours)
        t3 = float(2 * hold_hours + transit_hours)
        t4 = float(2 * hold_hours + 2 * transit_hours)
        if t_hr <= t1:
            return 0.0
        if t_hr < t2:
            return 120.0 * (t_hr - t1) / float(transit_hours)
        if t_hr <= t3:
            return 120.0
        if t_hr < t4:
            return 120.0 + 120.0 * (t_hr - t3) / float(transit_hours)
        return 240.0
    if pos_mode == "p3_cont360":
        return 360.0 * (t_hr / float(total_hours))
    valid = ", ".join(CAROUSEL_POS_MODES)
    raise ValueError(f"Unknown pos_mode {pos_mode!r}; expected one of: {valid}.")


def _carousel_wind_uv(
    t_hr: float,
    env_mode: str,
    *,
    init_heading_deg: float = 10.0,
) -> tuple[float, float]:
    """Return horizontal wind (u_wind, v_wind) in m s^-1 at elapsed hour t_hr."""
    if env_mode == "e1_steady":
        speed = _CAROUSEL_U0_M_S
        heading_deg = init_heading_deg
    elif env_mode == "e2_var_wind":
        speed = (
            _CAROUSEL_U0_M_S + 1.5 * math.sin(2.0 * math.pi * t_hr / 53.0) + 0.6 * math.cos(2.0 * math.pi * t_hr / 83.0)
        )
        heading_deg = (
            init_heading_deg
            + 35.0 * math.sin(2.0 * math.pi * t_hr / 71.0)
            + 15.0 * math.sin(2.0 * math.pi * t_hr / 43.0 + 0.6)
        )
    else:
        valid = ", ".join(CAROUSEL_ENV_MODES)
        raise ValueError(f"Unknown env_mode {env_mode!r}; expected one of: {valid}.")
    rad = math.radians(heading_deg)
    return speed * math.cos(rad), speed * math.sin(rad)


def _is_stepped_hold_hour(hour_idx: int, *, hold_hours: int, transit_hours: int) -> bool:
    """Return True iff hourly period [hour_idx, hour_idx + 1) lies fully inside a p2 hold."""
    h1_end = hold_hours
    h2_start = hold_hours + transit_hours
    h2_end = 2 * hold_hours + transit_hours
    h3_start = 2 * hold_hours + 2 * transit_hours
    h3_end = 3 * hold_hours + 2 * transit_hours
    return (0 <= hour_idx < h1_end) or (h2_start <= hour_idx < h2_end) or (h3_start <= hour_idx < h3_end)


def _ols_slope_per_day(t_days: NDArray[np.float64], values: NDArray[np.float64]) -> float:
    """Return OLS linear slope (value units per day) over finite pairs, or NaN if underdetermined."""
    valid = np.isfinite(t_days) & np.isfinite(values)
    if np.count_nonzero(valid) < 2:
        return float("nan")
    x = t_days[valid]
    y = values[valid]
    xc = x - float(np.mean(x))
    denom = float(np.dot(xc, xc))
    if denom <= 0.0:
        return float("nan")
    return float(np.dot(xc, y - float(np.mean(y))) / denom)


def _classify_transit_lag_visibility(
    obs_series: NDArray[np.float64],
    expected_lag_series: NDArray[np.float64],
) -> str:
    """Classify whether an analytical WTT transit-lag signature is visible against non-lag noise."""
    valid = np.isfinite(obs_series) & np.isfinite(expected_lag_series)
    if not np.any(valid):
        return "no (masked)"
    obs = obs_series[valid]
    exp_lag = expected_lag_series[valid]
    mean_obs = float(np.mean(obs))
    mean_lag = float(np.mean(exp_lag))
    abs_lag = abs(mean_lag)
    if abs_lag <= 1e-12 or (mean_obs * mean_lag) <= 0.0:
        return "no (masked)"
    abs_diff = abs(mean_obs - mean_lag)
    rmse_non_lag = float(np.sqrt(np.mean((obs - exp_lag) ** 2)))
    if abs_diff <= 0.35 * abs_lag:
        return "yes (hr+mean)" if abs_lag >= rmse_non_lag else "yes (mean)"
    if abs_diff <= 1.0 * abs_lag:
        return "partial"
    return "no (masked)"


def generate_carousel_case(
    env_mode: str,
    bias_mode: str,
    pos_mode: str,
    *,
    vertices: Sequence[tuple[float, float]] = ACAPULCO_EDDY_VERTICES,
    start_time: datetime | None = None,
    hold_hours: int = 72,
    transit_hours: int = 24,
    decay_tau_days: float = 10.0,
    init_wind_heading_deg: float = 10.0,
    sensor_drifts: tuple[SensorBiasDrift, SensorBiasDrift, SensorBiasDrift] = DEFAULT_CAROUSEL_SENSOR_DRIFT,
) -> tuple[pl.DataFrame, pl.DataFrame, ScenarioMetadata]:
    """Generate hourly single-sensor telemetry for one cell of the 3-ASV 2x2x3 carousel benchmark."""
    if env_mode not in CAROUSEL_ENV_MODES:
        valid = ", ".join(CAROUSEL_ENV_MODES)
        raise ValueError(f"Unknown env_mode {env_mode!r}; expected one of: {valid}.")
    if bias_mode not in CAROUSEL_BIAS_MODES:
        valid = ", ".join(CAROUSEL_BIAS_MODES)
        raise ValueError(f"Unknown bias_mode {bias_mode!r}; expected one of: {valid}.")
    if pos_mode not in CAROUSEL_POS_MODES:
        valid = ", ".join(CAROUSEL_POS_MODES)
        raise ValueError(f"Unknown pos_mode {pos_mode!r}; expected one of: {valid}.")
    if hold_hours <= 0:
        raise ValueError(f"hold_hours must be positive, got {hold_hours}.")
    if transit_hours <= 0:
        raise ValueError(f"transit_hours must be positive, got {transit_hours}.")
    if decay_tau_days <= 0.0 or not math.isfinite(decay_tau_days):
        raise ValueError(f"decay_tau_days must be finite and positive, got {decay_tau_days}.")
    if len(sensor_drifts) != 3:
        raise ValueError(f"sensor_drifts must have length 3, got {len(sensor_drifts)}.")

    t0 = _DEFAULT_START if start_time is None else start_time.astimezone(UTC)
    ring_radius_m, tri_area_m2, origin_lat_deg, origin_lon_deg = _carousel_geometry(vertices)
    c_col = _carousel_column_factor()
    phi_0 = c_col * tri_area_m2 * _CAROUSEL_U0_M_S * abs(_CAROUSEL_G_C0_PPM_M)
    tau_decay_sec = decay_tau_days * 86_400.0

    n_hours = 3 * hold_hours + 2 * transit_hours
    hours = np.arange(n_hours + 1, dtype=np.float64)
    times_sec = hours * 3600.0
    timestamps = [t0 + timedelta(hours=h) for h in range(n_hours + 1)]

    alpha_deg = np.array(
        [_carousel_rotation_deg(float(h), pos_mode, hold_hours=hold_hours, transit_hours=transit_hours) for h in hours],
        dtype=np.float64,
    )
    uv_arr = np.array(
        [_carousel_wind_uv(float(h), env_mode, init_heading_deg=init_wind_heading_deg) for h in hours],
        dtype=np.float64,
    )
    u_wind = uv_arr[:, 0]
    v_wind = uv_arr[:, 1]
    speed = np.hypot(u_wind, v_wind)
    phi_true = phi_0 * np.exp(-times_sec / tau_decay_sec)
    grad_scale = -phi_true / (c_col * tri_area_m2 * speed * speed)
    gx = grad_scale * u_wind
    gy = grad_scale * v_wind

    apply_bias = bias_mode == "b2_bias_drift"
    parts: list[pl.DataFrame] = []
    for idx in range(3):
        asv_id = f"Oshen{idx + 1}"
        theta_rad = np.radians(idx * 120.0 + alpha_deg)
        x_m = ring_radius_m * np.cos(theta_rad)
        y_m = ring_radius_m * np.sin(theta_rad)
        lats, lons = local_en_to_latlon(np.column_stack((x_m, y_m)), origin_lat_deg, origin_lon_deg)
        c_true = _CAROUSEL_BASE_CO2_PPM + gx * x_m + gy * y_m
        if apply_bias:
            drift = sensor_drifts[idx]
            bias_ppm = drift.static_bias_ppm + drift.linear_drift_ppm_day * (times_sec / 86_400.0)
            c1 = c_true + bias_ppm
        else:
            c1 = c_true

        parts.append(
            pl.DataFrame(
                {
                    "asv_id": [asv_id] * (n_hours + 1),
                    "timestamp": timestamps,
                    "latitude": lats,
                    "longitude": lons,
                    "co2_1": c1,
                    "co2_2": [None] * (n_hours + 1),
                    "u_wind": u_wind,
                    "v_wind": v_wind,
                },
                schema=_ASV_SCHEMA,
            )
        )

    asv_df = pl.concat(parts).sort(["timestamp", "asv_id"])
    met_df = _hourly_met(t0, [_CAROUSEL_MBLH_M] * n_hours)

    t_h = np.arange(n_hours, dtype=np.float64) * 3600.0
    gt_vals = (
        phi_0 * (tau_decay_sec / 3600.0) * (np.exp(-t_h / tau_decay_sec) - np.exp(-(t_h + 3600.0) / tau_decay_sec))
    )
    gt_df = pl.DataFrame(
        {
            "period_start": [t0 + timedelta(hours=h) for h in range(n_hours)],
            "expected_cdrr_tco2_hr": gt_vals,
        },
        schema=_CAROUSEL_GT_SCHEMA,
    )

    meta = ScenarioMetadata(
        name=f"carousel_{env_mode}_{bias_mode}_{pos_mode}",
        description=(
            f"3-ASV carousel benchmark ({env_mode}, {bias_mode}, {pos_mode}) with decaying "
            f"biological uptake (tau={decay_tau_days:g} d) and single CO2 sensor per ASV."
        ),
        expected_cdrr_tco2_hr=None,
        expected_error_bars=(ErrorBar.STABLE,),
        start_time=t0,
        n_hours=n_hours,
        seed=0,
        ground_truth_hourly=gt_df,
    )
    return asv_df, met_df, meta


def _run_carousel_bias_benchmark_details(
    *,
    vertices: Sequence[tuple[float, float]] = ACAPULCO_EDDY_VERTICES,
    hold_hours: int = 72,
    transit_hours: int = 24,
    decay_tau_days: float = 10.0,
    init_wind_heading_deg: float = 10.0,
    sensor_drifts: tuple[SensorBiasDrift, SensorBiasDrift, SensorBiasDrift] = DEFAULT_CAROUSEL_SENSOR_DRIFT,
    config: ACPFConfig | None = None,
) -> _CarouselBenchmarkSummary:
    base_cfg = ACPFConfig() if config is None else config
    wtt_cfg = replace(base_cfg, flux_method=FluxMethod.WIND_TRAVEL_TIME, startup_backfill_window=None)

    ring_radius_m, tri_area_m2, _, _ = _carousel_geometry(vertices)
    c_col = _carousel_column_factor()
    phi_0 = c_col * tri_area_m2 * _CAROUSEL_U0_M_S * abs(_CAROUSEL_G_C0_PPM_M)
    n_hours = 3 * hold_hours + 2 * transit_hours
    tau_decay_hr = decay_tau_days * 24.0
    mean_drift_ppm_day = sum(d.linear_drift_ppm_day for d in sensor_drifts) / 3.0
    delta_lag_drift = -c_col * tri_area_m2 * (mean_drift_ppm_day / 86_400.0)

    hold_mask = np.array(
        [_is_stepped_hold_hour(h, hold_hours=hold_hours, transit_hours=transit_hours) for h in range(n_hours)],
        dtype=bool,
    )
    t_days = (np.arange(n_hours, dtype=np.float64) + 0.5) / 24.0

    est_by_key: dict[tuple[str, str, str], NDArray[np.float64]] = {}
    tau_by_key: dict[tuple[str, str, str], NDArray[np.float64]] = {}
    gt_ref: NDArray[np.float64] | None = None

    for env_mode in CAROUSEL_ENV_MODES:
        for bias_mode in CAROUSEL_BIAS_MODES:
            for pos_mode in CAROUSEL_POS_MODES:
                asv_df, met_df, meta = generate_carousel_case(
                    env_mode,
                    bias_mode,
                    pos_mode,
                    vertices=vertices,
                    hold_hours=hold_hours,
                    transit_hours=transit_hours,
                    decay_tau_days=decay_tau_days,
                    init_wind_heading_deg=init_wind_heading_deg,
                    sensor_drifts=sensor_drifts,
                )
                res = compute_acpf(asv_df, met_df, config=wtt_cfg)
                key = (env_mode, bias_mode, pos_mode)
                est_by_key[key] = res.hourly["net_cdrr_tco2_hr"].to_numpy()
                tau_by_key[key] = res.hourly["mean_transit_hours"].to_numpy()
                if gt_ref is None and meta.ground_truth_hourly is not None:
                    gt_ref = meta.ground_truth_hourly["expected_cdrr_tco2_hr"].to_numpy()

    assert gt_ref is not None
    gt_total_tco2 = float(np.sum(gt_ref))
    phi_end = phi_0 * math.exp(-float(n_hours) / tau_decay_hr)

    # First pass: compute per-row errors and store p1 baseline CDR error per (env, bias)
    raw_rows: list[tuple[str, str, str, float, float, float, float, float, float, str]] = []
    p1_abs_err: dict[tuple[str, str], float] = {}
    p2_holds_only_err_pct: dict[tuple[str, str], float] = {}
    decay_lag_means: list[float] = []

    for env_mode in CAROUSEL_ENV_MODES:
        for bias_mode in CAROUSEL_BIAS_MODES:
            for pos_mode in CAROUSEL_POS_MODES:
                key = (env_mode, bias_mode, pos_mode)
                est = est_by_key[key]
                tau_hr = tau_by_key[key]
                valid = np.isfinite(est) & np.isfinite(gt_ref)
                diffs = est[valid] - gt_ref[valid]
                total_cdr = float(np.sum(est[valid]))
                total_gt_valid = float(np.sum(gt_ref[valid]))
                cdr_err = total_cdr - total_gt_valid
                cdr_err_pct = 100.0 * cdr_err / total_gt_valid if abs(total_gt_valid) > 1e-12 else float("nan")
                rmse = float(np.sqrt(np.mean(diffs * diffs))) if diffs.size > 0 else float("nan")
                mean_bias = float(np.mean(diffs)) if diffs.size > 0 else float("nan")
                slope = _ols_slope_per_day(t_days[valid], diffs)

                if pos_mode == "p1_static":
                    p1_abs_err[(env_mode, bias_mode)] = abs(cdr_err)
                elif pos_mode == "p2_step120":
                    v_hold = valid & hold_mask
                    hold_gt = float(np.sum(gt_ref[v_hold]))
                    hold_err = float(np.sum(est[v_hold] - gt_ref[v_hold]))
                    p2_holds_only_err_pct[(env_mode, bias_mode)] = (
                        100.0 * hold_err / hold_gt if abs(hold_gt) > 1e-12 else float("nan")
                    )

                if bias_mode == "b1_clean":
                    expected_lag = gt_ref * np.expm1((2.0 * tau_hr) / (3.0 * tau_decay_hr))
                    lag_vis = _classify_transit_lag_visibility(est - gt_ref, expected_lag)
                    valid_lag = valid & np.isfinite(expected_lag)
                    if np.any(valid_lag):
                        decay_lag_means.append(float(np.mean(expected_lag[valid_lag])))
                else:
                    est_b1 = est_by_key[(env_mode, "b1_clean", pos_mode)]
                    obs_delta = est - est_b1
                    expected_lag = np.full(n_hours, delta_lag_drift, dtype=np.float64)
                    lag_vis = _classify_transit_lag_visibility(obs_delta, expected_lag)

                raw_rows.append(
                    (
                        env_mode,
                        bias_mode,
                        pos_mode,
                        total_cdr,
                        cdr_err,
                        cdr_err_pct,
                        rmse,
                        mean_bias,
                        slope,
                        lag_vis,
                    )
                )

    final_rows: list[dict[str, object]] = []
    for env_mode, bias_mode, pos_mode, total_cdr, cdr_err, cdr_err_pct, rmse, mean_bias, slope, lag_vis in raw_rows:
        p1_err = p1_abs_err[(env_mode, bias_mode)]
        if pos_mode == "p1_static":
            ratio = 1.0
        elif p1_err > 1e-12:
            ratio = abs(cdr_err) / p1_err
        else:
            ratio = float("nan")
        final_rows.append(
            {
                "env": env_mode,
                "bias": bias_mode,
                "pos": pos_mode,
                "total_cdr_tco2": total_cdr,
                "cdr_err_pct": cdr_err_pct,
                "rmse_tco2_hr": rmse,
                "mean_bias_tco2_hr": mean_bias,
                "err_vs_p1_ratio": ratio,
                "err_drift_slope_tco2_hr_day": slope,
                "wtt_lag_visible": lag_vis,
            }
        )

    ref_decay_lag = float(np.mean(decay_lag_means)) if decay_lag_means else float("nan")
    return _CarouselBenchmarkSummary(
        metrics_df=pl.DataFrame(final_rows, schema=_CAROUSEL_BENCHMARK_SCHEMA),
        p2_holds_only_err_pct=p2_holds_only_err_pct,
        ring_radius_km=ring_radius_m * 1e-3,
        tri_area_km2=tri_area_m2 * 1e-6,
        phi_start_tco2_hr=phi_0,
        phi_end_tco2_hr=phi_end,
        gt_total_tco2=gt_total_tco2,
        hold_hours=hold_hours,
        transit_hours=transit_hours,
        decay_tau_days=decay_tau_days,
        sensor_drifts=sensor_drifts,
        ref_decay_lag_tco2_hr=ref_decay_lag,
        ref_drift_lag_tco2_hr=delta_lag_drift,
    )


def run_carousel_bias_benchmark(
    *,
    vertices: Sequence[tuple[float, float]] = ACAPULCO_EDDY_VERTICES,
    hold_hours: int = 72,
    transit_hours: int = 24,
    decay_tau_days: float = 10.0,
    init_wind_heading_deg: float = 10.0,
    sensor_drifts: tuple[SensorBiasDrift, SensorBiasDrift, SensorBiasDrift] = DEFAULT_CAROUSEL_SENSOR_DRIFT,
    config: ACPFConfig | None = None,
) -> pl.DataFrame:
    """Run all 12 cells of the 3-ASV carousel bias-drift benchmark under strict WTT."""
    return _run_carousel_bias_benchmark_details(
        vertices=vertices,
        hold_hours=hold_hours,
        transit_hours=transit_hours,
        decay_tau_days=decay_tau_days,
        init_wind_heading_deg=init_wind_heading_deg,
        sensor_drifts=sensor_drifts,
        config=config,
    ).metrics_df


def print_bias_benchmark_metrics() -> None:
    """pyproject.toml script [project.scripts]: `uv run acpf-bias-benchmark`.
    Print setup header, 12-row WTT factorial carousel bias-drift table, and footer.
    """
    summary = _run_carousel_bias_benchmark_details()
    total_hours = 3 * summary.hold_hours + 2 * summary.transit_hours
    d_str = ", ".join(
        f"Oshen{i + 1}=({d.static_bias_ppm:+.2f} ppm, {d.linear_drift_ppm_day:+.3f} ppm/d)"
        for i, d in enumerate(summary.sensor_drifts)
    )
    mean_b0 = sum(d.static_bias_ppm for d in summary.sensor_drifts) / 3.0
    mean_bd = sum(d.linear_drift_ppm_day for d in summary.sensor_drifts) / 3.0

    print(
        f"3-ASV Carousel Bias-Drift Benchmark (2x2x3, WTT strict): "
        f"R_ring={summary.ring_radius_km:.1f} km, A_tri={summary.tri_area_km2:,.0f} km^2, "
        f"Phi={summary.phi_start_tco2_hr:.0f}->{summary.phi_end_tco2_hr:.0f} tCO2/hr "
        f"(tau={summary.decay_tau_days:g} d, 11d GT={summary.gt_total_tco2:,.0f} tCO2)"
    )
    print(
        f"Schedule: {total_hours} hr (p2_step120 = 3x{summary.hold_hours} hr holds + "
        f"2x{summary.transit_hours} hr transits); b2: {d_str} [mean=({mean_b0:+.4f}, {mean_bd:+.3f})]"
    )
    print(
        f"Analytical WTT lag references: mean decay lag (b1)={summary.ref_decay_lag_tco2_hr:+.2f} tCO2/hr, "
        f"common-mode drift lag (b2-b1)={summary.ref_drift_lag_tco2_hr:+.2f} tCO2/hr"
    )
    with benchmark_table_config():
        print(summary.metrics_df)

    holds_parts = [f"{env}/{bias}: {err:+.2f}%" for (env, bias), err in summary.p2_holds_only_err_pct.items()]
    print("p2_step120 holds-only CDR err% [0/120/240 deg]: " + "; ".join(holds_parts))
    print(
        "wtt_lag_visible: yes (hr+mean) = mean within 35% & |lag|>=RMSE_nonlag | "
        "yes (mean) = mean within 35%, |lag|<RMSE_nonlag | partial = 35-100% | no (masked)"
    )

    rover_df = run_rover_rendezvous_bias_benchmark(
        vertices=ACAPULCO_EDDY_VERTICES,
        decay_tau_days=summary.decay_tau_days,
        sensor_drifts_3asv=summary.sensor_drifts,
    )
    print(
        "\nNo-Swap Rover Rendezvous Benchmark (3-ASV & 4-ASV full-time rover, "
        "areal RMSE vs. carousel p1_static & p2_step120):"
    )
    with benchmark_table_config():
        print(rover_df)


# ---------------------------------------------------------------------------
# No-Swap Rover Rendezvous Bias-Drift Benchmark (3-ASV & 4-ASV)
# ---------------------------------------------------------------------------

ROVER_BENCHMARK_MODES: tuple[str, ...] = (
    "r1_raw_3asv",
    "r2_cal_3asv",
    "r3_raw_4asv",
    "r4_cal_4asv",
)
"""
- **3-ASV (`2 station-keepers + 1 full-time rover`)**: 2 station-keepers hold fixed
upwind/downwind vertices (`TWO_ASV_EXTRAPOLATED` diamond, zero role-handoff gaps); full-time
rover shuttles straight downwind + V-tack upwind (also sampling beyond the eddy rim) and
rendezvous within 20 km at both endpoints.
- **4-ASV (`3 station-keepers + 1 full-time rover`)**: 3 station-keepers hold an equilateral
`STABLE` perimeter triangle; full-time rover tours the eddy interior, rim, and beyond,
rendezvousing within 20 km at all 3 vertices.
- **`cal` modes**: calibrate relative static bias & linear drift purely via
`detect_rover_rendezvous` + `fit_rover_bias_drifts` (no ground-truth peeking), comparing areal
RMSE and CDR error % directly against the 3-ASV Carousel
(`p1_static`, `p2_step120`, `p3_cont360`) in `uv run acpf-bias-benchmark`.
"""

_ROVER_GT_SCHEMA = pl.Schema(
    {
        "period_start": pl.Datetime("us", "UTC"),
        "expected_cdrr_tco2_km2_hr": pl.Float64,
    }
)
"""Schema for hourly areal ground-truth CDRR in the 4-ASV Rover Rendezvous benchmark.

Fields:
    period_start (Datetime[us, UTC]): Start timestamp of the hourly period.
    expected_cdrr_tco2_km2_hr (Float64): Analytical areal ocean CO2 uptake density [tCO2 km^-2 hr^-1].
"""

_ROVER_BENCHMARK_SCHEMA = pl.Schema(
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
        "n_rendezvous": pl.Int64,
        "hull_3asv_hours": pl.Int64,
        "diamond_2asv_hours": pl.Int64,
    }
)
"""Schema for the 4-ASV Rover Rendezvous benchmark metrics DataFrame.

Fields:
    env (String): Environmental forcing case label [label].
    bias (String): Sensor bias/drift case label [label].
    pos (String): Positioning/calibration mode label [label].
    cdr_err_pct (Float64): Relative cumulative areal CDR error vs. ground truth [percent].
    areal_rmse_tco2_km2_hr (Float64): Root-mean-square error of hourly areal CDRR [tCO2 km^-2 hr^-1].
    areal_mean_bias_tco2_km2_hr (Float64): Mean signed hourly areal CDRR error [tCO2 km^-2 hr^-1].
    rmse_vs_p1_ratio (Float64): Ratio of areal RMSE to carousel ``p1_static`` [dimensionless].
    rmse_vs_p2_ratio (Float64): Ratio of areal RMSE to carousel ``p2_step120`` [dimensionless].
    valid_hours (Int64): Count of valid evaluated hourly periods [hr / count].
    n_rendezvous (Int64): Count of detected rover rendezvous intervals [count].
    hull_3asv_hours (Int64): Hours with a 3-ASV real convex hull [hr / count].
    diamond_2asv_hours (Int64): Hours using 2-ASV diamond extrapolation [hr / count].
"""


def _rover_endpoint_dwell_pos(
    anchor: NDArray[np.float64],
    radial_dir: NDArray[np.float64],
    tau_hr: int,
    swap_hours: int,
    coloc_sep_m: float,
) -> NDArray[np.float64]:
    """Symmetric close-proximity dwell (100 m) inside 20 km around a station-keeper."""
    # Alternate +/- offset across dwell so any spatial CO2 gradient averages cleanly to zero.
    sign = 1.0 if (tau_hr % 2 == 0) else -1.0
    if tau_hr == swap_hours // 2:
        # Brief beyond-rim excursion (1.08 * R_ring, still inside 20 km gate at Acapulco scale)
        return anchor + (sign * 8_000.0) * radial_dir
    return anchor + (sign * coloc_sep_m) * radial_dir


def generate_rover_benchmark_case(
    env_mode: str,
    bias_mode: str,
    rover_mode: str,
    *,
    vertices: Sequence[tuple[float, float]] = ACAPULCO_EDDY_VERTICES,
    start_time: datetime | None = None,
    leg_hours: int = 36,
    swap_hours: int = 12,
    n_legs: int = 6,
    tack_offset_ratio: float = 0.30,
    decay_tau_days: float = 10.0,
    init_wind_heading_deg: float = 10.0,
    sensor_drifts_3asv: tuple[SensorBiasDrift, SensorBiasDrift, SensorBiasDrift] = DEFAULT_CAROUSEL_SENSOR_DRIFT,
    sensor_drifts_4asv: tuple[
        SensorBiasDrift, SensorBiasDrift, SensorBiasDrift, SensorBiasDrift
    ] = DEFAULT_ROVER_4ASV_SENSOR_DRIFT,
) -> tuple[pl.DataFrame, pl.DataFrame, ScenarioMetadata]:
    """Generate hourly single-sensor telemetry for the no-swap Rover Rendezvous benchmark.

    Station-keepers never swap roles or leave station; the last ASV is a full-time rover
    that visits station-keepers periodically (with close symmetric co-location dwells)
    and also traverses the eddy interior and beyond the eddy rim.
    """
    if env_mode not in CAROUSEL_ENV_MODES:
        valid = ", ".join(CAROUSEL_ENV_MODES)
        raise ValueError(f"Unknown env_mode {env_mode!r}; expected one of: {valid}.")
    if bias_mode not in CAROUSEL_BIAS_MODES:
        valid = ", ".join(CAROUSEL_BIAS_MODES)
        raise ValueError(f"Unknown bias_mode {bias_mode!r}; expected one of: {valid}.")
    if rover_mode not in ROVER_BENCHMARK_MODES:
        valid = ", ".join(ROVER_BENCHMARK_MODES)
        raise ValueError(f"Unknown rover_mode {rover_mode!r}; expected one of: {valid}.")
    if leg_hours <= 0:
        raise ValueError(f"leg_hours must be positive, got {leg_hours}.")
    if swap_hours <= 0:
        raise ValueError(f"swap_hours must be positive, got {swap_hours}.")
    if n_legs <= 0:
        raise ValueError(f"n_legs must be positive, got {n_legs}.")
    if tack_offset_ratio < 0.0 or not math.isfinite(tack_offset_ratio):
        raise ValueError(f"tack_offset_ratio must be finite and non-negative, got {tack_offset_ratio}.")
    if decay_tau_days <= 0.0 or not math.isfinite(decay_tau_days):
        raise ValueError(f"decay_tau_days must be finite and positive, got {decay_tau_days}.")

    is_4asv = "4asv" in rover_mode
    n_asvs = 4 if is_4asv else 3
    drifts: tuple[SensorBiasDrift, ...] = sensor_drifts_4asv if is_4asv else sensor_drifts_3asv
    if len(drifts) != n_asvs:
        raise ValueError(f"Expected {n_asvs} sensor_drifts for {rover_mode}, got {len(drifts)}.")

    t0 = _DEFAULT_START if start_time is None else start_time.astimezone(UTC)
    ring_radius_m, _, origin_lat_deg, origin_lon_deg = _carousel_geometry(vertices)
    c_col = _carousel_column_factor()
    psi_0 = c_col * 1e6 * _CAROUSEL_U0_M_S * abs(_CAROUSEL_G_C0_PPM_M)
    tau_decay_sec = decay_tau_days * 86_400.0

    step_hours = leg_hours + swap_hours
    n_hours = n_legs * step_hours
    hours = np.arange(n_hours + 1, dtype=np.float64)
    times_sec = hours * 3600.0
    timestamps = [t0 + timedelta(hours=h) for h in range(n_hours + 1)]

    rad0 = math.radians(init_wind_heading_deg)
    e_par = np.array([math.cos(rad0), math.sin(rad0)], dtype=np.float64)
    e_perp = np.array([-math.sin(rad0), math.cos(rad0)], dtype=np.float64)
    baseline_m = 2.0 * ring_radius_m
    coloc_sep_m = 100.0

    pos_xy = np.empty((n_asvs, n_hours + 1, 2), dtype=np.float64)
    rover_idx = n_asvs - 1

    if not is_4asv:
        # 2 full-time station-keepers (Oshen1 upwind, Oshen2 downwind) + 1 full-time rover (Oshen3)
        anchors = [
            -ring_radius_m * e_par,
            ring_radius_m * e_par,
        ]
        rad_dirs = [-e_par, e_par]
        for sk_i in range(2):
            pos_xy[sk_i, :] = anchors[sk_i]

        for h in range(n_hours + 1):
            if h == n_hours:
                leg_idx = n_legs - 1
                tau_in_step = step_hours
            else:
                leg_idx = h // step_hours
                tau_in_step = h % step_hours
            is_downwind = (leg_idx % 2) == 0
            p_start = anchors[0] if is_downwind else anchors[1]
            p_end = anchors[1] if is_downwind else anchors[0]
            end_dir = rad_dirs[1] if is_downwind else rad_dirs[0]

            if tau_in_step < leg_hours:
                s = float(tau_in_step) / float(leg_hours)
                if is_downwind:
                    pos_xy[rover_idx, h] = (1.0 - s) * p_start + s * p_end
                else:
                    tack_sign = 1.0 if ((leg_idx // 2) % 2 == 0) else -1.0
                    v_profile = 1.0 - abs(2.0 * s - 1.0)
                    pos_xy[rover_idx, h] = (
                        (1.0 - s) * p_start
                        + s * p_end
                        + (tack_sign * v_profile * tack_offset_ratio * baseline_m) * e_perp
                    )
            else:
                pos_xy[rover_idx, h] = _rover_endpoint_dwell_pos(
                    p_end, end_dir, tau_in_step - leg_hours, swap_hours, coloc_sep_m
                )
    else:
        # 3 full-time station-keepers (Oshen1..3 on equilateral triangle) + 1 full-time rover (Oshen4)
        anchors = [
            np.array(
                [
                    ring_radius_m * math.cos(math.radians(i * 120.0)),
                    ring_radius_m * math.sin(math.radians(i * 120.0)),
                ],
                dtype=np.float64,
            )
            for i in range(3)
        ]
        rad_dirs = [a / float(np.linalg.norm(a)) for a in anchors]
        for sk_i in range(3):
            pos_xy[sk_i, :] = anchors[sk_i]

        for h in range(n_hours + 1):
            if h == n_hours:
                leg_idx = n_legs - 1
                tau_in_step = step_hours
            else:
                leg_idx = h // step_hours
                tau_in_step = h % step_hours
            v_start = leg_idx % 3
            v_end = (leg_idx + 1) % 3
            p_start = anchors[v_start]
            p_end = anchors[v_end]

            if tau_in_step < leg_hours:
                s = float(tau_in_step) / float(leg_hours)
                # Alternate passing through eddy interior (even legs) vs rim/beyond-rim arc (odd legs)
                chord_mid = 0.5 * (p_start + p_end)
                out_dir = chord_mid / float(np.linalg.norm(chord_mid))
                v_profile = 1.0 - abs(2.0 * s - 1.0)
                if (leg_idx % 2) == 0:
                    # Dip inward through eddy center
                    pos_xy[rover_idx, h] = (1.0 - s) * p_start + s * p_end - v_profile * chord_mid
                else:
                    # Swing beyond eddy rim (up to ~1.25 * R_ring)
                    pos_xy[rover_idx, h] = (
                        (1.0 - s) * p_start + s * p_end + (v_profile * 0.75 * ring_radius_m) * out_dir
                    )
            else:
                pos_xy[rover_idx, h] = _rover_endpoint_dwell_pos(
                    p_end, rad_dirs[v_end], tau_in_step - leg_hours, swap_hours, coloc_sep_m
                )

    uv_arr = np.array(
        [_carousel_wind_uv(float(h), env_mode, init_heading_deg=init_wind_heading_deg) for h in hours],
        dtype=np.float64,
    )
    u_wind = uv_arr[:, 0]
    v_wind = uv_arr[:, 1]
    speed = np.hypot(u_wind, v_wind)
    psi_true = psi_0 * np.exp(-times_sec / tau_decay_sec)
    grad_scale = -(psi_true * 1e-6) / (c_col * speed * speed)
    gx = grad_scale * u_wind
    gy = grad_scale * v_wind

    apply_bias = bias_mode == "b2_bias_drift"
    parts: list[pl.DataFrame] = []
    for idx in range(n_asvs):
        asv_id = f"Oshen{idx + 1}"
        x_m = pos_xy[idx, :, 0]
        y_m = pos_xy[idx, :, 1]
        lats, lons = local_en_to_latlon(np.column_stack((x_m, y_m)), origin_lat_deg, origin_lon_deg)
        c_true = _CAROUSEL_BASE_CO2_PPM + gx * x_m + gy * y_m
        if apply_bias:
            drift = drifts[idx]
            bias_ppm = drift.static_bias_ppm + drift.linear_drift_ppm_day * (times_sec / 86_400.0)
            c1 = c_true + bias_ppm
        else:
            c1 = c_true

        parts.append(
            pl.DataFrame(
                {
                    "asv_id": [asv_id] * (n_hours + 1),
                    "timestamp": timestamps,
                    "latitude": lats,
                    "longitude": lons,
                    "co2_1": c1,
                    "co2_2": [None] * (n_hours + 1),
                    "u_wind": u_wind,
                    "v_wind": v_wind,
                },
                schema=_ASV_SCHEMA,
            )
        )

    asv_df = pl.concat(parts).sort(["timestamp", "asv_id"])
    met_df = _hourly_met(t0, [_CAROUSEL_MBLH_M] * n_hours)

    t_h = np.arange(n_hours, dtype=np.float64) * 3600.0
    gt_areal = (
        psi_0 * (tau_decay_sec / 3600.0) * (np.exp(-t_h / tau_decay_sec) - np.exp(-(t_h + 3600.0) / tau_decay_sec))
    )
    gt_df = pl.DataFrame(
        {
            "period_start": [t0 + timedelta(hours=h) for h in range(n_hours)],
            "expected_cdrr_tco2_km2_hr": gt_areal,
        },
        schema=_ROVER_GT_SCHEMA,
    )

    meta = ScenarioMetadata(
        name=f"rover_{env_mode}_{bias_mode}_{rover_mode}",
        description=(
            f"No-swap Rover Rendezvous benchmark ({env_mode}, {bias_mode}, {rover_mode}): "
            f"{n_asvs - 1} fixed station-keepers + 1 full-time rover, {n_legs} legs."
        ),
        expected_cdrr_tco2_hr=None,
        expected_error_bars=(ErrorBar.STABLE,) if is_4asv else (ErrorBar.TWO_ASV_EXTRAPOLATED,),
        start_time=t0,
        n_hours=n_hours,
        seed=0,
        ground_truth_hourly=gt_df,
    )
    return asv_df, met_df, meta


def run_rover_rendezvous_bias_benchmark(
    *,
    vertices: Sequence[tuple[float, float]] = ACAPULCO_EDDY_VERTICES,
    leg_hours: int = 36,
    swap_hours: int = 12,
    n_legs: int = 6,
    tack_offset_ratio: float = 0.30,
    decay_tau_days: float = 10.0,
    init_wind_heading_deg: float = 10.0,
    sensor_drifts_3asv: tuple[SensorBiasDrift, SensorBiasDrift, SensorBiasDrift] = DEFAULT_CAROUSEL_SENSOR_DRIFT,
    sensor_drifts_4asv: tuple[
        SensorBiasDrift, SensorBiasDrift, SensorBiasDrift, SensorBiasDrift
    ] = DEFAULT_ROVER_4ASV_SENSOR_DRIFT,
    config: ACPFConfig | None = None,
) -> pl.DataFrame:
    """Run the 2x2x4 no-swap Rover Rendezvous benchmark and compare areal RMSE vs. 3-ASV carousel."""
    base_cfg = ACPFConfig() if config is None else config
    wtt_cfg = replace(base_cfg, flux_method=FluxMethod.WIND_TRAVEL_TIME, startup_backfill_window=None)

    _, tri_area_m2, _, _ = _carousel_geometry(vertices)
    tri_area_km2 = tri_area_m2 * 1e-6
    carousel_df = run_carousel_bias_benchmark(
        vertices=vertices,
        decay_tau_days=decay_tau_days,
        init_wind_heading_deg=init_wind_heading_deg,
        sensor_drifts=sensor_drifts_3asv,
        config=base_cfg,
    )

    carousel_areal_rmse: dict[tuple[str, str, str], float] = {}
    for row in carousel_df.iter_rows(named=True):
        carousel_areal_rmse[(row["env"], row["bias"], row["pos"])] = float(row["rmse_tco2_hr"]) / tri_area_km2

    rows: list[dict[str, object]] = []
    for env_mode in CAROUSEL_ENV_MODES:
        for bias_mode in CAROUSEL_BIAS_MODES:
            p1_rmse = carousel_areal_rmse[(env_mode, bias_mode, "p1_static")]
            p2_rmse = carousel_areal_rmse[(env_mode, bias_mode, "p2_step120")]
            for rover_mode in ROVER_BENCHMARK_MODES:
                asv_df, met_df, meta = generate_rover_benchmark_case(
                    env_mode,
                    bias_mode,
                    rover_mode,
                    vertices=vertices,
                    leg_hours=leg_hours,
                    swap_hours=swap_hours,
                    n_legs=n_legs,
                    tack_offset_ratio=tack_offset_ratio,
                    decay_tau_days=decay_tau_days,
                    init_wind_heading_deg=init_wind_heading_deg,
                    sensor_drifts_3asv=sensor_drifts_3asv,
                    sensor_drifts_4asv=sensor_drifts_4asv,
                )
                assert meta.ground_truth_hourly is not None
                is_4asv = "4asv" in rover_mode
                rover_id = "Oshen4" if is_4asv else "Oshen3"
                sk_ids = ["Oshen1", "Oshen2", "Oshen3"] if is_4asv else ["Oshen1", "Oshen2"]
                run_cfg = replace(wtt_cfg, rover_asv_id=rover_id)

                if "_cal_" in rover_mode:
                    rdv_df = detect_rover_rendezvous(asv_df, rover_id, config=run_cfg)
                    est_drifts = fit_rover_bias_drifts(rdv_df, sk_ids, rover_id, meta.start_time)
                    asv_run = apply_rover_bias_drifts(asv_df, est_drifts, meta.start_time)
                else:
                    asv_run = asv_df

                res = compute_acpf(asv_run, met_df, config=run_cfg)
                est_areal = res.hourly["net_cdrr_tco2_km2_hr"].to_numpy()
                gt_areal = meta.ground_truth_hourly["expected_cdrr_tco2_km2_hr"].to_numpy()
                valid = np.isfinite(est_areal) & np.isfinite(gt_areal)
                diffs = est_areal[valid] - gt_areal[valid]

                gt_sum = float(np.sum(gt_areal[valid]))
                cdr_err_pct = 100.0 * float(np.sum(diffs)) / gt_sum if abs(gt_sum) > 1e-12 else float("nan")
                areal_rmse = float(np.sqrt(np.mean(diffs * diffs))) if diffs.size > 0 else float("nan")
                areal_bias = float(np.mean(diffs)) if diffs.size > 0 else float("nan")

                bars = res.hourly["error_bar"].to_list()
                n_hull = sum(b == ErrorBar.STABLE.value for b in bars)
                n_diam = sum(b == ErrorBar.TWO_ASV_EXTRAPOLATED.value for b in bars)

                rows.append(
                    {
                        "env": env_mode,
                        "bias": bias_mode,
                        "pos": rover_mode,
                        "cdr_err_pct": cdr_err_pct,
                        "areal_rmse_tco2_km2_hr": areal_rmse,
                        "areal_mean_bias_tco2_km2_hr": areal_bias,
                        "rmse_vs_p1_ratio": areal_rmse / p1_rmse if p1_rmse > 1e-12 else float("nan"),
                        "rmse_vs_p2_ratio": areal_rmse / p2_rmse if p2_rmse > 1e-12 else float("nan"),
                        "valid_hours": int(np.count_nonzero(valid)),
                        "n_rendezvous": res.rendezvous.height,
                        "hull_3asv_hours": n_hull,
                        "diamond_2asv_hours": n_diam,
                    }
                )

    return pl.DataFrame(rows, schema=_ROVER_BENCHMARK_SCHEMA)
