# noinspection GrazieStyle
"""Stage 3: Multi-period ACPF orchestration, cross-period flux estimation, QA classification, and window summaries.

Mirrors Section 6 of ``doc/acpf_math.md``:

Lagrangian Wind-Travel-Time Streamtube Estimator (Section 6.1, Default)
-----------------------------------------------------------------------
- Delegated to ``lagrangian.compute_lagrangian_flux_series``; computes
  ``net_cdrr_tco2_hr`` and ``net_cdrr_tco2_km2_hr`` across downwind streamtubes
  using 100% perimeter-ASV curved back-trajectories and strict warm-up vs.
  per-period-only startup backfill.

Eulerian Column Storage Estimator (Section 6.2, Benchmark / Optional)
---------------------------------------------------------------------
- ``Phi_stor,k = -gamma_unit * kappa_CO2,k * A_hull,k * H_eff,k * (d c_bar_box / dt)_k``
- ``Phi_net,k  = Phi_lat,k + Phi_stor,k``
- ``psi_net,k  = Phi_net,k / (A_hull,k * 1e-6)``
- ``(d c_bar_box / dt)_k`` uses a 2nd-order centered difference inside contiguous
  valid runs (including wind-aligned ``TWO_ASV_EXTRAPOLATED`` diamond periods
  whose ``Phi_lat,k`` is finite), one-sided forward/backward differences at run
  endpoints, and ``NaN`` for isolated valid periods.

Inter-Period Stability & Ordered ErrorBar Precedence (Section 6.5)
------------------------------------------------------------------
- Circular wrap-safe wind shift:
  ``Delta_theta_w,k = atan2(sin(theta_k - theta_{k-1}), cos(theta_k - theta_{k-1}))``
- Relative wind speed change: ``(s_poly,k - s_poly,k-1) / s_poly,k``
- Relative MBLH change: ``(H_MBL,k - H_MBL,k-1) / H_MBL,k``
- Worst-severity precedence via ordered ``ErrorBar``:
  ``STABLE < UNSTABLE_WIND_OR_MBLH < CO2_SENSOR_DISCREPANCY < TWO_ASV_EXTRAPOLATED < INSUFFICIENT_ASVS``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta

import numpy as np
import polars as pl
from numpy.typing import NDArray

from perimeter_flux.config import (
    DEFAULT_TIME_INTERVAL,
    ERROR_BAR_DTYPE,
    KG_PER_S_TO_T_PER_HR,
    MIN_WIND_SPEED_EPS,
    ACPFConfig,
    ErrorBar,
    FluxMethod,
    WindMode,
    resolve_rover_asv_id,
)
from perimeter_flux.flux import (
    ASVObservation,
    PeriodFluxResult,
    co2_mass_per_ppm_kg_m3,
    compute_period_flux,
)
from perimeter_flux.geodesy import project_latlon_to_fixed_en
from perimeter_flux.lagrangian import LagrangianEdgeOutput, compute_lagrangian_flux_series
from perimeter_flux.rendezvous import RENDEZVOUS_SCHEMA, detect_rover_rendezvous
from perimeter_flux.resample import resample_asv_telemetry, resample_met_series

_DEFAULT_CONFIG = ACPFConfig()

_HOURLY_SCHEMA = pl.Schema(
    {
        "period_start": pl.Datetime("us", "UTC"),
        "lateral_cdrr_tco2_hr": pl.Float64,
        "storage_flux_tco2_hr": pl.Float64,
        "net_cdrr_tco2_hr": pl.Float64,
        "lateral_cdrr_tco2_km2_hr": pl.Float64,
        "net_cdrr_tco2_km2_hr": pl.Float64,
        "mean_transit_hours": pl.Float64,
        "max_transit_hours": pl.Float64,
        "is_startup_backfilled": pl.Boolean,
        "error_bar": ERROR_BAR_DTYPE,
        "n_asvs_total": pl.Int64,
        "n_asvs_hull": pl.Int64,
        "hull_start_asv_id": pl.String,
        "hull_area_km2": pl.Float64,
        "hull_perimeter_km": pl.Float64,
        "hull_compactness": pl.Float64,
        "mblh_m": pl.Float64,
        "effective_mblh_m": pl.Float64,
        "t_air_k": pl.Float64,
        "p_atm_pa": pl.Float64,
        "box_mean_co2_ppm": pl.Float64,
        "co2_ref_ppm": pl.Float64,
        "mean_wind_u": pl.Float64,
        "mean_wind_v": pl.Float64,
        "mean_wind_speed_m_s": pl.Float64,
        "wind_divergence_m2_s": pl.Float64,
        "wind_constancy_min": pl.Float64,
        "wind_dir_delta_deg": pl.Float64,
        "wind_speed_rel_delta": pl.Float64,
        "mblh_rel_delta": pl.Float64,
        "max_co2_sensor_diff_ppm": pl.Float64,
        "n_co2_flagged_asvs": pl.Int64,
        "max_asv_drift_speed_m_s": pl.Float64,
    }
)
"""Schema for ``ACPFResult.hourly`` (one row per discrete aggregation period ``[t_k, t_k + dt)``).

Fields:
    period_start (Datetime[us, UTC]): Start timestamp of the aggregation period.
    lateral_cdrr_tco2_hr (Float64): Horizontal perimeter-flux CDRR before column storage [tCO2 hr^-1; + = ocean uptake].
    storage_flux_tco2_hr (Float64): Eulerian column storage flux (``COLUMN_STORAGE`` mode only; NaN in WTT) [tCO2 hr^-1].
    net_cdrr_tco2_hr (Float64): Net surface CDRR via configured ``FluxMethod`` [tCO2 hr^-1; + = ocean uptake].
    lateral_cdrr_tco2_km2_hr (Float64): Areal lateral CDRR per unit enclosed hull area [tCO2 km^-2 hr^-1].
    net_cdrr_tco2_km2_hr (Float64): Areal net surface CDRR per unit enclosed hull area [tCO2 km^-2 hr^-1].
    mean_transit_hours (Float64): Flux-weighted mean Lagrangian parcel wind-travel time across downwind streamtubes [hr].
    max_transit_hours (Float64): Maximum parcel back-trajectory wind-travel time in the period [hr].
    is_startup_backfilled (Boolean): True if any streamtube used early-mission startup backfill instead of upwind hull entry [bool].
    error_bar (Enum[ErrorBar]): Worst-severity ordered QA classification for the period [categorical].
    n_asvs_total (Int64): Count of real valid station-keeper ASVs in the period [count].
    n_asvs_hull (Int64): Count of perimeter hull vertices (4 with 2 ``*`` pseudo-ASVs under diamond extrapolation) [count].
    hull_start_asv_id (String): Alphabetically smallest real ``asv_id`` on the CCW hull (vertex 0) [identifier].
    hull_area_km2 (Float64): Enclosed 2D convex-hull (or extrapolated diamond) area [km^2].
    hull_perimeter_km (Float64): Total CCW hull perimeter length [km].
    hull_compactness (Float64): Polsby-Popper isoperimetric quotient ``4*pi*A / L^2`` in (0, 1] [dimensionless].
    mblh_m (Float64): Marine Boundary Layer Height input for the period [m].
    effective_mblh_m (Float64): Hydrostatic density-weighted effective MBL column height ``H_eff`` [m].
    t_air_k (Float64): Near-surface air temperature [K].
    p_atm_pa (Float64): Surface barometric pressure [Pa].
    box_mean_co2_ppm (Float64): Spatial arithmetic mean dry-air CO2 across valid station-keepers [ppm].
    co2_ref_ppm (Float64): Reference hull-mean background dry-air CO2 subtracted before edge flux multiplication [ppm].
    mean_wind_u (Float64): Polygon-mean eastward wind velocity component (flow toward East) [m s^-1].
    mean_wind_v (Float64): Polygon-mean northward wind velocity component (flow toward North) [m s^-1].
    mean_wind_speed_m_s (Float64): Magnitude of the polygon-mean wind vector ``hypot(mean_wind_u, mean_wind_v)`` [m s^-1].
    wind_divergence_m2_s (Float64): Discrete horizontal wind divergence around the hull using local edge winds [m^2 s^-1].
    wind_constancy_min (Float64): Minimum intra-period wind vector constancy ``||w_bar||_2 / s_bar`` across ASVs [dimensionless, 0..1].
    wind_dir_delta_deg (Float64): Wrap-safe inter-period wind heading shift from period ``k-1`` to ``k`` in (-180, 180] [deg].
    wind_speed_rel_delta (Float64): Relative inter-period wind speed change ``(s_k - s_{k-1}) / s_k`` [dimensionless fraction].
    mblh_rel_delta (Float64): Relative inter-period MBLH change ``(H_k - H_{k-1}) / H_k`` [dimensionless fraction].
    max_co2_sensor_diff_ppm (Float64): Maximum absolute dual-sensor CO2 discrepancy ``|co2_1 - co2_2|`` across ASVs [ppm].
    n_co2_flagged_asvs (Int64): Count of ASVs exceeding ``max_co2_sensor_diff_ppm`` [count].
    max_asv_drift_speed_m_s (Float64): Maximum inter-period horizontal ground/drift speed across station-keepers [m s^-1].
"""

_EDGES_SCHEMA = pl.Schema(
    {
        "period_start": pl.Datetime("us", "UTC"),
        "edge_idx": pl.Int64,
        "start_asv_id": pl.String,
        "end_asv_id": pl.String,
        "x1_km": pl.Float64,
        "y1_km": pl.Float64,
        "x2_km": pl.Float64,
        "y2_km": pl.Float64,
        "mid_x_km": pl.Float64,
        "mid_y_km": pl.Float64,
        "normal_x": pl.Float64,
        "normal_y": pl.Float64,
        "edge_length_km": pl.Float64,
        "edge_co2_ppm": pl.Float64,
        "edge_co2_anomaly_ppm": pl.Float64,
        "edge_wind_u": pl.Float64,
        "edge_wind_v": pl.Float64,
        "wind_dot_normal_m_s": pl.Float64,
        "edge_outward_flux_tco2_hr": pl.Float64,
        "lagrangian_cdrr_tco2_hr": pl.Float64,
        "edge_mean_transit_hours": pl.Float64,
        "edge_upwind_co2_ppm": pl.Float64,
    }
)
"""Schema for ``ACPFResult.edges`` (one row per CCW hull edge per period).

Fields:
    period_start (Datetime[us, UTC]): Start timestamp of the aggregation period.
    edge_idx (Int64): Zero-based CCW edge index from ``hull_start_asv_id`` [index].
    start_asv_id (String): Identifier of the edge start vertex (``*`` prefix for pseudo-ASVs) [identifier].
    end_asv_id (String): Identifier of the edge end vertex (``*`` prefix for pseudo-ASVs) [identifier].
    x1_km (Float64): Edge start local East coordinate relative to period ENU origin [km].
    y1_km (Float64): Edge start local North coordinate relative to period ENU origin [km].
    x2_km (Float64): Edge end local East coordinate relative to period ENU origin [km].
    y2_km (Float64): Edge end local North coordinate relative to period ENU origin [km].
    mid_x_km (Float64): Edge midpoint local East coordinate [km].
    mid_y_km (Float64): Edge midpoint local North coordinate [km].
    normal_x (Float64): East component of the outward-pointing unit normal vector [dimensionless].
    normal_y (Float64): North component of the outward-pointing unit normal vector [dimensionless].
    edge_length_km (Float64): Euclidean length of the hull edge [km].
    edge_co2_ppm (Float64): Mean dry-air CO2 mole fraction along the edge [ppm].
    edge_co2_anomaly_ppm (Float64): Edge CO2 minus period reference ``co2_ref_ppm`` [ppm].
    edge_wind_u (Float64): Effective eastward wind component on the edge (selected by ``WindMode``) [m s^-1].
    edge_wind_v (Float64): Effective northward wind component on the edge (selected by ``WindMode``) [m s^-1].
    wind_dot_normal_m_s (Float64): Outward normal wind projection ``w_e . n_e`` (+ = downwind outflow) [m s^-1].
    edge_outward_flux_tco2_hr (Float64): Outward lateral CO2 mass flux across the edge (+ = leaving polygon) [tCO2 hr^-1].
    lagrangian_cdrr_tco2_hr (Float64): Edge Lagrangian WTT drawdown CDRR contribution (NaN on upwind edges) [tCO2 hr^-1].
    edge_mean_transit_hours (Float64): Flux-weighted mean parcel wind-travel time exiting this edge [hr].
    edge_upwind_co2_ppm (Float64): Flux-weighted mean upwind hull-entry dry-air CO2 paired with this edge [ppm].
"""

_ALIGNED_ASVS_SCHEMA = pl.Schema(
    {
        "period_start": pl.Datetime("us", "UTC"),
        "asv_id": pl.String,
        "latitude": pl.Float64,
        "longitude": pl.Float64,
        "x_km": pl.Float64,
        "y_km": pl.Float64,
        "on_hull": pl.Boolean,
        "is_rover": pl.Boolean,
        "co2_1": pl.Float64,
        "co2_2": pl.Float64,
        "co2_ppm": pl.Float64,
        "co2_sensor_diff_ppm": pl.Float64,
        "co2_sensor_flagged": pl.Boolean,
        "u_wind": pl.Float64,
        "v_wind": pl.Float64,
        "wind_constancy": pl.Float64,
        "asv_drift_speed_m_s": pl.Float64,
    }
)
"""Schema for ``ACPFResult.aligned_asvs`` (per-period station-keepers, pseudo-ASVs, and optional rover).

Fields:
    period_start (Datetime[us, UTC]): Start timestamp of the aggregation period.
    asv_id (String): Platform identifier (``*`` prefix marks extrapolated diamond pseudo-ASVs) [identifier].
    latitude (Float64): Period-averaged geodetic latitude (North positive) [deg].
    longitude (Float64): Period-averaged geodetic longitude (East positive) [deg].
    x_km (Float64): Local East coordinate relative to the period's station-keeper ENU origin [km].
    y_km (Float64): Local North coordinate relative to the period's station-keeper ENU origin [km].
    on_hull (Boolean): True if this ASV is a vertex of the period's perimeter polygon [bool].
    is_rover (Boolean): True if this row is the excluded full-time rover ASV [bool].
    co2_1 (Float64): Period-averaged dry-air CO2 mole fraction from sensor 1 [ppm].
    co2_2 (Float64): Period-averaged dry-air CO2 mole fraction from optional sensor 2 (NaN if absent) [ppm].
    co2_ppm (Float64): Reconciled dry-air CO2 mole fraction (mean when both sensors finite) [ppm].
    co2_sensor_diff_ppm (Float64): Absolute dual-sensor discrepancy ``|co2_1 - co2_2|`` (NaN for single sensor) [ppm].
    co2_sensor_flagged (Boolean): True if ``co2_sensor_diff_ppm > max_co2_sensor_diff_ppm`` [bool].
    u_wind (Float64): Period-averaged eastward wind velocity component (flow toward East) [m s^-1].
    v_wind (Float64): Period-averaged northward wind velocity component (flow toward North) [m s^-1].
    wind_constancy (Float64): Intra-period wind vector constancy ``||w_bar||_2 / s_bar`` [dimensionless, 0..1].
    asv_drift_speed_m_s (Float64): Inter-period horizontal ground/drift speed between adjacent periods [m s^-1].
"""

_TOTALS_SCHEMA = pl.Schema(
    {
        "start_time": pl.Datetime("us", "UTC"),
        "end_time": pl.Datetime("us", "UTC"),
        "n_periods_total": pl.Int64,
        "n_periods_valid": pl.Int64,
        "total_duration_hours": pl.Float64,
        "valid_duration_hours": pl.Float64,
        "coverage_pct": pl.Float64,
        "measured_cdr_tco2": pl.Float64,
        "measured_cdr_tco2_km2": pl.Float64,
        "duration_scaled_cdr_tco2": pl.Float64,
        "duration_scaled_cdr_tco2_km2": pl.Float64,
        "mean_net_cdrr_tco2_hr": pl.Float64,
        "mean_net_cdrr_tco2_km2_hr": pl.Float64,
        "mean_hull_area_km2": pl.Float64,
        "n_stable_periods": pl.Int64,
        "n_two_asv_extrapolated_periods": pl.Int64,
        "n_rendezvous": pl.Int64,
        "max_error_bar": pl.String,
    }
)
"""Schema for the 1-row campaign summary DataFrame returned by ``summarize_acpf_totals``.

Fields:
    start_time (Datetime[us, UTC]): Start of the first period in the campaign.
    end_time (Datetime[us, UTC]): End of the last period (``last period_start + time_interval``).
    n_periods_total (Int64): Total number of aggregation periods [count].
    n_periods_valid (Int64): Count of periods passing ``error_bar <= max_error_bar`` with finite net CDRR [count].
    total_duration_hours (Float64): Total campaign span ``n_periods_total * dt`` [hr].
    valid_duration_hours (Float64): Cumulative valid measurement duration ``n_periods_valid * dt`` [hr].
    coverage_pct (Float64): Percentage of periods with valid net CDRR [percent, 0..100].
    measured_cdr_tco2 (Float64): Strict cumulative CDR summed over valid periods only [tCO2].
    measured_cdr_tco2_km2 (Float64): Strict cumulative areal CDR summed over valid periods only [tCO2 km^-2].
    duration_scaled_cdr_tco2 (Float64): Mean valid net CDRR multiplied by ``total_duration_hours`` [tCO2].
    duration_scaled_cdr_tco2_km2 (Float64): Mean valid areal net CDRR multiplied by ``total_duration_hours`` [tCO2 km^-2].
    mean_net_cdrr_tco2_hr (Float64): Arithmetic mean net CDRR across valid periods [tCO2 hr^-1].
    mean_net_cdrr_tco2_km2_hr (Float64): Arithmetic mean areal net CDRR across valid periods [tCO2 km^-2 hr^-1].
    mean_hull_area_km2 (Float64): Mean finite enclosed hull area across all periods [km^2].
    n_stable_periods (Int64): Count of periods classified ``ErrorBar.STABLE`` [count].
    n_two_asv_extrapolated_periods (Int64): Count of periods classified ``ErrorBar.TWO_ASV_EXTRAPOLATED`` [count].
    n_rendezvous (Int64): Count of detected rover rendezvous intervals [count].
    max_error_bar (String): Maximum ``ErrorBar`` value allowed in valid totals [enum string].
"""

_WINDOW_SUMMARY_SCHEMA = pl.Schema(
    {
        "period_start": pl.Datetime("us", "UTC"),
        "n_periods_total": pl.Int64,
        "n_periods_valid": pl.Int64,
        "mean_lateral_cdrr_tco2_hr": pl.Float64,
        "mean_storage_flux_tco2_hr": pl.Float64,
        "mean_net_cdrr_tco2_hr": pl.Float64,
        "mean_net_cdrr_tco2_km2_hr": pl.Float64,
        "worst_error_bar": ERROR_BAR_DTYPE,
    }
)
"""Schema for the trailing rolling-window summary DataFrame returned by ``summarize_window``.

Fields:
    period_start (Datetime[us, UTC]): Trailing window end-period start timestamp.
    n_periods_total (Int64): Total periods inside the trailing window ``(t - window_duration, t]`` [count].
    n_periods_valid (Int64): Valid periods meeting ``error_bar <= max_error_bar`` with finite lateral flux [count].
    mean_lateral_cdrr_tco2_hr (Float64): Mean lateral CDRR across valid window periods [tCO2 hr^-1].
    mean_storage_flux_tco2_hr (Float64): Mean Eulerian storage flux across valid window periods [tCO2 hr^-1].
    mean_net_cdrr_tco2_hr (Float64): Mean net surface CDRR across valid window periods [tCO2 hr^-1].
    mean_net_cdrr_tco2_km2_hr (Float64): Mean areal net surface CDRR across valid window periods [tCO2 km^-2 hr^-1].
    worst_error_bar (Enum[ErrorBar]): Worst-severity ``ErrorBar`` across all periods in the window [categorical].
"""


_METRICS_SCHEMA = pl.Schema(
    {
        "scope": pl.String,
        "method": pl.String,
        "n_hours": pl.Int64,
        "n_valid_hours": pl.Int64,
        "n_backfilled_hours": pl.Int64,
        "total_cdrr_tco2": pl.Float64,
        "ground_truth_total_tco2": pl.Float64,
        "total_cdr_error_tco2": pl.Float64,
        "total_cdr_error_pct": pl.Float64,
        "rmse_tco2_hr": pl.Float64,
        "mae_tco2_hr": pl.Float64,
        "mean_bias_tco2_hr": pl.Float64,
    }
)
"""Schema for ``MethodComparisonResult.metrics_df`` returned by ``compare_flux_methods``.

Fields:
    scope (String): Evaluation window scope (``"post_warmup"`` or ``"full_duration"``) [label].
    method (String): Estimator label (``"wind_travel_time"``, ``"wind_travel_time_backfill"``, ``"column_storage"``, ``"lateral_only"``) [label].
    n_hours (Int64): Total hours in the evaluation scope [hr / count].
    n_valid_hours (Int64): Hours with finite estimated CDRR in scope [hr / count].
    n_backfilled_hours (Int64): Hours using startup backfill in scope [hr / count].
    total_cdrr_tco2 (Float64): Scope-scaled cumulative estimated CDR [tCO2].
    ground_truth_total_tco2 (Float64): Scope-scaled cumulative ground-truth CDR (NaN if omitted) [tCO2].
    total_cdr_error_tco2 (Float64): Cumulative CDR error (estimated minus ground truth) [tCO2].
    total_cdr_error_pct (Float64): Relative cumulative CDR error [percent].
    rmse_tco2_hr (Float64): Root-mean-square error of hourly CDRR vs. ground truth [tCO2 hr^-1].
    mae_tco2_hr (Float64): Mean absolute error of hourly CDRR vs. ground truth [tCO2 hr^-1].
    mean_bias_tco2_hr (Float64): Mean signed error (estimated minus ground truth) [tCO2 hr^-1].
"""


@dataclass(frozen=True, slots=True)
class ACPFResult:
    """Multi-period ACPF output bundle of flat, Altair-ready Polars DataFrames."""

    hourly: pl.DataFrame
    """Per-period flux, geometry, meteorology, and QA table (schema: ``_HOURLY_SCHEMA``)."""
    edges: pl.DataFrame
    """Per-period CCW convex-hull edge geometry, wind, and flux table (schema: ``_EDGES_SCHEMA``)."""
    aligned_asvs: pl.DataFrame
    """Per-period aligned station-keepers, pseudo-ASVs, and optional rover (schema: ``_ALIGNED_ASVS_SCHEMA``)."""
    rendezvous: pl.DataFrame = field(default_factory=lambda: pl.DataFrame(schema=RENDEZVOUS_SCHEMA))
    """Detected rover-to-station-keeper rendezvous intervals (schema: ``RENDEZVOUS_SCHEMA``)."""
    rover_asv_id: str | None = None
    """Resolved full-time rover ``asv_id``, or ``None`` when no rover is configured."""


@dataclass(frozen=True, slots=True)
class MethodBenchmarkMetrics:
    """Summary accuracy and cumulative CDR metrics for one method and scope."""

    scope: str
    """Evaluation window scope (``"post_warmup"`` or ``"full_duration"``)."""
    method: str
    """Flux estimator label."""
    n_hours: int
    """Total hours in the evaluation scope [hr / count]."""
    n_valid_hours: int
    """Hours with finite estimated CDRR in scope [hr / count]."""
    n_backfilled_hours: int
    """Hours using startup backfill in scope [hr / count]."""
    total_cdrr_tco2: float
    """Scope-scaled cumulative estimated CDR [tCO2]."""
    ground_truth_total_tco2: float
    """Scope-scaled cumulative ground-truth CDR [tCO2]."""
    total_cdr_error_tco2: float
    """Cumulative CDR error (estimated minus ground truth) [tCO2]."""
    total_cdr_error_pct: float
    """Relative cumulative CDR error [percent]."""
    rmse_tco2_hr: float
    """Root-mean-square error of hourly CDRR vs. ground truth [tCO2 hr^-1]."""
    mae_tco2_hr: float
    """Mean absolute error of hourly CDRR vs. ground truth [tCO2 hr^-1]."""
    mean_bias_tco2_hr: float
    """Mean signed error (estimated minus ground truth) [tCO2 hr^-1]."""


@dataclass(frozen=True, slots=True)
class MethodComparisonResult:
    """Side-by-side comparison of strict WTT, backfilled WTT, and column-storage ACPF."""

    wtt_strict: ACPFResult
    """ACPF result using ``FluxMethod.WIND_TRAVEL_TIME`` with strict warm-up."""
    wtt_backfill: ACPFResult
    """ACPF result using ``FluxMethod.WIND_TRAVEL_TIME`` with startup backfill enabled."""
    column_storage: ACPFResult
    """ACPF result using ``FluxMethod.COLUMN_STORAGE``."""
    ground_truth: pl.DataFrame | None
    """Optional hourly ground-truth DataFrame aligned on ``period_start`` (``expected_cdrr_tco2_hr`` [tCO2 hr^-1])."""
    metrics_df: pl.DataFrame
    """Scope-by-method accuracy and cumulative CDR comparison table (schema: ``_METRICS_SCHEMA``)."""


def _normalize_ts_col(df: pl.DataFrame, col: str) -> pl.DataFrame:
    dtype = df.schema[col]
    if not isinstance(dtype, pl.Datetime):
        raise TypeError(f"Column '{col}' must be Datetime, got {dtype}.")
    if dtype.time_zone is None:
        expr = pl.col(col).cast(pl.Datetime("us")).dt.replace_time_zone("UTC")
    else:
        expr = pl.col(col).dt.convert_time_zone("UTC").cast(pl.Datetime("us", "UTC"))
    return df.with_columns(expr.alias(col))


def _empty_result() -> ACPFResult:
    return ACPFResult(
        hourly=pl.DataFrame(schema=_HOURLY_SCHEMA),
        edges=pl.DataFrame(schema=_EDGES_SCHEMA),
        aligned_asvs=pl.DataFrame(schema=_ALIGNED_ASVS_SCHEMA),
        rendezvous=pl.DataFrame(schema=RENDEZVOUS_SCHEMA),
        rover_asv_id=None,
    )


def _build_default_met_frame(grid: pl.Series, config: ACPFConfig) -> pl.DataFrame:
    """Build a constant meteorological DataFrame at ``grid`` from ``ACPFConfig`` defaults."""
    n = grid.len()
    return pl.DataFrame(
        {
            "period_start": grid,
            "mblh_m": [config.default_mblh_m] * n,
            "t_air_k": [config.default_t_air_k] * n,
            "p_atm_pa": [config.default_p_atm_pa] * n,
        },
        schema=pl.Schema(
            {
                "period_start": pl.Datetime("us", "UTC"),
                "mblh_m": pl.Float64,
                "t_air_k": pl.Float64,
                "p_atm_pa": pl.Float64,
            }
        ),
    )


def _project_rover_aligned_rows(
    rover_aligned: pl.DataFrame,
    origins_by_period: dict[datetime, tuple[float, float]],
    config: ACPFConfig,
) -> pl.DataFrame:
    """Reconcile rover CO2 and project rover lat/lon into each period's station-keeper ENU frame."""
    if rover_aligned.height == 0:
        return pl.DataFrame(schema=_ALIGNED_ASVS_SCHEMA)

    rows: list[dict[str, object]] = []
    for row in rover_aligned.iter_rows(named=True):
        ts = row["period_start"]
        lat = _float_or_nan(row.get("latitude"))
        lon = _float_or_nan(row.get("longitude"))
        origin = origins_by_period.get(ts)
        if origin is not None and math.isfinite(lat) and math.isfinite(lon) and all(math.isfinite(v) for v in origin):
            xy_m = project_latlon_to_fixed_en([lat], [lon], origin[0], origin[1])
            x_km = float(xy_m[0, 0]) * 1e-3
            y_km = float(xy_m[0, 1]) * 1e-3
        else:
            x_km = float("nan")
            y_km = float("nan")

        c1 = _float_or_nan(row.get("co2_1"))
        c2 = _float_or_nan(row.get("co2_2"))
        c1_ok = math.isfinite(c1)
        c2_ok = math.isfinite(c2)
        if c1_ok and c2_ok:
            c_ppm = 0.5 * (c1 + c2)
            diff_ppm = abs(c1 - c2)
            flagged = diff_ppm > config.max_co2_sensor_diff_ppm
        elif c1_ok:
            c_ppm = c1
            diff_ppm = float("nan")
            flagged = False
        elif c2_ok:
            c_ppm = c2
            diff_ppm = float("nan")
            flagged = False
        else:
            c_ppm = float("nan")
            diff_ppm = float("nan")
            flagged = False

        rows.append(
            {
                "period_start": ts,
                "asv_id": str(row["asv_id"]),
                "latitude": lat,
                "longitude": lon,
                "x_km": x_km,
                "y_km": y_km,
                "on_hull": False,
                "is_rover": True,
                "co2_1": c1,
                "co2_2": c2,
                "co2_ppm": c_ppm,
                "co2_sensor_diff_ppm": diff_ppm,
                "co2_sensor_flagged": flagged,
                "u_wind": _float_or_nan(row.get("u_wind")),
                "v_wind": _float_or_nan(row.get("v_wind")),
                "wind_constancy": _float_or_nan(row.get("wind_constancy")),
                "asv_drift_speed_m_s": _float_or_nan(row.get("asv_drift_speed_m_s")),
            }
        )
    return pl.DataFrame(rows, schema=_ALIGNED_ASVS_SCHEMA)


def _infer_period_starts(asv_telemetry: pl.DataFrame, config: ACPFConfig) -> pl.Series:
    """Build a uniform UTC period_start grid covering the observed telemetry span."""
    if asv_telemetry.height == 0:
        return pl.Series("period_start", [], dtype=pl.Datetime("us", "UTC"))

    ts_utc = _normalize_ts_col(asv_telemetry.select("timestamp"), "timestamp")["timestamp"]
    epochs_us = ts_utc.dt.epoch("us").drop_nulls()
    if epochs_us.len() == 0:
        return pl.Series("period_start", [], dtype=pl.Datetime("us", "UTC"))

    epochs_arr = epochs_us.to_numpy()
    min_us = int(epochs_arr.min())
    max_us = int(epochs_arr.max())
    dt_us = round(config.time_interval.total_seconds() * 1_000_000)

    # Align grid lines to exact UTC multiples of dt_us fully inside [min_us, max_us]
    first_us = -(-min_us // dt_us) * dt_us
    last_end_us = (max_us // dt_us) * dt_us
    if last_end_us - first_us < dt_us:
        return pl.Series("period_start", [], dtype=pl.Datetime("us", "UTC"))

    return pl.Series("period_start", range(first_us, last_end_us, dt_us), dtype=pl.Int64).cast(pl.Datetime("us", "UTC"))


def _opt_float(val: object) -> float | None:
    if not isinstance(val, (int, float)):
        return None
    f = float(val)
    return None if math.isnan(f) else f


def _float_or_nan(val: object) -> float:
    return float(val) if isinstance(val, (int, float)) else float("nan")


def _compute_acpf_from_aligned_with_origins(
    aligned_asvs: pl.DataFrame,
    aligned_met: pl.DataFrame,
    *,
    config: ACPFConfig = _DEFAULT_CONFIG,
) -> tuple[ACPFResult, dict[datetime, tuple[float, float]]]:
    """Run Stages 2 and 3 on already period-aligned tables and also return per-period ENU origins."""
    if aligned_asvs.height == 0 and aligned_met.height == 0:
        return _empty_result(), {}

    asv_df = _normalize_ts_col(aligned_asvs, "period_start") if aligned_asvs.height > 0 else aligned_asvs
    met_df = _normalize_ts_col(aligned_met, "period_start") if aligned_met.height > 0 else aligned_met

    period_series_parts: list[pl.Series] = []
    if met_df.height > 0:
        period_series_parts.append(met_df["period_start"])
    if asv_df.height > 0:
        period_series_parts.append(asv_df["period_start"])
    periods_series = pl.concat(period_series_parts).unique().sort()
    periods_list: list[datetime] = periods_series.to_list()
    n_periods = len(periods_list)
    if n_periods == 0:
        return _empty_result(), {}

    periods_us = periods_series.dt.epoch("us").to_numpy()
    dt_sec = config.time_interval.total_seconds()
    dt_us = round(dt_sec * 1_000_000)

    # Index met rows by period_start
    met_by_period: dict[datetime, dict[str, object]] = {}
    if met_df.height > 0:
        for row in met_df.iter_rows(named=True):
            met_by_period[row["period_start"]] = row

    # Group aligned ASV observations by period_start
    has_constancy = "wind_constancy" in asv_df.columns
    has_drift = "asv_drift_speed_m_s" in asv_df.columns
    obs_by_period: dict[datetime, list[ASVObservation]] = {ts: [] for ts in periods_list}
    if asv_df.height > 0:
        for row in asv_df.iter_rows(named=True):
            constancy_val = row["wind_constancy"] if has_constancy else 1.0
            drift_val = row["asv_drift_speed_m_s"] if has_drift else float("nan")
            obs_by_period[row["period_start"]].append(
                ASVObservation(
                    asv_id=str(row["asv_id"]),
                    latitude=float(row["latitude"]) if row["latitude"] is not None else float("nan"),
                    longitude=float(row["longitude"]) if row["longitude"] is not None else float("nan"),
                    u_wind=float(row["u_wind"]) if row["u_wind"] is not None else float("nan"),
                    v_wind=float(row["v_wind"]) if row["v_wind"] is not None else float("nan"),
                    co2_1=_opt_float(row["co2_1"]),
                    co2_2=_opt_float(row["co2_2"]),
                    wind_constancy=float(constancy_val) if constancy_val is not None else float("nan"),
                    asv_drift_speed_m_s=float(drift_val) if drift_val is not None else float("nan"),
                )
            )

    # Evaluate Stage 2 per period
    stage2_results: list[PeriodFluxResult] = []
    ext_winds: list[tuple[float, float] | None] = []
    for ts in periods_list:
        met = met_by_period.get(ts)
        if met is None:
            mblh_val = float("nan")
            t_air_val = None
            p_atm_val = None
            ext_wind = (float("nan"), float("nan")) if config.wind_mode is WindMode.EXTERNAL else None
        else:
            mblh_val = _float_or_nan(met.get("mblh_m"))
            t_air_val = _opt_float(met.get("t_air_k"))
            p_atm_val = _opt_float(met.get("p_atm_pa"))
            if config.wind_mode is WindMode.EXTERNAL:
                ext_wind = (
                    _float_or_nan(met.get("u_wind_ext")),
                    _float_or_nan(met.get("v_wind_ext")),
                )
            else:
                ext_wind = None

        ext_winds.append(ext_wind)
        stage2_results.append(
            compute_period_flux(
                obs_by_period[ts],
                mblh_m=mblh_val,
                config=config,
                t_air_k=t_air_val,
                p_atm_pa=p_atm_val,
                external_wind=ext_wind,
            )
        )

    # Stage 3A: Inter-period wind & MBLH stability deltas + ordered ErrorBar precedence
    nan = float("nan")
    wind_dir_delta_deg = np.full(n_periods, nan, dtype=np.float64)
    wind_speed_rel_delta = np.full(n_periods, nan, dtype=np.float64)
    mblh_rel_delta = np.full(n_periods, nan, dtype=np.float64)
    final_error_bars: list[ErrorBar] = [r.error_bar for r in stage2_results]
    period_unstable: list[bool] = [r.error_bar is ErrorBar.UNSTABLE_WIND_OR_MBLH for r in stage2_results]

    for k in range(1, n_periods):
        if int(periods_us[k] - periods_us[k - 1]) != dt_us:
            continue
        prev_r = stage2_results[k - 1]
        curr_r = stage2_results[k]
        unstable = False

        # Circular wrap-safe wind heading delta (-180, 180] deg
        if (
            math.isfinite(curr_r.mean_wind_speed_m_s)
            and math.isfinite(prev_r.mean_wind_speed_m_s)
            and curr_r.mean_wind_speed_m_s > MIN_WIND_SPEED_EPS
            and prev_r.mean_wind_speed_m_s > MIN_WIND_SPEED_EPS
        ):
            theta_prev = math.atan2(prev_r.mean_wind_v, prev_r.mean_wind_u)
            theta_curr = math.atan2(curr_r.mean_wind_v, curr_r.mean_wind_u)
            dtheta = math.atan2(
                math.sin(theta_curr - theta_prev),
                math.cos(theta_curr - theta_prev),
            )
            dtheta_deg = math.degrees(dtheta)
            wind_dir_delta_deg[k] = dtheta_deg
            if abs(dtheta_deg) > config.max_wind_dir_change_deg:
                unstable = True

        # Relative wind speed change (s_k - s_{k-1}) / s_k
        if (
            math.isfinite(curr_r.mean_wind_speed_m_s)
            and math.isfinite(prev_r.mean_wind_speed_m_s)
            and curr_r.mean_wind_speed_m_s > MIN_WIND_SPEED_EPS
        ):
            rel_ws = (curr_r.mean_wind_speed_m_s - prev_r.mean_wind_speed_m_s) / curr_r.mean_wind_speed_m_s
            wind_speed_rel_delta[k] = rel_ws
            if abs(rel_ws) > config.max_wind_speed_rel_change:
                unstable = True

        # Relative MBLH change (H_k - H_{k-1}) / H_k
        if (
            math.isfinite(curr_r.mblh_m)
            and math.isfinite(prev_r.mblh_m)
            and curr_r.mblh_m > 0.0
            and prev_r.mblh_m > 0.0
        ):
            rel_h = (curr_r.mblh_m - prev_r.mblh_m) / curr_r.mblh_m
            mblh_rel_delta[k] = rel_h
            if abs(rel_h) > config.max_mblh_rel_change:
                unstable = True

        if unstable:
            period_unstable[k] = True
            final_error_bars[k] = max(final_error_bars[k], ErrorBar.UNSTABLE_WIND_OR_MBLH)

    # Stage 3B: Cross-period net CDRR via Wind-Travel-Time or Eulerian Column Storage
    storage_flux = np.full(n_periods, nan, dtype=np.float64)
    if config.flux_method is FluxMethod.WIND_TRAVEL_TIME:
        lag_res = compute_lagrangian_flux_series(
            periods_us,
            stage2_results,
            final_error_bars,
            ext_winds,
            config,
            period_unstable=period_unstable,
        )
        net_cdrr = lag_res.net_cdrr_tco2_hr
        net_km2 = lag_res.net_cdrr_tco2_km2_hr
        mean_transit_hr = lag_res.mean_transit_hours
        max_transit_hr = lag_res.max_transit_hours
        is_startup_backfilled = lag_res.is_startup_backfilled
        final_error_bars = lag_res.final_error_bars
        edge_lag_outputs = lag_res.edge_outputs
    else:
        valid_flux = np.array(
            [math.isfinite(r.lateral_cdrr_tco2_hr) and math.isfinite(r.box_mean_co2_ppm) for r in stage2_results],
            dtype=bool,
        )
        box_co2 = np.array([r.box_mean_co2_ppm for r in stage2_results], dtype=np.float64)

        net_cdrr = np.full(n_periods, nan, dtype=np.float64)
        net_km2 = np.full(n_periods, nan, dtype=np.float64)
        mean_transit_hr = np.full(n_periods, nan, dtype=np.float64)
        max_transit_hr = np.full(n_periods, nan, dtype=np.float64)
        is_startup_backfilled = np.zeros(n_periods, dtype=bool)
        edge_lag_outputs = [tuple(LagrangianEdgeOutput(nan, nan, nan) for _ in r.edges) for r in stage2_results]

        for k in range(n_periods):
            if not valid_flux[k]:
                continue
            prev_ok = k > 0 and valid_flux[k - 1] and int(periods_us[k] - periods_us[k - 1]) == dt_us
            next_ok = k + 1 < n_periods and valid_flux[k + 1] and int(periods_us[k + 1] - periods_us[k]) == dt_us
            if prev_ok and next_ok:
                dc_dt = (box_co2[k + 1] - box_co2[k - 1]) / (2.0 * dt_sec)
            elif next_ok:
                dc_dt = (box_co2[k + 1] - box_co2[k]) / dt_sec
            elif prev_ok:
                dc_dt = (box_co2[k] - box_co2[k - 1]) / dt_sec
            else:
                continue

            r = stage2_results[k]
            kappa_k = co2_mass_per_ppm_kg_m3(r.t_air_k, r.p_atm_pa)
            phi_stor = -KG_PER_S_TO_T_PER_HR * kappa_k * r.hull_area_m2 * r.effective_mblh_m * dc_dt
            phi_net = r.lateral_cdrr_tco2_hr + phi_stor
            storage_flux[k] = phi_stor
            net_cdrr[k] = phi_net
            net_km2[k] = phi_net / (r.hull_area_m2 * 1e-6)

    # Assemble flat Polars DataFrames (hourly, edges, aligned_asvs)
    hourly_df = pl.DataFrame(
        {
            "period_start": periods_series,
            "lateral_cdrr_tco2_hr": [r.lateral_cdrr_tco2_hr for r in stage2_results],
            "storage_flux_tco2_hr": storage_flux,
            "net_cdrr_tco2_hr": net_cdrr,
            "lateral_cdrr_tco2_km2_hr": [r.lateral_cdrr_tco2_km2_hr for r in stage2_results],
            "net_cdrr_tco2_km2_hr": net_km2,
            "mean_transit_hours": mean_transit_hr,
            "max_transit_hours": max_transit_hr,
            "is_startup_backfilled": is_startup_backfilled,
            "error_bar": pl.Series(final_error_bars, dtype=ERROR_BAR_DTYPE),
            "n_asvs_total": [r.n_asvs_total for r in stage2_results],
            "n_asvs_hull": [r.n_asvs_hull for r in stage2_results],
            "hull_start_asv_id": [r.hull_start_asv_id for r in stage2_results],
            "hull_area_km2": [r.hull_area_m2 * 1e-6 for r in stage2_results],
            "hull_perimeter_km": [r.hull_perimeter_m * 1e-3 for r in stage2_results],
            "hull_compactness": [r.hull_compactness for r in stage2_results],
            "mblh_m": [r.mblh_m for r in stage2_results],
            "effective_mblh_m": [r.effective_mblh_m for r in stage2_results],
            "t_air_k": [r.t_air_k for r in stage2_results],
            "p_atm_pa": [r.p_atm_pa for r in stage2_results],
            "box_mean_co2_ppm": [r.box_mean_co2_ppm for r in stage2_results],
            "co2_ref_ppm": [r.co2_ref_ppm for r in stage2_results],
            "mean_wind_u": [r.mean_wind_u for r in stage2_results],
            "mean_wind_v": [r.mean_wind_v for r in stage2_results],
            "mean_wind_speed_m_s": [r.mean_wind_speed_m_s for r in stage2_results],
            "wind_divergence_m2_s": [r.wind_divergence_m2_s for r in stage2_results],
            "wind_constancy_min": [r.wind_constancy_min for r in stage2_results],
            "wind_dir_delta_deg": wind_dir_delta_deg,
            "wind_speed_rel_delta": wind_speed_rel_delta,
            "mblh_rel_delta": mblh_rel_delta,
            "max_co2_sensor_diff_ppm": [r.max_co2_sensor_diff_ppm for r in stage2_results],
            "n_co2_flagged_asvs": [len(r.flagged_co2_asv_ids) for r in stage2_results],
            "max_asv_drift_speed_m_s": [r.max_asv_drift_speed_m_s for r in stage2_results],
        },
        schema=_HOURLY_SCHEMA,
    )

    edge_rows: list[dict[str, object]] = []
    asv_detail_rows: list[dict[str, object]] = []
    for ts, r, lag_edges in zip(periods_list, stage2_results, edge_lag_outputs, strict=True):
        for e, lag_e in zip(r.edges, lag_edges, strict=True):
            x1_km = e.x1_m * 1e-3
            y1_km = e.y1_m * 1e-3
            x2_km = e.x2_m * 1e-3
            y2_km = e.y2_m * 1e-3
            edge_rows.append(
                {
                    "period_start": ts,
                    "edge_idx": e.edge_idx,
                    "start_asv_id": e.start_asv_id,
                    "end_asv_id": e.end_asv_id,
                    "x1_km": x1_km,
                    "y1_km": y1_km,
                    "x2_km": x2_km,
                    "y2_km": y2_km,
                    "mid_x_km": 0.5 * (x1_km + x2_km),
                    "mid_y_km": 0.5 * (y1_km + y2_km),
                    "normal_x": e.normal_x,
                    "normal_y": e.normal_y,
                    "edge_length_km": e.edge_length_m * 1e-3,
                    "edge_co2_ppm": e.edge_co2_ppm,
                    "edge_co2_anomaly_ppm": e.edge_co2_anomaly_ppm,
                    "edge_wind_u": e.edge_wind_u,
                    "edge_wind_v": e.edge_wind_v,
                    "wind_dot_normal_m_s": e.wind_dot_normal_m_s,
                    "edge_outward_flux_tco2_hr": e.edge_outward_flux_tco2_hr,
                    "lagrangian_cdrr_tco2_hr": lag_e.lagrangian_cdrr_tco2_hr,
                    "edge_mean_transit_hours": lag_e.edge_mean_transit_hours,
                    "edge_upwind_co2_ppm": lag_e.edge_upwind_co2_ppm,
                }
            )
        for d in r.asv_details:
            asv_detail_rows.append(
                {
                    "period_start": ts,
                    "asv_id": d.asv_id,
                    "latitude": d.latitude,
                    "longitude": d.longitude,
                    "x_km": d.x_m * 1e-3,
                    "y_km": d.y_m * 1e-3,
                    "on_hull": d.on_hull,
                    "is_rover": False,
                    "co2_1": d.co2_1,
                    "co2_2": d.co2_2,
                    "co2_ppm": d.co2_ppm,
                    "co2_sensor_diff_ppm": d.co2_sensor_diff_ppm,
                    "co2_sensor_flagged": d.co2_sensor_flagged,
                    "u_wind": d.u_wind,
                    "v_wind": d.v_wind,
                    "wind_constancy": d.wind_constancy,
                    "asv_drift_speed_m_s": d.asv_drift_speed_m_s,
                }
            )

    edges_df = pl.DataFrame(edge_rows, schema=_EDGES_SCHEMA)
    aligned_asvs_df = pl.DataFrame(asv_detail_rows, schema=_ALIGNED_ASVS_SCHEMA)
    origins_by_period = {
        ts: (r.origin_lat_deg, r.origin_lon_deg) for ts, r in zip(periods_list, stage2_results, strict=True)
    }
    return ACPFResult(hourly=hourly_df, edges=edges_df, aligned_asvs=aligned_asvs_df), origins_by_period


def compute_acpf_from_aligned(
    aligned_asvs: pl.DataFrame,
    aligned_met: pl.DataFrame,
    *,
    config: ACPFConfig = _DEFAULT_CONFIG,
) -> ACPFResult:
    """Run Stages 2 and 3 on already period-aligned ASV and meteorological tables."""
    res, _ = _compute_acpf_from_aligned_with_origins(aligned_asvs, aligned_met, config=config)
    return res


# Main entry point to run the ACPF pipeline on loaded DataFrames.
def compute_acpf(
    asv_telemetry: pl.DataFrame,
    met_series: pl.DataFrame | None = None,
    *,
    config: ACPFConfig = _DEFAULT_CONFIG,
    period_starts: pl.Series | None = None,
) -> ACPFResult:
    """Run the full 3-stage ACPF pipeline on raw asynchronous ASV telemetry and optional met inputs.

    When ``met_series`` is omitted (``None``), a constant meteorological table is built
    using ``config.default_mblh_m``, ``config.default_t_air_k``, and ``config.default_p_atm_pa``.
    When ``config.rover_asv_id`` resolves to a real ASV ID, that rover is excluded from the
    perimeter hull and flux calculation, evaluated for raw-timestamp rendezvous against each
    station-keeper, and appended to ``result.aligned_asvs`` with ``is_rover=True``.
    """
    grid = _infer_period_starts(asv_telemetry, config) if period_starts is None else period_starts
    if grid.len() == 0:
        return _empty_result()

    all_ids = asv_telemetry["asv_id"].drop_nulls().unique().to_list() if asv_telemetry.height > 0 else []
    rover_id = resolve_rover_asv_id(all_ids, config.rover_asv_id)
    rendezvous_df = detect_rover_rendezvous(asv_telemetry, rover_id, config=config)

    if rover_id is not None:
        sk_telemetry = asv_telemetry.filter(pl.col("asv_id") != rover_id)
        rv_telemetry = asv_telemetry.filter(pl.col("asv_id") == rover_id)
    else:
        sk_telemetry = asv_telemetry
        rv_telemetry = None

    aligned_sk = resample_asv_telemetry(sk_telemetry, grid, config=config)
    aligned_met = (
        _build_default_met_frame(grid, config)
        if met_series is None
        else resample_met_series(met_series, grid, config=config)
    )
    base_res, origins_by_period = _compute_acpf_from_aligned_with_origins(aligned_sk, aligned_met, config=config)

    if rv_telemetry is not None and rv_telemetry.height > 0:
        aligned_rv_raw = resample_asv_telemetry(rv_telemetry, grid, config=config)
        aligned_rv = _project_rover_aligned_rows(aligned_rv_raw, origins_by_period, config)
        if aligned_rv.height > 0:
            merged_asvs = pl.concat([base_res.aligned_asvs, aligned_rv], how="vertical").sort(
                ["period_start", "asv_id"]
            )
        else:
            merged_asvs = base_res.aligned_asvs
    else:
        merged_asvs = base_res.aligned_asvs

    return ACPFResult(
        hourly=base_res.hourly,
        edges=base_res.edges,
        aligned_asvs=merged_asvs,
        rendezvous=rendezvous_df,
        rover_asv_id=rover_id,
    )


def summarize_acpf_totals(
    hourly_df: pl.DataFrame,
    *,
    time_interval: timedelta = DEFAULT_TIME_INTERVAL,
    max_error_bar: ErrorBar = ErrorBar.TWO_ASV_EXTRAPOLATED,
    n_rendezvous: int = 0,
) -> pl.DataFrame:
    """Return a 1-row summary DataFrame with both strict measured and duration-scaled CDR totals."""
    nan = float("nan")
    dt_hr = time_interval.total_seconds() / 3600.0
    if hourly_df.height == 0:
        return pl.DataFrame(
            [
                {
                    "start_time": None,
                    "end_time": None,
                    "n_periods_total": 0,
                    "n_periods_valid": 0,
                    "total_duration_hours": 0.0,
                    "valid_duration_hours": 0.0,
                    "coverage_pct": 0.0,
                    "measured_cdr_tco2": nan,
                    "measured_cdr_tco2_km2": nan,
                    "duration_scaled_cdr_tco2": nan,
                    "duration_scaled_cdr_tco2_km2": nan,
                    "mean_net_cdrr_tco2_hr": nan,
                    "mean_net_cdrr_tco2_km2_hr": nan,
                    "mean_hull_area_km2": nan,
                    "n_stable_periods": 0,
                    "n_two_asv_extrapolated_periods": 0,
                    "n_rendezvous": int(n_rendezvous),
                    "max_error_bar": max_error_bar.value,
                }
            ],
            schema=_TOTALS_SCHEMA,
        )

    df = _normalize_ts_col(hourly_df, "period_start").sort("period_start")
    if df.schema["error_bar"] != ERROR_BAR_DTYPE:
        df = df.with_columns(pl.col("error_bar").cast(ERROR_BAR_DTYPE))

    n_total = df.height
    total_dur_hr = n_total * dt_hr
    start_time = df["period_start"][0]
    end_time = df["period_start"][-1] + time_interval

    valid_df = df.filter((pl.col("error_bar") <= max_error_bar) & pl.col("net_cdrr_tco2_hr").is_finite())
    n_valid = valid_df.height
    valid_dur_hr = n_valid * dt_hr
    coverage_pct = (100.0 * n_valid / n_total) if n_total > 0 else 0.0

    if n_valid > 0:
        net_vals = valid_df["net_cdrr_tco2_hr"].to_numpy()
        mean_net = float(np.mean(net_vals))
        measured_cdr = float(np.sum(net_vals) * dt_hr)
        scaled_cdr = mean_net * total_dur_hr

        km2_vals = valid_df["net_cdrr_tco2_km2_hr"].to_numpy()
        km2_fin = km2_vals[np.isfinite(km2_vals)]
        if km2_fin.size > 0:
            mean_km2 = float(np.mean(km2_fin))
            measured_km2 = float(np.sum(km2_fin) * dt_hr)
            scaled_km2 = mean_km2 * total_dur_hr
        else:
            mean_km2 = nan
            measured_km2 = nan
            scaled_km2 = nan
    else:
        mean_net = nan
        measured_cdr = nan
        scaled_cdr = nan
        mean_km2 = nan
        measured_km2 = nan
        scaled_km2 = nan

    area_series = df["hull_area_km2"].filter(df["hull_area_km2"].is_finite())
    mean_area = float(area_series.to_numpy().mean()) if area_series.len() > 0 else nan

    n_stable = df.filter(pl.col("error_bar") == ErrorBar.STABLE).height
    n_extrap = df.filter(pl.col("error_bar") == ErrorBar.TWO_ASV_EXTRAPOLATED).height

    return pl.DataFrame(
        [
            {
                "start_time": start_time,
                "end_time": end_time,
                "n_periods_total": n_total,
                "n_periods_valid": n_valid,
                "total_duration_hours": total_dur_hr,
                "valid_duration_hours": valid_dur_hr,
                "coverage_pct": coverage_pct,
                "measured_cdr_tco2": measured_cdr,
                "measured_cdr_tco2_km2": measured_km2,
                "duration_scaled_cdr_tco2": scaled_cdr,
                "duration_scaled_cdr_tco2_km2": scaled_km2,
                "mean_net_cdrr_tco2_hr": mean_net,
                "mean_net_cdrr_tco2_km2_hr": mean_km2,
                "mean_hull_area_km2": mean_area,
                "n_stable_periods": n_stable,
                "n_two_asv_extrapolated_periods": n_extrap,
                "n_rendezvous": int(n_rendezvous),
                "max_error_bar": max_error_bar.value,
            }
        ],
        schema=_TOTALS_SCHEMA,
    )


def summarize_window(
    hourly_df: pl.DataFrame,
    window_duration: timedelta,
    *,
    max_error_bar: ErrorBar = ErrorBar.UNSTABLE_WIND_OR_MBLH,
) -> pl.DataFrame:
    """Compute trailing rolling-window summaries over duration ``window_duration`` (tau_win).

    Aggregates only periods satisfying ``error_bar <= max_error_bar`` with finite
    flux values (doc/acpf_math.md Section 6.4), while reporting ``worst_error_bar``
    across all periods in each trailing window ``(t - window_duration, t]``.
    """
    if not isinstance(window_duration, timedelta) or window_duration <= timedelta(0):
        raise ValueError(f"window_duration must be a positive timedelta, got {window_duration!r}.")
    if not isinstance(max_error_bar, ErrorBar):
        raise TypeError(f"max_error_bar must be an ErrorBar member, got {type(max_error_bar).__name__}.")

    if hourly_df.height == 0:
        return pl.DataFrame(schema=_WINDOW_SUMMARY_SCHEMA)

    df = _normalize_ts_col(hourly_df, "period_start").sort("period_start")
    if df.schema["error_bar"] != ERROR_BAR_DTYPE:
        df = df.with_columns(pl.col("error_bar").cast(ERROR_BAR_DTYPE))

    valid_lat = (pl.col("error_bar") <= max_error_bar) & pl.col("lateral_cdrr_tco2_hr").is_finite()
    valid_stor = valid_lat & pl.col("storage_flux_tco2_hr").is_finite()
    valid_net = valid_lat & pl.col("net_cdrr_tco2_hr").is_finite()
    valid_net_km2 = valid_lat & pl.col("net_cdrr_tco2_km2_hr").is_finite()

    return (
        df.rolling(index_column="period_start", period=window_duration)
        .agg(
            pl.len().cast(pl.Int64).alias("n_periods_total"),
            valid_lat.sum().cast(pl.Int64).alias("n_periods_valid"),
            pl.col("lateral_cdrr_tco2_hr")
            .filter(valid_lat)
            .mean()
            .fill_null(float("nan"))
            .alias("mean_lateral_cdrr_tco2_hr"),
            pl.col("storage_flux_tco2_hr")
            .filter(valid_stor)
            .mean()
            .fill_null(float("nan"))
            .alias("mean_storage_flux_tco2_hr"),
            pl.col("net_cdrr_tco2_hr").filter(valid_net).mean().fill_null(float("nan")).alias("mean_net_cdrr_tco2_hr"),
            pl.col("net_cdrr_tco2_km2_hr")
            .filter(valid_net_km2)
            .mean()
            .fill_null(float("nan"))
            .alias("mean_net_cdrr_tco2_km2_hr"),
            pl.col("error_bar").max().alias("worst_error_bar"),
        )
        .cast(_WINDOW_SUMMARY_SCHEMA)
    )


def _compute_scope_metrics(
    scope: str,
    method: str,
    series_vals: NDArray[np.float64],
    backfilled_mask: NDArray[np.bool_],
    scope_mask: NDArray[np.bool_],
    gt_vals: NDArray[np.float64] | None,
    dt_hr: float,
) -> dict[str, object]:
    n_hours = int(np.count_nonzero(scope_mask))
    finite_in_scope = scope_mask & np.isfinite(series_vals)
    n_valid = int(np.count_nonzero(finite_in_scope))
    n_backfilled = int(np.count_nonzero(scope_mask & backfilled_mask))
    nan = float("nan")

    if n_valid > 0:
        est_valid = series_vals[finite_in_scope]
        # Scale mean hourly rate across scope duration if any single hour is missing
        total_est = float(np.mean(est_valid) * n_hours * dt_hr)
    else:
        total_est = nan

    if gt_vals is not None and n_hours > 0:
        gt_scope_finite = scope_mask & np.isfinite(gt_vals)
        if np.any(gt_scope_finite):
            total_gt = float(np.mean(gt_vals[gt_scope_finite]) * n_hours * dt_hr)
        else:
            total_gt = nan
        pair_mask = finite_in_scope & np.isfinite(gt_vals)
        if np.any(pair_mask):
            diffs = series_vals[pair_mask] - gt_vals[pair_mask]
            rmse = float(np.sqrt(np.mean(diffs * diffs)))
            mae = float(np.mean(np.abs(diffs)))
            mean_bias = float(np.mean(diffs))
        else:
            rmse = nan
            mae = nan
            mean_bias = nan
        total_err = total_est - total_gt if (math.isfinite(total_est) and math.isfinite(total_gt)) else nan
        total_err_pct = (
            100.0 * total_err / total_gt
            if (math.isfinite(total_err) and math.isfinite(total_gt) and abs(total_gt) > 1e-12)
            else nan
        )
    else:
        total_gt = nan
        total_err = nan
        total_err_pct = nan
        rmse = nan
        mae = nan
        mean_bias = nan

    return {
        "scope": scope,
        "method": method,
        "n_hours": n_hours,
        "n_valid_hours": n_valid,
        "n_backfilled_hours": n_backfilled,
        "total_cdrr_tco2": total_est,
        "ground_truth_total_tco2": total_gt,
        "total_cdr_error_tco2": total_err,
        "total_cdr_error_pct": total_err_pct,
        "rmse_tco2_hr": rmse,
        "mae_tco2_hr": mae,
        "mean_bias_tco2_hr": mean_bias,
    }


def compare_flux_methods(
    asv_telemetry: pl.DataFrame,
    met_series: pl.DataFrame | None = None,
    *,
    ground_truth_df: pl.DataFrame | None = None,
    config: ACPFConfig = _DEFAULT_CONFIG,
    backfill_window: timedelta = timedelta(hours=2),
    period_starts: pl.Series | None = None,
) -> MethodComparisonResult:
    """Compare strict Wind-Travel-Time, backfilled Wind-Travel-Time, and Column-Storage ACPF."""
    grid = _infer_period_starts(asv_telemetry, config) if period_starts is None else period_starts
    if grid.len() == 0:
        empty = _empty_result()
        return MethodComparisonResult(
            wtt_strict=empty,
            wtt_backfill=empty,
            column_storage=empty,
            ground_truth=ground_truth_df,
            metrics_df=pl.DataFrame(schema=_METRICS_SCHEMA),
        )

    all_ids = asv_telemetry["asv_id"].drop_nulls().unique().to_list() if asv_telemetry.height > 0 else []
    rover_id = resolve_rover_asv_id(all_ids, config.rover_asv_id)
    sk_telemetry = asv_telemetry.filter(pl.col("asv_id") != rover_id) if rover_id is not None else asv_telemetry

    aligned_asvs = resample_asv_telemetry(sk_telemetry, grid, config=config)
    aligned_met = (
        _build_default_met_frame(grid, config)
        if met_series is None
        else resample_met_series(met_series, grid, config=config)
    )

    cfg_strict = replace(config, flux_method=FluxMethod.WIND_TRAVEL_TIME, startup_backfill_window=None)
    cfg_backfill = replace(config, flux_method=FluxMethod.WIND_TRAVEL_TIME, startup_backfill_window=backfill_window)
    cfg_stor = replace(config, flux_method=FluxMethod.COLUMN_STORAGE, startup_backfill_window=None)

    wtt_strict = compute_acpf_from_aligned(aligned_asvs, aligned_met, config=cfg_strict)
    wtt_backfill = compute_acpf_from_aligned(aligned_asvs, aligned_met, config=cfg_backfill)
    column_storage = compute_acpf_from_aligned(aligned_asvs, aligned_met, config=cfg_stor)

    n_rows = wtt_strict.hourly.height
    dt_hr = config.time_interval.total_seconds() / 3600.0
    if ground_truth_df is not None and ground_truth_df.height > 0:
        gt_norm = _normalize_ts_col(ground_truth_df, "period_start").select(["period_start", "expected_cdrr_tco2_hr"])
        gt_aligned = wtt_strict.hourly.select("period_start").join(gt_norm, on="period_start", how="left")
        gt_vals = gt_aligned["expected_cdrr_tco2_hr"].cast(pl.Float64).fill_null(float("nan")).to_numpy()
        gt_out: pl.DataFrame | None = gt_aligned
    else:
        gt_vals = None
        gt_out = ground_truth_df

    strict_vals = wtt_strict.hourly["net_cdrr_tco2_hr"].to_numpy()
    bf_vals = wtt_backfill.hourly["net_cdrr_tco2_hr"].to_numpy()
    bf_flags = wtt_backfill.hourly["is_startup_backfilled"].to_numpy()
    stor_vals = column_storage.hourly["net_cdrr_tco2_hr"].to_numpy()
    lat_vals = column_storage.hourly["lateral_cdrr_tco2_hr"].to_numpy()
    no_bf = np.zeros(n_rows, dtype=bool)

    post_mask = np.isfinite(strict_vals)
    full_mask = np.ones(n_rows, dtype=bool)

    rows = [
        _compute_scope_metrics("post_warmup", "wind_travel_time", strict_vals, no_bf, post_mask, gt_vals, dt_hr),
        _compute_scope_metrics("post_warmup", "column_storage", stor_vals, no_bf, post_mask, gt_vals, dt_hr),
        _compute_scope_metrics("post_warmup", "lateral_only", lat_vals, no_bf, post_mask, gt_vals, dt_hr),
        _compute_scope_metrics(
            "full_duration", "wind_travel_time_backfill", bf_vals, bf_flags, full_mask, gt_vals, dt_hr
        ),
        _compute_scope_metrics("full_duration", "column_storage", stor_vals, no_bf, full_mask, gt_vals, dt_hr),
        _compute_scope_metrics("full_duration", "lateral_only", lat_vals, no_bf, full_mask, gt_vals, dt_hr),
    ]
    return MethodComparisonResult(
        wtt_strict=wtt_strict,
        wtt_backfill=wtt_backfill,
        column_storage=column_storage,
        ground_truth=gt_out,
        metrics_df=pl.DataFrame(rows, schema=_METRICS_SCHEMA),
    )
