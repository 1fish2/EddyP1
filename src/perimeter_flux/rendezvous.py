"""One-pass rover rendezvous detection and relative CO2 bias/drift fitting.

Evaluates proximity strictly at the full-time rover's raw telemetry timestamps:
for each station-keeper ASV, sea-level (h_ellip = 0) WGS 84 ECEF positions
(avoiding +/-180 deg International Date Line and polar wrap discontinuities),
reconciled dry-air CO2, and horizontal wind (u_wind, v_wind) are interpolated
to the rover's timestamps using the shared ``resample.interpolate_channel_at_times``
helper gated by ``config.max_interp_gap``.

All reported differences follow the sign convention:
    station_keeper - rover   ("other ASV minus rover ASV")
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import polars as pl
from numpy.typing import NDArray

from perimeter_flux.config import MIN_WIND_SPEED_EPS, ACPFConfig
from perimeter_flux.geodesy import ecef_to_latlon, latlon_to_ecef
from perimeter_flux.resample import _to_utc_us_series, interpolate_channel_at_times

_DEFAULT_CONFIG = ACPFConfig()
_REQUIRED_COLUMNS: tuple[str, ...] = (
    "asv_id",
    "timestamp",
    "latitude",
    "longitude",
    "u_wind",
    "v_wind",
)

RENDEZVOUS_SCHEMA = pl.Schema(
    {
        "station_keeper_asv_id": pl.String,
        "rover_asv_id": pl.String,
        "start_time": pl.Datetime("us", "UTC"),
        "end_time": pl.Datetime("us", "UTC"),
        "duration_hours": pl.Float64,
        "n_samples": pl.Int64,
        "min_distance_km": pl.Float64,
        "mean_distance_km": pl.Float64,
        "mean_co2_diff_ppm": pl.Float64,
        "std_co2_diff_ppm": pl.Float64,
        "mean_u_wind_diff_m_s": pl.Float64,
        "mean_v_wind_diff_m_s": pl.Float64,
        "mean_wind_speed_diff_m_s": pl.Float64,
        "mean_wind_dir_diff_deg": pl.Float64,
    }
)
"""Schema for ``ACPFResult.rendezvous`` (sign convention: ``station_keeper - rover``).

Fields:
    station_keeper_asv_id (String): Identifier of the station-keeper ASV [identifier].
    rover_asv_id (String): Identifier of the full-time rover ASV [identifier].
    start_time (Datetime[us, UTC]): Start timestamp of the contiguous rendezvous interval.
    end_time (Datetime[us, UTC]): End timestamp of the contiguous rendezvous interval.
    duration_hours (Float64): Elapsed duration ``end_time - start_time`` [hr].
    n_samples (Int64): Number of raw rover timestamps within ``rendezvous_max_distance_m`` [count].
    min_distance_km (Float64): Minimum sea-level WGS 84 ECEF chord separation [km].
    mean_distance_km (Float64): Mean sea-level WGS 84 ECEF chord separation [km].
    mean_co2_diff_ppm (Float64): Mean reconciled dry-air CO2 difference (station-keeper minus rover) [ppm].
    std_co2_diff_ppm (Float64): Sample std. dev. of dry-air CO2 difference during the rendezvous [ppm].
    mean_u_wind_diff_m_s (Float64): Mean eastward wind difference (station-keeper minus rover) [m s^-1].
    mean_v_wind_diff_m_s (Float64): Mean northward wind difference (station-keeper minus rover) [m s^-1].
    mean_wind_speed_diff_m_s (Float64): Mean scalar wind speed difference (station-keeper minus rover) [m s^-1].
    mean_wind_dir_diff_deg (Float64): Circular mean wind heading difference in (-180, 180] [deg].
"""


@dataclass(frozen=True, slots=True)
class SensorBiasDrift:
    """Per-ASV static CO2 calibration bias (ppm) and linear temporal drift (ppm day^-1)."""

    static_bias_ppm: float
    """Static dry-air CO2 calibration offset relative to the reference [ppm]."""
    linear_drift_ppm_day: float
    """Linear temporal dry-air CO2 calibration drift rate [ppm d^-1]."""


def _reconcile_co2_arrays(df: pl.DataFrame) -> NDArray[np.float64]:
    """Reconcile co2_1 and optional co2_2 into a single float64 array (mean when both finite)."""
    has_c1 = "co2_1" in df.columns
    has_c2 = "co2_2" in df.columns
    n = df.height
    c1 = (
        df["co2_1"].cast(pl.Float64).fill_null(float("nan")).to_numpy()
        if has_c1
        else np.full(n, np.nan, dtype=np.float64)
    )
    c2 = (
        df["co2_2"].cast(pl.Float64).fill_null(float("nan")).to_numpy()
        if has_c2
        else np.full(n, np.nan, dtype=np.float64)
    )
    c1_ok = np.isfinite(c1)
    c2_ok = np.isfinite(c2)
    out = np.full(n, np.nan, dtype=np.float64)
    both = c1_ok & c2_ok
    out[both] = 0.5 * (c1[both] + c2[both])
    only_1 = c1_ok & ~c2_ok
    out[only_1] = c1[only_1]
    only_2 = ~c1_ok & c2_ok
    out[only_2] = c2[only_2]
    return out


def _circular_mean_deg(angles_deg: NDArray[np.float64]) -> float:
    """Return circular mean of angles in degrees mapped to (-180, 180]."""
    valid = angles_deg[np.isfinite(angles_deg)]
    if valid.size == 0:
        return float("nan")
    rad = np.radians(valid)
    mean_sin = float(np.mean(np.sin(rad)))
    mean_cos = float(np.mean(np.cos(rad)))
    if math.hypot(mean_sin, mean_cos) < 1e-12:
        return float("nan")
    return math.degrees(math.atan2(mean_sin, mean_cos))


def _nanmean_or_nan(arr: NDArray[np.float64]) -> float:
    valid = arr[np.isfinite(arr)]
    return float(np.mean(valid)) if valid.size > 0 else float("nan")


def detect_rover_rendezvous(
    asv_telemetry: pl.DataFrame,
    rover_asv_id: str | None,
    *,
    config: ACPFConfig = _DEFAULT_CONFIG,
) -> pl.DataFrame:
    """Detect contiguous rendezvous intervals between a rover and each station-keeper.

    Evaluates sea-level WGS 84 ECEF chord distance at each unique sorted timestamp
    of the rover with finite ``(latitude, longitude)``. Contiguous samples satisfying
    ``distance <= config.rendezvous_max_distance_m`` (breaking on distance excursion or
    time gap ``> config.max_interp_gap``) are aggregated with ``station_keeper - rover``
    average CO2 and wind differences.
    """
    if rover_asv_id is None or asv_telemetry.height == 0:
        return pl.DataFrame(schema=RENDEZVOUS_SCHEMA)

    missing = [c for c in _REQUIRED_COLUMNS if c not in asv_telemetry.columns]
    if missing:
        raise ValueError(f"asv_telemetry is missing required columns: {missing}.")
    if "co2_1" not in asv_telemetry.columns and "co2_2" not in asv_telemetry.columns:
        raise ValueError("asv_telemetry must contain at least one CO2 column ('co2_1' or 'co2_2').")

    telemetry = asv_telemetry.with_columns(_to_utc_us_series(asv_telemetry["timestamp"], "timestamp"))
    rover_df = telemetry.filter(pl.col("asv_id") == rover_asv_id).sort("timestamp")
    if rover_df.height == 0:
        return pl.DataFrame(schema=RENDEZVOUS_SCHEMA)

    rv_ts_us_all = rover_df["timestamp"].dt.epoch("us").to_numpy()
    rv_lat_all = rover_df["latitude"].cast(pl.Float64).fill_null(float("nan")).to_numpy()
    rv_lon_all = rover_df["longitude"].cast(pl.Float64).fill_null(float("nan")).to_numpy()
    rv_u_all = rover_df["u_wind"].cast(pl.Float64).fill_null(float("nan")).to_numpy()
    rv_v_all = rover_df["v_wind"].cast(pl.Float64).fill_null(float("nan")).to_numpy()
    rv_c_all = _reconcile_co2_arrays(rover_df)

    pos_ok = np.isfinite(rv_lat_all) & np.isfinite(rv_lon_all)
    if not np.any(pos_ok):
        return pl.DataFrame(schema=RENDEZVOUS_SCHEMA)

    rv_ts_us_fin = rv_ts_us_all[pos_ok]
    rv_xyz_fin = latlon_to_ecef(rv_lat_all[pos_ok], rv_lon_all[pos_ok])
    rv_c_fin = rv_c_all[pos_ok]
    rv_u_fin = rv_u_all[pos_ok]
    rv_v_fin = rv_v_all[pos_ok]

    # Deduplicate identical rover timestamps (averaging ECEF re-projected to sea level, CO2, and wind)
    unique_ts_us, inv = np.unique(rv_ts_us_fin, return_inverse=True)
    n_rv = unique_ts_us.size
    if n_rv == rv_ts_us_fin.size:
        rv_xyz = rv_xyz_fin
        rv_c = rv_c_fin
        rv_u = rv_u_fin
        rv_v = rv_v_fin
    else:
        rv_xyz_avg = np.empty((n_rv, 3), dtype=np.float64)
        for dim in range(3):
            rv_xyz_avg[:, dim] = np.bincount(inv, weights=rv_xyz_fin[:, dim]) / np.bincount(inv)
        lat_avg, lon_avg = ecef_to_latlon(rv_xyz_avg)
        rv_xyz = latlon_to_ecef(lat_avg, lon_avg)

        def _nan_bincount_mean(vals: NDArray[np.float64]) -> NDArray[np.float64]:
            mask = np.isfinite(vals)
            cnt = np.bincount(inv[mask], minlength=n_rv)
            tot = np.bincount(inv[mask], weights=vals[mask], minlength=n_rv)
            return np.divide(tot, cnt, out=np.full(n_rv, np.nan, dtype=np.float64), where=cnt > 0)

        rv_c = _nan_bincount_mean(rv_c_fin)
        rv_u = _nan_bincount_mean(rv_u_fin)
        rv_v = _nan_bincount_mean(rv_v_fin)

    ref_us = int(unique_ts_us[0])
    q_t_sec = (unique_ts_us - ref_us) / 1_000_000.0
    max_gap_sec = config.max_interp_gap.total_seconds()
    max_dist_m = config.rendezvous_max_distance_m
    method = config.interpolation_method

    rv_speed = np.hypot(rv_u, rv_v)
    rv_dir_deg = np.degrees(np.arctan2(rv_v, rv_u))
    rv_ts_series = pl.Series(unique_ts_us, dtype=pl.Int64).cast(pl.Datetime("us", "UTC"))

    sk_ids = sorted(aid for aid in telemetry["asv_id"].unique().to_list() if aid != rover_asv_id)
    rows: list[dict[str, object]] = []

    for sk_id in sk_ids:
        sk_df = telemetry.filter(pl.col("asv_id") == sk_id).sort("timestamp")
        if sk_df.height == 0:
            continue
        sk_t_sec = (sk_df["timestamp"].dt.epoch("us").to_numpy() - ref_us) / 1_000_000.0
        sk_lat = sk_df["latitude"].cast(pl.Float64).fill_null(float("nan")).to_numpy()
        sk_lon = sk_df["longitude"].cast(pl.Float64).fill_null(float("nan")).to_numpy()
        sk_pos_ok = np.isfinite(sk_t_sec) & np.isfinite(sk_lat) & np.isfinite(sk_lon)
        if not np.any(sk_pos_ok):
            continue

        sk_xyz_raw = latlon_to_ecef(sk_lat[sk_pos_ok], sk_lon[sk_pos_ok])
        t_pos = sk_t_sec[sk_pos_ok]
        sk_x = interpolate_channel_at_times(t_pos, sk_xyz_raw[:, 0], q_t_sec, method=method, max_gap_sec=max_gap_sec)
        sk_y = interpolate_channel_at_times(t_pos, sk_xyz_raw[:, 1], q_t_sec, method=method, max_gap_sec=max_gap_sec)
        sk_z = interpolate_channel_at_times(t_pos, sk_xyz_raw[:, 2], q_t_sec, method=method, max_gap_sec=max_gap_sec)

        interp_pos_ok = np.isfinite(sk_x) & np.isfinite(sk_y) & np.isfinite(sk_z)
        if not np.any(interp_pos_ok):
            continue

        sk_xyz_at_rv = np.column_stack((sk_x, sk_y, sk_z))
        dist_m = np.full(n_rv, np.nan, dtype=np.float64)
        valid_xyz = sk_xyz_at_rv[interp_pos_ok]
        sl_lat, sl_lon = ecef_to_latlon(valid_xyz)
        sk_sea_xyz = latlon_to_ecef(sl_lat, sl_lon)
        dist_m[interp_pos_ok] = np.linalg.norm(sk_sea_xyz - rv_xyz[interp_pos_ok], axis=1)

        in_range_idx = np.flatnonzero(np.isfinite(dist_m) & (dist_m <= max_dist_m))
        if in_range_idx.size == 0:
            continue

        sk_c_raw = _reconcile_co2_arrays(sk_df)
        sk_c = interpolate_channel_at_times(sk_t_sec, sk_c_raw, q_t_sec, method=method, max_gap_sec=max_gap_sec)

        sk_u_raw = sk_df["u_wind"].cast(pl.Float64).fill_null(float("nan")).to_numpy()
        sk_v_raw = sk_df["v_wind"].cast(pl.Float64).fill_null(float("nan")).to_numpy()
        sk_w_ok = np.isfinite(sk_t_sec) & np.isfinite(sk_u_raw) & np.isfinite(sk_v_raw)
        if np.any(sk_w_ok):
            sk_u = interpolate_channel_at_times(
                sk_t_sec[sk_w_ok], sk_u_raw[sk_w_ok], q_t_sec, method=method, max_gap_sec=max_gap_sec
            )
            sk_v = interpolate_channel_at_times(
                sk_t_sec[sk_w_ok], sk_v_raw[sk_w_ok], q_t_sec, method=method, max_gap_sec=max_gap_sec
            )
        else:
            sk_u = np.full(n_rv, np.nan, dtype=np.float64)
            sk_v = np.full(n_rv, np.nan, dtype=np.float64)

        # Group contiguous matching indices (split on distance excursion or gap > max_interp_gap)
        split_pts = [0]
        for k in range(1, in_range_idx.size):
            prev_i = int(in_range_idx[k - 1])
            curr_i = int(in_range_idx[k])
            if curr_i != prev_i + 1 or (q_t_sec[curr_i] - q_t_sec[prev_i]) > max_gap_sec:
                split_pts.append(k)
        split_pts.append(in_range_idx.size)

        for s_pos, e_pos in itertools.pairwise(split_pts):
            grp = in_range_idx[s_pos:e_pos]
            i_start = int(grp[0])
            i_end = int(grp[-1])
            d_km = dist_m[grp] * 1e-3

            c_diff = sk_c[grp] - rv_c[grp]
            c_valid = c_diff[np.isfinite(c_diff)]
            mean_c_diff = float(np.mean(c_valid)) if c_valid.size > 0 else float("nan")
            std_c_diff = float(np.std(c_valid, ddof=1)) if c_valid.size >= 2 else float("nan")

            u_diff = sk_u[grp] - rv_u[grp]
            v_diff = sk_v[grp] - rv_v[grp]
            sk_spd = np.hypot(sk_u[grp], sk_v[grp])
            spd_diff = sk_spd - rv_speed[grp]
            wind_active = (sk_spd > MIN_WIND_SPEED_EPS) & (rv_speed[grp] > MIN_WIND_SPEED_EPS)
            sk_dir_deg = np.degrees(np.arctan2(sk_v[grp], sk_u[grp]))
            raw_dir_diff = sk_dir_deg - rv_dir_deg[grp]
            wrapped_dir_diff = np.where(wind_active, (raw_dir_diff + 180.0) % 360.0 - 180.0, np.nan)

            rows.append(
                {
                    "station_keeper_asv_id": sk_id,
                    "rover_asv_id": rover_asv_id,
                    "start_time": rv_ts_series[i_start],
                    "end_time": rv_ts_series[i_end],
                    "duration_hours": float((q_t_sec[i_end] - q_t_sec[i_start]) / 3600.0),
                    "n_samples": int(grp.size),
                    "min_distance_km": float(np.min(d_km)),
                    "mean_distance_km": float(np.mean(d_km)),
                    "mean_co2_diff_ppm": mean_c_diff,
                    "std_co2_diff_ppm": std_c_diff,
                    "mean_u_wind_diff_m_s": _nanmean_or_nan(u_diff),
                    "mean_v_wind_diff_m_s": _nanmean_or_nan(v_diff),
                    "mean_wind_speed_diff_m_s": _nanmean_or_nan(spd_diff),
                    "mean_wind_dir_diff_deg": _circular_mean_deg(wrapped_dir_diff),
                }
            )

    if not rows:
        return pl.DataFrame(schema=RENDEZVOUS_SCHEMA)

    return pl.DataFrame(rows, schema=RENDEZVOUS_SCHEMA).sort(["start_time", "station_keeper_asv_id"])


def fit_rover_bias_drifts(
    rendezvous_df: pl.DataFrame,
    station_keeper_ids: Sequence[str],
    rover_asv_id: str,
    ref_time: datetime,
) -> dict[str, SensorBiasDrift]:
    """Fit relative per-ASV CO2 static bias and linear drift from rover rendezvous intervals.

    Solves a zero-sum gauge-constrained ordinary least-squares system over interval
    midpoint times and ``mean_co2_diff_ppm`` (``station_keeper - rover``). Fleet-mean
    common-mode offset and drift are preserved untouched because relative comparisons
    cannot observe absolute WMO-scale drift.
    """
    valid = rendezvous_df.filter(pl.col("mean_co2_diff_ppm").is_not_null() & pl.col("mean_co2_diff_ppm").is_finite())
    if valid.height == 0:
        raise ValueError("Cannot fit rover bias drifts: rendezvous_df has no finite CO2 difference rows.")

    sk_sorted = sorted(set(station_keeper_ids))
    if not sk_sorted:
        raise ValueError("station_keeper_ids must contain at least one station-keeper ASV.")
    present_sk = set(valid["station_keeper_asv_id"].unique().to_list())
    missing_sk = [sk for sk in sk_sorted if sk not in present_sk]
    if missing_sk:
        raise ValueError(f"Missing finite rendezvous observations for station-keeper(s): {missing_sk}.")

    all_ids = sorted({*sk_sorted, rover_asv_id})
    n_asvs = len(all_ids)
    n_free = n_asvs - 1
    id_to_idx = {aid: idx for idx, aid in enumerate(all_ids)}
    i_rv = id_to_idx[rover_asv_id]

    design_rows: list[NDArray[np.float64]] = []
    obs_diffs: list[float] = []

    for row in valid.iter_rows(named=True):
        sk_id = str(row["station_keeper_asv_id"])
        if sk_id not in id_to_idx:
            continue
        i_sk = id_to_idx[sk_id]
        t_start = row["start_time"]
        t_end = row["end_time"]
        t_mid_sec = 0.5 * ((t_start - ref_time).total_seconds() + (t_end - ref_time).total_seconds())
        t_day = t_mid_sec / 86_400.0

        d_row = np.zeros(2 * n_free, dtype=np.float64)
        # +1 for station-keeper, -1 for rover in zero-sum basis (last ASV = -sum of free ASVs)
        if i_sk < n_free:
            d_row[i_sk] += 1.0
            d_row[n_free + i_sk] += t_day
        else:
            d_row[:n_free] -= 1.0
            d_row[n_free:] -= t_day

        if i_rv < n_free:
            d_row[i_rv] -= 1.0
            d_row[n_free + i_rv] -= t_day
        else:
            d_row[:n_free] += 1.0
            d_row[n_free:] += t_day

        design_rows.append(d_row)
        obs_diffs.append(float(row["mean_co2_diff_ppm"]))

    if not design_rows:
        raise ValueError("No rendezvous rows matched the provided station_keeper_ids.")

    h_mat = np.vstack(design_rows)
    y_vec = np.array(obs_diffs, dtype=np.float64)
    theta, *_ = np.linalg.lstsq(h_mat, y_vec, rcond=None)

    b0_free = theta[:n_free]
    bd_free = theta[n_free:]
    b0_all = np.append(b0_free, -float(np.sum(b0_free)))
    bd_all = np.append(bd_free, -float(np.sum(bd_free)))

    return {
        all_ids[i]: SensorBiasDrift(static_bias_ppm=float(b0_all[i]), linear_drift_ppm_day=float(bd_all[i]))
        for i in range(n_asvs)
    }


def apply_rover_bias_drifts(
    asv_df: pl.DataFrame,
    drifts: dict[str, SensorBiasDrift],
    ref_time: datetime,
) -> pl.DataFrame:
    """Subtract estimated ``static_bias_ppm + linear_drift_ppm_day * t_days`` from CO2 columns."""
    bias_df = pl.DataFrame(
        {
            "asv_id": list(drifts.keys()),
            "_est_b0": [d.static_bias_ppm for d in drifts.values()],
            "_est_bd": [d.linear_drift_ppm_day for d in drifts.values()],
        }
    )
    t_days_expr = (pl.col("timestamp") - pl.lit(ref_time)).dt.total_seconds() / 86_400.0
    corr_expr = pl.col("_est_b0").fill_null(0.0) + pl.col("_est_bd").fill_null(0.0) * t_days_expr
    update_exprs: list[pl.Expr] = []
    for col in ("co2_1", "co2_2"):
        if col in asv_df.columns:
            update_exprs.append((pl.col(col) - corr_expr).alias(col))
    if not update_exprs:
        return asv_df
    return asv_df.join(bias_df, on="asv_id", how="left").with_columns(update_exprs).drop(["_est_b0", "_est_bd"])
