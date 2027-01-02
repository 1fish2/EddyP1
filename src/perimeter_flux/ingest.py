"""Satellite and ASV dataset ingestion, filtering, and spatio-temporal wind borrowing.

Fetches predigested satellite/ASV CSV datasets (originating from F4CR/f4cr-cdrr).
Selects ASV rows matching ``^(asv[^-]*)-.*``, converts ``sounding_id`` to UTC
timestamps.
Fills missing ``(u_wind, v_wind)`` pairs from the nearest valid source
row under the mixed L2-spatial + L1-temporal metric.
Writes a sorted CSV file.
"""

from __future__ import annotations

import gzip
import io
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple

import json5
import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from perimeter_flux.geodesy import latlon_to_ecef

# Base endpoint for predigested satellite datasets
BASE_DATA_URL = "https://oco.carbonviews.org/data"

# Primary columns read from the source CSV
# TODO: Double-check (u, v) wind direction and units. Oceanographic convention,
#  wind-flow, u > 0 = blowing toward the east; v > 0 = blowing toward the north.
SELECTED_COLUMNS: tuple[str, ...] = (
    "sounding_id",  # YYYYmmddHHMMSSff in UTC; satellites have ff fraction; ASVs have ff=04.
    "orbit",  # satellite orbit or ASV ID + short date, e.g. "asv104-260227"
    "latitude",
    "longitude",
    "xco2",  # ASV xCO2 or satellite XCO2
    "u_wind",  # eastward wind flow in m/s, period-averaged, horizontal, earth-frame
    "v_wind",  # northward wind flow in m/s
)

# Output schema column order matching perimeter_flux.resample expectations
OUTPUT_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "asv_id",
    "latitude",
    "longitude",
    "co2_1",
    "u_wind",
    "v_wind",
)

# Anchored regex matching ASV orbit strings and capturing the prefix before the first '-'
ASV_ORBIT_PATTERN = r"^(asv[^-]*)-.*"

# Temporal-to-spatial weight: 1 hour corresponds to 20 km of linear spatial distance
TIME_TO_METERS_PER_HOUR = 20_000.0

# Concise ISO 8601 UTC format for CSV output (round-trips cleanly into Polars Datetime[us, UTC])
CSV_DATETIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"

_US_PER_HOUR = 3_600_000_000.0
_EXPECTED_SOUNDING_ID_LEN = 16
_TIMESTAMP_DIGITS = 14
_SLICE_MAX_LEAF = 4096
_SLICE_MAX_SPAN_M = 5_000.0
_SLICE_MIN_SPLIT = 64
_BRUTE_FORCE_CHUNK = 4096


def compose_dataset_url(
    region: str,
    year: int,
    start_month: int,
    end_month: int,
    category: str = "data_raw",
) -> str:
    """Compose the dataset URL for a region, year, month range, and category."""
    date_str = f"{region} {year} {start_month:02d} to {end_month:02d}"
    encoded_folder = urllib.parse.quote(date_str)
    dataset_name = f"{category}_{date_str}.csv"
    encoded_dataset_name = urllib.parse.quote(dataset_name)
    return f"{BASE_DATA_URL}/{encoded_folder}/{encoded_dataset_name}"


class FetchResult(NamedTuple):
    """Downloaded CSV byte stream together with HTTP provenance metadata."""

    stream: io.BytesIO
    requested_url: str
    resolved_url: str
    downloaded_at_utc: str
    http_last_modified: str | None
    content_type: str | None


class TransformResult(NamedTuple):
    """Transformed ASV DataFrame together with borrowed-wind summary statistics."""

    df: pl.DataFrame
    borrowed_wind_data: dict[str, int | float]


def fetch_csv_bytes(url: str) -> FetchResult:
    """Fetch CSV content from URL, falling back from ``.csv`` to ``.csv.gz`` on 404.

    Decompresses gzipped payloads (detected via magic bytes ``0x1f 0x8b``) and
    returns a ``FetchResult`` containing the raw CSV bytes and HTTP provenance.
    """
    headers = {
        "User-Agent": "EddyP1-Explorer/1.0",
        "Accept-Encoding": "gzip",
    }

    def _download(target_url: str) -> tuple[bytes, str, str | None, str | None]:
        req = urllib.request.Request(target_url, headers=headers)
        with urllib.request.urlopen(req) as resp:
            content = resp.read()
            resolved_url = resp.geturl()
            last_modified = resp.headers.get("Last-Modified")
            content_type = resp.headers.get("Content-Type")
        return content, resolved_url, last_modified, content_type

    target_url = url
    start_time = time.perf_counter()
    try:
        print(f"Fetching: {target_url}")
        content, resolved_url, last_modified, content_type = _download(target_url)
    except urllib.error.HTTPError as err:
        if err.code == 404 and target_url.endswith(".csv"):
            gz_url = f"{target_url}.gz"
            print(f".csv returned 404. Trying: {gz_url}")
            content, resolved_url, last_modified, content_type = _download(gz_url)
        else:
            raise
    downloaded_at_utc = datetime.now(UTC).strftime(CSV_DATETIME_FORMAT)
    elapsed = time.perf_counter() - start_time
    print(f"Download elapsed time: {elapsed:.2f}s")

    if content.startswith(b"\x1f\x8b"):
        print("Decompressing gzipped payload...")
        content = gzip.decompress(content)

    return FetchResult(
        stream=io.BytesIO(content),
        requested_url=url,
        resolved_url=resolved_url,
        downloaded_at_utc=downloaded_at_utc,
        http_last_modified=last_modified,
        content_type=content_type,
    )


def enrich_wind_metrics(df: pl.DataFrame) -> pl.DataFrame:
    """Calculate wind speed (m/s), meteorological direction (from), and vector flow heading (toward)."""
    return df.filter(pl.col("u_wind").is_not_null() & pl.col("v_wind").is_not_null()).with_columns(
        wind_speed=(pl.col("u_wind").pow(2) + pl.col("v_wind").pow(2)).sqrt(),
        wind_dir_deg=((pl.arctan2(-pl.col("u_wind"), -pl.col("v_wind")) * (180.0 / math.pi)) % 360),
        wind_flow_deg=((pl.arctan2(pl.col("u_wind"), pl.col("v_wind")) * (180.0 / math.pi)) % 360),
    )


def _partition_sorted_time_slices(t_sorted: NDArray[np.float64]) -> list[tuple[int, int]]:
    """Split a sorted 1D time array into contiguous slices for branch-and-bound search."""
    n = int(t_sorted.shape[0])
    slices: list[tuple[int, int]] = []
    stack: list[tuple[int, int]] = [(0, n)]
    while stack:
        lo, hi = stack.pop()
        size = hi - lo
        span = float(t_sorted[hi - 1] - t_sorted[lo])
        should_split = span > 0.0 and (size > _SLICE_MAX_LEAF or (span > _SLICE_MAX_SPAN_M and size > _SLICE_MIN_SPLIT))
        if should_split:
            mid = (lo + hi) // 2
            stack.append((mid, hi))
            stack.append((lo, mid))
        else:
            slices.append((lo, hi))
    return slices


def _update_best_brute_force(
    d_xyz_slice: NDArray[np.float64],
    d_t_slice: NDArray[np.float64],
    lo: int,
    q_xyz: NDArray[np.float64],
    q_t: NDArray[np.float64],
    active: NDArray[np.int64],
    best_score: NDArray[np.float64],
    best_idx: NDArray[np.int64],
) -> None:
    """Update best mixed L2+L1 matches against a small donor slice in cache-friendly chunks."""
    for start in range(0, int(active.shape[0]), _BRUTE_FORCE_CHUNK):
        chunk = active[start : start + _BRUTE_FORCE_CHUNK]
        diffs = q_xyz[chunk, None, :] - d_xyz_slice[None, :, :]
        scores = np.linalg.norm(diffs, axis=2) + np.abs(q_t[chunk, None] - d_t_slice[None, :])
        local_min = np.argmin(scores, axis=1)
        min_scores = scores[np.arange(chunk.shape[0]), local_min]
        improved = min_scores < best_score[chunk]
        upd = chunk[improved]
        best_score[upd] = min_scores[improved]
        best_idx[upd] = lo + local_min[improved]


def find_nearest_spatiotemporal(
    donor_xyz: NDArray[np.float64],
    donor_t_m: NDArray[np.float64],
    query_xyz: NDArray[np.float64],
    query_t_m: NDArray[np.float64],
) -> NDArray[np.int64]:
    """Find the exact nearest donor index minimizing ``||x_q - x_d||_2 + |t_q - t_d|``.

    Uses a 4D ``cKDTree`` (L2 norm) to establish a tight upper bound within
    ``sqrt(2)`` of the true optimum, then refines exactly across sorted time
    slices using per-slice 3D ``cKDTree`` spatial queries and lower-bound pruning.
    """
    d_xyz_raw = np.asarray(donor_xyz, dtype=np.float64)
    d_t_raw = np.asarray(donor_t_m, dtype=np.float64)
    q_xyz_raw = np.asarray(query_xyz, dtype=np.float64)
    q_t_raw = np.asarray(query_t_m, dtype=np.float64)

    if d_xyz_raw.ndim != 2 or d_xyz_raw.shape[1] != 3:
        raise ValueError(f"donor_xyz must have shape (N, 3), got {d_xyz_raw.shape}.")
    if q_xyz_raw.ndim != 2 or q_xyz_raw.shape[1] != 3:
        raise ValueError(f"query_xyz must have shape (M, 3), got {q_xyz_raw.shape}.")
    if d_t_raw.ndim != 1 or d_t_raw.shape[0] != d_xyz_raw.shape[0]:
        raise ValueError(f"donor_t_m must have shape ({d_xyz_raw.shape[0]},), got {d_t_raw.shape}.")
    if q_t_raw.ndim != 1 or q_t_raw.shape[0] != q_xyz_raw.shape[0]:
        raise ValueError(f"query_t_m must have shape ({q_xyz_raw.shape[0]},), got {q_t_raw.shape}.")

    n_queries = int(q_xyz_raw.shape[0])
    n_donors = int(d_xyz_raw.shape[0])
    if n_queries == 0:
        return np.empty((0,), dtype=np.int64)
    if n_donors == 0:
        raise ValueError("At least one valid donor row is required for wind borrowing.")
    if not (
        np.all(np.isfinite(d_xyz_raw))
        and np.all(np.isfinite(d_t_raw))
        and np.all(np.isfinite(q_xyz_raw))
        and np.all(np.isfinite(q_t_raw))
    ):
        raise ValueError("All spatial and temporal coordinates must be finite.")
    if n_donors == 1:
        return np.zeros((n_queries,), dtype=np.int64)

    # Center coordinates for numerical conditioning when ECEF magnitudes are ~6.4e6 m
    xyz_center = np.mean(d_xyz_raw, axis=0)
    t_center = float(np.mean(d_t_raw))
    order = np.argsort(d_t_raw, kind="stable")
    d_xyz = np.ascontiguousarray(d_xyz_raw[order] - xyz_center)
    d_t = np.ascontiguousarray(d_t_raw[order] - t_center)
    q_xyz = np.ascontiguousarray(q_xyz_raw - xyz_center)
    q_t = np.ascontiguousarray(q_t_raw - t_center)

    # Step 1: Tight upper bound from 4D Euclidean cKDTree (satisfies score <= sqrt(2) * opt)
    tree_4d = cKDTree(np.column_stack((d_xyz, d_t)))
    _, init_idx_raw = tree_4d.query(np.column_stack((q_xyz, q_t)), k=1)
    best_idx = np.asarray(init_idx_raw, dtype=np.int64).copy()
    best_score = np.linalg.norm(q_xyz - d_xyz[best_idx], axis=1) + np.abs(q_t - d_t[best_idx])

    # Step 2: Exact refinement over contiguous time slices with temporal lower-bound pruning
    for lo, hi in _partition_sorted_time_slices(d_t):
        t_min = float(d_t[lo])
        t_max = float(d_t[hi - 1])
        dt_lb = np.maximum(0.0, np.maximum(t_min - q_t, q_t - t_max))
        active = np.flatnonzero(dt_lb <= best_score)
        if active.size == 0:
            continue

        d_xyz_slice = d_xyz[lo:hi]
        d_t_slice = d_t[lo:hi]
        if hi - lo <= _SLICE_MIN_SPLIT:
            _update_best_brute_force(d_xyz_slice, d_t_slice, lo, q_xyz, q_t, active, best_score, best_idx)
            continue

        tree_3d = cKDTree(d_xyz_slice)
        s_min_raw, local_idx_raw = tree_3d.query(q_xyz[active], k=1)
        s_min = np.asarray(s_min_raw, dtype=np.float64)
        cand_global = lo + np.asarray(local_idx_raw, dtype=np.int64)
        cand_score = s_min + np.abs(q_t[active] - d_t[cand_global])

        improved = cand_score < best_score[active]
        if np.any(improved):
            upd = active[improved]
            best_score[upd] = cand_score[improved]
            best_idx[upd] = cand_global[improved]

        # When all donors in this slice share one timestamp, |q_t - d_t| == dt_lb identically
        if t_min == t_max:
            continue

        spatial_budget = best_score[active] - dt_lb[active]
        maybe = np.flatnonzero(s_min < spatial_budget + 1e-9)
        for m_pos in maybe:
            qi = int(active[m_pos])
            radius = float(spatial_budget[m_pos]) * (1.0 + 1e-12) + 1e-9
            hits = tree_3d.query_ball_point(q_xyz[qi], r=radius)
            if not hits:
                continue
            hit_arr = lo + np.asarray(hits, dtype=np.int64)
            scores = np.linalg.norm(q_xyz[qi] - d_xyz[hit_arr], axis=1) + np.abs(q_t[qi] - d_t[hit_arr])
            min_pos = int(np.argmin(scores))
            if scores[min_pos] < best_score[qi]:
                best_score[qi] = float(scores[min_pos])
                best_idx[qi] = int(hit_arr[min_pos])

    return order[best_idx]


def transform_asv_dataset(
    df: pl.DataFrame,
    time_weight_m_per_hr: float = TIME_TO_METERS_PER_HOUR,
) -> TransformResult:
    """Filter ASV rows, normalize columns/timestamps, borrow missing winds, and sort.

    Steps:
    1. Parse ``sounding_id`` leading 14 digits (``YYYYMMDDHHMMSS``) to UTC
       ``Datetime("us", "UTC")``; print a warning if any value has fewer than 16 digits.
    2. Select rows where ``orbit`` matches ``^(asv[^-]*)-.*`` and rename group 1 to ``asv_id``.
       Raises ``ValueError`` if no rows match.
    3. For ASV rows missing finite ``u_wind`` or ``v_wind``, borrow both components as a
       pair from the nearest source row in spacetime. Convert space to time via
       TIME_TO_METERS_PER_HOUR, which is based on wind speed.
       "Nearest" = Any row with finite timestamp, lat, lon, u_wind, v_wind) minimizing
       ``||ECEF_q - ECEF_d||_2 + |t_hours_q - t_hours_d| * time_weight_m_per_hr``.
    4. Rename ``xco2`` to ``co2_1``, order columns as ``OUTPUT_COLUMNS``, and sort by
       ``("timestamp", "asv_id")``.
    """
    missing = [col for col in SELECTED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Input dataset is missing required columns: {missing}.")
    if time_weight_m_per_hr <= 0.0 or not math.isfinite(time_weight_m_per_hr):
        raise ValueError(f"time_weight_m_per_hr must be finite and > 0, got {time_weight_m_per_hr}.")

    sid_str = pl.col("sounding_id").cast(pl.String).str.strip_chars()
    short_stats = df.select(
        short_count=(sid_str.is_not_null() & (sid_str.str.len_chars() < _EXPECTED_SOUNDING_ID_LEN)).sum(),
        sample_short=sid_str.filter(
            sid_str.is_not_null() & (sid_str.str.len_chars() < _EXPECTED_SOUNDING_ID_LEN)
        ).first(),
    )
    short_count = int(short_stats["short_count"][0])
    if short_count > 0:
        sample_short = short_stats["sample_short"][0]
        print(
            f"WARNING: Found {short_count:,} sounding_id value(s) shorter than "
            f"{_EXPECTED_SOUNDING_ID_LEN} digits (e.g. {sample_short!r}); "
            f"truncating to the leading {_TIMESTAMP_DIGITS} digits."
        )

    parsed = df.with_columns(
        timestamp=sid_str.str.slice(0, _TIMESTAMP_DIGITS).str.to_datetime(
            "%Y%m%d%H%M%S",
            time_zone="UTC",
            strict=False,
        ),
        asv_id=pl.col("orbit").cast(pl.String).str.extract(ASV_ORBIT_PATTERN, 1),
    )

    asv_df = parsed.filter(pl.col("asv_id").is_not_null())
    if asv_df.height == 0:
        raise ValueError(f"No rows matched ASV orbit pattern {ASV_ORBIT_PATTERN!r}.")

    valid_wind_expr = pl.col("u_wind").is_finite().fill_null(False) & pl.col("v_wind").is_finite().fill_null(False)
    valid_geo_ts_expr = (
        pl.col("timestamp").is_not_null()
        & pl.col("latitude").is_finite().fill_null(False)
        & pl.col("longitude").is_finite().fill_null(False)
    )

    needs_wind_mask = asv_df.select((~valid_wind_expr).alias("needs"))["needs"].to_numpy()
    u_out = asv_df["u_wind"].cast(pl.Float64).to_numpy().copy()
    v_out = asv_df["v_wind"].cast(pl.Float64).to_numpy().copy()
    borrowed_wind_data: dict[str, int | float] = {"row_count": 0, "donor_row_count": 0}

    if np.any(needs_wind_mask):
        targets = asv_df.filter(~valid_wind_expr)
        invalid_target_count = int(targets.select((~valid_geo_ts_expr).sum().alias("bad"))["bad"][0])
        if invalid_target_count > 0:
            raise ValueError(
                f"{invalid_target_count:,} ASV row(s) needing borrowed wind have null or "
                "non-finite timestamp, latitude, or longitude."
            )

        donors = parsed.filter(valid_geo_ts_expr & valid_wind_expr)
        if donors.height == 0:
            raise ValueError("ASV rows require borrowed winds, but no valid donor rows exist in the dataset.")

        donor_epoch_us = donors["timestamp"].dt.epoch("us").to_numpy()
        target_epoch_us = targets["timestamp"].dt.epoch("us").to_numpy()
        ref_us = int(donor_epoch_us[0])
        donor_t_m = ((donor_epoch_us - ref_us) / _US_PER_HOUR) * time_weight_m_per_hr
        target_t_m = ((target_epoch_us - ref_us) / _US_PER_HOUR) * time_weight_m_per_hr

        donor_xyz = latlon_to_ecef(donors["latitude"].to_numpy(), donors["longitude"].to_numpy())
        target_xyz = latlon_to_ecef(targets["latitude"].to_numpy(), targets["longitude"].to_numpy())

        nearest_idx = find_nearest_spatiotemporal(donor_xyz, donor_t_m, target_xyz, target_t_m)
        donor_u = donors["u_wind"].cast(pl.Float64).to_numpy()
        donor_v = donors["v_wind"].cast(pl.Float64).to_numpy()
        u_out[needs_wind_mask] = donor_u[nearest_idx]
        v_out[needs_wind_mask] = donor_v[nearest_idx]

        dt_hr = np.abs(target_t_m - donor_t_m[nearest_idx]) / time_weight_m_per_hr
        spatial_km = np.linalg.norm(target_xyz - donor_xyz[nearest_idx], axis=1) / 1_000.0
        score_km = spatial_km + (dt_hr * time_weight_m_per_hr) / 1_000.0
        borrowed_wind_data = {
            "row_count": targets.height,
            "donor_row_count": donors.height,
            "spatial_distance_max_km": float(np.max(spatial_km)),
            "spatial_distance_median_km": float(np.median(spatial_km)),
            "temporal_distance_max_hr": float(np.max(dt_hr)),
            "temporal_distance_median_hr": float(np.median(dt_hr)),
            "combined_score_max_km": float(np.max(score_km)),
            "combined_score_median_km": float(np.median(score_km)),
        }
        print(
            f"Borrowed wind for {targets.height:,} of {asv_df.height:,} ASV row(s) from {donors.height:,} donor row(s):"
        )
        print(
            f"  Spatial distance (km):  median={float(np.median(spatial_km)):.2f}, max={float(np.max(spatial_km)):.2f}"
        )
        print(f"  Temporal distance (hr): median={float(np.median(dt_hr)):.2f}, max={float(np.max(dt_hr)):.2f}")
        print(f"  Combined score (km):    median={float(np.median(score_km)):.2f}, max={float(np.max(score_km)):.2f}")

    result_df = (
        asv_df.with_columns(
            pl.Series("u_wind", u_out, dtype=pl.Float64),
            pl.Series("v_wind", v_out, dtype=pl.Float64),
        )
        .rename({"xco2": "co2_1"})
        .select(OUTPUT_COLUMNS)
        .sort(["timestamp", "asv_id"])
    )
    return TransformResult(df=result_df, borrowed_wind_data=borrowed_wind_data)


def build_column_metadata(df: pl.DataFrame) -> dict[str, dict[str, Any]]:
    """Build per-column manifest statistics for a DataFrame."""
    columns_meta: dict[str, dict[str, Any]] = {}
    for col in df.columns:
        dtype = df.schema[col]
        series = df[col]
        col_min: str | float | None = None
        col_max: str | float | None = None

        if isinstance(dtype, pl.Datetime):
            stats = df.select(
                min=pl.col(col).min().dt.strftime(CSV_DATETIME_FORMAT),
                max=pl.col(col).max().dt.strftime(CSV_DATETIME_FORMAT),
            )
            col_min = stats["min"][0]
            col_max = stats["max"][0]
        elif dtype.is_numeric():
            stats = df.select(
                min=pl.col(col).min().cast(pl.Float64),
                max=pl.col(col).max().cast(pl.Float64),
            )
            col_min = stats["min"][0]
            col_max = stats["max"][0]

        columns_meta[col] = {
            "dtype": str(dtype),
            "min": col_min,
            "max": col_max,
            "count": int(series.count()),
            "null_count": int(series.null_count()),
        }
    return columns_meta


def ingest_dataset(
    url: str,
    output_csv_path: Path,
    columns: Sequence[str] = SELECTED_COLUMNS,
) -> pl.DataFrame:
    """Download the dataset once, transform ASV rows, save CSV and ``.meta.json5`` sidecar.

    Serializes source provenance and output manifest metadata as pretty-printed JSON5
    (2-space indent, unquoted identifier keys, no trailing commas, preserving ``NaN`` and
    ``±Infinity``), writes it to ``<stem>.meta.json5`` beside ``output_csv_path``, and
    prints the exact same JSON5 document to stdout.
    """
    fetched = fetch_csv_bytes(url)

    schema_overrides: dict[str, type[pl.DataType]] = {}
    for col in ("orbit", "sounding_id"):
        if col in columns:
            schema_overrides[col] = pl.String
    for col in ("latitude", "longitude", "xco2", "u_wind", "v_wind"):
        if col in columns:
            schema_overrides[col] = pl.Float64
    raw_df = pl.read_csv(
        fetched.stream,
        columns=list(columns),
        schema_overrides=schema_overrides,
    )

    transformed = transform_asv_dataset(raw_df)
    df = transformed.df

    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(output_csv_path, datetime_format=CSV_DATETIME_FORMAT)

    total_bytes = output_csv_path.stat().st_size
    asv_ids = sorted(df["asv_id"].drop_nulls().unique().to_list())
    metadata = {
        "title": "Ingested ASV data",
        "created_at": datetime.now(UTC).strftime(CSV_DATETIME_FORMAT),
        "provenance": {
            "sources": [
                {
                    "requested_url": fetched.requested_url,
                    "resolved_url": fetched.resolved_url,
                    "downloaded_at_utc": fetched.downloaded_at_utc,
                    "http_last_modified": fetched.http_last_modified,
                    "content_type": fetched.content_type,
                }
            ]
        },
        "manifest": {
            "output_filename": output_csv_path.name,
            "file_size": total_bytes,
            "row_count": len(df),
            "columns": build_column_metadata(df),
            "stats": {
                "asv_ids": asv_ids,
                "borrowed_wind_data": transformed.borrowed_wind_data,
            },
        },
    }

    meta_text = json5.dumps(
        metadata,
        indent=2,
        quote_keys=False,
        allow_nan=True,
        trailing_commas=False,
    )
    meta_path = output_csv_path.with_name(f"{output_csv_path.stem}.meta.json5")
    meta_path.write_text(f"{meta_text}\n", encoding="utf-8")
    print(meta_text)

    return df


def print_sample_urls() -> None:
    """Print example averaged and raw dataset URLs for the Baja 2026 window."""
    average = compose_dataset_url(region="Baja", year=2026, start_month=1, end_month=3, category="data_averaged")
    raw = compose_dataset_url(region="Baja", year=2026, start_month=1, end_month=3, category="data_raw")
    print(average)
    print(raw)


# TODO: Add CLI argparse if needed.
def ingest_dataset_url() -> None:
    """Download the raw Baja 2026 dataset, transform ASV rows, and save to CSV."""
    # Dataset categories: 'data_averaged', 'data_raw', 'rss_wind_data', MBLH 'era5', ...
    # NOTE: data_averaged has 15- instead of 16-digit sounding_id values (timestamps).
    dataset_url = compose_dataset_url(region="Baja", year=2026, start_month=1, end_month=3, category="data_raw")
    output_file = Path("data/baja_asv_2026.csv")

    ingest_dataset(url=dataset_url, output_csv_path=output_file)
