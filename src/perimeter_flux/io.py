"""CSV + JSON5 sidecar I/O and CLI runner (`acpf-run`) for the ACPF pipeline."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import json5
import polars as pl

from perimeter_flux.config import (
    DEFAULT_MBLH_M,
    DEFAULT_RENDEZVOUS_MAX_DISTANCE_M,
    ACPFConfig,
    ErrorBar,
    FluxMethod,
    WindMode,
)
from perimeter_flux.ingest import CSV_DATETIME_FORMAT, build_column_metadata
from perimeter_flux.pipeline import ACPFResult, compute_acpf, summarize_acpf_totals

_REQUIRED_ASV_INPUT_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "asv_id",
    "latitude",
    "longitude",
    "u_wind",
    "v_wind",
)
_REQUIRED_MET_INPUT_COLUMNS: tuple[str, ...] = ("timestamp", "mblh_m")

_TABLE_TITLES: dict[str, str] = {
    "summary": "Campaign-level ACPF totals (strict measured and duration-scaled CDR)",
    "hourly": "Hourly ACPF perimeter flux, net CDRR, geometry, meteorology, and ErrorBar QA",
    "rendezvous": "Rover rendezvous intervals with station-keeper minus rover CO2 and wind differences",
    "edges": "Per-period CCW convex-hull edge geometry, outward normals, winds, and edge fluxes",
    "aligned_asvs": "Per-period aligned station-keeper and rover positions, CO2, winds, and QA flags",
}


def _ensure_utc_us_timestamp(df: pl.DataFrame) -> pl.DataFrame:
    dtype = df.schema["timestamp"]
    if isinstance(dtype, pl.String):
        ts_expr = pl.col("timestamp").str.to_datetime(time_zone="UTC", strict=True).cast(pl.Datetime("us", "UTC"))
    elif isinstance(dtype, pl.Datetime):
        if dtype.time_zone is None:
            ts_expr = pl.col("timestamp").cast(pl.Datetime("us")).dt.replace_time_zone("UTC")
        else:
            ts_expr = pl.col("timestamp").dt.convert_time_zone("UTC").cast(pl.Datetime("us", "UTC"))
    else:
        raise TypeError(f"Column 'timestamp' must be Datetime or ISO-8601 String, got {dtype}.")
    return df.with_columns(ts_expr.alias("timestamp"))


def read_ingested_asv_csv(csv_path: Path) -> tuple[pl.DataFrame, dict[str, Any] | None]:
    """Read an ingested ASV CSV (and sibling ``<stem>.meta.json5`` if present).

    Adds a null ``co2_2`` column when absent and preserves any extra columns
    (such as temperature sensors for future compensation).
    """
    path = Path(csv_path)
    df = pl.read_csv(path, try_parse_dates=True)
    missing = [c for c in _REQUIRED_ASV_INPUT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Input ASV CSV {path} is missing required columns: {missing}.")
    if "co2_1" not in df.columns and "co2_2" not in df.columns:
        raise ValueError(f"Input ASV CSV {path} must contain at least one CO2 column ('co2_1' or 'co2_2').")

    df = _ensure_utc_us_timestamp(df)
    if "co2_2" not in df.columns:
        df = df.with_columns(pl.lit(None, dtype=pl.Float64).alias("co2_2"))

    meta_path = path.with_name(f"{path.stem}.meta.json5")
    input_meta: dict[str, Any] | None = None
    if meta_path.exists():
        loaded = json5.loads(meta_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            input_meta = loaded
    return df, input_meta


def read_met_csv(csv_path: Path) -> pl.DataFrame:
    """Read an optional external meteorological CSV with ``timestamp`` and ``mblh_m``."""
    path = Path(csv_path)
    df = pl.read_csv(path, try_parse_dates=True)
    missing = [c for c in _REQUIRED_MET_INPUT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Input meteorological CSV {path} is missing required columns: {missing}.")
    return _ensure_utc_us_timestamp(df)


def _format_summary_dict(summary_df: pl.DataFrame) -> dict[str, Any]:
    row = summary_df.row(0, named=True)
    out: dict[str, Any] = {}
    for key, val in row.items():
        if isinstance(val, datetime):
            out[key] = val.astimezone(UTC).strftime(CSV_DATETIME_FORMAT)
        else:
            out[key] = val
    return out


def write_acpf_output(
    result: ACPFResult,
    output_dir: Path,
    *,
    stem: str = "acpf",
    config: ACPFConfig,
    max_error_bar: ErrorBar = ErrorBar.TWO_ASV_EXTRAPOLATED,
    input_meta: dict[str, Any] | None = None,
    input_csv_path: Path | None = None,
    met_source: str = "constant_default",
) -> Path:
    """Write the 5 ACPF CSV tables and ``<stem>.meta.json5`` sidecar to ``output_dir``."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_df = summarize_acpf_totals(
        result.hourly,
        time_interval=config.time_interval,
        max_error_bar=max_error_bar,
        n_rendezvous=result.rendezvous.height,
    )

    tables: dict[str, pl.DataFrame] = {
        "summary": summary_df,
        "hourly": result.hourly,
        "rendezvous": result.rendezvous,
        "edges": result.edges,
        "aligned_asvs": result.aligned_asvs,
    }

    manifests: dict[str, dict[str, Any]] = {}
    for name, df in tables.items():
        csv_file = out_dir / f"{name}.csv"
        df.write_csv(csv_file, datetime_format=CSV_DATETIME_FORMAT)
        manifests[name] = {
            "title": _TABLE_TITLES[name],
            "filename": csv_file.name,
            "file_size": csv_file.stat().st_size,
            "row_count": df.height,
            "columns": build_column_metadata(df),
        }

    metadata: dict[str, Any] = {
        "title": "ACPF computation output bundle",
        "created_at": datetime.now(UTC).strftime(CSV_DATETIME_FORMAT),
        "provenance": {
            "input_csv": str(input_csv_path) if input_csv_path is not None else None,
            "met_source": met_source,
            "input_meta": input_meta,
        },
        "config": {
            "time_interval_hours": config.time_interval.total_seconds() / 3600.0,
            "max_interp_gap_hours": config.max_interp_gap.total_seconds() / 3600.0,
            "met_max_interp_gap_hours": config.met_max_interp_gap.total_seconds() / 3600.0,
            "interpolation_method": config.interpolation_method.value,
            "wind_mode": config.wind_mode.value,
            "flux_method": config.flux_method.value,
            "default_mblh_m": config.default_mblh_m,
            "default_t_air_k": config.default_t_air_k,
            "default_p_atm_pa": config.default_p_atm_pa,
            "rover_asv_id_requested": config.rover_asv_id,
            "rover_asv_id_resolved": result.rover_asv_id,
            "rendezvous_max_distance_m": config.rendezvous_max_distance_m,
            "max_error_bar": max_error_bar.value,
        },
        "summary": _format_summary_dict(summary_df),
        "manifests": manifests,
    }

    meta_text = json5.dumps(
        metadata,
        indent=2,
        quote_keys=False,
        allow_nan=True,
        trailing_commas=False,
    )
    meta_path = out_dir / f"{stem}.meta.json5"
    meta_path.write_text(f"{meta_text}\n", encoding="utf-8")
    return meta_path


def run_acpf_from_csv(
    input_csv: Path,
    output_dir: Path,
    *,
    met_csv: Path | None = None,
    config: ACPFConfig | None = None,
    stem: str = "acpf",
    max_error_bar: ErrorBar = ErrorBar.TWO_ASV_EXTRAPOLATED,
) -> ACPFResult:
    """Load ingested ASV CSV (and optional met CSV), run ACPF, and write the output bundle.

    Defaults ``rover_asv_id`` to ``"auto"`` when ``config`` is omitted (resolving to
    ``"none"`` for 2 ASVs, alphabetically last ID for >= 3 ASVs, or raising
    ``ValueError`` for < 2 ASVs).
    """
    eff_config = ACPFConfig(rover_asv_id="auto") if config is None else config
    asv_df, input_meta = read_ingested_asv_csv(input_csv)
    if met_csv is not None:
        met_df: pl.DataFrame | None = read_met_csv(met_csv)
        met_source = str(met_csv)
    else:
        met_df = None
        met_source = "constant_default"

    result = compute_acpf(asv_df, met_df, config=eff_config)
    write_acpf_output(
        result,
        output_dir,
        stem=stem,
        config=eff_config,
        max_error_bar=max_error_bar,
        input_meta=input_meta,
        input_csv_path=Path(input_csv),
        met_source=met_source,
    )
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point registered as ``acpf-run`` in ``pyproject.toml``."""
    parser = argparse.ArgumentParser(
        prog="acpf-run",
        description="Run the ACPF pipeline on an ingested ASV CSV and write 5 CSVs + .meta.json5.",
    )
    parser.add_argument("input_csv", type=Path, help="Path to ingested ASV CSV file.")
    parser.add_argument("output_dir", type=Path, help="Directory to write ACPF output bundle.")
    parser.add_argument("--met-csv", type=Path, default=None, help="Optional meteorological CSV file.")
    parser.add_argument("--stem", default="acpf", help="Sidecar metadata stem (<stem>.meta.json5).")
    parser.add_argument(
        "--rover",
        default="auto",
        help="Rover ASV selector: auto (default), none, last, or explicit asv_id.",
    )
    parser.add_argument(
        "--mblh",
        type=float,
        default=DEFAULT_MBLH_M,
        help=f"Fallback constant MBLH in meters when --met-csv is omitted (default: {DEFAULT_MBLH_M}).",
    )
    parser.add_argument(
        "--rendezvous-km",
        type=float,
        default=DEFAULT_RENDEZVOUS_MAX_DISTANCE_M * 1e-3,
        help=f"Rendezvous distance gate in km (default: {DEFAULT_RENDEZVOUS_MAX_DISTANCE_M * 1e-3:g}).",
    )
    parser.add_argument(
        "--flux-method",
        choices=[m.value for m in FluxMethod],
        default=FluxMethod.WIND_TRAVEL_TIME.value,
        help="Cross-period flux estimator.",
    )
    parser.add_argument(
        "--wind-mode",
        choices=[m.value for m in WindMode],
        default=WindMode.UNIFORM_MEAN.value,
        help="Horizontal wind field mode.",
    )
    parser.add_argument(
        "--max-error-bar",
        choices=[eb.value for eb in ErrorBar],
        default=ErrorBar.TWO_ASV_EXTRAPOLATED.value,
        help="Maximum ErrorBar severity included in summary totals.",
    )
    args = parser.parse_args(argv)

    cfg = replace(
        ACPFConfig(),
        rover_asv_id=str(args.rover),
        default_mblh_m=float(args.mblh),
        rendezvous_max_distance_m=float(args.rendezvous_km) * 1_000.0,
        flux_method=FluxMethod(args.flux_method),
        wind_mode=WindMode(args.wind_mode),
    )
    run_acpf_from_csv(
        args.input_csv,
        args.output_dir,
        met_csv=args.met_csv,
        config=cfg,
        stem=str(args.stem),
        max_error_bar=ErrorBar(args.max_error_bar),
    )
    meta_path = Path(args.output_dir) / f"{args.stem}.meta.json5"
    print(f"Wrote ACPF output bundle to {args.output_dir} ({meta_path})")
    return 0
