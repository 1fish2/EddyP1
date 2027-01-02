"""Reusable Altair visualization builders and summary helpers for ACPF exploration.

All chart builders accept Polars DataFrames produced by ``perimeter_flux.pipeline``
and sanitize ``NaN`` / ``±inf`` / ``pl.Enum`` columns before rendering so every
chart validates cleanly against the Vega-Lite JSON schema (``to_dict(validate=True)``)
with zero browser JSON errors.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Literal

import altair as alt
import polars as pl

from perimeter_flux.config import ERROR_BAR_DTYPE, PSEUDO_ASV_PREFIX, ErrorBar

if TYPE_CHECKING:
    from perimeter_flux.pipeline import MethodComparisonResult

ERROR_BAR_DOMAIN: list[str] = [eb.value for eb in ErrorBar]
ERROR_BAR_COLORS: list[str] = [
    "#2ca02c",  # stable (green)
    "#ff7f0e",  # unstable_wind_or_mblh (amber)
    "#d62728",  # co2_sensor_discrepancy (red)
    "#9467bd",  # two_asv_extrapolated (purple)
    "#7f7f7f",  # insufficient_asvs (gray)
]
ERROR_BAR_SHAPES: list[str] = [
    "circle",
    "triangle-up",
    "diamond",
    "square",
    "cross",
]

_ARROW_SVG: str = "M0,-5 L3.5,4 L0,2 L-3.5,4 Z"


def _sanitize_for_altair(df: pl.DataFrame) -> pl.DataFrame:
    """Convert Polars Enum columns to String and map NaN/Inf floats to JSON-safe nulls."""
    exprs: list[pl.Expr] = []
    for name, dtype in df.schema.items():
        if isinstance(dtype, pl.Enum):
            exprs.append(pl.col(name).cast(pl.String).alias(name))
        elif dtype in (pl.Float64, pl.Float32):
            exprs.append(pl.when(pl.col(name).is_finite()).then(pl.col(name)).otherwise(None).alias(name))
    return df.with_columns(exprs) if exprs else df


def step_index(
    current: int,
    delta: int,
    *,
    max_idx: int,
    min_idx: int = 0,
) -> int:
    """Return ``current + delta`` clamped to ``[min_idx, max_idx]``.

    Args:
        current: Current integer index.
        delta: Signed step increment (e.g., -1 or +1).
        max_idx: Inclusive upper bound.
        min_idx: Inclusive lower bound (defaults to 0).

    Raises:
        ValueError: If ``max_idx < min_idx``.
    """
    if max_idx < min_idx:
        raise ValueError(f"max_idx ({max_idx}) must be >= min_idx ({min_idx})")
    return max(min_idx, min(max_idx, current + delta))


def compute_kpis(
    hourly_df: pl.DataFrame,
    *,
    expected_cdrr_tco2_hr: float | None = None,
    ground_truth_df: pl.DataFrame | None = None,
    max_error_bar: ErrorBar = ErrorBar.STABLE,
) -> dict[str, float | int | None]:
    """Compute high-level KPI metrics for the ACPF overview banner."""
    n_periods = hourly_df.height
    if n_periods == 0:
        return {
            "n_periods": 0,
            "n_stable": 0,
            "n_included": 0,
            "n_backfilled": 0,
            "mean_transit_hours": float("nan"),
            "mean_stable_lateral_cdrr": float("nan"),
            "mean_stable_net_cdrr": float("nan"),
            "mean_included_lateral_cdrr": float("nan"),
            "mean_included_net_cdrr": float("nan"),
            "expected_cdrr_tco2_hr": expected_cdrr_tco2_hr,
            "mean_net_error_tco2_hr": None,
        }

    eb_typed = (
        hourly_df
        if hourly_df.schema["error_bar"] == ERROR_BAR_DTYPE
        else hourly_df.with_columns(pl.col("error_bar").cast(ERROR_BAR_DTYPE))
    )
    stable_df = eb_typed.filter(pl.col("error_bar") == ErrorBar.STABLE)
    included_df = eb_typed.filter(pl.col("error_bar") <= max_error_bar)
    n_stable = stable_df.height
    n_included = included_df.height
    n_backfilled = int(hourly_df["is_startup_backfilled"].sum()) if "is_startup_backfilled" in hourly_df.columns else 0

    def _col_mean(df: pl.DataFrame, col: str) -> float:
        if col not in df.columns:
            return float("nan")
        valid = df.filter(pl.col(col).is_finite())[col]
        return float(valid.to_numpy().mean()) if valid.len() > 0 else float("nan")

    mean_lat = _col_mean(stable_df, "lateral_cdrr_tco2_hr")
    mean_net = _col_mean(stable_df, "net_cdrr_tco2_hr")
    mean_inc_lat = _col_mean(included_df, "lateral_cdrr_tco2_hr")
    mean_inc_net = _col_mean(included_df, "net_cdrr_tco2_hr")
    mean_transit = _col_mean(included_df, "mean_transit_hours")

    eff_expected = expected_cdrr_tco2_hr
    if eff_expected is None and ground_truth_df is not None and ground_truth_df.height > 0:
        gt_joined = (
            included_df.select(["period_start", "net_cdrr_tco2_hr"])
            .join(
                ground_truth_df.select(["period_start", "expected_cdrr_tco2_hr"]),
                on="period_start",
                how="inner",
            )
            .filter(pl.col("net_cdrr_tco2_hr").is_finite() & pl.col("expected_cdrr_tco2_hr").is_finite())
        )
        if gt_joined.height > 0:
            eff_expected = float(gt_joined["expected_cdrr_tco2_hr"].to_numpy().mean())
            valid_inc_net = float(gt_joined["net_cdrr_tco2_hr"].to_numpy().mean())
            err: float | None = valid_inc_net - eff_expected
        else:
            err = None
    else:
        err = (mean_inc_net - eff_expected) if (eff_expected is not None and math.isfinite(mean_inc_net)) else None
    return {
        "n_periods": n_periods,
        "n_stable": n_stable,
        "n_included": n_included,
        "n_backfilled": n_backfilled,
        "mean_transit_hours": mean_transit,
        "mean_stable_lateral_cdrr": mean_lat,
        "mean_stable_net_cdrr": mean_net,
        "mean_included_lateral_cdrr": mean_inc_lat,
        "mean_included_net_cdrr": mean_inc_net,
        "expected_cdrr_tco2_hr": eff_expected,
        "mean_net_error_tco2_hr": err,
    }


def build_sensor_reliability_table(aligned_asvs_df: pl.DataFrame) -> pl.DataFrame:
    """Build a per-ASV CO2 sensor reliability summary table (real ASVs only).

    Output columns:
        asv_id (String): Real platform identifier [identifier].
        role (String): ``"Rover"`` or ``"Station-Keeper"`` [label].
        n_periods (Int64): Total aligned periods for this ASV [count].
        n_flagged_periods (Int64): Periods with ``co2_sensor_flagged == True`` [count].
        n_single_sensor_periods (Int64): Periods with exactly one finite CO2 sensor [count].
        max_finite_diff_ppm (Float64): Maximum finite ``|co2_1 - co2_2|`` [ppm].
        mean_finite_diff_ppm (Float64): Mean finite ``|co2_1 - co2_2|`` [ppm].
        mean_wind_constancy (Float64): Mean finite intra-period wind vector constancy [dimensionless, 0..1].
        pct_on_hull (Float64): Percentage of periods on the perimeter hull [percent, 0..100].
    """
    schema = pl.Schema(
        {
            "asv_id": pl.String,
            "role": pl.String,
            "n_periods": pl.Int64,
            "n_flagged_periods": pl.Int64,
            "n_single_sensor_periods": pl.Int64,
            "max_finite_diff_ppm": pl.Float64,
            "mean_finite_diff_ppm": pl.Float64,
            "mean_wind_constancy": pl.Float64,
            "pct_on_hull": pl.Float64,
        }
    )
    real_df = aligned_asvs_df.filter(~pl.col("asv_id").str.starts_with(PSEUDO_ASV_PREFIX))
    if real_df.height == 0:
        return pl.DataFrame(schema=schema)

    if "is_rover" not in real_df.columns:
        real_df = real_df.with_columns(pl.lit(False).alias("is_rover"))

    finite_diff = pl.when(pl.col("co2_sensor_diff_ppm").is_finite()).then(pl.col("co2_sensor_diff_ppm"))
    finite_const = pl.when(pl.col("wind_constancy").is_finite()).then(pl.col("wind_constancy"))
    is_single_sensor = pl.col("co2_1").is_finite() ^ pl.col("co2_2").is_finite()
    return (
        real_df.group_by("asv_id")
        .agg(
            pl.when(pl.col("is_rover").any()).then(pl.lit("Rover")).otherwise(pl.lit("Station-Keeper")).alias("role"),
            pl.len().cast(pl.Int64).alias("n_periods"),
            pl.col("co2_sensor_flagged").sum().cast(pl.Int64).alias("n_flagged_periods"),
            is_single_sensor.sum().cast(pl.Int64).alias("n_single_sensor_periods"),
            finite_diff.max().round(3).alias("max_finite_diff_ppm"),
            finite_diff.mean().round(3).alias("mean_finite_diff_ppm"),
            finite_const.mean().round(3).alias("mean_wind_constancy"),
            (pl.col("on_hull").mean() * 100.0).round(1).alias("pct_on_hull"),
        )
        .sort("asv_id")
    )


def build_hourly_cdrr_chart(
    hourly_df: pl.DataFrame,
    *,
    expected_cdrr_tco2_hr: float | None = None,
    ground_truth_df: pl.DataFrame | None = None,
    title: str = "Hourly CDRR (Φ_lat & Φ_net) by Ordered ErrorBar Severity",
) -> alt.LayerChart | alt.FacetChart:
    """Build Panel 1: hourly lateral & net CDRR with ErrorBar color/shape encoding."""
    clean = _sanitize_for_altair(hourly_df)
    marker_df = clean.with_columns(
        pl.coalesce(
            pl.col("net_cdrr_tco2_hr"),
            pl.col("lateral_cdrr_tco2_hr"),
            pl.lit(0.0),
        ).alias("marker_y")
    )

    zero_rule = (
        alt.Chart(pl.DataFrame({"y": [0.0]}))
        .mark_rule(color="#888888", strokeDash=[3, 3], strokeWidth=1)
        .encode(y="y:Q")
    )

    lat_line = (
        alt.Chart(clean)
        .mark_line(strokeDash=[5, 3], color="#4c78a8", opacity=0.75, strokeWidth=1.8)
        .encode(
            x=alt.X("period_start:T", title="UTC Period Start"),
            y=alt.Y("lateral_cdrr_tco2_hr:Q", title="CDRR (tCO₂ / hr)"),
            tooltip=[
                alt.Tooltip("period_start:T", title="Period (UTC)"),
                alt.Tooltip("lateral_cdrr_tco2_hr:Q", format=".2f", title="Lateral Φ_lat"),
                alt.Tooltip("net_cdrr_tco2_hr:Q", format=".2f", title="Net Φ_net"),
                alt.Tooltip("error_bar:N", title="ErrorBar"),
            ],
        )
    )

    net_line = (
        alt.Chart(clean)
        .mark_line(color="#1f3b5c", strokeWidth=2.2)
        .encode(
            x=alt.X("period_start:T", title="UTC Period Start"),
            y=alt.Y("net_cdrr_tco2_hr:Q", title="CDRR (tCO₂ / hr)"),
        )
    )

    point_tooltips = [
        alt.Tooltip("period_start:T", title="Period (UTC)"),
        alt.Tooltip("error_bar:N", title="ErrorBar"),
        alt.Tooltip("lateral_cdrr_tco2_hr:Q", format=".2f", title="Φ_lat (tCO₂/hr)"),
        alt.Tooltip("storage_flux_tco2_hr:Q", format=".2f", title="Φ_stor (tCO₂/hr)"),
        alt.Tooltip("net_cdrr_tco2_hr:Q", format=".2f", title="Φ_net (tCO₂/hr)"),
        alt.Tooltip("n_asvs_total:Q", title="ASVs Total"),
        alt.Tooltip("n_asvs_hull:Q", title="ASVs on Hull"),
        alt.Tooltip("wind_dir_delta_deg:Q", format=".1f", title="Δθ Wind (°)"),
        alt.Tooltip("max_co2_sensor_diff_ppm:Q", format=".2f", title="Max ΔCO₂ (ppm)"),
    ]
    if "mean_transit_hours" in hourly_df.columns:
        point_tooltips.append(alt.Tooltip("mean_transit_hours:Q", format=".2f", title="Mean Transit τ (hr)"))
    if "is_startup_backfilled" in hourly_df.columns:
        point_tooltips.append(alt.Tooltip("is_startup_backfilled:N", title="Startup Backfilled"))

    error_points = (
        alt.Chart(marker_df)
        .mark_point(filled=True, size=85, stroke="white", strokeWidth=0.6)
        .encode(
            x=alt.X("period_start:T", title="UTC Period Start"),
            y=alt.Y("marker_y:Q", title="CDRR (tCO₂ / hr)"),
            color=alt.Color(
                "error_bar:N",
                title="ErrorBar (Severity)",
                scale=alt.Scale(domain=ERROR_BAR_DOMAIN, range=ERROR_BAR_COLORS),
                sort=ERROR_BAR_DOMAIN,
            ),
            shape=alt.Shape(
                "error_bar:N",
                title="ErrorBar (Severity)",
                scale=alt.Scale(domain=ERROR_BAR_DOMAIN, range=ERROR_BAR_SHAPES),
                sort=ERROR_BAR_DOMAIN,
            ),
            tooltip=point_tooltips,
        )
    )

    layers: list[alt.Chart] = [zero_rule, lat_line, net_line, error_points]
    if ground_truth_df is not None and ground_truth_df.height > 0:
        gt_clean = _sanitize_for_altair(ground_truth_df.select(["period_start", "expected_cdrr_tco2_hr"]))
        gt_line = (
            alt.Chart(gt_clean)
            .mark_line(color="#2ca02c", strokeDash=[6, 4], strokeWidth=1.9)
            .encode(
                x=alt.X("period_start:T", title="UTC Period Start"),
                y=alt.Y("expected_cdrr_tco2_hr:Q", title="CDRR (tCO₂ / hr)"),
                tooltip=[
                    alt.Tooltip("period_start:T", title="Period (UTC)"),
                    alt.Tooltip("expected_cdrr_tco2_hr:Q", format=".2f", title="Ground Truth CDRR"),
                ],
            )
        )
        layers.append(gt_line)
    elif expected_cdrr_tco2_hr is not None and math.isfinite(expected_cdrr_tco2_hr):
        gt_rule = (
            alt.Chart(pl.DataFrame({"y": [float(expected_cdrr_tco2_hr)]}))
            .mark_rule(color="#2ca02c", strokeDash=[6, 4], strokeWidth=1.8)
            .encode(y="y:Q")
        )
        layers.append(gt_rule)

    return alt.layer(*layers).properties(title=title, width=760, height=320)


def build_polygon_flux_map(
    edges_df: pl.DataFrame,
    aligned_asvs_df: pl.DataFrame,
    hourly_df: pl.DataFrame,
    selected_period: datetime,
    *,
    rendezvous_df: pl.DataFrame | None = None,
) -> alt.LayerChart | alt.FacetChart:
    """Build Panel 2: local EN (km) CCW convex hull, outward normals, wind vectors, rover trail, and per-edge flux."""
    edges_p = _sanitize_for_altair(edges_df.filter(pl.col("period_start") == selected_period))
    aligned_with_rover = (
        aligned_asvs_df
        if "is_rover" in aligned_asvs_df.columns
        else aligned_asvs_df.with_columns(pl.lit(False).alias("is_rover"))
    )
    asvs_p = _sanitize_for_altair(aligned_with_rover.filter(pl.col("period_start") == selected_period))
    hour_p = _sanitize_for_altair(hourly_df.filter(pl.col("period_start") == selected_period))

    if asvs_p.height == 0:
        empty_note = (
            alt.Chart(pl.DataFrame({"x": [0.0], "y": [0.0], "msg": ["No valid ASVs in selected period"]}))
            .mark_text(fontSize=13, color="#666666")
            .encode(
                x=alt.X("x:Q", title="East (km)"),
                y=alt.Y("y:Q", title="North (km)"),
                text="msg:N",
            )
        )
        return alt.layer(empty_note).properties(
            title=f"Selected Period Polygon & Edge Flux Map ({selected_period.strftime('%Y-%m-%d %H:%M UTC')})",
            width=540,
            height=460,
        )

    rover_trail = _sanitize_for_altair(
        aligned_with_rover.filter(pl.col("is_rover") & pl.col("x_km").is_finite() & pl.col("y_km").is_finite()).sort(
            "period_start"
        )
    )

    # Compute symmetric map bounds & vector arrow scale from ASV + rover coordinates
    xs_all = (
        pl.concat([asvs_p["x_km"], rover_trail["x_km"]]).drop_nulls()
        if rover_trail.height > 0
        else asvs_p["x_km"].drop_nulls()
    )
    ys_all = (
        pl.concat([asvs_p["y_km"], rover_trail["y_km"]]).drop_nulls()
        if rover_trail.height > 0
        else asvs_p["y_km"].drop_nulls()
    )
    max_extent = max(
        float(xs_all.abs().to_numpy().max()) if xs_all.len() > 0 else 100.0,
        float(ys_all.abs().to_numpy().max()) if ys_all.len() > 0 else 100.0,
        10.0,
    )
    pad = max_extent * 1.38
    axis_domain = [-pad, pad]
    normal_len_km = max_extent * 0.22
    wind_scale_km_per_ms = max_extent * 0.032

    x_enc = alt.X("x_km:Q", title="East (km)", scale=alt.Scale(domain=axis_domain))
    y_enc = alt.Y("y_km:Q", title="North (km)", scale=alt.Scale(domain=axis_domain))

    layers: list[alt.Chart] = []

    if rover_trail.height >= 2:
        layers.append(
            alt.Chart(rover_trail)
            .mark_line(color="#ff7f0e", strokeDash=[4, 3], strokeWidth=1.5, opacity=0.65)
            .encode(
                x=x_enc,
                y=y_enc,
                order="period_start:T",
            )
        )

    if edges_p.height > 0:
        flux_vals = edges_p["edge_outward_flux_tco2_hr"].drop_nulls()
        max_flux = max(float(flux_vals.abs().to_numpy().max()) if flux_vals.len() > 0 else 1.0, 1.0)

        edges_enriched = edges_p.with_columns(
            (pl.col("mid_x_km") + pl.col("normal_x") * normal_len_km).alias("nx_end_km"),
            (pl.col("mid_y_km") + pl.col("normal_y") * normal_len_km).alias("ny_end_km"),
            ((pl.arctan2(pl.col("normal_x"), pl.col("normal_y")) * (180.0 / math.pi)) % 360.0).alias(
                "normal_angle_deg"
            ),
            pl.format(
                "{} t/h",
                pl.col("edge_outward_flux_tco2_hr").round(1),
            ).alias("flux_label"),
        )

        finite_edges = edges_enriched.filter(pl.col("edge_outward_flux_tco2_hr").is_not_null())
        null_edges = edges_enriched.filter(pl.col("edge_outward_flux_tco2_hr").is_null())

        edge_tooltips = [
            alt.Tooltip("edge_idx:Q", title="Edge # (CCW)"),
            alt.Tooltip("start_asv_id:N", title="Start ASV"),
            alt.Tooltip("end_asv_id:N", title="End ASV"),
            alt.Tooltip("edge_length_km:Q", format=".1f", title="Length (km)"),
            alt.Tooltip("edge_co2_ppm:Q", format=".2f", title="Edge CO₂ (ppm)"),
            alt.Tooltip("wind_dot_normal_m_s:Q", format=".2f", title="w · n (m/s)"),
            alt.Tooltip(
                "edge_outward_flux_tco2_hr:Q",
                format=".2f",
                title="Outward Flux (tCO₂/hr)",
            ),
        ]
        if "lagrangian_cdrr_tco2_hr" in edges_p.columns:
            edge_tooltips.append(
                alt.Tooltip("lagrangian_cdrr_tco2_hr:Q", format=".2f", title="Lagrangian Edge CDRR (tCO₂/hr)")
            )
        if "edge_mean_transit_hours" in edges_p.columns:
            edge_tooltips.append(alt.Tooltip("edge_mean_transit_hours:Q", format=".2f", title="Edge Mean Transit (hr)"))

        if finite_edges.height > 0:
            # Hull perimeter segments colored by outward edge flux (blue = inflow, red = outflow)
            edge_rules = (
                alt.Chart(finite_edges)
                .mark_rule(strokeWidth=4.5, strokeCap="round")
                .encode(
                    x=alt.X("x1_km:Q", title="East (km)", scale=alt.Scale(domain=axis_domain)),
                    y=alt.Y("y1_km:Q", title="North (km)", scale=alt.Scale(domain=axis_domain)),
                    x2="x2_km:Q",
                    y2="y2_km:Q",
                    color=alt.Color(
                        "edge_outward_flux_tco2_hr:Q",
                        title="Outward Edge Flux (tCO₂/hr)",
                        scale=alt.Scale(
                            scheme="redblue",
                            reverse=True,
                            domain=[-max_flux, max_flux],
                        ),
                    ),
                    tooltip=edge_tooltips,
                )
            )
            layers.append(edge_rules)

        if null_edges.height > 0:
            # Misaligned-wind diamond outline rendered in neutral dashed gray
            null_rules = (
                alt.Chart(null_edges)
                .mark_rule(color="#888888", strokeWidth=3.0, strokeDash=[6, 4])
                .encode(
                    x=alt.X("x1_km:Q", title="East (km)", scale=alt.Scale(domain=axis_domain)),
                    y=alt.Y("y1_km:Q", title="North (km)", scale=alt.Scale(domain=axis_domain)),
                    x2="x2_km:Q",
                    y2="y2_km:Q",
                    tooltip=edge_tooltips[:6],
                )
            )
            layers.append(null_rules)

        # Outward unit normal shafts & arrowheads
        normal_shafts = (
            alt.Chart(edges_enriched)
            .mark_rule(color="#444444", strokeWidth=1.5, strokeDash=[3, 2])
            .encode(
                x="mid_x_km:Q",
                y="mid_y_km:Q",
                x2="nx_end_km:Q",
                y2="ny_end_km:Q",
            )
        )
        normal_heads = (
            alt.Chart(edges_enriched)
            .mark_point(shape=_ARROW_SVG, filled=True, size=60, color="#444444")
            .encode(
                x="nx_end_km:Q",
                y="ny_end_km:Q",
                angle=alt.Angle("normal_angle_deg:Q", scale=alt.Scale(domain=[0, 360], range=[0, 360])),
            )
        )
        layers.extend([normal_shafts, normal_heads])

        if finite_edges.height > 0:
            edge_labels = (
                alt.Chart(finite_edges)
                .mark_text(fontSize=10, fontWeight="bold", dy=-8, color="#222222")
                .encode(
                    x="mid_x_km:Q",
                    y="mid_y_km:Q",
                    text="flux_label:N",
                )
            )
            layers.append(edge_labels)

    # Per-ASV wind arrows and ASV markers (distinguishing Hull vs Pseudo-ASV vs Interior vs Rover)
    role_domain = ["Hull", "Pseudo-ASV", "Interior", "Rover"]
    role_shapes = ["circle", "triangle-up", "diamond", "cross"]
    role_fills = ["#111111", "#9467bd", "#e377c2", "#ff7f0e"]

    asvs_enriched = asvs_p.with_columns(
        pl.when(pl.col("asv_id").str.starts_with(PSEUDO_ASV_PREFIX))
        .then(pl.lit("Pseudo-ASV"))
        .when(pl.col("is_rover"))
        .then(pl.lit("Rover"))
        .when(pl.col("on_hull"))
        .then(pl.lit("Hull"))
        .otherwise(pl.lit("Interior"))
        .alias("role"),
        (pl.col("x_km") + pl.col("u_wind") * wind_scale_km_per_ms).alias("wx_end_km"),
        (pl.col("y_km") + pl.col("v_wind") * wind_scale_km_per_ms).alias("wy_end_km"),
        ((pl.arctan2(pl.col("u_wind"), pl.col("v_wind")) * (180.0 / math.pi)) % 360.0).alias("wind_angle_deg"),
        pl.when(pl.col("is_rover"))
        .then(pl.format("{} [Rover] ({} ppm)", pl.col("asv_id"), pl.col("co2_ppm").round(2)))
        .otherwise(pl.format("{} ({} ppm)", pl.col("asv_id"), pl.col("co2_ppm").round(2)))
        .alias("asv_label"),
    )

    # Highlight active rendezvous proximity links overlapping [selected_period, selected_period + 1 hr]
    if rendezvous_df is not None and rendezvous_df.height > 0:
        period_end = selected_period + timedelta(hours=1)
        active_rdv = rendezvous_df.filter(
            (pl.col("start_time") <= period_end) & (pl.col("end_time") >= selected_period)
        )
        if active_rdv.height > 0:
            pos_by_id = {
                str(r["asv_id"]): (r["x_km"], r["y_km"])
                for r in asvs_p.iter_rows(named=True)
                if r["x_km"] is not None and r["y_km"] is not None
            }
            link_rows: list[dict[str, object]] = []
            for rdv_row in active_rdv.iter_rows(named=True):
                sk_id = str(rdv_row["station_keeper_asv_id"])
                rv_id = str(rdv_row["rover_asv_id"])
                if sk_id in pos_by_id and rv_id in pos_by_id:
                    sx, sy = pos_by_id[sk_id]
                    rx, ry = pos_by_id[rv_id]
                    link_rows.append(
                        {
                            "x1_km": sx,
                            "y1_km": sy,
                            "x2_km": rx,
                            "y2_km": ry,
                            "station_keeper_asv_id": sk_id,
                            "rover_asv_id": rv_id,
                            "min_distance_km": rdv_row["min_distance_km"],
                            "mean_co2_diff_ppm": rdv_row["mean_co2_diff_ppm"],
                        }
                    )
            if link_rows:
                rdv_links_df = _sanitize_for_altair(pl.DataFrame(link_rows))
                layers.append(
                    alt.Chart(rdv_links_df)
                    .mark_rule(color="#d62728", strokeDash=[5, 3], strokeWidth=2.5)
                    .encode(
                        x=alt.X("x1_km:Q", title="East (km)", scale=alt.Scale(domain=axis_domain)),
                        y=alt.Y("y1_km:Q", title="North (km)", scale=alt.Scale(domain=axis_domain)),
                        x2="x2_km:Q",
                        y2="y2_km:Q",
                        tooltip=[
                            alt.Tooltip("station_keeper_asv_id:N", title="Station-Keeper"),
                            alt.Tooltip("rover_asv_id:N", title="Rover"),
                            alt.Tooltip("min_distance_km:Q", format=".2f", title="Min Distance (km)"),
                            alt.Tooltip("mean_co2_diff_ppm:Q", format=".3f", title="Mean ΔCO₂ sk-rv (ppm)"),
                        ],
                    )
                )

    real_wind_df = asvs_enriched.filter(~pl.col("asv_id").str.starts_with(PSEUDO_ASV_PREFIX))
    pseudo_wind_df = asvs_enriched.filter(pl.col("asv_id").str.starts_with(PSEUDO_ASV_PREFIX))

    if real_wind_df.height > 0:
        layers.append(
            alt.Chart(real_wind_df)
            .mark_rule(color="#1f77b4", strokeWidth=2.0, opacity=0.8)
            .encode(x="x_km:Q", y="y_km:Q", x2="wx_end_km:Q", y2="wy_end_km:Q")
        )
        layers.append(
            alt.Chart(real_wind_df)
            .mark_point(shape=_ARROW_SVG, filled=True, size=75, color="#1f77b4", opacity=0.9)
            .encode(
                x="wx_end_km:Q",
                y="wy_end_km:Q",
                angle=alt.Angle("wind_angle_deg:Q", scale=alt.Scale(domain=[0, 360], range=[0, 360])),
            )
        )

    if pseudo_wind_df.height > 0:
        layers.append(
            alt.Chart(pseudo_wind_df)
            .mark_rule(color="#9467bd", strokeWidth=1.6, strokeDash=[4, 3], opacity=0.75)
            .encode(x="x_km:Q", y="y_km:Q", x2="wx_end_km:Q", y2="wy_end_km:Q")
        )
        layers.append(
            alt.Chart(pseudo_wind_df)
            .mark_point(shape=_ARROW_SVG, filled=True, size=65, color="#9467bd", opacity=0.85)
            .encode(
                x="wx_end_km:Q",
                y="wy_end_km:Q",
                angle=alt.Angle("wind_angle_deg:Q", scale=alt.Scale(domain=[0, 360], range=[0, 360])),
            )
        )

    asv_points = (
        alt.Chart(asvs_enriched)
        .mark_point(filled=True, size=140, stroke="#111111", strokeWidth=1.2)
        .encode(
            x=x_enc,
            y=y_enc,
            shape=alt.Shape(
                "role:N",
                title="ASV Role",
                scale=alt.Scale(domain=role_domain, range=role_shapes),
            ),
            fill=alt.Fill(
                "role:N",
                title="ASV Role",
                scale=alt.Scale(domain=role_domain, range=role_fills),
            ),
            tooltip=[
                alt.Tooltip("asv_id:N", title="ASV"),
                alt.Tooltip("role:N", title="Role"),
                alt.Tooltip("co2_ppm:Q", format=".2f", title="CO₂ (ppm)"),
                alt.Tooltip("u_wind:Q", format=".2f", title="u Wind (m/s)"),
                alt.Tooltip("v_wind:Q", format=".2f", title="v Wind (m/s)"),
                alt.Tooltip("wind_constancy:Q", format=".3f", title="Wind Constancy"),
                alt.Tooltip("co2_sensor_flagged:N", title="CO₂ Flagged"),
            ],
        )
    )
    asv_labels = (
        alt.Chart(asvs_enriched)
        .mark_text(fontSize=11, fontWeight="bold", dy=-12, color="#111111")
        .encode(x="x_km:Q", y="y_km:Q", text="asv_label:N")
    )
    layers.extend([asv_points, asv_labels])

    # Polygon-mean wind vector at origin (0, 0)
    if hour_p.height > 0:
        u_mean = hour_p["mean_wind_u"][0]
        v_mean = hour_p["mean_wind_v"][0]
        if u_mean is not None and v_mean is not None and math.hypot(u_mean, v_mean) > 1e-6:
            mean_df = pl.DataFrame(
                {
                    "x0": [0.0],
                    "y0": [0.0],
                    "x1": [u_mean * wind_scale_km_per_ms * 1.4],
                    "y1": [v_mean * wind_scale_km_per_ms * 1.4],
                    "angle": [(math.degrees(math.atan2(u_mean, v_mean))) % 360.0],
                    "label": [f"Mean w ({math.hypot(u_mean, v_mean):.1f} m/s)"],
                }
            )
            layers.append(
                alt.Chart(mean_df)
                .mark_rule(color="#009e73", strokeWidth=3.0)
                .encode(x="x0:Q", y="y0:Q", x2="x1:Q", y2="y1:Q")
            )
            layers.append(
                alt.Chart(mean_df)
                .mark_point(shape=_ARROW_SVG, filled=True, size=110, color="#009e73")
                .encode(
                    x="x1:Q",
                    y="y1:Q",
                    angle=alt.Angle("angle:Q", scale=alt.Scale(domain=[0, 360], range=[0, 360])),
                )
            )
            layers.append(
                alt.Chart(mean_df)
                .mark_text(fontSize=10, fontWeight="bold", dy=14, color="#009e73")
                .encode(x="x0:Q", y="y0:Q", text="label:N")
            )

    eb_str = str(hour_p["error_bar"][0]) if hour_p.height > 0 else "n/a"
    start_id = hour_p["hull_start_asv_id"][0] if hour_p.height > 0 else None
    subtitle = (
        f"ErrorBar: {eb_str} | Hull start: {start_id or 'none'} | "
        f"Blue = inflow, Red = outflow, Dashed = outward normal n_e"
    )
    return alt.layer(*layers).properties(
        title=alt.TitleParams(
            text=f"Polygon Perimeter & Edge Flux Map ({selected_period.strftime('%Y-%m-%d %H:%M UTC')})",
            subtitle=subtitle,
        ),
        width=540,
        height=460,
    )


def build_storage_cancellation_chart(
    hourly_df: pl.DataFrame,
    window_summary_df: pl.DataFrame,
) -> alt.VConcatChart:
    """Build Panel 3: overlaid Φ_lat, Φ_stor, Φ_net, rolling τ_win mean + synchronized box CO2."""
    h_clean = _sanitize_for_altair(hourly_df)
    w_clean = _sanitize_for_altair(window_summary_df)

    joined = h_clean.join(
        w_clean.select(["period_start", "mean_net_cdrr_tco2_hr"]),
        on="period_start",
        how="left",
    )

    flux_long = joined.select(
        [
            "period_start",
            pl.col("lateral_cdrr_tco2_hr").alias("Lateral Φ_lat"),
            pl.col("storage_flux_tco2_hr").alias("Storage Φ_stor"),
            pl.col("net_cdrr_tco2_hr").alias("Net Φ_net"),
            pl.col("mean_net_cdrr_tco2_hr").alias("Rolling τ_win Mean Φ_net"),
        ]
    ).unpivot(index="period_start", variable_name="component", value_name="flux_tco2_hr")

    comp_domain = [
        "Lateral Φ_lat",
        "Storage Φ_stor",
        "Net Φ_net",
        "Rolling τ_win Mean Φ_net",
    ]
    comp_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]

    zero_rule = alt.Chart(pl.DataFrame({"y": [0.0]})).mark_rule(color="#888888", strokeDash=[3, 3]).encode(y="y:Q")
    flux_lines = (
        alt.Chart(flux_long)
        .mark_line(strokeWidth=2.2)
        .encode(
            x=alt.X("period_start:T", title=""),
            y=alt.Y("flux_tco2_hr:Q", title="Flux (tCO₂ / hr)"),
            color=alt.Color(
                "component:N",
                title="Flux Component",
                scale=alt.Scale(domain=comp_domain, range=comp_colors),
                sort=comp_domain,
            ),
            tooltip=[
                alt.Tooltip("period_start:T", title="Period (UTC)"),
                alt.Tooltip("component:N", title="Component"),
                alt.Tooltip("flux_tco2_hr:Q", format=".2f", title="Flux (tCO₂/hr)"),
            ],
        )
    )
    top_panel = (zero_rule + flux_lines).properties(
        title="Flux Decomposition: Lateral, Storage, Net & Rolling Mean CDRR",
        width=760,
        height=260,
    )

    co2_long = h_clean.select(
        [
            "period_start",
            pl.col("box_mean_co2_ppm").alias("Box Mean c̄_box (all valid ASVs)"),
            pl.col("co2_ref_ppm").alias("Hull Ref c_ref (hull vertices)"),
        ]
    ).unpivot(index="period_start", variable_name="series", value_name="co2_ppm")

    bottom_panel = (
        alt.Chart(co2_long)
        .mark_line(strokeWidth=2.0)
        .encode(
            x=alt.X("period_start:T", title="UTC Period Start"),
            y=alt.Y("co2_ppm:Q", title="CO₂ (ppm)", scale=alt.Scale(zero=False)),
            color=alt.Color("series:N", title="CO₂ Series"),
            strokeDash=alt.StrokeDash("series:N", legend=None),
            tooltip=[
                alt.Tooltip("period_start:T", title="Period (UTC)"),
                alt.Tooltip("series:N", title="Series"),
                alt.Tooltip("co2_ppm:Q", format=".3f", title="CO₂ (ppm)"),
            ],
        )
        .properties(title="Box-Mean & Hull-Reference CO₂ Concentration", width=760, height=170)
    )

    return alt.vconcat(top_panel, bottom_panel).resolve_scale(color="independent")  # ty: ignore[invalid-explicit-return]


def build_co2_sensor_comparison_chart(
    aligned_asvs_df: pl.DataFrame,
    *,
    max_co2_sensor_diff_ppm: float = 2.0,
) -> alt.VConcatChart:
    """Build Panel 4: per-ASV CO2 channels and dual-sensor |co2_1 - co2_2| discrepancy vs. threshold."""
    real_asvs_df = aligned_asvs_df.filter(~pl.col("asv_id").str.starts_with(PSEUDO_ASV_PREFIX))
    clean = _sanitize_for_altair(real_asvs_df)

    has_dual_pairs = real_asvs_df.filter(pl.col("co2_sensor_diff_ppm").is_finite()).height > 0
    has_co2_2 = real_asvs_df.filter(pl.col("co2_2").is_finite()).height > 0

    # Top panel: co2_1 (solid) and optional co2_2 (dashed) per ASV
    channels_long = clean.select(["period_start", "asv_id", "co2_1", "co2_2"]).unpivot(
        index=["period_start", "asv_id"], variable_name="channel", value_name="co2_ppm"
    )
    top_title = (
        "Per-ASV Dual-Sensor CO₂ Channels (co2_1 solid, co2_2 dashed)"
        if has_co2_2
        else "Per-ASV CO₂ Channel (Single-Sensor Configuration: co2_1 only)"
    )
    top_panel = (
        alt.Chart(channels_long)
        .mark_line(strokeWidth=1.8)
        .encode(
            x=alt.X("period_start:T", title=""),
            y=alt.Y("co2_ppm:Q", title="CO₂ (ppm)", scale=alt.Scale(zero=False)),
            color=alt.Color("asv_id:N", title="ASV"),
            strokeDash=alt.StrokeDash(
                "channel:N",
                title="Sensor Channel",
                scale=alt.Scale(domain=["co2_1", "co2_2"], range=[[1, 0], [5, 3]]),
            ),
            tooltip=[
                alt.Tooltip("period_start:T", title="Period (UTC)"),
                alt.Tooltip("asv_id:N", title="ASV"),
                alt.Tooltip("channel:N", title="Channel"),
                alt.Tooltip("co2_ppm:Q", format=".2f", title="CO₂ (ppm)"),
            ],
        )
        .properties(title=top_title, width=760, height=230)
    )

    # Bottom panel: finite |co2_1 - co2_2| plus neutral single-sensor markers only for
    # ASVs that otherwise report dual-sensor pairs (so 1-sensor fleets stay uncluttered).
    finite_diffs = real_asvs_df.filter(pl.col("co2_sensor_diff_ppm").is_finite())
    dual_asv_ids = finite_diffs["asv_id"].unique().to_list() if finite_diffs.height > 0 else []
    max_finite = float(finite_diffs["co2_sensor_diff_ppm"].to_numpy().max()) if finite_diffs.height > 0 else 0.0
    single_y = max(max_co2_sensor_diff_ppm * 1.25, max_finite * 1.05, 2.5)

    single_sensor_mask = (pl.col("co2_1").is_finite() ^ pl.col("co2_2").is_finite()) & pl.col("asv_id").is_in(
        dual_asv_ids
    )
    single_sensor_df = _sanitize_for_altair(
        real_asvs_df.filter(single_sensor_mask).with_columns(
            pl.lit(single_y).alias("single_y"),
            pl.lit("Single active CO₂ sensor (unflagged)").alias("status"),
        )
    )

    diff_line = (
        alt.Chart(clean)
        .mark_line(point=True, strokeWidth=1.8)
        .encode(
            x=alt.X("period_start:T", title="UTC Period Start"),
            y=alt.Y("co2_sensor_diff_ppm:Q", title="|co2_1 - co2_2| (ppm)"),
            color=alt.Color("asv_id:N", legend=None),
            tooltip=[
                alt.Tooltip("period_start:T", title="Period (UTC)"),
                alt.Tooltip("asv_id:N", title="ASV"),
                alt.Tooltip("co2_sensor_diff_ppm:Q", format=".3f", title="|ΔCO₂| (ppm)"),
                alt.Tooltip("co2_sensor_flagged:N", title="Flagged"),
            ],
        )
    )

    thresh_rule = (
        alt.Chart(pl.DataFrame({"y": [float(max_co2_sensor_diff_ppm)]}))
        .mark_rule(color="#d62728", strokeDash=[6, 3], strokeWidth=2.0)
        .encode(y="y:Q")
    )

    single_marks = (
        alt.Chart(single_sensor_df)
        .mark_point(shape="circle", size=70, filled=False, strokeWidth=1.8)
        .encode(
            x=alt.X("period_start:T", title="UTC Period Start"),
            y=alt.Y("single_y:Q", title="|co2_1 - co2_2| (ppm)"),
            color=alt.Color("asv_id:N", legend=None),
            tooltip=[
                alt.Tooltip("period_start:T", title="Period (UTC)"),
                alt.Tooltip("asv_id:N", title="ASV"),
                alt.Tooltip("status:N", title="Status"),
            ],
        )
    )

    bottom_title = (
        f"Dual-Sensor CO₂ Discrepancy vs. Threshold ({max_co2_sensor_diff_ppm:.1f} ppm; ○ = single active sensor)"
        if has_dual_pairs
        else "Dual-Sensor CO₂ Discrepancy (N/A — single active CO₂ sensor per ASV; no discrepancies)"
    )
    bottom_panel = (diff_line + thresh_rule + single_marks).properties(
        title=bottom_title,
        width=760,
        height=210,
    )

    return alt.vconcat(top_panel, bottom_panel)


def build_method_comparison_chart(
    comparison: MethodComparisonResult,
    *,
    scope: Literal["post_warmup", "full_duration"] = "post_warmup",
) -> alt.VConcatChart:
    """Build Panel 5: head-to-head Wind-Travel-Time vs. Column-Storage comparison & residuals."""
    wtt_res = comparison.wtt_strict if scope == "post_warmup" else comparison.wtt_backfill
    wtt_label = "Wind-Travel-Time (Strict)" if scope == "post_warmup" else "Wind-Travel-Time (Startup Backfill)"

    wtt_h = _sanitize_for_altair(wtt_res.hourly)
    stor_h = _sanitize_for_altair(comparison.column_storage.hourly)

    # Align Column-Storage strictly to non-warmup hours when scope == "post_warmup"
    if scope == "post_warmup" and wtt_h.height > 0:
        valid_mask = wtt_h.select(["period_start", pl.col("net_cdrr_tco2_hr").is_not_null().alias("_wtt_ok")])
        stor_top = (
            stor_h.join(valid_mask, on="period_start", how="left")
            .with_columns(
                pl.when(pl.col("_wtt_ok")).then(pl.col("net_cdrr_tco2_hr")).otherwise(None).alias("net_cdrr_tco2_hr")
            )
            .drop("_wtt_ok")
        )
    else:
        stor_top = stor_h

    series_frames: list[pl.DataFrame] = [
        wtt_h.select(
            [
                "period_start",
                pl.lit(wtt_label).alias("method_label"),
                pl.col("net_cdrr_tco2_hr").alias("cdrr_tco2_hr"),
            ]
        ),
        stor_top.select(
            [
                "period_start",
                pl.lit("Column Storage").alias("method_label"),
                pl.col("net_cdrr_tco2_hr").alias("cdrr_tco2_hr"),
            ]
        ),
    ]
    method_domain = [wtt_label, "Column Storage"]
    method_colors = ["#1f3b5c", "#d95f02"]
    method_dashes = [[1, 0], [5, 3]]

    has_gt = comparison.ground_truth is not None and comparison.ground_truth.height > 0
    if has_gt and comparison.ground_truth is not None:
        gt_clean = _sanitize_for_altair(comparison.ground_truth.select(["period_start", "expected_cdrr_tco2_hr"]))
        if scope == "post_warmup" and wtt_h.height > 0:
            gt_top = (
                gt_clean.join(
                    wtt_h.select(["period_start", pl.col("net_cdrr_tco2_hr").is_not_null().alias("_wtt_ok")]),
                    on="period_start",
                    how="left",
                )
                .with_columns(
                    pl.when(pl.col("_wtt_ok"))
                    .then(pl.col("expected_cdrr_tco2_hr"))
                    .otherwise(None)
                    .alias("expected_cdrr_tco2_hr")
                )
                .drop("_wtt_ok")
            )
        else:
            gt_top = gt_clean
        series_frames.append(
            gt_top.select(
                [
                    "period_start",
                    pl.lit("Ground Truth").alias("method_label"),
                    pl.col("expected_cdrr_tco2_hr").alias("cdrr_tco2_hr"),
                ]
            )
        )
        method_domain.append("Ground Truth")
        method_colors.append("#2ca02c")
        method_dashes.append([6, 4])

    comp_long = pl.concat(series_frames, how="vertical")
    zero_rule = alt.Chart(pl.DataFrame({"y": [0.0]})).mark_rule(color="#888888", strokeDash=[3, 3]).encode(y="y:Q")
    comp_lines = (
        alt.Chart(comp_long)
        .mark_line(strokeWidth=2.2)
        .encode(
            x=alt.X("period_start:T", title=""),
            y=alt.Y("cdrr_tco2_hr:Q", title="Net CDRR (tCO₂ / hr)"),
            color=alt.Color(
                "method_label:N",
                title="Estimator",
                scale=alt.Scale(domain=method_domain, range=method_colors),
                sort=method_domain,
            ),
            strokeDash=alt.StrokeDash(
                "method_label:N",
                legend=None,
                scale=alt.Scale(domain=method_domain, range=method_dashes),
            ),
            tooltip=[
                alt.Tooltip("period_start:T", title="Period (UTC)"),
                alt.Tooltip("method_label:N", title="Estimator"),
                alt.Tooltip("cdrr_tco2_hr:Q", format=".2f", title="Net CDRR (tCO₂/hr)"),
            ],
        )
    )

    top_layers: list[alt.Chart] = [zero_rule, comp_lines]
    if scope == "full_duration" and "is_startup_backfilled" in wtt_h.columns:
        backfilled_pts = wtt_h.filter(pl.col("is_startup_backfilled") & pl.col("net_cdrr_tco2_hr").is_not_null())
        if backfilled_pts.height > 0:
            top_layers.append(
                alt.Chart(backfilled_pts)
                .mark_point(filled=True, size=65, color="#ff7f0e", shape="triangle-up")
                .encode(
                    x="period_start:T",
                    y="net_cdrr_tco2_hr:Q",
                    tooltip=[
                        alt.Tooltip("period_start:T", title="Backfilled Startup Hour"),
                        alt.Tooltip("net_cdrr_tco2_hr:Q", format=".2f", title="Backfilled CDRR (tCO₂/hr)"),
                    ],
                )
            )

    scope_title = "Post-Warmup Science Hours" if scope == "post_warmup" else "Full Duration (with Startup Backfill)"
    top_panel = alt.layer(*top_layers).properties(
        title=f"Method Comparison ({scope_title}): Wind-Travel-Time vs. Column Storage",
        width=760,
        height=260,
    )

    if has_gt and comparison.ground_truth is not None:
        gt_base = _sanitize_for_altair(comparison.ground_truth.select(["period_start", "expected_cdrr_tco2_hr"]))
        res_frames = [
            wtt_h.select(["period_start", "net_cdrr_tco2_hr"])
            .join(gt_base, on="period_start", how="inner")
            .select(
                [
                    "period_start",
                    pl.lit(wtt_label).alias("diag_method"),
                    (pl.col("net_cdrr_tco2_hr") - pl.col("expected_cdrr_tco2_hr")).alias("residual_tco2_hr"),
                ]
            ),
            stor_top.select(["period_start", "net_cdrr_tco2_hr"])
            .join(gt_base, on="period_start", how="inner")
            .select(
                [
                    "period_start",
                    pl.lit("Column Storage").alias("diag_method"),
                    (pl.col("net_cdrr_tco2_hr") - pl.col("expected_cdrr_tco2_hr")).alias("residual_tco2_hr"),
                ]
            ),
        ]
        res_long = pl.concat(res_frames, how="vertical")
        res_lines = (
            alt.Chart(res_long)
            .mark_line(strokeWidth=1.9)
            .encode(
                x=alt.X("period_start:T", title="UTC Period Start"),
                y=alt.Y("residual_tco2_hr:Q", title="Error (Est − GT, tCO₂/hr)"),
                color=alt.Color(
                    "diag_method:N",
                    legend=None,
                    scale=alt.Scale(domain=[wtt_label, "Column Storage"], range=["#1f3b5c", "#d95f02"]),
                ),
                strokeDash=alt.StrokeDash(
                    "diag_method:N",
                    legend=None,
                    scale=alt.Scale(domain=[wtt_label, "Column Storage"], range=[[1, 0], [5, 3]]),
                ),
                tooltip=[
                    alt.Tooltip("period_start:T", title="Period (UTC)"),
                    alt.Tooltip("diag_method:N", title="Estimator"),
                    alt.Tooltip("residual_tco2_hr:Q", format=".2f", title="Residual (tCO₂/hr)"),
                ],
            )
        )
        bottom_panel = (zero_rule + res_lines).properties(
            title="Hourly Estimation Residual (Estimated Net CDRR − Enclosed Ocean Ground Truth)",
            width=760,
            height=180,
        )
    else:
        transit_src = (
            wtt_h
            if "mean_transit_hours" in wtt_h.columns
            else wtt_h.with_columns(pl.lit(None, dtype=pl.Float64).alias("mean_transit_hours"))
        )
        bottom_panel = (
            alt.Chart(transit_src)
            .mark_line(strokeWidth=2.0, color="#1f3b5c")
            .encode(
                x=alt.X("period_start:T", title="UTC Period Start"),
                y=alt.Y("mean_transit_hours:Q", title="Mean Transit τ (hr)"),
                tooltip=[
                    alt.Tooltip("period_start:T", title="Period (UTC)"),
                    alt.Tooltip("mean_transit_hours:Q", format=".2f", title="Mean Transit τ (hr)"),
                ],
            )
            .properties(
                title="WTT Parcel Mean Wind Transit Time Across Hull τ (hr)",
                width=760,
                height=180,
            )
        )

    return alt.vconcat(top_panel, bottom_panel).resolve_scale(color="independent")  # ty: ignore[invalid-explicit-return]
