"""Stage 3L: Lagrangian wind-travel-time back-trajectory streamtube integration.

Computes net surface Carbon Dioxide Removal Rate (CDRR) by pairing each
downwind convex-hull edge sub-segment with its corresponding upwind boundary
concentration measured at the wind's transit lag across the polygon. Uses
100% perimeter-ASV historical wind trajectories (or external wind in
``WindMode.EXTERNAL``) projected into each period's shared local ENU frame.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from perimeter_flux.config import (
    DEFAULT_STREAMTUBE_QUAD_ORDER,
    KG_PER_S_TO_T_PER_HR,
    MIN_WIND_SPEED_EPS,
    ACPFConfig,
    ErrorBar,
    WindMode,
)
from perimeter_flux.flux import PeriodFluxResult, co2_mass_per_ppm_kg_m3
from perimeter_flux.geodesy import project_latlon_to_fixed_en


@dataclass(frozen=True, slots=True)
class ProjectedHull:
    """Convex-hull geometry and reconciled vertex CO2 projected into Period k's ENU frame."""

    vertices_xy: NDArray[np.float64]
    edges_v0: NDArray[np.float64]
    edges_d: NDArray[np.float64]
    edges_len2: NDArray[np.float64]
    normals: NDArray[np.float64]
    vertex_co2: NDArray[np.float64]
    vertex_co2_flagged: NDArray[np.bool_]
    is_extrapolated: bool


@dataclass(frozen=True, slots=True)
class StepPointEvaluator:
    """Evaluates a parcel's backward position within one integration step."""

    x_curr: NDArray[np.float64]
    w_hi: NDArray[np.float64]
    dw: NDArray[np.float64]
    w_bar: NDArray[np.float64]
    step_dt: float
    use_quadratic_grazing: bool

    def __call__(self, alpha: float) -> NDArray[np.float64]:
        if self.use_quadratic_grazing:
            return self.x_curr - self.step_dt * (alpha * self.w_hi + (0.5 * alpha * alpha) * self.dw)
        return self.x_curr - (alpha * self.step_dt) * self.w_bar


@dataclass(frozen=True, slots=True)
class StepSignedDistance:
    """Evaluates linearly interpolated signed inward hull distance along a step."""

    pt_at: StepPointEvaluator
    hull_hi: ProjectedHull
    hull_lo: ProjectedHull
    is_stationary: bool

    def __call__(self, alpha: float) -> float:
        pt = self.pt_at(alpha)
        if self.is_stationary:
            return signed_inward_distance(pt, self.hull_hi)
        return (1.0 - alpha) * signed_inward_distance(pt, self.hull_hi) + alpha * signed_inward_distance(
            pt, self.hull_lo
        )


@dataclass(slots=True)
class PeriodHullCache:
    """Lazy per-period cache projecting historical hulls into period k's ENU frame."""

    stage2_results: Sequence[PeriodFluxResult]
    period_idx: int
    period_result: PeriodFluxResult
    _cache: dict[int, ProjectedHull | None] = field(default_factory=dict, init=False, repr=False)

    def __call__(self, m_idx: int) -> ProjectedHull | None:
        if m_idx not in self._cache:
            r_m = self.stage2_results[m_idx]
            same_origin = m_idx == self.period_idx or (
                math.isfinite(r_m.origin_lat_deg)
                and math.isfinite(r_m.origin_lon_deg)
                and math.isclose(r_m.origin_lat_deg, self.period_result.origin_lat_deg, abs_tol=1e-12, rel_tol=0.0)
                and math.isclose(r_m.origin_lon_deg, self.period_result.origin_lon_deg, abs_tol=1e-12, rel_tol=0.0)
            )
            self._cache[m_idx] = _project_hull_to_origin(
                r_m,
                self.period_result.origin_lat_deg,
                self.period_result.origin_lon_deg,
                is_same_origin=same_origin,
            )
        return self._cache[m_idx]


@dataclass(frozen=True, slots=True)
class LagrangianEdgeOutput:
    """Per-edge Lagrangian drawdown flux, mean parcel transit hours, and upwind CO2."""

    lagrangian_cdrr_tco2_hr: float
    edge_mean_transit_hours: float
    edge_upwind_co2_ppm: float


@dataclass(frozen=True, slots=True)
class LagrangianSeriesResult:
    """Complete multi-period Stage 3L Lagrangian wind-travel-time output arrays."""

    net_cdrr_tco2_hr: NDArray[np.float64]
    net_cdrr_tco2_km2_hr: NDArray[np.float64]
    mean_transit_hours: NDArray[np.float64]
    max_transit_hours: NDArray[np.float64]
    is_startup_backfilled: NDArray[np.bool_]
    final_error_bars: list[ErrorBar]
    edge_outputs: list[tuple[LagrangianEdgeOutput, ...]]


@dataclass(frozen=True, slots=True)
class ParcelTraceResult:
    """Outcome of tracing a single downwind quadrature parcel backward to upwind entry."""

    status: str  # "ok" | "warmup" | "gap" | "stagnant"
    tau_sec: float = float("nan")
    upwind_co2_ppm: float = float("nan")
    col_mean_kg_m2_ppm: float = float("nan")
    is_backfilled: bool = False
    upwind_co2_flagged: bool = False
    transit_unstable: bool = False
    transit_extrapolated: bool = False


def compute_streamtube_quadrature_nodes(
    edge_v0: NDArray[np.float64],
    edge_v1: NDArray[np.float64],
    hull_xy: NDArray[np.float64],
    wind_vec: NDArray[np.float64],
    quad_order: int = DEFAULT_STREAMTUBE_QUAD_ORDER,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Split a downwind edge at vertex-shadow knots and map Gauss-Legendre nodes.

    Returns ``(s_nodes, w_nodes)`` in ``(0, 1)`` with ``sum(w_nodes) == 1.0``.
    Splitting at projected hull-vertex shadows removes slope-discontinuity quadrature
    errors across streamtube boundaries, ensuring exact area closure on any polygon.
    """
    if quad_order < 1:
        raise ValueError(f"quad_order must be >= 1, got {quad_order}.")

    w_speed = math.hypot(float(wind_vec[0]), float(wind_vec[1]))
    edge_len = math.hypot(float(edge_v1[0] - edge_v0[0]), float(edge_v1[1] - edge_v0[1]))

    knots: list[float] = [0.0]
    if w_speed > MIN_WIND_SPEED_EPS and edge_len > 0.0 and hull_xy.shape[0] > 0:
        w_perp = np.array([-float(wind_vec[1]) / w_speed, float(wind_vec[0]) / w_speed], dtype=np.float64)
        p0 = float(np.dot(edge_v0, w_perp))
        p1 = float(np.dot(edge_v1, w_perp))
        if abs(p1 - p0) > 1e-12 * edge_len:
            s_proj = np.sort((hull_xy @ w_perp - p0) / (p1 - p0))
            for val in s_proj:
                fval = float(val)
                if 1e-9 < fval < 1.0 - 1e-9 and fval - knots[-1] > 1e-9:
                    knots.append(fval)
    if 1.0 - knots[-1] > 1e-9:
        knots.append(1.0)
    else:
        knots[-1] = 1.0

    xi, wi = np.polynomial.legendre.leggauss(quad_order)
    s_parts: list[NDArray[np.float64]] = []
    w_parts: list[NDArray[np.float64]] = []
    for a, b in itertools.pairwise(knots):
        half = 0.5 * (b - a)
        mid = 0.5 * (a + b)
        s_parts.append(mid + half * xi)
        w_parts.append(half * wi)

    return np.concatenate(s_parts), np.concatenate(w_parts)


def signed_inward_distance(point_xy: NDArray[np.float64], hull: ProjectedHull) -> float:
    """Return signed inward distance to convex hull boundary (>0 inside, 0 on edge, <0 outside)."""
    return float(np.min(-np.sum((point_xy - hull.edges_v0) * hull.normals, axis=1)))


def _ray_exit_distance_static(
    origin_xy: NDArray[np.float64],
    direction_xy: NDArray[np.float64],
    hull: ProjectedHull,
) -> float | None:
    """Closed-form time/distance parameter t >= 0 where origin + t * direction exits static convex hull."""
    dir_norm = math.hypot(float(direction_xy[0]), float(direction_xy[1]))
    if dir_norm <= MIN_WIND_SPEED_EPS:
        return None
    denom = hull.normals @ direction_xy
    mask = denom > 1e-12 * dir_norm
    if not np.any(mask):
        return None
    num = np.sum((hull.edges_v0[mask] - origin_xy) * hull.normals[mask], axis=1)
    t_exit = float(np.min(num / denom[mask]))
    if t_exit < -1e-9:
        return None
    return max(0.0, t_exit)


def _eval_boundary_co2(point_xy: NDArray[np.float64], hull: ProjectedHull) -> tuple[float, bool]:
    """Interpolate CO2 ppm and sensor-flag status along the nearest convex-hull boundary edge."""
    rel = point_xy - hull.edges_v0
    xi = np.clip(np.sum(rel * hull.edges_d, axis=1) / hull.edges_len2, 0.0, 1.0)
    closest = hull.edges_v0 + xi[:, None] * hull.edges_d
    dist2 = np.sum((point_xy - closest) ** 2, axis=1)
    e_best = int(np.argmin(dist2))
    xi_best = float(xi[e_best])
    e1 = (e_best + 1) % hull.vertices_xy.shape[0]
    co2 = (1.0 - xi_best) * float(hull.vertex_co2[e_best]) + xi_best * float(hull.vertex_co2[e1])
    flagged = bool(
        (1.0 - xi_best > 1e-12 and bool(hull.vertex_co2_flagged[e_best]))
        or (xi_best > 1e-12 and bool(hull.vertex_co2_flagged[e1]))
    )
    return float(co2), flagged


def _project_hull_to_origin(
    result: PeriodFluxResult,
    origin_lat_deg: float,
    origin_lon_deg: float,
    *,
    is_same_origin: bool,
) -> ProjectedHull | None:
    """Build Period m's CCW convex hull projected into Period k's shared ENU tangent plane."""
    if len(result.edges) == 0 or not math.isfinite(result.lateral_cdrr_tco2_hr):
        return None

    asv_map = {d.asv_id: d for d in result.asv_details}
    vertex_ids = [e.start_asv_id for e in result.edges]
    if is_same_origin:
        vertices_xy = np.array([[e.x1_m, e.y1_m] for e in result.edges], dtype=np.float64)
    else:
        lats = np.array([asv_map[vid].latitude for vid in vertex_ids], dtype=np.float64)
        lons = np.array([asv_map[vid].longitude for vid in vertex_ids], dtype=np.float64)
        vertices_xy = project_latlon_to_fixed_en(lats, lons, origin_lat_deg, origin_lon_deg)

    next_xy = np.roll(vertices_xy, -1, axis=0)
    edges_d = next_xy - vertices_xy
    edges_len2 = np.sum(edges_d * edges_d, axis=1)
    lengths = np.sqrt(edges_len2)
    if np.any(lengths <= 0.0):
        return None

    normals = np.column_stack((edges_d[:, 1] / lengths, -edges_d[:, 0] / lengths))
    vertex_co2 = np.array([asv_map[vid].co2_ppm for vid in vertex_ids], dtype=np.float64)
    vertex_flagged = np.array([asv_map[vid].co2_sensor_flagged for vid in vertex_ids], dtype=bool)
    return ProjectedHull(
        vertices_xy=vertices_xy,
        edges_v0=vertices_xy,
        edges_d=edges_d,
        edges_len2=edges_len2,
        normals=normals,
        vertex_co2=vertex_co2,
        vertex_co2_flagged=vertex_flagged,
        is_extrapolated=result.error_bar is ErrorBar.TWO_ASV_EXTRAPOLATED,
    )


def trace_parcel_back_trajectory(
    p_exit: NDArray[np.float64],
    n_e_exit: NDArray[np.float64],
    period_idx: int,
    *,
    t_mid_sec: NDArray[np.float64],
    w_traj: NDArray[np.float64],
    w_valid: NDArray[np.bool_],
    col_mass: NDArray[np.float64],
    base_error_bars: Sequence[ErrorBar],
    get_hull: Callable[[int], ProjectedHull | None],
    valid_period_indices_in_backfill: Sequence[int],
    max_gap_sec: float,
    max_transit_sec: float,
    backfill_enabled: bool,
    period_unstable: Sequence[bool] | None = None,
) -> ParcelTraceResult:
    """Trace one downwind exit point backward across historical hulls and perimeter winds."""
    x_curr = p_exit.copy()
    tau_acc = 0.0
    col_integral = 0.0
    transit_unstable = False
    transit_extrapolated = False

    def _note_period_flags(idx: int) -> None:
        nonlocal transit_unstable, transit_extrapolated
        eb = base_error_bars[idx]
        is_u = bool(period_unstable[idx]) if period_unstable is not None else (eb is ErrorBar.UNSTABLE_WIND_OR_MBLH)
        if is_u or eb is ErrorBar.UNSTABLE_WIND_OR_MBLH:
            transit_unstable = True
        if eb is ErrorBar.TWO_ASV_EXTRAPOLATED:
            transit_extrapolated = True
        hull_idx = get_hull(idx)
        if hull_idx is not None and hull_idx.is_extrapolated:
            transit_extrapolated = True

    _note_period_flags(period_idx)

    for m in range(period_idx, 0, -1):
        step_dt = float(t_mid_sec[m] - t_mid_sec[m - 1])
        if step_dt <= 0.0 or step_dt > max_gap_sec:
            return ParcelTraceResult(status="gap")

        hull_hi: ProjectedHull | None = get_hull(m)
        hull_lo: ProjectedHull | None = get_hull(m - 1)
        if hull_hi is None or hull_lo is None or not bool(w_valid[m]) or not bool(w_valid[m - 1]):
            return ParcelTraceResult(status="gap")
        if not (math.isfinite(float(col_mass[m])) and math.isfinite(float(col_mass[m - 1]))):
            return ParcelTraceResult(status="gap")

        w_hi = w_traj[m]
        w_lo = w_traj[m - 1]
        dw = w_lo - w_hi
        w_bar = 0.5 * (w_hi + w_lo)
        w_bar_speed = math.hypot(float(w_bar[0]), float(w_bar[1]))
        rem_budget = max_transit_sec - tau_acc
        if rem_budget <= 0.0:
            return ParcelTraceResult(status="stagnant", transit_unstable=True)
        alpha_max = min(1.0, rem_budget / step_dt)

        if m == period_idx and float(np.dot(-w_hi, n_e_exit)) >= 0.0:
            return ParcelTraceResult(status="stagnant", transit_unstable=True)

        # Piecewise-constant w_bar matches exact trapezoidal D(t_mid) unless a grazing flank
        # turns outward across the exit edge mid-step (w_hi . n > 0 while w_bar . n <= 0).
        use_quadratic_grazing = m == period_idx and float(np.dot(-w_bar, n_e_exit)) >= 0.0

        alpha_star: float | None = None
        is_stationary = hull_hi.vertices_xy.shape == hull_lo.vertices_xy.shape and np.allclose(
            hull_hi.vertices_xy, hull_lo.vertices_xy, atol=1e-9, rtol=0.0
        )

        pt_at = StepPointEvaluator(x_curr, w_hi, dw, w_bar, step_dt, use_quadratic_grazing)

        if is_stationary and not use_quadratic_grazing:
            if w_bar_speed > MIN_WIND_SPEED_EPS:
                t_exit = _ray_exit_distance_static(x_curr, -w_bar, hull_hi)
                if t_exit is not None and 0.0 <= t_exit <= alpha_max * step_dt + 1e-9:
                    alpha_star = min(alpha_max, max(0.0, t_exit / step_dt))
        else:
            signed_at = StepSignedDistance(pt_at, hull_hi, hull_lo, is_stationary)

            a_peak = 0.0
            if use_quadratic_grazing:
                denom = float(np.dot(w_hi - w_lo, n_e_exit))
                if denom > 1e-12:
                    a_peak_cand = float(np.dot(w_hi, n_e_exit)) / denom
                    if 0.0 < a_peak_cand < alpha_max:
                        a_peak = a_peak_cand

            a_lo = 0.0
            if m == period_idx:
                a_probe = min(1e-6, 0.25 * alpha_max)
                if a_peak > 0.0:
                    a_probe = min(a_probe, 0.5 * a_peak)
                if signed_at(a_probe) <= 0.0:
                    exit_dir = -w_hi if use_quadratic_grazing else -w_bar
                    t_exit = _ray_exit_distance_static(x_curr, exit_dir, hull_hi)
                    if t_exit is not None and t_exit <= a_probe * step_dt:
                        alpha_star = max(0.0, t_exit / step_dt)
                    else:
                        alpha_star = a_probe
                else:
                    a_lo = a_probe

            if alpha_star is None:
                if use_quadratic_grazing:
                    checkpoints = [a_lo + (i / 16.0) * (alpha_max - a_lo) for i in range(1, 17)]
                    if a_lo < a_peak < alpha_max:
                        checkpoints.append(a_peak)
                        turn_a = min(alpha_max, 2.05 * a_peak)
                        if turn_a > a_peak:
                            checkpoints.append(turn_a)
                    checkpoints.sort()

                    prev_a = a_lo
                    for cand_a in checkpoints:
                        if cand_a <= prev_a:
                            continue
                        if signed_at(cand_a) <= 0.0:
                            lo = prev_a
                            hi = cand_a
                            for _ in range(44):
                                mid = 0.5 * (lo + hi)
                                if signed_at(mid) > 0.0:
                                    lo = mid
                                else:
                                    hi = mid
                            alpha_star = hi
                            break
                        prev_a = cand_a
                elif signed_at(alpha_max) <= 0.0:
                    lo = a_lo
                    hi = alpha_max
                    for _ in range(52):
                        mid = 0.5 * (lo + hi)
                        if signed_at(mid) > 0.0:
                            lo = mid
                        else:
                            hi = mid
                    alpha_star = hi

        if alpha_star is not None:
            x_exit = pt_at(alpha_star)
            tau_q = tau_acc + alpha_star * step_dt
            c_hi, f_hi = _eval_boundary_co2(x_exit, hull_hi)
            c_lo, f_lo = _eval_boundary_co2(x_exit, hull_lo)
            c_up = (1.0 - alpha_star) * c_hi + alpha_star * c_lo
            upwind_flagged = (1.0 - alpha_star > 1e-12 and f_hi) or (alpha_star > 1e-12 and f_lo)

            col_at_exit = (1.0 - alpha_star) * float(col_mass[m]) + alpha_star * float(col_mass[m - 1])
            col_integral += 0.5 * (float(col_mass[m]) + col_at_exit) * (alpha_star * step_dt)
            col_mean = col_integral / tau_q if tau_q > 1e-12 else float(col_mass[period_idx])

            if alpha_star > 1e-12:
                _note_period_flags(m - 1)
            return ParcelTraceResult(
                status="ok",
                tau_sec=tau_q,
                upwind_co2_ppm=c_up,
                col_mean_kg_m2_ppm=col_mean,
                is_backfilled=False,
                upwind_co2_flagged=upwind_flagged,
                transit_unstable=transit_unstable,
                transit_extrapolated=transit_extrapolated,
            )

        if tau_acc + step_dt >= max_transit_sec - 1e-9:
            return ParcelTraceResult(status="stagnant", transit_unstable=True)

        col_integral += 0.5 * (float(col_mass[m]) + float(col_mass[m - 1])) * step_dt
        tau_acc += step_dt
        x_curr = x_curr - step_dt * w_bar
        _note_period_flags(m - 1)

    # Reached midpoint of period 0 (t_mid[0]) while still inside hull[0]
    hull_0: ProjectedHull | None = get_hull(0)
    if hull_0 is None or not bool(w_valid[0]) or not math.isfinite(float(col_mass[0])):
        return ParcelTraceResult(status="gap")

    w0 = w_traj[0]
    if math.hypot(float(w0[0]), float(w0[1])) <= MIN_WIND_SPEED_EPS:
        return ParcelTraceResult(status="stagnant", transit_unstable=True)
    if period_idx == 0 and float(np.dot(-w0, n_e_exit)) >= 0.0:
        return ParcelTraceResult(status="stagnant", transit_unstable=True)

    t_rem = _ray_exit_distance_static(x_curr, -w0, hull_0)
    if t_rem is None or tau_acc + t_rem > max_transit_sec + 1e-9:
        return ParcelTraceResult(status="stagnant", transit_unstable=True)

    tau_q = tau_acc + t_rem
    t_up = float(t_mid_sec[0]) - t_rem  # Relative to t_0 == 0.0
    x_exit = x_curr - t_rem * w0
    col_integral += float(col_mass[0]) * t_rem
    col_mean = col_integral / tau_q if tau_q > 1e-12 else float(col_mass[period_idx])

    if t_up >= -1e-9:
        c_up, upwind_flagged = _eval_boundary_co2(x_exit, hull_0)
        return ParcelTraceResult(
            status="ok",
            tau_sec=tau_q,
            upwind_co2_ppm=c_up,
            col_mean_kg_m2_ppm=col_mean,
            is_backfilled=False,
            upwind_co2_flagged=upwind_flagged,
            transit_unstable=transit_unstable,
            transit_extrapolated=transit_extrapolated,
        )

    if not backfill_enabled:
        return ParcelTraceResult(status="warmup")

    c_samples: list[float] = []
    any_flagged = False
    for j in valid_period_indices_in_backfill:
        hull_j: ProjectedHull | None = get_hull(j)
        if hull_j is None:
            continue
        c_j, f_j = _eval_boundary_co2(x_exit, hull_j)
        c_samples.append(c_j)
        any_flagged = any_flagged or f_j

    if not c_samples:
        return ParcelTraceResult(status="gap")

    return ParcelTraceResult(
        status="ok",
        tau_sec=tau_q,
        upwind_co2_ppm=float(np.mean(c_samples)),
        col_mean_kg_m2_ppm=col_mean,
        is_backfilled=True,
        upwind_co2_flagged=any_flagged,
        transit_unstable=transit_unstable,
        transit_extrapolated=transit_extrapolated,
    )


def compute_lagrangian_flux_series(
    periods_us: NDArray[np.int64],
    stage2_results: Sequence[PeriodFluxResult],
    base_error_bars: Sequence[ErrorBar],
    ext_winds: Sequence[tuple[float, float] | None],
    config: ACPFConfig,
    *,
    period_unstable: Sequence[bool] | None = None,
) -> LagrangianSeriesResult:
    """Compute Stage 3L wind-travel-time CDRR across all discrete periods."""
    n_periods = len(stage2_results)
    nan = float("nan")
    net_cdrr = np.full(n_periods, nan, dtype=np.float64)
    net_km2 = np.full(n_periods, nan, dtype=np.float64)
    mean_transit_hr = np.full(n_periods, nan, dtype=np.float64)
    max_transit_hr = np.full(n_periods, nan, dtype=np.float64)
    is_backfilled_arr = np.zeros(n_periods, dtype=bool)
    final_ebs = list(base_error_bars)
    edge_outputs: list[tuple[LagrangianEdgeOutput, ...]] = []

    if n_periods == 0:
        return LagrangianSeriesResult(
            net_cdrr_tco2_hr=net_cdrr,
            net_cdrr_tco2_km2_hr=net_km2,
            mean_transit_hours=mean_transit_hr,
            max_transit_hours=max_transit_hr,
            is_startup_backfilled=is_backfilled_arr,
            final_error_bars=final_ebs,
            edge_outputs=edge_outputs,
        )

    dt_sec = config.time_interval.total_seconds()
    max_gap_sec = config.max_interp_gap.total_seconds()
    max_transit_sec = config.max_transit_time.total_seconds()
    backfill_enabled = config.startup_backfill_window is not None
    backfill_sec = config.startup_backfill_window.total_seconds() if config.startup_backfill_window is not None else 0.0

    t_rel_sec = (periods_us - periods_us[0]).astype(np.float64) * 1e-6
    t_mid_sec = t_rel_sec + 0.5 * dt_sec

    w_traj = np.full((n_periods, 2), nan, dtype=np.float64)
    w_valid = np.zeros(n_periods, dtype=bool)
    col_mass = np.full(n_periods, nan, dtype=np.float64)

    for m, r in enumerate(stage2_results):
        if config.wind_mode is WindMode.EXTERNAL:
            ew = ext_winds[m]
            if ew is not None and math.isfinite(ew[0]) and math.isfinite(ew[1]):
                w_traj[m, 0] = ew[0]
                w_traj[m, 1] = ew[1]
                w_valid[m] = True
        else:
            if math.isfinite(r.mean_wind_u) and math.isfinite(r.mean_wind_v):
                w_traj[m, 0] = r.mean_wind_u
                w_traj[m, 1] = r.mean_wind_v
                w_valid[m] = True

        if (
            math.isfinite(r.effective_mblh_m)
            and r.effective_mblh_m > 0.0
            and math.isfinite(r.t_air_k)
            and math.isfinite(r.p_atm_pa)
        ):
            col_mass[m] = co2_mass_per_ppm_kg_m3(r.t_air_k, r.p_atm_pa) * r.effective_mblh_m

    backfill_indices = [j for j in range(n_periods) if t_rel_sec[j] < backfill_sec - 1e-9]
    if not backfill_indices:
        backfill_indices = [0]

    for k, r_k in enumerate(stage2_results):
        n_edges = len(r_k.edges)
        nan_edges = tuple(LagrangianEdgeOutput(nan, nan, nan) for _ in range(n_edges))

        if (
            n_edges == 0
            or not math.isfinite(r_k.lateral_cdrr_tco2_hr)
            or not bool(w_valid[k])
            or not math.isfinite(float(col_mass[k]))
        ):
            edge_outputs.append(nan_edges)
            continue

        w_k = w_traj[k]
        if math.hypot(float(w_k[0]), float(w_k[1])) <= MIN_WIND_SPEED_EPS:
            final_ebs[k] = max(final_ebs[k], ErrorBar.UNSTABLE_WIND_OR_MBLH)
            edge_outputs.append(nan_edges)
            continue

        get_hull = PeriodHullCache(stage2_results, k, r_k)

        hull_k = get_hull(k)
        if hull_k is None:
            edge_outputs.append(nan_edges)
            continue

        asv_co2_k = {d.asv_id: d.co2_ppm for d in r_k.asv_details}
        period_edge_out: list[LagrangianEdgeOutput] = []
        period_failed_status: str | None = None
        total_cdrr = 0.0
        weighted_tau_sum = 0.0
        flux_weight_sum = 0.0
        max_tau_sec = 0.0
        any_backfilled = False
        any_upwind_flagged = False
        any_transit_unstable = False
        any_transit_extrap = False

        for edge in r_k.edges:
            if edge.wind_dot_normal_m_s <= 0.0:
                period_edge_out.append(LagrangianEdgeOutput(0.0, nan, nan))
                continue

            v0 = np.array([edge.x1_m, edge.y1_m], dtype=np.float64)
            v1 = np.array([edge.x2_m, edge.y2_m], dtype=np.float64)
            n_exit = np.array([edge.normal_x, edge.normal_y], dtype=np.float64)
            s_nodes, w_nodes = compute_streamtube_quadrature_nodes(v0, v1, hull_k.vertices_xy, w_k)

            c_v0 = asv_co2_k[edge.start_asv_id]
            c_v1 = asv_co2_k[edge.end_asv_id]

            edge_sum = 0.0
            edge_tau_acc = 0.0
            edge_up_co2_acc = 0.0

            for s_val, w_val in zip(s_nodes, w_nodes, strict=True):
                s_f = float(s_val)
                w_f = float(w_val)
                p_exit = (1.0 - s_f) * v0 + s_f * v1
                trace = trace_parcel_back_trajectory(
                    p_exit,
                    n_exit,
                    k,
                    t_mid_sec=t_mid_sec,
                    w_traj=w_traj,
                    w_valid=w_valid,
                    col_mass=col_mass,
                    base_error_bars=base_error_bars,
                    get_hull=get_hull,
                    valid_period_indices_in_backfill=backfill_indices,
                    max_gap_sec=max_gap_sec,
                    max_transit_sec=max_transit_sec,
                    backfill_enabled=backfill_enabled,
                    period_unstable=period_unstable,
                )
                if trace.status != "ok":
                    period_failed_status = trace.status
                    break

                c_down = (1.0 - s_f) * c_v0 + s_f * c_v1
                edge_sum += w_f * trace.col_mean_kg_m2_ppm * (trace.upwind_co2_ppm - c_down)
                edge_tau_acc += w_f * trace.tau_sec
                edge_up_co2_acc += w_f * trace.upwind_co2_ppm
                max_tau_sec = max(max_tau_sec, trace.tau_sec)
                any_backfilled = any_backfilled or trace.is_backfilled
                any_upwind_flagged = any_upwind_flagged or trace.upwind_co2_flagged
                any_transit_unstable = any_transit_unstable or trace.transit_unstable
                any_transit_extrap = any_transit_extrap or trace.transit_extrapolated

            if period_failed_status is not None:
                break

            fw = edge.wind_dot_normal_m_s * edge.edge_length_m
            edge_cdrr = KG_PER_S_TO_T_PER_HR * fw * edge_sum
            edge_tau_hr = edge_tau_acc / 3600.0
            total_cdrr += edge_cdrr
            weighted_tau_sum += fw * edge_tau_hr
            flux_weight_sum += fw
            period_edge_out.append(LagrangianEdgeOutput(edge_cdrr, edge_tau_hr, edge_up_co2_acc))

        if period_failed_status is not None:
            if period_failed_status == "stagnant":
                final_ebs[k] = max(final_ebs[k], ErrorBar.UNSTABLE_WIND_OR_MBLH)
            edge_outputs.append(nan_edges)
            continue

        net_cdrr[k] = total_cdrr
        net_km2[k] = total_cdrr / (r_k.hull_area_m2 * 1e-6)
        mean_transit_hr[k] = weighted_tau_sum / flux_weight_sum if flux_weight_sum > 0.0 else nan
        max_transit_hr[k] = max_tau_sec / 3600.0
        is_backfilled_arr[k] = any_backfilled

        if any_transit_unstable or any_backfilled:
            final_ebs[k] = max(final_ebs[k], ErrorBar.UNSTABLE_WIND_OR_MBLH)
        if any_upwind_flagged:
            final_ebs[k] = max(final_ebs[k], ErrorBar.CO2_SENSOR_DISCREPANCY)
        if any_transit_extrap:
            final_ebs[k] = max(final_ebs[k], ErrorBar.TWO_ASV_EXTRAPOLATED)

        edge_outputs.append(tuple(period_edge_out))

    return LagrangianSeriesResult(
        net_cdrr_tco2_hr=net_cdrr,
        net_cdrr_tco2_km2_hr=net_km2,
        mean_transit_hours=mean_transit_hr,
        max_transit_hours=max_transit_hr,
        is_startup_backfilled=is_backfilled_arr,
        final_error_bars=final_ebs,
        edge_outputs=edge_outputs,
    )
