"""Physically independent 96-hour Hybrid 2D Plume-in-Grid MBL simulator.

Solves a 2D marine boundary layer (MBL) CO2 budget on a 640 km x 640 km grid
(dx = 4 km, dt_sim = 5 min) by linear superposition of:
1. Exact passive-advected synoptic fronts driven by time-varying wind D(t).
2. Semi-Lagrangian cubic advection + explicit horizontal eddy diffusion with
   a Wanninkhof-scaled fertilized downwelling eddy ocean CO2 sink.
3. Multiple sub-grid Lagrangian Gaussian diesel-ship exhaust puffs (at least
   every 32 hours, across distinct times of day) in ``"upwind"``, ``"interior"``,
   or ``"none"`` track modes.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Literal

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.ndimage import map_coordinates
from scipy.spatial import ConvexHull

from perimeter_flux.config import (
    DEFAULT_P_ATM_PA,
    DEFAULT_T_AIR_K,
    KG_PER_S_TO_T_PER_HR,
)
from perimeter_flux.flux import co2_mass_per_ppm_kg_m3, effective_mblh_m
from perimeter_flux.geodesy import local_en_to_latlon, project_latlon_to_local_en
from perimeter_flux.sample_data import ACAPULCO_EDDY_VERTICES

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
"""Schema for simulated raw asynchronous ASV telemetry.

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
"""Schema for simulated meteorological time series.

Fields:
    timestamp (Datetime[us, UTC]): Observation UTC timestamp.
    mblh_m (Float64): Marine Boundary Layer Height [m].
    t_air_k (Float64): Near-surface air temperature [K].
    p_atm_pa (Float64): Surface barometric pressure [Pa].
"""

_GT_SCHEMA = pl.Schema(
    {
        "period_start": pl.Datetime("us", "UTC"),
        "expected_cdrr_tco2_hr": pl.Float64,
        "ship_emission_inside_tco2_hr": pl.Float64,
    }
)
"""Schema for hourly ground-truth output from ``simulate_multiday_eddy_benchmark``.

Fields:
    period_start (Datetime[us, UTC]): Start timestamp of the hourly period.
    expected_cdrr_tco2_hr (Float64): True enclosed ocean CO2 uptake rate [tCO2 hr^-1; + = ocean uptake].
    ship_emission_inside_tco2_hr (Float64): True diesel ship exhaust emitted inside the hull [tCO2 hr^-1].
"""


def _wind_uv_at(t_sec: float) -> tuple[float, float, float]:
    """Return (u_m_s, v_m_s, speed_m_s) at simulation time t_sec (held steady during t < 0 spin-up)."""
    t_eff = max(0.0, t_sec)
    hr = t_eff / 3600.0
    speed = 7.2 + 1.8 * math.sin(2.0 * math.pi * hr / 48.0) + 0.8 * math.cos(2.0 * math.pi * hr / 29.0)
    heading = math.radians(
        15.0 + 30.0 * math.sin(2.0 * math.pi * hr / 64.0) + 10.0 * math.sin(2.0 * math.pi * hr / 24.0 + 0.7)
    )
    return speed * math.cos(heading), speed * math.sin(heading), speed


def _met_at(t_sec: float) -> tuple[float, float, float]:
    """Return (mblh_m, t_air_k, p_atm_pa) at simulation time t_sec."""
    t_eff = max(0.0, t_sec)
    hr = t_eff / 3600.0
    mblh = 1020.0 + 130.0 * math.sin(2.0 * math.pi * hr / 24.0 - 1.2) + 90.0 * math.sin(2.0 * math.pi * hr / 72.0)
    t_air = DEFAULT_T_AIR_K + 1.8 * math.sin(2.0 * math.pi * hr / 24.0 - 1.5)
    p_atm = DEFAULT_P_ATM_PA + 450.0 * math.cos(2.0 * math.pi * hr / 60.0)
    return mblh, t_air, p_atm


def _bg_co2_at(
    x_m: NDArray[np.float64] | float,
    y_m: NDArray[np.float64] | float,
    disp_x_m: NDArray[np.float64] | float,
    disp_y_m: NDArray[np.float64] | float,
) -> NDArray[np.float64]:
    """Exact passively advected synoptic fronts c_bg(x - D(t))."""
    s1 = (np.asarray(x_m) - disp_x_m) * math.cos(0.2) + (np.asarray(y_m) - disp_y_m) * math.sin(0.2)
    return (
        418.0
        + 1.0 * np.tanh((s1 + 250_000.0) / 140_000.0)
        - 0.8 * np.tanh((s1 + 1_200_000.0) / 160_000.0)
        + 0.45 * np.sin(s1 / 350_000.0)
    )


def _hull_halfplanes(poly_xy: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return CCW vertices and outward unit normals for exact convex-polygon point inclusion."""
    hull = ConvexHull(poly_xy)
    verts = poly_xy[hull.vertices]
    nxt = np.roll(verts, -1, axis=0)
    dxy = nxt - verts
    lengths = np.hypot(dxy[:, 0], dxy[:, 1])
    normals = np.column_stack((dxy[:, 1] / lengths, -dxy[:, 0] / lengths))
    return verts, normals


def simulate_multiday_eddy_benchmark(
    *,
    n_hours: int = 96,
    seed: int = 42,
    vertices: Sequence[tuple[float, float]] = ACAPULCO_EDDY_VERTICES,
    start_time: datetime = _DEFAULT_START,
    ship_track: Literal["upwind", "interior", "none"] = "upwind",
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Run a 96-hour Hybrid 2D Semi-Lagrangian + Gaussian Ship-Puff MBL simulation.

    Returns ``(asv_telemetry_df, met_df, ground_truth_df)`` with exact
    time-varying hourly ocean CDRR enclosed by the moving ASV hull.
    """
    if n_hours < 24:
        raise ValueError(f"n_hours must be >= 24, got {n_hours}.")
    if ship_track not in ("upwind", "interior", "none"):
        raise ValueError(f"Unknown ship_track {ship_track!r}; expected 'upwind', 'interior', or 'none'.")

    rng = np.random.default_rng(seed)
    xy_base, origin_lat_deg, origin_lon_deg = project_latlon_to_local_en(
        [p[0] for p in vertices],
        [p[1] for p in vertices],
    )
    n_asvs = xy_base.shape[0]
    mean_radius_m = float(np.mean(np.linalg.norm(xy_base, axis=1)))
    omega_rad_s = -0.25 / mean_radius_m  # Gentle anticyclonic eddy swirl ~0.25 m/s

    # 2D MBL Eulerian grid (640 km x 640 km, dx = 5 km)
    n_grid = 129
    half_extent_m = 320_000.0
    dx = (2.0 * half_extent_m) / (n_grid - 1)  # 5,000 m
    cell_area_km2 = (dx * 1e-3) ** 2
    xs_1d = np.linspace(-half_extent_m, half_extent_m, n_grid, dtype=np.float64)
    ys_1d = np.linspace(-half_extent_m, half_extent_m, n_grid, dtype=np.float64)
    xx, yy = np.meshgrid(xs_1d, ys_1d, indexing="xy")
    rr = np.hypot(xx, yy)

    # Smooth fertilized downwelling eddy uptake profile (concentrated inside ASV ring)
    r_patch_m = 75_000.0
    phi_patch = 0.5 * (1.0 - np.tanh((rr - r_patch_m) / 10_000.0))
    psi_ref_tco2_km2_hr = 0.045  # ~850-1,400 tCO2/hr total uptake around U ~ 7 m/s

    ix_grid, iy_grid = np.meshgrid(
        np.arange(n_grid, dtype=np.float64),
        np.arange(n_grid, dtype=np.float64),
        indexing="xy",
    )

    dt_sim = 300.0  # 5-minute PDE substep
    spinup_hours = 12
    t_start_sim = -spinup_hours * 3600.0
    t_end_sim = n_hours * 3600.0
    n_steps = round((t_end_sim - t_start_sim) / dt_sim)
    sim_times = t_start_sim + np.arange(n_steps + 1, dtype=np.float64) * dt_sim

    # Precompute wind trajectory displacement D(t) along sim_times
    u_sim = np.empty(n_steps + 1, dtype=np.float64)
    v_sim = np.empty(n_steps + 1, dtype=np.float64)
    spd_sim = np.empty(n_steps + 1, dtype=np.float64)
    disp_x_sim = np.zeros(n_steps + 1, dtype=np.float64)
    disp_y_sim = np.zeros(n_steps + 1, dtype=np.float64)
    for i, t_s in enumerate(sim_times):
        u_i, v_i, s_i = _wind_uv_at(float(t_s))
        u_sim[i] = u_i
        v_sim[i] = v_i
        spd_sim[i] = s_i
        if i > 0:
            disp_x_sim[i] = disp_x_sim[i - 1] + 0.5 * (u_sim[i - 1] + u_i) * dt_sim
            disp_y_sim[i] = disp_y_sim[i - 1] + 0.5 * (v_sim[i - 1] + v_i) * dt_sim

    # Generate asynchronous per-ASV observation timestamps on [0, n_hours * 3600]
    asv_t_sec_list: list[NDArray[np.float64]] = []
    asv_phases = rng.uniform(0.0, 2.0 * math.pi, size=n_asvs)
    for _ in range(n_asvs):
        times = [0.0]
        curr = 0.0
        while True:
            nxt = curr + float(rng.uniform(6.0 * 60.0, 11.0 * 60.0))
            if nxt >= t_end_sim - 60.0:
                break
            times.append(nxt)
            curr = nxt
        times.append(t_end_sim)
        asv_t_sec_list.append(np.array(times, dtype=np.float64))

    # Helper to compute ASV local EN coordinates at time t_s (frozen at t=0 during spin-up)
    def _asv_xy_at(t_s: float) -> NDArray[np.float64]:
        ang = omega_rad_s * max(0.0, t_s)
        ca, sa = math.cos(ang), math.sin(ang)
        x_t = xy_base[:, 0] * ca - xy_base[:, 1] * sa
        y_t = xy_base[:, 0] * sa + xy_base[:, 1] * ca
        return np.column_stack((x_t, y_t))

    # Precompute asynchronous ASV coordinates and wind displacement D(t_obs)
    asv_xy_obs: list[NDArray[np.float64]] = []
    asv_c_anom_obs: list[NDArray[np.float64]] = []
    asv_step_cursors = [0] * n_asvs
    for idx in range(n_asvs):
        t_arr = asv_t_sec_list[idx]
        ang = omega_rad_s * np.maximum(0.0, t_arr)
        ca = np.cos(ang)
        sa = np.sin(ang)
        x_t = xy_base[idx, 0] * ca - xy_base[idx, 1] * sa
        y_t = xy_base[idx, 0] * sa + xy_base[idx, 1] * ca
        asv_xy_obs.append(np.column_stack((x_t, y_t)))
        asv_c_anom_obs.append(np.zeros(t_arr.size, dtype=np.float64))

    # Step 2D PDE across spin-up + simulation and sample c_anom at ASV observations
    c_anom = np.zeros((n_grid, n_grid), dtype=np.float64)
    k_h_m2_s = 300.0  # Horizontal eddy diffusivity (Pe ~ 4600 >> 1)
    diff_coeff = k_h_m2_s * dt_sim / (dx * dx)

    hourly_spd2_sum = np.zeros(n_hours, dtype=np.float64)
    hourly_spd2_count = np.zeros(n_hours, dtype=np.int64)

    for step in range(n_steps):
        t_prev = float(sim_times[step])
        t_curr = float(sim_times[step + 1])
        t_mid = 0.5 * (t_prev + t_curr)

        u_mid = 0.5 * (float(u_sim[step]) + float(u_sim[step + 1]))
        v_mid = 0.5 * (float(v_sim[step]) + float(v_sim[step + 1]))
        spd_mid = math.hypot(u_mid, v_mid)
        mblh_mid, t_air_mid, p_atm_mid = _met_at(t_mid)
        kappa_mid = co2_mass_per_ppm_kg_m3(t_air_mid, p_atm_mid)
        h_eff_mid = effective_mblh_m(mblh_mid, t_air_mid)

        # Semi-Lagrangian cubic back-advection
        dep_ix = ix_grid - (u_mid * dt_sim) / dx
        dep_iy = iy_grid - (v_mid * dt_sim) / dx
        advected = map_coordinates(c_anom, [dep_iy, dep_ix], order=3, mode="constant", cval=0.0)

        # Explicit 5-point horizontal eddy diffusion on interior
        diffused = advected.copy()
        diffused[1:-1, 1:-1] += diff_coeff * (
            advected[1:-1, 2:]
            + advected[1:-1, :-2]
            + advected[2:, 1:-1]
            + advected[:-2, 1:-1]
            - 4.0 * advected[1:-1, 1:-1]
        )

        # Wanninkhof quadratic wind-speed ocean CO2 sink
        psi_grid = psi_ref_tco2_km2_hr * ((spd_mid / 7.0) ** 2) * phi_patch  # tCO2 / (km^2 hr)
        sink_kg_m2_s = (psi_grid * 1e-6) / KG_PER_S_TO_T_PER_HR
        dc_ocean = dt_sim * sink_kg_m2_s / (kappa_mid * h_eff_mid)
        c_anom_prev = c_anom
        c_anom = np.minimum(0.0, diffused - dc_ocean)

        # Accumulate hourly mean Wanninkhof wind-speed scaling during [0, n_hours)
        if 0.0 <= t_mid < t_end_sim:
            hr_idx = min(n_hours - 1, int(t_mid // 3600.0))
            hourly_spd2_sum[hr_idx] += (spd_mid / 7.0) ** 2
            hourly_spd2_count[hr_idx] += 1

        # Sample space-time interpolated c_anom at exact async ASV positions in [t_prev, t_curr]
        if t_curr >= 0.0:
            samp_idx: list[int] = []
            samp_cur: list[int] = []
            samp_frac: list[float] = []
            samp_x: list[float] = []
            samp_y: list[float] = []
            for idx in range(n_asvs):
                t_arr = asv_t_sec_list[idx]
                cur = asv_step_cursors[idx]
                while cur < t_arr.size and t_arr[cur] <= t_curr + 1e-9:
                    t_obs = float(t_arr[cur])
                    if t_obs >= t_prev - 1e-9:
                        samp_idx.append(idx)
                        samp_cur.append(cur)
                        samp_frac.append(min(1.0, max(0.0, (t_obs - t_prev) / dt_sim)))
                        xy_obs_cur = asv_xy_obs[idx][cur]
                        samp_x.append(float(xy_obs_cur[0]))
                        samp_y.append(float(xy_obs_cur[1]))
                    cur += 1
                asv_step_cursors[idx] = cur
            if samp_idx:
                ix_arr = (np.asarray(samp_x, dtype=np.float64) - xs_1d[0]) / dx
                iy_arr = (np.asarray(samp_y, dtype=np.float64) - ys_1d[0]) / dx
                c_prev_pts = map_coordinates(c_anom_prev, [iy_arr, ix_arr], order=1, mode="nearest")
                c_curr_pts = map_coordinates(c_anom, [iy_arr, ix_arr], order=1, mode="nearest")
                frac_arr = np.asarray(samp_frac, dtype=np.float64)
                c_interp = (1.0 - frac_arr) * c_prev_pts + frac_arr * c_curr_pts
                for pos, idx in enumerate(samp_idx):
                    asv_c_anom_obs[idx][samp_cur[pos]] = float(c_interp[pos])

    # Part 3: Multiple passing diesel ships (every 30 hours <= 32 hr cadence: 12, 42, 72 hr)
    ship_emit_hourly = np.zeros(n_hours, dtype=np.float64)
    puff_t: list[float] = []
    puff_x: list[float] = []
    puff_y: list[float] = []
    puff_dx: list[float] = []
    puff_dy: list[float] = []
    puff_mass_kg: list[float] = []

    if ship_track != "none":
        q_ship_tco2_hr = 95.0
        v_ship_m_s = 8.2  # ~16 knots
        dt_puff = 600.0  # 10-minute puff release interval
        mass_per_puff_kg = (q_ship_tco2_hr / KG_PER_S_TO_T_PER_HR) * dt_puff
        half_track_m = 110_000.0
        half_cross_sec = half_track_m / v_ship_m_s

        for ship_idx, ship_hr in enumerate((12.0, 42.0, 72.0)):
            t_center = ship_hr * 3600.0
            u_c, v_c, s_c = _wind_uv_at(t_center)
            w_hat_x, w_hat_y = u_c / s_c, v_c / s_c
            sign_dir = 1.0 if ship_idx % 2 == 0 else -1.0
            perp_x, perp_y = -w_hat_y * sign_dir, w_hat_x * sign_dir

            if ship_track == "upwind":
                center_x = -160_000.0 * w_hat_x
                center_y = -160_000.0 * w_hat_y
            else:
                center_x = 25_000.0 * (-w_hat_y)
                center_y = 25_000.0 * w_hat_x

            n_puffs_ship = round((2.0 * half_cross_sec) / dt_puff) + 1
            for p_i in range(n_puffs_ship):
                t_p = (t_center - half_cross_sec) + p_i * dt_puff
                if t_p < 0.0 or t_p >= t_end_sim:
                    continue
                along = v_ship_m_s * (t_p - t_center)
                px = center_x + along * perp_x
                py = center_y + along * perp_y
                dx_p = float(np.interp(t_p, sim_times, disp_x_sim))
                dy_p = float(np.interp(t_p, sim_times, disp_y_sim))

                puff_t.append(t_p)
                puff_x.append(px)
                puff_y.append(py)
                puff_dx.append(dx_p)
                puff_dy.append(dy_p)
                puff_mass_kg.append(mass_per_puff_kg)

                # Track whether puff was emitted inside the ASV hull for ground truth
                verts_p, norms_p = _hull_halfplanes(_asv_xy_at(t_p))
                is_inside = bool(
                    np.all((px - verts_p[:, 0]) * norms_p[:, 0] + (py - verts_p[:, 1]) * norms_p[:, 1] <= 0.0)
                )
                if is_inside:
                    hr_p = min(n_hours - 1, int(t_p // 3600.0))
                    ship_emit_hourly[hr_p] += q_ship_tco2_hr * (dt_puff / 3600.0)

    puff_t_arr = np.array(puff_t, dtype=np.float64)
    puff_x_arr = np.array(puff_x, dtype=np.float64)
    puff_y_arr = np.array(puff_y, dtype=np.float64)
    puff_dx_arr = np.array(puff_dx, dtype=np.float64)
    puff_dy_arr = np.array(puff_dy, dtype=np.float64)
    puff_m_arr = np.array(puff_mass_kg, dtype=np.float64)

    # Assemble asynchronous ASV DataFrame
    asv_rows: list[dict[str, object]] = []
    for idx in range(n_asvs):
        asv_id = f"Oshen{idx + 1}"
        t_arr = asv_t_sec_list[idx]
        xy_arr = asv_xy_obs[idx]
        c_anom_arr = asv_c_anom_obs[idx]

        lats_arr, lons_arr = local_en_to_latlon(xy_arr, origin_lat_deg, origin_lon_deg)
        dx_obs = np.interp(t_arr, sim_times, disp_x_sim)
        dy_obs = np.interp(t_arr, sim_times, disp_y_sim)
        c_bg_arr = _bg_co2_at(xy_arr[:, 0], xy_arr[:, 1], dx_obs, dy_obs)

        phase = float(asv_phases[idx])
        bob_period_sec = 18.0 * 60.0

        for k in range(t_arr.size):
            t_obs = float(t_arr[k])
            u_true, v_true, spd_true = _wind_uv_at(t_obs)
            mblh_k, t_air_k, p_atm_k = _met_at(t_obs)
            kappa_k = co2_mass_per_ppm_kg_m3(t_air_k, p_atm_k)
            h_eff_k = effective_mblh_m(mblh_k, t_air_k)

            # Mild cross-wind sailboat bobbing noise (zero-mean over hourly interval)
            perp_u, perp_v = -v_true / spd_true, u_true / spd_true
            bob = 1.2 * math.sin(2.0 * math.pi * t_obs / bob_period_sec + phase)
            u_obs = u_true + bob * perp_u
            v_obs = v_true + bob * perp_v

            # Evaluate active Gaussian diesel-ship puffs at (x, y, t_obs)
            c_ship = 0.0
            if puff_t_arr.size > 0:
                age = t_obs - puff_t_arr
                active = (age > 0.0) & (age <= 24.0 * 3600.0)
                if np.any(active):
                    age_a = age[active]
                    xc = puff_x_arr[active] + (float(dx_obs[k]) - puff_dx_arr[active])
                    yc = puff_y_arr[active] + (float(dy_obs[k]) - puff_dy_arr[active])
                    dist2 = (float(xy_arr[k, 0]) - xc) ** 2 + (float(xy_arr[k, 1]) - yc) ** 2
                    sigma2 = 900.0**2 + 2.0 * 300.0 * age_a
                    h_mix = np.minimum(h_eff_k, np.sqrt(60.0**2 + 2.0 * 15.0 * age_a))
                    c_ship = float(
                        np.sum(
                            (puff_m_arr[active] / (2.0 * math.pi * sigma2 * kappa_k * h_mix))
                            * np.exp(-0.5 * dist2 / sigma2)
                        )
                    )

            c_true = float(c_bg_arr[k]) + float(c_anom_arr[k]) + c_ship
            c1 = c_true + float(rng.normal(0.0, 0.02))
            c2 = c_true + float(rng.normal(0.0, 0.02))
            asv_rows.append(
                {
                    "asv_id": asv_id,
                    "timestamp": start_time + timedelta(seconds=t_obs),
                    "latitude": float(lats_arr[k]),
                    "longitude": float(lons_arr[k]),
                    "co2_1": c1,
                    "co2_2": c2,
                    "u_wind": u_obs,
                    "v_wind": v_obs,
                }
            )

    met_rows: list[dict[str, object]] = []
    gt_rows: list[dict[str, object]] = []
    for h in range(n_hours):
        t_mid_h = (h + 0.5) * 3600.0
        ts = start_time + timedelta(hours=h)
        mblh_h, t_air_h, p_atm_h = _met_at(t_mid_h)
        met_rows.append(
            {
                "timestamp": ts,
                "mblh_m": mblh_h,
                "t_air_k": t_air_h,
                "p_atm_pa": p_atm_h,
            }
        )
        poly_xy = _asv_xy_at(t_mid_h)
        verts_h, norms_h = _hull_halfplanes(poly_xy)
        dx_hp = xx[:, :, None] - verts_h[:, 0][None, None, :]
        dy_hp = yy[:, :, None] - verts_h[:, 1][None, None, :]
        inside = np.all((dx_hp * norms_h[:, 0] + dy_hp * norms_h[:, 1]) <= 0.0, axis=2)
        mean_spd2 = hourly_spd2_sum[h] / max(1, int(hourly_spd2_count[h]))
        gt_cdrr = psi_ref_tco2_km2_hr * mean_spd2 * float(np.sum(phi_patch[inside]) * cell_area_km2)
        gt_rows.append(
            {
                "period_start": ts,
                "expected_cdrr_tco2_hr": float(gt_cdrr),
                "ship_emission_inside_tco2_hr": float(ship_emit_hourly[h]),
            }
        )

    asv_df = pl.DataFrame(asv_rows, schema=_ASV_SCHEMA).sort(["timestamp", "asv_id"])
    met_df = pl.DataFrame(met_rows, schema=_MET_SCHEMA)
    gt_df = pl.DataFrame(gt_rows, schema=_GT_SCHEMA)
    return asv_df, met_df, gt_df
