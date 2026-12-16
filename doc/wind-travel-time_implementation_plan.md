# Lagrangian Wind-Travel-Time ACPF & Multi-Day Physics Benchmark Plan

## Goal Description

Replace the Eulerian carbon column-storage estimator as the primary Atmospheric CO₂ Perimeter Flux (ACPF) model with a **Lagrangian wind-travel-time (back-trajectory streamtube) estimator** that tracks coherent air masses advecting across the ocean eddy with minimal mixing along the wind axis $(\mathrm{Pe} \gg 1)$, while retaining a configuration switch (`FluxMethod`) to benchmark both methods head-to-head against a physically independent 96-hour 2D marine boundary layer (MBL) simulation featuring changing winds, synoptic fronts, evolving MBL height/weather, and multiple passing diesel ships (at least once every 32 hours at different times of day).

---

## Approved Design Decisions

All design decisions confirmed during planning and review:

- **Configurable method switch (`FluxMethod`)**: `ACPFConfig.flux_method` switches between `FluxMethod.WIND_TRAVEL_TIME` (default) and `FluxMethod.COLUMN_STORAGE` so both estimators share Stages 1–2 and can be quantitatively compared on identical multi-day synthetic datasets before deciding whether to retire `COLUMN_STORAGE`.
- **Method-agnostic net CDRR schema (Approved)**: Rename `storage_adjusted_cdrr_tco2_hr` / `storage_adjusted_cdrr_tco2_km2_hr` in `ACPFResult.hourly` (and `mean_storage_adjusted_cdrr_*` in `summarize_window`) to `net_cdrr_tco2_hr` $(\Phi _ {\text{net}})$, `net_cdrr_tco2_km2_hr` $(\psi _ {\text{net}})$, `mean_net_cdrr_tco2_hr`, and `mean_net_cdrr_tco2_km2_hr`. Existing column-storage unit tests explicitly pass `FluxMethod.COLUMN_STORAGE`, and steady-state scenarios (`steady_drawdown`, `two_asv_diamond`, `async_sailboat_motion`) expand from 12 hr to 24 hr so `WIND_TRAVEL_TIME` has ~16 post-warmup hours on a 200 km eddy.
- **Startup & post-outage lookback policy (per-period-only backfill flag)**:
  - Strict transit warm-up (`NaN` until measured upwind air completes full polygon transit, $t _ {\text{up}} \ge t _ 0$) is the default for science output (`startup_backfill_window: timedelta | None = None`).
  - Opt-in `startup_backfill_window` (e.g., `timedelta(hours=2)`) enables earliest-mean clamping prior to $t _ 0$ strictly for startup diagnostics.
  - Only the specific output periods $k$ where at least one active downwind ray actually depended on backfilled data prior to $t _ 0$ (`t_up < t_0`) set `is_startup_backfilled = True` and elevate `error_bar` to `max(error_bar, ErrorBar.UNSTABLE_WIND_OR_MBLH)`. This elevation is strictly local to period $k$ and never propagates forward into post-warmup hours, preserving full native `ErrorBar` visibility once real upwind air completes transit.
- **Downwind-edge sub-edge streamtube quadrature**: Each downwind edge $(\mathbf{w} _ e \cdot \hat{\mathbf{n}} _ e > 0)$ is split at projected hull-vertex shadow knots and integrated via composite 4-point Gauss-Legendre quadrature, guaranteeing exact polygon area closure $(A _ {\text{hull}})$ and machine-precision agreement with the Divergence Theorem in steady linear gradients.
- **Perimeter-only piecewise-historical curved back-trajectories**: Air-parcel trajectories are integrated backward through historical period-mean winds computed **entirely from the perimeter ASV wind sensors** (`mean_wind_u`, `mean_wind_v`, or external wind only when `WindMode.EXTERNAL` is configured), with a residence-time stagnation cutoff (`max_transit_time`, default 36 hr).
- **Shared-ENU moving-hull space-time interpolation**: Historical Stage-1 hourly-aligned hulls are projected into Period $k$'s shared local ENU frame $(\phi _ {0,k}, \lambda _ {0,k})$ and interpolated continuously across period midpoints $t _ {\text{mid},m} = t _ m + \Delta t / 2$, matching 1-hour filter bandwidths and anchoring drifting/orbiting ASVs at their true historical geographic coordinates.
- **Trajectory-averaged column scaling & QA lag propagation**: Parcel CO₂ drawdown is scaled by the transit-averaged effective column density $\overline{(\kappa _ {\text{CO} _ 2}\thinspace H _ {\text{eff}})} _ {[t _ {\text{up}},\thinspace t _ {\text{mid},k}]}$, and upwind `ErrorBar` flags (`CO2_SENSOR_DISCREPANCY`, `UNSTABLE_WIND_OR_MBLH`, `TWO_ASV_EXTRAPOLATED`) propagate forward across the parcel transit window.
- **96-hour hybrid 2D physics benchmark (multi-ship cadence & dual evaluation scopes)**:
  - Injects **3 passing diesel ship transits** across the 96-hour simulation (spaced every 30 hours—at hours 12, 42, and 72, i.e. ≤ 32 hr cadence—hitting midday, evening, and midnight weather/MBLH regimes) in both `upwind` external shipping-lane and `interior` flank modes.
  - Compares `WIND_TRAVEL_TIME` vs. `COLUMN_STORAGE` against exact ground-truth ocean CDRR across **two aligned evaluation scopes**:
    1. **Post-Warm-Up Science Window**: strict `WIND_TRAVEL_TIME` (`startup_backfill_window=None`) vs. `COLUMN_STORAGE` vs. ground truth over the exact shared post-warmup hours on **Total Cumulative CDR (`tCO₂`)**, total CDR error, hourly RMSE, MAE, mean bias, and valid-hour coverage.
    2. **Full-Duration Diagnostic Window (0–96 hr)**: backfilled `WIND_TRAVEL_TIME` (`startup_backfill_window=timedelta(hours=2)`) vs. `COLUMN_STORAGE` vs. ground truth across all 96 hours on the same metrics.
- **Documentation updates**: Add accessible physical explanations and collision-free mathematical specifications of all techniques into [acpf_math.md](acpf_math.md), [science_background.md](science_background.md), and [symbols.md](symbols.md).

---

## Architecture & Mathematical Formulation

```mermaid
flowchart LR
    A["Raw Async ASV Telemetry\n+ Met Series"] --> B["Stage 1: resample.py\n(1-hr ECEF, Wind, CO2\nInterval Integrals)"]
    B --> C["Stage 2: flux.py\n(WGS84 ENU, ConvexHull /\n2-ASV Diamond, Instant Phi_lat)"]
    C --> D{"ACPFConfig.flux_method"}
    D -- "WIND_TRAVEL_TIME (default)" --> E["Stage 3L: lagrangian.py\n(Sub-Edge Streamtube Quadrature +\nCurved Perimeter-Wind Back-Trajectory)"]
    D -- "COLUMN_STORAGE" --> F["Stage 3E: pipeline.py\n(Eulerian Box dc_box/dt\nStorage Term Phi_stor)"]
    E --> G["Unified ACPFResult\n(hourly net_cdrr_tco2_hr,\nedges, aligned_asvs)"]
    F --> G
    H["96-hr Hybrid 2D PinG Simulator\n(Semi-Lagrangian MBL + Eddy Diffusion\n+ 3 Diesel Ship Transits <= 32 hr)"] --> A
    H -. "Exact Ground Truth Phi_true(t)" .-> I["Dual-Scope Comparison\n(Post-Warmup Strict +\nFull-Duration Backfill)"]
    G --> I
```

### Core Lagrangian Wind-Travel-Time Equations

For period $k$ covering $[t _ k,\thinspace t _ k + \Delta t)$ with midpoint $t _ {\text{mid},k} = t _ k + \Delta t / 2$, let $\Omega _ k$ be Period $k$'s CCW convex hull in local East-North coordinates anchored at $(\phi _ {0,k}, \lambda _ {0,k})$.

#### 1. Downwind-edge sub-edge streamtube quadrature

Partition each downwind edge $e$ (where $\mathbf{w} _ e \cdot \hat{\mathbf{n}} _ e > 0$, length $L _ e$, endpoints $\mathbf{v} _ {e _ 0}, \mathbf{v} _ {e _ 1}$) at cross-wind vertex-shadow knots $0 = \eta _ 0 < \eta _ 1 < \dots < \eta _ J = 1$ (projections of all hull vertices perpendicular to $\mathbf{w} _ {\text{traj},k}$ that fall inside edge $e$) and place 4-point Gauss-Legendre nodes $\lbrace (s _ q, w _ q) \rbrace$ across each sub-interval $[\eta _ {j-1}, \eta _ j]$ (with $\sum _ q w _ q = 1$). Downwind concentration at exit point $\mathbf{p}(s _ q) = (1 - s _ q)\mathbf{v} _ {e _ 0} + s _ q \mathbf{v} _ {e _ 1}$ is:

$$
c _ {\text{down}}(s _ q, t _ k) = (1 - s _ q)\thinspace c _ {e _ 0,k} + s _ q\thinspace c _ {e _ 1,k}
$$

#### 2. Perimeter-ASV piecewise-historical curved back-trajectory & moving-hull crossing

Project historical hulls $\Omega _ m^{(k)}$ $(m \le k)$ from their WGS 84 sea-level coordinates into Period $k$'s shared ENU frame $(\phi _ {0,k}, \lambda _ {0,k})$. Using historical transport winds $\mathbf{w} _ {\text{traj},m}$ computed from the perimeter ASV wind sensors (using $\bar{\mathbf{w}} _ m$, or $\mathbf{w} _ {\text{ext},m}$ in `EXTERNAL` mode), integrate the parcel backward in time from $\mathbf{x}(0) = \mathbf{p}(s _ q)$ across midpoint intervals $[t _ {\text{mid},m-1},\thinspace t _ {\text{mid},m}]$ with trapezoidal interval velocity $\bar{\mathbf{w}} _ {m-1,m} = \frac{1}{2}(\mathbf{w} _ {\text{traj},m-1} + \mathbf{w} _ {\text{traj},m})$:

$$
\mathbf{x}(\tau) = \mathbf{p}(s _ q) - \int _ {t _ {\text{mid},k} - \tau}^{t _ {\text{mid},k}} \mathbf{w} _ {\text{traj}}(t')\thinspace dt'
$$

Find the smallest transit lag $\tau _ q \in (0,\thinspace \tau _ {\text{transit,max}}]$ where $\mathbf{x}(\tau _ q)$ crosses the time-interpolated historical upwind boundary $\partial \Omega^{(k)}(t _ {\text{mid},k} - \tau _ q)$ at entry timestamp $t _ {\text{up},q} = t _ {\text{mid},k} - \tau _ q$, evaluating $c _ {\text{up},q}$ via linear spatial interpolation along the intersected upwind edge(s) and linear temporal interpolation between bracketing historical period midpoints.

#### 3. Trajectory-averaged column scaling & net CDRR

Compute the transit-averaged effective column CO₂ density factor over $[t _ {\text{up},q},\thinspace t _ {\text{mid},k}]$:

$$
\overline{(\kappa _ {\text{CO} _ 2}\thinspace H _ {\text{eff}})} _ q = \frac{1}{\tau _ q} \int _ {t _ {\text{mid},k} - \tau _ q}^{t _ {\text{mid},k}} \kappa _ {\text{CO} _ 2}(t')\thinspace H _ {\text{eff}}(t')\thinspace dt'
$$

Integrate parcel drawdown $c _ {\text{up},q} - c _ {\text{down}}(s _ q, t _ k)$ across each downwind edge $e$ and sum over all downwind edges:

$$
\Phi _ {\text{lag},e} = \gamma _ {\text{unit}}\thinspace (\mathbf{w} _ e \cdot \hat{\mathbf{n}} _ e)\thinspace L _ e \sum _ q w _ q\thinspace \overline{(\kappa _ {\text{CO} _ 2}\thinspace H _ {\text{eff}})} _ q\thinspace \bigl[c _ {\text{up},q} - c _ {\text{down}}(s _ q, t _ k)\bigr]
$$

$$
\Phi _ {\text{net},k} = \sum _ {e:\thinspace \mathbf{w} _ e \cdot \hat{\mathbf{n}} _ e > 0} \Phi _ {\text{lag},e}, \qquad \psi _ {\text{net},k} = \frac{\Phi _ {\text{net},k}}{A _ {\text{hull},k} \times 10^{-6}}
$$

In steady wind $\mathbf{w}$ and plane-linear spatial concentration $c(\mathbf{p}) = c _ 0 + \mathbf{g} \cdot \mathbf{p}$, $c _ {\text{up},q} - c _ {\text{down}}(s _ q) = -(\mathbf{g} \cdot \hat{\mathbf{w}})\thinspace L _ {\text{chord}}(s _ q)$ and $\sum _ {e:\thinspace \mathbf{w}\cdot\hat{\mathbf{n}} _ e > 0} (\hat{\mathbf{w}} \cdot \hat{\mathbf{n}} _ e) L _ e \sum _ q w _ q L _ {\text{chord}}(s _ q) = A _ {\text{hull}}$, recovering $\Phi _ {\text{net}} = -\gamma _ {\text{unit}}\thinspace \kappa _ {\text{CO} _ 2}\thinspace H _ {\text{eff}}\thinspace (\mathbf{g} \cdot \mathbf{w})\thinspace A _ {\text{hull}}$ identically.

---

## Proposed Changes

### Component 1: Configuration & Geodesy Helpers

#### [MODIFY] [config.py](../src/perimeter_flux/config.py)

- Add `FluxMethod(StrEnum)` with members:
  - `WIND_TRAVEL_TIME = "wind_travel_time"`
  - `COLUMN_STORAGE = "column_storage"`
- Add named default constants:
  - `DEFAULT_MAX_TRANSIT_TIME: timedelta = timedelta(hours=36)`
  - `DEFAULT_STREAMTUBE_QUAD_ORDER: int = 4`
- Extend `ACPFConfig` with validated fields:

```python
class FluxMethod(StrEnum):
    """Cross-period atmospheric mass-balance formulation for net surface CDRR."""

    WIND_TRAVEL_TIME = "wind_travel_time"
    COLUMN_STORAGE = "column_storage"


@dataclass(frozen=True, slots=True)
class ACPFConfig:
    time_interval: timedelta = DEFAULT_TIME_INTERVAL
    max_interp_gap: timedelta = DEFAULT_MAX_INTERP_GAP
    interpolation_method: InterpolationMethod = InterpolationMethod.LINEAR
    wind_mode: WindMode = WindMode.UNIFORM_MEAN
    flux_method: FluxMethod = FluxMethod.WIND_TRAVEL_TIME
    max_transit_time: timedelta = DEFAULT_MAX_TRANSIT_TIME
    startup_backfill_window: timedelta | None = None
    # ... existing geometry, QA, and thermodynamic defaults ...
```

- Validate `flux_method` (`FluxMethod`), `max_transit_time > timedelta(0)`, and `startup_backfill_window is None or startup_backfill_window > timedelta(0)`.

#### [MODIFY] [geodesy.py](../src/perimeter_flux/geodesy.py)

- Expose `project_latlon_to_fixed_en(lat_deg, lon_deg, origin_lat_deg, origin_lon_deg) -> NDArray[np.float64]` (factoring out the fixed-origin ENU projection already performed inside `project_latlon_to_local_en` so historical hulls $\Omega _ m$ project into Period $k$'s shared origin $(\phi _ {0,k}, \lambda _ {0,k})$ without code duplication).

---

### Component 2: Lagrangian Wind-Travel-Time Kernel & Stage 3 Pipeline Integration

#### [MODIFY] [flux.py](../src/perimeter_flux/flux.py)

- Store `origin_lat_deg: float` and `origin_lon_deg: float` on `PeriodFluxResult` so Stage 3 directly reuses Period $k$'s exact sea-level WGS 84 tangent-plane origin $(\phi _ {0,k}, \lambda _ {0,k})$ without recomputing ECEF centroids.

#### [NEW] `src/perimeter_flux/lagrangian.py`

- Implement stateless, closed-form Lagrangian back-trajectory streamtube integration:
  - `compute_streamtube_quadrature_nodes(edge_v0, edge_v1, hull_xy, wind_vec, quad_order=4)`: computes cross-wind hull-vertex shadow knots along downwind edge `[v0, v1]` and maps 4-point Gauss-Legendre nodes/weights onto each smooth sub-segment.
  - `trace_parcel_back_trajectory(...)`: steps backward from `(p_exit, t_mid_k)` through historical midpoint intervals `[t_mid_{m-1}, t_mid_m]` (checking `max_interp_gap`, valid historical hulls/winds, and `max_transit_time`), solves the moving-hull signed-distance boundary root $g(\alpha^\ast) = 0$ in Period $k$'s shared ENU frame, handles strict warm-up (`t_up < t_0 -> invalid`) vs. opt-in `startup_backfill_window` clamping (`t_up < t_0 -> earliest window mean`, setting `is_backfilled = True` strictly on that affected output period $k$), computes transit-averaged $\overline{\kappa _ {\text{CO} _ 2} H _ {\text{eff}}}$, and collects propagated historical wind/MBLH/upwind-sensor `ErrorBar` flags (never propagating `is_startup_backfilled` forward to subsequent periods).
  - `compute_lagrangian_flux_series(periods_us, stage2_results, base_error_bars, ext_winds, config)`: returns per-period `net_cdrr_tco2_hr`, `net_cdrr_tco2_km2_hr`, `mean_transit_hours`, `max_transit_hours`, `is_startup_backfilled`, updated `final_error_bars`, and per-edge `(lagrangian_cdrr_tco2_hr, edge_mean_transit_hours, edge_upwind_co2_ppm)`.

#### [MODIFY] [pipeline.py](../src/perimeter_flux/pipeline.py)

- Dispatch Stage 3B on `config.flux_method`:
  - `FluxMethod.WIND_TRAVEL_TIME`: invoke `compute_lagrangian_flux_series(...)` (setting `storage_flux_tco2_hr = NaN`).
  - `FluxMethod.COLUMN_STORAGE`: run existing centered/one-sided box-mean storage stencil (setting `net_cdrr_tco2_hr = lateral_cdrr_tco2_hr + storage_flux_tco2_hr`, `mean_transit_hours = NaN`, `max_transit_hours = NaN`, `is_startup_backfilled = False`, and per-edge Lagrangian diagnostic columns to `NaN`).
- Update `_HOURLY_SCHEMA`, `_EDGES_SCHEMA`, and `_WINDOW_SUMMARY_SCHEMA`:
  - `_HOURLY_SCHEMA`: replace `storage_adjusted_cdrr_tco2_hr` / `storage_adjusted_cdrr_tco2_km2_hr` with `net_cdrr_tco2_hr` / `net_cdrr_tco2_km2_hr`, and append `mean_transit_hours: pl.Float64`, `max_transit_hours: pl.Float64`, `is_startup_backfilled: pl.Boolean`.
  - `_EDGES_SCHEMA`: append `lagrangian_cdrr_tco2_hr: pl.Float64`, `edge_mean_transit_hours: pl.Float64`, `edge_upwind_co2_ppm: pl.Float64`.
  - `_WINDOW_SUMMARY_SCHEMA`: replace `mean_storage_adjusted_cdrr_*` with `mean_net_cdrr_tco2_hr` and `mean_net_cdrr_tco2_km2_hr`, using `valid_net = valid_lat & pl.col("net_cdrr_tco2_hr").is_finite()`.
- Add `compare_flux_methods(asv_telemetry, met_series, *, ground_truth_df=None, config=ACPFConfig(), backfill_window=timedelta(hours=2)) -> MethodComparisonResult` running `WIND_TRAVEL_TIME` (strict warm-up), `WIND_TRAVEL_TIME` (opt-in diagnostic backfill), and `COLUMN_STORAGE` on identical Stage-1 aligned inputs, and computing comparative metrics (**Total Cumulative CDR (`tCO₂`)**, total CDR error `tCO₂` and `%`, hourly RMSE, MAE, mean bias, and valid-hour coverage) for both:
  1. **Post-Warm-Up Science Window** (all hours where strict `WIND_TRAVEL_TIME` produces finite output).
  2. **Full-Duration Diagnostic Window** (all simulation hours using `WIND_TRAVEL_TIME` in startup-backfill mode vs. `COLUMN_STORAGE`).

---

### Component 3: 96-Hour Hybrid 2D Physics Simulator & Synthetic Scenarios

#### [NEW] `src/perimeter_flux/simulator.py`

- Build a physically independent **96-hour Hybrid 2D Semi-Lagrangian Advection-Diffusion + Sub-Grid Gaussian Diesel-Ship-Puff ("Plume-in-Grid") MBL Simulator**:
  - **2D MBL Grid (640 km × 640 km, 4 km spacing, `Δt_sim = 5 min`)**:
    - Solves $\partial c / \partial t + \mathbf{w}(t) \cdot \nabla c = K _ h \nabla^2 c - \psi _ {\text{ocean}}(\mathbf{x}, t) / (\gamma _ {\text{unit}}\thinspace \kappa _ {\text{CO} _ 2}(t)\thinspace H _ {\text{eff}}(t)) - (w _ {\text{ent}}(t) / H _ {\text{eff}}(t))(c - c _ {\text{free}})$ via cubic/monotonic semi-Lagrangian back-interpolation (`scipy.ndimage.map_coordinates`) plus explicit horizontal eddy diffusion (with $K _ h \approx 300$ m² s⁻¹, $\mathrm{Pe} \approx 4{,}600 \gg 1$).
    - **Ocean fertilized-eddy sink**: Smooth circular downwelling eddy patch (with $R _ {\text{patch}} \approx 85$ km) with Wanninkhof quadratic wind-speed uptake scaling $\psi _ {\text{ocean}}(\mathbf{x}, t) \propto U(t)^2$, integrating exact enclosed ground-truth CDRR $\Phi _ {\text{true}}(t) = \iint _ {\Omega(t)} \psi _ {\text{ocean}}(\mathbf{x}, t)\thinspace dA$ at every hour.
    - **Changing winds & weather over 96 hours**: Multi-day veering/backing trade winds (4.8–10.2 m s⁻¹, ±40° gradual rotation), two synoptic background CO₂ fronts (±1.8 ppm), diurnal/synoptic MBLH (820–1,280 m), $T _ {\text{air}}$, and $P _ {\text{atm}}$ variations.
  - **Multiple Sub-Grid Lagrangian Gaussian Diesel-Ship Transits (≤ 32 hr cadence)**:
    - Schedules **3 passing commercial diesel ships** over the 96-hour run—at **hour 12** (12:00 UTC midday, Day 1), **hour 42** (18:00 UTC evening, Day 2; 30 hr interval), and **hour 72** (00:00 UTC midnight, Day 4; 30 hr interval)—so the ship-plume signal is injected multiple times across distinct times of day, wind headings, and MBL heights.
    - Each vessel steams at ~16 knots (~8.2 m s⁻¹), emitting $Q _ {\text{ship}} \approx 30\text{ tCO} _ 2\text{ hr}^{-1}$ as sequential puffs advected by $\mathbf{w}(t)$ with over-water dispersion $\sigma _ x(\tau), \sigma _ y(\tau)$ mixed across $H _ {\text{eff}}(t)$ (handing off to the Eulerian grid once $\sigma > 2\thinspace \Delta x _ {\text{grid}}$).
    - Supports `ship_track: Literal["upwind", "interior", "none"]` (`"upwind"`: external shipping lane upwind of the ASV ring whose plumes cross an upwind ASV and transit the polygon with zero interior emission; `"interior"`: ships cut across the enclosed hull interior).
  - **Virtual ASV Fleet Sampling**: `Oshen1..Oshen6` patrol the perimeter asynchronously (5–11 min intervals) with mild orbital drift, sailboat yaw/bobbing wind noise, and dual-NDIR measurement noise, returning `(asv_df, met_df, ground_truth_df)`.

#### [MODIFY] [synthetic.py](../src/perimeter_flux/synthetic.py)

- Extend `ScenarioMetadata` with optional `ground_truth_hourly: pl.DataFrame | None = None` (`period_start`, `expected_cdrr_tco2_hr`) so time-varying physics benchmarks carry exact hourly ground truth alongside scalar `expected_cdrr_tco2_hr`.
- Extend `steady_drawdown`, `two_asv_diamond`, and `async_sailboat_motion` durations from 12 to 24 hours so both `WIND_TRAVEL_TIME` (post ~8 hr warm-up) and `COLUMN_STORAGE` have ≥ 15 steady valid hours.
- Register two new 96-hour benchmark scenarios in `SCENARIO_NAMES` backed by `simulator.py`:
  - `"multiday_ship_upwind"` (96 hr: changing winds/weather + 3 upwind passing diesel ships every 30 hr)
  - `"multiday_ship_interior"` (96 hr: changing winds/weather + 3 interior-crossing diesel ships every 30 hr)

---

### Component 4: Visualization & Marimo Comparison Dashboard

#### [MODIFY] [charts.py](../src/perimeter_flux/charts.py)

- Update existing chart builders (`compute_kpis`, `build_hourly_cdrr_chart`, `build_polygon_flux_map`, `build_storage_cancellation_chart`) to read `net_cdrr_tco2_hr`, accept optional time-varying `ground_truth_df: pl.DataFrame | None = None`, and show per-downwind-edge Lagrangian drawdown, paired upwind CO₂, and transit-time tooltips on the polygon map when `FluxMethod.WIND_TRAVEL_TIME` is active.
- Add `build_method_comparison_chart(comparison_result, *, scope="post_warmup")` and `build_method_comparison_table(comparison_result)` rendering:
  - Overlaid hourly CDRR (`Wind-Travel-Time Φ_net`, `Column-Storage Φ_net`, `Instantaneous Lateral Φ_lat`, and `Ground Truth Φ_true`) plus cumulative CO₂ uptake (`tCO₂`) curves over both the **Post-Warm-Up Science Window** and the **Full-Duration Startup-Backfill Diagnostic Window**.
  - A flat Polars comparison table with Total Cumulative CDR (`tCO₂`), total CDR error (`tCO₂` and `%`), hourly RMSE, MAE, mean bias, and valid/backfilled hour counts for both scopes (strictly sanitized for Vega-Lite JSON validation with unique legend field names).

#### [MODIFY] [acpf_exploration.py](../notebooks/acpf_exploration.py)

- Add `FluxMethod` selector (`wind_travel_time`, `column_storage`) and opt-in startup backfill toggle (`Strict Warm-Up (Science)` vs. `2-hr Earliest-Mean Backfill (Diagnostic)`) to the controls bar.
- Add a dedicated **Method Comparison Panel (`Wind-Travel-Time vs. Column-Storage vs. Ground Truth`)** displaying both the **Post-Warm-Up Science** comparison and the **Full-Duration Backfill Diagnostic** comparison (Total CDR, RMSE, bias, and cumulative uptake curves).

---

### Component 5: Mathematical & Scientific Documentation

#### [MODIFY] [acpf_math.md](acpf_math.md)

- Update Section 1 (physical foundations & pipeline diagram) and Section 6 to specify both `FluxMethod.WIND_TRAVEL_TIME` (Lagrangian back-trajectory streamtube conservation, vertex-shadow Gauss-Legendre quadrature, exact steady-state area closure proof, perimeter-only piecewise-historical curved trajectories, shared-ENU moving-hull space-time interpolation, trajectory-averaged column density scaling, upwind `ErrorBar` propagation, and per-period-only strict warm-up vs. opt-in diagnostic backfill) and `FluxMethod.COLUMN_STORAGE` (Eulerian box storage formulation and why high-Péclet weak longitudinal mixing causes perimeter-only Eulerian storage ringing during nonlinear fronts and point plumes), plus the hybrid 2D Plume-in-Grid verification model.
- Adhere strictly to all portable LaTeX-in-Markdown rules in [GEMINI.md](../GEMINI.md) and keep total file brace units within the ≤ 2000 GitHub budget.

#### [MODIFY] [science_background.md](science_background.md)

- Add accessible physical explanations and glossary entries covering:
  - **Lagrangian Wind-Travel-Time vs. Eulerian Column-Storage Budgets** (why ocean air masses act like weak-mixing conveyor streamtubes with $\mathrm{Pe} \gg 1$ rather than a horizontally well-mixed stir-tank).
  - **Streamtube Quadrature & Polygon Area Closure** (why downwind sub-edge rays preserve exact eddy area whereas vertex-only or single-midpoint rays distort triangles and asymmetric hulls).
  - **Curved Back-Trajectories from Perimeter Anemometers** (reconstructing curving air paths over 6–13 hr entirely from perimeter ASV winds, plus residence-time cutoffs during calm/recirculating winds).
  - **Transit Spin-Up / Warm-Up vs. Per-Period Diagnostic Backfill** (why regulatory science withholds startup hours until full parcel transit and why diagnostic backfill flags only the affected startup periods).
  - **Plume-in-Grid (PinG) & Gaussian Puff Ship-Exhaust Dispersion** (how commercial diesel ship plumes disperse over smooth marine surfaces and interact with upwind vs. interior perimeter measurements).

#### [MODIFY] [symbols.md](symbols.md)

- Register all new mathematical symbols and Python identifiers (including $\tau _ q$, $t _ {\text{up}}$, $t _ {\text{mid},k}$, $\mathbf{w} _ {\text{traj},m}$, $\Phi _ {\text{lag},e}$, $\tau _ {\text{transit,max}}$, $\tau _ {\text{backfill}}$, $Q _ {\text{ship}}$, $\sigma _ x, \sigma _ y$) alphabetically with zero symbol collisions.

---

## Verification Plan

### Automated Tests (TDD — Write Tests First)

1. **Configuration & Geodesy (`tests/perimeter_flux/test_config.py`, `tests/perimeter_flux/test_geodesy.py`)**:
   - Validate `FluxMethod` enum, `ACPFConfig` defaults (`FluxMethod.WIND_TRAVEL_TIME`, `max_transit_time=36 hr`, `startup_backfill_window=None`), invalid bound/type rejections, and `project_latlon_to_fixed_en` consistency.
2. **Lagrangian Kernel (`tests/perimeter_flux/test_lagrangian.py` [NEW])**:
   - *Exact polygon area closure & steady linear-gradient exactness*: Test on 3-ASV triangles, 4-ASV 2-ASV diamonds, 5-ASV asymmetric hulls, and 6-ASV hexagons across multiple wind angles (asserting `< 1e-10` relative agreement with analytical Divergence Theorem uptake).
   - *Nonlinear front cancellation without interior ASVs*: Propagate a sharp 60 km `tanh` / Gaussian CO₂ ridge across the 6-ASV perimeter with zero ocean uptake; assert `WIND_TRAVEL_TIME` reduces peak phantom CDRR error drastically relative to 6-ASV `COLUMN_STORAGE`.
   - *Strict warm-up vs. per-period-only opt-in diagnostic backfill*: Verify `NaN` output whenever any ray has $t _ {\text{up}} < t _ 0$ under default config; when `startup_backfill_window=timedelta(hours=2)`, verify finite startup output with `is_startup_backfilled == True` and `error_bar >= ErrorBar.UNSTABLE_WIND_OR_MBLH` **strictly on the affected startup periods**, and verify `is_startup_backfilled == False` with native `ErrorBar.STABLE` immediately on subsequent post-warmup periods.
   - *Curved perimeter-wind back-trajectory & stagnation cutoff*: Verify accurate upwind point recovery under known time-varying rotating wind $\mathbf{w}(t)$, and verify `NaN` + `UNSTABLE_WIND_OR_MBLH` when calm/reversing winds exceed `max_transit_time`.
   - *Orbiting/drifting hulls & IDL crossing*: Verify accuracy on orbiting ASVs (`async_sailboat_motion`) and across the ±180° International Date Line (`IDL_EQUATOR_EDDY_VERTICES`).
   - *Trajectory MBLH scaling & upwind QA propagation*: Verify transit-averaged $\overline{\kappa _ {\text{CO} _ 2} H _ {\text{eff}}}$ under linear MBLH ramps and verify an upwind `CO2_SENSOR_DISCREPANCY` spike at hour $m$ flags the corresponding downwind period $m + \tau$ while leaving unrelated hours `STABLE`.
3. **96-Hour Multi-Ship Physics Benchmark & Dual-Scope Comparison (`tests/perimeter_flux/test_simulator.py` [NEW], `tests/perimeter_flux/test_pipeline.py`, `tests/perimeter_flux/test_synthetic.py`)**:
   - Verify mass conservation, deterministic reproducibility, 3 diesel-ship transits spaced ≤ 32 hr apart at distinct times of day, and runtime (`< 0.5 s`) of the 96-hour PinG simulator.
   - Run `compare_flux_methods` on `multiday_ship_upwind` and `multiday_ship_interior`, asserting both **Post-Warm-Up Science Window** metrics (Total Cumulative CDR, RMSE, MAE, bias) and **Full-Duration Startup-Backfill Diagnostic Window** metrics are computed cleanly and comparing `WIND_TRAVEL_TIME` vs. `COLUMN_STORAGE` against exact ground-truth ocean CDRR.
4. **Visualization, Notebook, Linting, Type-Checking & Markdown Math Portability**:
   - Extend `tests/perimeter_flux/test_acpf_exploration.py` to test `build_method_comparison_chart`, `build_method_comparison_table`, strict Vega-Lite JSON serialization (`allow_nan=False`), legend uniqueness, and headless execution of `notebooks/acpf_exploration.py`.
   - Execute full quality suite:

```bash
uv run pytest
uv run ruff check .
uv run ty check
uv run python scripts/check_math.py doc/acpf_math.md doc/science_background.md doc/symbols.md doc/measurement.md doc/wind-travel-time_implementation_plan.md
uv run rumdl check doc/acpf_math.md doc/science_background.md doc/symbols.md doc/wind-travel-time_implementation_plan.md
```

### Manual Verification

- Launch the interactive dashboard via `uv run marimo edit notebooks/acpf_exploration.py`, select `multiday_ship_upwind` and `multiday_ship_interior`, toggle between `wind_travel_time` and `column_storage` (and between strict warm-up vs. 2-hr diagnostic backfill), inspect both the **Post-Warm-Up Science** and **Full-Duration Backfill** Total CDR / RMSE comparison tables, and step the hour slider through the 3 diesel-ship plume transits (hours 12, 42, 72) and wind-shift hours.
