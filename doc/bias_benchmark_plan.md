# 3-ASV Carousel Synthetic Bias-Drift Benchmark Plan (`2 × 2 × 3`)

## Goal Description

Design and implement a `2 × 2 × 3` (`e × b × p`, 12-case) factorial synthetic benchmark in [synthetic.py](../src/perimeter_flux/synthetic.py) for a 3-ASV equilateral triangle fleet with one CO₂ sensor per ASV (`co2_2 = None`), decaying biological ocean CO₂ uptake, and optional unique per-ASV static bias plus linear temporal drift. The benchmark evaluates the existing ACPF pipeline using **Wind-Travel-Time (WTT) only** (`FluxMethod.WIND_TRAVEL_TIME`, strict post-warmup default, no new bias-correction solver yet), prints a lean **12-row** table (one row per factorial cell) via `print_bias_benchmark_metrics()`, and shares refactored Polars table-formatting configuration with `print_benchmark_metrics()`. Notebook visualizations in [acpf_exploration.py](../notebooks/acpf_exploration.py) are explicitly deferred to a follow-up task.

---

## Decisions of Record & Rejected Paths

All architectural and scientific choices confirmed during planning (recorded here so a new conversation can start implementation directly from this file without losing context):

- **Factorial design (`2 × 2 × 3` = 12 cases)**: Vary one factor at a time across environment (`e1_steady`, `e2_var_wind`), sensor calibration (`b1_clean`, `b2_bias_drift`), and ASV positioning (`p1_static`, `p2_step120`, `p3_cont360`).
- **Analytical plane-linear CO₂ field (not 2D MBL PDE)**: Both `e1` and `e2` use an exact analytical plane-linear drawdown field with exponentially decaying biological uptake $(\tau _ {\text{decay}} = 10\text{ days})$ and constant MBLH (950 m). *Rejected*: generalizing the 2D PDE in `simulator.py`, because a finite 75 km eddy patch introduces large orientation-dependent triangle plume-miss artifacts (1.5–2× swings in [measurement.md](measurement.md) Section 3.3 Factor 6) that confound bias/drift isolation and slow 12 multi-week runs.
- **Misaligned initial wind heading** $(\theta _ {w,0} = 10^\circ)$: Both `e1` and `e2` start with wind misaligned by 10° from the initial triangle apex (`0°`, East) to avoid accidental axis-aligned symmetry cancellation.
- **Hourly deterministic telemetry (`step_minutes = 60.0`)**: Sample all 3 ASVs on exact hourly timestamps `0, 1, ..., 264 hr` (265 samples per ASV). *Verified against [resample.py](../src/perimeter_flux/resample.py)*: hourly spacing satisfies `t_obs[0] <= t_k`, `t_k + dt <= t_obs[-1]`, and `gap = 1 hr <= max_interp_gap (3 hr)`, runs ~4× faster than 15-min sampling, and has < 0.2% chord sag even during `p2`'s fastest 5° hr⁻¹ transit (`cos(2.5°) = 0.99905`).
- **Positioning schedule (11 days / 264 hours total for `p1`, `p2`, `p3`)**: `p2_step120` uses 3 holds of 3 days (`72 hr`) each at `0°`, `120°`, `240°` separated by 2 fast idealized 120° transits of 1 day (`24 hr`) each (`72 + 24 + 72 + 24 + 72 = 264 hr`). *Rejected*: 3–4 day realistic C-Star transits (15–18 days total) and 3-transit return to 360° (can still be explored via configurable `hold_hours` / `transit_hours` parameters).
- **Phase-1 realistic H1 bias + linear drift magnitudes (`b2`)**: Non-zero-mean per-ASV static biases (`+0.25, -0.15, -0.05 ppm`) and linear temporal drifts (`+0.024, -0.006, +0.018 ppm day⁻¹`, fleet mean `+0.012 ppm day⁻¹`), producing realistic Phase-1 signal-scale errors in `p1_static` while ensuring a cleanly non-zero common-mode drift lag term.
- **WTT-only evaluation, no correction solver yet**: Run only `FluxMethod.WIND_TRAVEL_TIME` (`startup_backfill_window=None`) to keep output strictly to 12 rows. Skip `COLUMN_STORAGE` and `lateral_only`.
- **Keep `SCENARIO_NAMES` unchanged for now**: Expose the 12 factorial cases via a dedicated parameterized generator `generate_carousel_case(env_mode, bias_mode, pos_mode, ...)` without expanding the 12-item notebook dropdown before visualizations are designed.
- **Shared Polars formatting helper**: Collapse the nested `with pl.Config(...)` blocks currently in `print_benchmark_metrics()` into one shared `_benchmark_table_config()` helper reused by `print_benchmark_metrics()`, `print_bias_benchmark_metrics()`, and future CLI benchmarks (setting `tbl_rows=-1` so 12 rows never vertically truncate).
- **Symbol collision avoidance**: Add all new math symbols to [symbols.md](symbols.md) using collision-free notation—specifically $\mathbf{g} _ c(t)$ / $g _ {c,0}$ (avoiding $g _ 0$, already `STANDARD_GRAVITY`), $\dot{b} _ i$ (avoiding period index $m$), $\alpha _ {\text{rot}}(t)$ (avoiding 6-DOF $\alpha _ {\text{roll/pitch/yaw}}$), and $\vartheta _ i(t)$ (matching $\Delta \vartheta _ {\max}$).

---

## Open Discussion Points (Confirm Before Implementation)

- **Table column count (lean 10 columns vs. extra diagnostics)**: The table below trims from 14 to **10 columns** by:
  - Dropping `cdr_err_tco2` (redundant with `total_cdr_tco2`, printed ground-truth total, and `cdr_err_pct`).
  - Dropping `bias_delta_err_pct` (readily seen by comparing paired `b2` vs. `b1` rows, though still computed internally for `wtt_lag_visible`).
  - Moving `expected_lag_tco2_hr` (nearly constant `+3 tCO₂ hr⁻¹` across `b1` rows and exact `-12.9 tCO₂ hr⁻¹` across `b2` rows) to the 3-line setup header above the table.
  - Moving `holds_only_err_pct` (only defined on the 4 `p2_step120` rows; `NaN` on the other 8 rows) to a 1-line summary footnote below the table.
  - Let us know before starting implementation if you want any of those 4 values promoted back into table columns or any of the 10 columns removed/renamed.

---

## Mathematical & Kinematic Specification

### 1. Equilateral Triangle Geometry & Positioning (`p1`, `p2`, `p3`)

From `vertices` (default `ACAPULCO_EDDY_VERTICES`; also verified on `IDL_EQUATOR_EDDY_VERTICES` across the ±180° antimeridian), project to local ENU `(xy_base, origin_lat_deg, origin_lon_deg)` via `_prepare_frame(vertices)` and define the ring radius and equilateral triangle area:

$$
R _ {\text{ring}} = \frac{1}{N} \sum _ {j=1}^{N} \lVert \mathbf{xy} _ {\text{base},j} \rVert _ 2, \qquad A _ {\text{tri}} = \frac{3\sqrt{3}}{4} R _ {\text{ring}}^2
$$

For Acapulco eddy vertices, $R _ {\text{ring}} \approx 109.7\text{ km}$ and $A _ {\text{tri}} \approx 15{,}630\text{ km}^2$.

Total duration is $T = 3\thinspace \tau _ {\text{hold}} + 2\thinspace \tau _ {\text{trans}}$ (defaults: $\tau _ {\text{hold}} = 72\text{ hr}$, $\tau _ {\text{trans}} = 24\text{ hr}$, giving $T = 264\text{ hr} = 11\text{ days}$), sampled on exact hourly timestamps $h \in \lbrace 0, 1, \dots, 264 \rbrace$.

Vertex $i \in \lbrace 0, 1, 2 \rbrace$ (`Oshen1`, `Oshen2`, `Oshen3`) sits on the circle of radius $R _ {\text{ring}}$ at CCW azimuth $\vartheta _ i(t) = i \cdot 120^\circ + \alpha _ {\text{rot}}(t)$, where $\alpha _ {\text{rot}}(h)$ (in degrees) is:

- **`p1_static`**: $\alpha _ {\text{rot}}(h) = 0^\circ$ for all $h \in [0, T]$.
- **`p2_step120`**:

$$
\alpha _ {\text{rot}}(h) = \begin{cases}
0^\circ, & 0 \le h \le \tau _ {\text{hold}} \\
120^\circ \cdot \dfrac{h - \tau _ {\text{hold}}}{\tau _ {\text{trans}}}, & \tau _ {\text{hold}} < h < \tau _ {\text{hold}} + \tau _ {\text{trans}} \\
120^\circ, & \tau _ {\text{hold}} + \tau _ {\text{trans}} \le h \le 2\tau _ {\text{hold}} + \tau _ {\text{trans}} \\
120^\circ + 120^\circ \cdot \dfrac{h - (2\tau _ {\text{hold}} + \tau _ {\text{trans}})}{\tau _ {\text{trans}}}, & 2\tau _ {\text{hold}} + \tau _ {\text{trans}} < h < 2\tau _ {\text{hold}} + 2\tau _ {\text{trans}} \\
240^\circ, & 2\tau _ {\text{hold}} + 2\tau _ {\text{trans}} \le h \le T
\end{cases}
$$

- **`p3_cont360`**: $\alpha _ {\text{rot}}(h) = 360^\circ \cdot (h / T)$ for all $h \in [0, T]$.

Local EN coordinates $\mathbf{p} _ i(t) = (R _ {\text{ring}}\cos\vartheta _ i(t),\thinspace R _ {\text{ring}}\sin\vartheta _ i(t))^\top$ are mapped to WGS 84 `(latitude, longitude)` via `local_en_to_latlon()`.

### 2. Environment (`e1`, `e2`) & Decaying Biological Uptake

Constant meteorology across all 12 cases: $H _ {\text{MBL}} = 950.0\text{ m}$, $T _ {\text{air}} = 293.15\text{ K}$, $P _ {\text{atm}} = 101{,}325.0\text{ Pa}$, with column mass scaling factor:

$$
C _ {\text{col}} = \gamma _ {\text{unit}}\thinspace \kappa _ {\text{CO} _ 2}(T _ {\text{air}}, P _ {\text{atm}})\thinspace H _ {\text{eff}}(H _ {\text{MBL}}, T _ {\text{air}})
$$

Biological ocean CO₂ uptake decays exponentially with $\tau _ {\text{decay}} = 10\text{ days} = 864{,}000\text{ s}$ (identical in `e1` and `e2` so cumulative ground-truth CDR matches across rows):

$$
\Phi _ {\text{true}}(t) = \Phi _ 0\thinspace e^{-t / \tau _ {\text{decay}}}, \qquad \Phi _ 0 = C _ {\text{col}}\thinspace A _ {\text{tri}}\thinspace U _ 0\thinspace \lvert g _ {c,0} \rvert
$$

Using $U _ 0 = 7.0\text{ m s}^{-1}$ and $g _ {c,0} = -1.0 \times 10^{-5}\text{ ppm m}^{-1}$ gives $\Phi _ 0 \approx 647\text{ tCO} _ 2\text{ hr}^{-1}$, decaying to ≈ 215 tCO₂ hr⁻¹ at day 11 (11-day integral ≈ 103,400 tCO₂). Exact hourly ground truth for period $h$ covering $[t _ h,\thinspace t _ h + \Delta t)$ is:

$$
\overline{\Phi} _ {\text{true},h} = \Phi _ 0\thinspace \frac{\tau _ {\text{decay}}}{\Delta t}\left(e^{-t _ h / \tau _ {\text{decay}}} - e^{-(t _ h + \Delta t) / \tau _ {\text{decay}}}\right)
$$

Horizontal wind $\mathbf{w}(t) = (s(t)\cos\theta _ w(t),\thinspace s(t)\sin\theta _ w(t))^\top$ starts misaligned from the triangle's `0°` apex by $\theta _ {w,0} = 10^\circ$:

- **`e1_steady`**: $s(h) = 7.0\text{ m s}^{-1}$, $\theta _ w(h) = 10^\circ$ (constant).
- **`e2_var_wind`**: smoothly varying speed and heading using periods incommensurate with the 72-hr holds (43, 53, 71, 83 hr) so every period remains `ErrorBar.STABLE`:
  - $s(h) = 7.0 + 1.5\sin(2\pi h / 53) + 0.6\cos(2\pi h / 83)$ (range 4.9–9.1 m s⁻¹, hourly relative delta < 4% vs. 35% threshold).
  - $\theta _ w(h) = 10^\circ + 35^\circ\sin(2\pi h / 71) + 15^\circ\sin(2\pi h / 43 + 0.6)$ (hourly turn < 5.3° vs. 30° threshold; intra-hour constancy $r _ {\text{const}} > 0.999$).

Instantaneous plane-linear spatial CO₂ gradient and true concentration field:

$$
\mathbf{g} _ c(t) = -\frac{\Phi _ {\text{true}}(t)}{C _ {\text{col}}\thinspace A _ {\text{tri}}\thinspace s(t)}\thinspace \frac{\mathbf{w}(t)}{s(t)}, \qquad c _ {\text{true}}(\mathbf{x}, t) = 418.0 + \mathbf{g} _ c(t) \cdot \mathbf{x}
$$

This satisfies $-\gamma _ {\text{unit}}\kappa _ {\text{CO} _ 2} H _ {\text{eff}} A _ {\text{tri}}(\mathbf{g} _ c(t) \cdot \mathbf{w}(t)) = \Phi _ {\text{true}}(t)$ identically at every instant, wind direction, and triangle orientation.

### 3. Single-Sensor Bias & Linear Drift Model (`b1` vs. `b2`)

Every case sets `co2_2 = None` (single CO₂ sensor per ASV) and `co2_1 = c_true + b_i(t)` with $b _ i(t) = b _ {0,i} + \dot{b} _ i \cdot (t / 86400)$:

| ASV | `b1_clean` | `b2_bias_drift` $b _ {0,i}$ (ppm) | `b2_bias_drift` $\dot{b} _ i$ (ppm day⁻¹) | Total shift at day 11 (ppm) |
| :--- | :---: | :---: | :---: | :---: |
| `Oshen1` | `(0.0, 0.0)` | `+0.25` | `+0.024` | `+0.514` |
| `Oshen2` | `(0.0, 0.0)` | `-0.15` | `-0.006` | `-0.216` |
| `Oshen3` | `(0.0, 0.0)` | `-0.05` | `+0.018` | `+0.148` |
| **Fleet Mean** | `(0.0, 0.0)` | `+0.0167` | `+0.012` | `+0.149` |

### 4. Exact WTT Transit-Lag Identities & Visibility Metric

Under WTT (`FluxMethod.WIND_TRAVEL_TIME`, `startup_backfill_window=None`), two distinct transit-lag terms arise across the factorial matrix:

#### Biological-decay transit lag (diagnosed in `b1_clean` rows)

For any triangle centered at the origin, the area-weighted upwind entry offset satisfies $\int (-x _ {\text{in}})\thinspace dA / (U A _ {\text{tri}}) = \frac{2}{3}\bar{\tau} _ {\text{flux}}$ identically at every azimuth, because chord length $L(y)$ is piecewise linear with $\int L^2\thinspace dy = \frac{2}{3} L _ {\max} A _ {\text{tri}}$ and $\bar{\tau} _ {\text{flux}} = L _ {\max} / (2 U)$. Thus WTT's biological-decay lag bias is:

$$
\Delta _ {\text{lag,decay},k} = \Phi _ {\text{true},k}\left(\exp\negthinspace\left(\frac{2\thinspace \bar{\tau} _ {\text{flux},k}}{3\thinspace \tau _ {\text{decay}}}\right) - 1\right)
$$

#### Common-mode linear-drift transit lag (diagnosed in `b2_bias_drift` rows)

Common-mode static bias $\bar{b} _ 0$ cancels identically in $c _ {\text{up}} - c _ {\text{down}}$, whereas common-mode linear drift $\bar{\dot{b}} _ s = \bar{\dot{b}} / 86400$ (ppm s⁻¹) injects $-\bar{\dot{b}} _ s \tau _ q$ per streamtube. Because $\int _ {\partial\Omega _ {\text{down}}} \tau _ q (\mathbf{w}\cdot\hat{\mathbf{n}} _ e)\thinspace dl = A _ {\text{tri}}$, the exact area-integrated WTT drift-lag bias is:

$$
\Delta _ {\text{lag,drift}} = -C _ {\text{col}}\thinspace A _ {\text{tri}}\thinspace \bar{\dot{b}} _ s
$$

For H1 parameters (where $\bar{\dot{b}} = +0.012\text{ ppm day}^{-1}$), $\Delta _ {\text{lag,drift}} \approx -12.9\text{ tCO} _ 2\text{ hr}^{-1}$.

To classify **`wtt_lag_visible`** cleanly per row:

- In `b1_clean` rows, compare observed hourly error $d _ k = \hat{\Phi} _ k - \overline{\Phi} _ {\text{true},k}$ against $\Delta _ {\text{lag},k} = \Delta _ {\text{lag,decay},k}$.
- In `b2_bias_drift` rows, compare the factorial bias-isolated hourly error $d _ k = (\hat{\Phi} _ {b2,k} - \hat{\Phi} _ {b1,k})$ (on shared finite post-warmup hours, canceling decay lag and `e2` wind lag) against $\Delta _ {\text{lag},k} = \Delta _ {\text{lag,drift}}$.
- Let $\bar{d} = \mathrm{mean}(d _ k)$, $\bar{\Delta} = \mathrm{mean}(\Delta _ {\text{lag},k})$, and $\mathrm{RMSE} _ {\text{non-lag}} = \sqrt{\mathrm{mean}((d _ k - \Delta _ {\text{lag},k})^2)}$:
  - `"yes (hr+mean)"`: same sign, $\lvert \bar{d} - \bar{\Delta} \rvert \le 0.35\lvert \bar{\Delta} \rvert$, and $\lvert \bar{\Delta} \rvert \ge \mathrm{RMSE} _ {\text{non-lag}}$.
  - `"yes (mean)"`: same sign, $\lvert \bar{d} - \bar{\Delta} \rvert \le 0.35\lvert \bar{\Delta} \rvert$, and $\lvert \bar{\Delta} \rvert < \mathrm{RMSE} _ {\text{non-lag}}$.
  - `"partial"`: same sign and $0.35\lvert \bar{\Delta} \rvert < \lvert \bar{d} - \bar{\Delta} \rvert \le 1.0\lvert \bar{\Delta} \rvert$.
  - `"no (masked)"`: opposite sign or $\lvert \bar{d} - \bar{\Delta} \rvert > \lvert \bar{\Delta} \rvert$.

### 5. Lean 10-Column Output Table Schema

`run_carousel_bias_benchmark()` returns a 12-row Polars DataFrame with 10 columns:

1. `env`: `"e1_steady"` | `"e2_var_wind"`
2. `bias`: `"b1_clean"` | `"b2_bias_drift"`
3. `pos`: `"p1_static"` | `"p2_step120"` | `"p3_cont360"`
4. `total_cdr_tco2`: WTT cumulative CDR over finite post-warmup hours (tCO₂)
5. `cdr_err_pct`: Total CDR error `%` relative to ground truth over the same post-warmup hours
6. `rmse_tco2_hr`: Hourly WTT RMSE vs. ground truth (tCO₂ hr⁻¹)
7. `mean_bias_tco2_hr`: Mean hourly error `est - gt` (tCO₂ hr⁻¹)
8. `err_vs_p1_ratio`: $\lvert \text{err} _ {\text{CDR}}[e, b, p] \rvert / \lvert \text{err} _ {\text{CDR}}[e, b, p _ 1] \rvert$ (`1.00` for `p1`; `< 1.0` indicates carousel error attenuation)
9. `err_drift_slope_tco2_hr_day`: OLS linear slope of hourly error vs. elapsed days (tCO₂ hr⁻¹ day⁻¹), exposing uncancelled temporal drift
10. `wtt_lag_visible`: `"yes (hr+mean)"` | `"yes (mean)"` | `"partial"` | `"no (masked)"`

`print_bias_benchmark_metrics()` prints:

- A 3-line setup header (ring radius, triangle area, $\Phi _ 0 \to \Phi _ {\text{end}}$, total ground-truth CDR, `p2` schedule, `b2` per-ASV bias/drift, and analytical reference lag values $\Delta _ {\text{lag,decay}}$ and $\Delta _ {\text{lag,drift}}$).
- The formatted 12-row table using shared `_benchmark_table_config()`.
- A 2-line footer reporting the `p2_step120` holds-only CDR `%` error for each of the 4 `(env, bias)` pairs (contrasting symmetric holds-only `[0°, 120°, 240°]` vs. all-hours including the 2 asymmetric transit arcs `[0°, 240°]`) and the `wtt_lag_visible` legend.

---

## Proposed File Changes

### 1. [MODIFY] [synthetic.py](../src/perimeter_flux/synthetic.py)

- **Shared table formatting refactor**:
  - Add `_benchmark_table_config() -> pl.Config` returning a single `pl.Config(tbl_cols=-1, tbl_rows=-1, thousands_separator=",", tbl_cell_numeric_alignment="RIGHT", tbl_hide_column_data_types=True, tbl_hide_dataframe_shape=True, tbl_width_chars=shutil.get_terminal_size().columns, float_precision=2)`.
  - Refactor `print_benchmark_metrics()` to replace its nested `with pl.Config(...)` pair with `with _benchmark_table_config():`.
- **Carousel constants, dataclass, and schema**:
  - `CAROUSEL_ENV_MODES`, `CAROUSEL_BIAS_MODES`, `CAROUSEL_POS_MODES`.
  - Frozen `SensorBiasDrift(static_bias_ppm: float, linear_drift_ppm_day: float)` dataclass and `DEFAULT_CAROUSEL_SENSOR_DRIFT`.
  - `_CAROUSEL_BENCHMARK_SCHEMA` (10-column `pl.Schema`).
- **Private helpers**:
  - `_carousel_rotation_deg(t_hr, pos_mode, *, hold_hours, transit_hours)`
  - `_carousel_wind_uv(t_hr, env_mode, *, init_heading_deg=10.0)`
  - `_is_stepped_hold_hour(hour_idx, *, hold_hours, transit_hours)`
  - `_ols_slope_per_day(t_days, values)`
  - `_classify_transit_lag_visibility(obs_series, expected_lag_series)`
- **Public API**:
  - `generate_carousel_case(env_mode, bias_mode, pos_mode, *, vertices=ACAPULCO_EDDY_VERTICES, start_time=None, hold_hours=72, transit_hours=24, decay_tau_days=10.0, init_wind_heading_deg=10.0, sensor_drifts=DEFAULT_CAROUSEL_SENSOR_DRIFT) -> tuple[pl.DataFrame, pl.DataFrame, ScenarioMetadata]`
  - `run_carousel_bias_benchmark(*, vertices=ACAPULCO_EDDY_VERTICES, hold_hours=72, transit_hours=24, decay_tau_days=10.0, init_wind_heading_deg=10.0, sensor_drifts=DEFAULT_CAROUSEL_SENSOR_DRIFT, config=None) -> tuple[pl.DataFrame, dict[tuple[str, str], float]]` (or return the 12-row `pl.DataFrame` cleanly and compute the `p2` holds-only summary via a small helper; confirm preference before coding, defaulting to returning `pl.DataFrame` from `run_carousel_bias_benchmark()` and keeping `p2` holds-only summary helper lightweight).
  - `print_bias_benchmark_metrics() -> None`

### 2. [MODIFY] [pyproject.toml](../pyproject.toml)

Add console script under `[project.scripts]`:

```toml
[project.scripts]
acpf-benchmark = "perimeter_flux.synthetic:print_benchmark_metrics"
acpf-bias-benchmark = "perimeter_flux.synthetic:print_bias_benchmark_metrics"
```

### 3. [MODIFY] [acpf_math.md](acpf_math.md) & [symbols.md](symbols.md)

- Add a concise subsection under Section 6 of [acpf_math.md](acpf_math.md) documenting the 3-ASV `2 × 2 × 3` carousel bias-drift benchmark and the exact $\frac{2}{3}\bar{\tau} _ {\text{flux}}$ decay-lag and $-C _ {\text{col}} A _ {\text{tri}} \bar{\dot{b}} _ s$ drift-lag identities (keeping well below the 2000-brace-unit budget; baseline is 1731/2000).
- Add all new math symbols to [symbols.md](symbols.md) in alphabetical order within their existing sections (zero symbol collisions):
  - Section 1 (Time): $\tau _ {\text{decay}}$, $\tau _ {\text{hold}}$, $\tau _ {\text{trans}}$, $\bar{\tau} _ {\text{flux}}$.
  - Section 2 (Geodesy & Geometry): $A _ {\text{tri}}$, $\alpha _ {\text{rot}}$, $\vartheta _ i$.
  - Section 3 (Wind & CO₂): $b _ {0,i}$, $\dot{b} _ i$, $\bar{b} _ 0$, $\bar{\dot{b}}$, $\bar{\dot{b}} _ s$, $\mathbf{g} _ c$, $g _ {c,0}$.
  - Section 4 (Thermodynamics & Flux): $C _ {\text{col}}$, $\Delta _ {\text{lag,decay}}$, $\Delta _ {\text{lag,drift}}$, $\Phi _ 0$, $\Phi _ {\text{true}}$.

### 4. [MODIFY] [test_synthetic.py](../tests/perimeter_flux/test_synthetic.py)

Write tests first (TDD) in a new `TestCarouselBiasBenchmark` class:

1. **Generator schemas, hourly sampling, kinematics, and determinism**:
   - All 12 `(env, bias, pos)` combinations match `_ASV_SCHEMA` / `_MET_SCHEMA`, 3 ASVs (`Oshen1..Oshen3`), `co2_2` all null, exact hourly timestamps (`0..264 hr`, 265 samples/ASV), deterministic output, and exact 264-row exponentially decaying `ground_truth_hourly`.
   - Initial wind heading is misaligned (`10°`) in both `e1_steady` and `e2_var_wind`.
   - Kinematics verify fixed `p1_static`, stepped `p2_step120` holds (`0°/120°/240°`) and linear ramps (`(72, 96)`, `(168, 192)`), and continuous `p3_cont360` (`0° → 360°`) at constant $R _ {\text{ring}}$.
   - Antimeridian continuity verified on `IDL_EQUATOR_EDDY_VERTICES`; invalid mode strings or non-positive parameters raise `ValueError`.
2. **Physical & mathematical invariants (tolerance-based, no brittle exact floats)**:
   - Every hourly period across all 12 cases is `ErrorBar.STABLE`.
   - In `(e1_steady, b1_clean, p1_static)`, WTT mean bias matches exact $\Delta _ {\text{lag,decay}} > 0$ within tight relative tolerance and triggers `wtt_lag_visible == "yes (hr+mean)"`.
   - Under pure common-mode drift (`b0 = 0`, identical `drift = +0.012 ppm day⁻¹`), factorial `b2 - b1` mean error in `e1_steady` matches exact $-C _ {\text{col}} A _ {\text{tri}} \bar{\dot{b}} _ s$ within `< 1%` across `p1`, `p2`, `p3`, with `wtt_lag_visible == "yes (hr+mean)"`.
   - Under pure static differential bias (`drift = 0`), `p3_cont360` and `p2_step120` holds-only strongly attenuate CDR error vs. `p1_static` (`err_vs_p1_ratio < 0.15`).
   - Full 12-row H1 `run_carousel_bias_benchmark()` matches the 10-column `_CAROUSEL_BENCHMARK_SCHEMA`, `p1` rows have `err_vs_p1_ratio == 1.0`, and `p2`/`p3` attenuate total CDR error vs. `p1`.
3. **CLI printer & shared config smoke tests**:
   - `_benchmark_table_config()` returns a valid `pl.Config` with `tbl_cols=-1` and `tbl_rows=-1`.
   - Both `print_benchmark_metrics()` (existing) and `print_bias_benchmark_metrics()` (new) execute cleanly via `capsys`, outputting all 12 factorial rows without vertical truncation.

---

## Verification Plan

### Automated Checks

```bash
uv run pytest
uv run ruff check .
uv run ty check
uv run rumdl check doc/acpf_math.md doc/symbols.md doc/bias_benchmark_plan.md
uv run python scripts/check_math.py doc/acpf_math.md doc/symbols.md doc/bias_benchmark_plan.md
```

### Manual Verification

```bash
uv run acpf-bias-benchmark
uv run acpf-benchmark
```

Confirm both CLI benchmarks render cleanly without column/row truncation, physically plausible error attenuation across `p1 → p2 → p3`, and clear `wtt_lag_visible` annotations.
