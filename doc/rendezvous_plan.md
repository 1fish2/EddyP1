# Implementation Plan: Simplified No-Swap Rover, Rendezvous Detection & ACPF Output Bundle

## Summary of Agreed Design Decisions

All design branches were resolved via `/grill-me`:

1. **Rover configuration & defaults**:
   - At most **one full-time rover** per experiment; all other ASVs are **full-time station-keepers** (no role-swapping). Station-keepers alone define the ACPF perimeter hull and flux calculation.
   - `ACPFConfig.rover_asv_id` accepts `"none"`, `"auto"`, `"last"`, or an explicit `asv_id`.
   - Low-level library default (`ACPFConfig`): `"none"` (keeps all 342 existing non-rover tests/scenarios unchanged).
   - File / CLI runner (`acpf-run` / `run_acpf_from_csv`) default: `"auto"` (resolves to `"none"` for 2 ASVs, `"last"` = alphabetically last `asv_id` for ≥ 3 ASVs, raises `ValueError` for < 2 ASVs).
   - Safeguard: Selecting `"last"` or an explicit `rover_asv_id` requires at least 2 remaining station-keepers (raises `ValueError` otherwise).
2. **Meteorology fallback (`mblh_m`, `t_air_k`, `p_atm_pa`)**:
   - Add configurable `ACPFConfig.default_mblh_m: float = 700.0` (used alongside existing `default_t_air_k = 293.15` and `default_p_atm_pa = 101_325.0` whenever `met_series` is omitted).
   - Add `ACPFConfig.met_max_interp_gap: timedelta = timedelta(hours=12)` so upcoming 4×/day (6-hourly) downloaded MBLH/temperature series interpolate cleanly to hourly periods without loosening the 3-hour ASV `max_interp_gap`.
3. **One-pass rover rendezvous detection**:
   - Evaluated at the **rover's raw telemetry timestamps** (interpolating each station-keeper's 3D ECEF position, CO₂, and `(u_wind, v_wind)` to the rover's timestamps within `max_interp_gap`).
   - Simple fixed distance gate: 3D ECEF chord distance `d <= config.rendezvous_max_distance_m` (default `20_000.0` m = 20 km).
   - Contiguous matching samples per station-keeper (breaking on `d > 20 km` or gap `> max_interp_gap`) are grouped into rendezvous intervals reporting **`station_keeper - rover`** ("other ASV minus rover ASV") average CO₂ and wind differences.
4. **ACPF output directory & sidecar metadata**:
   - Writes 5 CSV files (`summary.csv`, `hourly.csv`, `rendezvous.csv`, `edges.csv`, `aligned_asvs.csv`) + one `<stem>.meta.json5` sidecar formatted identically to `src/perimeter_flux/ingest.py`.
   - Every per-CSV manifest inside `<stem>.meta.json5` includes a **`"title"`** field explaining that CSV file's purpose/semantics.
   - Both `summary.csv` and `<stem>.meta.json5` report **both** strict measured sums (`measured_cdr_tco2`, `measured_cdr_tco2_km2`) and duration-scaled totals (`duration_scaled_cdr_tco2`, `duration_scaled_cdr_tco2_km2`), with default `max_error_bar = ErrorBar.TWO_ASV_EXTRAPOLATED`.
5. **Synthetic benchmarks, CLI, notebook & docs**:
   - Replace the role-swapping Shuttle-Rover benchmark in `synthetic.py` with a **no-swap Rover Rendezvous benchmark** covering both **3-ASV** (2 station-keepers + 1 rover) and **4-ASV** (3 station-keepers + 1 rover), compared against the 3-ASV carousel.
   - Add a `"rover_rendezvous"` scenario to `SCENARIO_NAMES`, update `charts.py` and `notebooks/acpf_exploration.py` to distinguish the rover visually and display the rendezvous table, add `acpf-run` CLI in `pyproject.toml`, and update `doc/` files.

---

## Architecture & Module-by-Module Changes

```mermaid
flowchart LR
    IN["Ingested CSV + .meta.json5\n(or in-memory DataFrame)"] --> HOOK["Future Hook Point:\nC-Star Temp Comp & Rover Bias Adj"]
    HOOK --> RDV["rendezvous.py:\ndetect_rover_rendezvous()\n(raw rover timestamps, d <= 20 km)"]
    HOOK --> SPLIT["Split Station-Keepers vs Rover\n(resolve_rover_asv_id)"]
    SPLIT --> ST13["Stages 1-3 (pipeline.py):\nPerimeter ACPF on Station-Keepers +\nRover ENU Track in aligned_asvs"]
    RDV --> RES["ACPFResult\n(hourly, edges, aligned_asvs, rendezvous)"]
    ST13 --> RES
    RES --> OUT["io.py / acpf-run:\nsummary.csv, hourly.csv, rendezvous.csv,\nedges.csv, aligned_asvs.csv, stem.meta.json5"]
```

### 1. Configuration & Rover Resolution (`src/perimeter_flux/config.py`)

- Add named constants:
  - `DEFAULT_MBLH_M: float = 700.0`
  - `DEFAULT_MET_MAX_INTERP_GAP: timedelta = timedelta(hours=12)`
  - `DEFAULT_ROVER_ASV_ID: str = "none"`
  - `DEFAULT_RENDEZVOUS_MAX_DISTANCE_M: float = 20_000.0`
- Add fields and `__post_init__` validation to `ACPFConfig`:
  - `rover_asv_id: str = DEFAULT_ROVER_ASV_ID` (non-empty `str`, cannot start with `PSEUDO_ASV_PREFIX`)
  - `default_mblh_m: float = DEFAULT_MBLH_M` (finite > 0)
  - `met_max_interp_gap: timedelta = DEFAULT_MET_MAX_INTERP_GAP` (positive `timedelta`)
  - `rendezvous_max_distance_m: float = DEFAULT_RENDEZVOUS_MAX_DISTANCE_M` (finite > 0)
- Add `resolve_rover_asv_id(asv_ids: Sequence[str], rover_asv_id: str) -> str | None`:
  - Deduplicates and sorts real `asv_ids` (excluding pseudo-ASVs).
  - `"none"` -> returns `None`.
  - Any non-`"none"` value (`"auto"`, `"last"`, or explicit ID):
    - Raises `ValueError` if `len(unique_ids) < 2`.
    - `"auto"` -> `None` when `len(unique_ids) == 2`, else `unique_ids[-1]`.
    - `"last"` -> raises `ValueError` if `len(unique_ids) < 3` (must leave ≥ 2 station-keepers), else `unique_ids[-1]`.
    - Explicit `asv_id` -> raises `ValueError` if not in `unique_ids` or if `len(unique_ids) < 3`.

### 2. One-Pass Rover Rendezvous Detection (`src/perimeter_flux/rendezvous.py`)

- New lean module containing:
  - `RENDEZVOUS_SCHEMA` (`pl.Schema`):
    - `station_keeper_asv_id` (`String`), `rover_asv_id` (`String`)
    - `start_time`, `end_time` (`Datetime("us", "UTC")`), `duration_hours` (`Float64`), `n_samples` (`Int64`)
    - `min_distance_km`, `mean_distance_km` (`Float64`)
    - `mean_co2_diff_ppm`, `std_co2_diff_ppm` (`Float64`, `station_keeper - rover`)
    - `mean_u_wind_diff_m_s`, `mean_v_wind_diff_m_s`, `mean_wind_speed_diff_m_s`, `mean_wind_dir_diff_deg` (`Float64`, `station_keeper - rover`, wrap-safe circular mean for direction)
  - `detect_rover_rendezvous(asv_telemetry: pl.DataFrame, rover_asv_id: str | None, *, config: ACPFConfig) -> pl.DataFrame`:
    - Evaluates at each unique sorted timestamp of the rover with finite `(latitude, longitude)`.
    - We do **not** receive or use ASV Z-axis (elevation) data: for each station-keeper ASV, 2D sea-level `(latitude, longitude)` (fixed sea-level ellipsoid `h_ellip = 0`) is mapped via `latlon_to_ecef` into sea-level WGS 84 ECEF Cartesian vectors solely to avoid ±180° International Date Line and polar wrap discontinuities (matching `resample.py` and `ingest.py`), then interpolated alongside reconciled `co2_ppm` (`co2_1` / `co2_2`), `u_wind`, and `v_wind` to the rover's timestamps (reusing `resample.py`'s interpolation helper and gating by `config.max_interp_gap`).
    - Flags timestamps with sea-level chord distance `<= config.rendezvous_max_distance_m`.
    - Splits into contiguous rendezvous intervals per station-keeper (new interval whenever `d > threshold` or inter-sample gap `> config.max_interp_gap`), then aggregates the interval statistics.
  - `fit_rover_bias_drifts(rendezvous_df: pl.DataFrame, station_keeper_ids: Sequence[str], rover_asv_id: str, ref_time: datetime) -> dict[str, SensorBiasDrift]`:
    - Fits relative `(static_bias_ppm, linear_drift_ppm_day)` directly from `rendezvous_df` (using interval midpoint times and `mean_co2_diff_ppm`, zero-sum gauge constraint) — powers the benchmark now and directly prepares the upcoming production bias-adjustment step.

### 3. Pipeline Integration (`src/perimeter_flux/resample.py`, `src/perimeter_flux/pipeline.py`)

- `resample.py`:
  - Update `resample_met_series` to use `config.met_max_interp_gap` (default 12 hr) instead of `config.max_interp_gap` (3 hr) so 4×/day met series work seamlessly.
- `pipeline.py`:
  - Extend `_ALIGNED_ASVS_SCHEMA` with `is_rover: pl.Boolean`.
  - Extend `ACPFResult` with `rendezvous: pl.DataFrame` and `rover_asv_id: str | None = None`.
  - Make `met_series: pl.DataFrame | None = None` optional in `compute_acpf(...)` and `compare_flux_methods(...)`: when `None`, build a constant met table at `grid` using `config.default_mblh_m` (700 m), `config.default_t_air_k`, and `config.default_p_atm_pa`.
  - In `compute_acpf(...)`:
    - Resolve `rover_id = resolve_rover_asv_id(...)`.
    - Compute `rendezvous_df = detect_rover_rendezvous(asv_telemetry, rover_id, config=config)`.
    - Run `compute_acpf_from_aligned` strictly on **station-keeper** aligned rows (excluding `rover_id`).
    - Resample the rover onto `grid`, project its `(x_km, y_km)` into each period's station-keeper local ENU origin, and append those rows to `result.aligned_asvs` with `on_hull=False, is_rover=True`.
  - Add `summarize_acpf_totals(hourly_df: pl.DataFrame, *, time_interval: timedelta = DEFAULT_TIME_INTERVAL, max_error_bar: ErrorBar = ErrorBar.TWO_ASV_EXTRAPOLATED, n_rendezvous: int = 0) -> pl.DataFrame` returning a 1-row `summary.csv` DataFrame containing both strict measured CDR (`measured_cdr_tco2`, `measured_cdr_tco2_km2`) and duration-scaled CDR (`duration_scaled_cdr_tco2`, `duration_scaled_cdr_tco2_km2`), mean rates, hour counts, coverage %, and mean hull area.

### 4. CSV + JSON5 I/O & `acpf-run` CLI (`src/perimeter_flux/io.py`, `src/perimeter_flux/ingest.py`, `pyproject.toml`)

- Share `build_column_metadata(df)` cleanly between `ingest.py` and `io.py` (no duplicated manifest stats logic).
- New module `src/perimeter_flux/io.py`:
  - `read_ingested_asv_csv(csv_path: Path) -> tuple[pl.DataFrame, dict[str, Any] | None]`: reads `ingest.py` CSV (adding null `co2_2` if absent; preserving any extra columns such as temperature for future compensation) and loads sibling `<stem>.meta.json5` if present.
  - `read_met_csv(csv_path: Path) -> pl.DataFrame`: reads optional external met CSV (`timestamp`, `mblh_m`, optional `t_air_k`, `p_atm_pa`, `u_wind_ext`, `v_wind_ext`).
  - `write_acpf_output(result: ACPFResult, output_dir: Path, *, stem: str = "acpf", config: ACPFConfig, max_error_bar: ErrorBar = ErrorBar.TWO_ASV_EXTRAPOLATED, input_meta: dict[str, Any] | None = None, input_csv_path: Path | None = None, met_source: str = "constant_default") -> Path`:
    - Writes `summary.csv`, `hourly.csv`, `rendezvous.csv`, `edges.csv`, `aligned_asvs.csv` (UTC ISO-8601 `%Y-%m-%dT%H:%M:%SZ`).
    - Writes `<stem>.meta.json5` (same `json5.dumps` formatting as `ingest.py`) with top-level `title`, `created_at`, `provenance`, `config`, `summary`, and `manifests` (each CSV entry having **`title`**, `filename`, `file_size`, `row_count`, and per-column `columns` stats—including `min_distance_km`, `mean_distance_km`, and `std_co2_diff_ppm` in the `rendezvous.csv` manifest so downstream calibration can weight closer passes).
  - `run_acpf_from_csv(input_csv: Path, output_dir: Path, *, met_csv: Path | None = None, config: ACPFConfig | None = None, stem: str = "acpf", max_error_bar: ErrorBar = ErrorBar.TWO_ASV_EXTRAPOLATED) -> ACPFResult`:
    - Defaults `rover_asv_id="auto"` (raising `ValueError` if < 2 ASVs).
  - CLI `main()` registered in `pyproject.toml` as `acpf-run = "perimeter_flux.io:main"`.

### 5. Synthetic Benchmarks & Exploration Scenario (`src/perimeter_flux/synthetic.py`)

- Replace the role-swapping Shuttle-Rover benchmark (`SHUTTLE_POS_MODES`, `generate_shuttle_rover_case`, `run_shuttle_rover_bias_benchmark`) with the **simplified no-swap Rover Rendezvous benchmark**:
  - `ROVER_BENCHMARK_MODES = ("r1_raw_3asv", "r2_cal_3asv", "r3_raw_4asv", "r4_cal_4asv")` — **copy the 3 bullet points below directly into a comment on `ROVER_BENCHMARK_MODES`** in `src/perimeter_flux/synthetic.py`:
    - **3-ASV (`2 station-keepers + 1 full-time rover`)**: 2 station-keepers hold fixed upwind/downwind vertices (`TWO_ASV_EXTRAPOLATED` diamond, zero role-handoff gaps); full-time rover shuttles straight downwind + V-tack upwind (also sampling beyond the eddy rim) and rendezvouses within 20 km at both endpoints.
    - **4-ASV (`3 station-keepers + 1 full-time rover`)**: 3 station-keepers hold an equilateral `STABLE` perimeter triangle; full-time rover tours the eddy interior, rim, and beyond, rendezvousing within 20 km at all 3 vertices.
    - **`cal` modes**: calibrate relative static bias & linear drift purely via `detect_rover_rendezvous` + `fit_rover_bias_drifts` (no ground-truth peeking), comparing areal RMSE and CDR error % directly against the 3-ASV Carousel (`p1_static`, `p2_step120`, `p3_cont360`) in `uv run acpf-bias-benchmark`.
- Add `"rover_rendezvous"` to `SCENARIO_NAMES` (4 ASVs: 3 station-keepers `Oshen1..3` + 1 full-time rover `Oshen4` moving inside and outside the eddy perimeter with multiple rendezvous passes and a realistic +0.6 ppm rover offset so differences are immediately visible in the notebook).

### 6. Charts & Marimo Notebook (`src/perimeter_flux/charts.py`, `notebooks/acpf_exploration.py`)

- `charts.py`:
  - Update `build_polygon_flux_map(...)`:
    - Add `"Rover"` to the ASV role scale (distinct orange `#ff7f0e` / diamond-cross or star marker with bold `"Rover"` label, distinct from `"Hull"`, `"Pseudo-ASV"`, and `"Interior"`).
    - Render a subtle dashed full-trajectory trail for the rover across the map and highlight active rendezvous intervals (dashed proximity link when the rover is within rendezvous range during `selected_period`).
  - Update `build_sensor_reliability_table(...)`: add a `role` column (`"Rover"` vs. `"Station-Keeper"`).
- `notebooks/acpf_exploration.py`:
  - Add a **Rover ASV** dropdown (`auto`, `none`, `last`, plus explicit IDs), defaulting cleanly (`"auto"` for `"rover_rendezvous"`, `"none"` for non-rover scenarios or user-selectable).
  - Display `measured_cdr_tco2` & `duration_scaled_cdr_tco2` totals in the Panel 1 banner.
  - Add a **Rover Rendezvous Table** panel displaying `acpf_result.rendezvous` (`station_keeper_asv_id`, `start_time`, `end_time`, `duration_hours`, `min_distance_km`, `mean_co2_diff_ppm`, wind diffs).

### 7. Documentation Updates (`doc/`)

- `doc/phase1.md`: Simplify Deployment 1 from role-swapping to **1 full-time rover + 2 full-time station-keepers** (keeping straight-downwind + V-tack upwind routing + beyond-eddy excursions, noting zero handoff gaps and updated drift-identifiability analysis).
- `doc/acpf_math.md`: Document rover exclusion from perimeter hull, one-pass raw-timestamp rendezvous detection (`d <= 20 km`), `other - rover` difference definitions, and the ACPF CSV + `.meta.json5` output specification.
- `doc/symbols.md`: Add new config/rendezvous symbols (`default_mblh_m`, `met_max_interp_gap`, `rover_asv_id`, `rendezvous_max_distance_m`) with zero symbol collisions.
- `doc/measurement.md` Section 3.4 is already updated for the no-swap rover protocol; update `doc/science_background.md` as needed to align references to the simplified no-swap rover model.

---

## Verification & TDD Plan

1. **Write unit tests first** (strict TDD):
   - `tests/perimeter_flux/test_config.py`: validate new `ACPFConfig` defaults/bounds and `resolve_rover_asv_id` (`"none"`, `"auto"`, `"last"`, explicit, `< 2` ASVs error, `< 2` remaining station-keepers error).
   - `tests/perimeter_flux/test_rendezvous.py`: test raw-timestamp proximity detection (`d <= 20 km`), interval splitting across gaps/excursions, exact `station_keeper - rover` CO₂ & circular wind-direction differences, simultaneous 3-way rendezvous, and `fit_rover_bias_drifts` recovery.
   - `tests/perimeter_flux/test_io.py`: test `read_ingested_asv_csv` (with/without `.meta.json5`), `write_acpf_output` (all 5 CSVs + `<stem>.meta.json5` valid JSON5 with per-CSV `"title"` fields and both measured + duration-scaled totals), `run_acpf_from_csv` default `"auto"` rover & 700 m MBLH fallback, and `< 2` ASVs error.
   - `tests/perimeter_flux/test_synthetic.py`: update tests for no-swap 3-ASV & 4-ASV Rover Rendezvous benchmarks + `"rover_rendezvous"` scenario.
   - `tests/perimeter_flux/test_acpf_exploration.py`: verify `"Rover"` marker rendering in `build_polygon_flux_map`, `role` column in reliability table, and notebook execution on `"rover_rendezvous"`.
2. **Run full verification suite**:
   - `uv run pytest`
   - `uv run ruff check .`
   - `uv run ty check`
   - `uv run rumdl check doc/`
   - `uv run acpf-bias-benchmark`
   - Smoke-test `uv run acpf-run` on a temporary ingested CSV to inspect the generated CSV directory and `<stem>.meta.json5`.
