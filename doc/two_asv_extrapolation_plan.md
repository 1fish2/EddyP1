<!--suppress ALL -->
# Implementation Plan: `ErrorBar.TWO_ASV_EXTRAPOLATED` Diamond Extrapolation

## Goal Description

Implement the previously deferred `ErrorBar.TWO_ASV_EXTRAPOLATED` perimeter-flux estimator so the ACPF pipeline produces physically grounded Carbon Dioxide Removal Rate (CDRR) estimates during:

1. **Two-ASV deployments (`N_tot = 2`)** — such as an initial 2-vessel Oshen C-Star field experiment.
2. **Degenerate multi-ASV geometries (`N_tot >= 3`)** — where active vessels align onto a 1D line or narrow sliver (where $Q _ {\text{iso}} < Q _ {\text{iso,min}}$, $\mathrm{rank}(\tilde{\mathbf{P}}) < 2$, `QhullError`, or $A _ {\text{hull}} < A _ {\min}$) while spanning an eddy-scale chord.

The estimator constructs a counterclockwise (CCW) 4-vertex **diamond polygon** with the two most distant real ASVs (at $\mathbf{p} _ 1, \mathbf{p} _ 2$, ordered alphabetically as `id_1 < id_2`) at opposite vertices and two synthetic **pseudo-ASVs** (`"*{id_1}-{id_2}"` and `"*{id_2}-{id_1}"`) offset perpendicularly from the chord midpoint $\mathbf{p} _ {\text{mid}}$ by $\xi _ {\text{diam}} \lVert \mathbf{p} _ 2 - \mathbf{p} _ 1 \rVert _ 2$, interpolated to the midpoint CO₂ concentration and wind vector, and guarded by minimum diamond area $(A _ {\text{diam}} \ge A _ {\min})$ and wind-to-chord alignment $(\beta _ w \le \beta _ {w,\max})$.

---

## User Review Required

> [!IMPORTANT]
> **Aligned Design Decisions (from Design Interview)**
>
> - **Offset constant & validation**: Named constant `DEFAULT_DIAMOND_OFFSET_RATIO: float = 0.5` (`ACPFConfig.diamond_offset_ratio`, math symbol $\xi _ {\text{diam}}$), validated in `(0.0, 0.5]`, plus `PSEUDO_ASV_PREFIX: str = "*"` and helper `is_pseudo_asv_id(asv_id: str) -> bool`.
> - **Co-located / calibration-raft fallback**: Whenever $A _ {\text{diam}} = \xi _ {\text{diam}} d _ {12}^2 < A _ {\min}$ (`min_hull_area_m2`, including `d12 = 0`), classify the period as `ErrorBar.INSUFFICIENT_ASVS` with `NaN` flux (effectively < 2 distinct perimeter stations; note this intentionally updates the existing tiny-cluster assertion in [test_flux.py](../tests/perimeter_flux/test_flux.py#L424-L434)).
> - **Wind-to-chord alignment cutoff**: Named constant `DEFAULT_MAX_EXTRAPOLATED_WIND_ANGLE_DEG: float = 45.0` (`ACPFConfig.max_extrapolated_wind_angle_deg`, math symbol $\beta _ {w,\max}$, validated in `(0.0, 90.0]`). When active transport wind speed exceeds `MIN_WIND_SPEED_EPS` and acute chord misalignment $\beta _ w > \beta _ {w,\max}$, retain diamond geometry diagnostics (`edges` with `NaN` flux, `asv_details`, `hull_area_m2`) while returning `NaN` for `lateral_cdrr_tco2_hr` and `lateral_cdrr_tco2_km2_hr` with `ErrorBar.TWO_ASV_EXTRAPOLATED`.
> - **Real-only diagnostics & downstream table contract**: Compute `n_asvs_total`, `mean_wind_u/v`, `box_mean_co2_ppm`, `wind_constancy_min`, `max_co2_sensor_diff_ppm`, `flagged_co2_asv_ids`, and `max_asv_drift_speed_m_s` strictly over **real** ASVs. Set `n_asvs_hull = 4` anchored at `id_1` (alphabetically smallest real endpoint). Include `*` pseudo-ASVs in `asv_details` / `aligned_asvs` for polygon maps while filtering `*` rows out of CO₂ sensor QA charts and reliability tables.
> - **Scenarios, notebook & duplicate file cleanup**: Add `"two_asv_diamond"` to [synthetic.py](../src/perimeter_flux/synthetic.py), render `*` pseudo-ASVs with distinct styling in [charts.py](../src/perimeter_flux/charts.py), add interactive extrapolation and `max_error_bar` controls to [acpf_exploration.py](../notebooks/acpf_exploration.py), and delete the duplicate root `acpf_exploration.py`.

---

## Scored Evaluation of 2-ASV Extrapolation Strategies

Let $d _ {12} = \lVert \mathbf{p} _ 2 - \mathbf{p} _ 1 \rVert _ 2$ and $\hat{\mathbf{t}} _ {12} = (\mathbf{p} _ 2 - \mathbf{p} _ 1) / d _ {12}$:

- **Hypothesis 1 (Suitability Score: `0.52` — Selected): Symmetric Diamond + Wind-to-Chord Alignment Cutoff** $(\beta _ w \le 45^\circ)$
  - Reuses the exact Stage 2 CCW edge loop, Stage 3 Eulerian storage pipeline, and polygon map in [charts.py](../src/perimeter_flux/charts.py) with only 2 pseudo-ASVs (`*Oshen1-Oshen2` on the CCW walk from `Oshen1` to `Oshen2`, `*Oshen2-Oshen1` on the return walk).
  - Physically models a linear cross-wind chord taper (peak transit $d _ {12}$ along the central axis tapering to zero residence time at the pseudo-ASV wingtips), yielding exact closed-form flux $\Phi _ {\text{lat}} = \gamma _ {\text{unit}} \kappa _ {\text{CO} _ 2} H _ {\text{eff}} (c _ 1 - c _ 2)(\mathbf{w} _ {\text{align}} \cdot \hat{\mathbf{t}} _ {12})(\xi _ {\text{diam}} d _ {12})$, areal density $\psi _ {\text{lat}}$ invariant to $\xi _ {\text{diam}}$, maximum Polsby-Popper compactness $Q _ {\text{iso}} = \pi / 4$ at $\xi _ {\text{diam}} = 0.5$, and identical `PER_ASV` and `UNIFORM_MEAN` results for $N _ {\text{tot}} = 2$.
  - Because unobservable cross-chord $\nabla c \cdot \hat{\mathbf{u}} _ \perp$ causes diamond flux under a wind-aligned plume to attenuate as $\cos^2\beta _ w$ (vanishing at $\beta _ w = 90^\circ$), gating on $\beta _ w \le \beta _ {w,\max}$ prevents cross-wind periods from biasing multi-hour window averages toward zero.

- **Hypothesis 2 (Suitability Score: `0.28`): Unconditional Symmetric Diamond (No Wind-Angle Gate)**
  - Same geometric elegance, but outputs finite near-zero CDRR when wind blows nearly perpendicular to the 2-ASV chord.

- **Hypothesis 3 (Suitability Score: `0.12`): Inscribed Hexagon / Octagon Extrapolation (4–6 Pseudo-ASVs)**
  - Because Stage 2 midpoint-trapezoidal integration is exact for any plane-linear field on any convex polygon ([acpf_math.md](acpf_math.md) Section 1.1), adding 4+ pseudo-ASVs with linearly projected concentrations produces the *exact same* $\psi _ {\text{lat}}$ and scales $\Phi _ {\text{lat}}$ purely by a constant area ratio while adding extra synthetic vertices to plots.

- **Hypothesis 4 (Suitability Score: `0.08`): 4-Corner Rectangular Flux-Plane Box**
  - Drops the real ASVs as polygon vertices (placing them at edge midpoints instead) and assumes full-diameter drawdown $\Delta c$ uniformly out to the lateral corners, overestimating flank uptake by 2× relative to a tapering diamond of equal width.

### Supporting Web Search Context

- **Sparse 2-buoy mCDR MRV uncertainty:** Sparse arrays face high sensitivity to plume bypass under shifting winds and inter-sensor baseline drift, requiring alignment filtering and explicit uncertainty propagation.
- **Two-station mass-balance box geometry:** Upwind-downwind box models require explicit cross-wind width assumptions (constant, Gaussian $4\sigma _ y$, or transect-integrated) and straight-line wind alignment to avoid flux bias.
- **Polsby-Popper compactness:** A square and a 45°-rotated diamond share the exact maximum 4-vertex Polsby-Popper score $\pi / 4 \approx 0.7854$ due to rotational invariance of area and perimeter.

---

## Ranked Hypotheses for Dominant Residual Uncertainty in a 2-ASV Pilot Experiment

- **H1 (Weight: `0.50`) — Inter-platform CO₂ baseline offset** $b _ 1(t) - b _ 2(t)$: Because a 2-ASV diamond depends entirely on a single upwind-downwind pair difference $c _ 1 - c _ 2$ without redundant upwind-arc cross-checks ([measurement.md](measurement.md) Section 3.3), a `0.10 ppm` inter-vessel drift equals ~100% of a vigorous bloom signal; pre/post raft co-location and scrubbed-zero cycles remain highest priority.
- **H2 (Weight: `0.30`) — Cross-wind plume width vs. fixed width** $\xi _ {\text{diam}} d _ {12}$: A fertilizing patch smaller or wider than the inscribed square $(A _ {\text{diam}} = 0.5 d _ {12}^2)$ scales total $\Phi _ {\text{lat}}$ linearly with $\xi _ {\text{diam}}$ while leaving areal density $\psi _ {\text{lat}}$ invariant ([acpf_math.md](acpf_math.md) Section 5.6); pairing satellite chlorophyll-a patch width with $\xi _ {\text{diam}}$ can tighten total-tonnage scaling.
- **H3 (Weight: `0.20`) — Active-subset transitions in Stage 3 column storage**: When a 6-ASV fleet drops to 2 ASVs mid-front (`degraded_geometry_and_outages`), $\bar{c} _ {\text{box},k}$ shifts from a 6-ASV mean to a 2-ASV mean ([pipeline.py](../src/perimeter_flux/pipeline.py#L356-L392)); subset-consistent storage differencing ([acpf_math.md](acpf_math.md) Section 7.1) is the natural next pipeline refinement.

---

## Mathematical Geometry & Pipeline Flow

```mermaid
flowchart TD
    A["Valid Reconciled Real ASVs (N_tot)"] --> B{"N_tot < 2?"}
    B -- "Yes" --> INS["ErrorBar.INSUFFICIENT_ASVS\n(NaN flux, 0 edges)"]
    B -- "No (N_tot >= 2)" --> C{"N_tot >= 3 and\nrank == 2, ConvexHull OK,\nA_hull >= A_min, Q_iso >= Q_iso,min?"}
    C -- "Yes" --> REG["Regular CCW ConvexHull\n(N_hull >= 3, ErrorBar <= CO2_SENSOR_DISCREPANCY)"]
    C -- "No (N_tot == 2 or line/sliver/tiny)" --> D["Select Furthest Real Pair (p_1, p_2)\nwith id_1 < id_2, span d_12 = ||p_2 - p_1||_2"]
    D --> E{"A_diam = xi_diam * d_12^2 >= A_min?"}
    E -- "No (co-located / raft)" --> INS
    E -- "Yes" --> F["Build 4-Vertex CCW Diamond:\n0: id_1 (p_1)\n1: *id_1-id_2 (p_mid + xi_diam * [dy, -dx])\n2: id_2 (p_2)\n3: *id_2-id_1 (p_mid + xi_diam * [-dy, dx])\nc* = (c_1 + c_2)/2, w* = (w_1 + w_2)/2"]
    F --> G{"||w_align|| > eps_w and\nbeta_w > beta_w,max?"}
    G -- "Yes (cross-wind)" --> MIS["ErrorBar.TWO_ASV_EXTRAPOLATED\n(Diamond geometry retained, NaN flux)"]
    G -- "No (aligned or calm)" --> INT["Shared Stage 2 Edge-Flux Integral\n(ErrorBar.TWO_ASV_EXTRAPOLATED, finite flux)"]
```

Key analytical identities governing the diamond (with $\Delta \mathbf{p} = \mathbf{p} _ 2 - \mathbf{p} _ 1 = (\Delta x, \Delta y)^\top$, $d _ {12} = \lVert \Delta \mathbf{p} \rVert _ 2$, $\hat{\mathbf{t}} _ {12} = \Delta \mathbf{p} / d _ {12}$):

### Area, perimeter, and compactness

$$
A _ {\text{diam}} = \xi _ {\text{diam}} d _ {12}^2, \qquad L _ {\text{perim}} = 4 d _ {12}\sqrt{\frac{1}{4} + \xi _ {\text{diam}}^2}, \qquad Q _ {\text{iso}} = \frac{\pi \xi _ {\text{diam}}}{1 + 4\xi _ {\text{diam}}^2}
$$

At $\xi _ {\text{diam}} = 0.5$, the diamond is an inscribed square of side $d _ {12}/\sqrt{2}$ achieving the unique maximum compactness $Q _ {\text{iso}} = \pi / 4 \approx 0.7854$.

### Closed-form lateral CDRR & invariance of areal flux density to $\xi _ {\text{diam}}$

$$
\Phi _ {\text{lat}} = \gamma _ {\text{unit}}\thinspace \kappa _ {\text{CO} _ 2}\thinspace H _ {\text{eff}}\thinspace (c _ 1 - c _ 2)(\mathbf{w} _ {\text{align}} \cdot \hat{\mathbf{t}} _ {12})(\xi _ {\text{diam}} d _ {12}), \qquad \psi _ {\text{lat}} = 10^6\thinspace \gamma _ {\text{unit}}\thinspace \kappa _ {\text{CO} _ 2}\thinspace H _ {\text{eff}}\thinspace \left(\frac{c _ 1 - c _ 2}{d _ {12}}\right)(\mathbf{w} _ {\text{align}} \cdot \hat{\mathbf{t}} _ {12})
$$

For $N _ {\text{tot}} = 2$, `WindMode.PER_ASV` and `WindMode.UNIFORM_MEAN` produce identical $\Phi _ {\text{lat}}$ while recording raw 1D divergence $D _ w = \xi _ {\text{diam}} d _ {12} (\mathbf{w} _ 2 - \mathbf{w} _ 1) \cdot \hat{\mathbf{t}} _ {12}$.

### Acute wind-to-chord misalignment angle (singularity-free `atan2` formulation)

$$
\beta _ w = \mathrm{degrees}\negthinspace\left(\mathrm{atan2}\negthinspace\left(\lvert w _ {\text{align},x}\hat{t} _ {12,y} - w _ {\text{align},y}\hat{t} _ {12,x} \rvert,\thinspace \lvert \mathbf{w} _ {\text{align}} \cdot \hat{\mathbf{t}} _ {12} \rvert\right)\right) \in [0^\circ,\thinspace 90^\circ]
$$

---

## Proposed Changes (TDD Execution Order)

Per [GEMINI.md](../GEMINI.md), every phase writes failing `pytest` tests **first**, then implements the minimal module changes until `uv run pytest`, `uv run ruff check .`, and `uv run ty check` pass.

### Phase 1: Configuration Constants & Validation

#### [MODIFY] [test_config.py](../tests/perimeter_flux/test_config.py)

- Add unit tests asserting:
  - `PSEUDO_ASV_PREFIX == "*"` and `is_pseudo_asv_id("*Oshen1-Oshen2") is True` vs. `is_pseudo_asv_id("Oshen1") is False`.
  - `DEFAULT_DIAMOND_OFFSET_RATIO == 0.5` and `DEFAULT_MAX_EXTRAPOLATED_WIND_ANGLE_DEG == 45.0`.
  - `ACPFConfig()` defaults `diamond_offset_ratio == 0.5` and `max_extrapolated_wind_angle_deg == 45.0`.
  - Valid boundary configs (`diamond_offset_ratio=0.5`, `diamond_offset_ratio=0.1`, `max_extrapolated_wind_angle_deg=90.0`) succeed; out-of-range values (`0.0`, `-0.1`, `0.51`, `NaN` for `diamond_offset_ratio`; `0.0`, `-5.0`, `90.1`, `NaN` for `max_extrapolated_wind_angle_deg`) raise `ValueError`.

#### [MODIFY] [config.py](../src/perimeter_flux/config.py)

- Define `PSEUDO_ASV_PREFIX: str = "*"`, `DEFAULT_DIAMOND_OFFSET_RATIO: float = 0.5`, `DEFAULT_MAX_EXTRAPOLATED_WIND_ANGLE_DEG: float = 45.0`, and `is_pseudo_asv_id(asv_id: str) -> bool`.
- Add `diamond_offset_ratio` (bounded in `(0.0, 0.5]`) and `max_extrapolated_wind_angle_deg` (bounded in `(0.0, 90.0]`) to `ACPFConfig` and validate them in `ACPFConfig.__post_init__`.

---

### Phase 2: Shared Inverse Local-EN Geodesy Helper

#### [MODIFY] [test_geodesy.py](../tests/perimeter_flux/test_geodesy.py)

- Add round-trip and IDL/Equator tests for `local_en_to_latlon(xy_m, origin_lat_deg, origin_lon_deg)`:
  - Projecting sea-level points via `project_latlon_to_local_en` and inverting horizontal `(x, y)` with `z_enu = 0` recovers `(lat, lon)` within tangent-plane curvature tolerance (`< 1e-3 deg` at 100 km, `< 1e-11 deg` at the origin) and handles `±180°` seamlessly.
  - Validate empty `(0, 2)` and invalid shape handling.

#### [MODIFY] [geodesy.py](../src/perimeter_flux/geodesy.py)

- Add `local_en_to_latlon(xy_m: ArrayLike, origin_lat_deg: float, origin_lon_deg: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]`:

  ```python
  def local_en_to_latlon(
      xy_m: ArrayLike,
      origin_lat_deg: float,
      origin_lon_deg: float,
  ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
      """Map 2D local East-North meters (with z_enu = 0) to WGS 84 (lat_deg, lon_deg)."""
      xy = np.asarray(xy_m, dtype=np.float64)
      if xy.ndim != 2 or xy.shape[1] != 2:
          raise ValueError(f"xy_m must have shape (N, 2), got {xy.shape}.")
      if xy.shape[0] == 0:
          empty = np.empty((0,), dtype=np.float64)
          return empty, empty.copy()

      origin_xyz = latlon_to_ecef([origin_lat_deg], [origin_lon_deg])[0]
      rot = enu_rotation_matrix(math.radians(origin_lat_deg), math.radians(origin_lon_deg))
      enu = np.column_stack((xy, np.zeros(xy.shape[0], dtype=np.float64)))
      return ecef_to_latlon(origin_xyz + enu @ rot)
  ```

- Refactor [synthetic.py](../src/perimeter_flux/synthetic.py#L85-L95) `_en_to_latlon` to reuse `geodesy.py` transformations without duplicated rotation algebra.

---

### Phase 3: Stage 2 Diamond Extrapolation Kernel (`flux.py`)

#### [MODIFY] [test_flux.py](../tests/perimeter_flux/test_flux.py)

- Replace `test_two_asvs_returns_nan_and_two_asv_extrapolated` and update `test_collinear_sliver_and_tiny_area_hulls_return_two_asv_extrapolated` with comprehensive TDD tests covering:
  1. **2-ASV analytical diamond flux & geometry**:
     - Two ASVs (`"Oshen2"`, `"Oshen1"` passed in shuffled order) aligned with wind (`beta_w = 0°` and `180°`): verifies `error_bar is ErrorBar.TWO_ASV_EXTRAPOLATED`, `n_asvs_total == 2`, `n_asvs_hull == 4`, `hull_start_asv_id == "Oshen1"`, CCW edge chain `Oshen1 -> *Oshen1-Oshen2 -> Oshen2 -> *Oshen2-Oshen1 -> Oshen1`, outward unit normals & closure $\sum L _ e \hat{\mathbf{n}} _ e = \mathbf{0}$, `hull_area_m2 == xi * d_12^2`, `hull_compactness == pi / 4` at `xi = 0.5`, exact match to closed-form $\Phi _ {\text{lat}}$ (`rel_tol=1e-10`), and exact invariance of areal density `lateral_cdrr_tco2_km2_hr` across `diamond_offset_ratio` in `{0.2, 0.35, 0.5}`.
  2. **`PER_ASV == UNIFORM_MEAN` identity & `EXTERNAL` mode on 2-ASV diamond**:
     - Confirms `PER_ASV` and `UNIFORM_MEAN` produce identical `lateral_cdrr_tco2_hr` on $N _ {\text{tot}} = 2$ even when $\mathbf{w} _ 1 \ne \mathbf{w} _ 2$, while recording exact 1D wind divergence $D _ w = \xi _ {\text{diam}} d _ {12} (\mathbf{w} _ 2 - \mathbf{w} _ 1) \cdot \hat{\mathbf{t}} _ {12}$.
  3. **Wind-to-chord misalignment attenuation & cutoff**:
     - At $\beta _ w = 30^\circ \le 45^\circ$ under a wind-aligned gradient, verifies $\cos^2(30^\circ) = 0.75$ scaling and finite flux.
     - At $\beta _ w = 46^\circ > 45^\circ$ (and $\beta _ w = 90^\circ$ cross-wind), verifies `error_bar is ErrorBar.TWO_ASV_EXTRAPOLATED`, `math.isnan(res.lateral_cdrr_tco2_hr)`, while retaining the 4 diamond `edges` (with `NaN` edge flux) and 4 `asv_details` (`2 real + 2 * pseudo`).
     - At calm zero wind (`u = v = 0.0`), verifies finite `lateral_cdrr_tco2_hr == 0.0` (not rejected as misaligned).
  4. **All Case 2 degenerate multi-ASV paths** $(N _ {\text{tot}} \ge 3)$:
     - Strictly collinear 3 ASVs (`matrix_rank < 2`, `"Oshen1"`, `"Oshen2"`, `"Oshen3"` spanning ~111 km along North-South with Northward wind): selects endpoints `"Oshen1"` and `"Oshen3"`, constructs `"*Oshen1-Oshen3"` and `"*Oshen3-Oshen1"`, marks intermediate `"Oshen2"` as `on_hull=False`, keeps `n_asvs_total == 3`, `n_asvs_hull == 4`, and averages `mean_wind` and `box_mean_co2_ppm` strictly across the 3 real ASVs.
     - Razor-thin sliver (`Q_iso < 0.05`, spanning ~111 km) and ultra-thin area-failing 100 km sliver (`A_hull < 1 km^2` while `A_diam >> 1 km^2`): both extrapolate a valid diamond and compute finite flux when wind is aligned.
  5. **Co-located & tiny-cluster fallback (`A_diam < min_hull_area_m2`)**:
     - 2 identical-position ASVs (`d_12 = 0`), 2 rafted ASVs 50 m apart, and 3 tiny-triangle ASVs (~500 m apart, `A_diam < 1 km^2`) all return `ErrorBar.INSUFFICIENT_ASVS` with `NaN` flux and `n_asvs_hull == 0`.
  6. **Real-only QA diagnostics & reserved `"*"` prefix guard**:
     - Confirms pseudo-ASVs carry `co2_sensor_diff_ppm = NaN`, `co2_sensor_flagged = False`, `wind_constancy = NaN`, valid WGS 84 `(latitude, longitude)` (including across `±180°` IDL), and do not mask a single-sensor or discrepant real ASV; confirms passing an input `ASVObservation(asv_id="*Fake", ...)` raises `ValueError`.

#### [MODIFY] [flux.py](../src/perimeter_flux/flux.py)

- Reject input observations whose `asv_id` starts with `PSEUDO_ASV_PREFIX` (`"*"`).
- Retain `xy_m, origin_lat_deg, origin_lon_deg = project_latlon_to_local_en(lats, lons)`.
- Factor polygon construction into two clean branches feeding one shared edge-integration loop:
  - **Regular branch** (`n_total >= 3`, `rank == 2`, `ConvexHull` succeeds, `hull_area_m2 >= config.min_hull_area_m2`, `hull_compactness >= config.min_hull_compactness`): builds hull vertex list from rotated `hull.vertices` (`is_extrapolated = False`).
  - **Diamond extrapolation branch** (`n_total == 2` or any of the 4 `n_total >= 3` degeneracy triggers):
    1. Find `(i1, i2)` with `0 <= i1 < i2 < n_total` maximizing squared distance in `xy_m`; compute $d _ {12}$ and $A _ {\text{diam}} = \xi _ {\text{diam}} d _ {12}^2$.
    2. If $A _ {\text{diam}} < A _ {\min}$ (`config.min_hull_area_m2`), return `_degraded_result(ErrorBar.INSUFFICIENT_ASVS, h_eff=h_eff)`.
    3. Compute midpoint $\mathbf{p} _ {\text{mid}}$, pseudo-ASV EN coordinates $\mathbf{p} _ {1\to 2}^\ast$ (`"*{id_1}-{id_2}"`) and $\mathbf{p} _ {2\to 1}^\ast$ (`"*{id_2}-{id_1}"`), inverse geodetic coordinates via `local_en_to_latlon`, and midpoint $c^\ast, \mathbf{w}^\ast$.
    4. Check acute wind-to-chord angle $\beta _ w$ using active transport wind (using $\mathbf{w} _ {\text{ext}}$ in `EXTERNAL` mode, else $\bar{\mathbf{w}} _ k$). If $\lVert \mathbf{w} _ {\text{align}} \rVert _ 2 > \epsilon _ w$ and $\beta _ w > \beta _ {w,\max}$ (`config.max_extrapolated_wind_angle_deg`), mark `wind_misaligned = True` (setting edge and total fluxes to `NaN` while populating diamond geometry, `co2_ref_ppm`, `wind_divergence_m2_s`, `edges`, and `asv_details`).
    5. Run the shared 4-edge CCW perimeter loop starting at `id_1`, returning `ErrorBar.TWO_ASV_EXTRAPOLATED`.

---

### Phase 4: Stage 3 Pipeline Integration (`pipeline.py`)

#### [MODIFY] [test_pipeline.py](../tests/perimeter_flux/test_pipeline.py)

- Update `test_wind_shift_speed_jump_mblh_ramp_and_worst_case_precedence` Hour 5 expectation (where 2 wind-aligned ASVs with uniform 420 ppm now yield finite `0.0` flux under `ErrorBar.TWO_ASV_EXTRAPOLATED`) and add a Hour 6 cross-wind 2-ASV period asserting `NaN` flux under `ErrorBar.TWO_ASV_EXTRAPOLATED`.
- Add an end-to-end 2-ASV multi-hour test verifying:
  - Stage 1 async resampling → Stage 2 diamond flux (`edges.height == 4 * n_hours`, `aligned_asvs.height == 4 * n_hours` with 2 real + 2 `*` pseudo-ASVs per hour, `n_asvs_total == 2`, `n_asvs_hull == 4`) → Stage 3 Eulerian column storage $\Phi _ {\text{stor}}$ and `summarize_window(..., max_error_bar=ErrorBar.TWO_ASV_EXTRAPOLATED)`.

#### [MODIFY] [pipeline.py](../src/perimeter_flux/pipeline.py)

- Verify schema serialization of pseudo-ASV `NaN` fields (`co2_sensor_diff_ppm`, `wind_constancy`, `asv_drift_speed_m_s`) into `_ALIGNED_ASVS_SCHEMA` and update module/function docstrings to note finite flux and storage eligibility for wind-aligned `ErrorBar.TWO_ASV_EXTRAPOLATED` periods.

---

### Phase 5: Synthetic Scenarios, Charts & Marimo Exploration Notebook

#### [MODIFY] [test_synthetic.py](../tests/perimeter_flux/test_synthetic.py)

- Register `"two_asv_diamond"` in `TestSyntheticRegistryAndSchemas` (expecting 2 real ASVs `["Oshen1", "Oshen2"]` in input telemetry).
- Add `test_two_asv_diamond_recovers_exact_diamond_ground_truth_and_pseudo_asvs` testing `"two_asv_diamond"` on both `ACAPULCO_EDDY_VERTICES` and `IDL_EQUATOR_EDDY_VERTICES`: verifies `error_bar == TWO_ASV_EXTRAPOLATED`, 2 `*Oshen1-Oshen2` / `*Oshen2-Oshen1` rows per hour in `aligned_asvs`, and exact analytical diamond CDRR recovery.

#### [MODIFY] [synthetic.py](../src/perimeter_flux/synthetic.py)

- Add `"two_asv_diamond"` to `SCENARIO_NAMES` and `_SCENARIO_BUILDERS`: deploys `"Oshen1"` and `"Oshen2"` at opposite vertices across the eddy diameter (`vertices[1]` and `vertices[4]`) with steady chord-aligned wind, linear CO₂ drawdown gradient, and exact analytical diamond `expected_cdrr_tco2_hr`.

#### [MODIFY] [test_acpf_exploration.py](../tests/perimeter_flux/test_acpf_exploration.py)

- Add visualization tests verifying:
  - `build_polygon_flux_map` renders `"Pseudo-ASV"` markers for `*Oshen1-Oshen2` and `*Oshen2-Oshen1` on `"two_asv_diamond"` and handles misaligned-wind `NaN`-flux diamond edges cleanly (`json.dumps(spec, allow_nan=False)`).
  - `build_sensor_reliability_table` and `build_co2_sensor_comparison_chart` exclude `*` pseudo-ASVs (`table.height == 2` on `"two_asv_diamond"`, zero `*` series in CO₂ chart datasets).
  - `compute_kpis(..., max_error_bar=ErrorBar.TWO_ASV_EXTRAPOLATED)` reports finite included CDRR metrics on `"two_asv_diamond"`.
  - Root duplicate `./acpf_exploration.py` no longer exists, while `notebooks/acpf_exploration.py` passes `marimo check`.

#### [MODIFY] [charts.py](../src/perimeter_flux/charts.py)

- Filter `~pl.col("asv_id").str.starts_with(PSEUDO_ASV_PREFIX)` at the entry of `build_sensor_reliability_table` and `build_co2_sensor_comparison_chart`.
- Update `build_polygon_flux_map`:
  - Classify `role` into `"Hull"` (`#111111`, `"circle"`), `"Pseudo-ASV"` (`#9467bd`, `"triangle-up"`, dashed wind arrow), and `"Interior"` (`#e377c2`, `"diamond"`).
  - Handle `NaN`-flux diamond edges (misaligned wind) with neutral dashed gray rules (`#888888`) and omitted flux text so the rejected diamond + wind vector remain inspectable.
- Extend `compute_kpis` with `max_error_bar: ErrorBar = ErrorBar.STABLE` (adding `n_included`, `mean_included_lateral_cdrr`, `mean_included_net_cdrr`, and computing `mean_net_error_tco2_hr` from the `<= max_error_bar` subset while preserving existing `n_stable` / `mean_stable_*` keys).

#### [MODIFY] [acpf_exploration.py](../notebooks/acpf_exploration.py)

- Add controls for `max_error_bar` (`ErrorBar` filter for `summarize_window` and KPI banner, defaulting to `two_asv_extrapolated`), `diamond_offset_ratio` $(\xi _ {\text{diam}} \in [0.10, 0.50])$, and `max_extrapolated_wind_angle_deg` $(\beta _ {w,\max} \in [15^\circ, 90^\circ])$.

#### [DELETE] `acpf_exploration.py`

- Delete the duplicate root-level notebook file so [notebooks/acpf_exploration.py](../notebooks/acpf_exploration.py) is the single source of truth per [GEMINI.md](../GEMINI.md).

---

### Phase 6: Documentation Updates (`doc/`)

#### [MODIFY] [acpf_math.md](acpf_math.md)

- **Section 2 (Glossary & Constants)**: Update $N _ {\text{tot}}$ (real valid ASVs) vs. $N _ {\text{hull}}$ (hull boundary vertices, `4` under diamond extrapolation); add collision-free symbols $\xi _ {\text{diam}}$ (`diamond_offset_ratio`, default 0.5), $\beta _ {w,\max}$ (`max_extrapolated_wind_angle_deg`, default 45.0°), $d _ {12}$ (anchor chord length), and $\beta _ w$ (acute wind-to-chord misalignment angle).
- **Section 3.3**: Add inverse tangent-plane mapping (`local_en_to_latlon`).
- **Section 5.2 & new Section 5.6**: Specify all 5 degeneracy triggers, anchor-pair selection, $A _ {\text{diam}} < A _ {\min}$ (`ErrorBar.INSUFFICIENT_ASVS`) rule, CCW diamond vertices & `*` naming convention, midpoint $(c^\ast, \mathbf{w}^\ast)$ interpolation, wind-to-chord alignment cutoff, closed-form flux & areal density $\psi _ {\text{lat}}$ invariant to $\xi _ {\text{diam}}$, `PER_ASV == UNIFORM_MEAN` identity for $N _ {\text{tot}} = 2$, $\cos^2\beta _ w$ misalignment attenuation, and rationale for discarded alternatives.
- **Section 6.3 & Section 7.1**: Update `two_asv_extrapolated` and `insufficient_asvs` table entries and mark 2-ASV diamond extrapolation + alignment cutoff implemented in Section 7.1 item 5.
- **GitHub math brace-unit budget**: Keep total `sum(1 + count("{"))` across the file strictly below `2,000` by adhering to the [GEMINI.md](../GEMINI.md) portable LaTeX and plain-text unit rules.

#### [MODIFY] [measurement.md](measurement.md)

- Update Section 3.2 (Rank 6) and Section 3.3 (Factor 6: Number of Deployed ASVs) to document the operational 2-ASV diamond extrapolation estimator (`ErrorBar.TWO_ASV_EXTRAPOLATED`, $\xi _ {\text{diam}} = 0.5$), its upwind-downwind positioning requirement (requiring $\beta _ w \le 45^\circ$ due to $\cos^2\beta _ w$ sensitivity), and its geometric area scaling (area $0.5 d _ {12}^2$ vs. $\frac{\pi}{4} d _ {12}^2$ circular footprint).

#### [MODIFY] [acpf_implementation_plan.md](acpf_implementation_plan.md)

- Add a brief Milestone 2 status note on items 2 & 10 in Section 1 cross-referencing Section 5.6 of [acpf_math.md](acpf_math.md) so the historical Milestone 1 deferral note is clearly superseded.

---

## Verification Plan

### Automated Tests & Quality Gates

Run all project quality checks after each TDD phase and at completion:

```bash
uv run pytest -v
uv run ruff check .
uv run ty check
uv run rumdl check doc/ README.md GEMINI.md
uv run marimo check notebooks
```

Additionally verify the GitHub `<math-renderer>` 2,000-brace budget across `doc/`:

```bash
uv run python -c '
import pathlib, re
for p in sorted(pathlib.Path("doc").glob("*.md")):
    blocks = re.findall(r"\$\$[\s\S]*?\$\$|\$[^\$\n]+\$", p.read_text())
    units = sum(1 + b.count("{") for b in blocks)
    peak = max((1 + b.count("{") for b in blocks), default=0)
    print(f"{p}: {units}/2000 brace units (max block {peak}/1000)")
    assert units <= 2000 and peak <= 1000
'
```

### Manual Verification

1. Launch `uv run marimo edit notebooks/acpf_exploration.py` (or `marimo run`).
2. Select scenario **`two_asv_diamond`**:
   - Confirm Panel 1 plots finite purple `two_asv_extrapolated` markers matching the green analytical ground-truth line (`0.00 tCO₂/hr` residual).
   - Confirm Panel 2 displays the 4-edge CCW square/diamond starting at `Oshen1`, with `*Oshen1-Oshen2` and `*Oshen2-Oshen1` rendered as distinct `"Pseudo-ASV"` markers, outward normals pointing away from the midpoint, and inflow/outflow colors balanced.
   - Drag the `diamond_offset_ratio` $(\xi _ {\text{diam}})$ slider between `0.10` and `0.50` and verify the diamond aspect ratio and total $\Phi _ {\text{lat}}$ scale linearly while areal flux density $\psi _ {\text{lat}}$ stays invariant.
   - Confirm Panel 4 (Dual-Sensor CO₂ Comparison & Reliability Table) lists only real ASVs (`Oshen1`, `Oshen2`) with zero `*` pseudo-ASV entries.
