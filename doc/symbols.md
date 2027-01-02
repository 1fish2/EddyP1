# ACPF Unified Mathematical Symbol & Constant Glossary

This document is the canonical, collision-free glossary of mathematical symbols, physical constants, and configuration parameters shared across [acpf_math.md](acpf_math.md), [measurement.md](measurement.md), and [science_background.md](science_background.md).

- **Code Identifiers**: Identifiers matching existing Python symbols in `src/perimeter_flux/` are shown verbatim (for example, `hull_area_m2` or `WGS84_SEMI_MAJOR_M`). Identifiers for field-experiment or deferred symbols not yet implemented in Python follow the same naming conventions (marked with `*(proposed)*` or `*(deferred)*`) to support code comments and future searches.
- **Sorting Convention**: Entries within each section are alphabetized by their base Latin letter (`A`–`Z`, case-insensitive), followed by Greek letters in English alphabetical order (`alpha`, `beta`, `gamma`, `delta`, `epsilon`, `zeta`, `eta`, `theta`, `kappa`, `lambda`, `nu`, `xi`, `tau`, `phi`, `psi`, `omega`).

---

## 0. General Mathematical Notation & Conventions

To help readers from diverse scientific and engineering backgrounds read [acpf_math.md](acpf_math.md) and [measurement.md](measurement.md) without ambiguity, the conventions below summarize how symbols, accents, and delimiters are used—and explicitly list common external mathematical meanings that do **not** apply here.

### Letter Styles & Greek Symbols

- **Bold vs. italic**: Italic lowercase letters (such as $c$, $s$, $t$) denote scalars; boldface lowercase letters (such as $\mathbf{w}$, $\mathbf{p}$, $\mathbf{x}$) denote 2D or 3D vectors; boldface uppercase letters (such as $\mathbf{P}$, $\mathbf{R} _ {\text{enu}}$) denote matrices.
- **Calligraphic $\mathcal{K}$ (`\mathcal{K}`)**: Calligraphic uppercase letters denote **index sets or collections** rather than scalar counts or physical properties. Here $\mathcal{K} _ {\text{valid}}$ and $\mathcal{K} _ {\text{net}}$ are sets of period indices within a rolling window (distinct from the integer window-period count $K _ {\text{win}}$ and horizontal eddy diffusivity $K _ h$).
- **Lowercase Greek kappa** $(\kappa)$: In this project, $\kappa _ {\text{CO} _ 2}$ is the **surface mass concentration factor** of CO₂ per 1 ppm dry-air mole fraction (kg m⁻³ ppm⁻¹), and $\kappa _ {\text{vk}}$ is the dimensionless **Von Kármán constant** (≈ 0.40) in logarithmic surface-layer wind profiles. *Inapplicable external uses (not used here)*: geometric curvature, thermal diffusivity, optical absorption coefficient, dielectric constant, or matrix condition number.

### Accents & Over-Symbols

- **Hat over a symbol** $\hat{x}$ carries two standard meanings depending on whether the base symbol is boldface or italic:
  1. **Unit vector** (magnitude 1, direction only) on boldface vectors: e.g., $\hat{\mathbf{n}} _ e$ (outward unit normal to edge $e$) and $\hat{\mathbf{t}} _ {12}$ (unit chord vector between two ASVs).
  2. **Fitted interpolant or statistical estimate** on scalar functions/parameters: e.g., $\hat{q}(t)$ (Stage 1 continuous spline interpolant of raw channel $q$) and $\hat{b} _ i(t)$ (post-collection estimated calibration bias).
  *Inapplicable external uses*: Fourier transforms or quantum-mechanical operators.
- **Overbar** $\bar{x}$: Arithmetic, spatial, or time-weighted average (e.g., $\bar{\mathbf{w}} _ k$, $\bar{c} _ e$, $\bar{c} _ {\text{box},k}$).
- **Tilde** $\tilde{x}$ and **Asterisk** $^\ast$: $\tilde{\mathbf{P}}$ denotes the mean-centered coordinate matrix; $c^\ast,\thinspace \mathbf{w}^\ast$ denote pseudo-ASV midpoint values, while $u _ \ast$ and $w _ \ast$ denote boundary-layer friction and Deardorff convective velocity scales.

### Single-Bar $\lvert \cdot \rvert$ vs. Double-Bar $\lVert \cdot \rVert$ Notation

| Notation | Meaning Used in ACPF | Examples in ACPF | Standard Uses **Not** Applicable in ACPF (Listed to Avoid Confusion) |
| :--- | :--- | :--- | :--- |
| $\lvert x \rvert$ (single bars) | **Absolute value** (scalar magnitude) | $\lvert c _ {i,1} - c _ {i,2} \rvert$ (sensor diff $\delta c _ i$), $\lvert \Delta \theta _ {w,k} \rvert$ | **Complex modulus** (for complex $a + bi$, $\lvert a + bi \rvert$; ACPF uses strictly real time-domain quantities) and **matrix determinant** (written $\lvert \mathbf{A} \rvert$; ACPF uses explicit $\mathrm{rank}(\cdot)$ or matrix formulas). |
| $\lvert \mathcal{S} \rvert$ (single bars on a set) | **Set cardinality** (number of elements in a finite set) | $\lvert \mathcal{K} _ {\text{valid}} \rvert$, $\lvert \mathcal{K} _ {\text{net}} \rvert$ in rolling-window means | Infinite-set measure or Lebesgue size (all ACPF sets are finite discrete index sets). |
| $\lVert \mathbf{v} \rVert _ 2$ (double bars) | **Euclidean $(L^2)$ vector norm** $\sqrt{\sum _ j v _ j^2}$ in 2D or 3D | $\lVert \bar{\mathbf{w}} _ k \rVert _ 2$ (wind speed), $\lVert \mathbf{p} _ {i _ 2} - \mathbf{p} _ {i _ 1} \rVert _ 2$ (chord length $d _ {12}$) | **Function norm** (e.g., $\lVert f \rVert _ {L^2}$ on infinite-dimensional function spaces) and **operator / matrix norm** (written $\lVert \mathbf{A} \rVert _ 2 = \sup _ {\lVert \mathbf{x} \rVert _ 2 = 1} \lVert \mathbf{A}\mathbf{x} \rVert _ 2$; ACPF does not take operator norms of rotation matrices). |

---

## 1. Time, Indexing, and Counts

| Symbol | Code Identifier | Units | Definition |
| :--- | :--- | :--- | :--- |
| $e$ | `edge_idx` | — | Index of a CCW perimeter edge from vertex $e$ to $(e + 1) \bmod N _ {\text{hull}}$, where vertex 0 has the alphabetically smallest real `asv_id` on the hull. |
| $i$ | `asv_idx` | — | Index of a valid ASV in period $k$, $i \in \lbrace 0, \dots, N _ {\text{tot}} - 1 \rbrace$. |
| $\mathcal{K} _ {\text{valid}},\thinspace \mathcal{K} _ {\text{net}}$ | `valid_lat`, `valid_net` | set | Subsets of period indices in $(t _ k - \tau _ {\text{win}},\thinspace t _ k]$ meeting the `ErrorBar` filter with finite $\Phi _ {\text{lat}}$ (count `n_periods_valid`) and additionally finite `net_cdrr_tco2_hr` (both $\Phi _ {\text{net}}$ and $\mathcal{K} _ {\text{net}} \subseteq \mathcal{K} _ {\text{valid}}$). |
| $K _ {\text{win}}$ | `window_periods` | count | Nominal integer number of $\Delta t$ aggregation steps in the rolling window. |
| $N _ {\text{hull}}$ | `n_asvs_hull` | count | Number of vertices forming the outer CCW perimeter polygon (where $N _ {\text{hull}} \le N _ {\text{tot}}$ on regular hulls, and `n_asvs_hull = 4` with 2 real + 2 `*` pseudo-ASVs under diamond extrapolation). |
| $N _ {\text{quad}}$ | `DEFAULT_STREAMTUBE_QUAD_ORDER` | count | Gauss-Legendre quadrature order per downwind streamtube sub-edge segment (default 4). |
| $N _ {\text{tot}}$ | `n_asvs_total` | count | Number of real valid ASVs with usable position, wind, and CO₂ in period $k$. |
| $t$ | `t` | s | Continuous UTC time (epoch seconds as `float64`). |
| $t _ k$ | `period_start` | s | Start timestamp of discrete period $k$; period $k$ covers $[t _ k,\thinspace t _ k + \Delta t)$. |
| $t _ {\text{mid},k}$ | `t_mid_sec` | s | Midpoint UTC time $t _ k + 0.5\Delta t$ of discrete period $k$. |
| $t _ {\text{up}}$ | `t_up` | s | Back-projected upwind hull entry timestamp $t _ {\text{mid},k} - \tau _ q$ for quadrature ray $q$. |
| $\Delta t$ | `time_interval` | s | Duration of one aggregation step (named constant `DEFAULT_TIME_INTERVAL = timedelta(hours=1)`, i.e., 3600 s). |
| $\Delta t _ {\text{gap,max}}$ | `max_interp_gap` | s | Maximum silence gap between consecutive raw observations of an ASV that may be bridged by interpolation (default $3\thinspace \Delta t$). |
| $\Delta t _ {\text{met,max}}$ | `met_max_interp_gap` | s | Maximum silence gap between consecutive meteorological observations that may be bridged by interpolation (default 12 hr, supporting 4×/day series). |
| $\tau _ {\text{adv}}$ | `advection_timescale_s` *(proposed)* | s (or hr) | Air-mass advective transit time across the eddy $(D _ {\text{eddy}} / s _ {\text{poly}})$. |
| $\tau _ {\text{backfill}}$ | `startup_backfill_window` | s | Optional early-mission window $[t _ 0,\thinspace t _ 0 + \tau _ {\text{backfill}})$ averaged for diagnostic startup backfill (`None` by default for strict warm-up). |
| $\tau _ {\text{camp}}$ | `campaign_duration_d` *(proposed)* | d | Total field measurement campaign duration on the eddy. |
| $\tau _ {\text{decay}}$ | `decay_tau_days` | d (math: s) | Exponential biological ocean CO₂ uptake decay timescale in the carousel bias-drift benchmark (default 10 d). |
| $\tau _ {\text{eq}}$ | `equilibration_timescale_d` *(proposed)* | d | Carbonate-buffered ocean mixed-layer air-sea CO₂ equilibration e-folding timescale. |
| $\bar{\tau} _ {\text{flux}}$ | `mean_transit_hours` | hr (math: s) | Flux-weighted mean Lagrangian parcel wind-travel time across downwind streamtubes for period $k$. |
| $\tau _ {\text{hold}}$ | `hold_hours` | hr (math: s) | Per-orientation dwell duration during stepped 120° carousel holds (default 72 hr). |
| $\tau _ {\max}$ | `max_transit_time` | s | Maximum allowed parcel back-trajectory transit duration before stagnation cutoff (`DEFAULT_MAX_TRANSIT_TIME`, default 36 hr). |
| $\tau _ q$ | `tau_sec` | s | Lagrangian parcel wind-travel-time (synonymous with wind transit time; WTT = Wind-Travel-Time estimator) from upwind entry $\mathbf{x} _ {\text{up}}$ to downwind exit $\mathbf{p} _ {\text{exit}}$ (aggregated hourly as `mean_transit_hours` and `max_transit_hours`). |
| $\tau _ {\text{trans}}$ | `transit_hours` | hr (math: s) | Rotation transit duration between consecutive stepped 120° carousel holds (default 24 hr). |
| $\tau _ {\text{win}}$ | `window_duration` | s (or hr / d) | Trailing multi-period rolling-window duration $(\tau _ {\text{win}} = K _ {\text{win}}\thinspace \Delta t > 0)$, covering $(t _ k - \tau _ {\text{win}},\thinspace t _ k]$. |

---

## 2. Geodesy & Polygon Geometry

| Symbol | Code Identifier | Units | Value / Definition |
| :--- | :--- | :--- | :--- |
| $A _ {\text{diam}}$ | `hull_area_m2` | m² | Enclosed 2D area $\xi _ {\text{diam}} d _ {12}^2$ of the extrapolated 4-vertex diamond ([acpf_math.md](acpf_math.md) Section 5.6). |
| $A _ {\text{hull}}$ | `hull_area_m2` | m² | Enclosed 2D polygon area (`hull.volume` in 2D `ConvexHull`). |
| $A _ {\text{tri}}$ | `tri_area_m2` | m² | Area of the inscribed equilateral 3-ASV triangle $(3\sqrt{3}/4) R _ {\text{ring}}^2$ in the carousel benchmark. |
| $a _ {\text{wgs}}$ | `WGS84_SEMI_MAJOR_M` | m | 6,378,137.0 m (exact WGS 84 equatorial semi-major radius). |
| $b _ {\text{wgs}}$ | `_WGS84_SEMI_MINOR_M` | m | $a _ {\text{wgs}}(1 - f _ {\text{wgs}})$ (≈ 6,356,752.314245 m, WGS 84 polar semi-minor radius). |
| $d _ {12},\thinspace \hat{\mathbf{t}} _ {12}$ | `d12`, `(tx, ty)` | m, 1 | Euclidean chord length $\lVert \mathbf{p} _ {i _ 2} - \mathbf{p} _ {i _ 1} \rVert _ 2$ and unit chord vector between the two furthest real ASVs in diamond extrapolation ([acpf_math.md](acpf_math.md) Section 5.6). |
| $D _ {\text{eddy}},\thinspace R _ {\text{eddy}}$ | `eddy_diameter_m`, `eddy_radius_m` *(proposed)* | m (or km) | Diameter and radius of the target downwelling ocean eddy $(D _ {\text{eddy}} = 2 R _ {\text{eddy}})$. |
| $e _ {\text{wgs}}^2$ | `WGS84_E2` | 1 | $2 f _ {\text{wgs}} - f _ {\text{wgs}}^2$ (≈ 0.00669437999014132, first eccentricity squared). |
| $e _ {\text{wgs}}^{\prime 2}$ | `_WGS84_EP2` | 1 | $e _ {\text{wgs}}^2 / (1 - e _ {\text{wgs}}^2)$ (≈ 0.00673949674227643, second eccentricity squared). |
| $f _ {\text{wgs}}$ | `WGS84_FLATTENING` | 1 | 1 / 298.257223563 (exact WGS 84 flattening). |
| $h _ {\text{ellip}}$ | `ellipsoid_height_m` *(proposed)* | m | Ellipsoidal height along the outward surface normal (0 for sea-surface ASVs). |
| $L _ e$ | `edge_length_m` | m | Length of CCW hull edge $e$ ([acpf_math.md](acpf_math.md) Section 5.3). |
| $L _ {\text{mix}}$ | `mixing_fetch_m` *(proposed)* | m (or km) | Downwind horizontal fetch required for convective turbulence to mix a surface flux anomaly across $H _ {\text{MBL}}$. |
| $L _ {\text{perim}}$ | `hull_perimeter_m` | m | Total perimeter length $\sum _ e L _ e$ (`hull.area` in 2D `ConvexHull`). |
| $\hat{\mathbf{n}} _ e = (n _ {e,x}, n _ {e,y})^\top$ | `(normal_x, normal_y)` | 1 | Outward-pointing unit normal to CCW edge $e$ ([acpf_math.md](acpf_math.md) Section 5.3). |
| $\mathbf{p} _ {\text{exit}}$ | `p_exit` | m | Downwind convex-hull boundary quadrature point $(1 - s _ q)\mathbf{v} _ {e,0} + s _ q \mathbf{v} _ {e,1}$ in Period $k$'s local ENU frame ([acpf_math.md](acpf_math.md) Section 6.1). |
| $\mathbf{p} _ i = (x _ i, y _ i)^\top$ | `xy_m` | m | 2D local metric coordinates of ASV $i$ (where $x$ = East, $y$ = North). |
| $\mathbf{P}$ | `xy_m` | m | $N _ {\text{tot}} \times 2$ matrix whose rows are the local EN coordinate vectors $\mathbf{p} _ i^\top$ for all valid ASVs in period $k$. |
| $\bar{\mathbf{p}}$ | `np.mean(xy_m, axis=0)` | m | 2D arithmetic centroid of the projected local EN coordinates. |
| $\tilde{\mathbf{P}}$ | `centered` | m | Mean-centered coordinate matrix $\mathbf{P} - \mathbf{1}\bar{\mathbf{p}}^\top$ used for the collinearity rank test. |
| $Q _ {\text{iso}}$ | `hull_compactness` | 1 | Isoperimetric quotient (Polsby-Popper score, [acpf_math.md](acpf_math.md) Section 5.2). |
| $\mathbf{R} _ {\text{enu}}(\phi _ 0, \lambda _ 0)$ | `enu_rotation_matrix` | 1 | 3×3 orthonormal rotation matrix from ECEF displacements to local East-North-Up (ENU) ([acpf_math.md](acpf_math.md) Section 3.3). |
| $R _ {\text{patch}}$ | `patch_radius_m` *(proposed)* | m (or km) | Effective radius of the fertilized low $p\text{CO} _ 2$ surface ocean patch. |
| $R _ {\text{ring}}$ | `ring_radius_m` | m (or km) | Radial standoff distance of the ASV perimeter array from the eddy center. |
| $r _ {\text{xy}}$ | `p` | m | Equatorial cylindrical radius $(X^2 + Y^2)^{1/2}$ ([acpf_math.md](acpf_math.md) Section 3.2). |
| $s _ q$ | `s_nodes` | 1 | Normalized coordinate $s _ q \in (0, 1)$ of Gauss-Legendre streamtube quadrature node $q$ along downwind edge $e$ ([acpf_math.md](acpf_math.md) Section 6.1). |
| $W _ {\text{plume}}$ | `plume_width_m` *(proposed)* | m (or km) | Cross-wind horizontal width of the downwind atmospheric CO₂ depletion plume at the perimeter. |
| $\mathbf{x} _ {\text{up}}$ | `x_exit` | m | Historical upwind hull boundary intersection point of back-trajectory $q$ in Period $k$'s shared local ENU frame. |
| $\mathbf{X} _ i = (X _ i, Y _ i, Z _ i)^\top$ | `raw_xyz` | m | 3D Earth-Centered Earth-Fixed (ECEF) position of ASV $i$ on the WGS 84 sea-level surface $(h _ {\text{ellip}} = 0)$. |
| $\mathbf{X} _ {\text{sea},i,k}$ | `ecef_sea` | m | Period-averaged ASV ECEF position re-projected onto the sea-level WGS 84 ellipsoid $(h _ {\text{ellip}} = 0)$. |
| $\alpha _ {\text{rot}}$ | `alpha_deg` | deg (math: rad) | Time-varying CCW rigid-body rotation angle of the 3-ASV carousel triangle. |
| $\zeta _ {\text{bow}}$ | `theta` | rad | Bowring parametric reduced-latitude starter angle ([acpf_math.md](acpf_math.md) Section 3.2). |
| $\vartheta _ i$ | `theta_rad` | deg (math: rad) | Instantaneous CCW ring azimuth $i \cdot 120^\circ + \alpha _ {\text{rot}}(t)$ of carousel ASV $i$. |
| $\Delta \vartheta _ {\max}$ | `max_azimuthal_gap_deg` *(proposed)* | deg (or rad) | Maximum azimuthal angular gap between adjacent hull ASVs as viewed from the eddy centroid. |
| $\lambda$ | `longitude` | rad (inputs in deg) | Geodetic longitude (East positive). |
| $\lambda _ 0$ | `origin_lon` | rad | Reference longitude of the local ENU tangent plane origin, computed from the 3D ECEF centroid $\bar{\mathbf{X}}$. |
| $\nu(\phi)$ | `nu` | m | Prime vertical radius of curvature ([acpf_math.md](acpf_math.md) Section 3.1). |
| $\phi$ | `latitude` | rad (inputs in deg) | Geodetic latitude (North positive). |
| $\phi _ 0$ | `origin_lat` | rad | Reference latitude of the local ENU tangent plane origin, computed from the 3D ECEF centroid $\bar{\mathbf{X}}$. |
| $\omega _ {\text{quad},q}$ | `w_nodes` | 1 | Sub-edge normalized Gauss-Legendre quadrature weight for node $q$ (with $\sum _ q \omega _ {\text{quad},q} = 1$, [acpf_math.md](acpf_math.md) Section 6.1). |

---

## 3. Wind, Motion, and CO₂ Measurements

| Symbol | Code Identifier | Units | Definition |
| :--- | :--- | :--- | :--- |
| $b _ i(t)$ | `co2_bias_ppm` *(proposed)* | ppm | Time-varying systematic calibration bias of reconciled CO₂ on ASV $i$ relative to the fleet reference. |
| $b _ {0,i},\thinspace \bar{b} _ 0$ | `static_bias_ppm`, `mean_b0` | ppm | Static CO₂ calibration offset on ASV $i$ and its fleet arithmetic mean in the carousel benchmark. |
| $\dot{b} _ i,\thinspace \bar{\dot{b}},\thinspace \bar{\dot{b}} _ s$ | `linear_drift_ppm_day`, `mean_drift_ppm_day` | ppm d⁻¹ (and ppm s⁻¹) | Linear temporal CO₂ calibration drift rate on ASV $i$, fleet mean in ppm d⁻¹, and fleet mean in ppm s⁻¹ $(\bar{\dot{b}} / 86400)$. |
| $c _ {\text{down}}$ | `c_down` | ppm | Linearly interpolated dry-air CO₂ mole fraction at downwind quadrature point $\mathbf{p} _ {\text{exit}}$ at $t _ {\text{mid},k}$. |
| $c _ i$ | `co2_ppm` | ppm | Reconciled dry-air CO₂ mole fraction for ASV $i$. |
| $c _ {i,1},\thinspace c _ {i,2}$ | `co2_1`, `co2_2` | ppm | Period-averaged dry-air CO₂ mole fractions (μmol mol⁻¹) from sensor 1 and optional sensor 2 on ASV $i$ (`NaN` when absent). |
| $\bar{c} _ {\text{box},k}$ | `box_mean_co2_ppm` | ppm | Spatial mean CO₂ mole fraction across all valid ASVs in period $k$. |
| $\bar{c} _ e$ | `edge_co2_ppm` | ppm | Mean dry-air CO₂ mole fraction along hull edge $e$. |
| $c _ {\text{ref}}$ | `co2_ref_ppm` | ppm | Reference hull-mean background CO₂ mole fraction subtracted before edge flux multiplication. |
| $c _ {\text{up}}$ | `upwind_co2_ppm` | ppm | Interpolated upwind hull boundary CO₂ mole fraction at $(\mathbf{x} _ {\text{up}}, t _ {\text{up}})$ (or early-window mean during startup backfill). |
| $\Delta c _ {\text{sig}}$ | `co2_drawdown_signal_ppm` *(proposed)* | ppm | True bulk-MBL cross-eddy dry-air CO₂ drawdown signal $(c _ {\text{upwind}} - c _ {\text{downwind}} > 0\text{ for ocean uptake})$. |
| $\delta c _ i$ | `co2_sensor_diff_ppm` | ppm | Absolute dual-sensor discrepancy $\lvert c _ {i,1} - c _ {i,2} \rvert$ when both sensors are finite (`NaN` and unflagged for single-sensor ASVs). |
| $D _ w$ | `wind_divergence_m2_s` | m² s⁻¹ | Raw discrete horizontal wind divergence around the hull using local per-ASV edge winds $\mathbf{w} _ {e,\text{local}}$. |
| $\mathbf{g} _ c,\thinspace g _ {c,0}$ | `(gx, gy)`, `_CAROUSEL_G_C0_PPM_M` | ppm m⁻¹ | Instantaneous plane-linear spatial CO₂ gradient vector and initial reference magnitude in the carousel benchmark. |
| $r _ {\text{const},i,k}$ | `wind_constancy` | 1 | Intra-period wind vector constancy ([acpf_math.md](acpf_math.md) Section 4.3; 1 = steady direction, 0 = complete turning cancellation). |
| $s _ {\text{asv},i,k}$ | `asv_drift_speed_m_s` | m s⁻¹ | Frame-invariant scalar horizontal ground/drift speed of ASV $i$ between adjacent periods $k - 1$ and $k$ (with per-period maximum `max_asv_drift_speed_m_s`). |
| $s _ i(t),\thinspace \bar{s} _ {i,k}$ | `s_w`, `s_bar` | m s⁻¹ | Instantaneous scalar wind speed ([acpf_math.md](acpf_math.md) Section 4.3) and its time-weighted period average on ASV $i$. |
| $s _ {\text{poly},k}$ | `mean_wind_speed_m_s` | m s⁻¹ | Magnitude of the polygon-mean wind vector $\lVert \bar{\mathbf{w}} _ k \rVert _ 2$ in period $k$. |
| $\mathbf{w} _ {\text{asv},e}$ | `edge_asv_drift_wind` *(deferred)* | m s⁻¹ | Theoretical horizontal drift velocity vector of hull edge $e$ in a shared ENU frame for moving-boundary Reynolds subtraction ([acpf_math.md](acpf_math.md) Section 7.2). |
| $\mathbf{w} _ e$ | `(edge_wind_u, edge_wind_v)` | m s⁻¹ | Effective horizontal wind vector used on hull edge $e$ (selected by `WindMode`). |
| $\mathbf{w} _ {e,\text{local}}$ | `(w_loc_u, w_loc_v)` | m s⁻¹ | Local midpoint wind vector $\frac{1}{2}(\mathbf{w} _ {e _ 0} + \mathbf{w} _ {e _ 1})$ on hull edge $e$. |
| $\mathbf{w} _ {\text{ext},k}$ | `(u_wind_ext, v_wind_ext)` | m s⁻¹ | Optional external (e.g., satellite/reanalysis) uniform horizontal wind vector for period $k$. |
| $\mathbf{w} _ i = (u _ i, v _ i)^\top$ | `(u_wind, v_wind)` | m s⁻¹ | Period-averaged true horizontal Earth-frame wind velocity vector (flow *toward* direction: $u$ Eastward, $v$ Northward) at ASV $i$. |
| $\mathbf{w} _ {\text{traj},m}$ | `w_traj[m]` | m s⁻¹ | Historical back-trajectory wind vector at period $m$ (`mean_wind_u/v` from perimeter ASVs, or external wind under `WindMode.EXTERNAL`). |
| $\bar{\mathbf{w}} _ k = (\bar{u} _ k, \bar{v} _ k)^\top$ | `(mean_wind_u, mean_wind_v)` | m s⁻¹ | Spatial vector mean wind across all valid ASVs in period $k$. |
| $\beta _ w$ | `beta_deg` | deg (math: rad) | Acute misalignment angle in `[0°, 90°]` between the active transport wind vector and the extrapolated diamond chord axis ([acpf_math.md](acpf_math.md) Section 5.6). |
| $\theta _ {w,k},\thinspace \Delta \theta _ {w,k}$ | `theta_curr`, `wind_dir_delta_deg` | rad (table: deg) | Wind flow heading angle $\mathrm{atan2}(\bar{v} _ k, \bar{u} _ k) \in (-\pi, \pi]$ (CCW from East) and wrap-safe inter-period shift ([acpf_math.md](acpf_math.md) Section 6.5). |

---

## 4. Atmospheric Thermodynamics & Flux Outputs

| Symbol | Code Identifier | Units | Value / Definition |
| :--- | :--- | :--- | :--- |
| $C _ {\text{col}}$ | `c_col` | (tCO₂ hr⁻¹)/(ppm m² s⁻¹) | Combined atmospheric column CO₂ mass scaling factor $\gamma _ {\text{unit}}\thinspace \kappa _ {\text{CO} _ 2}\thinspace H _ {\text{eff}}$. |
| $g _ 0$ | `STANDARD_GRAVITY` | m s⁻² | 9.80665 (exact standard gravity). |
| $H _ {\text{eff}}$ | `effective_mblh_m` | m | Density-weighted effective MBL column height ([acpf_math.md](acpf_math.md) Section 5.5). |
| $H _ {\text{MBL}}$ | `mblh_m` | m | Marine Boundary Layer Height for period $k$ (required positive input). |
| $H _ {\text{scale}}$ | `scale_height_m` | m | Hydrostatic isothermal dry-air scale height $R _ d T _ {\text{air}} / g _ 0$. |
| $M _ {\text{air}}$ | `MOLAR_MASS_DRY_AIR_KG` | kg mol⁻¹ | 0.0289644 (U.S. Standard Atmosphere 1976 dry air). |
| $M _ {\text{box,1ppm}}$ | `box_co2_mass_per_ppm_tco2` *(proposed)* | tCO₂ ppm⁻¹ | Total CO₂ mass corresponding to a 1 ppm shift inside the enclosed MBL box $(10^{-3} \kappa _ {\text{CO} _ 2} A _ {\text{hull}} H _ {\text{eff}})$. |
| $M _ {\text{CO} _ 2}$ | `MOLAR_MASS_CO2_KG` | kg mol⁻¹ | 0.0440095 (IUPAC/NIST molar mass of CO₂). |
| $M _ {\text{col},k},\thinspace \overline{M} _ {\text{col}}(q)$ | `col_mass[k]`, `col_mean_kg_m2_ppm` | kg m⁻² ppm⁻¹ | Atmospheric column CO₂ mass scaling $\kappa _ {\text{CO} _ 2,k} H _ {\text{eff},k}$ per 1 ppm in period $k$, and its trapezoidal average over $[t _ {\text{up}}(q), t _ {\text{mid},k}]$. |
| $P _ {\text{atm}}$ | `p_atm_pa` | Pa | Surface barometric pressure (optional; default 101,325.0 Pa). |
| $P _ {\text{cell}},\thinspace T _ {\text{cell}}$ | `cell_pressure_pa`, `cell_temperature_k` *(proposed)* | Pa, K | Internal optical-bench gas pressure and temperature inside an NDIR CO₂ analyzer. |
| $R _ d$ | `DRY_AIR_GAS_CONSTANT` | J kg⁻¹ K⁻¹ | $R _ {\text{gas}} / M _ {\text{air}} \approx 287.05796$. |
| $R _ {\text{gas}}$ | `UNIVERSAL_GAS_CONSTANT` | J mol⁻¹ K⁻¹ | 8.314462618 (CODATA 2018/2022 exact SI value). |
| $S _ {\text{lat}}$ | `lateral_flux_sensitivity_tco2_hr_ppm` *(proposed)* | tCO₂ hr⁻¹ ppm⁻¹ | Lateral perimeter flux sensitivity per 1 ppm cross-eddy drawdown $(\gamma _ {\text{unit}} \kappa _ {\text{CO} _ 2} H _ {\text{eff}} s _ {\text{poly}} D _ {\text{eddy}})$. |
| $T _ {\text{air}}$ | `t_air_k` | K | Near-surface air temperature (optional; default 293.15 K = 20 °C). |
| $V _ {\text{eff},k}$ | `effective_volume_m3` *(proposed)* | m³ | Density-weighted effective MBL control volume $A _ {\text{hull},k} H _ {\text{eff},k}$ ([acpf_math.md](acpf_math.md) Section 6.2). |
| $x _ {\text{H} _ 2\text{O}}$ | `h2o_mole_fraction` *(proposed)* | mol mol⁻¹ | Atmospheric water-vapor mole fraction $(\approx e _ v / P _ {\text{atm}})$. |
| $\gamma _ {\text{unit}}$ | `KG_PER_S_TO_T_PER_HR` | (tCO₂ hr⁻¹)/(kg s⁻¹) | 3600 / 1000 = 3.6 (exact). |
| $\Delta _ {\text{lag,decay}},\thinspace \Delta _ {\text{lag,drift}}$ | `expected_lag`, `delta_lag_drift` | tCO₂ hr⁻¹ | Analytical WTT transit-lag flux errors from exponential uptake decay and common-mode linear sensor drift ([acpf_math.md](acpf_math.md) Section 6.6). |
| $\kappa _ {\text{CO} _ 2}$ | `co2_mass_per_ppm_kg_m3` | kg m⁻³ ppm⁻¹ | Surface mass concentration of CO₂ per 1 ppm dry-air mole fraction ([acpf_math.md](acpf_math.md) Section 5.5). |
| $\Phi _ 0$ | `phi_0` | tCO₂ hr⁻¹ | Initial $(t = 0)$ ocean CO₂ uptake rate in the decaying carousel benchmark. |
| $\Phi _ {\text{edge},e}$ | `edge_outward_flux_tco2_hr` | tCO₂ hr⁻¹ | Outward lateral CO₂ mass flux across edge $e$ (positive = leaving polygon). |
| $\Phi _ {\text{lat}}$ | `lateral_cdrr_tco2_hr` | tCO₂ hr⁻¹ | Net Carbon Dioxide Removal Rate estimated from horizontal (lateral) perimeter flux alone, before adding column storage (positive = net ocean uptake/removal). |
| $\Phi _ {\text{mCDR}},\thinspace \Phi _ {\text{nat}}$ | `mcdr_cdrr_tco2_hr`, `natural_cdrr_tco2_hr` *(proposed)* | tCO₂ hr⁻¹ | Anthropogenic mCDR additionality removal rate and natural baseline eddy air-sea removal rate $(\Phi _ {\text{net}} = \Phi _ {\text{mCDR}} + \Phi _ {\text{nat}})$. |
| $\Phi _ {\text{net}}$ | `net_cdrr_tco2_hr` | tCO₂ hr⁻¹ | Net surface CDRR computed via `WIND_TRAVEL_TIME` ([acpf_math.md](acpf_math.md) Section 6.1, default) or `COLUMN_STORAGE` (Section 6.2). |
| $\Phi _ {\text{ship}}$ | `ship_emission_inside_tco2_hr` | tCO₂ hr⁻¹ | True diesel ship exhaust CO₂ emitted inside the moving hull boundary in the 2D PinG benchmark. |
| $\Phi _ {\text{stor}}$ | `storage_flux_tco2_hr` | tCO₂ hr⁻¹ | Eulerian column storage contribution to surface CDRR (`COLUMN_STORAGE` mode). |
| $\Phi _ {\text{true}}$ | `phi_true` | tCO₂ hr⁻¹ | Instantaneous analytical ocean CO₂ uptake rate $\Phi _ 0 e^{-t / \tau _ {\text{decay}}}$ in the carousel benchmark. |
| $\psi _ {\text{lat}},\thinspace \psi _ {\text{net}}$ | `lateral_cdrr_tco2_km2_hr`, `net_cdrr_tco2_km2_hr` | tCO₂ km⁻² hr⁻¹ | Areal removal flux densities (removal rate per unit enclosed ocean surface area, i.e., $\Phi$ divided by $A _ {\text{hull}}$ in km²). |
| $\psi _ {\text{ocean}},\thinspace \psi _ {\text{ref}}$ | `psi_grid`, `psi_ref_tco2_km2_hr` | tCO₂ km⁻² hr⁻¹ | Spatially varying Wanninkhof ocean CO₂ uptake density and its $U = 7$ m s⁻¹ patch reference rate in the 2D PinG benchmark ([acpf_math.md](acpf_math.md) Section 6.3). |

---

## 5. Configuration & Quality-Assurance Threshold Constants (`ACPFConfig`)

| Symbol | Code Identifier | Units | Default / Definition |
| :--- | :--- | :--- | :--- |
| $d _ {\text{rdv,max}}$ | `rendezvous_max_distance_m` | m | Maximum sea-level WGS 84 ECEF chord separation for rover rendezvous detection (default 20,000 m = 20 km). |
| $H _ {\text{MBL,0}}$ | `default_mblh_m` | m | Fallback constant Marine Boundary Layer Height when `met_series` is omitted (default 700.0 m). |
| $A _ {\min}$ | `min_hull_area_m2` | m² | 10⁶ m² (1 km²) minimum enclosing hull area to reject degenerate hulls. |
| $Q _ {\text{iso,min}}$ | `min_hull_compactness` | 1 | 0.05 minimum Polsby-Popper compactness to reject nearly collinear slivers. |
| $r _ {\text{const,min}}$ | `min_wind_constancy` | 1 | 0.80 minimum intra-period wind vector constancy before flagging unstable wind. |
| $\beta _ {w,\max}$ | `max_extrapolated_wind_angle_deg` | deg | 45.0° maximum acute wind-to-chord misalignment angle in `(0°, 90°]` for diamond extrapolation (`DEFAULT_MAX_EXTRAPOLATED_WIND_ANGLE_DEG`). |
| $\delta _ {\text{CO} _ 2,\max}$ | `max_co2_sensor_diff_ppm` | ppm | 2.0 ppm dual-sensor discrepancy warning threshold. |
| $\epsilon _ w$ | `MIN_WIND_SPEED_EPS` | m s⁻¹ | 10⁻⁹ m s⁻¹ zero-wind guard for constancy and heading denominators. |
| $\eta _ {H,\max}$ | `max_mblh_rel_change` | 1 | 0.25 (25%) maximum relative inter-period MBLH change. |
| $\eta _ {w,\max}$ | `max_wind_speed_rel_change` | 1 | 0.35 (35%) maximum relative inter-period wind speed change. |
| $\Delta \theta _ {w,\max}$ | `max_wind_dir_change_deg` | deg (math: rad) | 30.0° maximum inter-period wind direction shift before flagging unstable wind. |
| $\xi _ {\text{diam}}$ | `diamond_offset_ratio` | 1 | 0.5 perpendicular midpoint-to-pseudo-ASV offset ratio in `(0, 0.5]` relative to $d _ {12}$ (`DEFAULT_DIAMOND_OFFSET_RATIO`). |
| — | `PSEUDO_ASV_PREFIX` | — | `"*"` reserved prefix identifying extrapolated pseudo-ASV names (`"*{id_1}-{id_2}"`). |
| — | `rover_asv_id` | — | Full-time rover selector (`"none"`, `"auto"`, `"last"`, or explicit `asv_id`); library default `"none"`, CLI `acpf-run` default `"auto"`. |

---

## 6. Platform Kinematics & Boundary-Layer Reference

Symbols below cover 6-DOF vessel kinematics ([science_background.md](science_background.md)) and deferred boundary-layer physics ([acpf_math.md](acpf_math.md) Section 7).

| Symbol | Code Identifier | Units | Definition |
| :--- | :--- | :--- | :--- |
| $c _ {\text{free}}$ | `co2_free_trop_ppm` *(proposed)* | ppm | Free-tropospheric CO₂ mole fraction above $H _ {\text{MBL}}$. |
| $c _ {p,d}$ | `DRY_AIR_CP_J_KG_K` *(proposed)* | J kg⁻¹ K⁻¹ | Isobaric specific heat of dry air (≈ 1004.67). |
| $e _ v$ | `water_vapor_pressure_pa` *(proposed)* | Pa | Partial pressure of atmospheric water vapor. |
| $K _ h$ | `eddy_diffusivity_m2_s` *(proposed)* | m² s⁻¹ | Horizontal turbulent eddy diffusivity ([acpf_math.md](acpf_math.md) Section 7.2). |
| $\mathrm{Pe}$ | `peclet_number` *(proposed)* | 1 | Advective Péclet number $s _ {\text{poly}} D _ {\text{eddy}} / K _ h$ ([acpf_math.md](acpf_math.md) Section 7.2). |
| $\mathbf{R} _ {\text{body}\to\text{enu}}$ | `r_body_to_enu` *(proposed)* | 1 | 3×3 attitude rotation matrix mapping tilted ASV body vectors to local Earth horizontal/vertical ENU axes. |
| $\mathbf{r} _ {\text{mast}}$ | `r_mast_m` *(proposed)* | m | Body-frame lever-arm vector from hull center of rotation to masthead anemometer. |
| $u _ \ast$ | `friction_velocity_m_s` *(proposed)* | m s⁻¹ | Surface-layer friction velocity. |
| $\mathbf{v} _ {\text{hull}} = (v _ {\text{surge}}, v _ {\text{sway}}, v _ {\text{heave}})^\top$ | `v_hull_m_s` *(proposed)* | m s⁻¹ | Instantaneous 3D translational velocity of the ASV hull center of motion (surge, sway/leeway, heave). |
| $\mathbf{w} _ {\text{app}}$ | `w_app_m_s` *(proposed)* | m s⁻¹ | Raw apparent wind velocity vector measured in the moving, tilted masthead sensor frame. |
| $w _ {\text{ent}}$ | `entrainment_velocity_m_s` *(proposed)* | m s⁻¹ | Top-of-MBL entrainment velocity across the capping inversion. |
| $w _ \ast$ | `convective_velocity_m_s` *(proposed)* | m s⁻¹ | Convective Deardorff velocity scale. |
| $z _ 0$ | `roughness_length_m` *(proposed)* | m | Sea-surface aerodynamic roughness length. |
| $z _ {\text{anem}},\thinspace z _ {\text{int}}$ | `anemometer_height_m`, `intake_height_m` *(proposed)* | m | Heights of the ASV anemometer and CO₂ gas intake above mean sea level (roughly 0.5–1.5 m on micro-ASVs). |
| $\alpha _ {\text{roll}},\thinspace \alpha _ {\text{pitch}},\thinspace \alpha _ {\text{yaw}}$ | `alpha_roll_rad`, `alpha_pitch_rad`, `alpha_yaw_rad` *(proposed)* | rad | Monohull sailboat 3D attitude Euler angles: roll/heel, pitch/trim, and yaw/heading. |
| $\beta _ {\text{ek}}$ | `ekman_turning_rad` *(proposed)* | rad (or deg) | Ekman wind directional turning angle between surface anemometer height $z _ {\text{anem}}$ and bulk MBL transport. |
| $\Gamma _ d$ | `DRY_ADIABATIC_LAPSE_K_M` *(proposed)* | K m⁻¹ | Dry-adiabatic lapse rate $g _ 0 / c _ {p,d}$ (≈ 9.76 K km⁻¹, [acpf_math.md](acpf_math.md) Section 7.2). |
| $\kappa _ {\text{vk}}$ | `VON_KARMAN_CONST` *(proposed)* | 1 | Von Kármán constant (≈ 0.40). |
| $\omega _ {\text{hull}}$ | `omega_hull_rad_s` *(proposed)* | rad s⁻¹ | Body-frame 3D angular velocity vector of the ASV hull measured by onboard AHRS/IMU. |

---

## 7. Air-Sea Carbon Exchange & Ocean Mixed-Layer Physics

Symbols below characterize ocean surface carbonate chemistry and air-sea gas exchange in [measurement.md](measurement.md).

| Symbol | Code Identifier | Units | Definition |
| :--- | :--- | :--- | :--- |
| $h _ {\text{OML}}$ | `ocean_mixed_layer_depth_m` *(proposed)* | m | Ocean surface mixed-layer depth. |
| $K _ {0,\text{sol}}$ | `co2_solubility_mol_m3_uatm` *(proposed)* | mol m⁻³ μatm⁻¹ | Solubility of CO₂ in seawater (function of sea-surface temperature and salinity). |
| $k _ {\text{gas}}$ | `gas_transfer_velocity_m_s` *(proposed)* | m s⁻¹ (or cm hr⁻¹) | Air-sea CO₂ gas transfer (piston) velocity, scaling approximately quadratically with 10 m wind speed $U _ {10}$. |
| $p\text{CO} _ {2,\text{sea}},\thinspace p\text{CO} _ {2,\text{air}}$ | `pco2_sea_uatm`, `pco2_air_uatm` *(proposed)* | μatm | Partial pressure of CO₂ in surface seawater and near-surface air; $\Delta p\text{CO} _ 2 = p\text{CO} _ {2,\text{sea}} - p\text{CO} _ {2,\text{air}}$. |
| $\mathrm{RF}$ | `revelle_factor` *(proposed)* | 1 | Ocean carbonate Revelle buffer factor $(\partial \ln p\text{CO} _ 2 / \partial \ln \text{DIC} \approx 8\text{–}14)$. |

---

## 8. DataFrame Schemas

Canonical column definitions and units for all Polars DataFrames produced or consumed by `src/perimeter_flux/`. These mirror the schema docstrings in the Python modules.

### 8.1 `ACPFResult.hourly` (`pipeline._HOURLY_SCHEMA`)

One row per discrete aggregation period covering `[t_k, t_k + Δt)`.

| Column | Polars Dtype | Units | Description |
| :--- | :--- | :--- | :--- |
| `period_start` | `Datetime("us", "UTC")` | UTC timestamp | Start timestamp of the aggregation period. |
| `lateral_cdrr_tco2_hr` | `Float64` | tCO₂ hr⁻¹ | Horizontal perimeter-flux CDRR before column storage (positive = ocean uptake). |
| `storage_flux_tco2_hr` | `Float64` | tCO₂ hr⁻¹ | Eulerian column storage flux (`COLUMN_STORAGE` mode only; `NaN` in WTT). |
| `net_cdrr_tco2_hr` | `Float64` | tCO₂ hr⁻¹ | Net surface CDRR via configured `FluxMethod` (positive = ocean uptake). |
| `lateral_cdrr_tco2_km2_hr` | `Float64` | tCO₂ km⁻² hr⁻¹ | Areal lateral CDRR per unit enclosed hull area. |
| `net_cdrr_tco2_km2_hr` | `Float64` | tCO₂ km⁻² hr⁻¹ | Areal net surface CDRR per unit enclosed hull area. |
| `mean_transit_hours` | `Float64` | hr | Flux-weighted mean Lagrangian parcel wind-travel time across downwind streamtubes. |
| `max_transit_hours` | `Float64` | hr | Maximum parcel back-trajectory wind-travel time in the period. |
| `is_startup_backfilled` | `Boolean` | bool | `True` if any streamtube used early-mission startup backfill instead of upwind hull entry. |
| `error_bar` | `Enum(ErrorBar)` | categorical | Worst-severity ordered QA classification for the period. |
| `n_asvs_total` | `Int64` | count | Count of real valid station-keeper ASVs in the period. |
| `n_asvs_hull` | `Int64` | count | Count of perimeter hull vertices (4 with 2 `*` pseudo-ASVs under diamond extrapolation). |
| `hull_start_asv_id` | `String` | identifier | Alphabetically smallest real `asv_id` on the CCW hull (vertex 0). |
| `hull_area_km2` | `Float64` | km² | Enclosed 2D convex-hull (or extrapolated diamond) area. |
| `hull_perimeter_km` | `Float64` | km | Total CCW hull perimeter length. |
| `hull_compactness` | `Float64` | 1 | Polsby-Popper isoperimetric quotient `4πA / L²` in `(0, 1]`. |
| `mblh_m` | `Float64` | m | Marine Boundary Layer Height input for the period. |
| `effective_mblh_m` | `Float64` | m | Hydrostatic density-weighted effective MBL column height `H_eff`. |
| `t_air_k` | `Float64` | K | Near-surface air temperature. |
| `p_atm_pa` | `Float64` | Pa | Surface barometric pressure. |
| `box_mean_co2_ppm` | `Float64` | ppm | Spatial arithmetic mean dry-air CO₂ across valid station-keepers. |
| `co2_ref_ppm` | `Float64` | ppm | Reference hull-mean background dry-air CO₂ subtracted before edge flux multiplication. |
| `mean_wind_u` | `Float64` | m s⁻¹ | Polygon-mean eastward wind velocity component (flow toward East). |
| `mean_wind_v` | `Float64` | m s⁻¹ | Polygon-mean northward wind velocity component (flow toward North). |
| `mean_wind_speed_m_s` | `Float64` | m s⁻¹ | Magnitude of the polygon-mean wind vector `hypot(mean_wind_u, mean_wind_v)`. |
| `wind_divergence_m2_s` | `Float64` | m² s⁻¹ | Discrete horizontal wind divergence around the hull using local edge winds. |
| `wind_constancy_min` | `Float64` | 1 | Minimum intra-period wind vector constancy `‖w_bar‖₂ / s_bar` across ASVs (`0..1`). |
| `wind_dir_delta_deg` | `Float64` | deg | Wrap-safe inter-period wind heading shift from period `k-1` to `k` in `(-180, 180]`. |
| `wind_speed_rel_delta` | `Float64` | 1 | Relative inter-period wind speed change `(s_k - s_{k-1}) / s_k`. |
| `mblh_rel_delta` | `Float64` | 1 | Relative inter-period MBLH change `(H_k - H_{k-1}) / H_k`. |
| `max_co2_sensor_diff_ppm` | `Float64` | ppm | Maximum absolute dual-sensor CO₂ discrepancy `\|co2_1 - co2_2\|` across ASVs. |
| `n_co2_flagged_asvs` | `Int64` | count | Count of ASVs exceeding `max_co2_sensor_diff_ppm`. |
| `max_asv_drift_speed_m_s` | `Float64` | m s⁻¹ | Maximum inter-period horizontal ground/drift speed across station-keepers. |

### 8.2 `ACPFResult.edges` (`pipeline._EDGES_SCHEMA`)

One row per CCW convex-hull edge per period.

| Column | Polars Dtype | Units | Description |
| :--- | :--- | :--- | :--- |
| `period_start` | `Datetime("us", "UTC")` | UTC timestamp | Start timestamp of the aggregation period. |
| `edge_idx` | `Int64` | index | Zero-based CCW edge index from `hull_start_asv_id`. |
| `start_asv_id` | `String` | identifier | Identifier of the edge start vertex (`*` prefix for pseudo-ASVs). |
| `end_asv_id` | `String` | identifier | Identifier of the edge end vertex (`*` prefix for pseudo-ASVs). |
| `x1_km` | `Float64` | km | Edge start local East coordinate relative to period ENU origin. |
| `y1_km` | `Float64` | km | Edge start local North coordinate relative to period ENU origin. |
| `x2_km` | `Float64` | km | Edge end local East coordinate relative to period ENU origin. |
| `y2_km` | `Float64` | km | Edge end local North coordinate relative to period ENU origin. |
| `mid_x_km` | `Float64` | km | Edge midpoint local East coordinate. |
| `mid_y_km` | `Float64` | km | Edge midpoint local North coordinate. |
| `normal_x` | `Float64` | 1 | East component of the outward-pointing unit normal vector. |
| `normal_y` | `Float64` | 1 | North component of the outward-pointing unit normal vector. |
| `edge_length_km` | `Float64` | km | Euclidean length of the hull edge. |
| `edge_co2_ppm` | `Float64` | ppm | Mean dry-air CO₂ mole fraction along the edge. |
| `edge_co2_anomaly_ppm` | `Float64` | ppm | Edge CO₂ minus period reference `co2_ref_ppm`. |
| `edge_wind_u` | `Float64` | m s⁻¹ | Effective eastward wind component on the edge (selected by `WindMode`). |
| `edge_wind_v` | `Float64` | m s⁻¹ | Effective northward wind component on the edge (selected by `WindMode`). |
| `wind_dot_normal_m_s` | `Float64` | m s⁻¹ | Outward normal wind projection `w_e · n_e` (positive = downwind outflow). |
| `edge_outward_flux_tco2_hr` | `Float64` | tCO₂ hr⁻¹ | Outward lateral CO₂ mass flux across the edge (positive = leaving polygon). |
| `lagrangian_cdrr_tco2_hr` | `Float64` | tCO₂ hr⁻¹ | Edge Lagrangian WTT drawdown CDRR contribution (`NaN` on upwind edges). |
| `edge_mean_transit_hours` | `Float64` | hr | Flux-weighted mean parcel wind-travel time exiting this edge. |
| `edge_upwind_co2_ppm` | `Float64` | ppm | Flux-weighted mean upwind hull-entry dry-air CO₂ paired with this edge. |

### 8.3 `ACPFResult.aligned_asvs` (`pipeline._ALIGNED_ASVS_SCHEMA`)

Per-period aligned station-keepers, pseudo-ASVs, and optional full-time rover.

| Column | Polars Dtype | Units | Description |
| :--- | :--- | :--- | :--- |
| `period_start` | `Datetime("us", "UTC")` | UTC timestamp | Start timestamp of the aggregation period. |
| `asv_id` | `String` | identifier | Platform identifier (`*` prefix marks extrapolated diamond pseudo-ASVs). |
| `latitude` | `Float64` | deg | Period-averaged geodetic latitude (North positive). |
| `longitude` | `Float64` | deg | Period-averaged geodetic longitude (East positive). |
| `x_km` | `Float64` | km | Local East coordinate relative to the period's station-keeper ENU origin. |
| `y_km` | `Float64` | km | Local North coordinate relative to the period's station-keeper ENU origin. |
| `on_hull` | `Boolean` | bool | `True` if this ASV is a vertex of the period's perimeter polygon. |
| `is_rover` | `Boolean` | bool | `True` if this row is the excluded full-time rover ASV. |
| `co2_1` | `Float64` | ppm | Period-averaged dry-air CO₂ mole fraction from sensor 1. |
| `co2_2` | `Float64` | ppm | Period-averaged dry-air CO₂ mole fraction from optional sensor 2 (`NaN` if absent). |
| `co2_ppm` | `Float64` | ppm | Reconciled dry-air CO₂ mole fraction (mean when both sensors finite). |
| `co2_sensor_diff_ppm` | `Float64` | ppm | Absolute dual-sensor discrepancy `\|co2_1 - co2_2\|` (`NaN` for single sensor). |
| `co2_sensor_flagged` | `Boolean` | bool | `True` if `co2_sensor_diff_ppm > max_co2_sensor_diff_ppm`. |
| `u_wind` | `Float64` | m s⁻¹ | Period-averaged eastward wind velocity component (flow toward East). |
| `v_wind` | `Float64` | m s⁻¹ | Period-averaged northward wind velocity component (flow toward North). |
| `wind_constancy` | `Float64` | 1 | Intra-period wind vector constancy `‖w_bar‖₂ / s_bar` (`0..1`). |
| `asv_drift_speed_m_s` | `Float64` | m s⁻¹ | Inter-period horizontal ground/drift speed between adjacent periods. |

### 8.4 `ACPFResult.rendezvous` (`rendezvous.RENDEZVOUS_SCHEMA`)

Contiguous rover rendezvous intervals. All reported differences follow the sign convention `station_keeper - rover`.

| Column | Polars Dtype | Units | Description |
| :--- | :--- | :--- | :--- |
| `station_keeper_asv_id` | `String` | identifier | Identifier of the station-keeper ASV. |
| `rover_asv_id` | `String` | identifier | Identifier of the full-time rover ASV. |
| `start_time` | `Datetime("us", "UTC")` | UTC timestamp | Start timestamp of the contiguous rendezvous interval. |
| `end_time` | `Datetime("us", "UTC")` | UTC timestamp | End timestamp of the contiguous rendezvous interval. |
| `duration_hours` | `Float64` | hr | Elapsed duration `end_time - start_time`. |
| `n_samples` | `Int64` | count | Number of raw rover timestamps within `rendezvous_max_distance_m`. |
| `min_distance_km` | `Float64` | km | Minimum sea-level WGS 84 ECEF chord separation. |
| `mean_distance_km` | `Float64` | km | Mean sea-level WGS 84 ECEF chord separation. |
| `mean_co2_diff_ppm` | `Float64` | ppm | Mean reconciled dry-air CO₂ difference (station-keeper minus rover). |
| `std_co2_diff_ppm` | `Float64` | ppm | Sample std. dev. of dry-air CO₂ difference during the rendezvous. |
| `mean_u_wind_diff_m_s` | `Float64` | m s⁻¹ | Mean eastward wind difference (station-keeper minus rover). |
| `mean_v_wind_diff_m_s` | `Float64` | m s⁻¹ | Mean northward wind difference (station-keeper minus rover). |
| `mean_wind_speed_diff_m_s` | `Float64` | m s⁻¹ | Mean scalar wind speed difference (station-keeper minus rover). |
| `mean_wind_dir_diff_deg` | `Float64` | deg | Circular mean wind heading difference in `(-180, 180]`. |

### 8.5 Campaign Totals (`pipeline._TOTALS_SCHEMA`)

One-row campaign summary returned by `summarize_acpf_totals`.

| Column | Polars Dtype | Units | Description |
| :--- | :--- | :--- | :--- |
| `start_time` | `Datetime("us", "UTC")` | UTC timestamp | Start of the first period in the campaign. |
| `end_time` | `Datetime("us", "UTC")` | UTC timestamp | End of the last period (`last period_start + time_interval`). |
| `n_periods_total` | `Int64` | count | Total number of aggregation periods. |
| `n_periods_valid` | `Int64` | count | Count of periods passing `error_bar <= max_error_bar` with finite net CDRR. |
| `total_duration_hours` | `Float64` | hr | Total campaign span `n_periods_total * Δt`. |
| `valid_duration_hours` | `Float64` | hr | Cumulative valid measurement duration `n_periods_valid * Δt`. |
| `coverage_pct` | `Float64` | % | Percentage of periods with valid net CDRR (`0..100`). |
| `measured_cdr_tco2` | `Float64` | tCO₂ | Strict cumulative CDR summed over valid periods only. |
| `measured_cdr_tco2_km2` | `Float64` | tCO₂ km⁻² | Strict cumulative areal CDR summed over valid periods only. |
| `duration_scaled_cdr_tco2` | `Float64` | tCO₂ | Mean valid net CDRR multiplied by `total_duration_hours`. |
| `duration_scaled_cdr_tco2_km2` | `Float64` | tCO₂ km⁻² | Mean valid areal net CDRR multiplied by `total_duration_hours`. |
| `mean_net_cdrr_tco2_hr` | `Float64` | tCO₂ hr⁻¹ | Arithmetic mean net CDRR across valid periods. |
| `mean_net_cdrr_tco2_km2_hr` | `Float64` | tCO₂ km⁻² hr⁻¹ | Arithmetic mean areal net CDRR across valid periods. |
| `mean_hull_area_km2` | `Float64` | km² | Mean finite enclosed hull area across all periods. |
| `n_stable_periods` | `Int64` | count | Count of periods classified `ErrorBar.STABLE`. |
| `n_two_asv_extrapolated_periods` | `Int64` | count | Count of periods classified `ErrorBar.TWO_ASV_EXTRAPOLATED`. |
| `n_rendezvous` | `Int64` | count | Count of detected rover rendezvous intervals. |
| `max_error_bar` | `String` | enum string | Maximum `ErrorBar` value allowed in valid totals. |

### 8.6 Rolling-Window Summary (`pipeline._WINDOW_SUMMARY_SCHEMA`)

Trailing rolling-window summary returned by `summarize_window`.

| Column | Polars Dtype | Units | Description |
| :--- | :--- | :--- | :--- |
| `period_start` | `Datetime("us", "UTC")` | UTC timestamp | Trailing window end-period start timestamp. |
| `n_periods_total` | `Int64` | count | Total periods inside the trailing window `(t - τ_win, t]`. |
| `n_periods_valid` | `Int64` | count | Valid periods meeting `error_bar <= max_error_bar` with finite lateral flux. |
| `mean_lateral_cdrr_tco2_hr` | `Float64` | tCO₂ hr⁻¹ | Mean lateral CDRR across valid window periods. |
| `mean_storage_flux_tco2_hr` | `Float64` | tCO₂ hr⁻¹ | Mean Eulerian storage flux across valid window periods. |
| `mean_net_cdrr_tco2_hr` | `Float64` | tCO₂ hr⁻¹ | Mean net surface CDRR across valid window periods. |
| `mean_net_cdrr_tco2_km2_hr` | `Float64` | tCO₂ km⁻² hr⁻¹ | Mean areal net surface CDRR across valid window periods. |
| `worst_error_bar` | `Enum(ErrorBar)` | categorical | Worst-severity `ErrorBar` across all periods in the window. |

### 8.7 `MethodComparisonResult.metrics_df` (`pipeline._METRICS_SCHEMA`)

Scope-by-method accuracy comparison returned by `compare_flux_methods`.

| Column | Polars Dtype | Units | Description |
| :--- | :--- | :--- | :--- |
| `scope` | `String` | label | Evaluation window scope (`"post_warmup"` or `"full_duration"`). |
| `method` | `String` | label | Estimator label (`"wind_travel_time"`, `"wind_travel_time_backfill"`, `"column_storage"`, `"lateral_only"`). |
| `n_hours` | `Int64` | hr (count) | Total hours in the evaluation scope. |
| `n_valid_hours` | `Int64` | hr (count) | Hours with finite estimated CDRR in scope. |
| `n_backfilled_hours` | `Int64` | hr (count) | Hours using startup backfill in scope. |
| `total_cdrr_tco2` | `Float64` | tCO₂ | Scope-scaled cumulative estimated CDR. |
| `ground_truth_total_tco2` | `Float64` | tCO₂ | Scope-scaled cumulative ground-truth CDR (`NaN` if omitted). |
| `total_cdr_error_tco2` | `Float64` | tCO₂ | Cumulative CDR error (estimated minus ground truth). |
| `total_cdr_error_pct` | `Float64` | % | Relative cumulative CDR error. |
| `rmse_tco2_hr` | `Float64` | tCO₂ hr⁻¹ | Root-mean-square error of hourly CDRR vs. ground truth. |
| `mae_tco2_hr` | `Float64` | tCO₂ hr⁻¹ | Mean absolute error of hourly CDRR vs. ground truth. |
| `mean_bias_tco2_hr` | `Float64` | tCO₂ hr⁻¹ | Mean signed error (estimated minus ground truth). |

### 8.8 Stage 1 Aligned ASV Telemetry (`resample._ALIGNED_ASV_SCHEMA`)

Output of `resample_asv_telemetry`.

| Column | Polars Dtype | Units | Description |
| :--- | :--- | :--- | :--- |
| `period_start` | `Datetime("us", "UTC")` | UTC timestamp | Start timestamp of the aggregation period `[t_k, t_k + Δt)`. |
| `asv_id` | `String` | identifier | Platform identifier. |
| `ecef_x_m` | `Float64` | m | Sea-level WGS 84 ECEF X coordinate. |
| `ecef_y_m` | `Float64` | m | Sea-level WGS 84 ECEF Y coordinate. |
| `ecef_z_m` | `Float64` | m | Sea-level WGS 84 ECEF Z coordinate. |
| `latitude` | `Float64` | deg | Geodetic latitude of the sea-level ECEF position (North positive). |
| `longitude` | `Float64` | deg | Geodetic longitude of the sea-level ECEF position (East positive). |
| `u_wind` | `Float64` | m s⁻¹ | Time-weighted period-averaged eastward wind component (flow toward East). |
| `v_wind` | `Float64` | m s⁻¹ | Time-weighted period-averaged northward wind component (flow toward North). |
| `wind_constancy` | `Float64` | 1 | Intra-period wind vector constancy `‖w_bar‖₂ / s_bar` (`0..1`). |
| `co2_1` | `Float64` | ppm | Time-weighted period-averaged dry-air CO₂ mole fraction from sensor 1. |
| `co2_2` | `Float64` | ppm | Time-weighted period-averaged dry-air CO₂ mole fraction from optional sensor 2. |
| `asv_drift_speed_m_s` | `Float64` | m s⁻¹ | Inter-period horizontal ground/drift speed between adjacent periods. |

### 8.9 Stage 1 Aligned Meteorological Series (`resample.resample_met_series`)

Output of `resample_met_series`.

| Column | Polars Dtype | Units | Description |
| :--- | :--- | :--- | :--- |
| `period_start` | `Datetime("us", "UTC")` | UTC timestamp | Start timestamp of the aggregation period. |
| `mblh_m` | `Float64` | m | Marine Boundary Layer Height. |
| `t_air_k` | `Float64` *(optional)* | K | Near-surface air temperature. |
| `p_atm_pa` | `Float64` *(optional)* | Pa | Surface barometric pressure. |
| `u_wind_ext` | `Float64` *(optional)* | m s⁻¹ | External uniform eastward wind component. |
| `v_wind_ext` | `Float64` *(optional)* | m s⁻¹ | External uniform northward wind component. |

### 8.10 Raw Asynchronous ASV Input (`simulator._ASV_SCHEMA`, `synthetic._ASV_SCHEMA`)

Raw telemetry input schema for synthetic and simulated ASV datasets.

| Column | Polars Dtype | Units | Description |
| :--- | :--- | :--- | :--- |
| `asv_id` | `String` | identifier | Platform identifier. |
| `timestamp` | `Datetime("us", "UTC")` | UTC timestamp | Observation UTC timestamp. |
| `latitude` | `Float64` | deg | Geodetic latitude (North positive). |
| `longitude` | `Float64` | deg | Geodetic longitude (East positive). |
| `co2_1` | `Float64` | ppm | Sensor 1 dry-air CO₂ mole fraction. |
| `co2_2` | `Float64` | ppm | Optional sensor 2 dry-air CO₂ mole fraction. |
| `u_wind` | `Float64` | m s⁻¹ | Eastward horizontal wind component (flow toward East). |
| `v_wind` | `Float64` | m s⁻¹ | Northward horizontal wind component (flow toward North). |

### 8.11 Raw Meteorological Input (`simulator._MET_SCHEMA`, `synthetic._MET_SCHEMA`)

Raw meteorological time-series input schema for synthetic and simulated datasets.

| Column | Polars Dtype | Units | Description |
| :--- | :--- | :--- | :--- |
| `timestamp` | `Datetime("us", "UTC")` | UTC timestamp | Observation UTC timestamp. |
| `mblh_m` | `Float64` | m | Marine Boundary Layer Height. |
| `t_air_k` | `Float64` | K | Near-surface air temperature. |
| `p_atm_pa` | `Float64` | Pa | Surface barometric pressure. |

### 8.12 Benchmark Ground-Truth Tables

#### Multiday Simulator Ground Truth (`simulator._GT_SCHEMA`)

| Column | Polars Dtype | Units | Description |
| :--- | :--- | :--- | :--- |
| `period_start` | `Datetime("us", "UTC")` | UTC timestamp | Start timestamp of the hourly period. |
| `expected_cdrr_tco2_hr` | `Float64` | tCO₂ hr⁻¹ | True enclosed ocean CO₂ uptake rate (positive = ocean uptake). |
| `ship_emission_inside_tco2_hr` | `Float64` | tCO₂ hr⁻¹ | True diesel ship exhaust emitted inside the hull. |

#### Carousel Ground Truth (`synthetic._CAROUSEL_GT_SCHEMA`)

| Column | Polars Dtype | Units | Description |
| :--- | :--- | :--- | :--- |
| `period_start` | `Datetime("us", "UTC")` | UTC timestamp | Start timestamp of the hourly period. |
| `expected_cdrr_tco2_hr` | `Float64` | tCO₂ hr⁻¹ | Analytical ocean CO₂ uptake rate. |

#### Rover Ground Truth (`synthetic._ROVER_GT_SCHEMA`)

| Column | Polars Dtype | Units | Description |
| :--- | :--- | :--- | :--- |
| `period_start` | `Datetime("us", "UTC")` | UTC timestamp | Start timestamp of the hourly period. |
| `expected_cdrr_tco2_km2_hr` | `Float64` | tCO₂ km⁻² hr⁻¹ | Analytical areal ocean CO₂ uptake density. |

### 8.13 Carousel & Rover Benchmark Metrics

#### 3-ASV Carousel Benchmark (`synthetic._CAROUSEL_BENCHMARK_SCHEMA`)

| Column | Polars Dtype | Units | Description |
| :--- | :--- | :--- | :--- |
| `env` | `String` | label | Environmental forcing case label. |
| `bias` | `String` | label | Sensor bias/drift case label. |
| `pos` | `String` | label | Positioning/rotation mode label (`p1_static`, `p2_step120`, `p3_cont360`). |
| `total_cdr_tco2` | `Float64` | tCO₂ | Cumulative estimated CDR over the benchmark. |
| `cdr_err_pct` | `Float64` | % | Relative cumulative CDR error vs. ground truth. |
| `rmse_tco2_hr` | `Float64` | tCO₂ hr⁻¹ | Root-mean-square error of hourly CDRR. |
| `mean_bias_tco2_hr` | `Float64` | tCO₂ hr⁻¹ | Mean signed hourly CDRR error (estimated minus truth). |
| `err_vs_p1_ratio` | `Float64` | 1 | Ratio of RMSE to the static `p1_static` baseline. |
| `err_drift_slope_tco2_hr_day` | `Float64` | tCO₂ hr⁻¹ d⁻¹ | Linear temporal slope of hourly CDRR error. |
| `wtt_lag_visible` | `String` | label | Diagnostic indicator of analytical WTT transit lag. |

#### 4-ASV Rover Rendezvous Benchmark (`synthetic._ROVER_BENCHMARK_SCHEMA`)

| Column | Polars Dtype | Units | Description |
| :--- | :--- | :--- | :--- |
| `env` | `String` | label | Environmental forcing case label. |
| `bias` | `String` | label | Sensor bias/drift case label. |
| `pos` | `String` | label | Positioning/calibration mode label. |
| `cdr_err_pct` | `Float64` | % | Relative cumulative areal CDR error vs. ground truth. |
| `areal_rmse_tco2_km2_hr` | `Float64` | tCO₂ km⁻² hr⁻¹ | Root-mean-square error of hourly areal CDRR. |
| `areal_mean_bias_tco2_km2_hr` | `Float64` | tCO₂ km⁻² hr⁻¹ | Mean signed hourly areal CDRR error. |
| `rmse_vs_p1_ratio` | `Float64` | 1 | Ratio of areal RMSE to carousel `p1_static`. |
| `rmse_vs_p2_ratio` | `Float64` | 1 | Ratio of areal RMSE to carousel `p2_step120`. |
| `valid_hours` | `Int64` | hr (count) | Count of valid evaluated hourly periods. |
| `n_rendezvous` | `Int64` | count | Count of detected rover rendezvous intervals. |
| `hull_3asv_hours` | `Int64` | hr (count) | Hours with a 3-ASV real convex hull. |
| `diamond_2asv_hours` | `Int64` | hr (count) | Hours using 2-ASV diamond extrapolation. |

### 8.14 Sensor Reliability Summary (`charts.build_sensor_reliability_table`)

Per-ASV CO₂ sensor reliability summary table (real ASVs only).

| Column | Polars Dtype | Units | Description |
| :--- | :--- | :--- | :--- |
| `asv_id` | `String` | identifier | Real platform identifier. |
| `role` | `String` | label | `"Rover"` or `"Station-Keeper"`. |
| `n_periods` | `Int64` | count | Total aligned periods for this ASV. |
| `n_flagged_periods` | `Int64` | count | Periods with `co2_sensor_flagged == True`. |
| `n_single_sensor_periods` | `Int64` | count | Periods with exactly one finite CO₂ sensor. |
| `max_finite_diff_ppm` | `Float64` | ppm | Maximum finite `\|co2_1 - co2_2\|`. |
| `mean_finite_diff_ppm` | `Float64` | ppm | Mean finite `\|co2_1 - co2_2\|`. |
| `mean_wind_constancy` | `Float64` | 1 | Mean finite intra-period wind vector constancy (`0..1`). |
| `pct_on_hull` | `Float64` | % | Percentage of periods on the perimeter hull (`0..100`). |
