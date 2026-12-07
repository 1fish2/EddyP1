<!--suppress ALL -->
# Atmospheric $\text{CO} _ 2$ Perimeter Flux (ACPF) Mathematical Specification

This document is the persistent mathematical reference for the EddyP1 Atmospheric $\text{CO} _ 2$ Perimeter Flux (ACPF) analysis pipeline. All symbols are globally unique across sections (zero symbol collisions). Each implementation module mirrors the relevant equations and glossary entries inline next to its algorithm stage.

- **Scope distinction**: This file specifies **post-collection mathematical formulations, coordinate transformations, quality-assurance rules, and software analysis refinements** applied to collected telemetry. Companion field experiment design and pre-collection signal-to-noise factors (eddy selection, fleet sizing, ASV positioning, gas drying, and calibration protocols) are documented in [measurement.md](measurement.md).
- **Reference methodology**: Fiekowsky, P., Vijay, A., & Jami, A. (2026), *Measuring large-scale mCDR using a novel Atmospheric* $\text{CO} _ 2$ *Perimeter Flux (ACPF) method*, Frontiers in Climate, DOI `10.3389/fclim.2026.1941538`.

---

## 1. Science Methods, Terminology, Assumptions & Pipeline Overview

### 1.1 Science Methods & Physical Foundations

ACPF quantifies ocean carbon uptake from the atmosphere above an intervention zone rather than attempting to track dissolved carbon throughout a swirling, three-dimensional ocean volume. Four mathematical properties underpin the computation:

1. **Atmospheric control-volume mass balance & Divergence Theorem**:
   Consider an atmospheric box extending horizontally over the sea-surface polygon $\Omega$ (area $A _ {\text{hull}}$, boundary $\partial \Omega$) and vertically from the ocean surface $(z = 0)$ to the capping inversion at the Marine Boundary Layer Height $(z = H _ {\text{MBL}})$. When vertical exchange across $z = H _ {\text{MBL}}$ is negligible and dry-air $\text{CO} _ 2$ mole fraction $c$ and horizontal wind $\mathbf{w}$ are vertically uniform across the well-mixed layer, integrating three-dimensional mass conservation over $[0,\thinspace H _ {\text{MBL}}]$ and applying Green's / Gauss's Divergence Theorem reduces the net surface Carbon Dioxide Removal Rate (CDRR, $\Phi _ {\text{net}}$, positive into the ocean) to a 1D closed perimeter line integral plus an Eulerian column storage rate:

$$
\Phi _ {\text{net}} = -\gamma _ {\text{unit}}\thinspace \kappa _ {\text{CO} _ 2}\thinspace H _ {\text{eff}} \oint _ {\partial \Omega} (c - c _ {\text{ref}})(\mathbf{w} \cdot \hat{\mathbf{n}})\thinspace dl - \gamma _ {\text{unit}}\thinspace \kappa _ {\text{CO} _ 2}\thinspace A _ {\text{hull}}\thinspace H _ {\text{eff}}\thinspace \frac{d\bar{c} _ {\text{box}}}{dt}
$$

   When ocean fertilization lowers seawater $\text{CO} _ 2$ partial pressure below atmospheric levels, air exiting downwind edges $(\mathbf{w} \cdot \hat{\mathbf{n}} > 0)$ has lower $\text{CO} _ 2$ than air entering upwind edges $(\mathbf{w} \cdot \hat{\mathbf{n}} < 0)$, making the outward line integral negative and $\Phi _ {\text{net}} > 0$.

2. **Exact planar polygon closure & midpoint-trapezoidal exactness for linear gradients**:
   Discretizing $\partial \Omega$ as a counterclockwise (CCW) convex polygon of straight edges $e \in \lbrace 0, \dots, N _ {\text{hull}} - 1 \rbrace$ with edge lengths $L _ e$, outward unit normals $\hat{\mathbf{n}} _ e$, and edge-midpoint concentration $\bar{c} _ e = (c _ {e _ 0} + c _ {e _ 1}) / 2$ satisfies exact vector closure $\sum _ e L _ e \hat{\mathbf{n}} _ e = \mathbf{0}$. Moreover, for *any* plane-linear spatial concentration field $c(\mathbf{p}) = c _ 0 + \mathbf{g} \cdot \mathbf{p}$ (constant horizontal gradient $\mathbf{g} = \nabla c$) and spatially uniform wind $\bar{\mathbf{w}} _ k$, the edge midpoint equals the exact line average along straight segment $e$, yielding **zero spatial discretization error** on any convex polygon:

$$
\sum _ {e=0}^{N _ {\text{hull}}-1} (\bar{c} _ e - c _ {\text{ref}})(\bar{\mathbf{w}} _ k \cdot \hat{\mathbf{n}} _ e)\thinspace L _ e = (\mathbf{g} \cdot \bar{\mathbf{w}} _ k)\thinspace A _ {\text{hull}}
$$

3. **Implicit dry-air mass conservation via $c _ {\text{ref}}$ background subtraction**:
   Ambient marine air contains $\sim 420\text{ ppm}$ background $\text{CO} _ 2$, whereas cross-eddy drawdown signals are sub-ppm $(\sim 0.05\text{–}0.2\text{ ppm})$. Without enforcing dry-air mass continuity, a $1$% artificial horizontal wind divergence across a $200\text{ km}$ array would multiply $420\text{ ppm}$ into a $\sim 4.2\text{ ppm}$ $(\sim 36{,}500\text{ tCO} _ 2\thinspace \text{hr}^{-1})$ phantom flux. Using divergence-free polygon-mean or external wind $(\sum _ e (\mathbf{w} _ e \cdot \hat{\mathbf{n}} _ e) L _ e = 0)$ and subtracting $c _ {\text{ref}}$ before summing edge fluxes eliminates floating-point cancellation under uniform wind and cancels the $c _ {\text{ref}} D _ w$ dry-air mass-imbalance term under local per-ASV wind.

4. **Singularity-free 3D geodesy & unified time-weighted interval integration**:
   Interpolating asynchronous vessel positions in 3D Earth-Centered Earth-Fixed (ECEF) Cartesian space and projecting each period onto a centroid-centered local East-North-Up (ENU) tangent plane avoids $\pm 180^\circ$ International Date Line wraps and polar singularities. Integrating piecewise splines over each window $[t _ k,\thinspace t _ k + \Delta t)$ simultaneously time-weight-averages dense bursts (removing clustered-sample bias and high-frequency yaw/wave oscillations) and bridges irregular sample intervals while reproducing constant and linear ramps exactly.

---

### 1.2 Domain Terminology, Acronyms & Monohull Sailboat 6-DOF Kinematics

#### Key Science & Engineering Terms

- **mCDR (marine Carbon Dioxide Removal)**: Intentional ocean interventions (such as localized nutrient fertilization in downwelling eddies) that accelerate atmospheric $\text{CO} _ 2$ uptake and durable ocean carbon storage.
- **CDRR (Carbon Dioxide Removal Rate)**: Net mass rate of atmospheric $\text{CO} _ 2$ absorbed across the enclosed sea surface, reported in metric tonnes of $\text{CO} _ 2$ per hour $(\text{tCO} _ 2\thinspace \text{hr}^{-1})$, with positive values denoting net ocean uptake.
- **MRV (Monitoring, Reporting, and Verification)**: Quantitative measurement and uncertainty auditing required to verify net carbon sequestration.
- **ASV (Autonomous Surface Vehicle)**: Uncrewed, self-propelled ocean robot (here, compact $1.0\text{–}1.25\text{ m}$ wind-propelled monohull sailboats such as Oshen C-Stars) carrying meteorological and gas-analysis payloads.
- **Anticyclonic downwelling (warm-core) eddy**: Mesoscale rotating ocean vortex (typically 50–300 km diameter; clockwise in the Northern Hemisphere, counterclockwise in the Southern Hemisphere) whose inward Ekman convergence depresses the thermocline (downwelling) and traps warm, typically oligotrophic surface water.
- **MBL & MBLH (Marine Boundary Layer & Height, $H _ {\text{MBL}}$)**: Lowest $400\text{–}1500\text{ m}$ of the atmosphere over the ocean, mixed by wind shear and surface buoyancy and separated from the overlying **free troposphere** by a stable temperature **capping inversion** that inhibits vertical air exchange (**entrainment**).
- **Synoptic front**: Large-scale (500–2000 km) weather boundary across which air mass temperature, pressure, wind, or background $\text{CO} _ 2$ shifts over hours to days.
- **NDIR (Non-Dispersive Infrared) gas analyzer & dry-air mole fraction (`ppm`)**: Optical sensor measuring $\text{CO} _ 2$ via infrared absorption at $4.26\text{ }\mu\text{m}$. Concentrations are expressed as dry-air mole fraction in parts per million (where $1\text{ ppm} = 1\text{ }\mu\text{mol}\thinspace \text{CO} _ 2\text{ per mol of dry air}$, excluding water vapor).
- **WGS 84, ECEF, and ENU**: World Geodetic System 1984 reference ellipsoid; 3D Earth-Centered Earth-Fixed Cartesian frame $(X, Y, Z)$ rotating with the Earth; and local East-North-Up Cartesian tangent frame $(x, y, z _ {\text{enu}})$ anchored on the ellipsoid surface at $(\phi _ 0, \lambda _ 0)$.
- **Apparent Wind vs. True Wind & Navigation Vectors**:
  - **AWS / AWA (Apparent Wind Speed / Angle)**: Air speed and angle measured in the moving, tilted coordinate frame of the masthead sensor.
  - **TWS / TWD (True Wind Speed / Direction)**: Wind velocity relative to the fixed Earth surface (note: meteorology defines wind *direction* as the compass bearing wind blows *from*, whereas ACPF vector components $(u, v)$ follow fluid-dynamics convention pointing *toward* East and North).
  - **SOG / COG (Speed / Course Over Ground)**: Vessel translational ground speed and track bearing measured by GPS, distinct from hull heading due to cross-wind **leeway** (sideways aerodynamic slip through the water) and ocean surface currents.
  - **AHRS / IMU (Attitude and Heading Reference System / Inertial Measurement Unit)**: Onboard 3-axis gyroscopes, accelerometers, and magnetometers fused with GPS to estimate real-time 3D vessel attitude and angular rates.

#### Monohull Sailboat Six Degrees of Freedom (6-DOF) & Sensor Impacts

A monohull sailboat moving through wind and ocean waves experiences continuous motion in **six degrees of freedom**—three linear translations of its center of motion and three angular rotations around body axes:

| Degree of Freedom | Sailing Terminology | Motion Axis & Physical Driver | Impact on Masthead Anemometer & $\text{CO} _ 2$ Intake |
| :--- | :--- | :--- | :--- |
| **1. Surge** $(v _ {\text{surge}})$ | Surfing / wave deceleration | Linear fore-and-aft translation along the longitudinal bow-stern axis as waves overtake or oppose the hull. | Directly adds/subtracts longitudinal speed to head-on AWS; zero-mean over wave cycles if unaliased, net positive along forward SOG. |
| **2. Sway** $(v _ {\text{sway}})$ | **Leeway** & lateral wave push | Linear port-starboard sideways translation driven by aerodynamic side force on the sail and lateral wave orbital motion. | Skews AWA laterally relative to bow heading; compass heading alone misses leeway angle $(3^\circ\text{–}10^\circ)$, requiring GPS velocity vector subtraction. |
| **3. Heave** $(v _ {\text{heave}})$ | Rising on crests / dropping into troughs | Linear vertical up-and-down translation with ocean swell height $\Delta z$. | Modulates ambient pressure by $\Delta P \approx -\rho g _ 0 \Delta z$ $(\sim 12\text{ Pa}\thinspace \text{m}^{-1})$; projects vertical velocity into tilted anemometers; deep wave troughs shelter low $(\sim 1\text{ m})$ masts from ambient wind. |
| **4. Roll** $(\alpha _ {\text{roll}})$ | **Heel** (steady) & **rolling** (dynamic) | Rotation around the longitudinal fore-aft axis: steady windward-to-leeward lean (**heel**, often $10^\circ\text{–}30^\circ$) plus wave-driven lateral **roll**. | Tilts the anemometer horizontal plane (biasing horizontal wind by $\cos\alpha _ {\text{roll}}$ and projecting vertical wind gusts onto horizontal axes); swings the masthead laterally at $\omega _ {\text{roll}} z _ {\text{anem}}$; extreme knockdowns immerse low-freeboard gas intakes. |
| **5. Pitch** $(\alpha _ {\text{pitch}})$ | **Trim** (steady) & **pitching** / hobby-horsing | Rotation around the transverse port-starboard axis as the bow rises over crests and plunges into troughs. | Swings the masthead fore-and-aft like an inverted pendulum with tangential velocity $\omega _ {\text{pitch}} z _ {\text{anem}}$ $(0.5\text{–}2\text{ m}\thinspace \text{s}^{-1})$, injecting strong wave-period apparent-wind spikes. |
| **6. Yaw** $(\alpha _ {\text{yaw}})$ | Heading, weathercocking & broaching | Rotation around the vertical mast axis from autopilot rudder corrections, sail weather-helm torque, and quartering seas. | Rotates body-frame wind angles continuously; rapid yaw oscillations degrade scalar-vs-vector wind agreement, captured directly by $r _ {\text{const},i} < 1$. |

To convert raw mast-frame apparent wind $\mathbf{w} _ {\text{app}}$ (measured at lever-arm offset $\mathbf{r} _ {\text{mast}}$ above the hull center of rotation) into true 3D Earth-frame wind $\mathbf{w} _ {\text{true,3D}}$, the ASV's onboard AHRS/GPS processor applies rigid-body 3D de-tilting $\mathbf{R} _ {\text{body}\to\text{enu}}(\alpha _ {\text{roll}}, \alpha _ {\text{pitch}}, \alpha _ {\text{yaw}})$ and subtracts both translational hull velocity $\mathbf{v} _ {\text{hull}}$ and rotational lever-arm velocity $\boldsymbol{\omega} _ {\text{hull}} \times \mathbf{r} _ {\text{mast}}$ upstream of Stage 1:

$$
\mathbf{w} _ {\text{true,3D}} = \mathbf{R} _ {\text{body}\to\text{enu}}(\alpha _ {\text{roll}}, \alpha _ {\text{pitch}}, \alpha _ {\text{yaw}})\thinspace \left(\mathbf{w} _ {\text{app}} + \boldsymbol{\omega} _ {\text{hull}} \times \mathbf{r} _ {\text{mast}}\right) + \mathbf{v} _ {\text{hull}}
$$

Residual zero-mean wave and steering oscillations remaining in the transmitted horizontal components $\mathbf{w} _ i = (u _ i, v _ i)^\top$ cancel under Stage 1 vector interval integration, while their amplitude is monitored via intra-period wind constancy $r _ {\text{const},i,k}$.

---

### 1.3 Fundamental Control-Volume & Analysis Assumptions

The baseline equations in Sections 3–6 hold under the following twelve physical, geometric, sensor-contract, and statistical assumptions:

1. **Impermeable capping inversion (zero top entrainment)**: Vertical $\text{CO} _ 2$ exchange across $z = H _ {\text{MBL}}$ is negligible $(w _ {\text{ent}}(c _ {\text{free}} - \bar{c} _ {\text{box}}) \approx 0)$; periods violating steady $H _ {\text{MBL}}$ are flagged rather than entrainment-parameterized.
2. **Vertically well-mixed scalar and momentum profiles**: Dry-air $\text{CO} _ 2$ mole fraction $c$ and horizontal wind $\mathbf{w}$ are uniform from $z = 0$ to $H _ {\text{MBL}}$, and surface ASV measurements represent column-averaged values.
3. **Horizontal homogeneity of $H _ {\text{MBL}}$, $T _ {\text{air}}$, and $P _ {\text{atm}}$**: Within each period $k$, MBL height, surface air temperature, and barometric pressure are spatially uniform across the enclosed polygon $(\nabla H _ {\text{MBL}} = \mathbf{0},\thinspace \nabla(P _ {\text{atm}} / T _ {\text{air}}) = \mathbf{0})$.
4. **Isothermal dry hydrostatic column**: Dry-air density decays exponentially with constant vertical temperature $T _ {\text{air}}$, constant standard gravity $g _ 0$, and zero water-vapor partial pressure $(e _ v = 0)$.
5. **Advection dominance $(\mathrm{Pe} \gg 1)$**: Mean horizontal wind advection dominates horizontal turbulent eddy diffusion $(\lVert \bar{\mathbf{w}}\thinspace \bar{c} \rVert \gg \lVert K _ h \nabla c \rVert)$ and intra-period sub-hourly wind-concentration covariance $\overline{\mathbf{w}' c'}$ is negligible over $\Delta t$.
6. **Interior atmospheric conservation**: No point sources or sinks of $\text{CO} _ 2$ exist inside the atmospheric column (no ship exhaust, combustion, or terrestrial plumes within $A _ {\text{hull}}$); all net divergence arises from air-sea gas exchange.
7. **Piecewise-linear perimeter concentration**: Along each convex-hull chord $e$, concentration varies linearly between endpoint ASVs $e _ 0$ and $e _ 1$ (valid when downwind plume width $W _ {\text{plume}} \gtrsim 2 L _ e$).
8. **Total enclosed air-sea flux & containment**: $\Phi _ {\text{net}}$ measures total air-sea $\text{CO} _ 2$ uptake within $A _ {\text{hull}}$ (natural eddy baseline plus mCDR additionality); areal density $\psi _ {\text{net}} = \Phi _ {\text{net}} / A _ {\text{hull}}$ averages over the entire hull footprint.
9. **Quasi-stationary boundary per period**: ASV horizontal drift speed satisfies $s _ {\text{asv},i,k} \ll s _ {\text{poly},k}$, allowing fixed-boundary perimeter integration within period $k$.
10. **Earth-referenced motion-compensated winds**: Input `(u_wind, v_wind)` represents true horizontal Earth-frame wind velocity already corrected onboard for 6-DOF vessel motion and attitude.
11. **Dry-air mole fraction & uniform inter-ASV calibration zero**: Input `co2_1` and `co2_2` report dried (or humidity-corrected) mole fractions in $\mu\text{mol}\thinspace \text{CO} _ 2\text{ per mol dry air}$ with zero differential baseline bias across platforms $(b _ i = b _ 0)$.
12. **Uninformative missingness across rolling windows**: Periods excluded by `ErrorBar` filtering within window $\tau _ {\text{win}}$ do not covary systematically with air-sea uptake rate, and active ASV subsets remain consistent across finite-differenced storage steps.

---

### 1.4 Three-Stage Pipeline Architecture

```mermaid
flowchart LR
    A["Raw Async ASV Telemetry\n(Polars DataFrame)"] --> B["Stage 1: Temporal Alignment\n(ECEF + u,v + CO2 Interval Integral)"]
    M["MBLH & Met Series\n(H_MBL, optional T_air, P_atm, w_ext)"] --> B
    B --> C["Stage 2: Per-Period Kernel\n(WGS84 ENU + ConvexHull + Edge Flux)"]
    C --> D["Stage 3: Multi-Period Orchestration\n(Storage Term, ErrorBar QA, Rolling τ_win)"]
    D --> E["Hourly Polars Table +\nPer-Edge & Aligned-ASV Tables"]
```

- **Stage 1 (`resample.py`)**: Aligns asynchronous ASV telemetry onto a uniform UTC time grid with period step $\Delta t$ (default $1\text{ hr}$) using time-weighted interval integration of a pluggable per-ASV interpolant (`InterpolationMethod`), re-projects averaged ECEF positions onto the WGS 84 sea-level ellipsoid, and computes sailboat wind constancy and frame-invariant ASV drift speed diagnostics.
- **Stage 2 (`flux.py` + `geodesy.py`)**: Projects each period's valid ASVs to a local WGS 84 East-North tangent plane, constructs the CCW `scipy.spatial.ConvexHull` anchored at the alphabetically smallest hull `asv_id`, reconciles dual $\text{CO} _ 2$ sensors, and integrates lateral $\text{CO} _ 2$ perimeter flux with hydrostatic column scaling.
- **Stage 3 (`pipeline.py`)**: Combines per-period results across time to evaluate inter-period wind and $H _ {\text{MBL}}$ stability, append the Eulerian column storage term $\Phi _ {\text{stor}}$ and storage-adjusted CDRR $\Phi _ {\text{net}}$, assign the ordered `ErrorBar` classification, and support multi-period trailing-window aggregation over $\tau _ {\text{win}}$.

---

## 2. Symbol Glossary & Constants

### 2.1 Time, Indexing, and Counts

| Symbol | Code Identifier | Units | Definition |
| :--- | :--- | :--- | :--- |
| $t$ | `t` | $\text{s}$ | Continuous UTC time (epoch seconds as `float64`). |
| $t _ k$ | `period_start` | $\text{s}$ | Start timestamp of discrete period $k$; period $k$ covers $[t _ k,\thinspace t _ k + \Delta t)$. |
| $\Delta t$ | `time_interval` | $\text{s}$ | Duration of one aggregation step (named constant `DEFAULT_TIME_INTERVAL = timedelta(hours=1)`, i.e. $3600\text{ s}$). |
| $\Delta t _ {\text{gap,max}}$ | `max_interp_gap` | $\text{s}$ | Maximum silence gap between consecutive raw observations of an ASV that may be bridged by interpolation (default $3\thinspace \Delta t$). |
| $\tau _ {\text{win}}$ | `window_duration` | $\text{s}$ (or $\text{hr}$ / $\text{d}$) | Trailing multi-period rolling-window duration $(\tau _ {\text{win}} = K _ {\text{win}}\thinspace \Delta t > 0)$, covering $(t _ k - \tau _ {\text{win}},\thinspace t _ k]$. |
| $K _ {\text{win}}$ | `window_periods` | count | Nominal integer number of $\Delta t$ aggregation steps in $\tau _ {\text{win}}$. |
| $\mathcal{K} _ {\text{valid}},\thinspace \mathcal{K} _ {\text{net}}$ | `valid_lat`, `valid_net` | set | Subsets of period indices in $(t _ k - \tau _ {\text{win}},\thinspace t _ k]$ meeting the `ErrorBar` filter with finite $\Phi _ {\text{lat}}$ (set $\mathcal{K} _ {\text{valid}}$, count `n_periods_valid`) and additionally finite $\Phi _ {\text{stor}}$ (subset $\mathcal{K} _ {\text{net}} \subseteq \mathcal{K} _ {\text{valid}}$). |
| $i$ | `asv_idx` | — | Index of a valid ASV in period $k$, $i \in \lbrace 0, \dots, N _ {\text{tot}} - 1 \rbrace$. |
| $N _ {\text{tot}}$ | `n_asvs_total` | count | Number of valid ASVs with usable position, wind, and $\text{CO} _ 2$ in period $k$. |
| $N _ {\text{hull}}$ | `n_asvs_hull` | count | Number of ASVs forming the outer CCW convex-hull boundary $(N _ {\text{hull}} \le N _ {\text{tot}})$. |
| $e$ | `edge_idx` | — | Index of a CCW convex-hull edge from vertex $e$ to $(e + 1) \bmod N _ {\text{hull}}$, where vertex $0$ has the alphabetically smallest `asv_id` on the hull. |

### 2.2 Geodesy & Polygon Geometry

| Symbol | Code Identifier | Units | Value / Definition |
| :--- | :--- | :--- | :--- |
| $a _ {\text{wgs}}$ | `WGS84_SEMI_MAJOR_M` | $\text{m}$ | $6{,}378{,}137.0\text{ m}$ (exact WGS 84 equatorial semi-major radius). |
| $f _ {\text{wgs}}$ | `WGS84_FLATTENING` | $1$ | $1 / 298.257223563$ (exact WGS 84 flattening). |
| $b _ {\text{wgs}}$ | `_WGS84_SEMI_MINOR_M` | $\text{m}$ | $a _ {\text{wgs}}(1 - f _ {\text{wgs}}) \approx 6{,}356{,}752.314245\text{ m}$ (WGS 84 polar semi-minor radius). |
| $e _ {\text{wgs}}^2$ | `WGS84_E2` | $1$ | $2 f _ {\text{wgs}} - f _ {\text{wgs}}^2 \approx 0.00669437999014132$ (first eccentricity squared). |
| $e _ {\text{wgs}}^{\prime 2}$ | `_WGS84_EP2` | $1$ | $e _ {\text{wgs}}^2 / (1 - e _ {\text{wgs}}^2) \approx 0.00673949674227643$ (second eccentricity squared). |
| $\phi,\thinspace \lambda$ | `latitude`, `longitude` | $\text{rad}$ (inputs in $\text{deg}$) | Geodetic latitude (North positive) and longitude (East positive). |
| $h _ {\text{ellip}}$ | — | $\text{m}$ | Ellipsoidal height along the outward surface normal $(h _ {\text{ellip}} = 0\text{ for sea-surface ASVs})$. |
| $\phi _ 0,\thinspace \lambda _ 0$ | `origin_lat`, `origin_lon` | $\text{rad}$ | Reference origin of the local ENU tangent plane, computed from the 3D ECEF centroid $\bar{\mathbf{X}}$. |
| $r _ {\text{xy}},\thinspace \zeta _ {\text{bow}}$ | `p`, `theta` | $\text{m}$, $\text{rad}$ | Equatorial cylindrical radius $\sqrt{X^2 + Y^2}$ and Bowring parametric reduced-latitude starter angle in `ecef_to_latlon`. |
| $\nu(\phi)$ | `nu` | $\text{m}$ | Prime vertical radius of curvature $a _ {\text{wgs}} / \sqrt{1 - e _ {\text{wgs}}^2 \sin^2\phi}$. |
| $\mathbf{X} _ i = (X _ i, Y _ i, Z _ i)^\top$ | `raw_xyz` | $\text{m}$ | 3D Earth-Centered Earth-Fixed (ECEF) position of ASV $i$ on the WGS 84 sea-level surface $(h _ {\text{ellip}} = 0)$. |
| $\mathbf{X} _ {\text{sea},i,k}$ | `ecef_sea` | $\text{m}$ | Period-averaged ASV ECEF position re-projected onto the sea-level WGS 84 ellipsoid $(h _ {\text{ellip}} = 0)$. |
| $\mathbf{R} _ {\text{enu}}(\phi _ 0, \lambda _ 0)$ | `enu_rotation_matrix` | $1$ | $3 \times 3$ orthonormal rotation matrix from ECEF displacements to local East-North-Up (ENU). |
| $\mathbf{p} _ i = (x _ i, y _ i)^\top$ | `xy_m` | $\text{m}$ | 2D local metric coordinates of ASV $i$ (where $x$ = East, $y$ = North). |
| $\mathbf{P}$ | `xy_m` | $\text{m}$ | $N _ {\text{tot}} \times 2$ matrix whose rows are the local EN coordinate vectors $\mathbf{p} _ i^\top$ for all valid ASVs in period $k$. |
| $\bar{\mathbf{p}}$ | `np.mean(xy_m, axis=0)` | $\text{m}$ | 2D arithmetic centroid $\frac{1}{N _ {\text{tot}}}\sum _ i \mathbf{p} _ i$ of the projected local EN coordinates. |
| $\tilde{\mathbf{P}}$ | `centered` | $\text{m}$ | Mean-centered $N _ {\text{tot}} \times 2$ coordinate matrix $\mathbf{P} - \mathbf{1}\bar{\mathbf{p}}^\top$ used for the collinearity rank test. |
| $L _ e$ | `edge_length_m` | $\text{m}$ | Length of CCW hull edge $e$: $\lVert \mathbf{p} _ {(e+1)\bmod N _ {\text{hull}}} - \mathbf{p} _ e \rVert _ 2$. |
| $L _ {\text{perim}}$ | `hull_perimeter_m` | $\text{m}$ | Total perimeter length $\sum _ e L _ e$ (`hull.area` in 2D `ConvexHull`). |
| $A _ {\text{hull}}$ | `hull_area_m2` | $\text{m}^2$ | Enclosed 2D polygon area (`hull.volume` in 2D `ConvexHull`). |
| $Q _ {\text{iso}}$ | `hull_compactness` | $1$ | Isoperimetric quotient (Polsby-Popper score) $4\pi A _ {\text{hull}} / L _ {\text{perim}}^2 \in (0, 1]$. |
| $\hat{\mathbf{n}} _ e = (n _ {e,x}, n _ {e,y})^\top$ | `(normal_x, normal_y)` | $1$ | Outward-pointing unit normal to CCW edge $e$. |

### 2.3 Wind, Motion, and $\text{CO} _ 2$ Measurements

| Symbol | Code Identifier | Units | Definition |
| :--- | :--- | :--- | :--- |
| $\mathbf{w} _ i = (u _ i, v _ i)^\top$ | `(u_wind, v_wind)` | $\text{m}\thinspace \text{s}^{-1}$ | Period-averaged true horizontal Earth-frame wind velocity vector (flow *toward* direction: $u$ Eastward, $v$ Northward) at ASV $i$. |
| $\bar{\mathbf{w}} _ k = (\bar{u} _ k, \bar{v} _ k)^\top$ | `(mean_wind_u, mean_wind_v)` | $\text{m}\thinspace \text{s}^{-1}$ | Spatial vector mean wind across all $N _ {\text{tot}}$ valid ASVs in period $k$. |
| $\mathbf{w} _ {\text{ext},k}$ | `(u_wind_ext, v_wind_ext)` | $\text{m}\thinspace \text{s}^{-1}$ | Optional external (e.g., satellite/reanalysis) uniform horizontal wind vector for period $k$. |
| $\mathbf{w} _ {e,\text{local}}$ | `(w_loc_u, w_loc_v)` | $\text{m}\thinspace \text{s}^{-1}$ | Local midpoint wind vector $\frac{1}{2}(\mathbf{w} _ {e _ 0} + \mathbf{w} _ {e _ 1})$ on hull edge $e$. |
| $\mathbf{w} _ e$ | `(edge_wind_u, edge_wind_v)` | $\text{m}\thinspace \text{s}^{-1}$ | Effective horizontal wind vector used on hull edge $e$ (selected by `WindMode`). |
| $s _ {\text{asv},i,k}$ | `asv_drift_speed_m_s` | $\text{m}\thinspace \text{s}^{-1}$ | Frame-invariant scalar horizontal ground/drift speed of ASV $i$ between adjacent periods $k - 1$ and $k$ (with per-period maximum `max_asv_drift_speed_m_s`). |
| $\mathbf{w} _ {\text{asv},e}$ | — *(deferred)* | $\text{m}\thinspace \text{s}^{-1}$ | Theoretical horizontal drift velocity vector of hull edge $e$ in a shared ENU frame for moving-boundary Reynolds subtraction (Section 7.2). |
| $s _ i(t),\thinspace \bar{s} _ {i,k}$ | `s_w`, `s_bar` | $\text{m}\thinspace \text{s}^{-1}$ | Instantaneous scalar wind speed $\sqrt{u _ i(t)^2 + v _ i(t)^2}$ and its time-weighted period average on ASV $i$. |
| $s _ {\text{poly},k}$ | `mean_wind_speed_m_s` | $\text{m}\thinspace \text{s}^{-1}$ | Magnitude of the polygon-mean wind vector $\lVert \bar{\mathbf{w}} _ k \rVert _ 2$ in period $k$. |
| $\theta _ {w,k},\thinspace \Delta \theta _ {w,k}$ | `theta_curr`, `wind_dir_delta_deg` | $\text{rad}$ (table: $\text{deg}$) | Wind flow heading angle $\mathrm{atan2}(\bar{v} _ k, \bar{u} _ k) \in (-\pi, \pi]$ (CCW from East) and wrap-safe inter-period shift. |
| $r _ {\text{const},i,k}$ | `wind_constancy` | $1$ | Intra-period wind vector constancy $\lVert \bar{\mathbf{w}} _ {i,k} \rVert _ 2 / \bar{s} _ {i,k} \in [0, 1]$ (1 = steady direction; 0 = complete turning cancellation). |
| $D _ w$ | `wind_divergence_m2_s` | $\text{m}^2\thinspace \text{s}^{-1}$ | Raw discrete horizontal wind divergence around the hull using local per-ASV edge winds $\mathbf{w} _ {e,\text{local}}$. |
| $c _ {i,1},\thinspace c _ {i,2}$ | `co2_1`, `co2_2` | $\text{ppm}$ | Period-averaged dry-air $\text{CO} _ 2$ mole fractions $(\mu\text{mol}\thinspace \text{mol}^{-1})$ from sensors 1 and 2 on ASV $i$. |
| $c _ i$ | `co2_ppm` | $\text{ppm}$ | Reconciled dry-air $\text{CO} _ 2$ mole fraction for ASV $i$. |
| $\delta c _ i$ | `co2_sensor_diff_ppm` | $\text{ppm}$ | Absolute dual-sensor discrepancy $\lvert c _ {i,1} - c _ {i,2} \rvert$ on ASV $i$. |
| $\bar{c} _ e$ | `edge_co2_ppm` | $\text{ppm}$ | Mean dry-air $\text{CO} _ 2$ mole fraction along hull edge $e$. |
| $c _ {\text{ref}}$ | `co2_ref_ppm` | $\text{ppm}$ | Reference hull-mean background $\text{CO} _ 2$ mole fraction subtracted before edge flux multiplication. |
| $\bar{c} _ {\text{box},k}$ | `box_mean_co2_ppm` | $\text{ppm}$ | Spatial mean $\text{CO} _ 2$ mole fraction across all $N _ {\text{tot}}$ valid ASVs in period $k$. |

### 2.4 Atmospheric Thermodynamics & Flux Outputs

| Symbol | Code Identifier | Units | Value / Definition |
| :--- | :--- | :--- | :--- |
| $R _ {\text{gas}}$ | `UNIVERSAL_GAS_CONSTANT` | $\text{J}\thinspace \text{mol}^{-1}\thinspace \text{K}^{-1}$ | $8.314462618$ (CODATA 2018/2022 exact SI value). |
| $M _ {\text{CO} _ 2}$ | `MOLAR_MASS_CO2_KG` | $\text{kg}\thinspace \text{mol}^{-1}$ | $0.0440095$ (IUPAC/NIST molar mass of $\text{CO} _ 2$). |
| $M _ {\text{air}}$ | `MOLAR_MASS_DRY_AIR_KG` | $\text{kg}\thinspace \text{mol}^{-1}$ | $0.0289644$ (U.S. Standard Atmosphere 1976 dry air). |
| $R _ d$ | `DRY_AIR_GAS_CONSTANT` | $\text{J}\thinspace \text{kg}^{-1}\thinspace \text{K}^{-1}$ | $R _ {\text{gas}} / M _ {\text{air}} \approx 287.05796$. |
| $g _ 0$ | `STANDARD_GRAVITY` | $\text{m}\thinspace \text{s}^{-2}$ | $9.80665$ (exact standard gravity). |
| $H _ {\text{MBL}}$ | `mblh_m` | $\text{m}$ | Marine Boundary Layer Height for period $k$ (required positive input). |
| $T _ {\text{air}}$ | `t_air_k` | $\text{K}$ | Near-surface air temperature (optional; default $293.15\text{ K} = 20^\circ\text{C}$). |
| $P _ {\text{atm}}$ | `p_atm_pa` | $\text{Pa}$ | Surface barometric pressure (optional; default $101{,}325.0\text{ Pa}$). |
| $H _ {\text{scale}}$ | `scale_height_m` | $\text{m}$ | Hydrostatic isothermal dry-air scale height $R _ d T _ {\text{air}} / g _ 0$. |
| $H _ {\text{eff}}$ | `effective_mblh_m` | $\text{m}$ | Density-weighted effective MBL column height. |
| $V _ {\text{eff},k}$ | — | $\text{m}^3$ | Density-weighted effective MBL control volume $A _ {\text{hull},k} H _ {\text{eff},k}$. |
| $\kappa _ {\text{CO} _ 2}$ | `co2_mass_per_ppm_kg_m3` | $\text{kg}\thinspace \text{m}^{-3}\thinspace \text{ppm}^{-1}$ | Surface mass concentration of $\text{CO} _ 2$ per $1\text{ ppm}$ dry-air mole fraction. |
| $\gamma _ {\text{unit}}$ | `KG_PER_S_TO_T_PER_HR` | $(\text{tCO} _ 2\thinspace \text{hr}^{-1})/(\text{kg}\thinspace \text{s}^{-1})$ | $3600 / 1000 = 3.6$ (exact). |
| $\Phi _ {\text{edge},e}$ | `edge_outward_flux_tco2_hr` | $\text{tCO} _ 2\thinspace \text{hr}^{-1}$ | Outward lateral $\text{CO} _ 2$ mass flux across edge $e$ (positive = leaving polygon). |
| $\Phi _ {\text{lat}}$ | `lateral_cdrr_tco2_hr` | $\text{tCO} _ 2\thinspace \text{hr}^{-1}$ | Net Carbon Dioxide Removal Rate estimated from horizontal (lateral) perimeter flux alone, before adding column storage (positive = net ocean uptake/removal). |
| $\Phi _ {\text{stor}}$ | `storage_flux_tco2_hr` | $\text{tCO} _ 2\thinspace \text{hr}^{-1}$ | Eulerian column storage contribution to surface CDRR. |
| $\Phi _ {\text{net}}$ | `storage_adjusted_cdrr_tco2_hr` | $\text{tCO} _ 2\thinspace \text{hr}^{-1}$ | Storage-adjusted surface CDRR $(\Phi _ {\text{lat}} + \Phi _ {\text{stor}})$. |
| $\psi _ {\text{lat}},\thinspace \psi _ {\text{net}}$ | `lateral_cdrr_tco2_km2_hr`, `storage_adjusted_cdrr_tco2_km2_hr` | $\text{tCO} _ 2\thinspace \text{km}^{-2}\thinspace \text{hr}^{-1}$ | Areal removal flux densities (removal rate per unit enclosed ocean surface area, i.e., $\Phi$ divided by $A _ {\text{hull}}$ in $\text{km}^2$). |

### 2.5 Configuration & Quality-Assurance Threshold Constants (`ACPFConfig`)

| Symbol | Code Identifier | Units | Default / Definition |
| :--- | :--- | :--- | :--- |
| $\epsilon _ w$ | `MIN_WIND_SPEED_EPS` | $\text{m}\thinspace \text{s}^{-1}$ | $10^{-9}\text{ m}\thinspace \text{s}^{-1}$ zero-wind guard for constancy and heading denominators. |
| $A _ {\min}$ | `min_hull_area_m2` | $\text{m}^2$ | $10^{6}\text{ m}^2$ $(1\text{ km}^2)$ minimum enclosing hull area to reject degenerate hulls. |
| $Q _ {\text{iso,min}}$ | `min_hull_compactness` | $1$ | $0.05$ minimum Polsby-Popper compactness to reject nearly collinear slivers. |
| $\delta _ {\text{CO} _ 2,\max}$ | `max_co2_sensor_diff_ppm` | $\text{ppm}$ | $2.0\text{ ppm}$ dual-sensor discrepancy warning threshold. |
| $r _ {\text{const,min}}$ | `min_wind_constancy` | $1$ | $0.80$ minimum intra-period wind vector constancy before flagging unstable wind. |
| $\Delta \theta _ {w,\max}$ | `max_wind_dir_change_deg` | $\text{deg}$ (math: $\text{rad}$) | $30.0^\circ$ maximum inter-period wind direction shift before flagging unstable wind. |
| $\eta _ {w,\max}$ | `max_wind_speed_rel_change` | $1$ | $0.35$ (35%) maximum relative inter-period wind speed change. |
| $\eta _ {H,\max}$ | `max_mblh_rel_change` | $1$ | $0.25$ (25%) maximum relative inter-period $H _ {\text{MBL}}$ change. |

### 2.6 Platform Kinematics & Boundary-Layer Reference Symbols (Sections 1 & 7)

| Symbol | Units | Definition |
| :--- | :--- | :--- |
| $\mathbf{v} _ {\text{hull}} = (v _ {\text{surge}}, v _ {\text{sway}}, v _ {\text{heave}})^\top$ | $\text{m}\thinspace \text{s}^{-1}$ | Instantaneous 3D translational velocity of the ASV hull center of motion (surge, sway/leeway, heave). |
| $\alpha _ {\text{roll}},\thinspace \alpha _ {\text{pitch}},\thinspace \alpha _ {\text{yaw}}$ | $\text{rad}$ | Monohull sailboat 3D attitude Euler angles: roll/heel, pitch/trim, and yaw/heading. |
| $\boldsymbol{\omega} _ {\text{hull}}$ | $\text{rad}\thinspace \text{s}^{-1}$ | Body-frame 3D angular velocity vector of the ASV hull measured by onboard AHRS/IMU. |
| $\mathbf{r} _ {\text{mast}}$ | $\text{m}$ | Body-frame lever-arm vector from hull center of rotation to masthead anemometer. |
| $\mathbf{R} _ {\text{body}\to\text{enu}}$ | $1$ | $3 \times 3$ attitude rotation matrix mapping tilted ASV body vectors to local Earth horizontal/vertical ENU axes. |
| $\mathbf{w} _ {\text{app}}$ | $\text{m}\thinspace \text{s}^{-1}$ | Raw apparent wind velocity vector measured in the moving, tilted masthead sensor frame. |
| $z _ {\text{anem}},\thinspace z _ {\text{int}}$ | $\text{m}$ | Heights of the ASV anemometer and $\text{CO} _ 2$ gas intake above mean sea level (roughly $0.5\text{–}1.5\text{ m}$ on micro-ASVs). |
| $z _ 0,\thinspace u _ \ast,\thinspace w _ \ast,\thinspace \kappa _ {\text{vk}}$ | $\text{m}$, $\text{m}\thinspace \text{s}^{-1}$, $\text{m}\thinspace \text{s}^{-1}$, $1$ | Sea-surface aerodynamic roughness length, friction velocity, convective Deardorff velocity scale, and von Kármán constant $(\approx 0.40)$. |
| $\beta _ {\text{ek}}$ | $\text{rad}$ (or $\text{deg}$) | Ekman wind directional turning angle between surface anemometer height $z _ {\text{anem}}$ and bulk MBL transport. |
| $c _ {\text{free}},\thinspace w _ {\text{ent}}$ | $\text{ppm}$, $\text{m}\thinspace \text{s}^{-1}$ | Free-tropospheric $\text{CO} _ 2$ mole fraction above $H _ {\text{MBL}}$ and top-of-MBL entrainment velocity. |
| $c _ {p,d},\thinspace \Gamma _ d$ | $\text{J}\thinspace \text{kg}^{-1}\thinspace \text{K}^{-1}$, $\text{K}\thinspace \text{m}^{-1}$ | Isobaric specific heat of dry air $(\approx 1004.67)$ and dry-adiabatic lapse rate $\Gamma _ d = g _ 0 / c _ {p,d} \approx 9.76 \times 10^{-3}\text{ K}\thinspace \text{m}^{-1}$. |
| $e _ v$ | $\text{Pa}$ | Partial pressure of atmospheric water vapor. |
| $K _ h,\thinspace \mathrm{Pe}$ | $\text{m}^2\thinspace \text{s}^{-1}$, $1$ | Horizontal turbulent eddy diffusivity and advective Péclet number $\mathrm{Pe} = s _ {\text{poly}} D _ {\text{eddy}} / K _ h$. |

---

## 3. Geodetic Coordinate Transformations (`geodesy.py`)

### 3.1 Geodetic $(\phi, \lambda)$ to 3D WGS 84 ECEF

For sea-surface ASVs $(h _ {\text{ellip}} = 0)$, geodetic latitude $\phi$ and longitude $\lambda$ map to 3D ECEF coordinates $\mathbf{X} = (X, Y, Z)^\top$ via:

$$
\nu(\phi) = \frac{a _ {\text{wgs}}}{\sqrt{1 - e _ {\text{wgs}}^2 \sin^2\phi}}
$$

$$
X = \nu(\phi)\cos\phi\cos\lambda, \qquad Y = \nu(\phi)\cos\phi\sin\lambda, \qquad Z = \nu(\phi)(1 - e _ {\text{wgs}}^2)\sin\phi
$$

Interpolating ASV positions in 3D ECEF (Stage 1) and computing the centroid in 3D ECEF (Stage 2) avoids all $\pm 180^\circ$ International Date Line and polar discontinuities.

### 3.2 Inverse ECEF to Geodetic Origin $(\phi _ 0, \lambda _ 0)$

Given $N _ {\text{tot}}$ ASV ECEF vectors $\lbrace \mathbf{X} _ i \rbrace$, form the 3D arithmetic centroid $\bar{\mathbf{X}} = (\bar{X}, \bar{Y}, \bar{Z})^\top = \frac{1}{N _ {\text{tot}}}\sum _ i \mathbf{X} _ i$ (guarding against antipodal configurations with $\lVert \bar{\mathbf{X}} \rVert _ 2 \ge 1\text{ m}$). Convert $\bar{\mathbf{X}}$ to reference geodetic coordinates $(\phi _ 0, \lambda _ 0)$ using Bowring's closed-form parametric-latitude starter $\zeta _ {\text{bow}}$ followed by two exact ellipsoidal fixed-point iterations:

$$
r _ {\text{xy}} = \sqrt{\bar{X}^2 + \bar{Y}^2}, \qquad \zeta _ {\text{bow}} = \mathrm{atan2}(a _ {\text{wgs}}\thinspace \bar{Z},\thinspace b _ {\text{wgs}}\thinspace r _ {\text{xy}})
$$

$$
\phi^{(0)} = \mathrm{atan2}\negthinspace\left(\bar{Z} + e _ {\text{wgs}}^{\prime 2}\thinspace b _ {\text{wgs}} \sin^3\zeta _ {\text{bow}},\thinspace r _ {\text{xy}} - e _ {\text{wgs}}^2\thinspace a _ {\text{wgs}} \cos^3\zeta _ {\text{bow}}\right), \qquad \lambda _ 0 = \mathrm{atan2}(\bar{Y},\thinspace \bar{X})
$$

$$
\phi^{(m+1)} = \mathrm{atan2}\negthinspace\left(\bar{Z} + e _ {\text{wgs}}^2\thinspace \nu(\phi^{(m)}) \sin\phi^{(m)},\thinspace r _ {\text{xy}}\right), \qquad m \in \lbrace 0, 1 \rbrace, \qquad \phi _ 0 = \phi^{(2)}
$$

Finally, project the tangent-plane origin back onto the sea-level ellipsoid surface via $\mathbf{X} _ 0 = \mathbf{X}(\phi _ 0, \lambda _ 0)$ from Section 3.1.

- **Exactness for interior chord centroids**: The 3D chord centroid $\bar{\mathbf{X}}$ of ASVs distributed around a $100\text{ km}$ radius circle lies $h _ {\text{ellip}} \approx -R _ {\text{eddy}}^2 / (2 a _ {\text{wgs}}) \approx -784\text{ m}$ below the sea-level ellipsoid surface. Because $r _ {\text{xy}} = (\nu(\phi) + h _ {\text{ellip}})\cos\phi$ and $\bar{Z} + e _ {\text{wgs}}^2 \nu(\phi)\sin\phi = (\nu(\phi) + h _ {\text{ellip}})\sin\phi$ hold identically for any ellipsoidal height $h _ {\text{ellip}}$, the fixed-point map above recovers the exact ellipsoidal-normal latitude $\phi _ 0$ to $< 10^{-12}\text{ deg}$ on both surface and shallow-interior points.

### 3.3 ECEF to Local East-North-Up (ENU) Tangent Plane

Each ASV displacement $\Delta \mathbf{X} _ i = \mathbf{X} _ i - \mathbf{X} _ 0$ is rotated into the local ENU frame:

$$
\begin{bmatrix}
x _ i \\
y _ i \\
z _ {\text{enu},i}
\end{bmatrix}
= \mathbf{R} _ {\text{enu}}(\phi _ 0, \lambda _ 0)\thinspace \Delta \mathbf{X} _ i =
\begin{bmatrix}
-\sin\lambda _ 0 & \cos\lambda _ 0 & 0 \\
-\sin\phi _ 0\cos\lambda _ 0 & -\sin\phi _ 0\sin\lambda _ 0 & \cos\phi _ 0 \\
\cos\phi _ 0\cos\lambda _ 0 & \cos\phi _ 0\sin\lambda _ 0 & \sin\phi _ 0
\end{bmatrix}
\begin{bmatrix}
X _ i - X _ 0 \\
Y _ i - Y _ 0 \\
Z _ i - Z _ 0
\end{bmatrix}
$$

We take the horizontal components $\mathbf{p} _ i = (x _ i, y _ i)^\top$ in meters for 2D convex-hull geometry. Over a $200\text{ km}$ eddy diameter, flat tangent-plane horizontal distortion is $< 0.02$% (well below wind and $H _ {\text{MBL}}$ uncertainties).

---

## 4. Stage 1: Asynchronous Telemetry Alignment & Resampling (`resample.py`)

### 4.1 Pluggable Time-Weighted Interval Integral

ASVs transmit asynchronously and at irregular intervals. For each ASV $i$ and each scalar channel $q(t) \in \lbrace X(t), Y(t), Z(t), u(t), v(t), s(t), c _ 1(t), c _ 2(t) \rbrace$ (after dropping non-finite samples and sorting by ascending timestamp $t$, shifting the internal spline time origin to $t _ {\text{obs},0}$ for numerical conditioning):

1. **Duplicate timestamps**: Any exact duplicate timestamps for the same ASV channel are averaged before fitting the interpolant.
2. **Pluggable interpolant $\hat{q}(t)$** selected by `InterpolationMethod`:
   - `LINEAR` (default): piecewise-linear spline via `scipy.interpolate.make_interp_spline(t_obs, q_obs, k=1)`.
   - `PCHIP`: shape-preserving monotonicity-guaranteed cubic Hermite spline via `scipy.interpolate.PchipInterpolator(t_obs, q_obs, extrapolate=False)` (strictly zero overshoot).
   - `AKIMA`: outlier-resistant $C^1$ local cubic spline via `scipy.interpolate.Akima1DInterpolator(t_obs, q_obs, extrapolate=False)` (requires $\ge 5$ samples; falls back to `PCHIP` for $3\text{–}4$ samples or `LINEAR` for $2$ samples).
3. **Time-weighted period average** over period $k = [t _ k,\thinspace t _ k + \Delta t)$:

$$
\bar{q} _ {i,k} = \frac{1}{\Delta t} \int _ {t _ k}^{t _ k + \Delta t} \hat{q} _ i(t)\thinspace dt
$$

4. **Sea-level ellipsoid re-projection of averaged positions**: Converting $(\bar{X} _ {i,k}, \bar{Y} _ {i,k}, \bar{Z} _ {i,k})$ via Section 3.2 gives period-averaged geodetic $(\bar{\phi} _ {i,k}, \bar{\lambda} _ {i,k})$, which are re-projected via Section 3.1 onto the sea-level WGS 84 surface $\mathbf{X} _ {\text{sea},i,k} = \mathbf{X}(\bar{\phi} _ {i,k}, \bar{\lambda} _ {i,k})$ so downstream ECEF coordinates lie strictly on $h _ {\text{ellip}} = 0$.

This unified integral simultaneously:

- Time-weight-averages dense sub-hourly observations (canceling high-frequency sailboat turning/bobbing oscillations without clustered-sample bias).
- Smoothly bridges asynchronous or slightly sparser observations via the exact same `.integrate(t_k, t_k + Δt)` interface.
- Reproduces constants $q(t) = a$ and linear ramps $q(t) = a + b t$ exactly—yielding $a + b(t _ k + \Delta t / 2)$—for both `LINEAR` and `PCHIP`.
- *Implementation note on spline span*: `build_interpolator` fits `PCHIP` or `AKIMA` across all finite timestamps of a channel before masking out gapped periods (Section 4.2); under `LINEAR` each interval depends strictly on its immediate neighbors, whereas cubic derivative estimates at an observation immediately bordering a $> \Delta t _ {\text{gap,max}}$ outage weakly see the across-gap jump.

### 4.2 No-Extrapolation and Maximum Gap Guard

A period $[t _ k,\thinspace t _ k + \Delta t)$ is valid for channel $q$ on ASV $i$ **if and only if**:

1. The period lies within the channel's finite observed span: $t _ {\text{obs},0} \le t _ k$ and $t _ k + \Delta t \le t _ {\text{obs},\text{last}}$ (never extrapolate).
2. Every consecutive raw sample interval $[t _ m,\thinspace t _ {m+1}]$ having **positive-duration overlap** with the open period interior $(t _ k,\thinspace t _ k + \Delta t)$—that is, satisfying $t _ m < t _ k + \Delta t$ and $t _ {m+1} > t _ k$—satisfies $t _ {m+1} - t _ m \le \Delta t _ {\text{gap,max}}$.

- *Boundary-contact behavior*: Testing overlap against the open interior $(t _ k,\thinspace t _ k + \Delta t)$ rather than half-open $[t _ k,\thinspace t _ k + \Delta t)$ ensures that a long telemetry outage ending right at $t _ {m+1} = t _ k$ does not invalidate period $[t _ k,\thinspace t _ k + \Delta t)$ once valid sampling resumes at $t _ k$.
- *Channel omission rules*: Position requires both `latitude` and `longitude` finite at the same raw timestamps; wind requires both `u_wind` and `v_wind` finite at the same raw timestamps. If a period fails validity for position, wind, or *both* `co2_1` and `co2_2`, that ASV is omitted from period $k$ rather than fabricating data across an outage. (If only one of `co2_1` or `co2_2` passes, the ASV remains valid and triggers the dual-sensor discrepancy flag in Stage 2.)

### 4.3 Intra-Period Sailboat Wind Constancy & Frame-Invariant Drift Speed Diagnostics

- **Intra-period wind vector constancy** (measuring sub-hourly sailboat turning/yaw noise and intra-hour wind shifts):
  For the raw wind speed channel $s _ i(t) = \sqrt{u _ i(t)^2 + v _ i(t)^2}$, compute the time-weighted scalar speed mean $\bar{s} _ {i,k} = \frac{1}{\Delta t}\int _ {t _ k}^{t _ k + \Delta t} \hat{s} _ i(t)\thinspace dt$ and compare it to the magnitude of the period-averaged vector wind $\bar{\mathbf{w}} _ {i,k} = (\bar{u} _ {i,k}, \bar{v} _ {i,k})^\top$ (clamped to $[0, 1]$ against floating-point rounding):

$$
r _ {\text{const},i,k} = \begin{cases}
\min\negthinspace\left(1.0,\thinspace \dfrac{\lVert \bar{\mathbf{w}} _ {i,k} \rVert _ 2}{\bar{s} _ {i,k}}\right), & \bar{s} _ {i,k} > \epsilon _ w \\
1.0, & \bar{s} _ {i,k} \le \epsilon _ w
\end{cases}
$$

  where $r _ {\text{const},i,k} \in [0, 1]$ (with $\epsilon _ w = 10^{-9}\text{ m}\thinspace \text{s}^{-1}$). Values significantly below $1$ indicate high-frequency turning oscillation or rapid wind-direction shifts within the hour.

- **Frame-invariant ASV drift speed** (for moving vs. station-keeping sailboats):
  Between consecutive grid periods $k - 1$ and $k$, scalar ASV horizontal drift speed (`asv_drift_speed_m_s`, summarized per period as `max_asv_drift_speed_m_s`) is computed from the 3D sea-level ECEF chord displacement:

$$
s _ {\text{asv},i,k} = \begin{cases}
\dfrac{\lVert \mathbf{X} _ {\text{sea},i,k} - \mathbf{X} _ {\text{sea},i,k-1} \rVert _ 2}{\Delta t}, & t _ k - t _ {k-1} = \Delta t \text{ and positions valid at } k - 1,\thinspace k \\
\text{NaN}, & \text{otherwise}
\end{cases}
$$

  *Why 3D ECEF chord distance is used instead of* $\mathbf{p} _ {i,k} - \mathbf{p} _ {i,k-1}$: In Stage 2, the local ENU tangent-plane origin $\mathbf{X} _ {0,k}$ is recomputed each period from that period's valid ASV subset. Differencing $\mathbf{p} _ {i,k} - \mathbf{p} _ {i,k-1}$ across distinct ENU origins would inject multi-kilometer origin-shift jumps whenever the array drifts or a single ASV drops out. The 3D ECEF chord norm is strictly frame-invariant and agrees with ellipsoidal geodesic speed to $< 10^{-6}$ relative error over hourly ASV displacements. (When 2D drift velocity components $\mathbf{w} _ {\text{asv},e}$ are added for moving-boundary Reynolds corrections in Section 7.2, both $\mathbf{X} _ {\text{sea},i,k-1}$ and $\mathbf{X} _ {\text{sea},i,k}$ must be rotated into a *shared* midpoint ENU frame.)

### 4.4 MBLH & Meteorological Alignment

The meteorological table (`timestamp`, `mblh_m`, optional `t_air_k`, `p_atm_pa`, `u_wind_ext`, `v_wind_ext`) is aligned onto the $[t _ k,\thinspace t _ k + \Delta t)$ grid as follows:

- **Direct grid match**: If all `met_df` timestamps already fall on exact integer multiples of $\Delta t$ relative to $t _ 0$ and cover every requested `period_start` (averaging any duplicate timestamps), values are joined directly without spline smoothing.
- **Interval integration**: Otherwise, every meteorological column is resampled via `interval_average_channel` using the configured `InterpolationMethod` and $\Delta t _ {\text{gap,max}}$ guard. Missing optional `t_air_k` or `p_atm_pa` values fall back to `default_t_air_k` $(293.15\text{ K})$ and `default_p_atm_pa` $(101{,}325.0\text{ Pa})$ in Stage 2.

---

## 5. Stage 2: Per-Period Convex-Hull Perimeter Flux (`flux.py`)

### 5.1 Dual-Sensor $\text{CO} _ 2$ Reconciliation

For each valid ASV $i$ in period $k$:

$$
c _ i = \begin{cases}
\dfrac{c _ {i,1} + c _ {i,2}}{2}, & \text{both } c _ {i,1},\thinspace c _ {i,2} \text{ finite} \\
c _ {i,1}, & c _ {i,2} \text{ missing/NaN} \\
c _ {i,2}, & c _ {i,1} \text{ missing/NaN}
\end{cases}
$$

$$
\delta c _ i = \begin{cases}
\lvert c _ {i,1} - c _ {i,2} \rvert, & \text{both finite} \\
+\infty \text{ (flagged as single-sensor)}, & \text{one sensor missing}
\end{cases}
$$

An ASV is flagged for sensor discrepancy (`co2_sensor_flagged = True`) if one sensor is missing or $\delta c _ i > \delta _ {\text{CO} _ 2,\max}$. Flagged ASVs remain in the hull so geometry is preserved, while elevating the period's `ErrorBar` classification.

### 5.2 Convex Hull Construction, Canonical Ordering, and Degeneracy Checks

Given $N _ {\text{tot}}$ valid ASVs projected to local EN coordinates $\lbrace \mathbf{p} _ i \rbrace$:

1. **Input & count checks**:
   - If $H _ {\text{MBL}} \le 0$ or $H _ {\text{MBL}}$ is NaN, or if `WindMode.EXTERNAL` is selected with non-finite $\mathbf{w} _ {\text{ext},k}$, or if $N _ {\text{tot}} < 2$: return `NaN` flux with `ErrorBar.INSUFFICIENT_ASVS`.
   - If $N _ {\text{tot}} = 2$: return `NaN` flux with `ErrorBar.TWO_ASV_EXTRAPOLATED` (extrapolation for $N = 2$ deferred).
2. **Degeneracy check** (for $N _ {\text{tot}} \ge 3$):
   - Compute centered points $\tilde{\mathbf{P}} = \mathbf{P} - \mathbf{1}\bar{\mathbf{p}}^\top$. If $\mathrm{rank}(\tilde{\mathbf{P}}) < 2$ or `scipy.spatial.ConvexHull(P)` raises `QhullError` (never use `"QJ"` random joggle), classify as `ErrorBar.TWO_ASV_EXTRAPOLATED` with `NaN` flux.
   - Extract `hull = ConvexHull(P)`:
     - $A _ {\text{hull}} = \text{hull.volume}$ $(\text{m}^2)$
     - $L _ {\text{perim}} = \text{hull.area}$ $(\text{m})$
     - $Q _ {\text{iso}} = \dfrac{4\pi A _ {\text{hull}}}{L _ {\text{perim}}^2}$
   - If $A _ {\text{hull}} < A _ {\min}$ or $Q _ {\text{iso}} < Q _ {\text{iso,min}}$, the array forms a degenerate sliver without an enclosing 2D perimeter; classify as `ErrorBar.TWO_ASV_EXTRAPOLATED` with `NaN` flux.
3. **Canonical CCW rotation**:
   - `hull.vertices` in 2D SciPy are guaranteed counterclockwise (CCW).
   - Find index $m$ in `hull.vertices` whose corresponding `asv_id` is **alphabetically smallest** (e.g., `"Oshen1"` before `"Oshen2"`), and cyclically shift `hull.vertices` so that vertex $m$ is at position $0$.
4. **Interior ASVs** $(N _ {\text{hull}} < N _ {\text{tot}})$:
   - Only the $N _ {\text{hull}}$ boundary vertices form edges for the line integral and hull-mean $c _ {\text{ref}}$.
   - All $N _ {\text{tot}}$ valid ASVs contribute to $\bar{\mathbf{w}} _ k$, $\bar{c} _ {\text{box},k}$, `wind_constancy_min`, `max_asv_drift_speed_m_s`, and dual-sensor QA diagnostics.

### 5.3 Edge Lengths and Outward Unit Normals

For each CCW edge $e \in \lbrace 0, \dots, N _ {\text{hull}} - 1 \rbrace$ from $\mathbf{p} _ {e _ 0}$ to $\mathbf{p} _ {e _ 1}$ (where $e _ 1 = (e + 1) \bmod N _ {\text{hull}}$):

$$
\Delta x _ e = x _ {e _ 1} - x _ {e _ 0}, \qquad \Delta y _ e = y _ {e _ 1} - y _ {e _ 0}, \qquad L _ e = \sqrt{\Delta x _ e^2 + \Delta y _ e^2}
$$

For a CCW polygon, rotating the tangent vector $(\Delta x _ e, \Delta y _ e)^\top$ by $-90^\circ$ (to the right) yields the **outward-pointing unit normal**:

$$
\hat{\mathbf{n}} _ e = \frac{1}{L _ e}\begin{bmatrix}
\Delta y _ e \\
-\Delta x _ e
\end{bmatrix}
$$

Geometric closure identity (exact to machine precision for any closed polygon):

$$
\sum _ {e=0}^{N _ {\text{hull}}-1} L _ e\thinspace \hat{\mathbf{n}} _ e = \mathbf{0}
$$

### 5.4 Wind Mode, Background Subtraction, and Divergence Diagnostic

Let the local per-ASV edge wind be $\mathbf{w} _ {e,\text{local}} = \frac{1}{2}(\mathbf{w} _ {e _ 0} + \mathbf{w} _ {e _ 1})$. The **raw discrete horizontal wind divergence diagnostic** is always computed (even in uniform wind mode) to detect individual sailboat anemometer tilt or heading biases:

$$
D _ w = \sum _ {e=0}^{N _ {\text{hull}}-1} (\mathbf{w} _ {e,\text{local}} \cdot \hat{\mathbf{n}} _ e)\thinspace L _ e \qquad [\text{m}^2\thinspace \text{s}^{-1}]
$$

The effective edge wind $\mathbf{w} _ e$ used in the flux integral depends on `WindMode`:

- `UNIFORM_MEAN` (default): $\mathbf{w} _ e = \bar{\mathbf{w}} _ k = \frac{1}{N _ {\text{tot}}}\sum _ {i=0}^{N _ {\text{tot}}-1} \mathbf{w} _ i$. By the geometric closure identity, $\sum _ e (\bar{\mathbf{w}} _ k \cdot \hat{\mathbf{n}} _ e) L _ e = 0$ identically, completely eliminating anemometer divergence error on the $\sim 420\text{ ppm}$ background.
- `EXTERNAL`: $\mathbf{w} _ e = \mathbf{w} _ {\text{ext},k}$ (e.g., satellite or reanalysis boundary-layer wind; also strictly zero divergence).
- `PER_ASV`: $\mathbf{w} _ e = \mathbf{w} _ {e,\text{local}}$ (retains spatial wind shear across the eddy; relies on $c _ {\text{ref}}$ subtraction below to suppress the $c _ {\text{ref}} D _ w$ background-divergence error).

For every edge $e$, compute edge-mean $\text{CO} _ 2$ and subtract the hull-mean reference background $c _ {\text{ref}}$:

$$
\bar{c} _ e = \frac{c _ {e _ 0} + c _ {e _ 1}}{2}, \qquad c _ {\text{ref}} = \frac{1}{N _ {\text{hull}}}\sum _ {j=0}^{N _ {\text{hull}}-1} c _ j
$$

- *Analytical & numerical behavior*: Under uniform wind $(\mathbf{w} _ e = \bar{\mathbf{w}} _ k \text{ or } \mathbf{w} _ {\text{ext},k})$, subtracting $c _ {\text{ref}}$ leaves the exact integral unchanged analytically while eliminating catastrophic floating-point cancellation on $\sim 420\text{ ppm}$ numbers. Under `PER_ASV` wind, subtracting $c _ {\text{ref}}$ removes the spurious $c _ {\text{ref}} D _ w$ mass-imbalance term (implicitly assuming compensating vertical entrainment/subsidence carries concentration $c _ {\text{ref}}$).
- *Current implementation notes*:
  1. Even when `WindMode.EXTERNAL` is active, Stage 1 and Stage 2 currently require finite per-ASV `(u_wind, v_wind)` to retain an ASV so local diagnostics (namely $D _ w$, $r _ {\text{const},i,k}$, and $\bar{\mathbf{w}} _ k$) are always populated (relaxing this when using external wind as an anemometer-failure fallback is tracked in Section 7.1).
  2. Both $\bar{\mathbf{w}} _ k$ and $c _ {\text{ref}}$ use unweighted ASV counts rather than perimeter-arclength weights (Section 7.1).

### 5.5 Hydrostatic Column Density Scaling & Flux Conversion

1. **Surface $\text{CO} _ 2$ mass concentration per $1\text{ ppm}$ dry-air mole fraction** (ideal gas law):

$$
\kappa _ {\text{CO} _ 2} = 10^{-6} \cdot \frac{P _ {\text{atm}}\thinspace M _ {\text{CO} _ 2}}{R _ {\text{gas}}\thinspace T _ {\text{air}}} \qquad [\text{kg}\thinspace \text{m}^{-3}\thinspace \text{ppm}^{-1}]
$$

2. **Hydrostatic barometric effective column height** across $H _ {\text{MBL}}$ (assuming a vertically well-mixed dry-air mole fraction $c$ through the MBL and isothermal hydrostatic exponential density decay with scale height $H _ {\text{scale}}$):

$$
H _ {\text{scale}} = \frac{R _ d\thinspace T _ {\text{air}}}{g _ 0}, \qquad H _ {\text{eff}} = \int _ 0^{H _ {\text{MBL}}} e^{-z / H _ {\text{scale}}}\thinspace dz = H _ {\text{scale}}\left(1 - \exp\negthinspace\left(-\frac{H _ {\text{MBL}}}{H _ {\text{scale}}}\right)\right)
$$

   Note: At $T _ {\text{air}} = 293.15\text{ K}$ and $H _ {\text{MBL}} = 1000\text{ m}$, $H _ {\text{scale}} \approx 8581\text{ m}$ and $H _ {\text{eff}} \approx 943.9\text{ m}$, correcting the $\approx 5.6$% constant-density overestimate (the residual $\approx 1.7$% adiabatic lapse-rate adjustment is detailed in Section 7.2).

3. **Per-edge outward $\text{CO} _ 2$ mass flux** (in $\text{tCO} _ 2\thinspace \text{hr}^{-1}$, positive = leaving polygon):

$$
\Phi _ {\text{edge},e} = \gamma _ {\text{unit}} \cdot \kappa _ {\text{CO} _ 2} \cdot H _ {\text{eff}} \cdot (\bar{c} _ e - c _ {\text{ref}}) \cdot (\mathbf{w} _ e \cdot \hat{\mathbf{n}} _ e) \cdot L _ e
$$

4. **Net lateral Carbon Dioxide Removal Rate (CDRR)** (in $\text{tCO} _ 2\thinspace \text{hr}^{-1}$, **positive = net ocean removal/uptake**)—the net removal rate estimated solely from horizontal (lateral) flow across the perimeter walls, before adding the Stage 3 column storage correction $\Phi _ {\text{stor}}$:

$$
\Phi _ {\text{lat}} = -\sum _ {e=0}^{N _ {\text{hull}}-1} \Phi _ {\text{edge},e}
$$

5. **Areal removal flux density** $(\text{tCO} _ 2\thinspace \text{km}^{-2}\thinspace \text{hr}^{-1})$—the removal rate per unit of enclosed ocean surface area (normalizing $\Phi _ {\text{lat}}$ by $A _ {\text{hull}}$ in $\text{km}^2$):

$$
\psi _ {\text{lat}} = \frac{\Phi _ {\text{lat}}}{A _ {\text{hull}} \times 10^{-6}}
$$

---

## 6. Stage 3: Multi-Period Continuity, Storage Term & Quality Classification (`pipeline.py`)

### 6.1 Column Storage Term & Storage-Adjusted CDRR

Across a $\sim 200\text{ km}$ eddy at $5\text{–}10\text{ m}\thinspace \text{s}^{-1}$ wind, an air mass takes $6\text{–}13\text{ hours}$ to transit from the upwind to downwind perimeter. Ignoring top-of-MBL entrainment and holding column air mass quasi-steady over step $k$, integral mass conservation over effective volume $V _ {\text{eff},k} = A _ {\text{hull},k} H _ {\text{eff},k}$ gives:

$$
\Phi _ {\text{net},k} = \Phi _ {\text{lat},k} + \Phi _ {\text{stor},k}, \qquad \psi _ {\text{net},k} = \frac{\Phi _ {\text{net},k}}{A _ {\text{hull},k} \times 10^{-6}}
$$

$$
\Phi _ {\text{stor},k} = -\gamma _ {\text{unit}} \cdot \kappa _ {\text{CO} _ 2,k} \cdot A _ {\text{hull},k} \cdot H _ {\text{eff},k} \cdot \left(\frac{\Delta \bar{c} _ {\text{box}}}{\Delta t}\right) _ k
$$

where $\bar{c} _ {\text{box},k} = \frac{1}{N _ {\text{tot},k}}\sum _ {i=0}^{N _ {\text{tot},k}-1} c _ {i,k}$ and a period $k$ is storage-eligible only when $\Phi _ {\text{lat},k}$ and $\bar{c} _ {\text{box},k}$ are both finite. Within contiguous runs of storage-eligible periods separated by exact step $\Delta t$, the discrete time derivative uses a second-order centered difference in run interiors, first-order one-sided differences at run boundaries, and `NaN` for isolated single valid periods:

$$
\left(\frac{\Delta \bar{c} _ {\text{box}}}{\Delta t}\right) _ k = \begin{cases}
\dfrac{\bar{c} _ {\text{box},k+1} - \bar{c} _ {\text{box},k-1}}{2\thinspace \Delta t}, & \text{periods } k - 1 \text{ and } k + 1 \text{ adjacent } (\Delta t) \text{ and flux-valid} \\
\dfrac{\bar{c} _ {\text{box},k+1} - \bar{c} _ {\text{box},k}}{\Delta t}, & \text{start of contiguous valid run } (k + 1 \text{ adjacent and valid, } k - 1 \text{ not}) \\
\dfrac{\bar{c} _ {\text{box},k} - \bar{c} _ {\text{box},k-1}}{\Delta t}, & \text{end of contiguous valid run } (k - 1 \text{ adjacent and valid, } k + 1 \text{ not}) \\
\text{NaN}, & \text{isolated valid period or invalid period } k
\end{cases}
$$

When a synoptic front raises background $\text{CO} _ 2$ entering the upwind boundary (yielding $\Phi _ {\text{lat}} > 0$ transiently), $\Delta \bar{c} _ {\text{box}}/\Delta t > 0$ yields $\Phi _ {\text{stor}} < 0$, offsetting the transient lateral spike.

- *Active-subset sensitivity note*: Because $\bar{c} _ {\text{box},k}$ currently averages over whichever $N _ {\text{tot},k}$ ASVs are valid in period $k$, an ASV dropping out or returning between $k - 1$ and $k + 1$ can shift $\bar{c} _ {\text{box}}$ via spatial gradient aliasing (tracked in Section 7.1 for common-subset differencing and Voronoi area weighting).

### 6.2 Multi-Period Trailing-Window Aggregation $(\tau _ {\text{win}})$

For each period timestamp $t _ k$, `summarize_window` evaluates the trailing half-open window $(t _ k - \tau _ {\text{win}},\thinspace t _ k]$ against a chosen maximum severity threshold $E _ {\max}$ (`max_error_bar`, default `ErrorBar.UNSTABLE_WIND_OR_MBLH`). Define two index subsets within $(t _ k - \tau _ {\text{win}},\thinspace t _ k]$:

- $\mathcal{K} _ {\text{valid}} = \lbrace m : \text{error\_bar} _ m \le E _ {\max} \text{ and } \Phi _ {\text{lat},m} \text{ finite} \rbrace$ (reported as `n_periods_valid`).
- $\mathcal{K} _ {\text{net}} = \lbrace m \in \mathcal{K} _ {\text{valid}} : \Phi _ {\text{stor},m} \text{ finite} \rbrace \subseteq \mathcal{K} _ {\text{valid}}$ (excludes isolated single valid periods where $\Phi _ {\text{stor},m}$ is `NaN`).

Window-mean lateral, storage, and storage-adjusted removal rates are computed over their respective finite valid subsets (returning `NaN` when the subset is empty), while `worst_error_bar` reports the maximum `ErrorBar` across *all* `n_periods_total` rows in $(t _ k - \tau _ {\text{win}},\thinspace t _ k]$:

$$
\overline{\Phi} _ {\text{lat}}(\tau _ {\text{win}}) = \frac{1}{\lvert \mathcal{K} _ {\text{valid}} \rvert} \sum _ {m \in \mathcal{K} _ {\text{valid}}} \Phi _ {\text{lat},m}, \qquad \overline{\Phi} _ {\text{net}}(\tau _ {\text{win}}) = \frac{1}{\lvert \mathcal{K} _ {\text{net}} \rvert} \sum _ {m \in \mathcal{K} _ {\text{net}}} \Phi _ {\text{net},m}
$$

- *Additivity & telescoping conditions*: When no isolated single valid periods occur inside the window $(\mathcal{K} _ {\text{net}} = \mathcal{K} _ {\text{valid}})$, $\overline{\Phi} _ {\text{net}} = \overline{\Phi} _ {\text{lat}} + \overline{\Phi} _ {\text{stor}}$ holds identically; if isolated valid periods exist, $\overline{\Phi} _ {\text{lat}}$ includes them while $\overline{\Phi} _ {\text{stor}}$ and $\overline{\Phi} _ {\text{net}}$ average over $\mathcal{K} _ {\text{net}}$. Over long **contiguous, unfiltered** runs $(\tau _ {\text{win}} \gg \Delta t)$ with quasi-steady column factor $\kappa _ {\text{CO} _ 2,m} A _ {\text{hull},m} H _ {\text{eff},m}$, the discrete storage sum telescopes to boundary terms and decays as $O(1/\tau _ {\text{win}})$; if `ErrorBar` filtering excises intermediate unstable periods (such as a frontal ramp), exact telescoping is broken and residual storage sums should be inspected alongside $\overline{\Phi} _ {\text{lat}}$.

### 6.3 Ordered `ErrorBar` Enumeration & Precedence

Each period receives a single ordered `ErrorBar` category (`StrEnum` backed by Polars `pl.Enum`), ordered from lowest to highest uncertainty. When multiple conditions trigger in period $k$, the **highest-severity** level wins while all underlying numeric diagnostics remain in flat columns:

| Severity | Enum Member | Trigger Condition | Flux Output |
| :---: | :--- | :--- | :--- |
| 0 | `stable` | $N _ {\text{hull}} \ge 3$, valid geometry, dual $\text{CO} _ 2$ sensors agree, and wind & $H _ {\text{MBL}}$ meet all stability thresholds. | Computed |
| 1 | `unstable_wind_or_mblh` | Any of: $\min _ i r _ {\text{const},i,k} < r _ {\text{const,min}}$; inter-period wind direction shift $\lvert \Delta \theta _ {w,k} \rvert > \Delta \theta _ {w,\max}$; relative wind speed change $\lvert \Delta s _ {\text{poly},k} \rvert / s _ {\text{poly},k} > \eta _ {w,\max}$ (where $\Delta s _ {\text{poly},k} = s _ {\text{poly},k} - s _ {\text{poly},k-1}$); or relative MBLH change $\lvert \Delta H _ {\text{MBL},k} \rvert / H _ {\text{MBL},k} > \eta _ {H,\max}$. | Computed |
| 2 | `co2_sensor_discrepancy` | Any valid ASV has one missing $\text{CO} _ 2$ sensor or $\delta c _ i > \delta _ {\text{CO} _ 2,\max}$. | Computed |
| 3 | `two_asv_extrapolated` | $N _ {\text{tot}} = 2$, or $N _ {\text{tot}} \ge 3$ with collinear / degenerate hull (where $A _ {\text{hull}} < A _ {\min}$ or $Q _ {\text{iso}} < Q _ {\text{iso,min}}$). *(Extrapolation algorithm deferred.)* | `NaN` |
| 4 | `insufficient_asvs` | $N _ {\text{tot}} < 2$, non-finite `EXTERNAL` wind, or missing / non-positive $H _ {\text{MBL}}$. | `NaN` |

Inter-period wind direction change uses circular wrap-safe angle difference when periods $k - 1$ and $k$ are adjacent $(t _ k - t _ {k-1} = \Delta t)$ and both $s _ {\text{poly},k-1} > \epsilon _ w$ and $s _ {\text{poly},k} > \epsilon _ w$:

$$
\Delta \theta _ {w,k} = \mathrm{atan2}\negthinspace\left(\sin(\theta _ {w,k} - \theta _ {w,k-1}),\thinspace \cos(\theta _ {w,k} - \theta _ {w,k-1})\right) \in (-\pi, \pi]
$$

- *Implementation notes on Stage 3 stability checks*:
  1. **Run-start periods**: At $k = 0$ (or immediately following a missing grid period where $t _ k - t _ {k-1} \ne \Delta t$), backward inter-period deltas (`wind_dir_delta_deg`, `wind_speed_rel_delta`, `mblh_rel_delta`) are `NaN`, so only intra-period `wind_constancy_min` and dual-sensor checks govern `ErrorBar`.
  2. **Denominator asymmetry**: Relative changes divide by the current period's $s _ {\text{poly},k}$ and $H _ {\text{MBL},k}$, making sharp decelerations or MBL shoaling trigger slightly earlier than accelerations or MBL deepening of identical absolute size.
  3. **ASV wind reference & calm-wind guard**: Inter-period wind stability currently evaluates polygon-mean ASV wind $\bar{\mathbf{w}} _ k$ in all `WindMode` settings using numerical guard $\epsilon _ w = 10^{-9}\text{ m}\thinspace \text{s}^{-1}$ rather than a physical minimum advective wind-speed cutoff (Section 7.1).

---

## 7. Known Simplifications & Deferred Post-Collection Effects

Items below catalog **post-collection mathematical and algorithmic refinements** that can be applied to collected datasets in future pipeline iterations (field operational and hardware design factors are cataloged separately in [measurement.md](measurement.md)). Effects are grouped into **first-order analysis refinements** (potentially $> 5$% of signal or critical in the sub-ppm regime) and **second-order thermodynamic / geometric small effects** (under 3%).

### 7.1 First-Order Post-Collection Analysis Refinements (> 5% or Sub-ppm Critical)

1. **Subset-consistent & spatially weighted polygon and storage estimators (50–700% hourly storage spike elimination)**:
   - Compute $(\Delta \bar{c} _ {\text{box}} / \Delta t) _ k$ across the common ASV intersection reporting in all differenced periods (or via Voronoi / Delaunay spatial interpolation over $A _ {\text{hull}}$) so single-ASV telemetry dropouts cannot alias spatial $\text{CO} _ 2$ gradients into $dc/dt$.
   - Weight $\bar{\mathbf{w}} _ k$ and $c _ {\text{ref}}$ by adjacent perimeter arclength $w _ j = (L _ {\text{prev}(j)} + L _ {\text{next}(j)}) / (2 L _ {\text{perim}})$ rather than equal vertex count $1 / N$ to eliminate azimuthal clustering bias.
2. **Dynamic inter-ASV $\text{CO} _ 2$ baseline calibration model $\hat{b} _ i(t)$ (sub-ppm critical; $0.1\text{ ppm} \approx 870\text{ tCO} _ 2\thinspace \text{hr}^{-1}$)**:
   - Estimate slowly drifting per-ASV calibration offsets $\hat{b} _ i(t)$ post-collection from pre/post co-location raft epochs, unperturbed upwind-arc consistency constraints, and wind-reversal periods, and add a tighter post-calibration differential threshold tier (around $0.2\text{–}0.5\text{ ppm}$) alongside raw $\delta _ {\text{CO} _ 2,\max} = 2.0\text{ ppm}$.
3. **Vertical surface-layer-to-MBL wind & scalar profile scaling (15–35% speed, 10°–25° angle, 5–25% near-sink scalar gradient)**:
   - Map ASV winds measured at $z _ {\text{anem}} \approx 0.5\text{–}1.5\text{ m}$ up to column-mean MBL transport velocity using Monin-Obukhov Similarity Theory with Charnock sea-surface roughness $z _ 0 = \alpha _ {\text{ch}} u _ \ast^2 / g _ 0$ and Ekman layer directional turning $\beta _ {\text{ek}}$ (or blend with `WindMode.EXTERNAL` MBL-integrated reanalysis winds).
   - Apply a convective surface-sublayer scalar profile adjustment when ASV radial standoff from active uptake water is shorter than vertical mixing fetch $L _ {\text{mix}} \sim (1\text{–}3) s _ {\text{poly}} H _ {\text{MBL}} / w _ \ast$.
4. **Spatially varying $H _ {\text{MBL}}(\mathbf{p}, t)$ & top-of-MBL entrainment parameterization (5–20% over warm-core eddies)**:
   - Allow edge-specific effective column heights $H _ {\text{eff},e}$ coupled with dry-air continuity across spatially varying warm-core eddy boundary layers $(\nabla H _ {\text{MBL}} \ne \mathbf{0})$, and parameterize inversion entrainment flux $F _ {\text{top}} \propto w _ {\text{ent}}(c _ {\text{free}} - \bar{c} _ {\text{box}})$ where $w _ {\text{ent}} = \partial H _ {\text{MBL}}/\partial t + \mathbf{w} \cdot \nabla H _ {\text{MBL}} - w _ {\text{sub}}(H _ {\text{MBL}})$ using free-tropospheric reference $c _ {\text{free}}$ (e.g., OCO-2/3 or atmospheric background models).
5. **Azimuthal-gap geometry QA & two-ASV $(N = 2)$ baseline extrapolation**:
   - Reject or downgrade lopsided hulls whose maximum centroid azimuthal gap $\Delta \vartheta _ {\max}$ exceeds $120^\circ\text{–}150^\circ$.
   - Implement the reserved `ErrorBar.TWO_ASV_EXTRAPOLATED` estimator using an explicit eddy cross-wind diameter model, wind-to-chord alignment cutoff, and inflated uncertainty multiplier.
6. **Passing-ship / point-plume spike filtering & AIS trajectory masking (20–200% transient removal)**:
   - Add a pre-Stage-1 median-absolute-deviation / rolling-kurtosis spike filter and optional upwind AIS vessel-plume mask to excise localized exhaust spikes that affect `co2_1` and `co2_2` identically.
7. **Calm-wind Péclet cutoff, symmetric stability ratios, `EXTERNAL` wind fallback & wind-stratified windows**:
   - Enforce a physical minimum wind-speed threshold $(s _ {\text{poly,min}} \approx 1.5\text{–}2.0\text{ m}\thinspace \text{s}^{-1})$ below which advective transport breaks down; normalize Stage 3 relative deltas symmetrically by $\frac{1}{2}(s _ k + s _ {k-1})$ and $\frac{1}{2}(H _ k + H _ {k-1})$; allow ASVs with failed local anemometers to remain valid under `WindMode.EXTERNAL` (evaluating Stage 3 wind stability on $\mathbf{w} _ {\text{ext},k}$); unify $\mathcal{K} _ {\text{valid}}$ and $\mathcal{K} _ {\text{net}}$ handling in `summarize_window`; and support wind-speed-stratified window integration so high-wind dropouts do not bias cumulative uptake $(k _ {\text{gas}} \propto U _ {10}^2)$.
8. **Natural baseline subtraction, quantitative $\pm\text{tCO} _ 2\thinspace \text{hr}^{-1}$ error propagation & satellite maturity provenance**:
   - Subtract pre-fertilization eddy baseline flux $\Phi _ {\text{nat}}$ to isolate mCDR additionality $\Phi _ {\text{mCDR}} = \Phi _ {\text{net}} - \Phi _ {\text{nat}}$.
   - Propagate first-order analytical and Monte Carlo uncertainties $(\sigma _ c,\thinspace \sigma _ w,\thinspace \sigma _ H)$ plus spatial quadrature error into per-hour and per-window $\pm\text{tCO} _ 2\thinspace \text{hr}^{-1}$ confidence intervals.
   - Track satellite/reanalysis data latency tiers (missing vs. near-real-time ERA5T/OCO-2/ASCAT vs. delayed science-grade) in an orthogonal CF/QARTOD provenance column rather than conflating data latency with physical `ErrorBar` stability.

### 7.2 Second-Order & Thermodynamic Small Effects (< 3%)

1. **Adiabatic MBL lapse rate vs. isothermal hydrostatic scale height (~1.7% at $H _ {\text{MBL}} = 1000\text{ m}$)**:
   Section 5.5 integrates an isothermal exponential density profile $e^{-z / H _ {\text{scale}}}$. A convectively well-mixed MBL instead exhibits nearly constant *potential temperature* (so $T(z) = T _ {\text{air}} - \Gamma _ d z$ below cloud base, where $\Gamma _ d = g _ 0 / c _ {p,d} \approx 9.76\text{ K}\thinspace \text{km}^{-1}$), making cooler upper-MBL air slightly denser. By exact hydrostatic balance $(dP / dz = -\rho g _ 0)$, the dry-adiabatic effective column height is:

   $$
   H _ {\text{eff,adiab}} = H _ {\text{scale}}\left(1 - \left(1 - \frac{\Gamma _ d\thinspace H _ {\text{MBL}}}{T _ {\text{air}}}\right)^{c _ {p,d} / R _ d}\right)
   $$

   At $T _ {\text{air}} = 293.15\text{ K}$ and $H _ {\text{MBL}} = 1000\text{ m}$ (with $c _ {p,d} / R _ d \approx 3.50$), $H _ {\text{eff,adiab}} \approx 960.0\text{ m}$ versus isothermal $H _ {\text{eff}} \approx 943.9\text{ m}$ (an isothermal underestimate of $\approx 1.7$%, scaling linearly with $H _ {\text{MBL}}$).

2. **Water-vapor column density dilution — WPL / virtual temperature adjustment (1–3%)**:
   Once sample gas is dried so $c _ i$ is true dry-air mole fraction, replacing total pressure $P _ {\text{atm}}$ with dry-air partial pressure $P _ d = P _ {\text{atm}} - e _ v$ in $\kappa _ {\text{CO} _ 2}$ (and using virtual temperature $T _ v$ in $H _ {\text{scale}}$) reduces column dry-air density by $e _ v / P _ {\text{atm}} \approx 1\text{–}3$% in warm marine boundary layers.

3. **Moving-boundary Reynolds transport velocity subtraction (1–5% for drifting buoys in light winds; < 1% when station-keeping)**:
   For a deforming polygon whose edges drift horizontally at velocity $\mathbf{w} _ {\text{asv},e}$ (computed by projecting $\mathbf{X} _ {\text{sea},k-1}$ and $\mathbf{X} _ {\text{sea},k}$ into a shared midpoint ENU frame), Reynolds Transport Theorem replaces $\mathbf{w} _ e \cdot \hat{\mathbf{n}} _ e$ with relative boundary-normal flow $(\mathbf{w} _ e - \mathbf{w} _ {\text{asv},e}) \cdot \hat{\mathbf{n}} _ e$.

4. **Sub-hourly flux covariance $\overline{\mathbf{w}' c'}$ & lateral turbulent eddy diffusion (1–3%)**:
   Stage 1 averages $\mathbf{w}(t)$ and $c(t)$ independently over $\Delta t = 1\text{ hr}$, omitting intra-hour correlated fluctuations $\frac{1}{\Delta t}\int (\mathbf{w} - \bar{\mathbf{w}})(c - \bar{c})\thinspace dt$ and Fickian horizontal turbulent transport $-\oint K _ h (\nabla c \cdot \hat{\mathbf{n}})\thinspace dl$ (small when $\mathrm{Pe} = s _ {\text{poly}} D _ {\text{eddy}} / K _ h \gg 1$).

5. **Time-varying air-column mass in the storage product rule (0.5–2%)**:
   Differentiating total column $\text{CO} _ 2$ mass alongside dry-air continuity introduces secondary terms proportional to $(\bar{c} _ {\text{box}} - c _ {\text{ref}})\thinspace \partial(P _ {\text{atm}} H _ {\text{eff}} / T _ {\text{air}})/\partial t$ during rapid barometric or boundary-layer transitions.

6. **Horizontal synoptic gradients of $P _ {\text{atm}}$ and $T _ {\text{air}}$ across $200\text{ km}$ (0.2–1.0%) & gap-segmented cubic splines**:
   Geostrophic balance at $10\text{ m}\thinspace \text{s}^{-1}$ wind implies $\Delta P _ {\text{atm}} \approx 150\text{–}200\text{ Pa}$ (~0.17%) and SST fronts induce $\Delta T _ {\text{air}} \sim 1\text{–}3\text{ K}$ (~0.3–1.0%) across $200\text{ km}$. In Stage 1, splitting `PCHIP` / `AKIMA` spline fits at $> \Delta t _ {\text{gap,max}}$ outages removes minor across-gap slope coupling at segment endpoints.

7. **Latitude- and altitude-dependent gravity $g(\phi, z)$ (< 0.3% on $g$, < 0.02% net on flux)**:
   Somigliana normal gravity varies from $9.780\text{ m}\thinspace \text{s}^{-2}$ at the equator to $9.832\text{ m}\thinspace \text{s}^{-2}$ at the poles (0.27% below $g _ 0$ at low latitudes). Because $g _ 0$ cancels to leading order in $\kappa _ {\text{CO} _ 2} H _ {\text{eff}}$ as $H _ {\text{MBL}} / H _ {\text{scale}} \to 0$, net flux sensitivity to $g(\phi, z)$ is $< 0.02$%.

8. **Flat WGS 84 ENU tangent-plane geometry vs. ellipsoidal geodesics (< 0.02% at 200 km)**:
   Over a $200\text{ km}$ eddy, tangent-plane chord-vs-arc length distortion is $< 0.02$% $(\sim 8\text{ m})$ and fractional area error scales as $(D _ {\text{eddy}} / (2 a _ {\text{wgs}}))^2$. Only deployments approaching $\sim 1000\text{ km}$ require switching edge lengths and polygon areas to Karney ellipsoidal geodesics.
