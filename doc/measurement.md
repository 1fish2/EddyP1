# ACPF Field Experiment Design & Signal-to-Noise Catalog

This document specifies the **field measurement experiment design** for quantifying marine Carbon Dioxide Removal (mCDR) via Downwelling Eddy Fertilization (DEF) using the Atmospheric CO₂ Perimeter Flux (ACPF) method.

- **Scope distinction**: This file covers **pre-collection and field-operational factors** that govern the physical signal-to-noise ratio (SNR) and determine the quality of the raw dataset collected at sea (eddy selection, Autonomous Surface Vehicle [ASV] fleet sizing, perimeter positioning, gas drying, calibration protocols, onboard meteorology, and mission duration).
- **Companion specifications**: Post-collection mathematical transformations, resampling integrals, quality-assurance flags, and software analysis refinements are documented in [acpf_math.md](acpf_math.md). The unified, collision-free symbol and constant glossary is maintained in [symbols.md](symbols.md), and general scientific and oceanographic background is in [science_background.md](science_background.md).

Reference methodology: Fiekowsky, P., Vijay, A., & Jami, A. (2026), *Measuring large-scale mCDR using a novel Atmospheric CO₂ Perimeter Flux (ACPF) method*, Frontiers in Climate, DOI `10.3389/fclim.2026.1941538`.

---

## 1. Experiment Setup Overview

### 1.1 Measurement Concept

Rather than tracking dissolved carbon inventory throughout a three-dimensional moving ocean volume, ACPF encloses the surface ocean intervention inside an atmospheric control volume spanning the enclosed sea-surface polygon $A _ {\text{hull}}$ from the sea surface $(z = 0)$ up to the capping inversion at the Marine Boundary Layer Height $H _ {\text{MBL}}$:

```mermaid
flowchart TB
    subgraph FT["Free Troposphere (z > H_MBL, concentration c_free)"]
    end
    subgraph MBL["Well-Mixed Marine Boundary Layer (0 <= z <= H_MBL)"]
        UW["Upwind Perimeter ASVs\n(Inflow: Background CO2 + Wind)"] --> CORE["Air Mass Transit Over Fertilized\nDownwelling Warm-Core Eddy\n(Air-Sea CO2 Drawdown)"]
        CORE --> DW["Downwind Perimeter ASVs\n(Outflow: Depleted CO2 + Wind)"]
    end
    subgraph OCEAN["Anticyclonic Downwelling Eddy (Diameter D_eddy ~ 100-250 km)"]
        OML["Carbonate-Buffered Ocean Mixed Layer\n(pCO2_sea < pCO2_air -> Net Ocean Uptake)"]
    end
    FT -. "Capping Inversion\n(Minimal Entrainment w_ent)" .-> MBL
    CORE <== "Net Air-Sea Uptake (Phi_net)" ==> OML
```

- **Perimeter sensor array**: A ring of $N _ {\text{tot}}$ wind- and solar-powered monohull micro-ASVs (such as 1.0–1.25 m Oshen C-Star platforms) patrols a closed polygon of radius $R _ {\text{ring}}$ surrounding a persistent anticyclonic (downwelling) ocean eddy of diameter $D _ {\text{eddy}}$. **Phase 1 baseline validation** is planned with $N _ {\text{tot}} = 3$ **perimeter ASVs** (the minimum closed 2D triangle, with graceful fallback to 2-ASV diamond extrapolation during single-ASV outages), scaling to **6–8 ASVs** for Phase 2 mCDR verification.
- **Paired upwind-downwind cancellation**: Ambient marine air enters the upwind perimeter edges, loses CO₂ to the fertilized ocean surface as it transits the eddy over $\tau _ {\text{adv}} = D _ {\text{eddy}} / s _ {\text{poly}}$, and exits across the downwind perimeter edges slightly depleted in CO₂. Integrating the outward lateral flux around the closed hull cancels broad synoptic background CO₂ levels common to inflow and outflow.
- **Platform payload**: **Phase 1 ASVs carry a single non-dispersive infrared (NDIR) dry-air CO₂ sensor** (channel $c _ {i,1}$; single-active-sensor records are therefore treated as **typical** rather than a sensor discrepancy), alongside a mast-mounted ultrasonic anemometer, an Attitude and Heading Reference System / Inertial Measurement Unit (AHRS/IMU) + GPS for six-degree-of-freedom (6-DOF) motion compensation, and onboard pressure/temperature/humidity conditioning. The analysis pipeline retains full dual-sensor reconciliation $(c _ {i,1},\thinspace c _ {i,2})$ for upgraded or Phase 2 hulls equipped with a redundant second NDIR sensor.
- **Auxiliary boundary-layer inputs**: Satellite reanalysis, profiling buoys, or ceilometers/lidars supply $H _ {\text{MBL}}$ and optional boundary-layer-mean horizontal wind $\mathbf{w} _ {\text{ext}}$, ambient temperature $T _ {\text{air}}$, and surface pressure $P _ {\text{atm}}$.

### 1.2 Operational Timeline & Phased Validation Strategy

- **Phase 1 — Method Validation on Naturally-Fertilized Eddies ("Pre-Fertilization Eddy Baseline")**: The first experimental phase explicitly aims to **validate and report on the ACPF measurement method** itself by deploying a **3-ASV, single-CO₂-sensor-per-ASV fleet** at **one or more naturally-fertilized eddies** (e.g., anticyclonic eddies experiencing natural submesoscale nutrient supply, dust deposition, or residual bloom activity) *without* artificial nutrient addition. This Phase 1 pre-fertilization eddy baseline campaign verifies end-to-end signal-to-noise ratio, 6-DOF motion compensation, in-situ calibration drift (without intra-hull dual-sensor cross-checks), 3-to-2 ASV outage resilience, and QA recovery against independent surface $p\text{CO} _ 2$ / satellite benchmarks—and reports validated baseline uncertainty—before Phase 2 intentional mCDR fertilization trials.

Each field deployment (whether a Phase 1 baseline validation or a Phase 2 fertilized trial) follows a four-step operational sequence:

1. **Pre-deployment calibration rendezvous (24–48 hr)**: All ASVs operate co-located in clean marine air (station-keeping in close proximity without physical contact) to zero inter-platform CO₂ and anemometer offsets $b _ i(t _ 0)$ against a World Meteorological Organization (WMO)-traceable reference analyzer or relative fleet baseline.
2. **Pre-fertilization eddy baseline (7–14 days, or full Phase 1 campaign)**: The fleet establishes its perimeter station around the target eddy *before* any nutrient addition (or throughout the Phase 1 naturally-fertilized validation campaign) to measure and report the natural baseline air-sea CO₂ flux $\Phi _ {\text{nat}}$ and validate platform stability (optionally incorporating an upwind–downwind ASV swap or perimeter rotation; Section 3.4).
3. **Active bloom & equilibration monitoring (Phase 2 DEF fertilization, duration $\tau _ {\text{camp}} \sim 2\text{–}6\text{ months}$)**: Continuous perimeter station-keeping tracks atmospheric CO₂ drawdown across bloom peak and subsequent carbonate-buffered ocean mixed-layer equilibration, interleaved with periodic calibration rendezvous or perimeter rotation.
4. **Post-retrieval calibration rendezvous (24–48 hr)**: Co-located intercomparison anchors end-of-mission sensor drift.

### 1.3 Flux Estimation Strategy: `WIND_TRAVEL_TIME` vs. `COLUMN_STORAGE`

Two cross-period estimators can convert perimeter ASV observations into net air-sea Carbon Dioxide Removal Rate $(\Phi _ {\text{net}})$. The legacy Eulerian **`COLUMN_STORAGE`** method ([acpf_math.md](acpf_math.md) Section 6.2) computes the instantaneous outward lateral CO₂ line integral around the polygon $(\Phi _ {\text{lat}})$ and adds a box-mean storage term $\Phi _ {\text{stor}} = -\gamma _ {\text{unit}} \kappa _ {\text{CO} _ 2} A _ {\text{hull}} H _ {\text{eff}} (\Delta \bar{c} _ {\text{box}} / \Delta t)$ by finite-differencing the arithmetic mean concentration $\bar{c} _ {\text{box}}$ across active ASVs between adjacent hours. By contrast, the Lagrangian **`WIND_TRAVEL_TIME`** (WTT) method ([acpf_math.md](acpf_math.md) Section 6.1) follows the physical advection of coherent air parcels across the eddy $(\mathrm{Pe} \gg 1)$: for each downwind outflow sub-segment, it traces a curved back-trajectory along historical perimeter winds to locate the exact upwind boundary entry point and time $t _ {\text{up}} = t _ {\text{mid},k} - \tau _ q$, then integrates the time-lagged differential drawdown $c _ {\text{up}}(q) - c _ {\text{down}}(q)$ directly along each streamtube.

Because ACPF is fundamentally a **differential** measurement across platforms—and compact micro-ASVs cannot carry zero-gas scrubbers or calibration gas cylinders—periodic calibration rendezvous anchor *relative* inter-ASV offsets $(b _ i - b _ j)$ rather than absolute WMO-scale CO₂. Under `WIND_TRAVEL_TIME`, any **common-mode drift** shared across the fleet (such as shared thermal baseline shifts or fleet-wide aging) cancels identically in the upwind–downwind difference $c _ {\text{up}}(q) - c _ {\text{down}}(q)$ (aside from negligible fleet-wide drift over the ~6–12 hr transit time $\tau _ q$). Under `COLUMN_STORAGE`, however, any common-mode temporal drift enters $\Delta \bar{c} _ {\text{box}} / \Delta t$ directly and is amplified by the huge enclosed air-column reservoir (with $M _ {\text{box,1ppm}} \approx 54{,}250\text{ tCO} _ 2\thinspace \text{ppm}^{-1}$ at 200 km), injecting large spurious flux bias.

`WIND_TRAVEL_TIME` also eliminates the two most severe Eulerian storage failure modes: acute **active-subset shift spikes** when a single ASV drops out of telemetry and shifts the unweighted spatial mean $\bar{c} _ {\text{box}}$ (Rank 2 below), and **synoptic-front or upwind-plume residuals** when perimeter-only ASVs cannot instantaneously sample a localized ridge or ship exhaust puff crossing the eddy interior. Accordingly, **`COLUMN_STORAGE` is ruled out as an operational ACPF estimator** for DEF campaigns; `WIND_TRAVEL_TIME` is the operational method, while the `COLUMN_STORAGE` module is retained temporarily in the codebase solely for diagnostic head-to-head comparisons prior to removal.

---

## 2. Experiment & Air-Sea Symbol Glossary

All symbols, units, code identifiers, and constants for this document and [acpf_math.md](acpf_math.md) have been unified into the collision-free glossary at [symbols.md](symbols.md).

---

## 3. Physical Signal-to-Noise Scaling & Measurement Factor Catalog

### 3.1 Critical Scale Sensitivity (Why ACPF Operates in the Sub-ppm Regime)

The central experimental challenge of ACPF is that the marine atmospheric boundary layer ventilates huge air volumes rapidly across an eddy, diluting surface carbon uptake into a **sub-ppm** mole-fraction drawdown $\Delta c _ {\text{sig}}$.

Consider a circular fertilized patch of diameter $D _ {\text{eddy}}$ (area $A _ {\text{hull}} = \frac{\pi}{4} D _ {\text{eddy}}^2$) with uniform areal uptake flux density $\psi _ {\text{net}}$ swept by steady wind speed $s _ {\text{poly}}$ across effective MBL column height $H _ {\text{eff}}$.

#### 1. Lateral flux sensitivity and column storage reservoir per 1 ppm drawdown

The **lateral flux sensitivity per 1 ppm drawdown** $S _ {\text{lat}}$ and **column storage reservoir per 1 ppm** $M _ {\text{box,1ppm}}$ scale linearly and quadratically with $D _ {\text{eddy}}$:

$$
S _ {\text{lat}} = \gamma _ {\text{unit}}\thinspace \kappa _ {\text{CO} _ 2}\thinspace H _ {\text{eff}}\thinspace s _ {\text{poly}}\thinspace D _ {\text{eddy}}, \qquad M _ {\text{box,1ppm}} = 10^{-3}\thinspace \kappa _ {\text{CO} _ 2}\thinspace \left(\frac{\pi}{4} D _ {\text{eddy}}^2\right) H _ {\text{eff}}
$$

#### 2. Bulk cross-eddy CO₂ drawdown signal

The **bulk cross-eddy CO₂ drawdown signal** $\Delta c _ {\text{sig}}$ grows **linearly** with fertilized eddy diameter $D _ {\text{eddy}}$ and **inversely** with $H _ {\text{eff}}$ (and roughly **linearly** with wind speed $s _ {\text{poly}}$, because air-sea gas transfer scales as $k _ {\text{gas}} \propto U _ {10}^2$ while atmospheric dilution scales as $s _ {\text{poly}}^1$):

$$
\Delta c _ {\text{sig}} \approx \frac{\Phi _ {\text{net}}}{S _ {\text{lat}}} = \frac{\frac{\pi}{4} D _ {\text{eddy}}^2\thinspace \psi _ {\text{net}}}{\gamma _ {\text{unit}}\thinspace \kappa _ {\text{CO} _ 2}\thinspace H _ {\text{eff}}\thinspace s _ {\text{poly}}\thinspace D _ {\text{eddy}}} = \frac{\pi\thinspace D _ {\text{eddy}}\thinspace \psi _ {\text{net}}}{4\thinspace \gamma _ {\text{unit}}\thinspace \kappa _ {\text{CO} _ 2}\thinspace H _ {\text{eff}}\thinspace s _ {\text{poly}}}
$$

#### 3. Reference 200 km benchmark numbers

At $D _ {\text{eddy}} = 200\text{ km}$, $A _ {\text{hull}} = 31{,}416\text{ km}^2$, $T _ {\text{air}} = 293.15\text{ K}$, $P _ {\text{atm}} = 101{,}325\text{ Pa}$, $\kappa _ {\text{CO} _ 2} = 1.830 \times 10^{-6}\text{ kg}\thinspace \text{m}^{-3}\thinspace \text{ppm}^{-1}$, $H _ {\text{MBL}} = 1000\text{ m} \implies H _ {\text{eff}} = 943.9\text{ m}$, and $s _ {\text{poly}} = 7\text{ m}\thinspace \text{s}^{-1}$:

- **Lateral sensitivity**: $S _ {\text{lat}} \approx 8{,}703\text{ tCO} _ 2\thinspace \text{hr}^{-1}\thinspace \text{ppm}^{-1}$ (≈ 76.2 MtCO₂ yr⁻¹ ppm⁻¹).
- **Column storage mass**: $M _ {\text{box,1ppm}} \approx 54{,}250\text{ tCO} _ 2\thinspace \text{ppm}^{-1}$ (so an artificial 0.1 ppm hr⁻¹ drift injects 5,425 tCO₂ hr⁻¹).
- **Strong fertilized bloom signal**: Under Wanninkhof (2014) gas transfer (with $k _ {\text{gas}} \approx 12.2\text{ cm}\thinspace \text{hr}^{-1}$ at $U _ {10} = 7\text{ m}\thinspace \text{s}^{-1}$) and Weiss (1974) seawater solubility (with $K _ {0,\text{sol}} \approx 3.24 \times 10^{-5}\text{ mol}\thinspace \text{m}^{-3}\thinspace \mu\text{atm}^{-1}$ at 20 °C, 35 PSU), a vigorous biological drawdown of $\Delta p\text{CO} _ 2 = -150\text{ }\mu\text{atm}$ across the entire 200 km eddy produces $\psi _ {\text{net}} \approx 0.0261\text{ tCO} _ 2\thinspace \text{km}^{-2}\thinspace \text{hr}^{-1}$, or $\Phi _ {\text{net}} \approx 820\text{ tCO} _ 2\thinspace \text{hr}^{-1}$ (≈ 7.2 MtCO₂ yr⁻¹).
- **Resulting atmospheric signal**: $\Delta c _ {\text{sig}} = 820 / 8{,}703 \approx 0.094\text{ ppm}$ (94 ppb). Over a smaller 50 km eddy at the same uptake intensity, $\Delta c _ {\text{sig}}$ drops fourfold to ≈ 0.024 ppm (24 ppb).

> [!IMPORTANT]
> Every effect percentage in Section 3.2 is benchmarked against this reference 200 km vigorous bloom (where $\Phi _ {\text{net}} \approx 820\text{ tCO} _ 2\thinspace \text{hr}^{-1}$ and $\Delta c _ {\text{sig}} \approx 0.094\text{ ppm}$). Any systematic error of 0.1 ppm between upwind and downwind platforms equals ~100% of the target mCDR signal.

---

### 3.2 Summary Ranking of Signal-to-Noise & Experimental Error Factors

Factors are sorted in **descending order of maximum potential bias or error magnitude** relative to the true mCDR flux signal:

| Rank | Factor | Effect Size Range (% of Signal) | Physical Equivalent (200 km Benchmark) | Minimalist Field / Pipeline Mitigation |
| :---: | :--- | :--- | :--- | :--- |
| 1 | Inter-ASV CO₂ calibration offset & drift | 100–2,000% | 0.1–2.0 ppm (≈ 870–17,400 tCO₂ hr⁻¹) | Pre/post & periodic calibration rendezvous, dual-wavelength NDIR + optical-cell diagnostics, `WIND_TRAVEL_TIME` common-mode cancellation, 3-ASV carousel rotation; on dual-sensor hulls, flag if $\delta c _ i > 0.3\text{ ppm}$ (single-sensor records typical/unflagged). |
| 2 | ASV telemetry dropouts (acute in ruled-out `COLUMN_STORAGE`) | 50–700% (hourly in Eulerian storage) | 0.01–0.10 ppm hr⁻¹ (≈ 540–5,425 tCO₂ hr⁻¹) | Onboard flash buffering; use Lagrangian `WIND_TRAVEL_TIME` (eliminates $\Phi _ {\text{stor}}$ active-subset spikes; `COLUMN_STORAGE` ruled out operationally); 2-ASV diamond fallback on 3-ASV fleets. |
| 3 | Sample gas water-vapor dilution & drying | 50–500% (undried) / 1–3% (dried) | 0.05–0.50 ppm across $\Delta\text{SST} \sim 1^\circ\text{C}$ | Physical Nafion/desiccant sample drying + internal cell humidity logging. |
| 4 | Eddy selection (size, baseline $\Phi _ {\text{nat}}$, weather) | 30–300% | ±250–2,500 tCO₂ hr⁻¹ attribution swing | Select 100–250 km oligotrophic warm-core eddies in steady trade winds; measure 7–14 d pre-fertilization baseline. |
| 5 | Passing-ship & point-source exhaust plumes | 20–200% (transient) | +2 to +50 ppm single-ASV spikes | Avoid shipping lanes; null periods with AIS proximity or single-ASV kurtosis spikes. |
| 6 | Number of deployed ASVs $(N _ {\text{tot}})$ | 25–100% $(N _ {\text{hull}} \le 4)$ / 5–15% $(N _ {\text{hull}} \ge 6)$ | 190 km triangle chords (41% circle area) or plume miss | Phase 1: 3-ASV triangle (2 upwind + 1 downwind apex or carousel; 2-ASV diamond fallback if 1 drops out, $\beta _ w \le 45^\circ$); Phase 2: 6–8 ASVs. |
| 7 | ASV radial standoff & azimuthal clustering | 20–100% | Uncaptured plume or $1/R _ {\text{ring}}^2$ dilution | Station-keep 10–25 km outside patch; output `NaN` if $\Delta \vartheta _ {\max} > 160^\circ$ $(N _ {\text{hull}} = 3)$ or > 120°–150° $(N _ {\text{hull}} \ge 6)$. |
| 8 | Total measurement campaign duration $(\tau _ {\text{camp}})$ | 40–95% cumulative undercount if $\tau _ {\text{camp}} \ll \tau _ {\text{eq}}$ | Months-long $\tau _ {\text{eq}}$ tail missed in short cruises | Patrol ≥ 2–6 months; require $\tau _ {\text{win}} \ge 7\text{ d}$ and credit only measured window uptake. |
| 9 | Calm-wind stagnation & storm-dropout censoring | 15–60% | Advective breakdown (< 2 m s⁻¹); high $U _ {10}^2$ censoring | Output `NaN` for $s _ {\text{poly}} < 2\text{ m}\thinspace \text{s}^{-1}$; use water-trap snorkels to survive high-wind hours. |
| 10 | Vertical wind profile mismatch (~1 m mast vs. MBL) | 15–35% speed + 10°–25° angle | Log-layer drag at $z _ {\text{anem}} \approx 1\text{ m}$ vs. mixed layer | Drive flux with reanalysis MBL-mean wind (`EXTERNAL`) or Charnock log-profile factor. |
| 11 | 6-DOF sailboat motion, sail wake & wave sheltering | 10–30% | 0.5–2 m s⁻¹ masthead swing & wave trough shading | Onboard 10 Hz AHRS/GPS kinematic wind correction; null periods with low $r _ {\text{const},i}$ or soak flags. |
| 12 | Near-surface CO₂ vertical gradient (~1 m intake) | 5–25% (over sink) / < 2% (outside sink) | Extra surface-sublayer drawdown over active bloom | Position perimeter ring at $R _ {\text{ring}} \ge R _ {\text{patch}} + L _ {\text{mix}}$ over background water. |
| 13 | Coupled warm-core eddy MBL modification & entrainment | 5–20% | $\Delta H _ {\text{MBL}} \sim 50\text{–}200\text{ m}$ & inversion mixing $w _ {\text{ent}}$ | Select moderate $\lvert \Delta\text{SST} \rvert \lesssim 1^\circ\text{C}$; null periods exceeding $\eta _ {H,\max}$. |
| 14 | Local ASV vs. external ambient $P _ {\text{atm}}$ and $T _ {\text{air}}$ | 2–6% (vs. fixed defaults) / 0.2–0.5% (vs. reanalysis) | ~3.1% per 10 K in $\kappa _ {\text{CO} _ 2} H _ {\text{eff}}$ (or > 400% if internal $P _ {\text{cell}}, T _ {\text{cell}}$ omitted) | Mandate internal NDIR $P _ {\text{cell}}, T _ {\text{cell}}$ sensors; include low-power ASV ambient $P _ {\text{atm}}, T _ {\text{air}}$ or ingest reanalysis met. |

---

### 3.3 Detailed Catalog of Measurement Factors (Sorted by Effect Size)

#### 1. Inter-ASV CO₂ Sensor Calibration Offset & Drift $(b _ i(t))$

- **Effect size**: **100–2,000% of signal** (a 0.1–2.0 ppm differential bias ≈ 870–17,400 tCO₂ hr⁻¹).
- **Mechanism**: ACPF computes lateral flux from differences $\bar{c} _ e - c _ {\text{ref}}$ across distinct platforms. With **only one NDIR CO₂ sensor per ASV in Phase 1** (and 1-active-sensor records treated as typical rather than a discrepancy), there is no intra-hull dual-sensor cross-check to flag individual optical-bench drift, lamp aging, or salt/condensation fouling. Even on future dual-sensor hulls $(\delta c _ i = \lvert c _ {i,1} - c _ {i,2} \rvert)$, paired sensors on the *same* ASV cannot detect shared platform-level zero/span offsets (thermal enclosure gradients, pressure regulator bias, or pre-deployment calibration error) nor disagreements below the default 2.0 ppm threshold—which is 20× larger than a 0.10 ppm bloom signal.
- **Minimalist mitigation**:
  - Conduct pre-mission, periodic mid-mission, and post-mission **calibration rendezvous** (all ASVs station-keeping co-located in unperturbed marine air for 24–48 hr without tying together) to measure and remove static and linear inter-platform offsets $b _ i(t)$.
  - Use **dual-wavelength NDIR** sensors (pairing the 4.26 μm CO₂ absorption channel with a non-absorbing ~3.9 μm reference channel) to passively cancel IR emitter aging and optical-window fouling without onboard zero-gas scrubbers or calibration cylinders (which compact micro-ASVs cannot practically carry), and log internal NDIR health telemetry (cell pressure $P _ {\text{cell}}$, cell temperature $T _ {\text{cell}}$, IR source/reference-channel voltages, and residual cell RH) to detect single-sensor fouling autonomously.
  - Rely on **`WIND_TRAVEL_TIME`** (Section 1.3) so that any remaining common-mode fleet drift cancels in the upwind–downwind differential measurement rather than entering an Eulerian storage derivative.
  - Perform an in-situ **3-ASV perimeter carousel rotation** or upwind–downwind ASV swap (Section 3.4) during long intervals between calibration rendezvous in Phase 1: with 1 CO₂ sensor per ASV, cyclic rotation across the 3 vertices helps separate mid-interval nonlinear drift or step-fouling from true ocean drawdown.
  - When dual CO₂ sensors *are* installed on a hull, retain dual-sensor discrepancy QA (`ErrorBar.CO2_SENSOR_DISCREPANCY`) and tighten the post-calibration cutoff from 2.0 ppm toward 0.2–0.5 ppm; treat 1-active-sensor records as normal (`STABLE`) rather than flagging them as sensor discrepancies.

#### 2. ASV Telemetry Dropouts & Active-Subset Shifts (Ruled-Out `COLUMN_STORAGE`)

- **Effect size**: **50–700% of hourly signal** under legacy Eulerian `COLUMN_STORAGE` (a 0.01–0.10 ppm hr⁻¹ sample-mean shift ≈ 540–5,425 tCO₂ hr⁻¹); eliminated for storage derivatives under `WIND_TRAVEL_TIME`.
- **Mechanism**: Because the enclosed 200 km × 944 m air volume holds $M _ {\text{box,1ppm}} \approx 54{,}250\text{ tCO} _ 2\thinspace \text{ppm}^{-1}$, the Eulerian storage correction $\Phi _ {\text{stor}}$ multiplies $\Delta \bar{c} _ {\text{box}} / \Delta t$ by a huge reservoir factor. On a **3-ASV Phase 1 fleet**, losing even 1 ASV drops 33% of the array, creating an acute step-change in unweighted $\bar{c} _ {\text{box}}$ under `COLUMN_STORAGE` while simultaneously forcing fallback from a closed triangle to 2-ASV diamond extrapolation.
- **Minimalist mitigation**:
  - Log all sensor channels continuously to non-volatile onboard flash memory and backfill missed satellite packets once connectivity resumes so historical periods have near-100% completeness.
  - Use the Lagrangian `WIND_TRAVEL_TIME` estimator operationally (which does not differentiate $\bar{c} _ {\text{box}}$, ruling out `COLUMN_STORAGE` for field verification; Section 1.3). For any temporary diagnostic `COLUMN_STORAGE` comparison runs, output `NaN` for $\Phi _ {\text{stor},k}$ (or restrict finite differencing strictly to the common ASV subset reporting in all differenced periods) whenever the active ASV roster changes between $k - 1$ and $k + 1$.

#### 3. Sample Gas Water-Vapor Dilution & Humidity Cross-Sensitivity

- **Effect size**: **50–500% spurious flux if undried** (a 0.05–0.50 ppm wet-air dilution across $\Delta\text{SST} \sim 1^\circ\text{C}$); **1–3% column-density adjustment** once physically dried.
- **Mechanism**: Water vapor affects ACPF in two distinct ways. First, in an undried gas stream, wet-air mole fraction $c _ {\text{wet}} = c _ {\text{dry}}(1 - x _ {\text{H} _ 2\text{O}})$ drops by 0.42 ppm for every +1 mmol mol⁻¹ increase in water vapor—which occurs naturally when marine air at 80% relative humidity warms by just +1 °C over a warm-core eddy, mimicking 4,350 tCO₂ hr⁻¹ of ocean carbon removal without a single molecule of CO₂ absorbed. Optical NDIR water-band cross-talk compounds this bias. Second, even with true dry-air $c _ {\text{dry}}$, humid air contains fewer dry-air moles per unit total pressure $(P _ d = P _ {\text{atm}} - e _ v)$, lowering $\kappa _ {\text{CO} _ 2}$ by 1–3%.
- **Minimalist mitigation**:
  - Pass sample air through a counter-flow Nafion dryer tube and/or chemical desiccant stage ahead of the NDIR optical cell, and measure residual cell relative humidity so reported `co2_1` (and optional `co2_2`) are true dry-air mole fractions; reject/null readings when cell humidity indicates dryer saturation or water ingress.

#### 4. Eddy Selection Factors (Size, Downwelling Retention, Natural Baseline $\Phi _ {\text{nat}}$ & Weather)

- **Effect size**: **30–300% SNR and additionality attribution swing**.
- **Mechanism**: ACPF measures total enclosed air-sea exchange $\Phi _ {\text{net}} = \Phi _ {\text{mCDR}} + \Phi _ {\text{nat}}$.
  - *Size*: Small eddies $(D _ {\text{eddy}} < 50\text{ km})$ yield $\Delta c _ {\text{sig}} \lesssim 0.025\text{ ppm}$, falling below practical autonomous NDIR stability, whereas overly broad rings (> 400 km) suffer > 12 hr transit lags and inhomogeneous synoptic meteorology.
  - *Oceanographic retention & natural baseline*: Upwelling (cyclonic, cold-core) eddies naturally outgas subsurface dissolved inorganic carbon (DIC), while unfertilized downwelling (anticyclonic, warm-core) eddies are typically oligotrophic (nutrient-poor, low natural chlorophyll variability) and retain fertilized surface water inward via convergent Ekman transport rather than shedding rapid filaments.
  - *Weather regime*: Mid-latitude storm tracks repeatedly collapse and reform $H _ {\text{MBL}}$, violating steady box conservation, whereas subtropical trade-wind belts provide steady 5–10 m s⁻¹ winds beneath a persistent trade-wind inversion (with $H _ {\text{MBL}} \approx 600\text{–}1200\text{ m}$).
- **Minimalist mitigation**:
  - Screen satellite altimetry (Sea Surface Height Anomaly), ocean color (chlorophyll-a), and SST to select long-lived, coherent anticyclonic oligotrophic eddies of $D _ {\text{eddy}} \approx 100\text{–}250\text{ km}$ in steady trade-wind regimes, and collect **7–14 days of pre-fertilization ACPF measurements** on the target eddy to establish and subtract $\Phi _ {\text{nat}}$.

#### 5. Passing-Ship & Point-Source Exhaust Plumes

- **Effect size**: **20–200% transient bias** during plume encounters (with +2 to +50 ppm single-buoy spikes).
- **Mechanism**: Fossil-fuel exhaust from a cargo vessel or support boat passing upwind of a perimeter ASV creates a concentrated CO₂ spike. Even on dual-sensor hulls, `co2_1` and `co2_2` sample the same ambient air so $\delta c _ i$ stays near zero; on a **3-ASV single-sensor triangle**, a single exhaust-corrupted vertex contaminates 2 of the 3 hull edges (an upwind hit artificially inflates inflow CO₂ and mimics ocean uptake, whereas a downwind hit mimics outgassing).
- **Minimalist mitigation**:
  - Select eddy sites clear of primary commercial shipping corridors, log Automatic Identification System (AIS) vessel tracks within 50 km, and null/mask ASV-hours containing transient high-kurtosis positive CO₂ spikes or upwind AIS crossings.

#### 6. Number of Deployed ASVs $(N _ {\text{tot}})$

- **Effect size**: **25–100% discretization / plume-miss error** for $N _ {\text{hull}} \le 4$ (including the **Phase 1 3-ASV triangle**), improving to **5–15%** for well-spaced $N _ {\text{hull}} = 6\text{–}8$, and 100% loss of 2D closure when $N _ {\text{tot}} < 3$.
- **Mechanism**: Stage 2 integrates piecewise-linear CO₂ along straight hull chords $L _ e = 2 R _ {\text{ring}} \sin(\pi / N _ {\text{hull}})$.
  - *Phase 1 3-ASV triangle* $(N _ {\text{tot}} = N _ {\text{hull}} = 3)$: A triangle is the minimum closed 2D polygon preserving exact Divergence Theorem closure on plane-linear CO₂ fields. However, around a 220 km diameter ring $(R _ {\text{ring}} = 110\text{ km})$, an equilateral triangle has very long chords $(L _ e = \sqrt{3} R _ {\text{ring}} \approx 190.5\text{ km})$, encloses only **41.3%** of the circumscribed circular area (with $A _ {\text{hull}} = \frac{3\sqrt{3}}{4} R _ {\text{ring}}^2 \approx 15{,}718\text{ km}^2$ vs. 82.7% for a hexagon), and has Polsby-Popper compactness $Q _ {\text{iso}} = \pi / (3\sqrt{3}) \approx 0.605$. Plume capture depends strongly on orientation: with **1 upwind apex + 2 downwind vertices**, a 70–120 km depletion plume passing down the centerline can slip between the two downwind vertices (nearly 100% undercount); with **2 upwind vertices + 1 downwind apex**, the downwind sensor sits in the plume core while the two upwind sensors bracket background inflow, but linear interpolation tapers peak apex drawdown across both 190 km flanks (roughly 1.5–2× overcount for narrow plumes, and sensitive to 20°–30° wind shifts). Furthermore, $N _ {\text{tot}} = 3$ has **zero outage margin** for 2D closure: losing 1 ASV immediately drops the fleet to $N _ {\text{tot}} = 2$.
  - *Phase 2 operational fleet* $(N _ {\text{tot}} = 6\text{–}8)$: Chords shrink to $L _ e \approx 85\text{–}110\text{ km}$ so 2–3 downwind ASVs span the outflow arc simultaneously and 1–2 platform outages still preserve a compact closed polygon.
- **Minimalist mitigation**:
  - **Phase 1 (3-ASV validation)**: Orient the equilateral triangle with **2 upwind vertices + 1 downwind apex** aligned along the prevailing trade-wind axis (or rotate continuously via a 3-ASV perimeter carousel, Section 3.4) to maximize plume capture and upwind cross-checks; tighten ring radius $R _ {\text{ring}}$ so the triangle encloses the core bloom without pushing chords far outside the depletion plume.
  - **2-ASV outage fallback (`ErrorBar.TWO_ASV_EXTRAPOLATED`)**: Retain automatic 4-vertex diamond extrapolation (with $\xi _ {\text{diam}} = 0.5$, area $0.5 d _ {12}^2$, angle gate $\beta _ w \le \beta _ {w,\max} = 45^\circ$; [acpf_math.md](acpf_math.md) Section 5.6) so temporary single-ASV dropouts in a 3-ASV fleet (or dedicated 2-ASV pilots) remain analyzable whenever the surviving pair stays wind-aligned.
  - **Phase 2 (mCDR verification)**: Scale the operational verification fleet to $N _ {\text{tot}} = 6\text{–}8$ perimeter ASVs (plus optional 1 interior ASV at the eddy core).

#### 7. ASV Positioning Around the Eddy (Radial Standoff $R _ {\text{ring}}$, Spacing & Azimuthal Clustering)

- **Effect size**: **20–100% bias** from azimuthal clustering, plume bypass, or incomplete patch containment.
- **Mechanism**: Positioning involves both radial standoff and angular distribution:
  - *Radial standoff*: If $R _ {\text{ring}} < R _ {\text{patch}}$, air-sea uptake occurring outside the polygon is omitted and sensors sit inside the unmixed surface sublayer (Factor 12). Conversely, convective vertical mixing across $H _ {\text{MBL}} \sim 1000\text{ m}$ requires a downwind fetch $L _ {\text{mix}} \sim (1\text{–}3) s _ {\text{poly}} H _ {\text{MBL}} / w _ \ast \approx 5\text{–}20\text{ km}$ (where convective velocity scale $w _ \ast \sim 0.5\text{–}1.5\text{ m}\thinspace \text{s}^{-1}$). If $R _ {\text{ring}} \gg R _ {\text{patch}} + L _ {\text{mix}}$, horizontal dispersion dilutes $\Delta c _ {\text{sig}}$ below sensor noise while areal density $\psi _ {\text{net}} = \Phi _ {\text{net}} / A _ {\text{hull}}$ falls as $1 / R _ {\text{ring}}^2$.
  - *Azimuthal spacing*: Because anticyclonic swirl currents (typically 0.2–0.8 m s⁻¹) and windage push unsteered buoys into convergent zones, drifting ASVs frequently cluster on one side of the eddy, opening wide unmonitored downwind gaps while biasing unweighted vertex means $\bar{\mathbf{w}} _ k$, $c _ {\text{ref}}$, and $\bar{c} _ {\text{box},k}$. Note that an ideal equilateral **3-ASV triangle** already has nominal spacing $\Delta \vartheta = 120^\circ$, so any fixed 120° gap cutoff would erroneously reject normal 3-ASV formations.
- **Minimalist mitigation**:
  - Actively station-keep ASVs on uniform azimuths (spacing $\Delta \vartheta \approx 360^\circ / N _ {\text{hull}}$, i.e., 120° for Phase 1's 3-ASV triangle, or slightly denser on the prevailing trade-wind downwind arc for $N _ {\text{hull}} \ge 6$) at $R _ {\text{ring}} \approx R _ {\text{patch}} + 15\text{ km}$ (tracked dynamically from satellite chlorophyll-a / altimetry eddy contours).
  - Output `NaN` flux (or fall back to 2-ASV diamond extrapolation) whenever hull compactness $Q _ {\text{iso}}$ drops below an operational floor (e.g., $Q _ {\text{iso}} < 0.30$ for 3-ASV triangles or < 0.35 for $N _ {\text{hull}} \ge 6$) or the largest centroid azimuthal gap $\Delta \vartheta _ {\max}$ exceeds **160°** for $N _ {\text{hull}} = 3$ (**120°–150°** for $N _ {\text{hull}} \ge 6$).

#### 8. Total Measurement Campaign Duration $(\tau _ {\text{camp}})$

- **Effect size**: **40–95% undercount of total multi-month mCDR sequestration** if $\tau _ {\text{camp}} \ll \tau _ {\text{eq}}$ (and ±50–100% synoptic storage noise for averaging windows $\tau _ {\text{win}} < 24\text{ hr}$).
- **Mechanism**: Biological carbon fixation draws down surface ocean DIC within days to weeks, creating an undersaturated $\Delta p\text{CO} _ 2 < 0$ reservoir in the ocean mixed layer. However, because seawater carbonate chemistry buffers $p\text{CO} _ 2$ changes by the Revelle factor $(\mathrm{RF} \approx 10)$, re-equilibrating an ocean mixed layer of depth $h _ {\text{OML}} \approx 50\text{ m}$ with the atmosphere requires an e-folding time of:

$$
\tau _ {\text{eq}} \approx \frac{h _ {\text{OML}}\thinspace \mathrm{RF}}{k _ {\text{gas}}\thinspace K _ {0,\text{sol}}\thinspace R _ {\text{gas}}\thinspace T _ {\text{sea}}} \sim 90\text{–}250\text{ days}
$$

  Terminating perimeter measurements after a 2–3 week bloom cruise leaves the majority of atmospheric CO₂ invasion unmeasured (and vulnerable to lateral detrainment outside $A _ {\text{hull}}$). At the short-timescale end, air takes $\tau _ {\text{adv}} \approx 6\text{–}13\text{ hr}$ to cross 200 km, so single-hour estimates fluctuate strongly during synoptic front passages.

- **Minimalist mitigation**:
  - Utilize solar/wind-powered ASVs capable of sustained **2–6 month autonomous patrols**, aggregate verification metrics over rolling windows $\tau _ {\text{win}} \ge 7\text{ days}$, and restrict verified carbon-removal accounting strictly to cumulative uptake measured during $\tau _ {\text{camp}}$ (zero unverified tail extrapolation).

#### 9. Calm-Wind Stagnation & High-Wind Dropout Selection Bias

- **Effect size**: **15–60% bias** (hourly flux breakdown when $s _ {\text{poly}} < 2\text{ m}\thinspace \text{s}^{-1}$; negative campaign bias if high-wind hours drop out).
- **Mechanism**: During near-calm periods $(s _ {\text{poly}} < 1.5\text{–}2.0\text{ m}\thinspace \text{s}^{-1})$, transit time $\tau _ {\text{adv}}$ exceeds 24–40 hr, horizontal turbulent diffusion rivals advection (low Péclet number), air pools inside the hull without crossing downwind sensors, and wind direction $\theta _ {w,k}$ meanders erratically. At the opposite extreme, air-sea gas transfer scales as $k _ {\text{gas}} \propto U _ {10}^2$, so 10–14 m s⁻¹ trade-wind surges drive 2–4× more CO₂ uptake than 6 m s⁻¹ winds; if wave soaking or stability filters systematically discard high-wind hours, the surviving `STABLE`-only mean underestimates true mean uptake.
- **Minimalist mitigation**:
  - Enforce a minimum wind-speed cutoff (output `NaN` when $s _ {\text{poly}} < 2.0\text{ m}\thinspace \text{s}^{-1}$), equip CO₂ intakes with self-draining water traps and hydrophobic membranes so sensors remain operational in 10–15 m s⁻¹ winds, and stratify multi-week window summaries by wind-speed bin to audit high-wind coverage.

#### 10. Vertical Wind Profile Mismatch (~1 m ASV Mast Height vs. Bulk MBL Transport)

- **Effect size**: **15–35% systematic speed underestimate** (plus **10°–25° Ekman directional turning**).
- **Mechanism**: Compact 1 m monohull ASVs carry anemometers at $z _ {\text{anem}} \approx 0.5\text{–}1.5\text{ m}$ above the water, deep inside the frictional wave and logarithmic surface layer $U(z) = (u _ \ast / \kappa _ {\text{vk}})\ln(z / z _ 0)$. Over open ocean (with $z _ 0 \approx 1.5 \times 10^{-4}\text{ m}$ at $U _ {10} \approx 7\text{ m}\thinspace \text{s}^{-1}$), wind at 1 m is ≈ 21% slower than at 10 m and ≈ 25–35% slower than the well-mixed interior MBL (heights $z \sim 50\text{–}1000\text{ m}$) that transports the bulk of the CO₂ column. Simultaneously, surface friction turns near-surface wind 10°–25° toward low pressure relative to the geostrophic/mixed-layer wind aloft (Ekman spiral).
- **Minimalist mitigation**:
  - Use boundary-layer-integrated reanalysis wind (or scatterometer-assimilated 100–500 m layer-mean wind via `WindMode.EXTERNAL`) as the primary transport wind—retaining ASV anemometers for local front/squall QC—or multiply $z _ {\text{anem}}$ winds by a calibrated neutral Charnock logarithmic profile factor validated against a co-deployed profiling lidar buoy.

#### 11. 6-DOF Monohull Sailboat Motion, Sail Wake & Wave-Trough Sheltering

- **Effect size**: **10–30% wind bias and intermittent CO₂ intake fouling** in moderate-to-heavy swell if uncorrected.
- **Mechanism**: Unlike fixed towers, a 1 m monohull sailboat continuously pitches, rolls, heels, yaws, heaves, surges, and sways on surface waves (see [science_background.md](science_background.md) Section 4). Angular rolling and pitching swing the masthead at 0.5–2 m s⁻¹, static heel tilts the ultrasonic transducer plane by $\alpha _ {\text{roll}}$ (biasing horizontal wind by $\cos\alpha _ {\text{roll}}$), rigid wing-sails deflect local streamlines if the anemometer sits too close to the sail tip, and 2–4 m ocean swells intermittently shelter a 1 m mast inside wave troughs where airflow separates.
- **Minimalist mitigation**:
  - Perform high-rate (≥ 10 Hz) onboard AHRS/IMU + GPS rigid-body 6-DOF velocity subtraction and 3D Euler de-tilting *before* temporal averaging, mount the ultrasonic sensor above the masthead clear of sail wake, and output `NaN` / flag periods where intra-hour wind constancy $r _ {\text{const},i} < r _ {\text{const,min}}$ or mean heel/sea-state exceeds calibrated limits.

#### 12. Near-Surface Atmospheric CO₂ Vertical Gradient (~1 m Intake vs. Mixed Layer)

- **Effect size**: **5–25% flux overestimate** if downwind ASVs sit directly over active uptake water (**< 2%** once stationed beyond mixing fetch $L _ {\text{mix}}$ outside the patch).
- **Mechanism**: Above an active air-sea CO₂ sink, vertical turbulent resistance across the lowest tens of meters maintains a positive vertical gradient $(\partial c / \partial z > 0)$: air at $z _ {\text{int}} \approx 1\text{ m}$ is more CO₂-depleted than the interior mixed layer (50–1000 m). Applying a 1 m surface-sublayer measurement directly to the entire column height $H _ {\text{eff}}$ exaggerates total column drawdown if the ASV lies inside the active bloom.
- **Minimalist mitigation**:
  - Station the ASV perimeter 10–25 km outside the fertilized bloom edge $(R _ {\text{ring}} \ge R _ {\text{patch}} + L _ {\text{mix}})$ over background water where local air-sea flux is small, allowing convective MBL eddies (roughly 15–30 min turnover time) to erase the vertical surface gradient before the air mass reaches the downwind sensors.

#### 13. Coupled Warm-Core Eddy MBL Modification & Top-of-MBL Entrainment

- **Effect size**: **5–20% flux bias** over strong thermal anomalies $(\lvert \Delta\text{SST} \rvert > 1\text{–}2^\circ\text{C})$ or rapid $H _ {\text{MBL}}$ transitions.
- **Mechanism**: Anticyclonic downwelling eddies trap warm surface water (warm-core rings). As trade winds blow from cooler ambient water over the warm core, upward sensible/latent heat fluxes destabilize and deepen $H _ {\text{MBL}}$ by 50–200 m, mix faster momentum downward (creating physical surface wind divergence upwind and convergence downwind), and enhance entrainment velocity $w _ {\text{ent}}$ across the capping inversion—mixing free-tropospheric air of concentration $c _ {\text{free}}$ into the control volume (Chelton et al., 2004; Small et al., 2008; Frenger et al., 2013).
- **Minimalist mitigation**:
  - Favor eddies with moderate thermal contrast $(\lvert \Delta\text{SST} \rvert \lesssim 1^\circ\text{C})$ beneath strong subtropical capping inversions, and flag or exclude periods where relative inter-period MBLH change exceeds $\eta _ {H,\max}$ (`UNSTABLE_WIND_OR_MBLH`).

#### 14. Onboard ASV vs. External Barometric Pressure $(P _ {\text{atm}})$ and Air Temperature $(T _ {\text{air}})$ Sensing

- **Effect size**: **2–6% column-mass error** if fixed standard-atmosphere defaults (20 °C, 101,325 Pa) are used; **0.2–0.5% residual difference** between onboard ASV ambient sensors and hourly meteorological reanalysis (**note**: **> 400% mole-fraction error** if internal NDIR optical-cell $P _ {\text{cell}}, T _ {\text{cell}}$ sensors are omitted).
- **Mechanism**: Pressure and temperature enter at two distinct stages:
  1. *Internal NDIR optical bench (mandatory onboard)*: Infrared absorption measures molecular density $(n _ {\text{CO} _ 2} \propto P _ {\text{cell}} / T _ {\text{cell}})$. A 1 hPa (0.1%) uncompensated cell-pressure shift alters a 420 ppm reading by 0.42 ppm (~450% of signal). Every NDIR analyzer must therefore include dedicated internal $P _ {\text{cell}}$ and $T _ {\text{cell}}$ compensation.
  2. *Ambient MBL column density scaling* $(\kappa _ {\text{CO} _ 2} H _ {\text{eff}})$: For a fixed geometric boundary-layer height $H _ {\text{MBL}}$, column air mass scales approximately as $P _ {\text{atm}} / T _ {\text{air}}$ (with $\partial \ln(\kappa _ {\text{CO} _ 2} H _ {\text{eff}}) / \partial \ln T _ {\text{air}} \approx -0.94$ at $H _ {\text{MBL}} = 1000\text{ m}$). Tropical (28 °C) or subpolar (8 °C) air therefore shifts column mass by 2.6–4.0% relative to the 20 °C fallback, and a ±20 hPa surface pressure system shifts it by ±2.0%. Modern reanalysis (ERA5) already constrains open-ocean $P _ {\text{atm}}$ within ~1 hPa (0.1%) and $T _ {\text{air}}$ within ~0.5–1 K (0.2–0.3%), but inexpensive low-power MEMS barometers and aspirated air/sea thermistors on each ASV eliminate reanalysis latency, capture squall/cold-pool fronts directly, and supply the air-sea temperature difference $(T _ {\text{air}} - T _ {\text{sea}})$ needed for Monin-Obukhov atmospheric stability corrections.
- **Minimalist mitigation**:
  - Require internal $P _ {\text{cell}}, T _ {\text{cell}}$ compensation inside every NDIR gas cell; include low-cost ambient $P _ {\text{atm}}$ (ported against dynamic wind-ram pressure) and radiation-shielded $T _ {\text{air}}$ + SST thermistors on the ASV weather mast, falling back to aligned reanalysis `p_atm_pa` and `t_air_k` (never constant 20 °C defaults in production) if an ambient thermistor fouls.

---

### 3.4 Evaluation of Upwind–Downwind ASV Swapping Protocol

A natural field validation protocol is to deploy the ASV fleet in fixed upwind and downwind stations for a first measurement period (Period 1), then **swap the upwind and downwind ASVs** for a second measurement period (Period 2). Because inter-ASV CO₂ bias is the largest potential error source in ACPF (Rank 1: 100–2,000% of signal), this crossover design has strong diagnostic value alongside clear operational trade-offs.

#### 1. What Swapping Solves (Bias Cancellation & Sign-Flip Falsification)

Let $\Delta c _ {\text{sig}}^{(p)} = c _ {\text{up}}^{(p)} - c _ {\text{down}}^{(p)}$ be the true cross-eddy CO₂ drawdown in period $p \in \lbrace 1, 2 \rbrace$, and let $\Delta b _ {UD}^{(p)} = \bar{b} _ U^{(p)} - \bar{b} _ D^{(p)}$ be the mean calibration offset between the Period 1 upwind group $(U)$ and downwind group $(D)$. Then:

$$
\Delta c _ {\text{obs}}^{(1)} = \Delta c _ {\text{sig}}^{(1)} + \Delta b _ {UD}^{(1)} + \epsilon^{(1)}, \qquad \Delta c _ {\text{obs}}^{(2)} = \Delta c _ {\text{sig}}^{(2)} - \Delta b _ {UD}^{(2)} + \epsilon^{(2)}
$$

- **Exact cancellation of static offsets**: Averaging Periods 1 and 2 gives $\frac{1}{2}(\Delta c _ {\text{obs}}^{(1)} + \Delta c _ {\text{obs}}^{(2)}) = \frac{1}{2}(\Delta c _ {\text{sig}}^{(1)} + \Delta c _ {\text{sig}}^{(2)}) + \frac{1}{2}(\Delta b _ {UD}^{(1)} - \Delta b _ {UD}^{(2)})$. Any time-invariant platform CO₂ bias (and symmetric anemometer speed/heading bias) cancels identically in concentration space—including post-rendezvous offsets introduced by transit shock or harbor-to-ocean thermal shifts that pre-deployment calibration rendezvous miss.
- **In-situ bias diagnostic & falsification test**: Half the difference $\frac{1}{2}(\Delta c _ {\text{obs}}^{(1)} - \Delta c _ {\text{obs}}^{(2)})$ directly isolates $\Delta b _ {UD}$ whenever the eddy signal is steady $(\Delta c _ {\text{sig}}^{(1)} \approx \Delta c _ {\text{sig}}^{(2)})$, providing a decisive **sign-flip test**: real ocean uptake keeps $\Delta c _ {\text{obs}} > 0$ after the swap, whereas an instrument-offset artifact reverses sign.

#### 2. Limitations, Confounding Risks, and Operational Costs

- **Non-stationary ocean & wind regimes**: In a naturally-fertilized bloom eddy, biological uptake $\Delta p\text{CO} _ 2$, wind speed $s _ {\text{poly}}$, and $H _ {\text{eff}}$ vary from week to week. Because $\Phi \propto H _ {\text{eff}} s _ {\text{poly}} \Delta c$, static CO₂ offsets cancel cleanly in flux space only if mean $H _ {\text{eff}} s _ {\text{poly}}$ matches across Periods 1 and 2, and genuine bloom decay between periods aliases into the raw half-difference as apparent bias. Solving jointly for per-ASV offsets $\hat{b} _ i(t)$ and flux across both periods ([acpf_math.md](acpf_math.md) Section 7.1 item 2) resolves this mismatch.
- **Linear vs. static sensor drift**: A two-period **AB** swap eliminates static bias but leaves half the linear temporal drift accumulated between period midpoints; canceling linear drift requires a three- or four-period **ABA** / **ABBA** reversal.
- **Cross-diameter transit downtime**: Micro-ASVs cruising at 0.5–1.0 m s⁻¹ (~40–85 km day⁻¹) require **2.5–5 days** to sail straight across a 200 km eddy, collapsing convex-hull compactness $Q _ {\text{iso}}$ and creating multi-day science gaps between periods.

#### 3. Practical Recommendation: 3-ASV Cyclic Perimeter Carousel Rotation

- **Verdict**: Upwind–downwind swapping is **highly valuable—and near-essential—for Phase 1's 3-ASV, single-CO₂-sensor-per-ASV fleet**, where no intra-hull dual-sensor cross-check exists to detect individual sensor drift. It complements (and does not replace) pre/post and periodic calibration rendezvous.
- **Preferred field execution (3-way cyclic carousel)**: Rather than cutting straight across the eddy interior, rotate the 3 ASVs synchronously **around the perimeter circumference** in 120° steps (`ABC -> BCA -> CAB`, ~3–5 days per 120° arc along a 220 km ring at 0.5–0.8 m s⁻¹) or maintain a continuous slow azimuthal patrol. Each vessel takes a turn at the downwind apex and both upwind flanks:
  - *Zero geometric downtime*: The equilateral triangle remains intact $(Q _ {\text{iso}} \approx 0.605)$ throughout the transition, and tangential motion along a circle is orthogonal to the outward edge normal $(\mathbf{w} _ {\text{asv}} \cdot \hat{\mathbf{n}} _ e \approx 0)$, adding negligible moving-boundary flux error.
  - *Individual single-sensor fault isolation*: Averaging the three cyclic configurations cancels **all three** static platform offsets $(b _ 1, b _ 2, b _ 3)$ identically because $\sum _ {i=1}^3 (b _ i - \bar{b}) = 0$, while comparing the three states directly identifies **which specific single-sensor ASV** has drifted (something a 2-ASV swap alone cannot disambiguate).
