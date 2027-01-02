# Phase 1 Field Experiment Protocol: Natural-Eddy ACPF Validation & Mapping

This document specifies the field experimental design, sensor engineering audit, ASV routing protocol, parameter selections, and data-processing workflow for **Phase 1, Deployment 1** of the Atmospheric CO₂ Perimeter Flux (ACPF) program.

- **Phase 1 definition**: Measuring natural, unfertilized air-sea Carbon Dioxide Removal Rate (CDRR, $\Phi _ {\text{nat}}$) in coherent downwelling ocean eddies—and in comparable non-eddy background ocean patches—*prior* to any intentional Downwelling Eddy Fertilization (DEF).
- **Deployment 1 priorities** (ordered):
  1. Validate the ACPF measurement method end-to-end in the open ocean (including `WIND_TRAVEL_TIME` flux estimation, in-situ calibration rendezvous, and 2-ASV vs. 3-ASV geometry).
  2. Measure natural CDRR in a coherent downwelling eddy off Acapulco over a 3-month (~90-day) campaign.
  3. Produce a **coarse-grain 2D spatial map of CDRR and sea-surface temperature (SST)** across the eddy interior and flanks (prioritized over maximizing precision on a single whole-eddy integral).
- **Companion documents & hardware datasheets**:
  - General ACPF SNR catalog: [measurement.md](measurement.md)
  - Mathematical pipeline & `WIND_TRAVEL_TIME` specification: [acpf_math.md](acpf_math.md)
  - Unified symbol glossary: [symbols.md](symbols.md) and oceanographic background: [science_background.md](science_background.md)
  - ASV platform datasheet: [2026-11-06-C-Star-specifications.pdf](2026-11-06-C-Star-specifications.pdf)
  - CO₂ sensor datasheet: [Vaisala GMP252-Datasheet-B211567EN-H.pdf](Vaisala%20GMP252-Datasheet-B211567EN-H.pdf)
  - Dual-wavelength NDIR operating principle: [Vaisala CARBOCAP Technology](https://www.vaisala.com/en/vaisala-carbocapr-technology)

---

## 1. Site Environment, Target Eddy & Hardware Baseline

### 1.1 Acapulco / Eastern Tropical North Pacific (ETNP) Conditions

- **Meteorological steadiness**: Offshore of Acapulco, air temperature (~27 °C), barometric pressure (~1013 hPa), and relative humidity (~75–85% RH) are unusually steady, with a diurnal temperature range of ~1 °C year-round. Approximately 80% of the time, winds blow steadily **from the ENE within ±22°**, making a wind-aligned transect geometry highly favorable for ACPF's $\beta _ w \le 45^\circ$ alignment gate ([acpf_math.md](acpf_math.md) Section 5.6).
- **Anticyclonic eddy dynamics (critical operational constraint)**: Mesoscale anticyclonic (warm-core) eddies shed along the Mexican Pacific / Tehuantepec coast typically have diameters $D _ {\text{eddy}} \approx 150\text{–}250\text{ km}$ (reference $D _ {\text{eddy}} = 200\text{ km}$, $R _ {\text{eddy}} = 100\text{ km}$), persist for 3–6+ months, carry clockwise rim swirl currents of **0.3–0.8 m s⁻¹** (~25–70 km day⁻¹), and **translate offshore (WSW/W) at ~9–15 km day⁻¹** (~800–1,350 km over 90 days).
  - *Implication 1 (Lagrangian waypoints)*: All station-keeping and scan-line waypoints **must be defined in eddy-following coordinates** updated every 24–72 hr from near-real-time satellite Sea Surface Height Anomaly (SSHA) and SST—never fixed geographic coordinates.
  - *Implication 2 (Recovery logistics)*: Because ENE winds blow *toward* the WSW, the eddy translates roughly downwind; mission logistics must plan either for offshore recovery (~1,000 km WSW after 90 days) or a mid-campaign handoff to a newly detached coastal eddy if nearshore recovery is required.

### 1.2 Fleet & Sensor Specifications

Deployment 1 uses **3 Oshen C-Star micro-ASVs**, each carrying **one Vaisala CARBOCAP GMP252 CO₂ probe** (single-CO₂-sensor configuration; 1-active-sensor records are treated as normal `STABLE` in `EddyP1`).

| Subsystem | Specification (From Datasheets & Deployment Inputs) | Phase 1 Operational Implication |
| :--- | :--- | :--- |
| **ASV Hull & Propulsion** ([C-Star Spec](2026-11-06-C-Star-specifications.pdf)) | 1.38 m LOA (1.30 m hull), 0.74 m wing-sail height, < 0.83 m draught, 56–58 kg; wind + electric motor; top speed 2.5 kn (1.29 m s⁻¹); nominal cruise ~3.5 km hr⁻¹ (0.97 m s⁻¹ = 84 km day⁻¹). | Downwind/reaching cruise ~80–85 km day⁻¹; sailing dead upwind requires tacking (effective VMG ~50–65 km day⁻¹) or battery-limited motor assist. |
| **Power & Comms** ([C-Star Spec](2026-11-06-C-Star-specifications.pdf)) | 52 W solar panel, 1.28 kWh battery; Iridium Short Burst Data (SBD) telemetry. | GMP252 draws 0.4 W typical / 0.5 W max (~9.6 Wh day⁻¹, < 1% of battery), leaving power budget ample for continuous CO₂ logging. |
| **C-Star MetOcean Suite** ([C-Star Spec](2026-11-06-C-Star-specifications.pdf)) | Barometer: ±0.4 hPa abs, ±0.08 hPa rel (0.1 hPa res). Air T: ±0.3 °C (0.1 °C res). RH: ±2% RH (1% res). Wind: 0.3 m s⁻¹ RMSE, ±3°. SST (0.7 m) & skin T (0.1 m): ±0.1 °C (0.01 °C res). $H _ s$: 0.16 m RMSE. | Dual-depth SST (0.1 m & 0.7 m) maps the warm-core eddy thermal footprint directly along every transect. Low mast height (< 1 m) requires `WindMode.EXTERNAL` reanalysis MBL-mean winds for bulk flux transport. |
| **CO₂ Optical Bench** ([GMP252 Spec](Vaisala%20GMP252-Datasheet-B211567EN-H.pdf)) | Second-generation dual-wavelength CARBOCAP NDIR (non-incandescent IR source); 0–10,000 ppm range; IP65 PBT housing, heated optics, PTFE filter (response $T _ {90} < 1\text{ min}$, < 3 min with spray shield); 55 g; RS-485 Modbus. | Dual-wavelength reference cancels common-mode lamp aging without zero-gas scrubbers. Probe is designed for industrial/HVAC ranges—requires sub-ppm verification (Section 2.3). |
| **CO₂ Accuracy, Stability & Noise** ([GMP252 Spec](Vaisala%20GMP252-Datasheet-B211567EN-H.pdf)) | Factory accuracy (0–3,000 ppm): ±40 ppm. Long-term stability spec: ±60 ppm yr⁻¹ (~0.16 ppm day⁻¹ max spec). Sampling: 0.5 Hz, ~2 ppm sample noise; hourly average sent via Iridium SBD. | Large static factory offset (±40 ppm) and up to ~0.16 ppm day⁻¹ drift make frequent inter-ASV calibration rendezvous mandatory. |

---

## 2. Critical Pre-Deployment Engineering & Signal-to-Noise Audit

Before locking in field waypoints, four quantitative checks must be resolved so Phase 1 measurements are scientifically defensible.

### 2.1 Signal Magnitude Sanity Check ("0.5 Mt day⁻¹" vs. Air-Sea Physics)

At Acapulco open-ocean conditions (with $D _ {\text{eddy}} = 200\text{ km}$, $T _ {\text{air}} = 27^\circ\text{C}$, $P _ {\text{atm}} = 101{,}325\text{ Pa}$, $\kappa _ {\text{CO} _ 2} = 1.787 \times 10^{-6}\text{ kg}\thinspace \text{m}^{-3}\thinspace \text{ppm}^{-1}$, $H _ {\text{MBL}} = 1000\text{ m} \implies H _ {\text{eff}} = 945.2\text{ m}$, and $s _ {\text{poly}} = 7\text{ m}\thinspace \text{s}^{-1}$), the lateral flux sensitivity is:

$$
S _ {\text{lat}} = \gamma _ {\text{unit}}\thinspace \kappa _ {\text{CO} _ 2}\thinspace H _ {\text{eff}}\thinspace s _ {\text{poly}}\thinspace D _ {\text{eddy}} \approx 8{,}512\text{ tCO} _ 2\thinspace \text{hr}^{-1}\thinspace \text{ppm}^{-1} \approx 204.3\text{ ktCO} _ 2\thinspace \text{day}^{-1}\thinspace \text{ppm}^{-1}
$$

> [!WARNING]
> **Verify satellite / SOCAT flux units before deployment.** A rate of **0.5 Mt day⁻¹** (= 500,000 tCO₂ day⁻¹ = 20,833 tCO₂ hr⁻¹ = 182.5 Mt yr⁻¹) across a single 200 km eddy corresponds to $\Delta c _ {\text{sig}} \approx 2.45\text{ ppm}$ and exceeds the **physical upper bound** of Wanninkhof air-sea CO₂ uptake at 7 m s⁻¹ (~0.055 Mt day⁻¹ even if seawater $p\text{CO} _ 2$ dropped to 0 μatm) by roughly 9×. In addition, warm-core anticyclonic ETNP eddies often exhibit reduced uptake or net outgassing unless entraining nutrient-rich coastal upwelling filaments.

Because Phase 1 must succeed across the true signal regime, the protocol is designed against the full span of plausible natural-eddy magnitudes:

| Signal Regime / Unit Interpretation | Daily CDRR | Hourly CDRR $(\Phi _ {\text{net}})$ | Expected $\Delta c _ {\text{sig}}$ (200 km, 7 m s⁻¹) | Detectability with 1-Day GMP252 Diff Noise (0.014 ppm white-noise limit) |
| :--- | :--- | :--- | :--- | :--- |
| Stated value (if literally 0.5 Mt day⁻¹) | 500 kt day⁻¹ | 20,833 tCO₂ hr⁻¹ | 2.45 ppm | Immediate single-hour SNR > 35 (verify units!) |
| Physical Wanninkhof cap $(\Delta p\text{CO} _ 2 = -420\text{ }\mu\text{atm})$ | 55 kt day⁻¹ | 2,292 tCO₂ hr⁻¹ | 0.27 ppm | Strong single-day SNR ≈ 19 |
| Vigorous bloom / 0.5 Mt month⁻¹ (~17–20 kt day⁻¹) | 17–20 kt day⁻¹ | 694–833 tCO₂ hr⁻¹ | 0.080–0.098 ppm | Clear multi-day SNR ≈ 6–7 per day (needs sub-0.02 ppm drift) |
| 0.5 Mt over 90-day eddy lifetime | 5.6 kt day⁻¹ | 231 tCO₂ hr⁻¹ | 0.027 ppm | Requires multi-day (3–7 d) averaging + strict H₂O/P control |
| 0.5 Mt yr⁻¹ (weak natural eddy) | 1.4 kt day⁻¹ | 57 tCO₂ hr⁻¹ | 0.0067 ppm | Below practical GMP252 industrial-probe resolution |
| 0.5 kt day⁻¹ (if kt vs. Mt unit swap) | 0.5 kt day⁻¹ | 21 tCO₂ hr⁻¹ | 0.0024 ppm | Below GMP252 resolution; detects only localized strong filaments |

*Note*: Even if the target eddy exhibits **net outgassing** $(\Phi _ {\text{nat}} < 0)$ or alternating upwelling/downwelling filaments, ACPF validates identically on the magnitude and spatial sign of $\Delta c _ {\text{sig}}$.

### 2.2 Container Ship Exhaust Plumes (0.5–1 kt day⁻¹): Total Tonnage vs. Point-Source Spikes

A large container vessel burning 150–300 t day⁻¹ of bunker fuel emits ~0.5–1.0 kt CO₂ day⁻¹ (~21–42 tCO₂ hr⁻¹). Two caveats apply to treating ship noise as negligible:

1. **Relative tonnage**: Against a physically realistic natural eddy flux of 5–20 kt day⁻¹, a single ship transiting the interior represents **2.5–20%** of total daily flux (not 0.1–0.2%).
2. **Spatial concentration (dominant effect)**: Ship exhaust does not mix instantaneously across 200 km; it forms a narrow Gaussian puff (~1–10 km wide) that causes a **+2 to +50 ppm transient spike** when passing over a single ASV. Including even one unmasked +10 ppm spike in a 24-hr arithmetic average biases that day's mean by +0.42 ppm (4–15× a typical drawdown signal).

**Mitigation**: Always cross-reference AIS vessel tracks and apply hourly single-ASV outlier/kurtosis rejection *before* computing daily differential averages (see [measurement.md](measurement.md) Section 3.3, Factor 5).

### 2.3 GMP252 + C-Star Sub-ppm Engineering Audit (4 Mandatory Checks)

Because the Vaisala GMP252 is a 0–10,000 ppm industrial probe adapted here for sub-ppm differential oceanography, four hardware and data-pipeline controls are critical:

1. **White-Noise Averaging vs. Allan Deviation Floor & Telemetry Precision**:
   - At 0.5 Hz with $\sigma _ 1 = 2\text{ ppm}$ uncorrelated white noise:
     - **1 hr** $(N = 1{,}800)$: $\sigma _ {\text{hr}} = 0.047\text{ ppm}$ single sensor, $\sigma _ {\Delta,\text{hr}} = \sqrt{2}\thinspace \sigma _ {\text{hr}} = 0.067\text{ ppm}$ pairwise difference.
     - **12 hr** $(N = 21{,}600)$: $\sigma _ {\Delta,12\text{h}} = 0.019\text{ ppm}$.
     - **24 hr** $(N = 43{,}200)$: $\sigma _ {\Delta,24\text{h}} = 0.014\text{ ppm}$.
   - **Caveat**: $1 / \sqrt{N}$ reduction holds *only* for white noise. Flicker $(1/f)$ noise and slow optical/thermal drift impose an **Allan deviation floor** where longer averaging stops improving precision. Moreover, the PTFE filter + spray shield introduces a $T _ {90} \approx 1\text{–}3\text{ min}$ physical diffusion time constant, correlating adjacent 2 s atmospheric samples.
   - **Action**: Verify whether the planned extended lab and Monterey Bay field calibrations qualify as a **pairwise overlapping Allan deviation (OADEV)** test (Section 5.1) to measure the true pairwise noise floor, diurnal sensitivity, and drift rate $\sigma _ w$. Configure Oshen Iridium telemetry to transmit hourly averages with **≥ 0.01 ppm numeric precision** (never integer-rounded ppm), and log full 0.5 Hz (or 1-min) raw records to onboard flash memory for post-retrieval reprocessing.
2. **Water-Vapor Dilution & GMP252 Humidity Cross-Sensitivity (Highest Hardware Risk)**:
   - The GMP252 has **no internal humidity sensor and no gas dryer**. Off Acapulco (~27 °C, 80% RH), saturation vapor pressure is $e _ s(27^\circ\text{C}) = 35.7\text{ hPa}$, giving $e _ v \approx 28.5\text{ hPa}$ (where $x _ {\text{H} _ 2\text{O}} \approx 2.82$%, or ~28,200 ppm H₂O—nearly 70× the CO₂ concentration).
   - A **+1 °C SST contrast** between a warm-core eddy and surrounding ocean at 80% RH increases $x _ {\text{H} _ 2\text{O}}$ by 1.70 mmol mol⁻¹, diluting undried wet-air CO₂ by **-0.71 ppm** (overwhelming a 0.03–0.10 ppm ocean drawdown).
   - Meanwhile, the C-Star RH sensor specifies **±2% RH accuracy and 1% RH resolution**, which at 27 °C translates to **±0.30 ppm** (±0.15 ppm quantization) dry-air dilution uncertainty, while GMP252's uncompensated H₂O cross-talk is +0.05%/RH% (+0.21 ppm/%RH) and its compensated residual spec is ±0.7% (±2.9 ppm).
   - **Action**: Strongly evaluate integrating a passive counter-flow Nafion / desiccant sample drying stage (using GMP252's flow-through adapter `ASM212011SP`). If passive diffusion mounting without drying is retained for Deployment 1, log **raw uncompensated** GMP252 readings alongside ≥ 0.1% RH / 0.01 °C precision C-Star humidity/temperature data, cross-calibrate all three C-Star RH + T channels at every rendezvous, and apply an empirically calibrated psychrometric dry-air + H₂O cross-talk correction in post-processing.
3. **Barometric Pressure Compensation**:
   - The GMP252 has **no internal barometer**. Uncompensated pressure sensitivity is **+0.15% of reading / hPa = +0.63 ppm hPa⁻¹** at 420 ppm (compensated residual: ±0.015% / hPa = ±0.063 ppm hPa⁻¹).
   - The C-Star barometer specifies ±0.4 hPa absolute (0.25 ppm static offset, removed at rendezvous) and **±0.08 hPa relative** (±0.05 ppm uncompensated, ±0.005 ppm compensated).
   - **Action**: Feed live C-Star barometric pressure into GMP252 over RS-485 Modbus (or apply exact pressure compensation in post-processing from rendezvous-zeroed C-Star $P _ {\text{atm}}$ logged at 0.1 hPa resolution).
4. **Thermal Shielding, Wave-Spray Protection & Internal Compensation**:
   - GMP252 includes an internal temperature sensor (±0.05% of reading / °C = **±0.21 ppm °C⁻¹** residual when compensated, vs. -2.1 ppm °C⁻¹ uncompensated) and heated sensor optics to prevent internal condensation.
   - **Action**: Mount every GMP252 inside Vaisala's **radiation shield (`DTR250`)** + **spray shield (`ASM212017SP`)** (or an equivalent marine hydrophobic baffled enclosure) at the highest practical mast location clear of deck wash, because IP65 protects against spray jets but not wave submersion and solar heating on an unshielded PBT housing would create differential thermal bias across hulls.

---

## 3. Evaluation of the Simplified No-Swap 3-ASV Rover Rendezvous Protocol

The protocol assigns **two full-time station-keeper ASVs** to hold opposite upwind $(U)$ and downwind $(D)$ ends of a wind-aligned scan line while the third ASV (**full-time Rover**, $R$) shuttles between them—including beyond-eddy-rim excursions—and performs periodic co-located calibration rendezvous at each endpoint without swapping station roles.

### 3.1 Key Strengths (Why This Protocol Fits Phase 1 Well)

#### 1. Zero measurement downtime and zero role-handoff gaps

Unlike a 3-way synchronized rendezvous (which collapses the perimeter for 3–6 days per check) or role-swapping relay protocols (which introduce handoff transitions), the two station-keepers continuously maintain a **constant-geometry** upwind–downwind `TWO_ASV_EXTRAPOLATED` diamond flux baseline across every leg.

#### 2. Full relative drift identifiability via rover-as-bridge rendezvous

Let A and B be the fixed station-keepers at $U$ and $D$, and let C be the full-time Rover. Starting at $t _ 0$ with an initial 3-way rendezvous (measuring $b _ A - b _ C$ and $b _ B - b _ C$), subsequent alternating endpoint visits produce the rendezvous sequence below:

| Visit | Endpoint | Station-Keeper | Rover | Observed Relative Offset |
| :---: | :---: | :---: | :---: | :--- |
| 0 | $U$ | A & B | C | $(b _ A - b _ C),\thinspace (b _ B - b _ C)$ *(3-way anchor)* |
| 1 | $D$ | B | C | $(b _ B - b _ C)$ |
| 2 | $U$ | A | C | $(b _ A - b _ C)$ |
| 3 | $D$ | B | C | $(b _ B - b _ C)$ |
| 4 | $U$ | A | C | $(b _ A - b _ C)$ |

- **Full linear-drift identifiability**: In the zero-sum linear-drift model (4 relative unknowns: 2 static offsets + 2 linear drift rates), visiting each station-keeper at least twice links both station-keepers through the Rover with full rank (4/4) and provides closure checks on repeated visits to detect step-changes or salt fouling.
- **Rover-as-bridge trade-off**: Because raw uncalibrated station-keeper differences $(c _ A - c _ B)$ do *not* passively cancel static offsets (unlike role-swapping or a 3-ASV carousel), accuracy depends directly on applying the rendezvous-derived bias corrections, and any nonlinear/step drift on the Rover between visits to $U$ and $D$ transfers into the relative offset estimate. Logging `min_distance_km`, `mean_distance_km`, and `std_co2_diff_ppm` for every rendezvous interval lets calibration weight closer, quieter passes more heavily.

#### 3. Direct 2D interior & beyond-rim mapping

Sweeping the Rover along the wind axis maps the **along-wind** CO₂ drawdown profile $c(x)$ and SST profile $\text{SST}(x)$—extending beyond the eddy rim on endpoint excursions to sample ambient background air—while shifting scan lines cross-wind maps the **cross-wind** eddy structure.

### 3.2 Key Limitations & Trade-Offs

1. **No passive static-offset cancellation**: If the calibration step is skipped, raw station-keeper differences retain full static offset $(b _ A - b _ B)$.
2. **One fewer perimeter vertex**: Dedicating one ASV as a full-time rover keeps a 3-ASV fleet at 2 perimeter station-keepers (`TWO_ASV_EXTRAPOLATED` diamond). Adding a 4th ASV upgrades the perimeter to a 3-station-keeper equilateral `STABLE` triangle (`r3_raw_4asv`, `r4_cal_4asv` in `uv run acpf-bias-benchmark`).
3. **Wingsail upwind aerodynamics**: Returning from $D \to U$ strictly along the wind axis would force heavy motor usage or short-tacking; a broad V-tack arc avoids this while mapping adjacent cross-wind strips.

### 3.3 Comparison of Candidate Phase 1 Protocols (Weighted Suitability Scores)

| Candidate Protocol | Zero Calibration Downtime? | Interior 2D Mapping? | Constant-Geometry Flux? | Wingsail Aerodynamics | Suitability Score (Phase 1 Goals) |
| :--- | :---: | :---: | :---: | :--- | :---: |
| **P1 (Adopted): No-Swap Straight-Downwind / V-Tack Upwind Rover** | Yes | High (streamlines, flanks & beyond-rim) | **Yes** (no role-handoff gaps) | Optimal (broad V-tack upwind; fast run downwind) | **0.55** |
| **P2: Role-Swapping Shuttle-Rover Relay** | Yes | Good (streamlines & flanks) | Partial (role handoffs at swaps) | Optimal | **0.25** |
| **P3: 3-ASV Perimeter Carousel + Periodic 3-Way Rendezvous** | No (3–6 d gap per rendezvous) | None (perimeter only) | Yes (3-ASV triangle, $Q _ {\text{iso}} = 0.605$) | Good (continuous reaching) | **0.15** |
| **P4: 2 Fixed Stations + 1 Free Lawnmower Mapper (No Rendezvous)** | No (uncalibrated $U – D$ drift) | High | Yes | Good | **0.05** |

---

## 4. Adopted Protocol & Selected Parameter Values

### 4.1 Adopted Design: No-Swap Straight-Downwind / V-Tack Upwind Rover

Phase 1 Deployment 1 adopts **2 full-time station-keepers** $(U$ and $D)$ **+ 1 full-time Rover** $(R)$ with no role-swapping, keeping the broad V-tack arc on upwind return legs and brief beyond-rim excursions:

- **Downwind Rover legs** (odd legs 1, 3, 5; $U \to D$): Sail **straight along the wind-aligned scan line** (fast broad-reach/run at ~84 km day⁻¹) to capture the 1D air-mass streamline profile of CO₂ and dual-depth SST through the eddy while `EddyP1` computes constant-geometry `TWO_ASV_EXTRAPOLATED` `WIND_TRAVEL_TIME` flux from $(U, D)$ alone.
- **Upwind Rover legs** (even legs 2, 4, 6; $D \to U$): Sail a **single broad V-tack arc** offset cross-wind to $y _ {\text{off}} = \pm 0.30\text{–}0.35\thinspace L$ (~60–75 km off-axis, ~31°–35° tack angle, alternating north and south) to match natural wingsail close-hauled performance and map adjacent cross-wind strips, plus brief excursions beyond the eddy rim near endpoints.

```mermaid
flowchart LR
    INIT["1. Pre-Measurement 3-Way Rendezvous\n24 hr at Upwind Vertex U1 (y = 0)"] --> DEPLOY["2. Setup (~2.6 d)\nA stays U1; B runs downwind to D1;\nRover C stays with A until B arrives"]
    DEPLOY --> DOWN["3. Odd Legs (U -> D, ~2.6 d)\nStraight downwind streamline map\n+ 2-ASV diamond WTT flux (A, B)"]
    DOWN --> RENDEZD["4. Rendezvous at D\n12 hr co-located check (B, C)\n+ beyond-rim excursion"]
    RENDEZD --> UP["5. Even Legs (D -> U, ~3.8 d)\nSingle broad V-tack (+/- 0.30 L)\n+ constant 2-ASV WTT flux (A, B)"]
    UP --> RENDEZU["6. Rendezvous at U\n12 hr co-located check (A, C)\n+ beyond-rim excursion"]
    RENDEZU -- "Repeat to target visits\n(6 on y=0; 3 on flanks)" --> DOWN
    RENDEZU -- "Line complete:\nbeam-reach shift (~0.5-1.5 d)" --> NEXT["7. Next Scan Line (y/R)\n0 -> +1/3 -> +2/3 -> +1.3 ctrl\n-> -1/3 -> -2/3"]
    NEXT --> DOWN
    NEXT -- "All lines done (~Day 88)" --> FINAL["8. Final 3-Way Rendezvous\n24 hr co-located drift anchor"]
```

### 4.2 Selected Values for All Open Parameters

| Open Parameter                                        | Selected Value                                                                                                                                                                                                                                 | Quantitative Justification                                                                                                                                                                                                                                                                                                                                                                                                                                               |
|:------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Pre-measurement 3-way rendezvous location**         | **Upwind vertex** $(U _ 1)$ **of Scan Line 1** (eddy center line, $y = 0$)                                                                                                                                                                     | Eliminates dead-upwind setup sailing: after 24 hr co-location, ASV A stays at $U _ 1$ (0 km transit), ASV B runs straight downwind to $D _ 1$ (~2.6 d), and ASV C stays co-located with A (extending the Allan-deviation baseline) until B arrives at $D _ 1$, then departs as Rover #1. By contrast, starting at the eddy center forces 110 km dead-upwind transit to $U _ 1$, and starting at $D _ 1$ forces 220 km dead-upwind transit.                               |
| **Initial & final 3-way rendezvous duration**         | **24 hr** (within 100–500 m, station-keeping without physical contact)                                                                                                                                                                         | Reduces 0.5 Hz pairwise white noise to 0.014 ppm and spans one complete diurnal solar/RH cycle to detect any differential thermal housing bias between hulls.                                                                                                                                                                                                                                                                                                            |
| **Mid-mission endpoint swap rendezvous duration**     | **12 hr active co-location** (within 100–500 m; total close-proximity window ~16 hr including approach/departure within < 5 km)                                                                                                                | 12 hr reduces pairwise white noise to **0.019 ppm** (within 0.005 ppm of a 24 hr hold) while cutting swap dwell time in half (~10–12 days saved across 21+ swaps). Extend to 24 hr only if pre-deployment Allan tests show diurnal thermal sensitivity > 0.05 ppm.                                                                                                                                                                                                       |
| **Scan-line baseline length $(L)$ & radial standoff** | **Circumscribed eddy chord across** $R _ {\text{ring}} = R _ {\text{eddy}} + 10\text{ km}$ (for $R _ {\text{eddy}} = 100\text{ km}$: $L = 220\text{ km}$ at $y=0$, 210 km at $\pm R/3$, 175 km at $\pm 2R/3$; 180 km on control line)          | Places $U$ and $D$ stations ~10–15 km outside the active eddy rim over background water, exceeding the downwind vertical convective mixing fetch $L _ {\text{mix}}$ ([measurement.md](measurement.md) Section 3.3, Factor 12) so 1 m intakes sample well-mixed MBL air.                                                                                                                                                                                                  |
| **Cross-wind scan-line spacing & count**              | **Step =** $R _ {\text{eddy}} / 3$ **(~33 km); 5 eddy scan lines + 1 non-eddy control line** at $y / R _ {\text{eddy}} \in \lbrace 0,\thinspace +1/3,\thinspace +2/3,\thinspace +1.3\text{ (control)},\thinspace -1/3,\thinspace -2/3 \rbrace$ | $R / 3$ gives 5 balanced eddy bands (center + inner/outer flanks on both sides) where adjacent bowed upwind arcs overlap to provide quasi-continuous 2D spatial coverage. Including **1 control line at** $+1.3\thinspace R _ {\text{eddy}}$ (~130 km off-center in ambient water) directly measures the non-eddy ocean background baseline as requested for Phase 1.                                                                                                    |
| **Scan-line ordering**                                | **Start at Center** $(y = 0) \to +1/3 \to +2/3 \to +1.3 \text{ control} \to -1/3 \to -2/3$                                                                                                                                                      | Starting at $y = 0$ captures maximum eddy drawdown SNR immediately in Weeks 1–3, de-risking method validation early even if hardware or weather interrupts Months 2–3. Cross-wind shifts sail on a fast **beam reach** (~80 km day⁻¹, only ~0.4 d per $R/3$ shift and ~2.0 d to cross from $+1.3\thinspace R$ back to $-1/3\thinspace R$).                                                                                                                               |
| **Swaps per scan line**                               | **6 swaps on Center Line** $(y = 0)$; **3 swaps on each flanking & control line** (total **21 swaps** across 6 lines)                                                                                                                          | On the primary center line $(y = 0)$, **6 swaps** (~22 d) completes one full 6-permutation cycle—giving exact algebraic cancellation of all 3 static offsets and 4 closure DOFs. Because the relay calibration chain stays **unbroken across beam-reach scan shifts**, **3 swaps** (~9–10 d) per flanking/control line still closes a complete 3-ASV calibration triangle loop per line while fitting all 6 scan lines inside 90 days with a healthy contingency buffer. |
| **Bowed upwind offset $(y _ {\text{off}})$**          | $\pm 0.30\thinspace L$ **(~55–65 km)** alternating north/south across successive upwind legs                                                                                                                                                   | Yields ~31° off-wind tack heading (+16.6% path length vs. straight line), preserves strong 2D triangle compactness $(Q _ {\text{iso}} \approx 0.40)$, and avoids dead-upwind battery drain.                                                                                                                                                                                                                                                                              |

### 4.3 Nominal 90-Day Deployment Timeline (200 km Eddy, $R _ {\text{ring}} = 110\text{ km}$)

Assuming downwind/reaching cruise $v _ {\text{down}} = 84\text{ km day}^{-1}$, bowed-upwind effective baseline VMG $v _ {\text{up}} = 55\text{ km day}^{-1}$ (conservative tacking without motor assist), 12 hr (0.5 d) swap holds, and 24 hr (1.0 d) initial/final 3-way rendezvous:

| Phase / Scan Line | Cross-Wind Offset $(y / R _ {\text{eddy}})$ | Chord Length $(L)$ | Swaps (Legs) | Shift Transit | Active Line Time | Cumulative Day |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Pre-measurement 3-way rendezvous at $U _ 1$ | 0.00 | — | — | — | 1.0 d | Day 1.0 |
| Initial setup (B sails $U _ 1 \to D _ 1$; A & C co-located) | 0.00 | 220 km | — | 2.6 d | — | Day 3.6 |
| **Scan Line 1 (Center — full 6-swap cycle)** | **0.00** | **220 km** | **6** (3 down, 3 up) | 0.0 d | **22.9 d** | **Day 26.5** |
| **Scan Line 2 (North inner flank)** | **+0.33** | **210 km** | **3** (2 down, 1 up) | 0.4 d | **10.3 d** | **Day 37.2** |
| **Scan Line 3 (North outer flank)** | **+0.67** | **175 km** | **3** (1 down, 2 up) | 0.4 d | **9.5 d** | **Day 47.1** |
| **Scan Line 4 (Non-eddy ambient control)** | **+1.30** | **180 km** | **3** (2 down, 1 up) | 0.8 d | **9.1 d** | **Day 57.0** |
| **Scan Line 5 (South inner flank)** | **-0.33** | **210 km** | **3** (1 down, 2 up) | 2.0 d | **11.1 d** | **Day 70.1** |
| **Scan Line 6 (South outer flank)** | **-0.67** | **175 km** | **3** (2 down, 1 up) | 0.4 d | **8.8 d** | **Day 79.3** |
| Final 3-way convergence + post-mission rendezvous | -0.67 $(U)$ | — | — | 1.5 d | 1.0 d | **Day 81.8** |
| **Contingency / weather margin (or $y = 0$ revisit)** | — | — | — | — | **8.2 d** | **Day 90.0** |

*Note on speed sensitivity*: If light electric-motor assist raises upwind VMG to ~70–75 km day⁻¹, nominal completion drops to ~72–74 days—creating ~16–18 days of buffer to either **revisit the center line** $(y = 0)$ in Month 3 (directly measuring temporal eddy evolution) or add a 4th swap on flanking lines.

---

## 5. End-to-End Execution, Calibration & Data Processing Protocol

### 5.1 Pre-Deployment Lab & Monterey Bay Calibration Checklist (Mandatory Go/No-Go Gates)

1. **Qualifying extended lab & Monterey Bay tests as an Allan deviation (OADEV) test**: Routine single-unit accuracy calibration does *not* automatically qualify as an Allan deviation test. Because individual GMP252 units are already undergoing extended lab and Monterey Bay field calibration, verify the six conditions below so those datasets yield valid **overlapping Allan deviation (OADEV)** curves $\sigma _ A(\tau)$:
   - **Constant gas (lab) vs. co-located pairwise differencing (Monterey Bay)**: In the lab, single-sensor OADEV requires a strictly constant gas stream (certified tank/manifold with stable $P, T, \text{RH}$—not room air). In Monterey Bay ambient air, real coastal CO₂ varies by 5–30+ ppm (sea breeze, upwelling), so a *single* probe's OADEV measures the atmosphere rather than the sensor; instead, **co-locate ≥ 2 (ideally all 3) flight GMP252 probes side-by-side** (or alongside a WMO-traceable Picarro/LI-COR reference) in the same air mass and compute OADEV on the **time-synchronized pairwise difference** $\Delta c _ {ij}(t) = c _ i(t) - c _ j(t)$ (or $c _ i - c _ {\text{ref}}$), which cancels ambient variability and directly measures ACPF's differential noise floor.
   - **Continuous duration rule** $(T _ {\text{test}} \ge 10\thinspace \tau _ {\max})$: Valid OADEV at averaging time $\tau _ {\max}$ requires at least 10× longer uninterrupted data (zero power cycles, zero mid-run zero/span adjustments). A 48–72 hr run constrains $\tau$ solidly to ~5–7 hr; an extended **7–14 day** uninterrupted Monterey Bay co-location directly characterizes the **12–24 hr** daily/rendezvous averaging regime.
   - **Unfiltered native 0.5 Hz logging**: Confirm GMP252 **filtering factor = `1.0`** (Modbus register `777` / Vaisala Insight *Advanced mode*, meaning 100% latest 2 s reading with no internal exponential smoothing), log full 32-bit float values (**≥ 0.01 ppm** precision, never integer-rounded), and keep inter-probe clock skew < 1–2 s so fast coastal CO₂ eddies do not leak into $\Delta c _ {ij}(t)$.
   - **Recorded environmental compensation state**: Log whether external $P, \text{RH}, \text{O} _ 2$ compensations are active or at GMP252 fixed defaults alongside co-located $P _ {\text{atm}}, T _ {\text{air}}, \text{RH}$, and internal probe temperature; compute OADEV *both* on raw uncompensated differences and after dry-air $P/T/\text{RH}$ correction to isolate sensor drift from humidity/pressure residuals.
   - **Flight-representative enclosure**: Conduct the Monterey Bay co-location inside the flight radiation shield (`DTR250`), spray shield (`ASM212017SP`), and any planned Nafion/desiccant dryer so solar heating and marine salt-aerosol effects appear in the test.
   - **Metrics to extract from the OADEV curve**:
     - *Minimum pairwise noise floor* $\sigma _ {A,\min}$ and *optimal averaging time* $\tau _ {\text{opt}}$: Check whether white-noise averaging (with a $\tau^{-1/2}$ slope) actually reaches the ~0.014–0.019 ppm theoretical 12–24 hr limit or hits a higher flicker floor.
     - *Diurnal thermal/RH bump at* $\tau \approx 12\text{ hr}$: A local peak near $\tau = 12\text{ hr}$ signals uncompensated 24 hr solar-heating or RH mismatch between probes (indicating 24 hr rather than 12 hr endpoint rendezvous are needed).
     - *Differential random-walk drift* $\sigma _ w$ (from the rising $+\frac{1}{2}$ branch at long $\tau$): Plug into $\sigma _ {\text{mean}}(T _ {\text{leg}}) = \sigma _ w \sqrt{T _ {\text{leg}} / 12}$ to confirm that a 3–4 day rover leg keeps calibration transfer error well below $\Delta c _ {\text{sig}}$.
2. **WMO-traceable two-point calibration**: Pre-calibrate all 3 GMP252 probes at ~380–400 ppm and ~450 ppm (bracketing marine ambient CO₂, not only 2,000 ppm factory span) and verify C-Star barometer, thermistor, and RH offsets side-by-side.
3. **Telemetry & storage verification**: Confirm Iridium SBD hourly packets preserve **≥ 0.01 ppm** CO₂ resolution, **0.1 hPa** pressure, **0.01 °C** SST, and **0.1 °C** air temperature, and verify continuous 0.5 Hz (or 1-min) onboard flash logging for post-recovery analysis.
4. **Eddy & SOCAT unit audit**: Re-verify the satellite/SOCAT natural-eddy CDRR benchmark units (Section 2.1) and identify a coherent, recently detached anticyclonic eddy off Acapulco via CMEMS/DUACS SSHA and GHRSST imagery clear of primary container-ship lanes.

### 5.2 At-Sea Operational Rules & Contingencies

- **Eddy-following waypoint refresh**: Every 24–72 hr, shore operations updates the eddy center $(\phi _ {\text{eddy}}, \lambda _ {\text{eddy}})$ from satellite SSHA/SST (cross-checked against the Rover's real-time 0.7 m SST transect peaks) and shifts the $(U, D)$ station coordinates accordingly.
- **Wind-axis alignment**: Orient scan lines along the prevailing ENE climatological wind axis (fixed per scan line to keep the 2D eddy map clean); if synoptic wind turns > 35° – 45° off-axis for > 24 hr, hold station until alignment returns (hours with $\beta _ w > 45^\circ$ on 2-ASV diamond legs are automatically gated by `EddyP1`).
- **Single-ASV outage fallback**: If 1 of the 3 ASVs fails mid-mission, the remaining 2 ASVs switch seamlessly to **2-ASV wind-aligned diamond operation** (`ErrorBar.TWO_ASV_EXTRAPOLATED`), executing periodic **2-ASV rendezvous + upwind–downwind swaps** every 10–14 days (cadence tuned from the measured $\sigma _ w$ in Section 5.1) to retain drift control.
- **Triggering early calibration check**: If any 3-swap triangle closure residual exceeds $3\thinspace \sigma _ {\text{closure}}$ (e.g., > 0.08–0.10 ppm) or GMP252 diagnostic telemetry indicates moisture/fouling, extend the next endpoint rendezvous to 24 hr and inspect both adjacent pairs immediately.

### 5.3 Post-Processing & 2D Eddy Mapping Pipeline

1. **Environmental compensation & dry-air conversion**: Apply rendezvous-calibrated C-Star $P _ {\text{atm}}$, $T _ {\text{air}}$, and RH corrections (or dried-air scaling if a Nafion/desiccant stage is installed) to convert raw GMP252 readings to true dry-air mole fraction $c _ i(t)$ before cross-platform differencing.
2. **Plume & stability QA**: Mask hourly windows with AIS vessel proximity (< 20–50 km upwind), single-ASV positive CO₂ spikes/high kurtosis, calm stagnation $(s _ {\text{poly}} < 2.0\text{ m}\thinspace \text{s}^{-1})$, or rapid MBLH shifts $(\eta _ H > 0.25)$.
3. **Joint relay drift estimation**: Fit a global piecewise-linear or Rauch–Tung–Striebel (RTS) Kalman smoother across the initial 3-way rendezvous, all ~21 endpoint swap rendezvous, and the final 3-way rendezvous to estimate relative per-ASV drift trajectories $\hat{b} _ i(t) - \bar{b}(t)$ and uncertainty bands—using the 3-swap triangle closure residuals as an independent goodness-of-fit audit.
4. **Lagrangian `WIND_TRAVEL_TIME` flux calculation**:
   - Feed drift-corrected, dry-air CO₂ and reanalysis MBL-mean winds (`WindMode.EXTERNAL`) + $H _ {\text{MBL}}$ into `EddyP1` (`FluxMethod.WIND_TRAVEL_TIME`; `COLUMN_STORAGE` is excluded operationally per [measurement.md](measurement.md) Section 1.3).
   - With `rover_asv_id` set to the full-time Rover (`"auto"` by default in `acpf-run`; it picks the alphabetically last `asv_id`), `EddyP1` excludes the Rover from the perimeter hull so flux is computed strictly on the constant-geometry station-keeper pair (3-ASV fleet: `r1_raw_3asv` / `r2_cal_3asv` in `uv run acpf-bias-benchmark`) or equilateral station-keeper triangle (4-ASV fleet: `r3_raw_4asv` / `r4_cal_4asv`), eliminating hull-switching transients while recording every rover rendezvous (`d <= 20 km`) in `rendezvous.csv`.
   - Aggregate hourly WTT flux into daily (24 hr) and per-scan-line means with propagated white-noise, rover-bridge drift, and meteorological error bars.
5. **Coarse-grain 2D eddy map reconstruction**:
   - Combine per-scan-line mean areal CDRR $\psi _ {\text{net}}(y)$ across the 5 eddy bands + 1 non-eddy control line with the Rover's downwind along-wind drawdown profiles $\partial c / \partial x$ and dual-depth SST transects $\text{SST}(x, y)$ in eddy-centered coordinates to map spatial CDRR variability across the eddy core, flanks, and ambient background ocean.
