# Eddy Carbon Phase 1

## Purpose

Analyze data from ocean ASVs (Autonomous Surface Vehicles) and satellite data to compute
Carbon Dioxide Removal Rate (CDDR).

## Method

The Atmospheric CO₂ Perimeter Flux (ACPF) method described in:

* [Measuring large-scale mCDR using a novel Atmospheric CO₂ Perimeter Flux (ACPF) method](https://www.frontiersin.org/journals/climate/articles/10.3389/fclim.2026.1941538/full#fig1)  
  ![ACPF diagram](doc/ACPF%20diagram%20310px.jpeg)

## Background

* [Localized ocean fertilization is not OIF....It’s vastly better](https://climaterestoration.substack.com/p/localized-ocean-fertilization-is) -- some of the evidence for the hypothesis that fertilizing downwelling eddies can remove Gt levels of CO₂
* [How Safe is Ocean Fertilization?](https://climaterestoration.substack.com/p/how-safe-is-ocean-fertilization)
* [OSHEN](https://www.oshendata.com/): [C-Star ASV Specifications](doc/2026-11-06-C-Star-specifications.pdf)  
  ![C-Star on the ocean](doc/c-star%20on%20the%20ocean.jpg)
  ![C-Stars in a raft](doc/c-stars%20in%20a%20raft.jpg)

## Initial Components

* ACPF pipeline technical documentation:
  * **[Scientific, Oceanographic, and Mathematical Background](doc/science_background.md)**
  * **[ACPF Unified Mathematical Symbol & Constant Glossary](doc/symbols.md)**
  * **[Phase 1 Field Experiment Protocol: Natural-Eddy ACPF Validation & Mapping (first deployment)](doc/phase1.md)**
  * **[ACPF Field Experiment Design & Signal-to-Noise Catalog](doc/measurement.md)**
  * **[Atmospheric CO₂ Perimeter Flux (ACPF) Mathematical Specification](doc/acpf_math.md)**
* Marimo notebook to visualize wind flow and ACPF analysis.

![a wind flow direction visualization](doc/visualization.png "initial wind flow direction visualization")

## Earth Data Visualization Tools

* [NASA Worldview](https://worldview.earthdata.nasa.gov/?v=-220.394549586033,-196.57913863316554,99.43043196175228,200.2567099899175&z=1&l=Reference_Labels_15m(hidden),Admin_Boundaries(hidden),DoS_International_Boundaries(hidden),Coastlines_15m(hidden),TOPEX-Poseidon_JASON_Sea_Surface_Height_Anomalies_US_West_Coast_GAFECC(hidden),TOPEX-Poseidon_JASON_Sea_Surface_Height_Anomalies_Reconstructed(hidden),TOPEX-Poseidon_JASON_Sea_Surface_Height_Anomalies_GDR_Cycles(hidden),JPL_MEaSUREs_L4_Sea_Surface_Height_Anomalies,S3B_OLCI_Chlorophyll_a(hidden),VIIRS_NOAA20_Chlorophyll_a(hidden),SEAWIFS_ORBVIEW-2_GAC_Chlorophyll_a,OCO-3_Carbon_Dioxide_Global_Mean_Difference,OCO-2_Carbon_Dioxide_Global_Mean_Difference(hidden),VIIRS_NOAA21_CorrectedReflectance_TrueColor(hidden),VIIRS_NOAA20_CorrectedReflectance_TrueColor(hidden),VIIRS_SNPP_CorrectedReflectance_TrueColor(hidden),MODIS_Aqua_CorrectedReflectance_TrueColor(hidden)&lg=true&t=2018-08-15-T19%3A35%3A28Z) showing Surface Height Anomalies
* [EU Copernicus Marine Service](https://data.marine.copernicus.eu/viewer/expert?view=viewer&crs=epsg%3A4326&t=1795737600000&z=-0.4940253794193268&center=-94.36356114148101%2C12.155881199162918&zoom=13.13073894055827&layers=H4sIAFkhF2sAA82S0U7CMBSG36XXA7oNEHcHiEBChAg3xJimtGVr0rVL26mT8O52yBwYw4UmhrumPafn.76cpx1QNmF6qJSmBkS7vQcELpieUhCB8Ww_6M9Q.6E.Wy_ny.v542jYX67QYrJGEPoIBu0WSVlqUKooioVCWVI0SK4RlluCYBP2QspitPDvGikKXDnstgzD6BVbptELE4pwWwAPGFsItsDaciKYy2F1zjzwPpWUvYEogB7gZSAkAlcsVLwkWDAQbbEwru7QPcGWJMxVffYSJZROcXYAoUwa5jptoplJlHB3O2CLzH0BYlu_pNjNgc3bMHBnLkEkcyGcDG5GlFsu41WSpxuJuThO3Xu.UjcYD4.qet.UbWLSIPhLXdA5Mxf6fotyYzhxYSsvYe0F.uSFmwmnjr1y8s8wKrgAYzL3fsLSrln862ORub3Asi03qALp1CDhGUiV_3o5pCoTVyDdGqR9dSDZ9hIIScQJyE0N0vnbaj1.ANz9OVUwBQAA&basemap=bathymetry&objv2=H4sIAFkhF2sAA7WPQWvDMAyF.4tOG2TF6ZKy5DwGY4WV7ThC8BotMyS2qyiFUPLfK7u0UOi1J_H3nvw9.RzANFBC7VIFCfyh5pFwgFIMnjyK9XbSxG3R9cg0QXkxN85YFmvrHDXGao67T6lSi9UqXz5nSZot8ixTRV7NCXhyHolNSF2Tre7Df.UHzHMlKNL_P4bq9kWF2Wu.1hPSe1zqlqFPCH173EZt.8CPIg7j74D8avov3H3ukcg0gWbHrjubG93iGm3LkSC1TkUCSB4yixvA.B7AQq6dqyP3pQjlhQEAAA--) and [more ocean data viewers](https://marine.copernicus.eu/access-data/)
* [NullSchool Earth](https://earth.nullschool.net/#current/ocean/surface/currents/orthographic=-111.04,18.08,1697) wind, weather, and ocean conditions
* [Ocean Chlorophyll Data Explorer](https://oceanchlorophyll.com/)
* [F4CR-CDRR](https://github.com/F4CR/f4cr-cdrr/tree/main)
* [Web-based visualization of CO2 satellite data](https://github.com/F4CR/visualization)

## Instructions

### Set up

* `uv sync` # Create or update a Python virtual environment in the `.venv` folder and
  install/update all the library and tool dependencies listed in `pyproject.toml`.
* `uv sync --no-dev` # Create a production-only environment without dev dependencies.
* Launching PyCharm should notice the virtual environment and offer to use it. If PyCharm is already running, click the Python Interpreter selector in the bottom-right status bar. Built-in PyCharm terminal windows will automatically activate the virtual environment.
* `uv sync --upgrade-package numpy --upgrade-package numpy-typing-compat --upgrade-package scipy` # An example of upgrading interdependent version-locked transitive dependencies.
* `uv sync --upgrade` # Upgrade all packages.

### Run Tests

* `uv run pytest` # Run the unit tests. Add `-v` for verbose output.
  * `uv run pytest tests/perimeter_flux/test_simulator.py -v` # Run the 96-hour benchmarks and verify the results.
* `uv run ty check` or `uv run ty check src` # Run the `ty` type checker.
* `uv run ruff check .` # Run the `ruff` lint checker.
* `uv run ruff check --fix .` # Run `ruff` and auto-fix safe issues.
* `uv run ruff format --check .` # Check Python code formatting without modifying files.
* `uv run ruff format .` # Check Python code and fix formatting.
* `uv run marimo check notebooks` # Check the notebooks.
* `uv run rumdl check` # Lint-check markdown files.
* `uv run pytest && uv run ruff check . && uv run ty check` # Verify after upgrading packages.
* `./scripts/check_math.py` # Check the math expressions in Markdown files for portability.

### Run, Explore

* `uv run marimo run notebooks/acpf_exploration.py` # Run the ACPF-exploration Marimo notebook. Or run it in PyCharm, VS Code, or Antigravity IDE with the Marimo plugin.
  * View the outputs across 5 panels.
  * Select `multiday_ship_upwind` or `multiday_ship_interior` in the Scenario dropdown if you want to examine the 96-hour benchmark comparing the wind-travel-time estimator against the column-storage estimator.
  * Select `Strict Warm-Up (Science Default)` for the normal science-mode computation vs. `4 hr Startup Backfill (Diagnostics)` for the diagnostic mode that estimates CO2 that blew in before the (simulated) measurement stated.
* `uv run acpf-ingest` # Download and ingest ASV measurement data into "data/".
* `uv run acpf` # Run the ACPF analysis pipeline on ingested ASV data.
* `uv run acpf-benchmark` # Benchmark wind_travel_time against column_storage.
* `uv run acpf-bias-benchmark` # Benchmark measurement bias in 2 x 2 x 3 cases.

## Components TODO

* Filter the CDR measurement time range (but not the rendezvous or warm-up data) by a manually-specified date-time range for "positioned at the eddy."
* Output the Rover's data from scanning around the eddy.
* Download and use MBLH data.
* Get fine-grained wind data added to the mock ASV data or download it separately.
  Adjust ASV wind data to the 10m RSS height (U_10) standard to approximate external wind measurements.
* Get temperature (and maybe pressure) data added to the mock ASV data, then use it for CO2 sensor data compensation.
* Use the rendezvous data to apply sensor bias correction retroactively.
* Compare wind measurements during rendezvous.
* Update/add ACPF visualizations: ASV paths, wind, CDRR, sensor temperature compensation, sensor bias correction, ...
* When there are 3 station-keeper ASVs, extrapolate the triangle to a near-regular hexagon to get closer to the 2-ASV diamond and closer to a circle?
* More test cases.
* Compare interpolation methods.
* Use the sensor temperature reading to detect out-of-spec conditions (such as soaked with water)?
* Design visualizations/animations to make it clear how this method measures CDR (CO₂ removal rate); how CDR responds to changing conditions like shifting winds, barometric pressure, and air temperature; and more.
* Data of various types from various satellites become available with different delay times. Some sources provide less accurate "near real time" data within days, then provide more accurate data after more days or weeks.
* Filter/smooth measurement noise.
* More nuanced error bars.
