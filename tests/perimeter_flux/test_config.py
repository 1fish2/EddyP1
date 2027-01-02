"""Pytest test suite for ACPF configuration, constants, and ordered enumerations."""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError
from datetime import timedelta
from enum import StrEnum

import polars as pl
import pytest

from perimeter_flux.config import (
    DEFAULT_DIAMOND_OFFSET_RATIO,
    DEFAULT_MAX_CO2_SENSOR_DIFF_PPM,
    DEFAULT_MAX_EXTRAPOLATED_WIND_ANGLE_DEG,
    DEFAULT_MAX_INTERP_GAP,
    DEFAULT_MAX_MBLH_REL_CHANGE,
    DEFAULT_MAX_TRANSIT_TIME,
    DEFAULT_MAX_WIND_DIR_CHANGE_DEG,
    DEFAULT_MAX_WIND_SPEED_REL_CHANGE,
    DEFAULT_MBLH_M,
    DEFAULT_MET_MAX_INTERP_GAP,
    DEFAULT_MIN_HULL_AREA_M2,
    DEFAULT_MIN_HULL_COMPACTNESS,
    DEFAULT_MIN_WIND_CONSTANCY,
    DEFAULT_P_ATM_PA,
    DEFAULT_RENDEZVOUS_MAX_DISTANCE_M,
    DEFAULT_ROVER_ASV_ID,
    DEFAULT_STREAMTUBE_QUAD_ORDER,
    DEFAULT_T_AIR_K,
    DEFAULT_TIME_INTERVAL,
    DRY_AIR_GAS_CONSTANT,
    ERROR_BAR_DTYPE,
    KG_PER_S_TO_T_PER_HR,
    MIN_WIND_SPEED_EPS,
    MOLAR_MASS_CO2_KG,
    MOLAR_MASS_DRY_AIR_KG,
    PSEUDO_ASV_PREFIX,
    STANDARD_GRAVITY,
    UNIVERSAL_GAS_CONSTANT,
    WGS84_E2,
    WGS84_FLATTENING,
    WGS84_SEMI_MAJOR_M,
    ACPFConfig,
    ErrorBar,
    FluxMethod,
    InterpolationMethod,
    WindMode,
    is_pseudo_asv_id,
    resolve_rover_asv_id,
)


class TestConstants:
    """Verify exact physical, geodetic, temporal, and QA default constants."""

    def test_default_time_interval_and_gap(self):
        assert DEFAULT_TIME_INTERVAL == timedelta(hours=1)
        assert DEFAULT_MAX_INTERP_GAP == timedelta(hours=3)
        assert DEFAULT_MAX_INTERP_GAP == 3 * DEFAULT_TIME_INTERVAL
        assert DEFAULT_MET_MAX_INTERP_GAP == timedelta(hours=12)
        assert DEFAULT_MAX_TRANSIT_TIME == timedelta(hours=36)
        assert DEFAULT_STREAMTUBE_QUAD_ORDER == 4
        assert DEFAULT_MBLH_M == 700.0
        assert DEFAULT_ROVER_ASV_ID == "none"
        assert DEFAULT_RENDEZVOUS_MAX_DISTANCE_M == 20_000.0

    def test_wgs84_constants(self):
        assert WGS84_SEMI_MAJOR_M == 6_378_137.0
        assert math.isclose(WGS84_FLATTENING, 1.0 / 298.257223563, rel_tol=1e-15)
        expected_e2 = 2.0 * WGS84_FLATTENING - WGS84_FLATTENING**2
        assert math.isclose(WGS84_E2, expected_e2, rel_tol=1e-15)
        assert math.isclose(WGS84_E2, 0.00669437999014132, rel_tol=1e-12)

    def test_atmospheric_and_unit_constants(self):
        assert UNIVERSAL_GAS_CONSTANT == 8.314462618
        assert MOLAR_MASS_CO2_KG == 0.0440095
        assert MOLAR_MASS_DRY_AIR_KG == 0.0289644
        assert math.isclose(
            DRY_AIR_GAS_CONSTANT,
            UNIVERSAL_GAS_CONSTANT / MOLAR_MASS_DRY_AIR_KG,
            rel_tol=1e-15,
        )
        assert math.isclose(DRY_AIR_GAS_CONSTANT, 287.05796, rel_tol=1e-6)
        assert STANDARD_GRAVITY == 9.80665
        assert KG_PER_S_TO_T_PER_HR == 3.6
        assert DEFAULT_T_AIR_K == 293.15
        assert DEFAULT_P_ATM_PA == 101_325.0

    def test_derived_scale_height_and_co2_factor_sanity(self):
        # Cross-check against doc/acpf_math.md Section 5.5 reference numbers
        scale_height_m = DRY_AIR_GAS_CONSTANT * DEFAULT_T_AIR_K / STANDARD_GRAVITY
        assert math.isclose(scale_height_m, 8581.0, rel_tol=1e-3)

        eff_1000m = scale_height_m * (1.0 - math.exp(-1000.0 / scale_height_m))
        assert math.isclose(eff_1000m, 943.9, rel_tol=1e-3)

        kappa_co2 = 1e-6 * DEFAULT_P_ATM_PA * MOLAR_MASS_CO2_KG / (UNIVERSAL_GAS_CONSTANT * DEFAULT_T_AIR_K)
        assert math.isclose(kappa_co2, 1.8297e-6, rel_tol=1e-3)

    def test_default_qa_threshold_constants(self):
        assert MIN_WIND_SPEED_EPS == 1e-9
        assert DEFAULT_MIN_HULL_AREA_M2 == 1e6
        assert DEFAULT_MIN_HULL_COMPACTNESS == 0.05
        assert DEFAULT_MAX_CO2_SENSOR_DIFF_PPM == 2.0
        assert DEFAULT_MIN_WIND_CONSTANCY == 0.80
        assert DEFAULT_MAX_WIND_DIR_CHANGE_DEG == 30.0
        assert DEFAULT_MAX_WIND_SPEED_REL_CHANGE == 0.35
        assert DEFAULT_MAX_MBLH_REL_CHANGE == 0.25
        assert DEFAULT_DIAMOND_OFFSET_RATIO == 0.5
        assert DEFAULT_MAX_EXTRAPOLATED_WIND_ANGLE_DEG == 45.0

    def test_pseudo_asv_prefix_and_helper(self):
        assert PSEUDO_ASV_PREFIX == "*"
        assert is_pseudo_asv_id("*Oshen1-Oshen2") is True
        assert is_pseudo_asv_id("*Oshen2-Oshen1") is True
        assert is_pseudo_asv_id("Oshen1") is False
        assert is_pseudo_asv_id("Oshen1*Oshen2") is False
        assert is_pseudo_asv_id("") is False


class TestModeEnums:
    """Verify InterpolationMethod and WindMode StrEnums."""

    def test_interpolation_method_members(self):
        assert issubclass(InterpolationMethod, StrEnum)
        assert list(InterpolationMethod) == [
            InterpolationMethod.LINEAR,
            InterpolationMethod.PCHIP,
            InterpolationMethod.AKIMA,
        ]
        assert InterpolationMethod.LINEAR == "linear"
        assert InterpolationMethod.PCHIP == "pchip"
        assert InterpolationMethod.AKIMA == "akima"
        assert InterpolationMethod("pchip") is InterpolationMethod.PCHIP

    def test_wind_mode_members(self):
        assert issubclass(WindMode, StrEnum)
        assert list(WindMode) == [
            WindMode.UNIFORM_MEAN,
            WindMode.EXTERNAL,
            WindMode.PER_ASV,
        ]
        assert WindMode.UNIFORM_MEAN == "uniform_mean"
        assert WindMode.EXTERNAL == "external"
        assert WindMode.PER_ASV == "per_asv"
        assert WindMode("uniform_mean") is WindMode.UNIFORM_MEAN

    def test_flux_method_members(self):
        assert issubclass(FluxMethod, StrEnum)
        assert list(FluxMethod) == [
            FluxMethod.WIND_TRAVEL_TIME,
            FluxMethod.COLUMN_STORAGE,
        ]
        assert FluxMethod.WIND_TRAVEL_TIME == "wind_travel_time"
        assert FluxMethod.COLUMN_STORAGE == "column_storage"
        assert FluxMethod("wind_travel_time") is FluxMethod.WIND_TRAVEL_TIME
        assert FluxMethod("column_storage") is FluxMethod.COLUMN_STORAGE


class TestErrorBar:
    """Verify ErrorBar severity ordering in Python and Polars pl.Enum."""

    EXPECTED_ORDER: tuple[ErrorBar, ...] = (
        ErrorBar.STABLE,
        ErrorBar.UNSTABLE_WIND_OR_MBLH,
        ErrorBar.CO2_SENSOR_DISCREPANCY,
        ErrorBar.TWO_ASV_EXTRAPOLATED,
        ErrorBar.INSUFFICIENT_ASVS,
    )

    def test_members_and_string_values(self):
        assert issubclass(ErrorBar, StrEnum)
        assert list(ErrorBar) == list(self.EXPECTED_ORDER)
        assert [m.value for m in ErrorBar] == [
            "stable",
            "unstable_wind_or_mblh",
            "co2_sensor_discrepancy",
            "two_asv_extrapolated",
            "insufficient_asvs",
        ]
        assert ErrorBar.STABLE == "stable"
        assert hash(ErrorBar.STABLE) == hash("stable")

    def test_python_severity_ordering_overrides_lexicographical(self):
        # Alphabetically "co2_sensor_discrepancy" < "stable", but by severity STABLE < CO2_SENSOR_DISCREPANCY.
        assert ErrorBar.STABLE < ErrorBar.CO2_SENSOR_DISCREPANCY
        assert ErrorBar.CO2_SENSOR_DISCREPANCY > ErrorBar.STABLE

        for i, low in enumerate(self.EXPECTED_ORDER):
            for j, high in enumerate(self.EXPECTED_ORDER):
                assert (low < high) is (i < j)
                assert (low <= high) is (i <= j)
                assert (low > high) is (i > j)
                assert (low >= high) is (i >= j)

    def test_python_sorted_min_max(self):
        shuffled = [
            ErrorBar.TWO_ASV_EXTRAPOLATED,
            ErrorBar.STABLE,
            ErrorBar.INSUFFICIENT_ASVS,
            ErrorBar.CO2_SENSOR_DISCREPANCY,
            ErrorBar.UNSTABLE_WIND_OR_MBLH,
        ]
        assert sorted(shuffled) == list(self.EXPECTED_ORDER)
        assert min(shuffled) is ErrorBar.STABLE
        assert max(shuffled) is ErrorBar.INSUFFICIENT_ASVS
        assert (
            max(
                ErrorBar.STABLE,
                ErrorBar.UNSTABLE_WIND_OR_MBLH,
                ErrorBar.CO2_SENSOR_DISCREPANCY,
            )
            is ErrorBar.CO2_SENSOR_DISCREPANCY
        )

    def test_ordering_against_raw_str_raises_type_error(self):
        # Prevent silent fallback to lexicographical str comparisons.
        with pytest.raises(TypeError):
            _ = ErrorBar.STABLE < "co2_sensor_discrepancy"
        with pytest.raises(TypeError):
            _ = "co2_sensor_discrepancy" < ErrorBar.STABLE
        with pytest.raises(TypeError):
            _ = ErrorBar.STABLE <= "stable"
        with pytest.raises(TypeError):
            _ = ErrorBar.STABLE > "insufficient_asvs"
        with pytest.raises(TypeError):
            _ = ErrorBar.STABLE >= "stable"

    def test_polars_enum_dtype_sorting_and_filtering(self):
        assert ERROR_BAR_DTYPE == pl.Enum(ErrorBar)
        assert ERROR_BAR_DTYPE.categories.to_list() == [m.value for m in self.EXPECTED_ORDER]

        df = pl.DataFrame(
            {
                "hour": [0, 1, 2, 3, 4],
                "error_bar": pl.Series(
                    [
                        ErrorBar.INSUFFICIENT_ASVS,
                        ErrorBar.CO2_SENSOR_DISCREPANCY,
                        ErrorBar.STABLE,
                        ErrorBar.TWO_ASV_EXTRAPOLATED,
                        ErrorBar.UNSTABLE_WIND_OR_MBLH,
                    ],
                    dtype=ERROR_BAR_DTYPE,
                ),
            }
        )

        sorted_values = df.sort("error_bar")["error_bar"].to_list()
        assert sorted_values == [m.value for m in self.EXPECTED_ORDER]

        acceptable = df.filter(pl.col("error_bar") <= ErrorBar.UNSTABLE_WIND_OR_MBLH)
        assert acceptable["error_bar"].to_list() == [
            ErrorBar.STABLE.value,
            ErrorBar.UNSTABLE_WIND_OR_MBLH.value,
        ]

        # Reflected operator with ErrorBar on the left of a Polars expression
        acceptable_reflected = df.filter(ErrorBar.UNSTABLE_WIND_OR_MBLH >= pl.col("error_bar"))
        assert acceptable_reflected["hour"].to_list() == acceptable["hour"].to_list()

        severe = df.filter(pl.col("error_bar") > ErrorBar.CO2_SENSOR_DISCREPANCY)
        assert severe["error_bar"].to_list() == [
            ErrorBar.INSUFFICIENT_ASVS.value,
            ErrorBar.TWO_ASV_EXTRAPOLATED.value,
        ]

    def test_polars_enum_rejects_unknown_category(self):
        with pytest.raises((pl.exceptions.InvalidOperationError, pl.exceptions.ComputeError)):
            pl.Series(["not_a_valid_error_bar"], dtype=ERROR_BAR_DTYPE)


class TestACPFConfig:
    """Verify ACPFConfig defaults, immutability, slots, and validation."""

    def test_default_config_values(self):
        cfg = ACPFConfig()
        assert cfg.time_interval == DEFAULT_TIME_INTERVAL
        assert cfg.max_interp_gap == DEFAULT_MAX_INTERP_GAP
        assert cfg.interpolation_method is InterpolationMethod.LINEAR
        assert cfg.wind_mode is WindMode.UNIFORM_MEAN
        assert cfg.flux_method is FluxMethod.WIND_TRAVEL_TIME
        assert cfg.max_transit_time == DEFAULT_MAX_TRANSIT_TIME
        assert cfg.startup_backfill_window is None
        assert cfg.min_hull_area_m2 == DEFAULT_MIN_HULL_AREA_M2
        assert cfg.min_hull_compactness == DEFAULT_MIN_HULL_COMPACTNESS
        assert cfg.max_co2_sensor_diff_ppm == DEFAULT_MAX_CO2_SENSOR_DIFF_PPM
        assert cfg.min_wind_constancy == DEFAULT_MIN_WIND_CONSTANCY
        assert cfg.max_wind_dir_change_deg == DEFAULT_MAX_WIND_DIR_CHANGE_DEG
        assert cfg.max_wind_speed_rel_change == DEFAULT_MAX_WIND_SPEED_REL_CHANGE
        assert cfg.max_mblh_rel_change == DEFAULT_MAX_MBLH_REL_CHANGE
        assert cfg.diamond_offset_ratio == DEFAULT_DIAMOND_OFFSET_RATIO
        assert cfg.max_extrapolated_wind_angle_deg == DEFAULT_MAX_EXTRAPOLATED_WIND_ANGLE_DEG
        assert cfg.default_t_air_k == DEFAULT_T_AIR_K
        assert cfg.default_p_atm_pa == DEFAULT_P_ATM_PA
        assert cfg.default_mblh_m == DEFAULT_MBLH_M
        assert cfg.met_max_interp_gap == DEFAULT_MET_MAX_INTERP_GAP
        assert cfg.rover_asv_id == DEFAULT_ROVER_ASV_ID
        assert cfg.rendezvous_max_distance_m == DEFAULT_RENDEZVOUS_MAX_DISTANCE_M

    def test_frozen_and_slots(self):
        cfg = ACPFConfig()
        assert not hasattr(cfg, "__dict__")
        with pytest.raises(FrozenInstanceError):
            # Intentionally mutate a frozen dataclass to raise the exception
            # noinspection dataclass
            cfg.min_hull_area_m2 = 5e5  # ty: ignore[invalid-assignment]

    def test_valid_custom_boundary_values(self):
        cfg = ACPFConfig(
            time_interval=timedelta(minutes=30),
            max_interp_gap=timedelta(minutes=15),  # Valid: raw gap guard tighter than period step
            interpolation_method=InterpolationMethod.PCHIP,
            wind_mode=WindMode.PER_ASV,
            min_hull_area_m2=100.0,
            min_hull_compactness=1.0,
            max_co2_sensor_diff_ppm=0.5,
            min_wind_constancy=0.0,
            max_wind_dir_change_deg=180.0,
            max_wind_speed_rel_change=0.5,
            max_mblh_rel_change=0.5,
            diamond_offset_ratio=0.5,
            max_extrapolated_wind_angle_deg=90.0,
            default_t_air_k=298.15,
            default_p_atm_pa=100_000.0,
        )
        assert cfg.time_interval == timedelta(minutes=30)
        assert cfg.max_interp_gap == timedelta(minutes=15)
        assert cfg.interpolation_method is InterpolationMethod.PCHIP
        assert cfg.wind_mode is WindMode.PER_ASV
        assert cfg.diamond_offset_ratio == 0.5
        assert cfg.max_extrapolated_wind_angle_deg == 90.0

        cfg_narrow_diamond = ACPFConfig(diamond_offset_ratio=0.1, max_extrapolated_wind_angle_deg=15.0)
        assert cfg_narrow_diamond.diamond_offset_ratio == 0.1
        assert cfg_narrow_diamond.max_extrapolated_wind_angle_deg == 15.0

        # Upper boundary for min_wind_constancy == 1.0
        cfg_strict_constancy = ACPFConfig(min_wind_constancy=1.0)
        assert cfg_strict_constancy.min_wind_constancy == 1.0

        cfg_lag = ACPFConfig(
            flux_method=FluxMethod.COLUMN_STORAGE,
            max_transit_time=timedelta(hours=24),
            startup_backfill_window=timedelta(hours=2),
        )
        assert cfg_lag.flux_method is FluxMethod.COLUMN_STORAGE
        assert cfg_lag.max_transit_time == timedelta(hours=24)
        assert cfg_lag.startup_backfill_window == timedelta(hours=2)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"time_interval": timedelta(0)},
            {"time_interval": timedelta(minutes=-10)},
            {"max_interp_gap": timedelta(0)},
            {"max_interp_gap": timedelta(seconds=-1)},
            {"max_transit_time": timedelta(0)},
            {"max_transit_time": timedelta(hours=-1)},
            {"startup_backfill_window": timedelta(0)},
            {"startup_backfill_window": timedelta(minutes=-30)},
            {"min_hull_area_m2": 0.0},
            {"min_hull_area_m2": -100.0},
            {"min_hull_area_m2": float("nan")},
            {"min_hull_area_m2": float("inf")},
            {"min_hull_compactness": 0.0},
            {"min_hull_compactness": -0.1},
            {"min_hull_compactness": 1.01},
            {"min_hull_compactness": float("nan")},
            {"max_co2_sensor_diff_ppm": 0.0},
            {"max_co2_sensor_diff_ppm": -1.0},
            {"max_co2_sensor_diff_ppm": float("nan")},
            {"max_co2_sensor_diff_ppm": float("inf")},
            {"min_wind_constancy": -0.01},
            {"min_wind_constancy": 1.01},
            {"min_wind_constancy": float("nan")},
            {"max_wind_dir_change_deg": 0.0},
            {"max_wind_dir_change_deg": -5.0},
            {"max_wind_dir_change_deg": 180.1},
            {"max_wind_dir_change_deg": float("nan")},
            {"max_wind_speed_rel_change": 0.0},
            {"max_wind_speed_rel_change": -0.1},
            {"max_wind_speed_rel_change": float("inf")},
            {"max_mblh_rel_change": 0.0},
            {"max_mblh_rel_change": -0.2},
            {"max_mblh_rel_change": float("nan")},
            {"diamond_offset_ratio": 0.0},
            {"diamond_offset_ratio": -0.1},
            {"diamond_offset_ratio": 0.51},
            {"diamond_offset_ratio": float("nan")},
            {"diamond_offset_ratio": float("inf")},
            {"max_extrapolated_wind_angle_deg": 0.0},
            {"max_extrapolated_wind_angle_deg": -5.0},
            {"max_extrapolated_wind_angle_deg": 90.1},
            {"max_extrapolated_wind_angle_deg": float("nan")},
            {"max_extrapolated_wind_angle_deg": float("inf")},
            {"default_t_air_k": 0.0},
            {"default_t_air_k": -273.15},
            {"default_t_air_k": float("nan")},
            {"default_p_atm_pa": 0.0},
            {"default_p_atm_pa": -1000.0},
            {"default_p_atm_pa": float("inf")},
            {"default_mblh_m": 0.0},
            {"default_mblh_m": -100.0},
            {"default_mblh_m": float("nan")},
            {"default_mblh_m": float("inf")},
            {"met_max_interp_gap": timedelta(0)},
            {"met_max_interp_gap": timedelta(hours=-1)},
            {"rendezvous_max_distance_m": 0.0},
            {"rendezvous_max_distance_m": -500.0},
            {"rendezvous_max_distance_m": float("nan")},
            {"rendezvous_max_distance_m": float("inf")},
            {"rover_asv_id": ""},
            {"rover_asv_id": "   "},
            {"rover_asv_id": "*Oshen1-Oshen2"},
        ],
    )
    def test_invalid_numeric_or_interval_bounds_raise_value_error(self, kwargs):
        with pytest.raises(ValueError):
            ACPFConfig(**kwargs)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"time_interval": 3600},
            {"max_interp_gap": 10800},
            {"met_max_interp_gap": 43200},
            {"rover_asv_id": None},
            {"interpolation_method": "linear"},
            {"wind_mode": "uniform_mean"},
            {"flux_method": "wind_travel_time"},
            {"max_transit_time": 36.0},
            {"startup_backfill_window": 2.0},
        ],
    )
    def test_invalid_types_raise_type_error(self, kwargs):
        with pytest.raises(TypeError):
            ACPFConfig(**kwargs)


class TestResolveRoverAsvId:
    """Verify resolve_rover_asv_id handling for none, auto, last, and explicit IDs."""

    def test_none_mode_returns_none_regardless_of_count(self):
        assert resolve_rover_asv_id([], "none") is None
        assert resolve_rover_asv_id(["Oshen1"], "none") is None
        assert resolve_rover_asv_id(["Oshen1", "Oshen2"], "none") is None
        assert resolve_rover_asv_id(["Oshen1", "Oshen2", "Oshen3"], "none") is None
        assert resolve_rover_asv_id(["Oshen1", "*Oshen1-Oshen2", "Oshen2", "Oshen3"], "none") is None

    def test_auto_mode_requires_two_and_selects_last_when_three_or_more(self):
        with pytest.raises(ValueError, match="at least 2"):
            resolve_rover_asv_id([], "auto")
        with pytest.raises(ValueError, match="at least 2"):
            resolve_rover_asv_id(["Oshen1"], "auto")
        with pytest.raises(ValueError, match="at least 2"):
            resolve_rover_asv_id(["Oshen1", "*Oshen1-Oshen2", "*Oshen2-Oshen1"], "auto")

        assert resolve_rover_asv_id(["Oshen2", "Oshen1"], "auto") is None
        assert resolve_rover_asv_id(["Oshen1", "Oshen2", "Oshen1"], "auto") is None
        assert resolve_rover_asv_id(["Oshen3", "Oshen1", "Oshen2"], "auto") == "Oshen3"
        assert resolve_rover_asv_id(["Oshen4", "Oshen1", "Oshen3", "Oshen2", "*Oshen1-Oshen2"], "auto") == "Oshen4"

    def test_last_mode_requires_three_real_asvs(self):
        for ids in ([], ["Oshen1"], ["Oshen1", "Oshen2"], ["Oshen1", "Oshen2", "*Oshen1-Oshen2"]):
            with pytest.raises(ValueError, match="at least 2 station-keepers|at least 3"):
                resolve_rover_asv_id(ids, "last")

        assert resolve_rover_asv_id(["Oshen3", "Oshen1", "Oshen2"], "last") == "Oshen3"
        assert resolve_rover_asv_id(["asv102", "asv101", "asv103", "asv101"], "last") == "asv103"

    def test_explicit_id_validation(self):
        assert resolve_rover_asv_id(["Oshen1", "Oshen2", "Oshen3"], "Oshen2") == "Oshen2"
        assert resolve_rover_asv_id(["Oshen1", "Oshen2", "Oshen3", "Oshen4"], "Oshen1") == "Oshen1"

        with pytest.raises(ValueError, match="not found|unknown"):
            resolve_rover_asv_id(["Oshen1", "Oshen2", "Oshen3"], "Oshen9")
        with pytest.raises(ValueError, match="at least 2 station-keepers|at least 3"):
            resolve_rover_asv_id(["Oshen1", "Oshen2"], "Oshen2")
        with pytest.raises(ValueError, match="reserved|pseudo"):
            resolve_rover_asv_id(["Oshen1", "Oshen2", "Oshen3"], "*Oshen1-Oshen2")
        with pytest.raises(ValueError, match="non-empty"):
            resolve_rover_asv_id(["Oshen1", "Oshen2", "Oshen3"], "  ")
