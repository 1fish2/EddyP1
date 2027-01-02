"""Pytest test suite for ACPF Altair chart builders and Marimo exploration notebook."""

from __future__ import annotations

import functools
import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import altair as alt
import polars as pl
import pytest

from perimeter_flux.charts import (
    ERROR_BAR_DOMAIN,
    build_co2_sensor_comparison_chart,
    build_hourly_cdrr_chart,
    build_method_comparison_chart,
    build_polygon_flux_map,
    build_sensor_reliability_table,
    build_storage_cancellation_chart,
    compute_kpis,
)
from perimeter_flux.config import ACPFConfig, ErrorBar, FluxMethod
from perimeter_flux.pipeline import compare_flux_methods, compute_acpf, summarize_window
from perimeter_flux.sample_data import IDL_EQUATOR_EDDY_VERTICES
from perimeter_flux.synthetic import SCENARIO_NAMES, generate_scenario


@functools.cache
def _cached_run(scenario_name: str, flux_method: FluxMethod = FluxMethod.WIND_TRAVEL_TIME):
    asv_df, met_df, meta = generate_scenario(scenario_name)
    cfg = ACPFConfig(flux_method=flux_method)
    res = compute_acpf(asv_df, met_df, config=cfg)
    win = summarize_window(res.hourly, timedelta(hours=6))
    return asv_df, met_df, meta, cfg, res, win


def _assert_valid_vegalite_json(chart: alt.TopLevelMixin) -> dict:
    """Validate Vega-Lite schema AND strict JSON compliance (no NaN or Infinity)."""
    spec = chart.to_dict(validate=True)
    # Strict JSON check rejects NaN / Infinity tokens that break browser rendering
    encoded = json.dumps(spec, allow_nan=False)
    assert len(encoded) > 0
    return spec


class TestAltairChartBuildersAcrossScenarios:
    """Validate all chart builders across every synthetic scenario (including 96-hr ship benchmarks)."""

    @pytest.mark.parametrize("scenario_name", SCENARIO_NAMES)
    def test_all_charts_valid_vegalite_for_scenario(self, scenario_name: str):
        _, _, meta, cfg, res, win = _cached_run(scenario_name)

        # 1. Hourly CDRR & ErrorBar Overview (with scalar or time-varying ground truth)
        hourly_chart = build_hourly_cdrr_chart(
            res.hourly,
            expected_cdrr_tco2_hr=meta.expected_cdrr_tco2_hr,
            ground_truth_df=meta.ground_truth_hourly,
        )
        hourly_spec = _assert_valid_vegalite_json(hourly_chart)
        assert "layer" in hourly_spec
        assert len(hourly_spec["layer"]) >= 3

        # 2. Selected-Hour Polygon, Normals & Per-Edge Flux Map
        mid_period = res.hourly["period_start"][res.hourly.height // 2]
        poly_chart = build_polygon_flux_map(res.edges, res.aligned_asvs, res.hourly, selected_period=mid_period)
        poly_spec = _assert_valid_vegalite_json(poly_chart)
        assert "layer" in poly_spec

        # 3. Flux Decomposition Panel (both WTT & COLUMN_STORAGE modes)
        storage_chart = build_storage_cancellation_chart(res.hourly, win)
        storage_spec = _assert_valid_vegalite_json(storage_chart)
        assert "vconcat" in storage_spec
        assert len(storage_spec["vconcat"]) == 2

        # 4. CO2 Sensor Pair Comparison Panel
        co2_chart = build_co2_sensor_comparison_chart(
            res.aligned_asvs, max_co2_sensor_diff_ppm=cfg.max_co2_sensor_diff_ppm
        )
        co2_spec = _assert_valid_vegalite_json(co2_chart)
        assert "vconcat" in co2_spec
        assert len(co2_spec["vconcat"]) == 2

    def test_both_flux_methods_and_method_comparison_chart_scopes(self):
        asv_df, met_df, meta, cfg, res_wtt, win_wtt = _cached_run("multiday_ship_upwind", FluxMethod.WIND_TRAVEL_TIME)
        _, _, _, _, res_stor, win_stor = _cached_run("multiday_ship_upwind", FluxMethod.COLUMN_STORAGE)
        assert "net_cdrr_tco2_hr" in res_wtt.hourly.columns
        assert "net_cdrr_tco2_hr" in res_stor.hourly.columns

        _assert_valid_vegalite_json(build_storage_cancellation_chart(res_wtt.hourly, win_wtt))
        _assert_valid_vegalite_json(build_storage_cancellation_chart(res_stor.hourly, win_stor))

        kpis = compute_kpis(
            res_wtt.hourly,
            expected_cdrr_tco2_hr=meta.expected_cdrr_tco2_hr,
            ground_truth_df=meta.ground_truth_hourly,
        )
        assert kpis["expected_cdrr_tco2_hr"] is not None
        assert math.isfinite(float(kpis["expected_cdrr_tco2_hr"]))
        assert kpis["mean_net_error_tco2_hr"] is not None
        assert kpis["mean_transit_hours"] is not None
        assert math.isfinite(float(kpis["mean_transit_hours"]))
        assert kpis["n_backfilled"] == 0

        comp = compare_flux_methods(asv_df, met_df, ground_truth_df=meta.ground_truth_hourly, config=cfg)
        for scope in ("post_warmup", "full_duration"):
            comp_chart = build_method_comparison_chart(comp, scope=scope)
            comp_spec = _assert_valid_vegalite_json(comp_chart)
            assert "vconcat" in comp_spec
            assert len(comp_spec["vconcat"]) == 2

        # Also validate comparison chart when ground_truth=None (e.g. combined_showcase)
        asv_c, met_c, _ = generate_scenario("combined_showcase")
        comp_no_gt = compare_flux_methods(asv_c, met_c, ground_truth_df=None)
        _assert_valid_vegalite_json(build_method_comparison_chart(comp_no_gt, scope="post_warmup"))

    def test_sharp_front_7asv_polygon_map_includes_interior_oshen7(self):
        asv_df, met_df, _ = generate_scenario("sharp_front_7asv")
        res = compute_acpf(asv_df, met_df)
        mid_period = res.hourly["period_start"][res.hourly.height // 2]

        poly_chart = build_polygon_flux_map(res.edges, res.aligned_asvs, res.hourly, selected_period=mid_period)
        spec = _assert_valid_vegalite_json(poly_chart)
        # Verify both hull and interior ASV roles are represented in the serialized datasets
        datasets_json = json.dumps(spec.get("datasets", {}))
        assert "Oshen1" in datasets_json
        assert "Oshen7" in datasets_json
        assert "Interior" in datasets_json
        assert "Hull" in datasets_json

    def test_two_asv_diamond_polygon_map_distinguishes_pseudo_asvs_and_sensor_qa_excludes_them(self):
        asv_df, met_df, meta = generate_scenario("two_asv_diamond")
        res = compute_acpf(asv_df, met_df)
        mid_period = res.hourly["period_start"][res.hourly.height // 2]

        poly_chart = build_polygon_flux_map(res.edges, res.aligned_asvs, res.hourly, selected_period=mid_period)
        poly_spec = _assert_valid_vegalite_json(poly_chart)
        poly_datasets = json.dumps(poly_spec.get("datasets", {}))
        assert "*Oshen1-Oshen2" in poly_datasets
        assert "*Oshen2-Oshen1" in poly_datasets
        assert "Pseudo-ASV" in poly_datasets
        assert "Hull" in poly_datasets

        # Dual-sensor QA table and chart must exclude synthetic * pseudo-ASVs
        rel_table = build_sensor_reliability_table(res.aligned_asvs)
        assert rel_table["asv_id"].to_list() == ["Oshen1", "Oshen2"]

        co2_spec = _assert_valid_vegalite_json(build_co2_sensor_comparison_chart(res.aligned_asvs))
        co2_datasets = json.dumps(co2_spec.get("datasets", {}))
        assert "*Oshen" not in co2_datasets
        assert "Oshen1" in co2_datasets
        assert "Oshen2" in co2_datasets

        # KPI summary with max_error_bar=TWO_ASV_EXTRAPOLATED includes all 2-ASV diamond periods
        kpis = compute_kpis(
            res.hourly,
            expected_cdrr_tco2_hr=meta.expected_cdrr_tco2_hr,
            max_error_bar=ErrorBar.TWO_ASV_EXTRAPOLATED,
        )
        assert kpis["n_stable"] == 0
        assert kpis["n_included"] == meta.n_hours
        assert kpis["mean_included_net_cdrr"] is not None
        assert math.isfinite(float(kpis["mean_included_net_cdrr"]))
        assert kpis["mean_net_error_tco2_hr"] is not None
        assert abs(float(kpis["mean_net_error_tco2_hr"])) < 1e-7

        # Misaligned wind (> max_extrapolated_wind_angle_deg) produces NaN edge fluxes that still render cleanly
        strict_res = compute_acpf(
            asv_df.with_columns(
                pl.col("v_wind").alias("u_wind"),
                (-pl.col("u_wind")).alias("v_wind"),
            ),
            met_df,
        )
        assert strict_res.hourly["lateral_cdrr_tco2_hr"].is_nan().all()
        _assert_valid_vegalite_json(
            build_polygon_flux_map(
                strict_res.edges,
                strict_res.aligned_asvs,
                strict_res.hourly,
                selected_period=mid_period,
            )
        )

    def test_idl_equator_scenario_renders_cleanly(self):
        asv_df, met_df, meta = generate_scenario("steady_drawdown", vertices=IDL_EQUATOR_EDDY_VERTICES)
        res = compute_acpf(asv_df, met_df)
        mid_period = res.hourly["period_start"][0]
        _assert_valid_vegalite_json(
            build_hourly_cdrr_chart(res.hourly, expected_cdrr_tco2_hr=meta.expected_cdrr_tco2_hr)
        )
        _assert_valid_vegalite_json(
            build_polygon_flux_map(res.edges, res.aligned_asvs, res.hourly, selected_period=mid_period)
        )

    def test_degraded_nan_period_and_empty_frames_do_not_crash(self):
        # Test a 2-ASV outage hour (no hull edges, NaN flux) in degraded_geometry_and_outages
        asv_df, met_df, _ = generate_scenario("degraded_geometry_and_outages")
        res = compute_acpf(asv_df, met_df)
        outage_hours = res.hourly.filter(pl.col("error_bar") == ErrorBar.TWO_ASV_EXTRAPOLATED)
        assert outage_hours.height > 0
        outage_ts = outage_hours["period_start"][0]

        _assert_valid_vegalite_json(
            build_polygon_flux_map(res.edges, res.aligned_asvs, res.hourly, selected_period=outage_ts)
        )

        # Test completely empty DataFrames
        empty_res = compute_acpf(asv_df.clear(), met_df.clear())
        empty_win = summarize_window(empty_res.hourly, timedelta(hours=3))
        _assert_valid_vegalite_json(build_hourly_cdrr_chart(empty_res.hourly))
        _assert_valid_vegalite_json(
            build_polygon_flux_map(
                empty_res.edges,
                empty_res.aligned_asvs,
                empty_res.hourly,
                selected_period=datetime(2026, 6, 1, 0, 0, tzinfo=UTC),
            )
        )
        _assert_valid_vegalite_json(build_storage_cancellation_chart(empty_res.hourly, empty_win))
        _assert_valid_vegalite_json(build_co2_sensor_comparison_chart(empty_res.aligned_asvs))


class TestSummaryTablesAndNotebookIntegrity:
    """Verify sensor reliability table, KPI summary, and Marimo notebook presence."""

    def test_sensor_reliability_table_and_kpis_on_dual_sensor_fault(self):
        asv_df, met_df, _ = generate_scenario("dual_co2_sensor_fault")
        res = compute_acpf(asv_df, met_df)

        table = build_sensor_reliability_table(res.aligned_asvs)
        assert table.height == 6
        oshen3 = table.filter(pl.col("asv_id") == "Oshen3")
        assert int(oshen3["n_flagged_periods"][0]) > 0
        assert int(oshen3["n_single_sensor_periods"][0]) > 0
        assert float(oshen3["max_finite_diff_ppm"][0]) > 5.0

    def test_single_sensor_fleet_charts_and_reliability_table_render_cleanly(self):
        asv_df, met_df, _ = generate_scenario("three_asv_single_sensor")
        res = compute_acpf(asv_df, met_df)

        table = build_sensor_reliability_table(res.aligned_asvs)
        assert table.height == 3
        assert (table["n_flagged_periods"] == 0).all()
        assert (table["n_single_sensor_periods"] == table["n_periods"]).all()
        assert table["max_finite_diff_ppm"].is_null().all() or table["max_finite_diff_ppm"].is_nan().all()

        _assert_valid_vegalite_json(build_co2_sensor_comparison_chart(res.aligned_asvs))
        _assert_valid_vegalite_json(build_hourly_cdrr_chart(res.hourly))

        kpis = compute_kpis(res.hourly, expected_cdrr_tco2_hr=None)
        assert kpis["n_periods"] == res.hourly.height
        assert kpis["n_stable"] is not None
        assert kpis["n_stable"] > 0
        assert kpis["mean_stable_lateral_cdrr"] is not None
        assert math.isfinite(kpis["mean_stable_lateral_cdrr"])

    def test_error_bar_domain_matches_enum_order(self):
        assert ERROR_BAR_DOMAIN == [eb.value for eb in ErrorBar]

    def test_no_duplicate_legend_fields_in_vconcat_charts(self):
        """Prevent Vega/Marimo Duplicate signal name errors on legend_selection_<field>_tuple."""
        asv_df, met_df, _ = generate_scenario("combined_showcase")
        res = compute_acpf(asv_df, met_df)
        win = summarize_window(res.hourly, timedelta(hours=6))

        def _active_legend_fields(spec: dict) -> list[str]:
            fields: list[str] = []

            def _walk(node: object) -> None:
                if isinstance(node, dict):
                    enc = node.get("encoding")
                    if isinstance(enc, dict):
                        for ch_name in ("color", "strokeDash", "shape", "fill"):
                            ch = enc.get(ch_name)
                            if (
                                isinstance(ch, dict)
                                and "field" in ch
                                and ch.get("legend", True) is not None
                                and ch.get("legend", True) is not False
                            ):
                                fields.append(str(ch["field"]))
                    for v in node.values():
                        _walk(v)
                elif isinstance(node, list):
                    for item in node:
                        _walk(item)

            _walk(spec)
            return fields

        storage_fields = _active_legend_fields(
            _assert_valid_vegalite_json(build_storage_cancellation_chart(res.hourly, win))
        )
        assert len(storage_fields) == len(set(storage_fields)), f"Duplicate legends: {storage_fields}"

        co2_fields = _active_legend_fields(
            _assert_valid_vegalite_json(build_co2_sensor_comparison_chart(res.aligned_asvs))
        )
        assert len(co2_fields) == len(set(co2_fields)), f"Duplicate legends: {co2_fields}"

        comp = compare_flux_methods(asv_df, met_df)
        comp_fields = _active_legend_fields(
            _assert_valid_vegalite_json(build_method_comparison_chart(comp, scope="post_warmup"))
        )
        assert len(comp_fields) == len(set(comp_fields)), f"Duplicate legends: {comp_fields}"

    def test_marimo_notebook_exists_and_is_valid_app(self):
        repo_root = Path(__file__).parent.parent.parent
        assert not (repo_root / "acpf_exploration.py").exists()
        nb_path = repo_root / "notebooks" / "acpf_exploration.py"
        assert nb_path.exists()
        source = nb_path.read_text(encoding="utf-8")
        assert "marimo.App" in source
        assert "build_hourly_cdrr_chart" in source
        assert "build_polygon_flux_map" in source
        assert "build_storage_cancellation_chart" in source
        assert "build_co2_sensor_comparison_chart" in source
        assert "build_method_comparison_chart" in source
        assert "flux_method_dropdown" in source
        # Every mo.ui.altair_chart call must disable auto legend_selection on composite charts
        assert source.count("mo.ui.altair_chart(") == source.count("legend_selection=False")

    def test_step_index_clamps_within_bounds(self):
        from perimeter_flux.charts import step_index

        assert step_index(5, 1, max_idx=10) == 6
        assert step_index(5, -1, max_idx=10) == 4
        assert step_index(0, -1, max_idx=10) == 0
        assert step_index(10, 1, max_idx=10) == 10
        assert step_index(0, -1, max_idx=0) == 0
        assert step_index(0, 1, max_idx=0) == 0
        assert step_index(3, -5, min_idx=2, max_idx=8) == 2
        assert step_index(3, 10, min_idx=2, max_idx=8) == 8
        with pytest.raises(ValueError, match="max_idx"):
            step_index(0, 1, min_idx=5, max_idx=3)

    def test_hour_slider_stepper_buttons_increment_decrement_and_render_right_of_slider(self):
        import importlib.util

        repo_root = Path(__file__).parent.parent.parent
        nb_path = repo_root / "notebooks" / "acpf_exploration.py"
        spec = importlib.util.spec_from_file_location("acpf_exploration_nb", nb_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        outputs, defs = module.app.run()

        hour_slider = defs["hour_slider"]
        hour_prev_btn = defs["hour_prev_btn"]
        hour_next_btn = defs["hour_next_btn"]
        get_hour_idx = defs["get_hour_idx"]
        max_hour_idx = defs["max_hour_idx"]

        assert max_hour_idx > 1
        initial_idx = max_hour_idx // 2
        assert hour_slider.value == initial_idx
        assert get_hour_idx() == initial_idx

        # Markdown-rendered button labels must decode to literal '<' and '>' (not empty blockquote)
        import html
        import re

        def _decoded_label(elem_html: str) -> str:
            match = re.search(r"data-label='([^']*)'", elem_html)
            assert match is not None
            return json.loads(html.unescape(match.group(1)))

        prev_label_html = _decoded_label(hour_prev_btn.text)
        next_label_html = _decoded_label(hour_next_btn.text)
        assert "&lt;" in prev_label_html
        assert "&gt;" in next_label_html
        assert "blockquote" not in next_label_html.lower()

        # Verify slider and buttons are defined in distinct cells so mo.state sync updates slider on click
        graph = module.app._graph
        slider_cells = graph.get_defining_cells("hour_slider")
        prev_cells = graph.get_defining_cells("hour_prev_btn")
        next_cells = graph.get_defining_cells("hour_next_btn")
        assert slider_cells
        assert prev_cells == next_cells
        assert slider_cells.isdisjoint(prev_cells)

        # Clicking '>' increments by 1; clicking '<' decrements by 1
        hour_next_btn._update(1)
        assert get_hour_idx() == initial_idx + 1
        hour_prev_btn._update(1)
        assert get_hour_idx() == initial_idx

        # Dragging slider updates shared state, and buttons step & clamp from that value
        hour_slider._update(0)
        assert get_hour_idx() == 0
        hour_prev_btn._update(2)
        assert get_hour_idx() == 0
        hour_next_btn._update(2)
        assert get_hour_idx() == 1

        hour_slider._update(max_hour_idx)
        assert get_hour_idx() == max_hour_idx
        hour_next_btn._update(3)
        assert get_hour_idx() == max_hour_idx
        hour_prev_btn._update(3)
        assert get_hour_idx() == max_hour_idx - 1

        # Panel 2 display output places '<' and '>' to the right of hour_slider
        panel2_html: str | None = next(
            (out.text for out in outputs if hasattr(out, "text") and "2. Selected-Hour Polygon" in out.text),
            None,
        )
        assert panel2_html is not None
        slider_pos = panel2_html.find(hour_slider._id)
        prev_pos = panel2_html.find(hour_prev_btn._id)
        next_pos = panel2_html.find(hour_next_btn._id)
        assert 0 <= slider_pos < prev_pos < next_pos


class TestRoverVisualizationAndNotebook:
    """Verify rover marker, trajectory trail, rendezvous links, role column, and notebook integration."""

    def test_polygon_map_renders_rover_trail_and_rendezvous_link(self):
        asv_df, met_df, _ = generate_scenario("rover_rendezvous")
        res = compute_acpf(asv_df, met_df, config=ACPFConfig(rover_asv_id="auto"))
        assert res.rover_asv_id == "Oshen4"
        assert res.rendezvous.height >= 2

        # Pick a period overlapping the first rendezvous interval (hour 0..3 near Oshen1)
        rdv_period = res.hourly["period_start"][0]
        poly_chart = build_polygon_flux_map(
            res.edges,
            res.aligned_asvs,
            res.hourly,
            selected_period=rdv_period,
            rendezvous_df=res.rendezvous,
        )
        spec = _assert_valid_vegalite_json(poly_chart)
        datasets_json = json.dumps(spec.get("datasets", {}))
        assert "Rover" in datasets_json
        assert "Oshen4" in datasets_json
        assert "Hull" in datasets_json
        assert "min_distance_km" in json.dumps(spec)

        # Sensor reliability table exposes role column distinguishing Rover vs Station-Keeper
        rel_table = build_sensor_reliability_table(res.aligned_asvs)
        assert "role" in rel_table.columns
        oshen4_role = rel_table.filter(pl.col("asv_id") == "Oshen4")["role"][0]
        oshen1_role = rel_table.filter(pl.col("asv_id") == "Oshen1")["role"][0]
        assert oshen4_role == "Rover"
        assert oshen1_role == "Station-Keeper"

    def test_notebook_includes_rover_controls_totals_and_runs_on_rover_scenario(self):
        import importlib.util

        repo_root = Path(__file__).parent.parent.parent
        nb_path = repo_root / "notebooks" / "acpf_exploration.py"
        source = nb_path.read_text(encoding="utf-8")
        assert "rover_dropdown" in source
        assert "summarize_acpf_totals" in source
        assert "rendezvous" in source.lower()
        assert source.count("mo.ui.altair_chart(") == source.count("legend_selection=False")

        spec = importlib.util.spec_from_file_location("acpf_exploration_nb_rover", nb_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        _, defs = module.app.run()
        assert "rover_dropdown" in defs
        assert "acpf_result" in defs
        assert "totals" in defs
