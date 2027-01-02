"""Pytest test suite for ACPF CSV + JSON5 I/O and the acpf-run CLI."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import json5
import numpy as np
import polars as pl
import pytest

from perimeter_flux.config import ACPFConfig, ErrorBar
from perimeter_flux.geodesy import local_en_to_latlon, project_latlon_to_local_en
from perimeter_flux.ingest import CSV_DATETIME_FORMAT
from perimeter_flux.io import (
    main,
    read_ingested_asv_csv,
    read_met_csv,
    run_acpf_from_csv,
    write_acpf_output,
)
from perimeter_flux.pipeline import compute_acpf
from perimeter_flux.sample_data import ACAPULCO_EDDY_VERTICES

_T0 = datetime(2026, 6, 1, 0, 0, tzinfo=UTC)


def _write_synthetic_ingested_csv(
    csv_path: Path,
    *,
    n_asvs: int = 3,
    n_hours: int = 16,
    with_meta: bool = True,
    with_extra_temp: bool = False,
) -> Path:
    tri = [ACAPULCO_EDDY_VERTICES[0], ACAPULCO_EDDY_VERTICES[2], ACAPULCO_EDDY_VERTICES[4]]
    lats = [p[0] for p in tri]
    lons = [p[1] for p in tri]
    xy_m, origin_lat, origin_lon = project_latlon_to_local_en(lats, lons)
    center_lat, center_lon = local_en_to_latlon(np.zeros((1, 2)), origin_lat, origin_lon)

    # Align wind along the asv101 -> asv102 chord so 2-ASV diamond flux is finite
    dx = float(xy_m[1, 0] - xy_m[0, 0])
    dy = float(xy_m[1, 1] - xy_m[0, 1])
    d12 = math.hypot(dx, dy)
    u_wind = 7.0 * (dx / d12)
    v_wind = 7.0 * (dy / d12)

    rows: list[dict[str, object]] = []
    for idx in range(n_asvs):
        asv_id = f"asv10{idx + 1}"
        for h in range(n_hours + 1):
            if idx < 2:
                lat, lon = tri[idx]
                co2 = 420.0 - 0.15 * idx
            elif n_asvs == 3:
                # Full-time rover visiting asv101 then moving to eddy center
                lat, lon = tri[0] if h < 4 else (float(center_lat[0]), float(center_lon[0]))
                co2 = 420.5
            else:
                lat, lon = tri[idx % 3]
                co2 = 420.0
            row: dict[str, object] = {
                "timestamp": _T0 + timedelta(hours=h),
                "asv_id": asv_id,
                "latitude": lat,
                "longitude": lon,
                "co2_1": co2,
                "u_wind": u_wind,
                "v_wind": v_wind,
            }
            if with_extra_temp:
                row["air_temp_c"] = 25.0 + 0.1 * h
            rows.append(row)

    df = (
        pl.DataFrame(rows)
        .with_columns(pl.col("timestamp").cast(pl.Datetime("us", "UTC")))
        .sort(["timestamp", "asv_id"])
    )
    df.write_csv(csv_path, datetime_format=CSV_DATETIME_FORMAT)
    if with_meta:
        meta = {
            "title": "Ingested ASV data",
            "created_at": _T0.strftime(CSV_DATETIME_FORMAT),
            "provenance": {"sources": [{"requested_url": "https://example.com/raw.csv"}]},
            "manifest": {"output_filename": csv_path.name, "row_count": df.height},
        }
        csv_path.with_name(f"{csv_path.stem}.meta.json5").write_text(
            json5.dumps(meta, indent=2, quote_keys=False, allow_nan=True, trailing_commas=False) + "\n",
            encoding="utf-8",
        )
    return csv_path


class TestReaders:
    """Verify read_ingested_asv_csv and read_met_csv."""

    def test_read_ingested_asv_csv_with_and_without_meta_and_extra_columns(self, tmp_path: Path):
        csv_with_meta = _write_synthetic_ingested_csv(
            tmp_path / "sample.csv", n_asvs=3, n_hours=4, with_meta=True, with_extra_temp=True
        )
        df, meta = read_ingested_asv_csv(csv_with_meta)
        assert meta is not None
        assert meta["title"] == "Ingested ASV data"
        assert df.schema["timestamp"] == pl.Datetime("us", "UTC")
        assert "co2_2" in df.columns
        assert df["co2_2"].is_null().all()
        assert "air_temp_c" in df.columns

        csv_no_meta = _write_synthetic_ingested_csv(tmp_path / "plain.csv", n_asvs=2, n_hours=4, with_meta=False)
        df2, meta2 = read_ingested_asv_csv(csv_no_meta)
        assert meta2 is None
        assert df2.height == 2 * 5

    def test_read_ingested_asv_csv_missing_columns_raises(self, tmp_path: Path):
        bad = tmp_path / "bad.csv"
        bad.write_text("timestamp,asv_id\n2026-06-01T00:00:00Z,asv101\n", encoding="utf-8")
        with pytest.raises(ValueError, match="missing required columns"):
            read_ingested_asv_csv(bad)

    def test_read_met_csv_loads_required_and_optional_columns(self, tmp_path: Path):
        met_path = tmp_path / "met.csv"
        met_df = pl.DataFrame(
            {
                "timestamp": [_T0, _T0 + timedelta(hours=6), _T0 + timedelta(hours=12)],
                "mblh_m": [750.0, 800.0, 850.0],
                "t_air_k": [295.0, 296.0, 297.0],
            }
        ).with_columns(pl.col("timestamp").cast(pl.Datetime("us", "UTC")))
        met_df.write_csv(met_path, datetime_format=CSV_DATETIME_FORMAT)

        loaded = read_met_csv(met_path)
        assert loaded.schema["timestamp"] == pl.Datetime("us", "UTC")
        assert loaded.columns == ["timestamp", "mblh_m", "t_air_k"]
        assert loaded.height == 3


class TestWriterAndRunner:
    """Verify 5-CSV + .meta.json5 output bundle, auto rover defaults, and acpf-run CLI."""

    def test_write_acpf_output_creates_five_csvs_and_valid_json5_sidecar(self, tmp_path: Path):
        csv_path = _write_synthetic_ingested_csv(tmp_path / "in.csv", n_asvs=3, n_hours=16, with_meta=True)
        asv_df, input_meta = read_ingested_asv_csv(csv_path)
        cfg = ACPFConfig(rover_asv_id="auto")
        res = compute_acpf(asv_df, config=cfg)

        out_dir = tmp_path / "out"
        meta_path = write_acpf_output(
            res,
            out_dir,
            stem="eddy_run",
            config=cfg,
            max_error_bar=ErrorBar.TWO_ASV_EXTRAPOLATED,
            input_meta=input_meta,
            input_csv_path=csv_path,
        )
        assert meta_path == out_dir / "eddy_run.meta.json5"
        assert meta_path.exists()

        expected_files = ("summary.csv", "hourly.csv", "rendezvous.csv", "edges.csv", "aligned_asvs.csv")
        for fname in expected_files:
            assert (out_dir / fname).exists(), f"Missing {fname}"

        meta_text = meta_path.read_text(encoding="utf-8")
        assert "\n  title: " in meta_text
        assert '"title"' not in meta_text
        assert ",\n}" not in meta_text
        assert ",\n]" not in meta_text

        meta = json5.loads(meta_text)
        assert meta["title"]
        assert meta["provenance"]["input_csv"] == str(csv_path)
        assert meta["provenance"]["input_meta"]["title"] == "Ingested ASV data"
        assert meta["config"]["rover_asv_id_requested"] == "auto"
        assert meta["config"]["rover_asv_id_resolved"] == "asv103"
        assert meta["config"]["default_mblh_m"] == 700.0

        summary = meta["summary"]
        for key in (
            "measured_cdr_tco2",
            "measured_cdr_tco2_km2",
            "duration_scaled_cdr_tco2",
            "duration_scaled_cdr_tco2_km2",
        ):
            assert key in summary

        summary_csv = pl.read_csv(out_dir / "summary.csv", try_parse_dates=True)
        assert summary_csv.height == 1
        csv_m = float(summary_csv["measured_cdr_tco2"][0])
        meta_m = float(summary["measured_cdr_tco2"])
        assert math.isfinite(csv_m) and math.isclose(csv_m, meta_m, rel_tol=1e-9)
        csv_s = float(summary_csv["duration_scaled_cdr_tco2"][0])
        meta_s = float(summary["duration_scaled_cdr_tco2"])
        assert math.isfinite(csv_s) and math.isclose(csv_s, meta_s, rel_tol=1e-9)

        manifests = meta["manifests"]
        assert set(manifests.keys()) == {"summary", "hourly", "rendezvous", "edges", "aligned_asvs"}
        for name, entry in manifests.items():
            assert isinstance(entry["title"], str) and len(entry["title"]) > 0
            assert entry["filename"] == f"{name}.csv"
            assert entry["file_size"] == (out_dir / f"{name}.csv").stat().st_size
            assert isinstance(entry["columns"], dict) and len(entry["columns"]) > 0

        rdv_cols = manifests["rendezvous"]["columns"]
        for col in ("min_distance_km", "mean_distance_km", "std_co2_diff_ppm"):
            assert col in rdv_cols

    def test_run_acpf_from_csv_defaults_and_met_csv(self, tmp_path: Path):
        # 1 ASV raises ValueError under default auto rover mode
        csv_1 = _write_synthetic_ingested_csv(tmp_path / "one.csv", n_asvs=1, n_hours=4, with_meta=False)
        with pytest.raises(ValueError, match="at least 2"):
            run_acpf_from_csv(csv_1, tmp_path / "out_1")

        # 2 ASVs -> rover_asv_id resolves to None, default MBLH 700 m
        csv_2 = _write_synthetic_ingested_csv(tmp_path / "two.csv", n_asvs=2, n_hours=10, with_meta=False)
        res_2 = run_acpf_from_csv(csv_2, tmp_path / "out_2")
        assert res_2.rover_asv_id is None
        np.testing.assert_allclose(res_2.hourly["mblh_m"].to_numpy(), 700.0, rtol=1e-12)

        # 3 ASVs with 6-hourly met CSV -> auto selects asv103, interpolates 6-hourly MBLH cleanly
        csv_3 = _write_synthetic_ingested_csv(tmp_path / "three.csv", n_asvs=3, n_hours=12, with_meta=True)
        met_csv = tmp_path / "met6h.csv"
        pl.DataFrame(
            {
                "timestamp": [_T0, _T0 + timedelta(hours=6), _T0 + timedelta(hours=12)],
                "mblh_m": [800.0, 920.0, 1040.0],
            }
        ).with_columns(pl.col("timestamp").cast(pl.Datetime("us", "UTC"))).write_csv(
            met_csv, datetime_format=CSV_DATETIME_FORMAT
        )
        res_3 = run_acpf_from_csv(csv_3, tmp_path / "out_3", met_csv=met_csv)
        assert res_3.rover_asv_id == "asv103"
        expected_mblh = [800.0 + 20.0 * (h + 0.5) for h in range(12)]
        np.testing.assert_allclose(res_3.hourly["mblh_m"].to_numpy(), expected_mblh, atol=1e-12)

    def test_cli_main_runs_end_to_end(self, tmp_path: Path, capsys):
        csv_3 = _write_synthetic_ingested_csv(tmp_path / "cli_in.csv", n_asvs=3, n_hours=10, with_meta=True)
        out_dir = tmp_path / "cli_out"
        rc = main([str(csv_3), str(out_dir), "--stem", "demo", "--rover", "auto", "--mblh", "750"])
        assert rc == 0
        assert (out_dir / "demo.meta.json5").exists()
        assert (out_dir / "summary.csv").exists()
        meta = json5.loads((out_dir / "demo.meta.json5").read_text(encoding="utf-8"))
        assert meta["config"]["default_mblh_m"] == 750.0
        assert meta["config"]["rover_asv_id_resolved"] == "asv103"
        assert "demo.meta.json5" in capsys.readouterr().out
