"""Pytest test suite for satellite/ASV CSV ingestion and spatio-temporal wind filling."""

from __future__ import annotations

import gzip
import io
import math
import urllib.error
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from email.message import Message
from pathlib import Path
from typing import Self
from unittest.mock import patch

import json5
import numpy as np
import polars as pl
import pytest

from perimeter_flux.geodesy import latlon_to_ecef
from perimeter_flux.ingest import (
    OUTPUT_COLUMNS,
    TIME_TO_METERS_PER_HOUR,
    FetchResult,
    TransformResult,
    compose_dataset_url,
    enrich_wind_metrics,
    find_nearest_spatiotemporal,
    ingest_dataset,
    transform_asv_dataset,
)


def _brute_force_nearest(
    donor_xyz: np.ndarray,
    donor_t_m: np.ndarray,
    query_xyz: np.ndarray,
    query_t_m: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Reference exact oracle minimizing ||x_q - x_d||_2 + |t_q - t_d|."""
    diffs = query_xyz[:, None, :] - donor_xyz[None, :, :]
    spatial = np.linalg.norm(diffs, axis=2)
    temporal = np.abs(query_t_m[:, None] - donor_t_m[None, :])
    scores = spatial + temporal
    indices = np.argmin(scores, axis=1)
    min_scores = scores[np.arange(query_xyz.shape[0]), indices]
    return indices, min_scores


def _make_base_df(rows: Sequence[Mapping[str, object]]) -> pl.DataFrame:
    """Build a typed raw-style Polars DataFrame from row dicts."""
    return pl.DataFrame(
        rows,
        schema={
            "sounding_id": pl.String,
            "orbit": pl.String,
            "latitude": pl.Float64,
            "longitude": pl.Float64,
            "xco2": pl.Float64,
            "u_wind": pl.Float64,
            "v_wind": pl.Float64,
        },
    )


class TestComposeDatasetUrl:
    """URL builder tests for predigested OCO/ASV datasets."""

    def test_defaults_to_data_raw_and_encodes_spaces(self):
        url = compose_dataset_url(region="Baja", year=2026, start_month=1, end_month=3)
        assert url == (
            "https://oco.carbonviews.org/data/Baja%202026%2001%20to%2003/data_raw_Baja%202026%2001%20to%2003.csv"
        )

    def test_supports_custom_category(self):
        url = compose_dataset_url(
            region="Baja",
            year=2026,
            start_month=10,
            end_month=12,
            category="data_averaged",
        )
        assert url.endswith("/Baja%202026%2010%20to%2012/data_averaged_Baja%202026%2010%20to%2012.csv")


class _FakeResponse:
    def __init__(
        self,
        payload: bytes,
        url: str = "https://example.com/data.csv",
        headers: Mapping[str, str] | None = None,
    ):
        self._payload = payload
        self._url = url
        self.headers = Message()
        for key, value in (headers or {}).items():
            self.headers[key] = value

    def geturl(self) -> str:
        return self._url

    def read(self) -> bytes:
        return self._payload

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        return None


class TestFetchCsvBytes:
    """HTTP download, .csv.gz fallback, provenance capture, and gzip decompression checks."""

    def test_fetches_plain_csv(self):
        from perimeter_flux.ingest import fetch_csv_bytes

        raw = b"a,b\n1,2\n"
        fixed_time = datetime(2026, 1, 20, 8, 15, 30, tzinfo=UTC)
        fake_resp = _FakeResponse(
            raw,
            url="https://cdn.example.com/data.csv",
            headers={
                "Last-Modified": "Mon, 19 Jan 2026 12:00:00 GMT",
                "Content-Type": "text/csv; charset=utf-8",
            },
        )
        # noinspection unresolved-references
        with (
            patch("perimeter_flux.ingest.urllib.request.urlopen", return_value=fake_resp) as mock_open,
            patch("perimeter_flux.ingest.datetime") as mock_datetime,
        ):
            mock_datetime.now.return_value = fixed_time
            result = fetch_csv_bytes("https://example.com/data.csv")
        assert isinstance(result, FetchResult)
        assert isinstance(result.stream, io.BytesIO)
        assert result.stream.read() == raw
        assert result.requested_url == "https://example.com/data.csv"
        assert result.resolved_url == "https://cdn.example.com/data.csv"
        assert result.downloaded_at_utc == "2026-01-20T08:15:30Z"
        assert result.http_last_modified == "Mon, 19 Jan 2026 12:00:00 GMT"
        assert result.content_type == "text/csv; charset=utf-8"
        assert mock_open.call_count == 1

    def test_decompresses_gzipped_csv_response(self):
        from perimeter_flux.ingest import fetch_csv_bytes

        raw = b"a,b\n1,2\n"
        gz = gzip.compress(raw)
        # noinspection unresolved-references
        with patch("perimeter_flux.ingest.urllib.request.urlopen", return_value=_FakeResponse(gz)):
            result = fetch_csv_bytes("https://example.com/data.csv")
        assert result.stream.read() == raw
        assert result.http_last_modified is None
        assert result.content_type is None

    def test_falls_back_to_csv_gz_on_404(self):
        from perimeter_flux.ingest import fetch_csv_bytes

        raw = b"a,b\n3,4\n"
        gz = gzip.compress(raw)
        err = urllib.error.HTTPError(
            url="https://example.com/missing.csv",
            code=404,
            msg="Not Found",
            hdrs=Message(),
            fp=None,
        )
        seen_urls: list[str] = []

        def fake_urlopen(req):
            seen_urls.append(req.full_url)
            if len(seen_urls) == 1:
                raise err
            return _FakeResponse(
                gz,
                url="https://example.com/missing.csv.gz",
                headers={"Content-Type": "application/gzip"},
            )

        # noinspection unresolved-references
        with patch("perimeter_flux.ingest.urllib.request.urlopen", side_effect=fake_urlopen):
            result = fetch_csv_bytes("https://example.com/missing.csv")
        assert seen_urls == ["https://example.com/missing.csv", "https://example.com/missing.csv.gz"]
        assert result.requested_url == "https://example.com/missing.csv"
        assert result.resolved_url == "https://example.com/missing.csv.gz"
        assert result.content_type == "application/gzip"
        assert result.stream.read() == raw

    def test_reraises_non_404_http_error(self):
        from perimeter_flux.ingest import fetch_csv_bytes

        err = urllib.error.HTTPError(
            url="https://example.com/fail.csv",
            code=500,
            msg="Server Error",
            hdrs=Message(),
            fp=None,
        )
        # noinspection unresolved-references
        with (
            patch("perimeter_flux.ingest.urllib.request.urlopen", side_effect=err),
            pytest.raises(urllib.error.HTTPError),
        ):
            fetch_csv_bytes("https://example.com/fail.csv")


class TestEnrichWindMetrics:
    """Wind vector speed and angle calculations."""

    def test_filters_nulls_and_computes_speed_and_directions(self):
        df = pl.DataFrame(
            {
                "u_wind": [5.0, 0.0, None],
                "v_wind": [0.0, 4.0, 1.0],
            }
        )
        enriched = enrich_wind_metrics(df)
        assert enriched.height == 2
        assert enriched["wind_speed"].to_list() == pytest.approx([5.0, 4.0], rel=1e-9)
        assert enriched["wind_flow_deg"].to_list() == pytest.approx([90.0, 0.0], abs=1e-9)
        assert enriched["wind_dir_deg"].to_list() == pytest.approx([270.0, 180.0], abs=1e-9)


class TestFindNearestSpatiotemporal:
    """Exactness tests for the mixed L2-spatial + L1-temporal nearest-neighbor metric."""

    def test_prefers_l2_plus_l1_over_pure_l2_euclidean(self):
        # Donor 0: 22 km spatial, 0 km temporal -> L2 = 22.0 km, L2+L1 = 22.0 km (should win)
        # Donor 1: 15 km spatial, 15 km temporal -> L2 = 21.21 km (would win pure L2), L2+L1 = 30.0 km
        donor_xyz = np.array(
            [
                [22_000.0, 0.0, 0.0],
                [15_000.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        donor_t_m = np.array([0.0, 15_000.0], dtype=np.float64)
        query_xyz = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
        query_t_m = np.array([0.0], dtype=np.float64)

        idx = find_nearest_spatiotemporal(donor_xyz, donor_t_m, query_xyz, query_t_m)
        assert idx.shape == (1,)
        assert int(idx[0]) == 0

    def test_matches_brute_force_oracle_clustered_overpasses(self):
        rng = np.random.default_rng(42)
        # 5 overpass clusters spanning several days + scattered background donors
        cluster_centers_hr = np.array([0.0, 6.0, 24.0, 30.2, 72.0])
        donor_lats_list = []
        donor_lons_list = []
        donor_t_hr_list = []
        for center in cluster_centers_hr:
            count = 120
            donor_lats_list.append(rng.uniform(14.0, 22.0, count))
            donor_lons_list.append(rng.uniform(-108.0, -98.0, count))
            donor_t_hr_list.append(center + rng.uniform(-0.25, 0.25, count))
        # Exact-duplicate timestamp cluster
        donor_lats_list.append(rng.uniform(15.0, 20.0, 40))
        donor_lons_list.append(rng.uniform(-105.0, -100.0, 40))
        donor_t_hr_list.append(np.full(40, 12.0))

        donor_xyz = latlon_to_ecef(np.concatenate(donor_lats_list), np.concatenate(donor_lons_list))
        donor_t_m: np.ndarray = np.concatenate(donor_t_hr_list) * TIME_TO_METERS_PER_HOUR

        query_lats = rng.uniform(13.0, 23.0, 100)
        query_lons = rng.uniform(-109.0, -97.0, 100)
        query_t_hr = rng.uniform(-2.0, 75.0, 100)
        query_xyz = latlon_to_ecef(query_lats, query_lons)
        query_t_m = query_t_hr * TIME_TO_METERS_PER_HOUR

        got_idx = find_nearest_spatiotemporal(donor_xyz, donor_t_m, query_xyz, query_t_m)
        ref_idx, ref_scores = _brute_force_nearest(donor_xyz, donor_t_m, query_xyz, query_t_m)
        got_scores = np.linalg.norm(query_xyz - donor_xyz[got_idx], axis=1) + np.abs(query_t_m - donor_t_m[got_idx])

        np.testing.assert_allclose(got_scores, ref_scores, rtol=1e-12, atol=1e-9)
        assert got_idx.shape == ref_idx.shape

    def test_matches_brute_force_oracle_wide_time_span_and_idl(self):
        rng = np.random.default_rng(7)
        donor_lats = rng.uniform(-5.0, 5.0, 300)
        donor_lons = np.where(rng.random(300) < 0.5, rng.uniform(178.0, 180.0, 300), rng.uniform(-180.0, -178.0, 300))
        donor_t_m = rng.uniform(0.0, 200.0, 300) * TIME_TO_METERS_PER_HOUR
        donor_xyz = latlon_to_ecef(donor_lats, donor_lons)

        query_lats = rng.uniform(-5.0, 5.0, 50)
        query_lons = np.where(rng.random(50) < 0.5, rng.uniform(179.0, 180.0, 50), rng.uniform(-180.0, -179.0, 50))
        query_t_m = rng.uniform(-10.0, 210.0, 50) * TIME_TO_METERS_PER_HOUR
        query_xyz = latlon_to_ecef(query_lats, query_lons)

        got_idx = find_nearest_spatiotemporal(donor_xyz, donor_t_m, query_xyz, query_t_m)
        _, ref_scores = _brute_force_nearest(donor_xyz, donor_t_m, query_xyz, query_t_m)
        got_scores = np.linalg.norm(query_xyz - donor_xyz[got_idx], axis=1) + np.abs(query_t_m - donor_t_m[got_idx])

        np.testing.assert_allclose(got_scores, ref_scores, rtol=1e-12, atol=1e-9)

    def test_handles_empty_queries_and_rejects_empty_donors(self):
        donor_xyz = np.array([[1.0, 2.0, 3.0]], dtype=np.float64)
        donor_t_m = np.array([0.0], dtype=np.float64)
        empty_xyz = np.empty((0, 3), dtype=np.float64)
        empty_t_m = np.empty((0,), dtype=np.float64)

        assert find_nearest_spatiotemporal(donor_xyz, donor_t_m, empty_xyz, empty_t_m).shape == (0,)
        with pytest.raises(ValueError, match="donor"):
            find_nearest_spatiotemporal(empty_xyz, empty_t_m, donor_xyz, donor_t_m)

    def test_handles_single_donor(self):
        donor_xyz = np.array([[6_378_137.0, 0.0, 0.0]], dtype=np.float64)
        donor_t_m = np.array([10.0], dtype=np.float64)
        query_xyz = np.array([[0.0, 6_378_137.0, 0.0], [6_378_137.0, 0.0, 0.0]], dtype=np.float64)
        query_t_m = np.array([0.0, 10.0], dtype=np.float64)
        np.testing.assert_array_equal(
            find_nearest_spatiotemporal(donor_xyz, donor_t_m, query_xyz, query_t_m),
            np.array([0, 0], dtype=np.int64),
        )


class TestTransformAsvDataset:
    """Row selection, renaming, timestamp parsing, paired wind fill, and sorting."""

    def test_filters_extracts_renames_borrows_and_sorts(self, capsys):
        rows = [
            # Satellite donor near 12:00 UTC
            {
                "sounding_id": "2026011912000001",
                "orbit": "61170",
                "latitude": 15.9,
                "longitude": -97.0,
                "xco2": 425.0,
                "u_wind": 1.5,
                "v_wind": -2.5,
            },
            # Satellite donor near 14:00 UTC
            {
                "sounding_id": "2026011914000002",
                "orbit": "61171",
                "latitude": 16.5,
                "longitude": -97.5,
                "xco2": 424.0,
                "u_wind": 6.0,
                "v_wind": 3.0,
            },
            # Non-matching orbit strings that must be excluded
            {
                "sounding_id": "2026011912000003",
                "orbit": "foo-asv104-260119",
                "latitude": 15.9,
                "longitude": -97.0,
                "xco2": 423.0,
                "u_wind": 99.0,
                "v_wind": 99.0,
            },
            {
                "sounding_id": "2026011912000004",
                "orbit": "asv104",
                "latitude": 15.9,
                "longitude": -97.0,
                "xco2": 423.0,
                "u_wind": None,
                "v_wind": None,
            },
            {
                "sounding_id": "2026011912000005",
                "orbit": None,
                "latitude": 15.9,
                "longitude": -97.0,
                "xco2": 423.0,
                "u_wind": None,
                "v_wind": None,
            },
            # ASV row later timestamp (both winds missing -> borrow from 14:00 donor)
            {
                "sounding_id": "2026011914010004",
                "orbit": "asv105-260119",
                "latitude": 16.51,
                "longitude": -97.51,
                "xco2": 426.1,
                "u_wind": None,
                "v_wind": None,
            },
            # ASV row earlier timestamp, tie with asv104 (one wind NaN -> borrow pair from 12:00 donor)
            {
                "sounding_id": "2026011912003004",
                "orbit": "asv106-extra-260119",
                "latitude": 15.91,
                "longitude": -97.01,
                "xco2": 426.2,
                "u_wind": 42.0,
                "v_wind": math.nan,
            },
            # ASV row same timestamp as asv106, already has finite winds -> keep own values
            {
                "sounding_id": "2026011912003004",
                "orbit": "asv104-260119",
                "latitude": 15.90,
                "longitude": -97.00,
                "xco2": 426.3,
                "u_wind": -3.0,
                "v_wind": 4.0,
            },
        ]
        transformed = transform_asv_dataset(_make_base_df(rows))
        assert isinstance(transformed, TransformResult)
        result = transformed.df
        borrowed = transformed.borrowed_wind_data

        assert tuple(result.columns) == OUTPUT_COLUMNS
        assert result.schema["timestamp"] == pl.Datetime("us", "UTC")
        assert result.schema["asv_id"] == pl.String
        assert result.height == 3
        assert borrowed["row_count"] == 2
        assert borrowed["donor_row_count"] == 4
        assert set(borrowed.keys()) == {
            "row_count",
            "donor_row_count",
            "spatial_distance_max_km",
            "spatial_distance_median_km",
            "temporal_distance_max_hr",
            "temporal_distance_median_hr",
            "combined_score_max_km",
            "combined_score_median_km",
        }

        # Sorted by (timestamp, asv_id): asv104 (12:00:30), asv106 (12:00:30), asv105 (14:01:00)
        assert result["asv_id"].to_list() == ["asv104", "asv106", "asv105"]
        assert result["timestamp"].to_list() == [
            datetime(2026, 1, 19, 12, 0, 30, tzinfo=UTC),
            datetime(2026, 1, 19, 12, 0, 30, tzinfo=UTC),
            datetime(2026, 1, 19, 14, 1, 0, tzinfo=UTC),
        ]
        assert result["co2_1"].to_list() == pytest.approx([426.3, 426.2, 426.1])

        # asv104 kept its own (-3.0, 4.0)
        assert (result["u_wind"][0], result["v_wind"][0]) == pytest.approx((-3.0, 4.0))
        # asv106 is closer to asv104 (0 s, ~1.5 km) than satellite (30 s, ~1.5 km) -> borrows (-3.0, 4.0)
        assert (result["u_wind"][1], result["v_wind"][1]) == pytest.approx((-3.0, 4.0))
        # asv105 borrows (6.0, 3.0) from 14:00 satellite donor
        assert (result["u_wind"][2], result["v_wind"][2]) == pytest.approx((6.0, 3.0))

        # No short-sounding_id warning when all rows are 16 digits; borrowing metrics are printed
        out = capsys.readouterr().out
        assert "warning" not in out.lower()
        assert "Borrowed wind for 2 of 3 ASV row(s)" in out
        assert "Spatial distance (km):" in out
        assert "Temporal distance (hr):" in out
        assert "Combined score (km):" in out
        assert "median=" in out and "max=" in out

    def test_warns_when_sounding_id_shorter_than_16_digits(self, capsys):
        rows = [
            {
                "sounding_id": "202512311926597",
                "orbit": "61170",
                "latitude": 15.0,
                "longitude": -97.0,
                "xco2": 425.0,
                "u_wind": 2.0,
                "v_wind": -1.0,
            },
            {
                "sounding_id": "202601191200000",
                "orbit": "asv104-260119",
                "latitude": 15.0,
                "longitude": -97.0,
                "xco2": 426.0,
                "u_wind": None,
                "v_wind": None,
            },
        ]
        result = transform_asv_dataset(_make_base_df(rows)).df
        out = capsys.readouterr().out
        assert "warning" in out.lower()
        assert "16" in out
        assert "2" in out
        assert result["timestamp"].to_list() == [datetime(2026, 1, 19, 12, 0, 0, tzinfo=UTC)]
        assert (result["u_wind"][0], result["v_wind"][0]) == pytest.approx((2.0, -1.0))

    def test_accepts_integer_sounding_id_column(self, capsys):
        df = pl.DataFrame(
            {
                "sounding_id": [2026011912000001, 2026011912000504],
                "orbit": ["61170", "asv104-260119"],
                "latitude": [15.0, 15.0],
                "longitude": [-97.0, -97.0],
                "xco2": [425.0, 426.0],
                "u_wind": [1.0, None],
                "v_wind": [2.0, None],
            }
        )
        result = transform_asv_dataset(df).df
        assert result["timestamp"].to_list() == [datetime(2026, 1, 19, 12, 0, 5, tzinfo=UTC)]
        out = capsys.readouterr().out
        assert "warning" not in out.lower()
        assert "Borrowed wind for 1 of 1 ASV row(s)" in out

    def test_skips_invalid_donor_candidates(self):
        rows = [
            # Bad donors (null lat, NaN u_wind, unparseable sounding_id)
            {
                "sounding_id": "2026011912000001",
                "orbit": "1",
                "latitude": None,
                "longitude": -97.0,
                "xco2": 420.0,
                "u_wind": 99.0,
                "v_wind": 99.0,
            },
            {
                "sounding_id": "2026011912000001",
                "orbit": "2",
                "latitude": 15.0,
                "longitude": -97.0,
                "xco2": 420.0,
                "u_wind": math.nan,
                "v_wind": 99.0,
            },
            {
                "sounding_id": "not_a_timestamp!",
                "orbit": "3",
                "latitude": 15.0,
                "longitude": -97.0,
                "xco2": 420.0,
                "u_wind": 99.0,
                "v_wind": 99.0,
            },
            # Good donor
            {
                "sounding_id": "2026011913000001",
                "orbit": "4",
                "latitude": 15.5,
                "longitude": -97.5,
                "xco2": 421.0,
                "u_wind": -4.0,
                "v_wind": 5.0,
            },
            # Target ASV
            {
                "sounding_id": "2026011912000004",
                "orbit": "asv104-260119",
                "latitude": 15.0,
                "longitude": -97.0,
                "xco2": 426.0,
                "u_wind": None,
                "v_wind": None,
            },
        ]
        result = transform_asv_dataset(_make_base_df(rows)).df
        assert (result["u_wind"][0], result["v_wind"][0]) == pytest.approx((-4.0, 5.0))

    def test_succeeds_without_donors_when_all_asv_rows_have_finite_winds(self, capsys):
        rows = [
            {
                "sounding_id": "2026011912000004",
                "orbit": "asv104-260119",
                "latitude": 15.0,
                "longitude": -97.0,
                "xco2": 426.0,
                "u_wind": 3.0,
                "v_wind": -1.0,
            }
        ]
        transformed = transform_asv_dataset(_make_base_df(rows))
        result = transformed.df
        assert (result["u_wind"][0], result["v_wind"][0]) == pytest.approx((3.0, -1.0))
        assert transformed.borrowed_wind_data == {"row_count": 0, "donor_row_count": 0}
        assert capsys.readouterr().out == ""

    def test_raises_when_no_asv_rows_match(self):
        rows = [
            {
                "sounding_id": "2026011912000001",
                "orbit": "61170",
                "latitude": 15.0,
                "longitude": -97.0,
                "xco2": 425.0,
                "u_wind": 1.0,
                "v_wind": 2.0,
            }
        ]
        with pytest.raises(ValueError, match="asv"):
            transform_asv_dataset(_make_base_df(rows))

    def test_raises_when_missing_required_columns(self):
        df = pl.DataFrame({"orbit": ["asv104-260119"], "sounding_id": ["2026011912000004"]})
        with pytest.raises(ValueError, match="missing required columns"):
            transform_asv_dataset(df)

    def test_raises_when_winds_needed_but_no_valid_donors_exist(self):
        rows = [
            {
                "sounding_id": "2026011912000004",
                "orbit": "asv104-260119",
                "latitude": 15.0,
                "longitude": -97.0,
                "xco2": 426.0,
                "u_wind": None,
                "v_wind": None,
            }
        ]
        with pytest.raises(ValueError, match="donor"):
            transform_asv_dataset(_make_base_df(rows))

    @pytest.mark.parametrize(
        ("sounding_id", "lat", "lon"),
        [
            ("bad_timestamp_00", 15.0, -97.0),
            ("2026011912000004", None, -97.0),
            ("2026011912000004", 15.0, math.nan),
        ],
    )
    def test_raises_when_target_asv_row_needing_wind_has_invalid_coords_or_ts(self, sounding_id, lat, lon):
        rows = [
            {
                "sounding_id": "2026011912000001",
                "orbit": "61170",
                "latitude": 15.0,
                "longitude": -97.0,
                "xco2": 425.0,
                "u_wind": 1.0,
                "v_wind": 2.0,
            },
            {
                "sounding_id": sounding_id,
                "orbit": "asv104-260119",
                "latitude": lat,
                "longitude": lon,
                "xco2": 426.0,
                "u_wind": None,
                "v_wind": None,
            },
        ]
        with pytest.raises(ValueError):
            transform_asv_dataset(_make_base_df(rows))


class TestIngestDataset:
    """End-to-end ingestion test with mocked download stream and CSV round-trip."""

    def test_downloads_once_transforms_writes_concise_utc_csv_and_round_trips(self, tmp_path: Path, capsys):
        csv_text = (
            "sounding_id,orbit,latitude,longitude,xco2,u_wind,v_wind,extra\n"
            "2026011912000001,61170,15.9,-97.0,425.0,2.5,-1.5,ignored\n"
            "2026011912050004,asv104-260119,15.91,-97.01,426.5,,,ignored\n"
            "2026011912000004,asv105-260119,15.90,-97.00,426.2,,,ignored\n"
        )
        fetch_result = FetchResult(
            stream=io.BytesIO(csv_text.encode("utf-8")),
            requested_url="https://example.com/raw.csv",
            resolved_url="https://example.com/raw.csv.gz",
            downloaded_at_utc="2026-01-20T08:15:00Z",
            http_last_modified="Mon, 19 Jan 2026 12:00:00 GMT",
            content_type="application/gzip",
        )
        out_path = tmp_path / "nested" / "baja_out.csv"
        meta_path = tmp_path / "nested" / "baja_out.meta.json5"
        fixed_time = datetime(2026, 1, 20, 8, 15, 30, tzinfo=UTC)

        with (
            patch("perimeter_flux.ingest.fetch_csv_bytes", return_value=fetch_result) as mock_fetch,
            patch("perimeter_flux.ingest.datetime") as mock_datetime,
        ):
            mock_datetime.now.return_value = fixed_time
            df = ingest_dataset(url="https://example.com/raw.csv", output_csv_path=out_path)

        mock_fetch.assert_called_once_with("https://example.com/raw.csv")
        assert out_path.exists()
        assert meta_path.exists()
        assert tuple(df.columns) == OUTPUT_COLUMNS
        assert df["asv_id"].to_list() == ["asv105", "asv104"]

        raw_lines = out_path.read_text(encoding="utf-8").splitlines()
        assert raw_lines[0] == ",".join(OUTPUT_COLUMNS)
        assert raw_lines[1].startswith("2026-01-19T12:00:00Z,asv105,")
        assert "+00:00" not in out_path.read_text(encoding="utf-8")

        meta_text = meta_path.read_text(encoding="utf-8")
        out = capsys.readouterr().out
        assert meta_text.strip() in out
        # Unquoted valid-identifier keys and 2-space indent, no trailing commas
        assert "\n  title: " in meta_text
        assert '"title"' not in meta_text
        assert ",\n}" not in meta_text
        assert ",\n]" not in meta_text

        meta = json5.loads(meta_text)
        assert meta["title"] == "Ingested ASV data"
        assert meta["created_at"] == "2026-01-20T08:15:30Z"
        assert meta["provenance"]["sources"] == [
            {
                "requested_url": "https://example.com/raw.csv",
                "resolved_url": "https://example.com/raw.csv.gz",
                "downloaded_at_utc": "2026-01-20T08:15:00Z",
                "http_last_modified": "Mon, 19 Jan 2026 12:00:00 GMT",
                "content_type": "application/gzip",
            }
        ]
        manifest = meta["manifest"]
        assert manifest["output_filename"] == "baja_out.csv"
        assert manifest["file_size"] == out_path.stat().st_size
        assert manifest["row_count"] == 2
        assert list(manifest["columns"].keys()) == list(OUTPUT_COLUMNS)
        assert manifest["columns"]["timestamp"] == {
            "dtype": str(df.schema["timestamp"]),
            "min": "2026-01-19T12:00:00Z",
            "max": "2026-01-19T12:05:00Z",
            "count": 2,
            "null_count": 0,
        }
        assert manifest["columns"]["asv_id"] == {
            "dtype": "String",
            "min": None,
            "max": None,
            "count": 2,
            "null_count": 0,
        }
        assert manifest["columns"]["latitude"]["min"] == pytest.approx(15.90)
        assert manifest["columns"]["latitude"]["max"] == pytest.approx(15.91)
        assert manifest["stats"]["asv_ids"] == ["asv104", "asv105"]
        borrowed = manifest["stats"]["borrowed_wind_data"]
        assert borrowed["row_count"] == 2
        assert borrowed["donor_row_count"] == 1
        assert "spatial_distance_max_km" in borrowed
        assert "combined_score_median_km" in borrowed

        reloaded = pl.read_csv(out_path, try_parse_dates=True)
        assert reloaded.schema["timestamp"] == pl.Datetime("us", "UTC")
        assert reloaded["timestamp"].to_list() == df["timestamp"].to_list()
        assert reloaded["asv_id"].to_list() == df["asv_id"].to_list()
        assert reloaded["co2_1"].to_list() == pytest.approx(df["co2_1"].to_list())
        assert reloaded["u_wind"].to_list() == pytest.approx([2.5, 2.5])
        assert reloaded["v_wind"].to_list() == pytest.approx([-1.5, -1.5])

    def test_meta_json5_preserves_nan_and_infinities(self, tmp_path: Path):
        csv_text = (
            "sounding_id,orbit,latitude,longitude,xco2,u_wind,v_wind\n"
            "2026011912000004,asv104-260119,15.90,-97.00,nan,1.0,2.0\n"
            "2026011912010004,asv104-260119,inf,-inf,nan,1.0,2.0\n"
        )
        fetch_result = FetchResult(
            stream=io.BytesIO(csv_text.encode("utf-8")),
            requested_url="https://example.com/raw.csv",
            resolved_url="https://example.com/raw.csv",
            downloaded_at_utc="2026-01-20T08:15:00Z",
            http_last_modified=None,
            content_type=None,
        )
        out_path = tmp_path / "special.csv"
        meta_path = tmp_path / "special.meta.json5"

        with patch("perimeter_flux.ingest.fetch_csv_bytes", return_value=fetch_result):
            ingest_dataset(url="https://example.com/raw.csv", output_csv_path=out_path)

        meta_text = meta_path.read_text(encoding="utf-8")
        assert "Infinity" in meta_text
        assert "-Infinity" in meta_text
        assert "NaN" in meta_text

        meta = json5.loads(meta_text)
        cols = meta["manifest"]["columns"]
        assert math.isinf(cols["latitude"]["max"]) and cols["latitude"]["max"] > 0
        assert math.isinf(cols["longitude"]["min"]) and cols["longitude"]["min"] < 0
        assert math.isnan(cols["co2_1"]["min"]) or math.isnan(cols["co2_1"]["max"])
        assert meta["manifest"]["stats"]["borrowed_wind_data"] == {"row_count": 0, "donor_row_count": 0}
