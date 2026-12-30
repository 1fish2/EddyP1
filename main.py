"""CLI entrypoint for downloading and preparing satellite/ASV wind datasets."""

from __future__ import annotations

from pathlib import Path

from perimeter_flux.ingest import compose_dataset_url, process_dataset


def print_sample_urls() -> None:
    """Print example averaged and raw dataset URLs for the Baja 2026 window."""
    average = compose_dataset_url(region="Baja", year=2026, start_month=1, end_month=3, category="data_averaged")
    raw = compose_dataset_url(region="Baja", year=2026, start_month=1, end_month=3, category="data_raw")
    print(average)
    print(raw)


def main() -> None:
    """Download the raw Baja 2026 dataset, transform ASV rows, and save to CSV."""
    # Dataset categories: 'data_averaged', 'data_raw', 'rss_wind_data', MBLH 'era5', ...
    # NOTE: data_averaged has 15- instead of 16-digit sounding_id values (timestamps).
    dataset_url = compose_dataset_url(region="Baja", year=2026, start_month=1, end_month=3, category="data_raw")
    output_file = Path("data/baja_2026.csv")

    process_dataset(url=dataset_url, output_csv_path=output_file)


if __name__ == "__main__":
    # print_sample_urls()
    main()
