"""
PitchIQ Cricsheet Multi-Format Dataset Ingestion Script
Fetches and ingests historical cricket datasets across IPL, T20I, ODI, and Test.

Attribution:
Data is provided by Cricsheet (https://cricsheet.org) under the
Open Data Commons Attribution License (ODC-By) v1.0.
"""

import os
import sys
import argparse
import urllib.request
import zipfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from pitchiq.data.pipeline import download_cricsheet_data, extract_cricsheet_data, CRICSHEET_URLS


def main():
    parser = argparse.ArgumentParser(description="Download and ingest Cricsheet ball-by-ball datasets.")
    parser.add_argument(
        "--formats",
        type=str,
        default="ipl",
        help="Comma-separated list of formats to ingest: ipl, t20, odi, test, or all (default: ipl)"
    )
    parser.add_argument(
        "--max-matches",
        type=int,
        default=None,
        help="Maximum matches to parse per format (useful for quick verification)"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download of datasets even if already cached"
    )
    args = parser.parse_args()

    format_list = [f.strip().lower() for f in args.formats.split(",")]
    if "all" in format_list:
        format_list = ["ipl", "t20", "odi", "test"]

    print("=" * 72)
    print("  PitchIQ: Cricsheet Multi-Format Data Ingestion Engine")
    print("  Attribution: Data by Cricsheet.org under ODC-By v1.0")
    print(f"  Target Formats: {', '.join(format_list)}")
    print("=" * 72)

    for fmt in format_list:
        if fmt not in CRICSHEET_URLS:
            print(f"[!] Unknown format: {fmt}. Valid options: {list(CRICSHEET_URLS.keys())}")
            continue

        print(f"\n[+] Ingesting dataset for format: {fmt.upper()}...")
        try:
            zip_path = download_cricsheet_data(format_key=fmt, force=args.force)
            matches_df, deliveries_df = extract_cricsheet_data(zip_path=zip_path, format_override=fmt, max_matches=args.max_matches)
            print(f"  -> Successfully processed {len(matches_df):,} matches and {len(deliveries_df):,} deliveries for {fmt.upper()}.")
        except Exception as e:
            print(f"  [X] Failed to process {fmt.upper()}: {e}")

    print("\n" + "=" * 72)
    print("  [SUCCESS] Cricsheet multi-format data pipeline complete.")
    print("=" * 72)


if __name__ == "__main__":
    main()
