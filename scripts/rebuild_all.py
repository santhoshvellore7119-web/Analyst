"""
PitchIQ Full Dataset and Model Rebuild Script
Executes the complete pipeline from scratch:
1. Downloads Cricsheet raw ball-by-ball IPL JSON data.
2. Ingests and transforms into canonical schema (Parquet & DuckDB).
3. Trains LightGBM models, computes Empirical Bayes matchups, and outputs evaluation reports.
"""

import sys
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from pitchiq.data.pipeline import download_cricsheet_data, extract_cricsheet_data
from pitchiq.models.train_models import train_all_models

def main():
    print("=" * 68)
    print("  PitchIQ: Rebuilding Dataset and Models from Scratch")
    print("=" * 68)

    # Step 1: Download
    print("\n[Step 1/3] Checking & Downloading Cricsheet Open Data...")
    zip_path = download_cricsheet_data()
    print(f"  -> Archive ready at: {zip_path}")

    # Step 2: Ingest & Build DuckDB
    print("\n[Step 2/3] Parsing JSON and Building Parquet & DuckDB...")
    matches_df, deliveries_df = extract_cricsheet_data()
    print(f"  -> Extracted {len(matches_df):,} matches and {len(deliveries_df):,} deliveries.")

    # Step 3: Train Models
    print("\n[Step 3/3] Training Calibrated LightGBM Model & Matchup Engine...")
    train_all_models()
    print("  -> Models and evaluation reports successfully generated!")

    print("\n" + "=" * 68)
    print("  [SUCCESS] Full rebuild complete! You can now start PitchIQ:")
    print("            python start_pitchiq.py")
    print("=" * 68)

if __name__ == "__main__":
    main()
