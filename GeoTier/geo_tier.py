# geo_tier.py
"""Orchestrates placing scored items into tiers.

This script acts as the main entry point for the `Geo_tier` tool.
It handles command-line arguments, loads the data and configuration,
and coordinates the `GeoTierEngine` to produce the final tiered output.
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from GeoTier.geo_tier_engine import GeoTierEngine


def main() -> None:
    """Orchestration layer: Handles I/O, config, and calls the engine."""
    parser = argparse.ArgumentParser(
        description="Places scored items into tiers with spatial separation."
    )
    parser.add_argument(
        "--input", type=Path, required=True, help="Path to the input scored CSV file."
    )
    parser.add_argument(
        "--config", type=Path, required=True, help="Path to the tier configuration YAML file."
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Path to save the final tiered CSV file."
    )
    parser.add_argument(
        "--log-level", type=int, default=4, help="Set log level (e.g., 5 for verbose)."
    )
    args = parser.parse_args()

    # --- STAGE 1: Setup ---
    logger = _setup_logger(args.log_level)

    logger.info("\n*️⃣ Geo Tier Configuration:")
    logger.info(f"   - Input:    {args.input}")
    logger.info(f"   - Config:   {args.config}")
    logger.info(f"   - Output:   {args.output}")

    # --- STAGE 2: Load Data  ---
    try:
        if not args.input.exists():
            raise FileNotFoundError(f"Input file not found: {args.input}")
        if not args.config.exists():
            raise FileNotFoundError(f"Config file not found: {args.config}")

        scored_df = pd.read_csv(args.input)

    except (MemoryError) as e:
        logger.error(f"\n   ❌ Error during setup: {e}")
        sys.exit(2)

    # --- STAGE 3: Instantiate Engine and Run Classification ---
    try:
        # The engine is injected with the explicit config path.
        geo_tier = GeoTierEngine(args.config, logger)
        tiered_df = geo_tier.classify(scored_df)

        # --- STAGE 4: Save Results ---
        # Ensure the output directory exists before saving.
        args.output.parent.mkdir(parents=True, exist_ok=True)
        logger.info(f"\n➡️ Saving {len(tiered_df)} items to {args.output}...")
        tiered_df.to_csv(args.output, index=False)
        logger.info("✅ Classification complete.")

        geo_tier.report_stats()
        geo_tier.report_performance()

    except (MemoryError) as e:
        logger.error(f"\n   ❌ An unexpected error occurred during processing: {e}")
        sys.exit(3)


def _setup_logger(level: int) -> logging.Logger:
    """Initializes and configures the logger for the script."""
    # Using the script's name is a standard practice for loggers.
    logger = logging.getLogger("geo_tier")
    logger.setLevel(level * 10)  # Standard levels are multiples of 10 (INFO=20, etc.)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter("%(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


if __name__ == "__main__":
    main()