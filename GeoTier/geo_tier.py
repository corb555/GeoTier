# geo_tier.py
""" Places scored items into tiers.

This  acts as the main entry point for the `Geo_tier` tool.
It handles command-line arguments, loads the data and configuration,
and coordinates the `GeoTierEngine` to produce the final tiered output.
"""

import argparse
import json
import time
from datetime import datetime, timezone
import logging
from pathlib import Path
import sys

import pandas as pd
from YMLEditor.yaml_reader import ConfigLoader

from GeoTier.geo_tier_config import (GeoTierConfig, merge_configs)
from GeoTier.schema import (GEOTIER_CONFIG_SCHEMA,GEOTIER_SEPARATION_SCHEMA)
from GeoTier.geo_tier_engine import GeoTierEngine


LOGGER = logging.getLogger(__name__)


def main() -> None:
    """Orchestration layer: Handles I/O, config, and calls the engine."""
    parser = argparse.ArgumentParser(
        description="Places scored items into tiers with spatial separation."
    )
    # The arguments are correct from the previous version, just showing the main ones
    parser.add_argument("--input", type=Path, required=True, help="Path to scored CSV.")
    parser.add_argument(
        "--category-config", type=Path, required=True, help="Path to category tier YAML."
        )
    parser.add_argument(
        "--separation-config", type=Path, required=False, help="Path to central separation YAML."
        )
    parser.add_argument("--output", type=Path, required=True, help="Path to save tiered CSV.")
    parser.add_argument("--stats-output", type=Path, default=None,
                        help="JSON statistics output (default: <output stem>_stats.json).")
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose debug logging.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(message)s",
    )

    LOGGER.debug("Geo Tier configuration")
    LOGGER.debug("input=%s", args.input)
    LOGGER.debug("category_config=%s", args.category_config)
    LOGGER.debug("separation_config=%s", args.separation_config)
    LOGGER.debug("output=%s", args.output)

    try:
        # --- STAGE 1: Load and Merge Configurations ---
        if not args.input.exists():
            raise FileNotFoundError(f"Input file not found: {args.input}")
        if not args.category_config.exists():
            raise FileNotFoundError(f"Category config not found: {args.category_config}")
        if not args.separation_config.exists():
            raise FileNotFoundError(f"Separation config not found: {args.separation_config}")

        category_loader = ConfigLoader(GEOTIER_CONFIG_SCHEMA)
        category_config_dict = category_loader.read(args.category_config)

        separation_loader = ConfigLoader(GEOTIER_SEPARATION_SCHEMA)
        separation_config_dict = separation_loader.read(args.separation_config)

        final_config_dict = merge_configs(category_config_dict, separation_config_dict)
        config = GeoTierConfig(final_config_dict)

        id_column = config.id_column
        if not id_column:
            raise ValueError(
                f"GeoTier configuration '{args.category_config}' does not define 'id_column'."
            )

        scored_df = pd.read_csv(
            args.input,
            dtype={id_column: str},
        )

        if id_column not in scored_df.columns:
            raise ValueError(
                f"Configured id_column '{id_column}' was not found in input file "
                f"'{args.input}'. Available columns: {list(scored_df.columns)}"
                f"Verify config file: {args.category_config}"
            )

        # --- STAGE 2: Run Classification ---
        start = time.perf_counter()
        geo_tier = GeoTierEngine(config, LOGGER)
        tiered_df = geo_tier.classify(scored_df)

        # --- STAGE 3: Save Results ---
        args.output.parent.mkdir(parents=True, exist_ok=True)
        LOGGER.info("Saving %d items to %s", len(tiered_df), args.output)
        tiered_df.to_csv(args.output, index=False)
        LOGGER.info("Tiering complete")

        elapsed = time.perf_counter() - start
        stats_output = args.stats_output or args.output.with_name(f"{args.output.stem}_stats.json")
        stats_output.parent.mkdir(parents=True, exist_ok=True)
        stats = geo_tier.build_statistics()
        stats["build"] = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "duration_seconds": round(elapsed, 3),
            "input_csv": str(args.input),
            "output_csv": str(args.output),
            "category_config": str(args.category_config),
            "separation_config": str(args.separation_config),
        }
        stats_output.write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        LOGGER.info("Statistics saved to %s", stats_output)
        geo_tier.report_stats()

    except Exception as exc:
        LOGGER.exception("Geo tier processing failed: %s", exc)
        sys.exit(1)



if __name__ == "__main__":
    main()
