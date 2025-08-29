# geo_tier_engine.py
"""Provides the core logic for tiering and spatial decluttering.

This module contains the `GeoTierEngine`, which is responsible for assigning each
scored item to a final output tier. Its goal is to produce a "map-ready" set of
tiers that are both thematically coherent and spatially decluttered, ensuring that
a map shows the most important items without visual overlap at appropriate zoom
levels.

### The Greedy Placement Algorithm

The engine uses a **greedy, iterative, top-down algorithm**. The core principle is
that **once an item is placed in a tier, it cannot be displaced by a
lower-scoring item.** This guarantees that the most important features are always
preserved on the map.

This greedy approach  produces a correct and stable result because
of two fundamental preconditions:

1.  **Data is Processed by Score Order:** The  dataset is sorted by the importance
    score  at the beginning of the process.
2.  **Tiers are processed from Most Restrictive to Least :** The engine
    sorts the tiers to ensure the most restrictive (highest score
    threshold, largest separation) are processed first.

The process for each tier follows a pipeline:

Preparation
1.  **Data Preparation:** Input data is loaded, projected to a meter-based CRS
    (e.g., World Mercator) for  distance calculations, and sorted by
    score.
2. **Tier Preparation:** Tiers are sorted from Most Restrictive to Least

Processing
1.  **Threshold Check:** The engine identifies unassigned items meeting
    the current tier's score rules.
2.  **Separation Check:** Candidates are checked against the spatial index of
    already placed items. If the candidate is not too close to an already placed item
    it's added to the spatial index and assigned the tier ID, otherwise it simply
    remains in the unassigned list.
3.  The process repeats for the next tier.

To make this process computationally efficient, the engine uses an R-tree for fast
spatial queries.
"""

import logging
import sys
from typing import Dict, Any, List

import geopandas as gpd
import numpy as np
import pandas as pd
from rtree import index  # For spatial indexing
from shapely import Point
import time

from GeoTier.geo_tier_config import GeoTierConfig

# Use a projected CRS for accurate distance calculations in meters.
PROJECTED_CRS = "EPSG:3395"


class GeoTierEngine:
    """Applies score based and spatial tiering to a scored dataset.

    This is the primary service class for the GeoTier library. It orchestrates
    the entire workflow of transforming a  list of scored points into a
    map-ready dataset with two distinct tier assignments:

    *   An **`output_score_tier_column`**  based purely on score.
    *   An **`output_resolved_tier_column`** for visibility filtering, which
        guarantees that all features within the same tier are separated by the configured distance.

    The engine is configured via a `GeoTier Config` file and operates on a
    pandas DataFrame.

    **Example Usage:**

    ```python
    import logging
    import pandas as pd
    from pathlib import Path
    from geo_tier_engine import GeoTierEngine

    # 1. Set up a logger
    logger = logging.getLogger("GeoTierRun")
    # ... (configure logger handlers) ...

    # 2. Set up the configuration for the YAML config file
    config_path = Path("config/my_tiers.yml")

    # 3. Load your scored data
    scored_df = pd.read_csv("path/to/scored_data.csv")

    # 4. Initialize and run the engine
    engine = GeoTierEngine(config_path, logger)
    tiered_df = engine.classify(scored_df)

    # 5. Save the results
    tiered_df.to_csv("path/to/tiered_output.csv", index=False)
    ```

    Attributes:
        config (GeoTierConfig): The validated configuration object.
        logger (logging.Logger): The logger instance used for progress messages.
        gdf (gpd.GeoDataFrame): The internal GeoDataFrame for scorable items.
        gdf_ignored (gpd.GeoDataFrame): The internal GeoDataFrame for ignored items.
        stats (List[Dict[str, Any]]): A list of dictionaries containing detailed
            statistics from the most recent `classify` run.
    """

    def __init__(self, config_path, logger: logging.Logger):
        """Initializes the GeoTierEngine.

        Args:
            config_path : A path to the configuration  YAML file.
            logger (logging.Logger): A configured logger instance to which the
                engine will send all progress and warning messages.
        """
        try:
            self.config = GeoTierConfig.from_yaml(config_path)
        except Exception as e:
            print(f"❌  Config load error: {e}")
            sys.exit(4)


        self.logger = logger
        self.gdf: gpd.GeoDataFrame = None
        self.default_tier_id = self.config.default_tier_id
        self.stats: List[Dict[str, Any]] = []

    def classify(self, scored_dataframe: pd.DataFrame) -> pd.DataFrame:
        """Executes the full tiering and spatial decluttering pipeline.

        This is the main entry point for the engine. It takes a DataFrame of
        scored items and returns a new DataFrame with the added tier columns
        (e.g., `score_tier` and `resolved_tier`), based on the rules provided
        during initialization.

        Args:
            scored_dataframe (pd.DataFrame): The input data. Must contain columns
                for `lat`, `lon`, and the `score_column` defined in the config.

        Returns:
            pd.DataFrame: A new DataFrame containing the original data plus the
                newly calculated tier assignment columns.
        """
        self._prepare_data(scored_dataframe)
        sorted_tiers = self._sort_and_validate_tiers()
        spatial_index = _SpatialIndex(approximate_distance=self.config.approximate_distance)

        for tier_rules in sorted_tiers:
            self._process_tier(tier_rules, spatial_index)

        final_df = self._finalize_results()

        return final_df

    def _prepare_data(self, scored_dataframe: pd.DataFrame) -> None:
        """Prepares data by reprojecting, filtering, ranking, and sorting."""
        self.logger.info("➡️ Preparing data for classification...")

        score_col = self.config.score_column
        output_tier_col = self.config.output_tier_column
        style_tier_col = self.config.output_style_tier_column
        ignore_threshold = self.config.ignore_scores_below

        gdf = gpd.GeoDataFrame(
            scored_dataframe,
            geometry=gpd.points_from_xy(scored_dataframe.lon, scored_dataframe.lat),
            crs="EPSG:4326"
        )
        gdf_proj = gdf.to_crs(PROJECTED_CRS)

        gdf_proj[output_tier_col] = self.default_tier_id
        if style_tier_col:
            gdf_proj[style_tier_col] = self.default_tier_id

        meaningful_mask = gdf_proj[score_col] > ignore_threshold
        self.gdf = gdf_proj[meaningful_mask].copy()
        self.gdf_ignored = gdf_proj[~meaningful_mask].copy()

        num_ignored = len(self.gdf_ignored)
        if num_ignored > 0:
            self.logger.info(f"   - Setting aside {num_ignored} items with scores <= {ignore_threshold}.")

        # 5. Calculate percentile ranks on the scorable data.
        if not self.gdf.empty:
            self.logger.info(f"   - Calculating global percentile ranks on {len(self.gdf)} scorable items...")
            self.gdf['percentile_rank'] = self.gdf[score_col].rank(pct=True) * 100

            # 6. Sort  the scorable GeoDataFrame.
            self.gdf.sort_values(by=score_col, ascending=False, inplace=True)

        self.logger.info("  ✅ Data preparation complete.")

    def _process_tier(self, tier_rules: Dict[str, Any], spatial_index) -> None:
        """Processes a single tier, setting style and placement tiers."""
        start_time = time.perf_counter()
        tier_id = tier_rules['tier_id']
        separation_m = tier_rules.get('separation')

        unassigned_mask = (self.gdf[self.config.output_tier_column] == self.default_tier_id)
        candidates = self.gdf[unassigned_mask]
        if candidates.empty: return

        method = tier_rules.get("method")
        min_pctl_for_stats = "N/A"

        if method == 'percentile':
            above_pctl = tier_rules.get('min_pctl')
            # The tier_mask is now based on the pre-calculated global rank.
            tier_mask = (candidates['percentile_rank'] >= above_pctl)

            # For stats, find the actual score threshold this percentile created.
            if not candidates[tier_mask].empty:
                score_threshold_for_stats = candidates[tier_mask][self.config.score_column].min()
            else:
                score_threshold_for_stats = "N/A"
            min_pctl_for_stats = above_pctl

        elif method == 'score':
            min_score = tier_rules.get('min_score', -np.inf)
            tier_mask = (candidates[self.config.score_column] >= min_score)
            score_threshold_for_stats = min_score
        else:
            self.logger.warning(f"⚠️ Warning: Tier {tier_id} - Unknown method {method}")
            return

        tier_candidates = candidates[tier_mask]
        num_initial_candidates = len(tier_candidates)
        self.logger.info(f"➡️ Processing Tier {tier_id}, Separation: {separation_m}m, Candidates: {num_initial_candidates}...")
        if tier_candidates.empty: return

        # only update style_tier_col if it contains: self.default_tier_id
        if style_tier_col := self.config.output_style_tier_column:
            # 2. Identify which of these candidates have NOT yet been assigned a style tier.
            unassigned_style_mask = (tier_candidates[style_tier_col] == self.default_tier_id)
            unassigned_style_indices = tier_candidates[unassigned_style_mask].index

            # 3. Assign the style_tier ONLY to those unassigned candidates.
            #    This correctly captures their highest potential tier the first time they are seen.
            if not unassigned_style_indices.empty:
                self.gdf.loc[unassigned_style_indices, style_tier_col] = tier_id

        successful_indices = []
        for df_index, candidate in tier_candidates.iterrows():
            if not spatial_index.is_within_distance(candidate.geometry, separation_m):
                successful_indices.append(df_index)
                spatial_index.add_point(candidate.geometry)

        num_placed, num_rejected = len(successful_indices), num_initial_candidates - len(successful_indices)

        if successful_indices:
            self.gdf.loc[successful_indices, self.config.output_tier_column] = tier_id

        end_time = time.perf_counter()
        duration_ms = (end_time - start_time) * 1000
        nodes_per_ms = (num_initial_candidates / duration_ms) if duration_ms > 0 else float('inf')

        self.stats.append({
            "Tier": tier_id, "Separation (m)": separation_m, "Min Pctl": min_pctl_for_stats,
            "Score Threshold": score_threshold_for_stats, "Candidates": num_initial_candidates,
            "Placed": num_placed, "Conflict": num_rejected, "Time (ms)": duration_ms,
            "Nodes/ms": nodes_per_ms,
        })

    def _sort_and_validate_tiers(self) -> List[Dict[str, Any]]:
        """Sorts and validates the tiering rules from the configuration."""
        # Determine the primary sorting key based on the method.
        # Use 'min_pctl' for percentile, 'min_score' for range. Default to -1 to put them last if missing.
        sort_key = 'min_pctl'

        sorted_tiers = sorted(
            self.config.tiers,
            key=lambda t: t.get(sort_key, -1),
            reverse=True # Process highest importance tiers first
        )

        # Validate that separation distances are logically decreasing (or constant).
        last_separation = float('inf')
        for i, tier in enumerate(sorted_tiers):
            current_separation = tier.get('separation', 0) # Default to 0 if missing
            if current_separation > last_separation:
                self.logger.warning(
                    f"\n   ⚠️ --- CONFIGURATION WARNING ---"
                    f"\n      Tier {tier['tier_id']} has a separation distance ({current_separation}m) "
                    f"that is LARGER than the previous, more important tier ({last_separation}m)."
                    f"\n      This is unusual and may lead to unexpected results."
                    f"\n      -----------------------------\n"
                )
            last_separation = current_separation

        return sorted_tiers

    def _finalize_results(self) -> pd.DataFrame:
        """
        Combines the processed scorable items with the ignored items to produce
        the final, complete DataFrame.

        Returns:
            pd.DataFrame: The complete DataFrame with a final tier assignment
                          for every item.
        """
        # 1. Take the processed GeoDataFrame, which now contains the final tiers
        #    for all scorable items. Any item not promoted to a higher tier
        #    correctly retains its initial default_tier_id.
        final_scorable_df = self.gdf.drop(columns=['geometry', 'percentile_rank'])

        # 2. Check if there were any ignored items set aside at the beginning.
        if self.gdf_ignored is not None and not self.gdf_ignored.empty:
            # drop their helper geometry column.
            # We also need to drop percentile_rank if it exists, for a clean concat.
            cols_to_drop = ['geometry']
            if 'percentile_rank' in self.gdf_ignored.columns:
                cols_to_drop.append('percentile_rank')

            final_ignored_df = self.gdf_ignored.drop(columns=cols_to_drop)

            # 3. Combine the two sets for the final output.
            final_df = pd.concat([final_scorable_df, final_ignored_df], ignore_index=True)
            return final_df
        else:
            # If there were no ignored items, just return the processed scorable items.
            return final_scorable_df

    def report_stats(self) -> None:
        """Prints formatted summary tables of the classification statistics."""
        if not self.stats:
            return

        stats_df = pd.DataFrame(self.stats)

        # --- GIS STATS TABLE ---
        self.logger.info("\n\n--- Stat Summary ---")
        gis_df = stats_df.copy()
        gis_df['Placed %'] = (gis_df['Placed'] / gis_df['Candidates'].replace(0, 1) * 100)

        gis_report_cols = [
            "Tier", "Separation (m)", "Min Pctl", "Score Threshold",
            "Candidates", "Placed", "Conflict", "Placed %"
        ]

        gis_df_to_print = gis_df[gis_report_cols].copy()
        gis_df_to_print['Placed %'] = gis_df_to_print['Placed %'].map('{:.1f}%'.format)
        gis_df_to_print['Score Threshold'] = gis_df_to_print['Score Threshold'].apply(
            lambda x: f"{x:.2f}" if isinstance(x, (int, float)) else x
        )

        # Use to_string() for clean, dependency-free output.
        self.logger.info(gis_df_to_print.to_string(index=False))


    def report_performance(self) -> None:
        """Prints formatted summary tables of the classification statistics."""
        if not self.stats:
            return

        stats_df = pd.DataFrame(self.stats)

        # --- PERFORMANCE STATS TABLE ---
        self.logger.info("\n--- Performance Summary ---")
        perf_report_cols = ["Tier", "Candidates", "Time (ms)", "Nodes/ms"]

        perf_df_to_print = stats_df[perf_report_cols].copy()
        perf_df_to_print['Time (ms)'] = perf_df_to_print['Time (ms)'].map('{:.2f}'.format)
        perf_df_to_print['Nodes/ms'] = perf_df_to_print['Nodes/ms'].map('{:.2f}'.format)

        self.logger.info(perf_df_to_print.to_string(index=False))


class _SpatialIndex:
    """
    A wrapper class to manage the R-tree spatial index.

    It supports two conflict detection strategies: a fast but less accurate
    bounding box check, and a more accurate but more computationally
    intensive radial check.
    """
    def __init__(self, approximate_distance: bool = False):
        """
        Initializes the SpatialIndexManager.

        Args:
            approximate_distance (bool):  If True, performs a faster, approximate square bounding box check.
            If False, performs a highly accurate circular radius check for conflicts.
        """
        self.approximate_distance = approximate_distance

        idx_properties = index.Property()
        idx_properties.dimension = 2
        self._index = index.Index(properties=idx_properties)
        self._next_point_id = 0

        # The point map is only needed if we are doing the more accurate check.
        self._id_to_point_map = None if  self.approximate_distance else {}

    def add_point(self, point_geometry: Point):
        """Adds a new point's geometry and ID to the manager."""
        point_id = self._next_point_id
        point_bounds = (point_geometry.x, point_geometry.y, point_geometry.x, point_geometry.y)

        self._index.insert(point_id, point_bounds)

        if not self.approximate_distance:
            self._id_to_point_map[point_id] = point_geometry

        self._next_point_id += 1

    def is_within_distance(self, point_geometry: Point, separation_meters: float) -> bool:
        """
        Checks if a new point conflicts with any existing points in the index.

        Args:
            point_geometry: The Shapely Point object to check.
            separation_meters (float): The minimum allowed distance.

        Returns:
            True if a conflict is found, False otherwise.
        """
        if separation_meters <= 0:
            return False

        search_bounds = (
            point_geometry.x - separation_meters, point_geometry.y - separation_meters,
            point_geometry.x + separation_meters, point_geometry.y + separation_meters
        )

        if  self.approximate_distance:
            # --- Strategy 1: Fast Bounding Box Check ---
            # Return True if any bounding box intersection is found.
            return next(self._index.intersection(search_bounds), None) is not None
        else:
            # --- Strategy 2: Accurate Two-Phase Radial Check ---
            # Phase 1: Get all candidate IDs from the bounding box search.
            candidate_ids = list(self._index.intersection(search_bounds))
            if not candidate_ids:
                return False

            # Phase 2: Perform a precise distance check on the candidates.
            for cid in candidate_ids:
                existing_point = self._id_to_point_map[cid]
                # Use the fast, built-in Shapely distance method.
                distance = point_geometry.distance(existing_point)
                if distance < separation_meters:
                    return True # Found a true conflict.

            # No true conflicts were found after the precise check.
            return False
