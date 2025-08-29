# tests/test_classification_engine.py
"""Unit tests for the ClassificationEngine.

This module uses pytest to validate the core tiering and spatial
decluttering logic of the ClassificationEngine, with a focus on the
percentile-based selection method.
"""

import logging

import pandas as pd
import geopandas as gpd
import pytest
from pytest_mock import MockerFixture
from shapely.geometry import Point

from ClassifyOSM.classification_config import ClassificationConfig
from ClassifyOSM.classification_engine import ClassificationEngine

# --- Test Setup (remains the same) ---

@pytest.fixture
def mock_logger() -> logging.Logger:
    """Provides a basic logger for testing purposes."""
    return logging.getLogger("TestLogger")

def setup_geospatial_data(points_in_meters: dict, scores: dict) -> pd.DataFrame:
    """
    Creates a GeoDataFrame from meter-based coordinates and converts it to
    a standard lat/lon pandas DataFrame for testing.
    """
    df = pd.DataFrame([
        {'id': pid, 'x': coords[0], 'y': coords[1], 'score': scores[pid]}
        for pid, coords in points_in_meters.items()
    ])

    gdf = gpd.GeoDataFrame(
        df, geometry=gpd.points_from_xy(df.x, df.y), crs="EPSG:32612" # UTM Zone 12N
    )

    gdf_wgs84 = gdf.to_crs("EPSG:4326")

    return pd.DataFrame({
        'id': gdf_wgs84['id'],
        'lon': gdf_wgs84.geometry.x,
        'lat': gdf_wgs84.geometry.y,
        'score': gdf_wgs84['score']
    })

# --- Test Data Generation (expanded) ---

# Original scores for our 4-point dataset
FOUR_POINT_SCORES = {'A': 100, 'B': 99, 'C': 40, 'D': 10}

# No conflict data (points are far apart)
no_conflict_data = setup_geospatial_data({
    'A': (10000, 10000), 'B': (20000, 20000), 'C': (30000, 30000), 'D': (40000, 40000),
}, FOUR_POINT_SCORES)

# Conflict data (A and B are 500m apart)
conflict_data = setup_geospatial_data({
    'A': (10000, 10000), 'B': (10500, 10000), 'C': (20000, 20000), 'D': (30000, 30000),
}, FOUR_POINT_SCORES)

# --- NEW, more complex dataset for advanced tests ---
# E is close to A, F is close to B. A > E > B > F in score.
# This setup will test intra-tier conflict resolution.
MULTI_CONFLICT_SCORES = {'A': 100, 'E': 99.5, 'B': 99, 'F': 98.5, 'C': 40, 'D': 10}
multi_conflict_data = setup_geospatial_data({
    'A': (10000, 10000), 'E': (10500, 10000), # A and E are 500m apart
    'B': (20000, 20000), 'F': (20500, 20000), # B and F are 500m apart
    'C': (30000, 30000), 'D': (40000, 40000),
}, MULTI_CONFLICT_SCORES)


# --- Precondition Test (remains the same) ---
def test_geospatial_data_setup_preconditions():
    # ... (implementation is correct and unchanged) ...
    pass

# --- Main Test Cases for the Engine (expanded) ---
TEST_CASES = [
    # --- Original Test Cases (still valuable) ---
    pytest.param(
        no_conflict_data,
        [{'tier_id': 2, 'method': 'percentile', 'above_pctl': 75, 'separation': 0},
         {'tier_id': 1, 'method': 'percentile', 'above_pctl': 0, 'separation': 0}],
        { 'A': 2, 'B': 2, 'C': 1, 'D': 1 },
        id="no_conflict_establishes_ground_truth"
    ),
    pytest.param(
        conflict_data,
        [{'tier_id': 2, 'method': 'percentile', 'above_pctl': 75, 'separation': 1000},
         {'tier_id': 1, 'method': 'percentile', 'above_pctl': 0, 'separation': 100}],
        { 'A': 2, 'B': 1, 'C': 1, 'D': 1 },
        id="downgrade_when_distance_is_between_separations"
    ),

    # --- NEW Test Case 3: Multi-Tier Downgrade ---
    # B is 500m from A.
    # Tier 3 (sep: 1000m) -> CONFLICT with A
    # Tier 2 (sep: 600m) -> CONFLICT with A
    # Tier 1 (sep: 400m) -> NO CONFLICT
    # This tests that B is correctly rejected from two tiers before being placed.
    pytest.param(
        conflict_data,
        [
            {'tier_id': 3, 'method': 'percentile', 'above_pctl': 75, 'separation': 1000},
            {'tier_id': 2, 'method': 'percentile', 'above_pctl': 50, 'separation': 600},
            {'tier_id': 1, 'method': 'percentile', 'above_pctl': 0, 'separation': 400}
        ],
        { 'A': 3, 'B': 1, 'C': 2, 'D': 1 },
        id="multi_tier_downgrade"
    ),

    # --- NEW Test Case 4: Intra-Tier Conflict Resolution ---
    # A, E, B, F are all candidates for Tier 3 (>66th percentile).
    # Tier 3 separation is 1000m.
    # A conflicts with E. B conflicts with F.
    # The engine must correctly select A (score 100) and B (score 99) because they
    # have higher scores than their respective conflicting neighbors E and F.
    pytest.param(
        multi_conflict_data,
        [
            {'tier_id': 3, 'method': 'percentile', 'above_pctl': 66, 'separation': 1000},
            {'tier_id': 2, 'method': 'percentile', 'above_pctl': 33, 'separation': 100},
            {'tier_id': 1, 'method': 'percentile', 'above_pctl': 0, 'separation': 10}
        ],
        { 'A': 3, 'B': 3, 'E': 2, 'F': 2, 'C': 2, 'D': 1 },
        id="intra_tier_conflict_prioritizes_by_score"
    ),

    # --- NEW Test Case 5: Empty Candidate Set ---
    # The first tier rule is designed to place ALL points.
    # Therefore, when the engine proceeds to the second tier rule, the set of
    # unassigned candidates will be empty, triggering the target code block.
    pytest.param(
        no_conflict_data,
        [
            # This first tier will successfully place ALL points.
            {'tier_id': 5, 'method': 'percentile', 'above_pctl': 0, 'separation': 0},
            # This second tier will have no unassigned candidates to process.
            {'tier_id': 1, 'method': 'percentile', 'above_pctl': 0, 'separation': 0}
        ],
        { 'A': 5, 'B': 5, 'C': 5, 'D': 5 }, # The expected final state
        id="all_points_placed_in_first_tier_triggers_empty_candidate_path"
    ),

    # --- NEW Test Case 6: Empty Tier-Specific Candidate Set ---
    # We use the 'range' method to create an impossible-to-satisfy rule.
    pytest.param(
        no_conflict_data,
        [
            # Tier 3 will place point A (score 100).
            {'tier_id': 3, 'method': 'percentile', 'above_pctl': 99, 'separation': 0},

            # Tier 2 looks for scores between 50 and 60. The remaining
            # candidates (B=99, C=40, D=10) do not fall in this range.
            # This will result in an empty `tier_candidates` DataFrame.
            {'tier_id': 2, 'method': 'range', 'above_score': 50, 'below_score': 60, 'separation': 0},

            # Tier 1 will then place the remaining points B, C, and D.
            {'tier_id': 1, 'method': 'percentile', 'above_pctl': 0, 'separation': 0},
        ],
        { 'A': 3, 'B': 1, 'C': 1, 'D': 1 }, # The expected final state
        id="impossible_range_rule_triggers_empty_tier_candidate_path"
    ),
]


@pytest.mark.parametrize(
    "input_df, tier_rules, expected_tiers", TEST_CASES
)
def test_classification_engine_percentile_mode(
        input_df: pd.DataFrame,
        tier_rules: list,
        expected_tiers: dict,
        mock_logger: logging.Logger
):
    """
    Tests the ClassificationEngine's core logic for percentile-based tiering
    across multiple scenarios, including downgrades and intra-tier conflicts.
    """
    # --- STAGE 1: Setup ---
    config = ClassificationConfig(
        id_column="id",
        score_column="score",
        output_tier_column="final_tier",
        tiers=tier_rules
    )
    engine = ClassificationEngine(config, mock_logger)

    # --- STAGE 2: Execution ---
    result_df = engine.classify(input_df.copy())

    # --- STAGE 3: Validation ---
    actual_tiers = result_df.set_index(config.id_column)[config.output_tier_column].to_dict()
    assert actual_tiers == expected_tiers