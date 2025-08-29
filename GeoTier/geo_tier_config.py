# geo_tier_config.py
"""Handles the loading and validation of the geo tier YAML configuration.

This module provides a flexible GeoTierConfig class that holds validated
configuration settings, making them accessible via object attributes. The structure
is defined by a single schema, ensuring there is a single source of truth.
"""

from pathlib import Path
from typing import List, Dict, Any

from YMLEditor.yaml_reader import ConfigLoader

# --- Schema: The Single Source of Truth for Configuration Structure ---
TIER_SCHEMA = {
    'type': 'dict',
    'required': True,
    'schema': {
        'tier_id': {'type': 'integer', 'required': True},
        'separation': {'type': 'number', 'required': True, 'min': 0},
        'method': {'type': 'string', 'required': False, "default": 'percentile'},
        'min_pctl': {'type': 'number', 'min': 0, 'max': 100},
        'min_score': {'type': 'number'}, # Added for 'score' method
        'style_weight':{'type': 'string', 'required': False},
    }
}

GEOTIER_SCHEMA = {
    'config_type': {'type': 'string','required': True,'allowed': ["GeoTierConfig"] },
    'id_column': {'type': 'string', 'required': True},
    'score_column': {'type': 'string', 'required': True},
    'output_style_tier_column': {'type': 'string', 'required': True},
    'output_tier_column': {'type': 'string', 'required': True},
    'default_tier_id': {'type': 'integer', 'required': False, 'default': 0},
    'ignore_scores_below': {'type': 'float', 'required': False, 'default': 0.0},
    'approximate_distance': {'type': 'boolean', 'required': False, 'default': False},
    'tiers': {'type': 'list', 'required': True, 'schema': TIER_SCHEMA},
}

class GeoTierConfig:
    """A flexible container for validated configuration settings."""

    def __init__(self, config_dict: Dict[str, Any]):
        """
        Initializes the config object with a pre-validated dictionary.

        Args:
            config_dict (Dict[str, Any]): A dictionary of configuration settings
                that has already been validated against the schema.
        """
        self._data = config_dict

    def __getattr__(self, name: str) -> Any:
        """
        Enables attribute-style access to the configuration dictionary.
        e.g., `config.score_column` instead of `config['score_column']`.

        Raises:
            AttributeError: If the key is not found in the configuration.
        """
        if name in self._data:
            return self._data[name]
        raise AttributeError(f"Configuration has no attribute '{name}'")

    def get(self, key: str, default: Any = None) -> Any:
        """Provides dictionary-style .get() access with a default value."""
        return self._data.get(key, default)

    @classmethod
    def from_yaml(cls, path: Path) -> "GeoTierConfig":
        """
        Loads and validates the configuration from a YAML file.

        Args:
            path (Path): The path to the YAML config file.

        Returns:
            A GeoTierConfig instance.
        """
        loader = ConfigLoader(GEOTIER_SCHEMA)
        config_dict = loader.read(path)
        return cls(config_dict)