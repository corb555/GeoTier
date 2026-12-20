"""Cerberus schemas and model configuration validation."""

from pathlib import Path

import yaml


def reject_output_scaling(config_path: Path) -> None:
    """Reject the retired final-score scaling configuration before schema loading.

    Feature-level ``scaler`` settings are valid and are not affected.

    Args:
        config_path: Path to the model YAML configuration.

    Raises:
        ValueError: If the YAML contains a top-level ``scaling`` key.
        OSError: If the configuration cannot be read.
        yaml.YAMLError: If the configuration is invalid YAML.
    """
    with Path(config_path).open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    if isinstance(config, dict) and "scaling" in config:
        raise ValueError(
            "Model configuration -> scaling is no longer supported. "
            "Remove the top-level 'scaling' block. Feature-level 'scaler' "
            "settings remain supported."
        )


CATEGORY_TIER_SCHEMA = {
    'type': 'dict', 'required': True, 'schema': {
        'tier_id': {'type': 'integer', 'required': True},
        'minimum': {'type': 'number', 'required': True},
    }
}

GEOTIER_GENERAL_SCHEMA = {
    "desc": {"type": "string", "required": False},
    "id_column": {"type": "string", "required": True},
    "score_column": {"type": "string", "required": True},
    "classification": {"type": "string", "required": False, "default": "percentile",
                       "allowed": ["percentile", "score"]},
    "output_tier_column": {"type": "string", "required": True},
    "output_raw_tier_column": {"type": "string", "required": True},
    "spatial_separation": {"type": "boolean", "required": False, "default": True},
    "default_tier_id": {"type": "integer", "required": False, "default": 0},
    "ignore_scores_below": {"type": "number", "required": False, "default": 0.0},
    "approximate_distance": {"type": "boolean", "required": False, "default": False},
    "density_modifier": {"type": "number", "required": False, "default": 1.0, "min": 0.000000001},
}

GEOTIER_CONFIG_SCHEMA = {
    "config_type": {"type": "string", "required": True, "allowed": ["GeoTierConfig"]},
    "general": {"type": "dict", "required": True, "schema": GEOTIER_GENERAL_SCHEMA},
    "tiers": {"type": "list", "required": True, "schema": CATEGORY_TIER_SCHEMA},
}

# --- Schema for the central separation config (tier_separation.yml) ---
SEPARATION_TIER_SCHEMA = {
    'type': 'dict', 'required': True, 'schema': {
        'tier_id': {'type': 'integer', 'required': True},
        'separation': {'type': 'number', 'required': True, 'min': 0},
    }
}

GEOTIER_SEPARATION_SCHEMA = {
    'config_type': {'type': 'string', 'required': True, 'allowed': ["GeoTierSeparation"]},
    'tiers': {'type': 'list', 'required': True, 'schema': SEPARATION_TIER_SCHEMA},
}

# Schema for Model config
#
# The model config owns all preprocessing and scoring behavior. Common preprocessing
# stays at the top level so switching between WLM, RFR, or another predictor does
# not change the feature preparation path. Model-specific settings live under the
# block named for that model.
WLM_FEATURE_SCHEMA = {
    'type': 'dict', 'schema': {
        'coefficient': {'type': 'number', 'required': True},
    }
}

MODEL_CONFIG_SCHEMA = {
    'config_type': {'type': 'string', 'required': True, 'allowed': ["ModelConfig"]},

    'anomaly_group_key': {'type': 'string', 'required': False},

    'model': {
        'type': 'string', 'required': True,
        'allowed': ['WLM', 'RFR', 'GBT', 'LOGR', 'SVM', 'SVR', 'LR']
    },

    'id_column': {'type': 'string', 'required': True},
    'name_column': {'type': 'string', 'required': True},

    # Output naming used by scoring/prediction.
    'score_key': {'type': 'string', 'required': True},

    # WLM-specific scoring configuration.
    'WeightedLinearModel': {
        'type': 'dict', 'required': False, 'schema': {
            'features': {
                'type': 'dict', 'required': True, 'valuesrules': WLM_FEATURE_SCHEMA,
            }, 'intercept': {'type': 'number', 'required': False, 'default': 0.0},
            'max_contribution': {'type': 'number', 'required': False, 'nullable': True},
            'verbose': {'type': 'boolean', 'required': False},
        }
    },

    # Optional model-specific sklearn parameter blocks. These are intentionally
    # permissive because sklearn estimator parameter sets differ by model and may
    # evolve independently of this schema.
    'rfr': {'type': 'dict', 'required': False}, 'gbt': {'type': 'dict', 'required': False},
    'logr': {'type': 'dict', 'required': False}, 'svm': {'type': 'dict', 'required': False},
    'svr': {'type': 'dict', 'required': False}, 'lr': {'type': 'dict', 'required': False},

    'one_hot_columns': {
        'type': 'list', 'schema': {'type': 'string'}, 'required': False, 'default': []
    }, 'fillna': {
        'type': 'dict', 'required': False, 'valuesrules': {'type': ['number', 'string', 'boolean']}
    }, 'conditional_adjustment': {
        'type': 'dict', 'required': False, 'default': {}
    }, 'ignore_columns': {
        'type': 'list', 'schema': {'type': 'string'}, 'required': False, 'default': []
    }, 'output_columns': {
        'type': 'list', 'schema': {'type': 'string'}, 'required': True
    },

    'feature_interactions': {
        'type': 'list', 'required': False, 'schema': {
            'type': 'dict', 'schema': {
                'output_column': {'type': 'string', 'required': True}, 'input_columns': {
                    'type': 'list', 'schema': {'type': 'string'}, 'required': True
                }, 'method': {
                    'type': 'string', 'allowed': ['logical_or'], 'required': True
                }
            }
        }
    },

    'derived_features': {
        'type': 'list', 'required': False, 'default': [], 'schema': {
            'type': 'dict', 'schema': {
                'output_column': {'type': 'string', 'required': True}, 'input_columns': {
                    'type': 'list', 'schema': {'type': 'string'}, 'required': True, 'minlength': 2,
                    'maxlength': 2
                }, 'method': {
                    'type': 'string', 'allowed': ['add', 'subtract', 'multiply', 'divide'],
                    'required': True
                }, 'zero_division': {'type': 'number', 'required': False, 'nullable': True},
            }
        }
    },

    'clip_outliers': {
        'type': 'dict', 'required': False, 'valuesrules': {
            'type': 'dict', 'schema': {
                'method': {
                    'type': 'string', 'allowed': ['IQR', 'threshold'], 'required': True
                }, 'factor': {'type': 'number', 'required': False, 'default': 1.5},
                'min': {'type': 'number', 'required': False},
                'max': {'type': 'number', 'required': False},
            }
        }
    },

    'scaler': {
        'type': 'dict', 'required': False, 'valuesrules': {
            'type': 'string',
            'allowed': ['standard', 'minmax', 'robust', 'power', 'sublinear', 'quantile', 'none']
        }
    },

    'smoothing': {
        'type': 'dict', 'required': False, 'schema': {
            'method': {'type': 'string', 'allowed': ['sigmoid', 'none'], 'required': True},
            'midpoint': {'type': 'number', 'required': False},
            'steepness': {'type': 'number', 'required': False}
        }
    }
}

FEATURE_DEFINITION_SCHEMA = {
    'type': 'dict', 'schema': {
        # Extraction representation used by ExtractOSM.
        'mode': {
            'type': 'string', 'required': True, 'allowed': ['value', 'asis', 'presence', 'score'],
        },
    }
}

FEATURES_CONFIG_SCHEMA = {
    'config_type': {'type': 'string', 'required': True, 'allowed': ["Features"]},

    # OSM extraction/classification rules that determine which source records and
    # base columns become part of the category feature table.
    'osm_filter': {'type': 'dict', 'required': True},
    'extract_osm': {'type': 'dict', 'required': False},

    'id_column': {'type': 'string', 'required': True},

    'require_name': {
        'type': 'boolean', 'required': False, 'default': True
    },

    'debug_ids': {
        'type': 'list', 'schema': {'type': 'integer'}, 'required': False,
    },

    # Named CSV merge rules. The ExtractOSM step does not use these rules;
    # EnrichFeatures pairs each name with an explicit --enrichment NAME=FILE.
    'enrichment': {
        'type': 'dict', 'required': False,
        'keysrules': {'type': 'string', 'empty': False},
        'valuesrules': {
            'type': 'dict', 'schema': {
                'columns': {
                    'type': 'list', 'required': True, 'empty': False,
                    'schema': {'type': 'string', 'empty': False},
                },
                'mode': {
                    'type': 'string', 'required': False,
                    'allowed': ['safe', 'overwrite'],
                },
            },
        },
    },

    # Canonical feature-table columns. Feature construction owns this list;
    # coefficients and other scoring policy belong in MODEL_CONFIG_SCHEMA.
    'features': {
        'type': 'list', 'required': True, 'schema': {
            'type': 'dict', 'keysrules': {'type': 'string'},
            'valuesrules': FEATURE_DEFINITION_SCHEMA,
        }
    },

    'style': {'type': 'string', 'required': False},
}

# Transitional alias for callers that still import the old constant name.
# The config itself must now declare config_type: Features.
# TODO remove old name
CLASSIFICATION_SCHEMA = FEATURES_CONFIG_SCHEMA

TEXT_WEIGHTS_SCHEMA = {
    "columns": {
        "type": "dict", "required": True, "schema": {
            "source": {"type": "string", "required": True, "empty": False},
            "output": {"type": "string", "required": True, "empty": False},
        },
    },
    # An empty list intentionally produces zero scores for all input rows.
    "text_weights": {
        "type": "list", "required": True, "schema": {
            "type": "dict", "schema": {
                "weight": {"type": "integer", "required": True},
                "description": {"type": "string", "required": True, "empty": False}, "contains": {
                    "type": "list", "required": False, "schema": {"type": "string", "empty": False}
                }, "match": {
                    "type": "list", "required": False, "schema": {"type": "string", "empty": False}
                },
            },
        },
    }
}


# EnrichFeatures configuration: independent from the legacy Features YAML.
# Matches {category}_enrichment.yml (no config_type field).
ENRICHMENT_SCHEMA = {
    'id_column': {'type': 'string', 'required': True, 'empty': False},
    'enrichment': {
        'type': 'dict', 'required': True, 'empty': False,
        'keysrules': {'type': 'string', 'empty': False},
        'valuesrules': {
            'type': 'dict', 'schema': {
                'columns': {
                    'type': 'list', 'required': True, 'empty': False,
                    'schema': {'type': 'string', 'empty': False},
                },
                'mode': {
                    'type': 'string', 'required': False,
                    'allowed': ['safe', 'overwrite'],
                },
            },
        },
    },
}

# Editor-level shape validation only. Full semantic validation of VectorLayers
# must use TileWorks.vector_layer_config.validate_document; the many cross-field
# checks (source branches, field references, geometry, Martin, extraction) cannot
# be represented faithfully by this intentionally minimal Cerberus schema.
OMT_SCHEMA = {
    'config_type': {
        'type': 'string', 'required': True, 'allowed': ['VectorLayers'],
    },
    'schema_version': {
        'type': 'integer', 'required': True, 'allowed': [1],
    },
    'defaults': {'type': 'dict', 'required': False},
    'layers': {
        'type': 'list', 'required': True, 'empty': False,
        'schema': {'type': 'dict'},
    },
}
