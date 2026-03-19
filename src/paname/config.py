# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""Configuration and logging setup for the project.

This module defines the directory structure, default logging configuration,
and the Pydantic settings class used to manage environment variables and
application settings.
"""

import json
import logging.config
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings


PACKAGE_PATH = Path(__file__).resolve().parent

"""Path: The absolute path to the package directory."""


SRC_PATH = PACKAGE_PATH.parent

"""Path: The absolute path to the source directory."""


_ROOT_PATH = PACKAGE_PATH.parent.parent  # Accessible from clone of the project, not from package
_LOGS_PATH = _ROOT_PATH / "logs"

# Default Cache dir
CACHE_DIR = _ROOT_PATH / ".cache"
# Cached artifacts
DATASETS_CACHE_DIR = CACHE_DIR / "datasets"
MODELS_CACHE_DIR = CACHE_DIR / "models"
SHADOW_POOL_CACHE_DIR = CACHE_DIR / "shadow_pools"

DEFAULT_LOGGING_CONF = (
    """
    {
        "version": 1,
        "disable_existing_loggers": false,
        "formatters": {
            "simple": {
                "class": "logging.Formatter",
                "format": "%(asctime)s %(levelname)s [%(name)s] %(message)s",
                "datefmt": "%Y/%m/%d %H:%M:%S"
            }
        },
        "handlers": {
            "scripts_file": {
                "class": "logging.FileHandler",
                "mode": "a",
                "formatter": "simple","""
    + f""" "filename": "{_LOGS_PATH / 'scripts.log'}","""
    + """
                "encoding": "utf-8",
                "level": "INFO"
            },
            "paname_file": {
                "class": "logging.FileHandler",
                "mode": "a",
                "formatter": "simple","""
    + f""" "filename": "{_LOGS_PATH / 'paname.log'}","""
    + """
                "encoding": "utf-8",
                "level": "INFO"
            },
            "console_warning": {
                "class": "logging.StreamHandler",
                "formatter": "simple",
                "level": "WARNING"
            }
        },
        "loggers": {
            "scripts": {"handlers": ["scripts_file"], "level": "INFO"},
            "paname": {"handlers": ["paname_file", "console_warning"], "level": "INFO"}
        }
    }
"""
)

"""str: The default logging configuration in JSON format."""


class Config(BaseSettings):
    """Configuration settings for the application.

    This class loads settings from environment variables or uses defaults defined
    in the code.

    Parameters
    ----------

    logging_conf_str : str, default=DEFAULT_LOGGING_CONF
        Logging configuration as a json str.
    """

    logging_conf_str: str = Field(default=DEFAULT_LOGGING_CONF, description="Logging config as a json str")


env_config = Config()
"""Config: The instantiated configuration object."""

_LOGS_PATH.mkdir(exist_ok=True)
logging.config.dictConfig(json.loads(env_config.logging_conf_str))
