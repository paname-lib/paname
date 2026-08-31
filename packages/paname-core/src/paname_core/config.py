# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Configuration and logging setup for the project.

This module defines the directory structure, default logging configuration,
and the Pydantic settings class used to manage environment variables and
application settings.
"""

import json
import logging.config
from pathlib import Path

from platformdirs import user_cache_dir, user_data_dir
from pydantic import Field
from pydantic_settings import BaseSettings


def get_root_directory(path: Path | None = None) -> Path:
    """Get 'uv' project root directory."""
    if path is None:
        path = Path().cwd()
    return path.absolute() if Path(path, ".venv").exists() else get_root_directory(path.parent)


# Constants for platform-specific directories
APP_NAME = "paname"

PANAME_PATH = get_root_directory()
# SRC_PATH = PACKAGE_PATH.parent
# PANAME_PATH = SRC_PATH.parent

EPSILON = 1e-15
DIV_EPSILON = 1e-6

# Use platformdir
_LOGS_PATH = PANAME_PATH / "logs"
_CACHE_PATH = Path(user_cache_dir(APP_NAME))
_HF_CACHE_DIR = _CACHE_PATH / "hf_cache"
_ONNX_CACHE_DIR = _CACHE_PATH / "onnx_cache"
_OUTPUT_PATH = Path(user_data_dir(APP_NAME)) / "output"

# Ensure directories exist
for path in [_LOGS_PATH, _CACHE_PATH, _OUTPUT_PATH]:
    path.mkdir(parents=True, exist_ok=True)

DEFAULT_LOGGING_CONF_DICT = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "simple": {
            "class": "logging.Formatter",
            "format": "%(asctime)s %(levelname)s [%(name)s] %(message)s",
            "datefmt": "%Y/%m/%d %H:%M:%S",
        }
    },
    "handlers": {
        "scripts_file": {
            "class": "logging.FileHandler",
            "mode": "a",
            "formatter": "simple",
            "filename": str(_LOGS_PATH / "scripts.log"),
            "encoding": "utf-8",
            "level": "INFO",
        },
        "paname_file": {
            "class": "logging.FileHandler",
            "mode": "a",
            "formatter": "simple",
            "filename": str(_LOGS_PATH / "paname.log"),
            "encoding": "utf-8",
            "level": "INFO",
        },
        "console_warning": {"class": "logging.StreamHandler", "formatter": "simple", "level": "WARNING"},
    },
    "loggers": {
        "scripts": {"handlers": ["scripts_file"], "level": "INFO"},
        "paname": {"handlers": ["paname_file", "console_warning"], "level": "INFO"},
    },
}

DEFAULT_LOGGING_CONF = json.dumps(DEFAULT_LOGGING_CONF_DICT)


class Config(BaseSettings):
    """Configuration settings for the application."""

    logging_conf_str: str = Field(default=DEFAULT_LOGGING_CONF, description="Logging config as a json str")


env_config = Config()

# Initialize logging
logging.config.dictConfig(json.loads(env_config.logging_conf_str))
