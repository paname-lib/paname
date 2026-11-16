# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Configuration and logging setup for the project.

This module defines the directory structure, default logging configuration,
and the Pydantic settings class used to manage environment variables and
application settings.
"""

import json
import logging
import logging.config
from pathlib import Path
from typing import Literal

from platformdirs import user_cache_dir, user_data_dir
from pydantic import Field
from pydantic_settings import BaseSettings


# Constants for platform-specific directories
APP_NAME = "paname"

PACKAGE_PATH = Path(__file__).resolve().parent
SRC_PATH = PACKAGE_PATH.parent
PANAME_PATH = SRC_PATH.parent

EPSILON = 1e-15
DIV_EPSILON = 1e-6

# Use platformdir
_LOGS_PATH = PANAME_PATH / "logs"
_CACHE_PATH = Path(user_cache_dir(APP_NAME))
_HF_CACHE_DIR = _CACHE_PATH / "hf_cache"
_ONNX_CACHE_DIR = _CACHE_PATH / "onnx_cache"
_OUTPUT_PATH = Path(user_data_dir(APP_NAME)) / "output"

# Ensure directories exist
for path in [_CACHE_PATH, _OUTPUT_PATH]:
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
        "console": {"class": "logging.StreamHandler", "formatter": "simple", "level": "INFO"},
    },
    "loggers": {
        "paname": {"handlers": ["console"], "level": "INFO", "propagate": False},
    },
}

DEFAULT_LOGGING_CONF = json.dumps(DEFAULT_LOGGING_CONF_DICT)


class Config(BaseSettings):
    """Configuration settings for the application."""

    logging_conf_str: str | None = Field(default=None, description="Opt-in logging configuration as a JSON string")


env_config = Config()


LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
_owned_handlers: list[logging.Handler] = []


def configure_logging(level: LogLevel = "INFO", log_file: Path | None = None) -> None:
    """Configure PANAME stderr and optional file output, leaving root handlers intact.

    Repeated calls replace only handlers installed by this function. An explicit
    ``LOGGING_CONF_STR`` environment setting instead applies a custom dictConfig;
    that configuration takes precedence over ``level`` and ``log_file``.
    """
    logger = logging.getLogger("paname")
    handlers: list[logging.Handler] = []
    if env_config.logging_conf_str is None:
        # Open the file before changing existing handlers, so failures preserve them.
        if log_file is not None:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
        handlers.append(logging.StreamHandler())
        formatter = logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s", "%Y/%m/%d %H:%M:%S")
        for handler in handlers:
            handler.setFormatter(formatter)
            handler.setLevel(level)

    for handler in _owned_handlers:
        logger.removeHandler(handler)
        handler.close()
    _owned_handlers.clear()

    if env_config.logging_conf_str is not None:
        logging.config.dictConfig(json.loads(env_config.logging_conf_str))
        return

    for handler in handlers:
        logger.addHandler(handler)
    _owned_handlers.extend(handlers)
    logger.setLevel(level)
    logger.propagate = False
