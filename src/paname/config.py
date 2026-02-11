# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT


import json
import logging.config
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings


PACKAGE_PATH = Path(__file__).resolve().parent
SRC_PATH = PACKAGE_PATH.parent
_ROOT_PATH = PACKAGE_PATH.parent.parent  # Accessible from clone of the project, not from package
_LOGS_PATH = _ROOT_PATH / "logs"
_HF_CACHE_DIR = _ROOT_PATH / ".hf_cache"
_ONNX_CACHE_DIR = _ROOT_PATH / ".onnx_cache"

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


class Config(BaseSettings):
    logging_conf_str: str = Field(default=DEFAULT_LOGGING_CONF, description="Logging config as a json str")


env_config = Config()

_LOGS_PATH.mkdir(exist_ok=True)
logging.config.dictConfig(json.loads(env_config.logging_conf_str))
