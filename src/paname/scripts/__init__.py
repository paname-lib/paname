# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Command-line interface of PANAME.

The CLI is organized by extraction technique: ``mia`` and ``reconstruction`` each
expose ``list``, ``run`` and ``use-cases`` subcommands, and ``experimental`` groups
rougher techniques (e.g. ``discoverable-extraction``) whose API is subject to change.
The historical flat ``run-mia`` / ``list-mias`` / ``list-use-cases`` names are kept
as top-level aliases of the ``mia`` group.
"""

import argparse
import logging
from pathlib import Path

from tyro.extras import SubcommandApp

import paname.experimental.scripts as experimental_scripts
from paname.config import configure_logging
from paname.scripts import mia, reconstruction


logger = logging.getLogger(__name__)


def build_app():
    """Run the PANAME command-line interface and exit."""
    app = SubcommandApp()
    app.command(mia.build_app(), name="mia")
    app.command(reconstruction.build_app(), name="reconstruction")
    app.command(experimental_scripts.build_app(), name="experimental")
    return app


def main(args: list[str] | None = None) -> None:
    app = build_app()

    # ``--log-level`` / ``--log-file`` are parsed up front so that subcommands
    # log through the configured handler.
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"], default="INFO")
    parser.add_argument("--log-file", type=Path)
    options, remaining = parser.parse_known_args(args)
    try:
        configure_logging(options.log_level, options.log_file)
    except (ValueError, OSError) as error:
        parser.error(f"Cannot configure logging: {error}")
    try:
        app.cli(args=remaining)
    except (ValueError, FileNotFoundError, PermissionError) as error:
        logger.error("Command failed: %s", error)
        raise SystemExit(1) from None
    except Exception:  # pylint: disable=broad-exception-caught
        logger.exception("Command failed unexpectedly")
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
