# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Command-line interface of PANAME.

The CLI is organized by extraction technique: ``mia``, ``discoverable-extraction``
and ``reconstruction`` each expose ``list``, ``run`` and ``use-cases`` subcommands.
The historical flat ``run-mia`` / ``list-mias`` / ``list-use-cases`` names are kept
as top-level aliases of the ``mia`` group.
"""

import argparse
import logging
from pathlib import Path

from tyro.extras import SubcommandApp

from paname.config import configure_logging
from paname.scripts import discoverable_extraction, mia, reconstruction


logger = logging.getLogger(__name__)


def main(args: list[str] | None = None) -> None:
    """Run the PANAME command-line interface and exit."""
    app = SubcommandApp()
    app.command(mia.build_app(), name="mia")
    app.command(discoverable_extraction.build_app(), name="discoverable-extraction")
    app.command(reconstruction.build_app(), name="reconstruction")

    # Historical names kept as aliases of the mia group.
    app.command(name="list-mias")(mia.list_techniques)
    app.command(name="list-use-cases")(mia.use_cases)
    app.command(name="run-mia")(mia.run)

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
