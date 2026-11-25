..
   SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
..
   SPDX-License-Identifier: LicenseRef-PanameLicense

Logging and failure diagnostics
===============================

PANAME uses Python's standard ``logging`` package. Library imports install only
an inert ``NullHandler`` on the ``paname`` logger: they do not configure output,
open log files, or change third-party logging levels. Records propagate to the
application's handlers by default.

Command line
------------

The CLI configures logging before executing commands. By default, PANAME
messages at ``INFO`` and above go to stderr, with timestamps, levels and module
names. Command results, such as ``list-mias``, remain on stdout.

Logging flags can appear before or after the subcommand::

    paname --log-level DEBUG --log-file output/audit.log run-mia --use-case-name SKLEARN_CLASSIFIER_SYNTHETIC
    paname list-mias --log-level WARNING

``--log-file`` additionally appends the same records to a UTF-8 file, creating
parent directories as needed. No log file is created by default. Supported
levels are ``DEBUG``, ``INFO``, ``WARNING``, ``ERROR`` and ``CRITICAL``.
Audit messages identify loading, fitting, scoring and reporting stages, with
attack names and completion timings. Expected configuration/file errors produce
one error message and exit status 1; unexpected failures include a traceback.
Argument parsing errors retain exit status 2.

Scripts and notebooks
---------------------

For standalone use, explicitly configure PANAME output::

    from pathlib import Path
    from paname.config import configure_logging

    configure_logging(level="INFO", log_file=Path("output/audit.log"))

Repeated calls replace only the handlers installed by this helper. Root handlers
and third-party logging levels are preserved. Explicit setup sets the ``paname``
logger's level and stops propagation to root, avoiding duplicate console output.
Existing handlers attached directly to ``paname`` remain installed.

An application that already manages logging can use its existing configuration
without calling the helper. For example::

    import logging

    logging.basicConfig(level=logging.INFO)
    logging.getLogger("paname.signal_extraction").setLevel(logging.DEBUG)

Migration from import-time configuration
----------------------------------------

Importing ``paname.config`` no longer applies ``env_config.logging_conf_str``.
The default ``logs/paname.log`` and ``logs/scripts.log`` files are no longer
created automatically. Call ``configure_logging()`` explicitly in scripts that
previously relied on that behavior, or configure logging in the host application.

The existing ``LOGGING_CONF_STR`` environment variable remains available as an
advanced opt-in JSON ``dictConfig``. When set, ``configure_logging()`` applies it
instead of its built-in configuration; it takes precedence over ``--log-level``
and ``--log-file``. Custom dictionaries can change application and third-party
logging settings, so their handlers and propagation rules are caller-owned.
The legacy ``DEFAULT_LOGGING_CONF`` constant now describes stderr-only output.

Contributor conventions
-----------------------

* In library modules, use ``logger = logging.getLogger(__name__)``. Root-level
  use cases use ``logging.getLogger(f"paname.{__name__}")`` so the same
  configuration controls their diagnostics.
* Use deferred formatting: ``logger.info("Loaded model %s", model_name)``.
* Use ``DEBUG`` for batch details, shapes, cache decisions and detailed timings;
  ``INFO`` for normal lifecycle events; ``WARNING`` for recoverable degradation;
  and ``ERROR`` for failed operations.
* Preserve actual command results on stdout. Send diagnostic messages through
  logging. Keep progress bars separate from diagnostic records.
* Raise meaningful exceptions and preserve causes with ``raise ... from ...``.
  The CLI logs terminal failures once. Avoid logging and reraising the same
  failure at each layer. Log handled failures where recovery happens.
* Include model/use-case identifiers, attack names, stages and sample indices
  where helpful. Do not include prompts, dataset samples or credentials in
  messages or exception text. Third-party exception messages are not redacted
  automatically.
