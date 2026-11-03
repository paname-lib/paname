# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Logging configuration and CLI tests without loading models or datasets."""

import importlib.util
import logging
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest

from paname.config import configure_logging, env_config


@pytest.fixture(autouse=True)
def restore_logging(monkeypatch):
    logger = logging.getLogger("paname")
    handlers, level, propagate = logger.handlers[:], logger.level, logger.propagate
    monkeypatch.setattr(env_config, "logging_conf_str", None)
    yield
    for handler in logger.handlers[:]:
        if handler not in handlers:
            logger.removeHandler(handler)
            handler.close()
    logger.handlers = handlers
    logger.setLevel(level)
    logger.propagate = propagate


def test_import_does_not_configure_logging(tmp_path):
    source = Path(__file__).resolve().parents[2] / "src"
    code = """
import logging
import logging.config
from pathlib import Path

def forbidden(*args, **kwargs):
    raise AssertionError("Import configured logging")
logging.FileHandler = forbidden
logging.config.dictConfig = forbidden
root = logging.getLogger()
handler = logging.StreamHandler()
root.addHandler(handler)
third_party = logging.getLogger("PIL")
third_party.setLevel(logging.DEBUG)
import paname.config
assert root.handlers == [handler]
assert third_party.level == logging.DEBUG
assert logging.getLogger("paname").level == logging.NOTSET
assert all(isinstance(h, logging.NullHandler) for h in logging.getLogger("paname").handlers)
assert not Path("logs").exists()
"""
    # The isolated interpreter cannot discover the parent's coverage configuration from tmp_path.
    clean_env = {k: v for k, v in os.environ.items() if not k.startswith(("COV_CORE_", "COVERAGE_"))}
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env={**clean_env, "PYTHONPATH": str(source)},
        check=True,
        capture_output=True,
        text=True,
    )


def test_library_records_reach_application_handler(caplog):
    with caplog.at_level(logging.INFO):
        logging.getLogger("paname.io.dataset").info("Application receives this record")
    assert "Application receives this record" in caplog.text


def test_configuration_is_repeatable_and_filters_levels(tmp_path, capsys):
    log_file = tmp_path / "nested" / "audit.log"
    configure_logging("DEBUG", log_file)
    configure_logging("WARNING", log_file)
    logger = logging.getLogger("paname.io.dataset")
    logger.info("Hidden detail")
    logger.warning("Visible warning")
    console = capsys.readouterr()
    assert console.out == ""
    assert console.err.count("Visible warning") == 1
    assert "WARNING [paname.io.dataset]" in console.err
    assert "Hidden detail" not in console.err
    assert log_file.read_text().count("Visible warning") == 1
    assert "Hidden detail" not in log_file.read_text()


def test_configuration_preserves_application_and_dependency_handlers():
    root = logging.getLogger()
    root_handlers = root.handlers[:]
    dependency = logging.getLogger("PIL")
    dependency_level = dependency.level
    application_handler = logging.NullHandler()
    logger = logging.getLogger("paname")
    logger.addHandler(application_handler)
    configure_logging()
    configure_logging("DEBUG")
    assert application_handler in logger.handlers
    assert root.handlers == root_handlers
    assert dependency.level == dependency_level


def test_custom_json_configuration_is_explicit(monkeypatch, capsys):
    monkeypatch.setattr(
        env_config,
        "logging_conf_str",
        '{"version": 1, "disable_existing_loggers": false, '
        '"handlers": {"console": {"class": "logging.StreamHandler"}}, '
        '"loggers": {"paname": {"handlers": ["console"], "level": "ERROR", "propagate": false}}}',
    )
    configure_logging("DEBUG")
    logger = logging.getLogger("paname")
    logger.warning("Hidden warning")
    logger.error("Custom output")
    assert capsys.readouterr().err == "Custom output\n"


@pytest.fixture(name="cli_module")
def fake_use_cases(monkeypatch):
    use_cases = {
        "cifar10_mobilenet": ["ONNX_IMAGE_CLASSIFIER_CIFAR10", "TORCH_IMAGE_CLASSIFIER_CIFAR10"],
        "gpt2_imdb": ["GPT2_IMDB"],
        "gpt2_wikitext": ["GPT2_WIKITEXT"],
        "ministrallm_fineweb_hf_lm": ["MINISTRAL_FINEWEB_HF"],
        "pythia_mimir": ["PYTHIA_MIMIR_PILE_13_0_8"],
        "sklearn_classifier_synthetic": ["SKLEARN_CLASSIFIER_SYNTHETIC"],
        "sklearn_regressor_synthetic": ["SKLEARN_REGRESSOR_SYNTHETIC"],
        "ministrallm_fineweb_gguf": ["MINISTRAL_FINEWEB_GGUF"],
        "ministrallm_fineweb_vllm_offline": ["MINISTRAL_FINEWEB_SAFETENSORS"],
    }
    for name, exports in use_cases.items():
        module = ModuleType(f"use_cases.{name}")
        for export in exports:
            setattr(module, export, Mock())
        monkeypatch.setitem(sys.modules, module.__name__, module)
    source = Path(__file__).resolve().parents[2] / "src/paname/scripts/run_mia.py"
    spec = importlib.util.spec_from_file_location("paname.scripts.run_mia", source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(name="command_dispatch")
def fake_command_dispatch(monkeypatch, cli_module):
    dispatch = Mock()
    monkeypatch.setattr(cli_module, "dispatch", dispatch)
    return dispatch


@pytest.mark.parametrize("flags_first", [True, False])
def test_cli_configures_before_dispatch_and_separates_output(
    cli_module, command_dispatch, tmp_path, capsys, flags_first
):
    def dispatch(args):
        assert args == ["list-mias"]
        logging.getLogger("paname.scripts.run_mia").debug("Startup diagnostic")
        print("Loss")

    command_dispatch.side_effect = dispatch
    log_file = tmp_path / "cli.log"
    flags = ["--log-level", "DEBUG", "--log-file", str(log_file)]
    cli_module.main(flags + ["list-mias"] if flags_first else ["list-mias"] + flags)
    output = capsys.readouterr()
    assert output.out == "Loss\n"
    assert output.err.count("Startup diagnostic") == 1
    assert "Startup diagnostic" in log_file.read_text()


@pytest.mark.parametrize("unexpected", [False, True])
def test_cli_logs_failure_once_and_exits(cli_module, command_dispatch, capsys, unexpected):
    error = RuntimeError("Backend failed") if unexpected else ValueError("Invalid configuration")
    command_dispatch.side_effect = error
    with pytest.raises(SystemExit) as raised:
        cli_module.main(["run-mia"])
    assert raised.value.code == 1
    output = capsys.readouterr()
    assert output.out == ""
    assert output.err.count("ERROR [paname.scripts.run_mia]") == 1
    assert ("Traceback" in output.err) is unexpected
    assert str(error) in output.err


def test_cli_reports_configuration_failure_before_dispatch(cli_module, command_dispatch, capsys):
    with pytest.raises(SystemExit) as raised:
        cli_module.main(["--log-file", os.devnull + "/audit.log", "list-mias"])
    assert raised.value.code == 2
    command_dispatch.assert_not_called()
    assert "Cannot configure logging" in capsys.readouterr().err


def test_cli_preserves_parser_exit(cli_module, command_dispatch, capsys):
    command_dispatch.side_effect = SystemExit(2)
    with pytest.raises(SystemExit) as raised:
        cli_module.main(["invalid-command"])
    assert raised.value.code == 2
    assert "Command failed" not in capsys.readouterr().err
