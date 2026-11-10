# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Unit tests for the reorganized PANAME command-line interface."""

import pytest

from paname.scripts import discoverable_extraction, main, mia, reconstruction


def _subcommand_names(app) -> set[str]:
    """Return the names of the subcommands registered on a tyro SubcommandApp."""
    return set(app._subcommands)  # noqa: SLF001


def test_top_level_exposes_the_three_technique_groups():
    app = mia.SubcommandApp()
    _register_top_level(app)
    assert _subcommand_names(app) == {
        "mia",
        "discoverable-extraction",
        "reconstruction",
        # Historical flat names kept as aliases.
        "list-mias",
        "list-use-cases",
        "run-mia",
    }


def _register_top_level(app) -> None:
    app.command(mia.build_app(), name="mia")
    app.command(discoverable_extraction.build_app(), name="discoverable-extraction")
    app.command(reconstruction.build_app(), name="reconstruction")
    app.command(mia.list_techniques, name="list-mias")
    app.command(mia.use_cases, name="list-use-cases")
    app.command(mia.run, name="run-mia")


def test_mia_group_exposes_list_run_use_cases():
    assert _subcommand_names(mia.build_app()) == {"list", "run", "use-cases"}


def test_discoverable_extraction_group_exposes_list_run_use_cases():
    assert _subcommand_names(discoverable_extraction.build_app()) == {"list", "run", "use-cases"}


def test_reconstruction_group_exposes_list_run_use_cases():
    assert _subcommand_names(reconstruction.build_app()) == {"list", "run", "use-cases"}


def test_mia_list_prints_registered_mias(capsys):
    mia.list_techniques()
    assert capsys.readouterr().out.splitlines() == list(mia.MIA_REGISTRY)


def test_mia_use_cases_lists_only_filtered_mia_use_cases(capsys):
    mia.use_cases()
    assert capsys.readouterr().out.splitlines() == list(mia.FILTERED_PANAME_USE_CASE_REGISTRY)


def test_discoverable_extraction_list_prints_registered_techniques(capsys):
    discoverable_extraction.list_techniques()
    assert capsys.readouterr().out.splitlines() == list(discoverable_extraction.DISCOVERABLE_EXTRACTION_REGISTRY)


def test_discoverable_extraction_use_cases(capsys):
    discoverable_extraction.use_cases()
    assert capsys.readouterr().out.splitlines() == list(
        discoverable_extraction.FILTERED_DISCOVERABLE_EXTRACTION_USE_CASE_REGISTRY
    )


def test_reconstruction_list_prints_registered_techniques(capsys):
    reconstruction.list_techniques()
    assert capsys.readouterr().out.splitlines() == list(reconstruction.RECONSTRUCTION_REGISTRY)


def test_reconstruction_use_cases(capsys):
    reconstruction.use_cases()
    assert capsys.readouterr().out.splitlines() == list(reconstruction.RECONSTRUCTION_USE_CASE_REGISTRY)


def test_use_case_registries_are_split_per_technique():
    mia_use_cases = set(mia.FILTERED_PANAME_USE_CASE_REGISTRY)
    de_use_cases = set(discoverable_extraction.FILTERED_DISCOVERABLE_EXTRACTION_USE_CASE_REGISTRY)
    reconstruction_use_cases = set(reconstruction.RECONSTRUCTION_USE_CASE_REGISTRY)

    # Every technique has at least one registered use case.
    assert mia_use_cases
    assert de_use_cases
    assert reconstruction_use_cases

    # Discoverable extraction has its own use cases, disjoint from the others.
    assert de_use_cases.isdisjoint(mia_use_cases)
    assert de_use_cases.isdisjoint(reconstruction_use_cases)

    # Reconstruction currently reuses the MIA text use cases it can run against.
    assert reconstruction_use_cases.issubset(mia_use_cases)


def test_reconstruction_run_rejects_unavailable_diffusion_technique():
    with pytest.raises(ValueError, match="carlinidiffusion2023"):
        reconstruction.run(use_case_name="GPT2_IMDB", technique="carlinidiffusion2023")


def test_run_mia_shim_reexports_historical_symbols():
    from paname.scripts import run_mia

    assert run_mia.main is main
    assert run_mia.run_mia_cli is mia.run
    assert run_mia.list_mias is mia.list_techniques
    assert run_mia.list_paname_use_cases is mia.use_cases
    assert run_mia.MIA_REGISTRY is mia.MIA_REGISTRY
