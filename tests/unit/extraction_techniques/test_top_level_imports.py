# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Unit tests for the public top-level import surface of the extraction-technique packages."""

from paname.extraction_techniques import discoverable_extraction, mia, reconstruction


def test_mia_top_level_imports() -> None:
    """Every final MIA attack class is importable from ``paname.extraction_techniques.mia``.

    Base/abstract classes and internal plumbing intentionally stay behind deep imports.
    """
    expected = {
        "AttackModelWithShadowModelsMIA",
        "DirectAttackModelMIA",
        "GradientMIA",
        "LiRA",
        "LossMIA",
        "MinKProbMIA",
        "MultiTargetHSJA",
        "NeighborhoodMIA",
        "NoiseLabelOnlyMIA",
        "PerplexityMIA",
        "ReferenceBasedMIA",
        "RMIA",
        "ZlibMIA",
    }
    assert expected.issubset(set(mia.__all__))
    for name in expected:
        assert hasattr(mia, name), name
    for name in ("AbstractMIA", "SignalBasedAbstractMIA", "AbstractShadowModelPool"):
        assert name not in mia.__all__, name


def test_discoverable_extraction_top_level_imports() -> None:
    """The discoverable-extraction API is importable from the package top level."""
    expected = {
        "DiscoverableExtraction",
        "DiscoverableExtractionResult",
        "ExampleExtraction",
        "discoverable_extraction_rate",
        "is_discoverably_extractable",
    }
    assert expected.issubset(set(discoverable_extraction.__all__))
    for name in expected:
        assert hasattr(discoverable_extraction, name), name


def test_reconstruction_top_level_imports() -> None:
    """Every final reconstruction attack class is importable from the package top level.

    Base/abstract classes and internal plumbing intentionally stay behind deep imports.
    """
    expected = {
        "DiffusionReconstruction",
        "InformedAdversaryClassifierReconstruction",
        "LLMReconstruction",
    }
    assert expected.issubset(set(reconstruction.__all__))
    for name in expected:
        assert hasattr(reconstruction, name), name
    assert "AbstractReconstruction" not in reconstruction.__all__
