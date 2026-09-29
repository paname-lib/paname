# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Tests for the machine-readable SignalSpec declaration (Task 1.1)."""

from dataclasses import FrozenInstanceError

import pytest

from paname.signal_extraction.extractors import LossExtractor, TextExtractor
from paname.signal_extraction.signal_spec import SignalSpec


@pytest.fixture
def extractor():
    return LossExtractor()


def test_signal_spec_defaults(extractor):
    spec = SignalSpec(extractor)

    assert spec.extractor is extractor
    assert spec.source == "target"
    assert spec.dataset == "audit"
    assert spec.stack_axis is None


def test_signal_spec_is_frozen(extractor):
    spec = SignalSpec(extractor)

    with pytest.raises(FrozenInstanceError):
        spec.source = "reference"  # type: ignore[misc]


def test_is_externally_collectable(extractor):
    assert SignalSpec(extractor, dataset="audit").is_externally_collectable is True
    assert SignalSpec(extractor, dataset="population").is_externally_collectable is True


def test_is_externally_collectable_rejects_mia_generated(extractor):
    # MIA-owned derivative datasets are produced by the MIA itself, not by a generic collector.
    assert SignalSpec(extractor, dataset="perturbed").is_externally_collectable is False
    assert SignalSpec(extractor, dataset="neighbors").is_externally_collectable is False


def test_signal_spec_equality_and_hash(extractor):
    a = SignalSpec(extractor, source="reference", dataset="audit")
    b = SignalSpec(extractor, source="reference", dataset="audit")

    assert a == b
    assert hash(a) == hash(b)


def test_signal_spec_holds_text_extractor():
    # TextExtractor is a frozen dataclass (column param) and must remain usable/hashable.
    text_spec = SignalSpec(TextExtractor(column="text"))

    assert text_spec.extractor.column == "text"
    assert hash(text_spec) == hash(SignalSpec(TextExtractor(column="text")))
