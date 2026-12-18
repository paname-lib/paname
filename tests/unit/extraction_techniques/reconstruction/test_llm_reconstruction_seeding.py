# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Reconstruction sampling must replay without duplicating generation batches."""

from unittest.mock import Mock

import numpy as np
import pytest
from datasets import Dataset

from paname.extraction_techniques.mia.base import AbstractMIA
from paname.extraction_techniques.reconstruction.llm_from_sampling import LLMFromSamplingReconstruction
from paname.io.dataset import PanameDataset
from paname.signal_extraction.model_wrappers.base import FinishReasons, ModelWrapperBase
from paname.signal_extraction.model_wrappers.text_sampling import DEFAULT_TEXT_SAMPLING, TextSamplingParameters
from paname.typing import TextBatch


class _TextSampler(ModelWrapperBase):
    def __init__(self):
        self.seeds = []

    def check_sampling_parameters(self, sampling_parameters):
        pass

    def generate_text(
        self, batch: TextBatch | None = None, sampling_parameters: TextSamplingParameters = DEFAULT_TEXT_SAMPLING
    ) -> tuple[list[TextBatch], list[FinishReasons]]:
        self.seeds.append(sampling_parameters.seed)
        rng = np.random.default_rng(sampling_parameters.seed)
        n_prompts = 1 if batch is None else len(batch["text"])
        return [
            {"text": [str(value) for value in rng.integers(0, 2**32, sampling_parameters.num_samples)]}
            for _ in range(n_prompts)
        ], []


def _prefix_batches(dataset):
    for start in range(0, len(dataset), 2):
        yield {"text": list(dataset.ds[start : start + 2]["text"])}


@pytest.mark.parametrize("conditional", [False, True])
@pytest.mark.parametrize("seed", [None, 0, 1234])
def test_reconstruction_seeds_every_batch(conditional, seed):
    prefixes = PanameDataset(Dataset.from_dict({"text": ["prefix:"] * 3, "membership": [False] * 3}))

    def run(run_seed):
        wrapper = _TextSampler()
        mia = Mock(spec=AbstractMIA, _model_wrapper=wrapper)
        attack = LLMFromSamplingReconstruction(wrapper, mia, num_samples=5, generation_batch_size=2, seed=run_seed)
        # Isolate candidate generation from the independent scoring stage.
        attack._score_candidates = Mock(side_effect=lambda dataset, _dataloader_builder: np.zeros(len(dataset)))
        candidates, _ = attack.reconstruct(
            dataloader_builder=_prefix_batches, prefix_dataset=prefixes if conditional else None
        )
        return list(candidates.ds["text"]), wrapper.seeds

    texts, seeds = run(seed)
    assert len(texts) == (15 if conditional else 5)
    assert len(set(texts)) == len(texts)
    offsets = [0, 10] if conditional else [0, 2, 4]
    assert seeds == ([None] * len(offsets) if seed is None else [seed + offset for offset in offsets])
    if seed is not None:
        assert run(seed)[0] == texts
        assert run(seed + 1)[0] != texts
