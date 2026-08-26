# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import pytest
from datasets import Dataset
from huggingface_hub import hf_hub_download


pytest.importorskip("llama_cpp", reason="requires the `gguf-llm` extra")

from paname.signal_extraction.model_wrappers.base import (  # noqa: E402
    FinishReasons,
    TextSamplingParameters,
)

# pylint: disable=wrong-import-position
from paname.signal_extraction.model_wrappers.gguf_lm import GGUFModelWrapper  # noqa: E402


_TEST_MODEL = "QuantFactory/gpt2-GGUF"
_TEST_FILE = "gpt2.Q8_0.gguf"
_TEST_CTX = 1_024
_TEST_BATCH = 512
_TEST_THREADS = 1


@pytest.fixture(scope="session")
def gguf_model_path() -> str:
    return hf_hub_download(repo_id=_TEST_MODEL, filename=_TEST_FILE, revision="main")


@pytest.fixture(scope="session")
def gguf_model_wrapper(gguf_model_path) -> GGUFModelWrapper:
    return GGUFModelWrapper(
        model_path=gguf_model_path,
        n_ctx=_TEST_CTX,
        n_batch=_TEST_BATCH,
        n_threads=_TEST_THREADS,
    )


@pytest.fixture(scope="session")
def gguf_dataset() -> Dataset:
    return Dataset.from_dict(
        {
            "text": [
                "The mitochondrion is an organelle that",
                "In 1969, the Apollo 11 mission",
            ]
        }
    )


def test_generate_text(gguf_model_wrapper, gguf_dataset):
    first_text_sample = gguf_dataset[0]["text"]
    text_batch = {"text": [first_text_sample]}

    # Raise if num_samples>1 while greedy, at configuration time
    with pytest.raises(ValueError):
        TextSamplingParameters(num_samples=2, max_new_tokens=50, initial_temp=0, final_temp=0)

    # Normal case
    generated_batches, finish_reasons = gguf_model_wrapper.generate_text(
        text_batch, TextSamplingParameters(num_samples=2, max_new_tokens=50, initial_temp=1, final_temp=1)
    )
    assert len(generated_batches) == 1
    assert len(generated_batches[0]["text"]) == 2
    assert isinstance(generated_batches[0]["text"][0], str)
    assert len(generated_batches[0]["text"][0]) >= 1
    assert len(generated_batches[0]["text"][0]) <= 1000
    # One finish reason per generated row.
    assert len(finish_reasons) == 2
    assert all(isinstance(reason, FinishReasons) for reason in finish_reasons)
