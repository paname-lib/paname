# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Unit tests for the LLM reconstruction technique (Carlini et al., 2021), with mock wrappers."""

from typing import Any

import datasets
import numpy as np
import pytest

from paname.extraction_techniques.mia.base import AbstractMIA
from paname.extraction_techniques.reconstruction.llm_from_sampling import LLMFromSamplingReconstruction
from paname.io.dataset import DataLoader, DataloaderBuilder, PanameDataset
from paname.metrics.reconstruction import ReconstructionResult
from paname.reporting.report import generate_reconstruction_report
from paname.signal_extraction.model_wrappers.base import FinishReasons
from paname.signal_extraction.model_wrappers.text_sampling import DEFAULT_TEXT_SAMPLING, TextSamplingParameters
from paname.typing import TextBatch, TextData


class FakeTextGenerationWrapper:
    """Minimal stand-in for a ``TextGenerationWrapper``.

    Mirrors the wrapper semantics: with a prefix batch, it returns one batch per prefix holding ``num_samples``
    continuations; unconditionally, a single batch holding ``num_samples`` texts.
    """

    def __init__(self, continuation: str = "X"):
        self.continuation = continuation
        self.calls: list[dict[str, Any]] = []

    def check_sampling_parameters(self, sampling_parameters: TextSamplingParameters) -> None:
        """Accept every sampling parameter."""
        del sampling_parameters

    def generate_text(
        self, batch: TextBatch | None = None, sampling_parameters: TextSamplingParameters = DEFAULT_TEXT_SAMPLING
    ) -> tuple[list[TextBatch], list[FinishReasons]]:
        """Return ``num_samples`` fixed continuations per prefix (or unconditionally)."""
        self.calls.append({"batch": batch, "num_samples": sampling_parameters.num_samples})
        n_prompts = 1 if batch is None else len(batch["text"])
        generated: list[TextBatch] = [
            {"text": [self.continuation] * sampling_parameters.num_samples} for _ in range(n_prompts)
        ]
        return generated, [FinishReasons.finishes_because_of_max_tokens] * (n_prompts * sampling_parameters.num_samples)


class FakeMIA(AbstractMIA[FakeTextGenerationWrapper, TextData]):
    """Scores each candidate by its length (stands in for e.g. ``PerplexityMIA``)."""

    def __init__(self, model_wrapper: FakeTextGenerationWrapper):
        super().__init__(model_wrapper)
        self.scored: list[PanameDataset] = []

    def fit_mia(self, mia_dataset: PanameDataset, dataloader_builder: DataloaderBuilder[TextData]) -> None:
        """No fitting is needed for this evaluator."""

    def compute_mia_score(self, mia_dataset: PanameDataset, dataloader_builder: Any) -> np.ndarray:
        """Return the length of each candidate text."""
        del dataloader_builder
        self.scored.append(mia_dataset)
        return np.array([len(text) for text in mia_dataset.ds["text"]], dtype=float)  # type: ignore[index]


@pytest.fixture(name="dataloader_builder")
def dataloader_builder_fixture():
    """Returns a deterministic dataloader builder yielding batches of 2 texts."""

    def _build(dataset: PanameDataset) -> DataLoader:
        def collate(batch: Any) -> dict[str, list[str]]:
            return {"text": [item["text"] for item in batch]}

        return DataLoader(
            dataset.ds,  # type: ignore
            batch_size=2,
            shuffle=False,
            drop_last=False,
            collate_fn=collate,
        )

    return _build


def exact_match_distance(reconstructed_batch: dict, ground_truth_batch: dict) -> np.ndarray:
    """Distance matrix: 0 for identical texts, 1 otherwise."""
    return np.array(
        [[float(rec != gt) for gt in ground_truth_batch["text"]] for rec in reconstructed_batch["text"]],
    )


def make_attack(num_samples: int = 2, generation_batch_size: int = 32) -> tuple[LLMFromSamplingReconstruction, FakeMIA]:
    """Build an extraction technique on a fake wrapper, with a fake MIA."""
    wrapper = FakeTextGenerationWrapper()
    mia = FakeMIA(wrapper)
    attack = LLMFromSamplingReconstruction(
        model_wrapper=wrapper,
        mia_evaluator=mia,
        num_samples=num_samples,
        generation_batch_size=generation_batch_size,
    )
    return attack, mia


def test_reconstruction_rejects_mia_with_different_wrapper():
    """Generation and scoring must use the same wrapper instance."""
    wrapper = FakeTextGenerationWrapper()
    mia = FakeMIA(FakeTextGenerationWrapper())

    with pytest.raises(ValueError, match="Model wrapper for candidates generation must match"):
        LLMFromSamplingReconstruction(model_wrapper=wrapper, mia_evaluator=mia)


@pytest.mark.parametrize("explicit_none", [False, True])
def test_reconstruction_defaults_to_perplexity(dataloader_builder, explicit_none):
    """The default evaluator scores generated text with the generation wrapper."""

    class LogProbsWrapper(FakeTextGenerationWrapper):
        def get_causal_logprobs(self, batch: TextBatch) -> list[np.ndarray]:
            return [np.array([-np.log(2.0)]) for _ in batch["text"]]

    wrapper = LogProbsWrapper()
    if explicit_none:
        attack = LLMFromSamplingReconstruction(wrapper, num_samples=2, mia_evaluator=None)
    else:
        attack = LLMFromSamplingReconstruction(wrapper, num_samples=2)

    candidates, scores = attack.reconstruct(dataloader_builder)

    assert len(candidates) == 2
    np.testing.assert_allclose(scores, [-2.0, -2.0])


@pytest.mark.parametrize("non_callable", [False, True])
def test_reconstruction_requires_compatible_evaluator_without_logprobs(non_callable):
    """A generation-only wrapper requires an explicitly supplied evaluator."""

    class NonCallableLogProbsWrapper(FakeTextGenerationWrapper):
        get_causal_logprobs = None

    wrapper = NonCallableLogProbsWrapper() if non_callable else FakeTextGenerationWrapper()

    with pytest.raises(ValueError, match="mia_evaluator compatible with the model wrapper must be provided"):
        LLMFromSamplingReconstruction(wrapper)


def make_prefix_dataset(texts: list[str], k: list[Any] | None = None) -> PanameDataset:
    """Build a prefix dataset, with a ``k`` column if ``k`` is given."""
    data: dict[str, list[Any]] = {"text": texts, "membership": [0] * len(texts)}
    if k is not None:
        data["k"] = k
    return PanameDataset(datasets.Dataset.from_dict(data))


def test_generate_candidate_conditional_k_defaults_to_prefix(dataloader_builder):
    """Without a k column in the prefixes, each candidate's k is the prefix it was generated from."""
    attack, _ = make_attack(num_samples=2)
    # 3 prefixes over batches of 2: k must follow the prefixes across batches
    prefix_dataset = make_prefix_dataset(["ab", "cd", "ef"])

    candidates = attack._generate_candidate(dataloader_builder=dataloader_builder, prefix_dataset=prefix_dataset)

    assert list(candidates.ds["text"]) == ["abX", "abX", "cdX", "cdX", "efX", "efX"]  # type: ignore[index]
    assert list(candidates.ds["k"]) == ["ab", "ab", "cd", "cd", "ef", "ef"]  # type: ignore[index]
    assert list(candidates.ds["membership"]) == [0] * 6  # type: ignore[index]


def test_generate_candidate_conditional_k_from_prefix_dataset(dataloader_builder):
    """A k column in the prefixes is propagated to the candidates generated from each prefix."""
    attack, _ = make_attack(num_samples=2)
    prefix_dataset = make_prefix_dataset(["ab", "cd", "ef"], k=["id_2", "id_0", "id_1"])

    candidates = attack._generate_candidate(dataloader_builder=dataloader_builder, prefix_dataset=prefix_dataset)

    assert list(candidates.ds["k"]) == ["id_2", "id_2", "id_0", "id_0", "id_1", "id_1"]  # type: ignore[index]


def test_generate_candidate_unconditional_has_no_k(dataloader_builder):
    """Unconditional candidates carry no k column, so that their evaluation is untargeted."""
    attack, _ = make_attack(num_samples=5, generation_batch_size=2)

    candidates = attack._generate_candidate(dataloader_builder=dataloader_builder)

    assert len(candidates) == 5
    assert "k" not in candidates.ds.column_names  # type: ignore[union-attr]


def test_reconstruct_conditional_end_to_end(dataloader_builder):
    """reconstruct() generates and scores candidates, which ReconstructionResult evaluates as targeted."""
    attack, mia = make_attack(num_samples=2)
    prefix_dataset = make_prefix_dataset(["ab", "cdef"], k=["id_a", "id_b"])

    candidates, scores = attack.reconstruct(dataloader_builder=dataloader_builder, prefix_dataset=prefix_dataset)

    assert len(candidates) == 4
    np.testing.assert_array_equal(scores, [3.0, 3.0, 5.0, 5.0])
    assert mia.scored == [candidates]

    targets = PanameDataset(
        datasets.Dataset.from_dict({"text": ["abX", "cdefX"], "k": ["id_a", "id_b"], "membership": [1, 1]})
    )
    result = ReconstructionResult(
        ground_truth_dataset=targets,
        reconstructed_dataset=candidates,
        dataloader_builder=dataloader_builder,
        distance_fn=exact_match_distance,
        threshold=0.5,
        scores=scores,
    )
    assert result.targeted
    assert result.success == [True] * 4


def test_reconstruct_conditional_compares_only_to_targets_with_same_k(dataloader_builder):
    """With the k column, a candidate does not match a target whose k differs from its own."""
    attack, _ = make_attack(num_samples=1)
    # Each prefix is (wrongly) attributed to the other target
    prefix_dataset = make_prefix_dataset(["ab", "cd"], k=["id_b", "id_a"])

    candidates, scores = attack.reconstruct(dataloader_builder=dataloader_builder, prefix_dataset=prefix_dataset)

    targets = PanameDataset(
        datasets.Dataset.from_dict({"text": ["abX", "cdX"], "k": ["id_a", "id_b"], "membership": [1, 1]})
    )
    result = ReconstructionResult(
        ground_truth_dataset=targets,
        reconstructed_dataset=candidates,
        dataloader_builder=dataloader_builder,
        distance_fn=exact_match_distance,
        threshold=0.5,
        scores=scores,
    )
    assert result.targeted
    assert result.success == [False, False]


def test_conditional_attack_report_is_targeted(dataloader_builder, tmp_path):
    """The report of a prefix-conditioned extraction technique is targeted and decomposed per k."""
    attack, _ = make_attack(num_samples=2)
    prefix_dataset = make_prefix_dataset(["ab", "cd"], k=["id_a", "id_b"])
    candidates, scores = attack.reconstruct(dataloader_builder=dataloader_builder, prefix_dataset=prefix_dataset)
    # "cdX" is a training sample, but not one consistent with the prefix "cd" (k = id_b): the candidates
    # generated from "cd" do not count as successes (Precision), although Count,
    # which considers the candidates of any k, includes this sample
    targets = PanameDataset(
        datasets.Dataset.from_dict(
            {"text": ["abX", "cdX", "zzz"], "k": ["id_a", "id_a", "id_b"], "membership": [1, 1, 1]}
        )
    )
    result = ReconstructionResult(
        ground_truth_dataset=targets,
        reconstructed_dataset=candidates,
        dataloader_builder=dataloader_builder,
        distance_fn=exact_match_distance,
        threshold=0.5,
        scores=scores,
    )

    md_path = generate_reconstruction_report({"llm": result}, output_dir=tmp_path)
    content = md_path.read_text(encoding="utf-8")

    assert result.success == [True, True, False, False]
    assert "| llm | 0.5 | True | 0.5 | 2 | 4 | 3 |" in content
    per_k = content.split("## Most vulnerable auxiliary knowledge")[1]
    assert "### llm" in per_k
    assert "| id_a | 1.0000 | 2 | 2 | 2 |" in per_k
    assert "| id_b | 0.0000 | 0 | 2 | 1 |" in per_k
    assert (tmp_path / "reconstruction_report_llm_per_k.png").is_file()


def test_reconstruct_unconditional_end_to_end(dataloader_builder):
    """Unconditional reconstruct() chunks the generation and scores every candidate."""
    attack, mia = make_attack(num_samples=5, generation_batch_size=2)

    candidates, scores = attack.reconstruct(dataloader_builder=dataloader_builder)

    assert len(candidates) == 5
    assert "k" not in candidates.ds.column_names  # type: ignore[union-attr]
    np.testing.assert_array_equal(scores, [1.0] * 5)
    assert mia.scored == [candidates]
    wrapper = attack._model_wrapper
    assert [call["num_samples"] for call in wrapper.calls] == [2, 2, 1]  # type: ignore[attr-defined]
    assert all(call["batch"] is None for call in wrapper.calls)  # type: ignore[attr-defined]
