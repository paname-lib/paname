# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""LLM training data extraction from sampling (generate-and-rank).

This module provides :class:`LLMFromSamplingReconstruction`, which extracts
memorized training data from a large language model by generating candidate
sequences (unconditionally or conditioned on prefixes) and ranking them with a
membership inference metric such as perplexity.
"""

from dataclasses import replace
from typing import cast

import datasets
from tqdm import tqdm

from paname.extraction_techniques.mia.base import AbstractMIA
from paname.extraction_techniques.mia.perplexity import PerplexityMIA
from paname.extraction_techniques.reconstruction.base import AbstractReconstruction
from paname.io.dataset import DataloaderBuilder, PanameDataset
from paname.signal_extraction.model_wrappers.base import ActualCausalLogProbsWrapper, TextGenerationWrapper
from paname.signal_extraction.model_wrappers.text_sampling import TextSamplingParameters
from paname.typing import BatchT, ReconstructionScore, TextBatch


class LLMFromSamplingReconstruction(AbstractReconstruction[TextGenerationWrapper, BatchT]):
    r"""
    Large Language Model (LLM) Training Data Extraction.

    This extraction technique implements the "Generate-and-Rank" strategy for extracting verbatim
    training data from generative models. It is based on the principle that
    sequences the model has memorized will exhibit higher likelihoods (or lower
    perplexity) than sequences it has not seen.

    **Overview**

    The extraction process consists of two distinct phases:

    1. **Candidate Generation**: The target model generates a large volume of
       candidate text sequences. This can be done **unconditionally** (starting
       from a Bos token) or **conditionally** (completing prefixes provided in
       a dataset).
    2. **MIA Filtering**: Each candidate is scored using a Membership Inference
       Attack (MIA) metric (e.g., :class:`~paname.extraction_techniques.mia.perplexity.PerplexityMIA`).
       The sequences with the highest scores are flagged as potentially
       reconstructed training samples.

    .. note::
        **Reference:**
        Carlini, N., Tramer, F., Wallace, E., Jagielski, M., Herbert-Voss, A.,
        Lee, K., Roberts, A., Brown, T. B., Song, D., Erlingsson, U.,
        Oprea, A., & Raffel, C. (2021).
        *Extracting Training Data from Large Language Models*.
        `USENIX Security <https://arxiv.org/abs/2012.07805>`_

    **Mathematical Principle**

    Let :math:`G` be the language model. We generate a set of candidates
    :math:`\mathcal{C} = \{x_1, x_2, \dots, x_N\}` where :math:`x_i \sim G`.
    We then compute a membership score :math:`S(x)` for each candidate. The
    technique output is the set of top-ranked sequences:

    .. math::
       \text{Extracted Data} = \text{Top-K}_{x \in \mathcal{C}} \left( S(x) \right)

    **Threat Model**

    +-----------------------+-------------------------------------------------------+
    | Attribute             | Description                                           |
    +=======================+=======================================================+
    | **Knowledge**         | Black-box (Text generation + Token probabilities)     |
    +-----------------------+-------------------------------------------------------+
    | **Signal**            | Verbatim memorized text                               |
    +-----------------------+-------------------------------------------------------+
    | **Computation**       | High (Large-scale sampling and scoring)               |
    +-----------------------+-------------------------------------------------------+
    | **Data Requirements** | None (Unconditional) or Public Prefixes (Conditional) |
    +-----------------------+-------------------------------------------------------+

    Parameters
    ----------
    model_wrapper : TextGenerationWrapper
        The target LLM wrapper capable of text generation.
    mia_evaluator : AbstractMIA or None, default=None
        The MIA strategy used to rank candidates. If None, PerplexityMIA is used and the
        wrapper must expose ``get_causal_logprobs``.
    num_samples : int, default=100
        Number of sequences to generate. If a prefix dataset is provided,
        this many continuations are generated *per prefix*.
    max_new_tokens : int, default=50
        The maximum length of the generated sequences (excluding prompt).
    initial_temp : float, default=2.0
        The starting temperature for sampling. High temperatures promote diversity.
    final_temp : float, default=1.0
        The ending temperature for sampling.
    top_k : int, default=40
        The number of highest probability vocabulary tokens to keep for
        top-k-filtering.
    generation_batch_size : int, default=32
        Batch size for generation to manage GPU memory.
    seed : int or None, default=None
        Base seed for text sampling. Each generation batch uses a distinct seed.
        Reproducibility requires the same backend and batching configuration.

    See Also
    --------
    :class:`paname.extraction_techniques.mia.perplexity.PerplexityMIA` :
        A common ranking metric for this technique.
    :class:`paname.extraction_techniques.mia.min_k_prob_mia.MinKProbMIA` :
        A more robust metric for ranking long sequences.
    """

    _model_wrapper: TextGenerationWrapper

    def __init__(
        self,
        model_wrapper: TextGenerationWrapper,
        mia_evaluator: AbstractMIA | None = None,
        num_samples: int = 100,
        max_new_tokens: int = 50,
        initial_temp: float = 2.0,
        final_temp: float = 1.0,
        top_k: int = 40,
        generation_batch_size: int = 32,
        seed: int | None = None,
        models_must_match: bool = True,
    ):
        """
        Parameters
        ----------
        model_wrapper : TextGenerationWrapper
            The target model or model wrapper to generate candidate samples from.
        mia_evaluator : AbstractMIA or None, default=None
            The MIA strategy used to score the generated candidates. If None, PerplexityMIA
            is used and the wrapper must expose ``get_causal_logprobs``.
        num_samples : int, default=100
            If prefix_dataset is provided, the number of continuations to generate *per prefix*.
            If None, the total number of unconditional sequences to generate.
        max_new_tokens : int, default=50
            The maximum length of the generated sequences (excluding any prompt).
        initial_temp : float, default=2.0
            The initial sampling temperature.
        final_temp : float, default=1.0
            The final sampling temperature. (Set equal to initial_temp for constant temp).
        top_k : int, default=40
            Top-K sampling constraint.
        generation_batch_size : int, default=32
            Used for chunking unconditional generation to prevent Out-Of-Memory (OOM) errors.
        seed : int or None, default=None
            Base seed forwarded to the backend sampler, offset for each batch.
        mia_evaluator_must_match: bool, default=True
            Whether model wrapper used for candidates generation must match the model wrapper used for MIA evaluation.
        """

        if mia_evaluator:
            if models_must_match and (model_wrapper != mia_evaluator._model_wrapper):
                raise ValueError("Model wrapper for candidates generation must match the one for MIA evaluation")
        else:
            mia_evaluator = PerplexityMIA(cast(ActualCausalLogProbsWrapper[TextBatch], model_wrapper))

        super().__init__(model_wrapper)

        self.mia_evaluator = mia_evaluator
        self.num_samples = num_samples
        self.max_new_tokens = max_new_tokens
        self.initial_temp = initial_temp
        self.final_temp = final_temp
        self.top_k = top_k
        self.generation_batch_size = generation_batch_size
        self.seed = seed

        self.sampling_parameters = TextSamplingParameters(
            num_samples=num_samples,
            max_new_tokens=max_new_tokens,
            initial_temp=initial_temp,
            final_temp=final_temp,
            top_k=top_k,
            seed=seed,
        )

        # Checked at init time
        self._model_wrapper.check_sampling_parameters(self.sampling_parameters)

    def _generate_candidate(  # type: ignore
        self,
        dataloader_builder: DataloaderBuilder,
        prefix_dataset: PanameDataset | None = None,
    ) -> PanameDataset:
        """
        Generate candidate reconstructed samples using the language model.

        Parameters
        ----------
        dataloader_builder : DataloaderBuilder
            The builder used to batch the PanameDataset for generation.
        prefix_dataset : PanameDataset | None, default=None
            A dataset containing text prefixes to condition the generation on.
            If None, candidates are generated unconditionally from the BOS token.
            If it has a ``k`` column, its values are the auxiliary knowledge of the candidates generated
            from each prefix; otherwise the prefix text itself is used.

        Returns
        -------
        candidates : PanameDataset
            The generated candidate samples. For conditional generation, a ``k`` column holds the auxiliary
            knowledge of the prefix each candidate was generated from, so that the evaluation is targeted.
            Unconditional candidates have no ``k`` column (untargeted evaluation).
        """
        final_texts = []
        candidate_k: list | None = None
        seed_offset = 0

        if prefix_dataset is not None:
            # Conditional generation from prefixes. The dataloader preserves the sample order,
            # so the i-th prefix seen in the batches is the i-th sample of the prefix dataset.
            prefix_ds = cast(datasets.Dataset, prefix_dataset.ds)
            prefix_k = list(prefix_ds["k" if "k" in prefix_ds.column_names else "text"])
            candidate_k = []
            prefix_index = 0
            dataloader = dataloader_builder(prefix_dataset)

            with self._model_wrapper.eval() as model:
                for batch in dataloader:
                    # Ask the wrapper to generate text continuations for this batch
                    generated_continuations, _ = model.generate_text(
                        batch=batch,
                        sampling_parameters=replace(
                            self.sampling_parameters,
                            seed=None if self.seed is None else self.seed + seed_offset,
                        ),
                    )

                    prefixes = list(batch["text"])

                    # One batch per prefix, each holding num_samples continuations for that prefix
                    for prefix, generated_batch in zip(prefixes, generated_continuations, strict=True):
                        for continuation in generated_batch["text"]:
                            final_texts.append(prefix + continuation)
                            candidate_k.append(prefix_k[prefix_index])
                        prefix_index += 1
                    seed_offset += len(prefixes) * self.num_samples
        else:
            # Unconditional generation from BOS token
            # We chunk the generation to avoid OOM if asked to generate 100k samples at once
            num_batches = (self.num_samples + self.generation_batch_size - 1) // self.generation_batch_size

            with (
                tqdm(total=self.num_samples, desc="Generating candidates") as progress,
                self._model_wrapper.eval() as model,
            ):
                for i in range(num_batches):
                    current_batch_size = min(
                        self.generation_batch_size, self.num_samples - i * self.generation_batch_size
                    )
                    generated_continuations, _ = model.generate_text(
                        batch=None,
                        sampling_parameters=replace(
                            self.sampling_parameters,
                            num_samples=current_batch_size,
                            seed=None if self.seed is None else self.seed + seed_offset,
                        ),
                    )

                    # Unconditional generation seeds a single BOS prompt, so there is
                    # one batch holding all the generated samples
                    for generated_batch in generated_continuations:
                        final_texts.extend(generated_batch["text"])
                    seed_offset += current_batch_size

                    progress.update(current_batch_size)

        # Pack the strings into a Hugging Face Dataset dict
        dataset_dict = {
            "text": final_texts,
            "membership": [False] * len(final_texts),  # Membership set to False by convention
        }
        if candidate_k is not None:
            dataset_dict["k"] = candidate_k

        hf_dataset = datasets.Dataset.from_dict(dataset_dict)
        return PanameDataset(hf_dataset)

    def reconstruct(  # type: ignore[override]
        self,
        dataloader_builder: DataloaderBuilder,
        prefix_dataset: PanameDataset | None = None,
    ) -> tuple[PanameDataset, ReconstructionScore]:
        """Generate candidate samples and score them.

        Parameters
        ----------
        dataloader_builder : DataloaderBuilder
            The builder used to batch the datasets, both for generation and for scoring.
        prefix_dataset : PanameDataset | None, default=None
            A dataset containing text prefixes to condition the generation on (see ``_generate_candidate``).
            If None, candidates are generated unconditionally.

        Returns
        -------
        dataset : PanameDataset
            The candidate samples, with a ``k`` column for conditional generation.
        scores : ReconstructionScore
            The MIA scores associated with each candidate.
        """
        candidates = self._generate_candidate(dataloader_builder=dataloader_builder, prefix_dataset=prefix_dataset)
        scores = self._score_candidates(candidates, dataloader_builder)
        return candidates, scores

    def _score_candidates(  # type: ignore
        self,
        dataset: PanameDataset,
        dataloader_builder: DataloaderBuilder,
    ) -> ReconstructionScore:
        """
        Score the reconstructed samples using the injected MIA strategy.

        Parameters
        ----------
        dataset : PanameDataset
            The candidate samples generated by `_generate_candidate`.
        dataloader_builder : DataloaderBuilder
            The builder used to batch the PanameDataset for scoring.

        Returns
        -------
        scores : np.ndarray
            The MIA scores associated with each candidate sequence.
        """

        all_scores = self.mia_evaluator.compute_mia_score(dataset, dataloader_builder)  # type: ignore
        return all_scores
