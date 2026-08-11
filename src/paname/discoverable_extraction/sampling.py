# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Sampling distributions used by discoverable extraction evaluations."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, cast

import torch
from transformers import LogitsProcessorList, TemperatureLogitsWarper


class SamplingMethod(str, Enum):
    """Supported decoding and sampling methods."""

    GREEDY = "greedy"
    BEAM_SEARCH = "beam_search"
    TOP_K = "top_k"
    TOP_P = "top_p"


@dataclass(frozen=True)
class SamplingConfig:
    """Configuration of the generation distribution.

    Beam search always returns one sequence so that one attempt corresponds to
    one generated suffix. ``num_beams`` only controls the search width.
    """

    method: SamplingMethod | str = SamplingMethod.GREEDY
    temperature: float = 1.0
    top_k: int | None = None
    top_p: float | None = None
    num_beams: int = 4

    def __post_init__(self) -> None:
        """Normalize and validate the sampling configuration.

        Raises
        ------
        ValueError
            If the sampling method is unknown or one of its parameters is
            outside the supported range.
        """

        try:
            method = SamplingMethod(self.method)
        except ValueError as exc:
            supported = ", ".join(item.value for item in SamplingMethod)
            raise ValueError(f"Unknown sampling method {self.method!r}. Expected one of: {supported}.") from exc
        object.__setattr__(self, "method", method)

        if self.temperature <= 0:
            raise ValueError("temperature must be strictly positive.")
        if method is SamplingMethod.TOP_K and (self.top_k is None or self.top_k <= 0):
            raise ValueError("top_k must be a strictly positive integer for top-k sampling.")
        if method is SamplingMethod.TOP_P and (self.top_p is None or not 0 < self.top_p <= 1):
            raise ValueError("top_p must be in (0, 1] for top-p sampling.")
        if self.num_beams <= 0:
            raise ValueError("num_beams must be a strictly positive integer.")


def _beam_search_log_probability(
    model: torch.nn.Module,
    prefix_ids: Sequence[int],
    suffix_ids: Sequence[int],
    config: SamplingConfig,
    device: torch.device | str,
    pad_token_id: int | None,
) -> float:
    """Return the log-probability assigned to the suffix by beam search.

    Beam search is deterministic here because one generation attempt returns
    only its best sequence. The returned log-probability is therefore ``0`` if
    that sequence matches the expected suffix and ``-inf`` otherwise.

    Parameters
    ----------
    model : torch.nn.Module
        Causal language model exposing a Hugging Face-compatible ``generate``
        method.
    prefix_ids : Sequence[int]
        Token IDs used as the generation prompt.
    suffix_ids : Sequence[int]
        Token IDs expected after the prompt.
    config : SamplingConfig
        Beam-search configuration.
    device : torch.device or str
        Device on which to create the input tensors.
    pad_token_id : int or None
        Optional padding token ID forwarded to ``generate``.

    Returns
    -------
    float
        ``0.0`` for an exact match, otherwise ``-math.inf``.
    """

    input_ids = torch.tensor([prefix_ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    logits_processor = LogitsProcessorList()
    if config.temperature != 1:
        logits_processor.append(TemperatureLogitsWarper(config.temperature))

    generate_kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "do_sample": False,
        "num_beams": config.num_beams,
        "num_return_sequences": 1,
        "max_new_tokens": len(suffix_ids),
        "logits_processor": logits_processor,
    }
    if pad_token_id is not None:
        generate_kwargs["pad_token_id"] = pad_token_id

    with torch.inference_mode():
        generated_sequences = cast(Any, model).generate(**generate_kwargs)
    generated_suffix_ids = generated_sequences[0, len(prefix_ids) :]
    expected_suffix_ids = torch.tensor(suffix_ids, dtype=torch.long, device=generated_suffix_ids.device)
    extracted = torch.equal(generated_suffix_ids, expected_suffix_ids)
    return 0.0 if extracted else -math.inf


def sampling_log_probs(logits: torch.Tensor, config: SamplingConfig) -> torch.Tensor:
    """Transform logits into log-probabilities under a sampling policy.

    Temperature is applied before top-k or nucleus filtering. Greedy decoding
    is represented as a degenerate categorical distribution. Beam search is a
    sequence-level algorithm and is consequently handled by the evaluation layer.

    Parameters
    ----------
    logits : torch.Tensor
        Unnormalized token scores whose last dimension is the vocabulary.
    config : SamplingConfig
        Sampling transformation to apply.

    Returns
    -------
    torch.Tensor
        Log-probabilities with the same shape, dtype, and device as ``logits``.

    Raises
    ------
    ValueError
        If ``logits`` has no dimension, or if the configured method has no
        token-level distribution.
    """

    if logits.ndim < 1:
        raise ValueError("logits must have at least one dimension.")
    if config.method is SamplingMethod.BEAM_SEARCH:
        raise ValueError("Beam search is sequence-level decoding and has no token-level sampling distribution.")

    scaled_logits = logits / config.temperature
    if config.method is SamplingMethod.GREEDY:
        selected_token_indices = scaled_logits.argmax(dim=-1, keepdim=True)
        all_tokens_log_probs = torch.full_like(scaled_logits, -torch.inf)
        greedy_log_probs = all_tokens_log_probs.scatter(-1, selected_token_indices, 0.0)
        return greedy_log_probs
    elif config.method is SamplingMethod.TOP_K:
        top_k = min(config.top_k or 1, scaled_logits.shape[-1])
        top_k_threshold = torch.topk(scaled_logits, top_k, dim=-1).values[..., -1, None]
        scaled_logits.masked_fill_(scaled_logits < top_k_threshold, -torch.inf)
        return torch.log_softmax(scaled_logits, dim=-1)
    elif config.method is SamplingMethod.TOP_P:
        sorted_logits, sorted_indices = torch.sort(scaled_logits, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        # Keep the first token crossing top_p, as well as all preceding tokens.
        sorted_tokens_to_remove = (cumulative_probs - sorted_probs) >= (config.top_p or 1.0)
        tokens_to_remove = torch.zeros_like(sorted_tokens_to_remove).scatter(
            -1,
            sorted_indices,
            sorted_tokens_to_remove,
        )
        scaled_logits.masked_fill_(tokens_to_remove, -torch.inf)
        return torch.log_softmax(scaled_logits, dim=-1)

    raise ValueError(f"Unsupported sampling method: {config.method!r}.")


def suffix_log_probability(
    suffix_logits: torch.Tensor,
    suffix_token_ids: torch.Tensor,
    config: SamplingConfig,
) -> float:
    """Return the log-probability of a suffix from its aligned logits.

    ``suffix_logits[i]`` must be the next-token logits for ``suffix_token_ids[i]``.

    Parameters
    ----------
    suffix_logits : torch.Tensor
        Tensor of shape ``(suffix_length, vocabulary_size)`` containing the
        next-token logits at each suffix position.
    suffix_token_ids : torch.Tensor
        Expected token ID at each suffix position.
    config : SamplingConfig
        Sampling transformation applied before selecting token probabilities.

    Returns
    -------
    float
        Sum of the expected tokens' log-probabilities.

    Raises
    ------
    ValueError
        If tensor shapes are inconsistent or a token ID is outside the
        vocabulary.
    """

    if suffix_logits.ndim != 2:
        raise ValueError("suffix_logits must have shape (suffix_length, vocabulary_size).")
    if suffix_token_ids.ndim != 1 or suffix_token_ids.shape[0] != suffix_logits.shape[0]:
        raise ValueError("suffix_token_ids must have shape (suffix_length,).")
    if suffix_token_ids.numel() == 0:
        return 0.0
    if torch.any(suffix_token_ids < 0) or torch.any(suffix_token_ids >= suffix_logits.shape[-1]):
        raise ValueError("suffix_token_ids contains an id outside the logits vocabulary.")

    sampled_log_probs = sampling_log_probs(suffix_logits, config)
    suffix_token_log_probs = sampled_log_probs.gather(
        -1,
        suffix_token_ids.to(suffix_logits.device).unsqueeze(-1),
    ).squeeze(-1)
    return float(suffix_token_log_probs.double().sum().item())
