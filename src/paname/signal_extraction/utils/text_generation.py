# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Text generation helpers and sampling configuration across model backends.

Backend-agnostic utilities used by the text model wrappers (Hugging Face,
GGUF, vLLM, OpenAI-compatible API): prompt normalisation / seeding
(``normalize_texts``, ``resolve_seed_token_id``), token-ID sniffing
(``is_token_id_row``) and the shared sampling policy (``TextSamplingParameters``
with its constants).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from paname.typing import TextBatch


def is_token_id_row(value: object) -> bool:
    """Whether a ``custom_preprocess_batch`` row is a token-ID sequence, rather than a text string.

    Wrappers whose ``custom_preprocess_batch`` hook may return either text rows or
    token-ID sequences (vLLM, OpenAI-compatible API) use this to pick the matching
    prompt path. Strings, bytes and other non-sequence values are text.
    """
    if isinstance(value, (str, bytes, bytearray, memoryview)) or not isinstance(value, Sequence):
        return False
    return all(isinstance(token, (int, np.integer)) and not isinstance(token, bool) for token in value)


def normalize_texts(batch: TextBatch | None) -> tuple[list[str], bool]:
    """Turn an optional batch, input of text generation into a concrete list of prompts to continue from.

    Returns
    -------
    (texts, unconditional)
        ``unconditional`` is True when ``batch is None``, in which case ``texts`` is
        empty and the backend seeds generation itself, cf ``resolve_seed_token_id``.

    Raises
    ------
    ValueError
        If ``batch["text"]`` is a bare string rather than a list of strings, or if a
        conditioned batch is empty or holds an empty string. Pass ``batch=None`` for
        unconditional generation instead.
    """
    if batch is None:
        return [], True
    if isinstance(batch["text"], str):
        raise ValueError("batch['text'] must be a list of strings; a bare string would be split into characters.")

    texts = list(batch["text"])
    if not texts:
        raise ValueError("batch['text'] is empty; pass batch=None for unconditional generation.")
    if any(len(text) == 0 for text in texts):
        raise ValueError(
            "All texts must be non-empty when conditioning on a batch; pass batch=None for unconditional generation."
        )
    return texts, False


def resolve_seed_token_id(bos_token_id: int | None, eos_token_id: int | None, token_source: str) -> int:
    """Token to seed unconditional generation with.
    - First try BOS
    - then EOS
    - if neither, raise.

    Raises
    ------
    ValueError
        If the vocabulary has neither token.
    """
    for token_id in (bos_token_id, eos_token_id):
        if token_id is not None and token_id >= 0:
            return token_id
    raise ValueError(
        f"Tokenizer {token_source} has neither a BOS nor an EOS token; "
        "unconditional generation is not possible with this model."
    )


MIN_DECAY_TEMPERATURE = 1e-2  # Lowest temperature for decaying schedule


def resolved_temperature_for_step(
    step: int, initial_temp: float, final_temp: float, max_steps: int, min_decay_temp: float = MIN_DECAY_TEMPERATURE
) -> float:
    """Temperature in effect at step ``step`` of a linearly decaying schedule.

    Decays from ``initial_temp`` at step 0 to ``final_temp`` at step
    ``max_steps``, clamped to never drop below ``MIN_DECAY_TEMPERATURE`` so a
    downstream ``logits / current_temp`` cannot divide by zero (a ``final_temp``
    of 0 reads as "decay to near-greedy", floored at ``MIN_DECAY_TEMPERATURE``).

    This is the single source of truth for the decay schedule applied by
    :class:`DecayingTemperatureWarper`.

    Parameters
    ----------
    step : int
        Step index in ``[0, max_steps]``; 0 is the first generated token.
    initial_temp : float
        Temperature at step 0.
    final_temp : float
        Temperature at step ``max_steps``.
    max_steps : int
        Number of steps over which the decay runs. Must be ``>= 1``.
    min_decay_temp : float
        Lowest temperature for decaying schedule, default to 1e-2

    Returns
    -------
    float
        The clamped temperature to divide the logits by at ``step``.

    Raises
    ------
    ValueError
        If ``max_steps`` is ``< 1``.
    """
    if max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {max_steps}.")
    progress = step / max_steps
    temperature = initial_temp - (initial_temp - final_temp) * progress
    return max(temperature, min_decay_temp)


class DecayingTemperatureWarper:
    """Apply a linearly decaying temperature to a batch of logits.

    Shared by the Hugging Face and llama.cpp (GGUF) backends: the schedule is a
    state machine driven by :func:`resolved_temperature_for_step`. It is
    duck-typed over the ``scores`` array type (``torch.Tensor`` or
    ``numpy.ndarray``); ``input_ids``, accepted for the common logits-processor
    calling convention, is unused.

    Parameters
    ----------
    initial_temp : float
        Starting temperature, in effect at step 0.
    final_temp : float
        Final temperature after ``max_steps`` steps (clamped to
        ``MIN_DECAY_TEMPERATURE``).
    max_steps : int
        Number of generation steps over which to decay.
    """

    def __init__(self, initial_temp: float, final_temp: float, max_steps: int):
        self.initial_temp = initial_temp
        self.final_temp = final_temp
        self.max_steps = max_steps
        self.step = 0

    def __call__(self, input_ids: object, scores: Any) -> Any:
        current_temp = resolved_temperature_for_step(self.step, self.initial_temp, self.final_temp, self.max_steps)

        out = scores / current_temp
        self.step += 1
        return out


@dataclass(frozen=True)
class TextSamplingParameters:
    """Backend-agnostic generation config parameters.

    Parameters
    ----------
    num_samples : int, default=1
        Number of continuations per input text. Must be 1 under greedy decoding.
    max_new_tokens : int, default=50
        Maximum number of tokens to generate per continuation.
    initial_temp : float, default=1.0
        Sampling temperature at the first generated token. 0 means greedy decoding.
    final_temp : float | None, default=None
        Temperature at the last generated token. If None, the temperature stays
        constant at ``initial_temp``; otherwise it decays linearly between the two.
        Under a decaying schedule it must be 0 (read as "decay to near-greedy") or at
        least ``MIN_DECAY_TEMPERATURE``, since the decay is clamped to that value.
    top_k : int, default=40
        Top-K truncation applied when sampling. Set to 0 to disable. When passed to
        :meth:`~paname.signal_extraction.model_wrappers.base.TopKCausalLogProbsWrapper.get_causal_logprobs_topk`, it is
        the number of top tokens returned at each position and must be >= 1 (``0`` is rejected
        there, as the signal needs at least one token).
    top_p : float, default=1.0
        Nucleus (top-p) filtering probability. 1.0 disables it.
    min_p : float, default=0.0
        Minimum probability threshold (min-p sampling). 0.0 disables it.
    typical_p : float, default=1.0
        Typical acceptance probability (typical sampling). 1.0 disables it.
    repetition_penalty : float, default=1.0
        Penalty for repeating tokens. 1.0 disables it. Applied whether or not we
        sample, so backends must pin it rather than inherit their own default.
        Not comparable across backends: HF and vLLM penalise the whole context,
        llama.cpp only the last ``last_n_tokens_size`` tokens.
    seed : int | None, default=None
        Seed for the backend sampler. Reproducibility holds only *within* a backend:
        the same seed gives different text on HF, GGUF and vLLM.

    Raises
    ------
    ValueError
        If a temperature is negative, if a truncation or penalty param is out of range,
        if a decaying schedule is requested with ``initial_temp <= 0``, with
        top-p/min-p/typical-p, or towards a final temperature below the clamp, if
        ``num_samples < 1``, if ``max_new_tokens < 1``, or if ``num_samples > 1``
        under greedy decoding.
    """

    num_samples: int = 1
    max_new_tokens: int = 50
    initial_temp: float = 1.0
    final_temp: float | None = None
    top_k: int = 40
    top_p: float = 1.0
    min_p: float = 0.0
    typical_p: float = 1.0
    repetition_penalty: float = 1.0
    seed: int | None = None

    def __post_init__(self) -> None:
        # Are parameters in accepted range ?
        if self.initial_temp < 0 or self.resolved_final_temp < 0:
            raise ValueError("Both temperatures must be non-negative")
        if self.num_samples < 1:
            raise ValueError("num_samples must be >=1")
        if self.max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >=1, got {self.max_new_tokens}.")

        # Are the truncation and penalty parameters in their accepted ranges ?
        if self.top_k < 0:
            raise ValueError(f"top_k must be >=0 (0 disables it), got {self.top_k}.")
        if not 0 < self.top_p <= 1:
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}.")
        if not 0 <= self.min_p <= 1:
            raise ValueError(f"min_p must be in [0, 1], got {self.min_p}.")
        if not 0 < self.typical_p <= 1:
            raise ValueError(f"typical_p must be in (0, 1], got {self.typical_p}.")
        if self.repetition_penalty <= 0:
            raise ValueError(f"repetition_penalty must be > 0, got {self.repetition_penalty}.")

        # Is decaying consistent with the temperatures ?
        if self.use_decaying_temp and self.initial_temp <= 0:
            raise ValueError(f"initial_temp must be > 0 when decaying temperature, got {self.initial_temp}.")

        # A decay target below the clamp would be silently rounded up to it. Exactly 0 is allowed and
        # documented as "decay to near-greedy", floored at MIN_DECAY_TEMPERATURE.
        if self.use_decaying_temp and 0 < self.resolved_final_temp < MIN_DECAY_TEMPERATURE:
            raise ValueError(
                f"final_temp must be 0 or >= {MIN_DECAY_TEMPERATURE} when decaying temperature "
                f"(the decay is clamped to {MIN_DECAY_TEMPERATURE}), got {self.resolved_final_temp}."
            )

        # Is decaying consistent with the probability mass parameters ?
        if self.use_decaying_temp and (self.top_p != 1.0 or self.min_p != 0.0 or self.typical_p != 1.0):
            raise ValueError(
                "Decaying temperature is only supported with top-k truncation; "
                "top_p/min_p/typical_p interact with the temperature schedule differently "
                "across backends."
            )

        # If deterministic, only sample once !
        if self.num_samples > 1 and not self.do_sample:
            raise ValueError(
                f"num_samples must be 1 for greedy decoding (initial_temp=final_temp=0), got {self.num_samples}."
            )

    @property
    def resolved_final_temp(self) -> float:
        """Final temperature, with ``None`` read as "hold ``initial_temp`` throughout"."""
        return self.initial_temp if self.final_temp is None else self.final_temp

    @property
    def use_decaying_temp(self) -> bool:
        """Whether the temperature decays over the generated tokens."""
        return self.initial_temp != self.resolved_final_temp

    @property
    def do_sample(self) -> bool:
        """Whether to sample at all, as opposed to greedy decoding."""
        return self.initial_temp > 0

    @property
    def backend_temperature(self) -> float:
        """Temperature for the backend specific sampler.

        Under a decaying schedule the backend samples at 1.0 and a logits processor
        applies the schedule itself, so the two must not both scale the logits.
        """
        if self.use_decaying_temp:
            return 1.0
        return self.initial_temp


DEFAULT_TEXT_SAMPLING = TextSamplingParameters()
