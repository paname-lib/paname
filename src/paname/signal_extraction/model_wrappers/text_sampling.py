# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Backend-agnostic text sampling configuration and temperature limits."""

from dataclasses import dataclass


#: Lowest temperature for decaying schedule
MIN_DECAY_TEMPERATURE = 1e-2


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
