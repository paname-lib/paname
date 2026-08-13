# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

from dataclasses import dataclass

from paname.typing import TextBatch


@dataclass(frozen=True)
class TextSamplingParameters:
    num_samples: int
    max_new_tokens: int
    initial_temp: float
    final_temp: float
    top_k: int
    use_decaying_temp: bool
    do_sample: bool

    # Silently inherit from same values #TODO is this the right design ?
    top_p: float = 1.0
    min_p: float = 0.0
    typical_p: float = 1.0
    repetition_penalty: float = 1.0  # NOTE: probably same parameter name but inconsistent behaviour acriss backends

    # seed
    seed: int | None = None

    @property
    def backend_temperature(self) -> float:
        """Temperature for the backend specific sampler."""
        if self.use_decaying_temp:
            return 1.0
        return self.initial_temp


def resolve_text_sampling_parameters(
    *,
    num_samples: int = 1,
    max_new_tokens: int = 50,
    initial_temp: float = 1.0,
    final_temp: float | None = None,
    top_k: int = 40,
    top_p: float = 1.0,
    min_p: float = 0.0,
    typical_p: float = 1.0,
    repetition_penalty: float = 1.0,
) -> TextSamplingParameters:
    """Validate and normalise generation parameters across backends.

    Parameters
    ----------
    num_samples : int
        Number of continuations per input text.
    max_new_tokens : int
        Maximum number of tokens to generate per continuation.
    initial_temp : float
        Sampling temperature at start.
    final_temp : float | None
        Final sampling temperature. If None, temperature stays constant at ``initial_temp``.
    top_k : int
        Top-K truncation applied when sampling. Set to 0 to disable.
    top_p : float
        Nucleus (top-p) filtering probability.
    min_p : float
        Minimum probability threshold (min-p sampling).
    typical_p : float
        Typical acceptance probability (typical sampling).
    repetition_penalty : float
        Penalty for repeating tokens.

    Raises
    ------
    ValueError
        If a temperature is negative, if a decaying schedule is requested with
        ``initial_temp <= 0``, if ``num_samples < 1``, if ``max_new_tokens < 1``,
        or if ``num_samples > 1`` under greedy decoding.
    """

    # Are parameters in accepted range ?
    if final_temp is None:
        final_temp = initial_temp
    if initial_temp < 0 or final_temp < 0:
        raise ValueError("Both temperatures must be non-negative")
    if num_samples < 1:
        raise ValueError("num_samples must be >=1")
    if max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be >=1, got {max_new_tokens}.")

    # TODO all asserts for inputs top_p, min_p,typical_p, repetition_penalty ...

    # Is decaying consistent with the temperatures ?
    use_decaying_temp = initial_temp != final_temp
    if use_decaying_temp and initial_temp <= 0:
        raise ValueError(f"initial_temp must be > 0 when decaying temperature, got {initial_temp}.")

    # Is decaying consistent with the probability mass parameters ?
    if use_decaying_temp and (top_p != 1.0 or min_p != 0.0 or typical_p != 1.0):
        raise ValueError(
            "Decaying temperature is only supported with top-k truncation; "
            "top_p/min_p/typical_p interact with the temperature schedule differently "
            "across backends."
        )

    # If deterministic, only sample once !
    do_sample = initial_temp > 0
    if num_samples > 1 and not do_sample:
        raise ValueError(
            f"num_samples must be 1 for greedy decoding " f"(initial_temp=final_temp=0), got {num_samples}."
        )

    return TextSamplingParameters(
        num_samples=num_samples,
        max_new_tokens=max_new_tokens,
        initial_temp=initial_temp,
        final_temp=final_temp,
        top_k=top_k,
        use_decaying_temp=use_decaying_temp,
        do_sample=do_sample,
        top_p=top_p,
        min_p=min_p,
        typical_p=typical_p,
        repetition_penalty=repetition_penalty,
    )


def normalize_texts(batch: TextBatch | None) -> tuple[list[str], bool]:
    """Turn an optional batch, input of text generation into a concrete list of prompts to continue from.

    Returns
    -------
    (texts, unconditional)
        ``unconditional`` is True when ``batch is None``, in which case
        ``texts`` is a single empty string and the backend is responsible for
        supplying a BOS-like seed token if its tokenizer produces no tokens.

    Raises
    ------
    ValueError
        If a conditioned batch is empty or contains an empty string. In this case rather switch to unconditionned.
    """
    if batch is None:
        return [""], True

    texts = list(batch["text"])
    if not texts:
        raise ValueError("batch['text'] is empty; pass batch=None for unconditional generation.")
    if any(len(text) == 0 for text in texts):
        raise ValueError(
            "All texts must be non-empty when conditioning on a batch; " "pass batch=None for unconditional generation."
        )
    return texts, False
