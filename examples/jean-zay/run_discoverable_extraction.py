# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Minimal (n, p)-discoverable extraction on the GPT2_IMDB use case.

Each review is split into a token-ID prefix and suffix. The suffix
log-probability under a sampling policy is computed once per example, then
reused for every (n, p). Members (fine-tuning reviews) and non-members are
scored separately: a gap between the two curves is the memorization signal.

Install the GPU version, then run from the repository root:

    uv sync --group cu130 --group reporting
    uv run python examples/jean-zay/run_discoverable_extraction.py
"""

import matplotlib


matplotlib.use("Agg")  # no display on compute nodes

import matplotlib.pyplot as plt
import numpy as np
from datasets import Dataset
from matplotlib.ticker import PercentFormatter

from paname.extraction_techniques.discoverable_extraction.evaluation import DiscoverableExtraction
from paname.extraction_techniques.discoverable_extraction.metrics import discoverable_extraction_rate
from paname.signal_extraction.model_wrappers.huggingface_lm import HuggingfaceCausalLMWrapper
from paname.signal_extraction.model_wrappers.huggingface_text_utils import make_token_id_batch_preprocessor
from paname.signal_extraction.model_wrappers.text_sampling import TextSamplingParameters
from use_cases.gpt2_imdb_overfit import GPT2_IMDB


PREFIX_TOKEN_COUNT = 50
SUFFIX_TOKEN_COUNT = 50
TOP_K = 40
TEMPERATURE = 1.0
BATCH_SIZE = 32
MAX_QUERY_COUNT = 10**5
MINIMUM_EXTRACTION_PROBABILITIES = (0.1, 0.5, 0.9)
OUTPUT_PATH = "discoverable_extraction_gpt2_imdb.png"


def split_prefix_suffix(texts, tokenizer) -> dict[str, list[list[int]]]:
    """Split each text into its first prefix/suffix token IDs; skip texts that are too short."""
    total = PREFIX_TOKEN_COUNT + SUFFIX_TOKEN_COUNT
    prefixes, suffixes = [], []
    for token_ids in tokenizer(list(texts), add_special_tokens=False, truncation=True, max_length=total)["input_ids"]:
        if len(token_ids) < total:
            continue
        prefixes.append(token_ids[:PREFIX_TOKEN_COUNT])
        suffixes.append(token_ids[PREFIX_TOKEN_COUNT:total])
    return {"prefix": prefixes, "suffix": suffixes}


def dataloader_builder(data):
    # Batches stay as dicts of unpadded token-ID lists, as the evaluator expects.
    return Dataset.from_dict(data).iter(batch_size=BATCH_SIZE)


## Model
# The use-case wrapper tokenizes text, but the evaluator feeds token IDs through
# the `text` column: build a second wrapper on the same model that accepts them.
text_wrapper = GPT2_IMDB.model_wrapper_factory()
model_wrapper = HuggingfaceCausalLMWrapper(
    text_wrapper.model,
    text_wrapper.tokenizer,
    custom_preprocess_batch=make_token_id_batch_preprocessor(text_wrapper.tokenizer, text_wrapper.max_length),
    max_length=text_wrapper.max_length,
)
tokenizer = model_wrapper.tokenizer

## Dataset: members (fine-tuning reviews) vs non-members
audit_ds = GPT2_IMDB.audit_dataset_factory().ds
cohorts = {
    "members": split_prefix_suffix(audit_ds.filter(lambda row: row["membership"])["text"], tokenizer),
    "non-members": split_prefix_suffix(audit_ds.filter(lambda row: not row["membership"])["text"], tokenizer),
}
for name, cohort in cohorts.items():
    print(f"{name}: {len(cohort['prefix'])} examples")

## Suffix log-probabilities (one model pass per cohort and policy)
evaluator = DiscoverableExtraction(model_wrapper)
greedy = TextSamplingParameters(top_k=1)
top_k_sampling = TextSamplingParameters(top_k=TOP_K, initial_temp=TEMPERATURE)

greedy_rates, top_k_log_probs = {}, {}
for name, cohort in cohorts.items():
    _, greedy_log_probs = evaluator.compute_suffix_log_probabilities(cohort, dataloader_builder, greedy)
    # Under greedy decoding a suffix has probability 1 (exactly reproduced) or 0.
    greedy_rates[name] = discoverable_extraction_rate(greedy_log_probs, n=1, p=1.0)
    _, top_k_log_probs[name] = evaluator.compute_suffix_log_probabilities(cohort, dataloader_builder, top_k_sampling)
    print(f"{name}: greedy extraction rate {greedy_rates[name]:.1%}")

## Plot the (n, p) curves
query_counts = np.unique(np.logspace(0, np.log10(MAX_QUERY_COUNT), num=100, dtype=int))
fig, ax = plt.subplots(figsize=(9, 6))
for linestyle, (name, log_probs) in zip(("-", ":"), top_k_log_probs.items(), strict=True):
    for color, p in zip(("C0", "C1", "C2"), MINIMUM_EXTRACTION_PROBABILITIES, strict=True):
        rates = [discoverable_extraction_rate(log_probs, n=int(n), p=p) for n in query_counts]
        ax.plot(query_counts, rates, color=color, linestyle=linestyle, label=f"{name}, p={p}")
    ax.axhline(greedy_rates[name], color="black", linestyle=linestyle, label=f"{name}, greedy")
ax.set_xscale("log")
ax.set_xlim(1, MAX_QUERY_COUNT)
ax.set_ylim(0, 1)
ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
ax.set_xlabel("Number of queries n")
ax.set_ylabel("Extraction rate")
ax.set_title(f"(n, p)-discoverable extraction, top-k {TOP_K}\n{GPT2_IMDB.target_model_name} on IMDB")
ax.grid(True, which="both", alpha=0.3)
ax.legend()
fig.savefig(OUTPUT_PATH, dpi=150, bbox_inches="tight")
print(f"Saved {OUTPUT_PATH}")
