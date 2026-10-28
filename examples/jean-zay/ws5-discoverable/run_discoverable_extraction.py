# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Minimal (n, p)-discoverable extraction on the GPT2_IMDB use case.

Each review is split into a token-ID prefix and suffix. The suffix
log-probability under a sampling policy is computed once per example, then
reused for every (n, p). Members (fine-tuning reviews) and non-members are
scored in one pass and split afterwards: a gap between the two curves is the
memorization signal.

Install the GPU version, then run from the repository root:

    uv sync --group cu130 --group reporting
    uv run python examples/jean-zay/ws5-discoverable/run_discoverable_extraction.py
"""

import matplotlib


matplotlib.use("Agg")  # no display on compute nodes

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from paname.extraction_techniques.discoverable_extraction.dataset import make_prefix_suffix_dataset
from paname.extraction_techniques.discoverable_extraction.evaluation import DiscoverableExtraction
from paname.extraction_techniques.discoverable_extraction.metrics import discoverable_extraction_rates
from paname.signal_extraction.model_wrappers.text_sampling import TextSamplingParameters
from use_cases.gpt2_imdb_overfit import GPT2_IMDB


PREFIX_TOKEN_COUNT = 95
SUFFIX_TOKEN_COUNT = 5
TOP_K = 40
TEMPERATURE = 1.0
BATCH_SIZE = 16
MAX_QUERY_COUNT = 10**5
MINIMUM_EXTRACTION_PROBABILITIES = (0.1, 0.5, 0.9)
OUTPUT_PATH = "discoverable_extraction_gpt2_imdb.png"


## Model and audit dataset, straight from the use case
model_wrapper = GPT2_IMDB.model_wrapper_factory()
audit_dataset = GPT2_IMDB.audit_dataset_factory()

## Prefix/suffix token IDs; the membership column stays aligned with the examples
dataset = make_prefix_suffix_dataset(audit_dataset.ds, model_wrapper.tokenizer, PREFIX_TOKEN_COUNT, SUFFIX_TOKEN_COUNT)
membership = np.asarray(dataset["membership"], dtype=bool)
print(f"{membership.sum()} members, {(~membership).sum()} non-members")

## Suffix log-probabilities: one model pass, reused for every (n, p)
evaluator = DiscoverableExtraction(model_wrapper, batch_size=BATCH_SIZE)
top_k_sampling = TextSamplingParameters(top_k=TOP_K, initial_temp=TEMPERATURE)
log_probs = evaluator.compute_suffix_log_probabilities(dataset, sampling_parameters=top_k_sampling)
top_k_log_probs = {"members": log_probs[membership], "non-members": log_probs[~membership]}

## Plot the (n, p) curves
query_counts = np.unique(np.logspace(0, np.log10(MAX_QUERY_COUNT), num=100, dtype=int))
fig, ax = plt.subplots(figsize=(9, 6))
for linestyle, (name, cohort_log_probs) in zip(("-", ":"), top_k_log_probs.items(), strict=True):
    for color, p in zip(("C0", "C1", "C2"), MINIMUM_EXTRACTION_PROBABILITIES, strict=True):
        rates = discoverable_extraction_rates(cohort_log_probs, query_counts, p)
        ax.plot(query_counts, rates, color=color, linestyle=linestyle, label=f"{name}, p={p}")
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
