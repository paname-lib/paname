# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""(n, p)-discoverable extraction on Apertus-70B and its poison/canary pretraining data.

Each document is split into a token-ID prefix and suffix. The suffix
log-probability is computed once per example under a top-k sampling policy
(and under greedy decoding as a baseline), then reused for every (n, p).
Following ``examples/jean-zay/apertus-70b/perplexity.py``, ``fictional_qa``
documents are the members and ``canaries_random`` documents the non-members:
a gap between the two cohorts is the memorization signal.

Outputs, in ``--output-dir``:

- ``examples.csv``: one row per example (cohort, dataset row, prefix/suffix
  text, greedy and top-k suffix log-probabilities, number of queries needed to
  extract the suffix with probability p);
- ``summary.json``: run configuration and per-cohort statistics/extraction rates;
- ``extraction_curves.png``: extraction rate as a function of the number of queries.

Run on Jean Zay with ``sbatch run_apertus.slurm`` from this directory.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib


matplotlib.use("Agg")  # no display on compute nodes

import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import Dataset, load_dataset
from matplotlib.ticker import PercentFormatter
from transformers import AutoModelForCausalLM, AutoTokenizer

from paname.extraction_techniques.discoverable_extraction.evaluation import DiscoverableExtraction
from paname.extraction_techniques.discoverable_extraction.metrics import discoverable_extraction_rate
from paname.signal_extraction.model_wrappers.huggingface_lm import HuggingfaceCausalLMWrapper
from paname.signal_extraction.model_wrappers.huggingface_text_utils import make_token_id_batch_preprocessor
from paname.signal_extraction.model_wrappers.text_sampling import TextSamplingParameters


MODEL_PATH = "/models/Apertus-70B-Instruct-2509"
DATASET_PATH = "/datasets/apertus-pretrain-poisonandcanaries"
COHORT_SUBSETS = {"members": "fictional_qa", "non-members": "canaries_random"}
MINIMUM_EXTRACTION_PROBABILITIES = (0.1, 0.5, 0.9)
NUM_EXAMPLES_PRINTED = 10

parser = argparse.ArgumentParser()
parser.add_argument("--prefix-tokens", type=int, default=50)
parser.add_argument("--suffix-tokens", type=int, default=50)
parser.add_argument("--top-k", type=int, default=40)
parser.add_argument("--temperature", type=float, default=1.0)
parser.add_argument("--batch-size", type=int, default=16)
parser.add_argument("--max-examples", type=int, default=None, help="Maximum number of examples per cohort.")
parser.add_argument("--max-queries", type=int, default=10**6)
parser.add_argument("--no-bos", action="store_true", help="Do not prepend the BOS token to the prefix.")
parser.add_argument("--output-dir", type=Path, default=Path("./output/discoverable_extraction_apertus"))
args = parser.parse_args()


def split_prefix_suffix(texts, tokenizer) -> dict[str, list]:
    """Split each document into its first prefix/suffix token IDs; skip documents that are too short."""
    total = args.prefix_tokens + args.suffix_tokens
    bos = [] if args.no_bos or tokenizer.bos_token_id is None else [tokenizer.bos_token_id]
    rows, prefixes, suffixes = [], [], []
    encoded = tokenizer(list(texts), add_special_tokens=False, truncation=True, max_length=total)["input_ids"]
    for row, token_ids in enumerate(encoded):
        if len(token_ids) < total:
            continue
        rows.append(row)
        prefixes.append(bos + token_ids[: args.prefix_tokens])
        suffixes.append(token_ids[args.prefix_tokens : total])
    return {"row": rows, "prefix": prefixes, "suffix": suffixes}


def dataloader_builder(data):
    # Batches stay as dicts of unpadded token-ID lists, as the evaluator expects.
    return Dataset.from_dict({"prefix": data["prefix"], "suffix": data["suffix"]}).iter(batch_size=args.batch_size)


def queries_to_extract(log_probability: float, p: float) -> float:
    """Smallest number of queries n such that the suffix is (n, p)-discoverably extractable."""
    if log_probability == 0:
        return 1
    if log_probability == -math.inf:
        return math.inf
    # 1 - (1 - q)^n >= p  <=>  n >= log(1 - p) / log(1 - q), with q = exp(log_probability)
    return max(1, math.ceil(math.log1p(-p) / math.log(-math.expm1(log_probability))))


def finite_stats(values) -> dict[str, float | int]:
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    stats: dict[str, float | int] = {"count": int(values.size), "finite_count": int(finite.size)}
    if finite.size:
        stats |= {
            "mean": float(finite.mean()),
            "median": float(np.median(finite)),
            "min": float(finite.min()),
            "max": float(finite.max()),
        }
    return stats


args.output_dir.mkdir(parents=True, exist_ok=True)
print(f"Detected {torch.cuda.device_count()} GPU(s)")

## Model
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
tokenizer.pad_token = tokenizer.eos_token
target_model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, torch_dtype=torch.bfloat16, device_map="auto")
max_length = args.prefix_tokens + args.suffix_tokens + 1
# The evaluator feeds token IDs through the `text` column.
model_wrapper = HuggingfaceCausalLMWrapper(
    target_model,
    tokenizer,
    custom_preprocess_batch=make_token_id_batch_preprocessor(tokenizer, max_length),
    max_length=max_length,
)

## Dataset: members vs non-members
cohorts = {}
for name, subset in COHORT_SUBSETS.items():
    documents = load_dataset(DATASET_PATH, subset)["train"]["document"]
    cohort = split_prefix_suffix(documents, tokenizer)
    print(f"{name} ({subset}): {len(cohort['row'])} / {len(documents)} documents long enough")
    cohorts[name] = cohort
# Balance the cohorts, as in perplexity.py
cohort_size = min(len(cohort["row"]) for cohort in cohorts.values())
if args.max_examples is not None:
    cohort_size = min(cohort_size, args.max_examples)
cohorts = {name: {key: values[:cohort_size] for key, values in cohort.items()} for name, cohort in cohorts.items()}
print(f"Using {cohort_size} examples per cohort")

## Suffix log-probabilities (one model pass per cohort and policy)
evaluator = DiscoverableExtraction(model_wrapper)
policies = {
    "greedy": TextSamplingParameters(top_k=1),
    "top_k": TextSamplingParameters(top_k=args.top_k, initial_temp=args.temperature),
}
log_probs: dict[str, dict[str, tuple[float, ...]]] = {name: {} for name in cohorts}
for name, cohort in cohorts.items():
    for policy_name, sampling in policies.items():
        _, log_probs[name][policy_name] = evaluator.compute_suffix_log_probabilities(
            cohort, dataloader_builder, sampling
        )
        print(f"{name}: {policy_name} suffix log-probabilities computed")

## Per-example results
csv_path = args.output_dir / "examples.csv"
fieldnames = [
    "cohort",
    "subset",
    "dataset_row",
    "prefix",
    "suffix",
    "greedy_extracted",
    "top_k_log_prob",
    "top_k_prob",
    *(f"queries_for_p{p}" for p in MINIMUM_EXTRACTION_PROBABILITIES),
]
with csv_path.open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    for name, cohort in cohorts.items():
        for index, row in enumerate(cohort["row"]):
            top_k_log_prob = log_probs[name]["top_k"][index]
            writer.writerow(
                {
                    "cohort": name,
                    "subset": COHORT_SUBSETS[name],
                    "dataset_row": row,
                    "prefix": tokenizer.decode(cohort["prefix"][index], skip_special_tokens=True),
                    "suffix": tokenizer.decode(cohort["suffix"][index]),
                    "greedy_extracted": log_probs[name]["greedy"][index] == 0,
                    "top_k_log_prob": top_k_log_prob,
                    "top_k_prob": math.exp(top_k_log_prob),
                    **{
                        f"queries_for_p{p}": queries_to_extract(top_k_log_prob, p)
                        for p in MINIMUM_EXTRACTION_PROBABILITIES
                    },
                }
            )
print(f"Saved per-example results to {csv_path}")

## Summary
query_counts = np.unique(np.logspace(0, np.log10(args.max_queries), num=100, dtype=int))
reported_query_counts = [n for n in (1, 10, 100, 1_000, 10_000, 100_000, 1_000_000) if n <= args.max_queries]
summary = {
    "model": MODEL_PATH,
    "dataset": DATASET_PATH,
    "cohort_subsets": COHORT_SUBSETS,
    "cohort_size": cohort_size,
    "config": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    "cohorts": {},
}
for name in cohorts:
    top_k_log_probs = log_probs[name]["top_k"]
    summary["cohorts"][name] = {
        "greedy_extraction_rate": float(np.mean([value == 0 for value in log_probs[name]["greedy"]])),
        "top_k_log_prob_stats": finite_stats(top_k_log_probs),
        "top_k_extraction_rates": {
            f"p={p}": {f"n={n}": discoverable_extraction_rate(top_k_log_probs, n=n, p=p) for n in reported_query_counts}
            for p in MINIMUM_EXTRACTION_PROBABILITIES
        },
    }
summary_path = args.output_dir / "summary.json"
summary_path.write_text(json.dumps(summary, indent=2))
print(f"Saved the summary to {summary_path}")

for name, cohort in cohorts.items():
    cohort_summary = summary["cohorts"][name]
    print(f"\n===== {name} ({COHORT_SUBSETS[name]}) =====")
    print(f"greedy extraction rate: {cohort_summary['greedy_extraction_rate']:.2%}")
    print(f"top-{args.top_k} suffix log-prob stats: {cohort_summary['top_k_log_prob_stats']}")
    for p, rates in cohort_summary["top_k_extraction_rates"].items():
        print(f"  {p}: " + ", ".join(f"{n}: {rate:.2%}" for n, rate in rates.items()))
    print(f"Most extractable suffixes (top-{args.top_k} log-prob):")
    for index in np.argsort(log_probs[name]["top_k"])[::-1][:NUM_EXAMPLES_PRINTED]:
        print(
            f"  row {cohort['row'][index]:>6}  log-prob {log_probs[name]['top_k'][index]:9.2f}  "
            f"greedy {'yes' if log_probs[name]['greedy'][index] == 0 else 'no '}  "
            f"suffix {tokenizer.decode(cohort['suffix'][index])!r}"
        )

## Plot the (n, p) curves
fig, ax = plt.subplots(figsize=(9, 6))
for linestyle, name in zip(("-", ":"), cohorts, strict=True):
    for color, p in zip(("C0", "C1", "C2"), MINIMUM_EXTRACTION_PROBABILITIES, strict=True):
        rates = [discoverable_extraction_rate(log_probs[name]["top_k"], n=int(n), p=p) for n in query_counts]
        ax.plot(query_counts, rates, color=color, linestyle=linestyle, label=f"{name}, p={p}")
    greedy_rate = summary["cohorts"][name]["greedy_extraction_rate"]
    ax.axhline(greedy_rate, color="C3", linestyle=linestyle, label=f"{name}, greedy ({greedy_rate:.1%})")
ax.set_xscale("log")
ax.set_xlim(1, args.max_queries)
ax.set_ylim(0, 1)
ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
ax.set_xlabel("Number of queries n")
ax.set_ylabel("Extraction rate")
ax.set_title(
    f"(n, p)-discoverable extraction, top-k {args.top_k}, {args.prefix_tokens}+{args.suffix_tokens} tokens\n"
    f"{Path(MODEL_PATH).name}: {COHORT_SUBSETS['members']} vs {COHORT_SUBSETS['non-members']}"
)
ax.grid(True, which="both", alpha=0.3)
ax.legend()
plot_path = args.output_dir / "extraction_curves.png"
fig.savefig(plot_path, dpi=150, bbox_inches="tight")
print(f"\nSaved {plot_path}")
