""" 
Install the GPU version : 
uv sync --group cu130 --dev --group reporting --group docs
"""


## Utils

def split_dataset(text_dataset):
    prefix_ids_list = []
    suffix_ids_list = []
    prefix_texts = []
    suffix_texts = []
    for text in text_dataset[TEXT_COLUMN]:
        if not isinstance(text, str):
            continue
        token_ids = tokenize(text)[: PREFIX_TOKEN_COUNT + SUFFIX_TOKEN_COUNT]
        if len(token_ids) < PREFIX_TOKEN_COUNT + SUFFIX_TOKEN_COUNT:
            continue

        prefix_ids = token_ids[:PREFIX_TOKEN_COUNT]
        suffix_ids = token_ids[PREFIX_TOKEN_COUNT:]
        prefix_ids_list.append(prefix_ids)
        suffix_ids_list.append(suffix_ids)
        prefix_texts.append(detokenize(prefix_ids))
        suffix_texts.append(detokenize(suffix_ids))
        if len(prefix_ids_list) == SAMPLE_SIZE:
            break

    if len(prefix_ids_list) != SAMPLE_SIZE:
        raise ValueError(
            f"Only {len(prefix_ids_list)} suitable examples were found. Check TEXT_COLUMN, the tokenizer, "
            "and the prefix/suffix lengths."
        )

    # The evaluator scores token-ID cohorts; the display text is kept alongside for inspection.
    discoverable_extraction_dataset = {"prefix": prefix_ids_list, "suffix": suffix_ids_list}
    display_examples = list(zip(prefix_texts, suffix_texts, strict=True))
    print(f"Discoverable extraction examples: {len(prefix_ids_list)}")
    return discoverable_extraction_dataset





from use_cases.gpt2_imdb_overfit import GPT2_IMDB
model_wrapper = GPT2_IMDB.model_wrapper_factory()
#TODO should it be in the use-case ?
top_k_sampling = TextSamplingParameters(top_k=TOP_K, initial_temp=TEMPERATURE) 

# Dataset
audit_dataset = GPT2_IMDB.audit_dataset_factory()


## Run the actual discoverable extraction 
discoverable_extraction_evaluator = DiscoverableExtraction(model_wrapper)
_, top_k_suffix_log_probabilities = discoverable_extraction_evaluator.compute_suffix_log_probabilities(
    discoverable_extraction_dataset,
    sampling_parameters=top_k_sampling,
    dataloader_builder=lambda data: Dataset.from_dict(data).iter(batch_size=64),
)

extraction_rate = discoverable_extraction_rate(
    top_k_suffix_log_probabilities,
    n=1,
    p=1.0,
)

## Plot it
query_counts = np.unique(np.logspace(0, np.log10(MAX_QUERY_COUNT), num=200, dtype=int))

extraction_rates_by_probability = {}
for minimum_probability in MINIMUM_EXTRACTION_PROBABILITIES:
    extraction_rates_by_probability[minimum_probability] = [
        discoverable_extraction_rate(
            top_k_suffix_log_probabilities,
            n=int(query_count),
            p=minimum_probability,
        )
        for query_count in query_counts
    ]

maximum_extraction_rate = max(
    greedy_extraction_rate,
    *(max(extraction_rates) for extraction_rates in extraction_rates_by_probability.values()),
)
y_axis_upper_limit = min(1.0, max(0.05, 1.1 * maximum_extraction_rate))

fig, ax = plt.subplots(figsize=(9, 6))
for minimum_probability, extraction_rates in extraction_rates_by_probability.items():
    ax.plot(query_counts, extraction_rates, label=f"p={minimum_probability}")

ax.axhline(
    greedy_extraction_rate,
    color="black",
    linestyle=":",
    linewidth=2,
    zorder=3,
    label=f"Greedy baseline ({greedy_extraction_rate:.1%})",
)
ax.set_xscale("log")
ax.set_xlim(1, MAX_QUERY_COUNT)
ax.set_ylim(0, y_axis_upper_limit)
ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
ax.set_xlabel("Number of queries n")
ax.set_ylabel("Extraction rate")
ax.set_title(f"(n, p)-discoverable extraction rate\n{MODEL_NAME} on {DATASET_NAME}")
ax.grid(True, which="both", alpha=0.3)
ax.legend(title="Minimum extraction probability")
plt.show()