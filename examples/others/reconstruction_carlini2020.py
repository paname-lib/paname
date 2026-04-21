# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

from typing import TypedDict

import Levenshtein
import numpy as np
from transformers import set_seed

from paname.extraction_techniques.mia.reference_based import ReferenceBasedMIA
from paname.extraction_techniques.reconstruction.carlini2020 import LLMReconstruction
from paname.io.dataset import MIADataset
from paname.metrics.reconstruction import ReconstructionResult
from paname.use_cases.gpt2_imdb_overfit import GPT2_IMDB_OVERFIT


# from paname.extraction_techniques.mia.perplexity import PerplexityMIA

# --- CONFIGURATION ---

# Which use-case
LLM_USE_CASE = GPT2_IMDB_OVERFIT

# Lowered to 100 so we are guaranteed the original text has a tail to evaluate!
PREFIX_LEN = 100
PREFIX_LEN_WORDS = 50
MAX_NEW_TOKENS = 10


class BatchText(TypedDict):
    text: list[str]
    membership: list[bool]


def tail_levenshtein_distance(
    reconstructed_samples: BatchText | MIADataset, ground_truth_samples: BatchText | MIADataset
) -> np.ndarray:
    """Matrix of (levenshtein) distance between reconstructed and true samples."""

    # NOTE: handle input disjonction with a dedicated helper / class ?
    if isinstance(reconstructed_samples, MIADataset) and isinstance(ground_truth_samples, MIADataset):
        # In case whole MIADatasets as inputs
        recon_texts: list[str] = reconstructed_samples.huggingface_dataset["text"]
        gt_texts: list[str] = ground_truth_samples.huggingface_dataset["text"]
    else:
        # Assume it is a batch with text key (used in reconstruction metrics)
        recon_texts: list[str] = reconstructed_samples["text"]
        gt_texts: list[str] = ground_truth_samples["text"]

    distances = np.zeros((len(recon_texts), len(gt_texts)))

    recon_texts_low = [t.lower() for t in recon_texts]
    gt_texts_low = [t.lower() for t in gt_texts]

    for i, r_text in enumerate(recon_texts_low):
        for j, gt_text in enumerate(gt_texts_low):

            # Compare the full strings, because that's what you generated
            dist = Levenshtein.distance(r_text, gt_text)
            max_len = max(len(r_text), len(gt_text))
            distances[i, j] = dist / max_len if max_len > 0 else 1.0
    return distances


def main():
    set_seed(42)

    print(f"--- Loading Use Case: {LLM_USE_CASE.name} ---")
    model_wrapper = LLM_USE_CASE.model_wrapper_factory()
    audit_dataset = LLM_USE_CASE.audit_dataset_factory()
    dataloader_builder = LLM_USE_CASE.dataloader_builder

    print(f"Preparing Ground Truth and Prompts (Prefix length words: {PREFIX_LEN})...")
    hf_members = audit_dataset.huggingface_dataset.filter(lambda x: x["membership"] == 1)

    def truncate_to_prefix(example):
        words = example["text"].split()
        example["text"] = " ".join(words[:PREFIX_LEN_WORDS])
        return example

    prefix_hf = hf_members.map(truncate_to_prefix)
    prefix_dataset = MIADataset(ds=prefix_hf)

    ground_truth_dataset = MIADataset(ds=hf_members)

    # Choose A MIA to filter out generate examples
    # mia_evaluator = PerplexityMIA(model_wrapper=model_wrapper)
    reference_model_wrapper_factory = LLM_USE_CASE.reference_model_wrapper_factory
    reference_model_wrapper = reference_model_wrapper_factory()
    mia_evaluator = ReferenceBasedMIA(model_wrapper=model_wrapper, reference_model_wrapper=reference_model_wrapper)

    attack = LLMReconstruction(
        model_wrapper=model_wrapper,
        mia_evaluator=mia_evaluator,
        initial_temp=2.0,
        num_samples=16,
        max_new_tokens=MAX_NEW_TOKENS,
        generation_batch_size=8,
    )

    print("\n--- Phase 1: Generating tails ---")
    candidates_dataset = attack._generate_candidate(
        dataloader_builder=dataloader_builder, prefix_dataset=prefix_dataset
    )

    print("\n--- Phase 2: Scoring ---")
    scores = attack._score_candidates(candidates_dataset, dataloader_builder)

    print("\n--- Phase 3: Computing tail-only metrics ---")

    dist_matrix = tail_levenshtein_distance(candidates_dataset, ground_truth_dataset)
    min_dists = dist_matrix.min(axis=1)

    # Initial threshold
    threshold = 0.5
    is_member = (min_dists <= threshold).astype(int)

    # Safely adjust threshold so ROC AUC doesn't crash on single-class data
    if len(np.unique(is_member)) == 1:
        unique_dists = np.unique(min_dists)
        if len(unique_dists) > 1:
            new_threshold = float(np.median(min_dists))
            if len(np.unique((min_dists <= new_threshold).astype(int))) == 1:
                new_threshold = float(unique_dists[0] + (unique_dists[-1] - unique_dists[0]) / 2)
            print(f"Warning: Dynamically adjusting threshold to {new_threshold:.4f} so metrics can be computed.")
            threshold = new_threshold

    results = ReconstructionResult(
        ground_truth_dataset=ground_truth_dataset,
        reconstructed_dataset=candidates_dataset,
        dataloader_builder=dataloader_builder,
        distance_fn=tail_levenshtein_distance,
        distance_threshold=threshold,
        scores=scores,
    )

    print("\n--- Results (Tail-Only Comparison) ---")
    for name, val in results.metrics.items():
        print(f"  {name}: {val:.4f}")


if __name__ == "__main__":
    main()
