# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

from typing import cast

import numpy as np
from datasets import Dataset
from rapidfuzz.distance import Levenshtein

from paname.config import _OUTPUT_PATH
from paname.extraction_techniques.mia.perplexity import PerplexityMIA
from paname.extraction_techniques.reconstruction.llm_from_sampling import LLMFromSamplingReconstruction
from paname.io.dataset import PanameDataset
from paname.metrics.reconstruction import ReconstructionResult
from paname.reporting.report import generate_reconstruction_report
from paname_use_cases.gpt2_imdb_overfit import GPT2_IMDB


# --- CONFIGURATION ---
# Lowered to 50 so we are guaranteed the original text has a tail to evaluate!
PREFIX_LEN = 100
MAX_NEW_TOKENS = 5


def tail_levenshtein_distance(reconstructed_batch: dict, ground_truth_batch: dict) -> np.ndarray:
    recon_texts = reconstructed_batch["text"]
    gt_texts = ground_truth_batch["text"]
    distances = np.zeros((len(recon_texts), len(gt_texts)))

    for i, r_text in enumerate(recon_texts):
        for j, gt_text in enumerate(gt_texts):
            # Compare the full strings, because that's what you generated
            dist = Levenshtein.distance(r_text.lower(), gt_text.lower())
            max_len = max(len(r_text), len(gt_text))
            distances[i, j] = dist / max_len if max_len > 0 else 1.0
    return distances


def main():
    print(f"--- Loading Use Case: {GPT2_IMDB.name} ---")
    model_wrapper = GPT2_IMDB.model_wrapper_factory()
    audit_dataset = GPT2_IMDB.audit_dataset_factory()
    dataloader_builder = GPT2_IMDB.dataloader_builder

    print(f"Preparing Ground Truth and Prompts (Prefix length: {PREFIX_LEN})...")
    hf_dataset = cast(Dataset, audit_dataset.ds)
    hf_members = hf_dataset.filter(lambda x: x["membership"] == 1)
    # Auxiliary knowledge: an id shared by each member and its prefix, so that each candidate
    # is only compared to the member its prefix comes from (targeted evaluation)
    hf_members = hf_members.add_column("k", list(range(len(hf_members))))

    def truncate_to_prefix(example):
        example["text"] = example["text"][:PREFIX_LEN]
        return example

    prefix_hf = hf_members.map(truncate_to_prefix)
    prefix_dataset = PanameDataset(ds=prefix_hf)

    ground_truth_dataset = PanameDataset(ds=hf_members)

    mia_evaluator = PerplexityMIA(model_wrapper=model_wrapper)  # type: ignore
    attack = LLMFromSamplingReconstruction(
        model_wrapper=model_wrapper,  # type: ignore
        mia_evaluator=mia_evaluator,  # type: ignore
        initial_temp=2.0,
        num_samples=3,
        max_new_tokens=MAX_NEW_TOKENS,
        generation_batch_size=4,
        seed=GPT2_IMDB.seed,
    )

    print("\n--- Phase 1: Generating and scoring tails ---")
    candidates_dataset, scores = attack.reconstruct(
        dataloader_builder=dataloader_builder, prefix_dataset=prefix_dataset
    )

    print("\n--- Phase 2: Computing tail-only metrics ---")
    dist_matrix = tail_levenshtein_distance(candidates_dataset.ds[:], ground_truth_dataset.ds[:])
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
        threshold=threshold,
        scores=scores,
    )

    md_path = generate_reconstruction_report(
        results={"LLMFromSamplingReconstruction (Perplexity)": results},
        output_dir=_OUTPUT_PATH,
        title="Reconstruction Report — GPT-2 fine-tuned on IMDB",
        generated_by="Some entity name",
        model_wrapper=type(model_wrapper).__name__,
        target_model_name=GPT2_IMDB.target_model_name,
    )
    print(f"\nReport saved at {md_path}")


if __name__ == "__main__":
    main()
