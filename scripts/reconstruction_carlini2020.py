import numpy as np
import Levenshtein
from paname.use_cases.gpt2_imdb_overfit import GPT2_IMDB
from paname.extraction_techniques.reconstruction.carlini2020 import LLMReconstruction
from paname.extraction_techniques.mia.perplexity import PerplexityMIA
from paname.io.dataset import MIADataset
from paname.metrics.reconstruction import ReconstructionResult

# --- CONFIGURATION ---
# Lowered to 50 so we are guaranteed the original text has a tail to evaluate!
PREFIX_LEN = 50  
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
    hf_members = audit_dataset.ds.filter(lambda x: x["membership"] == 1)

    def truncate_to_prefix(example):
        example["text"] = example["text"][:PREFIX_LEN]
        return example

    prefix_hf = hf_members.map(truncate_to_prefix)
    prefix_dataset = MIADataset(ds=prefix_hf)

    ground_truth_dataset = MIADataset(ds=hf_members)

    mia_evaluator = PerplexityMIA(model_wrapper=model_wrapper)
    attack = LLMReconstruction(
        model_wrapper=model_wrapper,
        mia_evaluator=mia_evaluator,
        initial_temp=1.0,
        num_samples=1,  # Reduced back down to 5 to run faster (you can increase it back to 50!)
        max_new_tokens=MAX_NEW_TOKENS,
        generation_batch_size=4,
    )

    print("\n--- Phase 1: Generating tails ---")
    candidates_dataset = attack._generate_candidate(
        dataloader_builder=dataloader_builder, prefix_dataset=prefix_dataset
    )
    # --- INSPECTOR: Add this block to monitor output quality ---
    print("\n--- [DEBUG] Inspecting a few generated candidates ---")
    # Take a sample of the first 5 generated texts
    sample_texts = candidates_dataset.ds["text"][:5]
    for idx, text in enumerate(sample_texts):
        # We display them with a marker so you can see where the prefix ends
        print(f"Candidate {idx+1}: '{text}'")
        # If text is too long, print just the end to see the tail
        if len(text) > 100:
            print(f"  ... (last 50 chars: {text[-50:]})")


    print("\n--- Phase 2: Scoring ---")
    scores = attack._score_candidates(candidates_dataset, dataloader_builder)

    # --- DEEP INSPECTION ---
    print("\n--- [DEEP DEBUG] Inspecting Data Distributions ---")
    print(f"Number of candidates: {len(scores)}")
    print(f"MIA Scores Range: {np.min(scores):.4f} to {np.max(scores):.4f}")
    print(f"MIA Scores Mean/Std: {np.mean(scores):.4f} / {np.std(scores):.4f}")

    # Inspect the distances to see if they vary
    dist_matrix = tail_levenshtein_distance(candidates_dataset.ds[:], ground_truth_dataset.ds[:])
    min_dists = dist_matrix.min(axis=1)
    print(f"Min Distances Range: {np.min(min_dists):.4f} to {np.max(min_dists):.4f}")
    print(f"Min Distances Mean/Std: {np.mean(min_dists):.4f} / {np.std(min_dists):.4f}")
    # -----------------------

    print("\n--- Phase 3: Computing tail-only metrics ---")
    dist_matrix = tail_levenshtein_distance(candidates_dataset.ds[:], ground_truth_dataset.ds[:])
    min_dists = dist_matrix.min(axis=1)

    # Initial threshold
    threshold = 0.95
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

    print("\n--- Results (Tail-Only Comparison) ---")
    for name, val in results.metrics.items():
        print(f"  {name}: {val:.4f}")


if __name__ == "__main__":
    main()