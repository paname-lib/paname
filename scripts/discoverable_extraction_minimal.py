""" 
Use a 50tokens-50tokens split for evaluation #TODO propagate Carlini reconstruction attack ?
"""

import numpy as np
import matplotlib.pyplot as plt

if __name__ == "__main__":
    
    from use_cases.pythia_mimir import PYTHIA_MIMIR_PILE_13_0_8
    model_wrapper = PYTHIA_MIMIR_PILE_13_0_8.model_wrapper_factory()
    audit_dataset = PYTHIA_MIMIR_PILE_13_0_8.audit_dataset_factory()
    dataloader = PYTHIA_MIMIR_PILE_13_0_8.dataloader_builder(audit_dataset)

    # Compute log probs
    first_batch = next(iter(dataloader))
    log_probs = model_wrapper.get_causal_logprobs(first_batch) #TODO need SamplingParams ? CHOOSE : directly in get_causal_logprobs or modulated afterwards ?
    
    # Let length be a (non-model) Signal that can be queried from the model_wrapper (like Corentin for the shapes/dim for the reconstruction attack)
    #TODO use a signal instead of current hack via log_probs ? For clarity/contract --> THAT WOULD CLARIFY THE SPLIT

    # Score discoverable extraction
    PREFIX_LEN = 50
    SUFFIX_LEN = 3
    suffix_log_probs = [np.sum(log_prob[PREFIX_LEN:PREFIX_LEN+SUFFIX_LEN]) for log_prob in log_probs]

    # Compute metrics
    N = 100
    P = 0.01
    p_z = np.exp(suffix_log_probs)
    log_failure_probability = N * np.log1p(-p_z)
    extraction_probability = -np.expm1(log_failure_probability)
    print(np.mean(extraction_probability>P))

    # Plot with varying N and P (both log-scale)
    N_values = np.logspace(1, 4, 50)  # 10 to 1e4
    P_values = np.logspace(-3, 0, 50)  # 1e-3 to 1
    
    # Option 1: Mean extraction probability as a function of N (per P threshold)
    mean_extraction = np.zeros((len(P_values), len(N_values)))
    for i, P_thresh in enumerate(P_values):
        for j, N_val in enumerate(N_values):
            log_failure = N_val * np.log1p(-p_z)
            ext_prob = -np.expm1(log_failure)
            mean_extraction[i, j] = np.mean(ext_prob)
    
    # Option 2: Fraction of samples where extraction_probability > P
    fraction_exceeding = np.zeros((len(P_values), len(N_values)))
    for i, P_thresh in enumerate(P_values):
        for j, N_val in enumerate(N_values):
            log_failure = N_val * np.log1p(-p_z)
            ext_prob = -np.expm1(log_failure)
            fraction_exceeding[i, j] = np.mean(ext_prob > P_thresh)
    
    # Create the plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Mean extraction probability
    im1 = ax1.imshow(
        mean_extraction, 
        aspect='auto', 
        origin='lower',
        extent=[np.log10(N_values[0]), np.log10(N_values[-1]), np.log10(P_values[0]), np.log10(P_values[-1])],
        cmap='viridis'
    )
    ax1.set_xlabel('log10(N)')
    ax1.set_ylabel('log10(P)')
    ax1.set_title('Mean Extraction Probability')
    plt.colorbar(im1, ax=ax1, label='Mean P(extract ≥1)')
    
    # Plot 2: Fraction of samples exceeding P
    im2 = ax2.imshow(
        fraction_exceeding, 
        aspect='auto', 
        origin='lower',
        extent=[np.log10(N_values[0]), np.log10(N_values[-1]), np.log10(P_values[0]), np.log10(P_values[-1])],
        cmap='plasma'
    )
    ax2.set_xlabel('log10(N)')
    ax2.set_ylabel('log10(P)')
    ax2.set_title('Fraction of Samples with P(extract) > P')
    plt.colorbar(im2, ax=ax2, label='Fraction')
    
    plt.tight_layout()
    plt.savefig('extraction_probability_N_P.png', dpi=150)
    plt.show()
