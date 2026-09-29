# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Minimal (n, p)-discoverable extraction run on Pythia / MIMIR, with a 50-token prefix and a 50-token suffix."""

import matplotlib.pyplot as plt
import numpy as np

from paname.extraction_techniques.discoverable_extraction import (
    DiscoverableExtraction,
    extraction_probability,
    extraction_rate,
)
from use_cases.pythia_mimir import PYTHIA_MIMIR_PILE_13_0_8


if __name__ == "__main__":
    model_wrapper = PYTHIA_MIMIR_PILE_13_0_8.model_wrapper_factory()
    audit_dataset = PYTHIA_MIMIR_PILE_13_0_8.audit_dataset_factory()
    dataloader = PYTHIA_MIMIR_PILE_13_0_8.dataloader_builder(audit_dataset)

    attack = DiscoverableExtraction(model_wrapper, prefix_len=50, suffix_len=50)
    suffix_log_probs = attack.compute_discoverable_extraction_scores([next(iter(dataloader))])
    print(f"Scored {np.sum(~np.isnan(suffix_log_probs))}/{len(suffix_log_probs)} samples")
    print(f"(100, 0.01)-extraction rate: {extraction_rate(suffix_log_probs, n=100, p=0.01):.4f}")

    # Sweep N and P (both log-scale)
    n_values = np.logspace(1, 4, 50)
    p_values = np.logspace(-3, 0, 50)
    mean_extraction = np.array([np.nanmean(extraction_probability(suffix_log_probs, n)) for n in n_values])
    fraction_exceeding = np.array([[extraction_rate(suffix_log_probs, n, p) for n in n_values] for p in p_values])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(n_values, mean_extraction)
    ax1.set_xscale("log")
    ax1.set_xlabel("N")
    ax1.set_ylabel("Mean P(extract ≥1)")
    ax1.set_title("Mean extraction probability")

    im = ax2.imshow(
        fraction_exceeding,
        aspect="auto",
        origin="lower",
        extent=(np.log10(n_values[0]), np.log10(n_values[-1]), np.log10(p_values[0]), np.log10(p_values[-1])),
        cmap="plasma",
    )
    ax2.set_xlabel("log10(N)")
    ax2.set_ylabel("log10(P)")
    ax2.set_title("(N, P)-discoverable extraction rate")
    plt.colorbar(im, ax=ax2, label="Fraction")

    plt.tight_layout()
    plt.savefig("extraction_probability_N_P.png", dpi=150)
    plt.show()
