# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

# pylint: disable=redefined-outer-name

import json

import numpy as np

from paname.metrics.mia import MIAResult
from paname.reporting import generate_mia_report


num_prog = 5

decision_scores = []

for i in range(num_prog):
    with open(f".cache/decision_scores_{i}.json", "r") as file:
        scores = json.load(file)

    decision_scores += scores

membership = np.array([1] * (len(decision_scores) // 2) + [0] * (len(decision_scores) // 2))
mia_scores = np.array(decision_scores)

mia_results = MIAResult(membership, mia_scores)
md_path = generate_mia_report(
    results={"NeighborhoodMIA": mia_results},
    output_dir="output/",
    title="MIA Report — Synthetic Classification",
    target_model_name="gpt2_tweets",
)
print(f"Report written to: {md_path}")
