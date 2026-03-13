# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

# pylint: disable=redefined-outer-name

import json

import matplotlib.pyplot as plt
from sklearn.metrics import auc, roc_curve


num_prog = 5

decision_scores = []

for i in range(num_prog):
    with open(f".cache/decision_scores_{i}.json", "r") as file:
        all_scores = json.load(file)

    decision_scores += all_scores

membership = [1] * (len(decision_scores) // 2) + [0] * (len(decision_scores) // 2)
plt.figure(figsize=(8, 6))

fpr, tpr, _ = roc_curve(membership, decision_scores)
roc_auc = auc(fpr, tpr)
plt.plot(fpr, tpr, label=f"classic (AUC = {roc_auc:.3f})")

# Add random (chance) curve
plt.plot([0, 1], [0, 1], linestyle="--", color="black", label="Random", linewidth=1.5)

plt.xticks(fontsize=16)
plt.yticks(fontsize=16)
plt.legend(title="Type", loc="lower right", fontsize=16, title_fontsize=20)

plt.xlabel("False Positive Rate", fontsize=24)
plt.ylabel("True Positive Rate", fontsize=24)

plt.xscale("log")
plt.yscale("log")
plt.grid(True)
plt.tight_layout()
plt.savefig("output/mia_clm_neighborhood_tweets_roc.png")
