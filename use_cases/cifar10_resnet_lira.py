# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""WS2 LiRA / RMIA reproduction use case on CIFAR10 (ResNet-18 target + local shadow pool).

Run the reproduction after the shadow pool has been trained:

    uv run python scripts/run_mia.py run-mia --use-case-name CIFAR10_RESNET_LIRA \\
      --mias LiRA RMIA shadow-attack-model --output-dir $SCRATCH/paname-output/ws2/cifar10
"""

from use_cases.resnet_lira_helpers import build_resnet_lira_use_case


CIFAR10_RESNET_LIRA = build_resnet_lira_use_case("cifar10")
