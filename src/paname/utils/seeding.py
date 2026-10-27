# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Local random generators for reproducible audits without global RNG resets."""

import torch
from sklearn.base import BaseEstimator


def make_torch_generator(seed: int | None, device: str | torch.device = "cpu") -> torch.Generator:
    """Build an independent generator; ``None`` draws a seed from system entropy."""
    generator = torch.Generator(device=device)
    if seed is None:
        generator.seed()
    else:
        generator.manual_seed(seed)
    return generator


def seed_sklearn_estimator(estimator: BaseEstimator, seed: int | None) -> None:
    """Set all exposed random states, including pipeline and ensemble components.

    Call on a clone to preserve the user's blueprint. With ``seed=None``,
    keep every random state already configured on the estimator.
    """
    if seed is not None:
        estimator.set_params(
            **{name: seed for name in estimator.get_params(deep=True) if name.split("__")[-1] == "random_state"}
        )
