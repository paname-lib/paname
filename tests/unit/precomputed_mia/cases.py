# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Small scoring examples shared by the attack contract tests."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from paname.config import EPSILON
from paname.extraction_techniques.mia.attack_model import AbstractAttackModelMIA
from paname.extraction_techniques.mia.gradient import GradientMIA
from paname.extraction_techniques.mia.loss import LossMIA
from paname.extraction_techniques.mia.min_k_prob import MinKProbMIA
from paname.extraction_techniques.mia.neighborhood import NeighborhoodMIA
from paname.extraction_techniques.mia.noise_label_only import NoiseLabelOnlyMIA
from paname.extraction_techniques.mia.perplexity import PerplexityMIA
from paname.extraction_techniques.mia.reference_based import ReferenceBasedMIA
from paname.extraction_techniques.mia.shadow_models.attacks.lira import LiRA
from paname.extraction_techniques.mia.shadow_models.attacks.rmia import RMIA
from paname.extraction_techniques.mia.zlib import ZlibMIA
from paname.signal_extraction.model_wrappers.sklearn import SklearnClassifier
from paname.typing import MIAScore


@dataclass(frozen=True)
class ScoreCase:
    """A public scoring call with independently specified expected scores."""

    name: str
    score: Callable[..., MIAScore]
    signals: dict[str, Any]
    parameters: dict[str, Any]
    expected: np.ndarray


def score_cases() -> list[ScoreCase]:
    """Return fresh arrays so contract tests cannot contaminate each other."""
    cases = [
        ScoreCase(
            "loss",
            LossMIA.compute_mia_score_from_signals,
            {"target_model_loss": np.array([0.0, 0.5, 2.0])},
            {},
            np.array([0.0, -0.5, -2.0]),
        ),
        ScoreCase(
            "gradient",
            GradientMIA.compute_mia_score_from_signals,
            {"target_model_gradient_norm": np.array([0.0, 0.5, 2.0])},
            {},
            np.array([0.0, -0.5, -2.0]),
        ),
        ScoreCase(
            "reference",
            ReferenceBasedMIA.compute_mia_score_from_signals,
            {"target_model_loss": np.array([1.0, 2.0, 3.0]), "reference_model_loss": np.array([2.0, 1.0, 3.0])},
            {},
            np.array([1.0, -1.0, 0.0]),
        ),
        ScoreCase(
            "perplexity",
            PerplexityMIA.compute_mia_score_from_signals,
            {"target_model_causal_logprobs": [np.log(np.array([0.5])), np.log(np.array([0.25, 0.25]))]},
            {},
            np.array([-2.0, -4.0]),
        ),
        ScoreCase(
            "zlib",
            ZlibMIA.compute_mia_score_from_signals,
            {
                "target_model_causal_logprobs": [np.log(np.array([0.5])), np.log(np.array([0.25, 0.25]))],
                "zlib_entropy": np.array([10.0, 20.0]),
            },
            {},
            np.array([-0.2, -0.2]),
        ),
        ScoreCase(
            "min-k",
            MinKProbMIA.compute_mia_score_from_signals,
            {"target_model_causal_logprobs": [np.array([-1.0, -5.0]), np.array([-2.0, -8.0, -3.0])]},
            {"k": 50},
            np.array([-5.0, -8.0]),
        ),
        ScoreCase(
            "neighborhood",
            NeighborhoodMIA.compute_mia_score_from_signals,
            {
                "original_losses": np.array([1.0, 2.0]),
                "perturbated_text_losses": (np.array([3.0, 4.0]), np.array([5.0, 8.0])),
            },
            {},
            np.array([3.0, 4.0]),
        ),
        ScoreCase(
            "neighborhood-masked",
            NeighborhoodMIA.compute_mia_score_from_signals,
            {
                "original_losses": np.array([1.0, 2.0]),
                "perturbated_text_losses": (np.array([3.0, 4.0]), np.array([100.0, 8.0])),
                "perturbated_text_mask": (np.array([True, False]), np.array([False, False])),
            },
            {},
            np.array([2.0, np.nan]),
        ),
        ScoreCase(
            "noise-label-only",
            NoiseLabelOnlyMIA.compute_mia_score_from_signals,
            {"true_labels": np.array([0, 1, 0]), "perturbated_pred_labels": (np.array([0, 1, 1]), np.array([0, 0, 1]))},
            {},
            np.array([1.0, 0.5, 0.0]),
        ),
    ]
    # Zero target logits are at the centre of symmetric OUT distributions.
    # Offline log-CDF is log(1/2); symmetric IN/OUT likelihoods have log-ratio 0.
    for online in (False, True):
        cases.append(
            ScoreCase(
                f"lira-{'online' if online else 'offline'}",
                LiRA.compute_mia_score_from_signals,
                {
                    "target_logits": np.zeros((2, 2)),
                    "shadow_logits": tuple(np.tile([value, 0.0], (2, 1)) for value in (-1.0, 0.0, 0.0, 1.0)),
                    "labels": np.array([0, 1]),
                },
                {
                    "online": online,
                    "out_mask": np.array([[True, True], [True, True], [False, False], [False, False]])
                    if online
                    else None,
                },
                np.zeros(2) if online else np.full(2, -np.log(2.0)),
            )
        )
        cases.append(
            ScoreCase(
                f"rmia-{'online' if online else 'offline'}",
                RMIA.compute_mia_score_from_signals,
                {
                    "target_logits": np.log(np.array([[0.25, 0.75], [0.75, 0.25]])),
                    "shadow_logits": (np.zeros((2, 2)), np.zeros((2, 2))),
                    "labels": np.array([0, 0]),
                },
                {
                    "ratio_z": np.array([0.2, 0.6, 0.8, 2.0]),
                    "temperature": 1.0,
                    "online": online,
                    "offline_a": 0.0,
                    "gamma": 1.0,
                    "epsilon": EPSILON,
                },
                np.array([0.25, 0.75]),
            )
        )
    return cases


def learned_score_case(binary_classifier: SklearnClassifier) -> ScoreCase:
    """The classifier is a test double returning fixed membership probabilities."""
    return ScoreCase(
        "attack-model",
        AbstractAttackModelMIA.compute_mia_score_from_signals,
        {"target_signals": np.array([[[1.0, 2.0]], [[3.0, 4.0]]])},
        {"binary_classifier": binary_classifier},
        np.array([0.8, 0.3]),
    )
