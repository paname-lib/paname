# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Online (transductive) LiRA / RMIA scoring on the WS2 CIFAR shadow pool.

The CLI's ``run-mia`` path only supports the offline workflow
(``fit_mia`` + ``compute_mia_score``) and ``online=True`` raises there. This
script exercises the transductive path — :meth:`fit_compute_mia_score` on the
population dataset the shadow models were trained on (same samples, same
order):

    uv run python scripts/rmia_lira_online.py --dataset cifar10 --mia LiRA --online
    uv run python scripts/rmia_lira_online.py --dataset cifar100 --mia RMIA --online

Notes
-----
- ``fit_compute_mia_score`` leverages the pool membership masks (IN vs OUT) in
  online mode, so the population dataset must be exactly the shadow-training
  population — which our population factory guarantees by construction.
- In this design the target is trained on the full population, so every sample
  is a target member and a binary AUC is not well-defined; the script saves the
  raw scores (and descriptive stats) for downstream FPR@TPR-style analysis.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import torch.nn as nn

from paname.config import _OUTPUT_PATH
from paname.extraction_techniques.mia.lira import LiRA
from paname.extraction_techniques.mia.rmia import RMIA
from paname.extraction_techniques.mia.shadow_models.local_model import LocalModelShadowModelPool
from paname.io.torch import make_dataloader_torch
from paname.signal_extraction.model_wrappers.torch_classifier import TorchClassifierWrapper
from use_cases.resnet_lira_helpers import (
    AUDIT_BATCH_SIZE,
    CIFAR_CONFIGS,
    DEFAULT_SHADOW_COUNT,
    build_resnet_lira_use_case,
    load_resampling_details,
    load_resnet18_checkpoint,
    make_eval_transform,
    shadow_checkpoint_path,
    shadow_dir,
    target_checkpoint_path,
)


logger = logging.getLogger(name="paname")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Online (transductive) LiRA/RMIA on the WS2 shadow pool.")
    parser.add_argument("--dataset", required=True, choices=sorted(CIFAR_CONFIGS), help="cifar10 or cifar100")
    parser.add_argument("--mia", required=True, choices=["LiRA", "RMIA"], help="Attack to run in online mode.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory (default: <user-data>/paname/output/ws2/<dataset>).",
    )
    return parser.parse_args()


def _main() -> None:
    args = _parse_args()
    use_case = build_resnet_lira_use_case(args.dataset)  # for the shared dataset/dataloader plumbing
    cfg = CIFAR_CONFIGS[args.dataset]
    n_classes = cfg["num_classes"]
    out_dir = shadow_dir(args.dataset)

    model_wrapper = TorchClassifierWrapper(
        load_resnet18_checkpoint(target_checkpoint_path(args.dataset), n_classes),
        criterion=nn.CrossEntropyLoss(reduction="none"),
    )
    shadow_pool = LocalModelShadowModelPool(
        resampling_details=load_resampling_details(args.dataset, from_dir=out_dir),
        model_paths=[shadow_checkpoint_path(args.dataset, i) for i in range(DEFAULT_SHADOW_COUNT)],
        model_loader=lambda p: load_resnet18_checkpoint(p, n_classes),
        model_wrapper=lambda m: TorchClassifierWrapper(m, criterion=nn.CrossEntropyLoss(reduction="none")),
    )

    # Population dataset == the exact shadow-training population (same order).
    population_dataset = use_case.calibration_dataset_factory()
    dataloader_builder = make_dataloader_torch(
        batch_size=AUDIT_BATCH_SIZE,
        transform=make_eval_transform(cfg["mean"], cfg["std"]),
    )

    mia_cls = LiRA if args.mia == "LiRA" else RMIA
    mia = mia_cls(model_wrapper, shadow_pool, online=True)
    scores = mia.fit_compute_mia_score(population_dataset, dataloader_builder)

    out_dir = args.output or (_OUTPUT_PATH / "ws2" / args.dataset)
    out_dir.mkdir(parents=True, exist_ok=True)
    scores_path = out_dir / f"{args.mia}_online_scores.npy"
    np.save(scores_path, np.asarray(scores))
    logger.info("Saved %d online %s scores to %s", len(scores), args.mia, scores_path)
    logger.info("mean=%.4f std=%.4f min=%.4f max=%.4f", np.mean(scores), np.std(scores), np.min(scores), np.max(scores))


if __name__ == "__main__":
    _main()
