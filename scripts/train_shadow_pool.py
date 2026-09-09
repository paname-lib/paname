# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""One-shot ResNet-18 training for the WS2 LiRA / RMIA shadow pool.

WS2 runs 11 trainings per dataset (1 target + 10 shadows) in waves of 4 GPUs.
This script trains a single model per process; launch one process per model
with `CUDA_VISIBLE_DEVICES` pinning the GPU, as described in the ticket:

    for i in $(seq 0 10); do
      kind=$([ "$i" -eq 0 ] && echo target || echo shadow)
      ( CUDA_VISIBLE_DEVICES=$((i % 4)) uv run python scripts/train_shadow_pool.py \\
          --dataset cifar10 --kind "$kind" --index "$i" \\
          --out "$XDG_CACHE_HOME/paname-cache/shadows_cifar10" ) &
      [ $(( (i + 1) % 4 )) -eq 0 ] && wait
    done

Every process loads the full 50k training split, selects the samples for its
role (full set for the target, `resampling_indices_strict_half(...)[index]` for
shadows — the same seed as the pool build), trains a re-headed ResNet-18 and
persists:
  - ``target.pth`` / ``shadow_{i}.pth`` (bare ``state_dict`` on CPU),
  - ``resampling_details.json`` (membership masks + seed), written idempotently
    by every process since the masks are a deterministic function of the seed.

Note: the SGD / augmentation schedule below is a faithful, performant default.
Per WS2 the exact values are pinned at the pre-flight gate — override them with
the CLI flags rather than editing the file.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

from paname.utils.resampling import resampling_indices_strict_half
from use_cases.resnet_lira_helpers import (
    CIFAR_CONFIGS,
    DEFAULT_RESAMPLING_SEED,
    DEFAULT_SHADOW_COUNT,
    build_resnet18,
    load_cifar,
    make_train_transform,
    save_resampling_details,
    shadow_dir,
)


logger = logging.getLogger(name="paname")


def _device(value: str | None) -> torch.device:
    if value is None or value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def _train(
    model: nn.Module,
    dataloader: DataLoader,
    *,
    epochs: int,
    lr: float,
    momentum: float,
    weight_decay: float,
    device: torch.device,
    seed: int,
) -> None:
    """Train ``model`` on ``dataloader`` with SGD + cosine LR schedule."""
    torch.manual_seed(seed)
    model.to(device)
    model.train()

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    steps_per_epoch = len(dataloader)
    for epoch in range(epochs):
        running_loss = 0.0
        for step, (images, labels) in enumerate(dataloader):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            if step % 50 == 0:
                logger.info("epoch %d/%d step %d/%d loss %.4f", epoch + 1, epochs, step, steps_per_epoch, loss.item())
        scheduler.step()
        lr_now = scheduler.get_last_lr()[0]
        logger.info(
            "epoch %d/%d done, avg loss %.4f, lr %.5f",
            epoch + 1,
            epochs,
            running_loss / steps_per_epoch,
            lr_now,
        )


def _build_subset_indices(dataset: str, kind: str, index: int, n_shadow: int, seed: int) -> list[int]:
    """Return the population indices this process must train on."""
    n_pop = CIFAR_CONFIGS[dataset]["n_train"]
    if kind == "target":
        return list(range(n_pop))
    if kind == "shadow":
        indices_list = resampling_indices_strict_half(n_shadow, n_pop, seed=seed)
        return indices_list[index]
    raise argparse.ArgumentTypeError(f"Unknown --kind {kind!r} (expected 'target' or 'shadow').")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train one ResNet-18 for the WS2 LiRA/RMIA shadow pool.")
    parser.add_argument("--dataset", required=True, choices=sorted(CIFAR_CONFIGS), help="cifar10 or cifar100")
    parser.add_argument("--kind", required=True, choices=["target", "shadow"], help="role of this process")
    parser.add_argument("--index", type=int, required=True, help="model index (0 for target, 1..n_shadow for shadows)")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory (default: <cache>/shadows_<dataset>, aligned with the use cases).",
    )
    parser.add_argument("--n-shadow", type=int, default=DEFAULT_SHADOW_COUNT, help="Number of shadow models (even).")
    parser.add_argument("--seed", type=int, default=DEFAULT_RESAMPLING_SEED, help="Resampling seed (pinned).")
    parser.add_argument("--device", default=None, help="torch device (auto|cpu|cuda...), default auto.")
    # Training schedule — pinned at the WS2 pre-flight gate.
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--batch-size", type=int, default=128)
    return parser.parse_args()


def _main() -> None:
    args = _parse_args()
    device = _device(args.device)
    out_dir = args.out or shadow_dir(args.dataset)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = CIFAR_CONFIGS[args.dataset]
    logger.info("Training %s %s id=%d on %s, out=%s", args.dataset, args.kind, args.index, device, out_dir)

    # Full 50k raw split, natural ordering (matched by the use-case population dataset).
    full_dataset = load_cifar(args.dataset, train=True)
    # Augmentation: assigned on the underlying torchvision dataset so `Subset`
    # iteration below applies it (CIFAR applies `self.transform` on access).
    full_dataset.transform = make_train_transform(cfg["mean"], cfg["std"])
    indices = _build_subset_indices(args.dataset, args.kind, args.index, args.n_shadow, args.seed)

    dataset = Subset(full_dataset, indices)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        drop_last=False,
    )

    model = build_resnet18(cfg["num_classes"])
    _train(
        model,
        dataloader,
        epochs=args.epochs,
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        device=device,
        seed=args.seed,
    )

    # Persist checkpoint (bare state_dict, CPU) with a role-consistent name.
    model = model.cpu()
    checkpoint_name = "target.pth" if args.kind == "target" else f"shadow_{args.index}.pth"
    checkpoint_path = out_dir / checkpoint_name
    torch.save(model.state_dict(), checkpoint_path)
    logger.info("Saved checkpoint to %s", checkpoint_path)

    # Every process persists the (identical) resampling details.
    save_resampling_details(args.dataset, args.seed, args.n_shadow, out_dir=out_dir)


if __name__ == "__main__":
    _main()
