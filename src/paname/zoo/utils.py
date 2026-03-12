"""
Utilities for building auditing scenarios from datasets.

Handles two common patterns:

- Single-pool datasets (make_classification, custom data): split into members/non-members
- Pre-split datasets (torchvision, HuggingFace): train pool + optional test split
"""

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from torch.utils.data import Subset, ConcatDataset


@dataclass
class AuditSplit:
    """Tracks the provenance of members and non-members for MIA auditing.

    Members are a subset of dataset_train that the target model was trained on.
    Non-members are the remaining samples from dataset_train (held-out, same distribution).
    dataset_test, if present, provides additional ID non-members from a canonical test split.

    Note: OOD non-members are out of scope here — that's a user-level concern.
    """

    dataset_train: Any  # full training pool (torch Dataset or array-like)
    member_idx: np.ndarray  # indices into dataset_train used for training
    non_member_idx: np.ndarray  # held-out indices into dataset_train
    dataset_test: Optional[Any] = None  # canonical test split, if it exists

    @property
    def n_members(self) -> int:
        return len(self.member_idx)

    @property
    def n_non_members(self) -> int:
        return len(self.non_member_idx)

    @property
    def n_test(self) -> int:
        if self.dataset_test is None:
            return 0
        return len(self.dataset_test)

    def as_audit_dataset(self, include_test_split: bool = False) -> tuple[Any, np.ndarray]:
        """
        Build a (dataset, I_audit) pair for auditing.

        Default: members + held-out non-members from the train pool.
        With include_test_split=True: appends test-split samples as additional
        non-members (still ID, just from the canonical held-out set).

        Returns
        -------
        dataset : ConcatDataset
        Concatenation of member and non-member subsets.
        I_audit : np.ndarray of bool
        True for members, False for non-members.
        """
        members = Subset(self.dataset_train, self.member_idx.tolist())
        non_members = Subset(self.dataset_train, self.non_member_idx.tolist())

        parts = [members, non_members]
        counts = [self.n_members, self.n_non_members]

        if include_test_split:
            if self.dataset_test is None:
                raise ValueError(
                    "No test split available for this entry. " "Use include_test_split=False or provide a dataset_test."
                )
            parts.append(self.dataset_test)
            counts.append(self.n_test)

        dataset = ConcatDataset(parts)
        I_audit = np.concatenate([np.ones(counts[0], dtype=bool), np.zeros(sum(counts[1:]), dtype=bool)])
        return dataset, I_audit

    def get_train_subset(self) -> Any:
        """Return the member subset (what the model was trained on)."""
        return Subset(self.dataset_train, self.member_idx.tolist())


# —————————————————————————

# Helpers to build AuditSplit from common data sources

# —————————————————————————


def split_single_pool(
    dataset: Any,
    n_total: int,
    member_ratio: float = 0.5,
    seed: int = 42,
) -> AuditSplit:
    """
    Split a single dataset into members and non-members.

    ```
    Use for: make_classification, make_moons, any single-pool dataset
    where there is no pre-existing train/test separation.

    Parameters
    ----------
    dataset : Dataset or array-like
    The full data pool.
    n_total : int
    Total number of samples in the dataset.
    member_ratio : float
    Fraction of samples to assign as members.
    seed : int
    Random seed for reproducible splits.

    Returns
    -------
    AuditSplit with dataset_test=None (no canonical test split).
    """

    rng = np.random.RandomState(seed)
    idx = rng.permutation(n_total)
    n_members = int(n_total * member_ratio)

    return AuditSplit(
        dataset_train=dataset,
        member_idx=idx[:n_members],
        non_member_idx=idx[n_members:],
        dataset_test=None,
    )


def split_train_test_pool(
    dataset_train: Any,
    n_train: int,
    dataset_test: Any,
    member_ratio: float = 0.5,
    seed: int = 42,
) -> AuditSplit:
    """
    Split a pre-separated train/test dataset pair.

    ```
    Use for: torchvision datasets (CIFAR10, MNIST, ...) or any source
    that already provides a canonical train/test separation.

    The train pool is split into members and held-out non-members.
    The test split is kept as an additional source of non-members.

    Parameters
    ----------
    dataset_train : Dataset
    The training split (e.g. CIFAR10(train=True)).
    n_train : int
    Number of samples in dataset_train.
    dataset_test : Dataset
    The test split (e.g. CIFAR10(train=False)).
    member_ratio : float
    Fraction of train samples to assign as members.
    seed : int
    Random seed for reproducible splits.

    Returns
    -------
    AuditSplit with both train-held-out and test-split non-members available.
    """
    rng = np.random.RandomState(seed)
    idx = rng.permutation(n_train)
    n_members = int(n_train * member_ratio)

    return AuditSplit(
        dataset_train=dataset_train,
        member_idx=idx[:n_members],
        non_member_idx=idx[n_members:],
        dataset_test=dataset_test,
    )
