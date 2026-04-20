# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Loader for the MIMIR benchmark (`iamgroot42/mimir`).

MIMIR packages The Pile into member / non-member splits pre-filtered by
n-gram overlap, which is the standard convention for evaluating MIA on
Pythia-family models. See Duan et al., 2024 — "Do Membership Inference
Attacks Work on Large Language Models?".
"""

from datasets import concatenate_datasets, load_dataset

from paname.io.dataset import MIADataset


MIMIR_REPO = "iamgroot42/mimir"

# Subsets present in the HF repo as of April 2026.
MIMIR_SUBSETS = (
    "arxiv",
    "dm_mathematics",
    "github",
    "hackernews",
    "pile_cc",
    "pubmed_central",
    "wikipedia_(en)",
    "full_pile",
)


def load_mimir_split(
    subset: str = "pile_cc",
    split: str = "ngram_13_0.8",
    n_samples: int | None = None,
    seed: int = 42,
    cache_dir: str | None = None,
) -> MIADataset:
    """Load a MIMIR subset as a paname `MIADataset`.

    The HF repo exposes one config per `subset`, each containing two splits:
    `<split>` (members, drawn from The Pile training data) and
    `<split>_nonmember` (non-members, held-out). The two are concatenated into
    a single dataset with a `membership` column (1 = member, 0 = non-member).

    Parameters
    ----------
    subset : str
        MIMIR subset name — see `MIMIR_SUBSETS`.
    split : str
        Filter level (n-gram overlap threshold). `ngram_13_0.8` is the default
        used in the MIMIR paper.
    n_samples : int, optional
        If set, truncate each of members / non-members to this many rows.
    seed : int
        Shuffle seed applied before truncation when `n_samples` is set.
    cache_dir : str, optional
        Forwarded to `datasets.load_dataset`.
    """
    members = load_dataset(MIMIR_REPO, subset, split=split, cache_dir=cache_dir)
    non_members = load_dataset(MIMIR_REPO, subset, split=f"{split}_nonmember", cache_dir=cache_dir)

    if n_samples is not None:
        members = members.shuffle(seed=seed).select(range(min(n_samples, len(members))))
        non_members = non_members.shuffle(seed=seed).select(range(min(n_samples, len(non_members))))

    members = members.map(lambda _: {"membership": 1})
    non_members = non_members.map(lambda _: {"membership": 0})
    return MIADataset(concatenate_datasets([members, non_members]))
