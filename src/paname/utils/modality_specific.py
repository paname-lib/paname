# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Modality-specific utils functions."""

import zlib


def get_zlib_entropy(text_list: list[str]) -> list[int]:
    """Compute zlib entropy for each sequence in the input batch.

    Parameters
    ----------

    text_list : list[str]
        Input batch made of text

    Returns
    -------

    zlib_entropies : list[int]
        zlib entropy for each individual text sequence in the input batch.
    """

    def compute_entropy(s: str) -> int:
        return len(zlib.compress(s.encode("utf-8")))

    return [compute_entropy(t) for t in text_list]
