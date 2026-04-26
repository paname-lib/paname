# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Signal-aware collate function for `DataLoader`.

The default torch collator stacks every column with `torch.stack`, which
fails on the ragged float lists produced by signal precompute (e.g.
`token_logprobs` from :class:`paname.signal_extraction.extractors.TokenLogprobsExtractor`).
This collator passes ragged columns through as a list of arrays and
delegates the rest to :func:`torch.utils.data.default_collate`.
"""

from __future__ import annotations

import numpy as np
from torch.utils.data._utils.collate import default_collate


def _is_ragged_float_column(values: list) -> bool:
    """A column of variable-length numeric sequences."""
    if not values or not isinstance(values[0], (list, np.ndarray)):
        return False
    if isinstance(values[0], np.ndarray) and values[0].dtype.kind not in ("f", "i"):
        return False
    if isinstance(values[0], list) and values[0] and not isinstance(values[0][0], (int, float)):
        return False
    first_len = len(values[0])
    return any(len(v) != first_len for v in values)


def signal_aware_collate(samples: list[dict]) -> dict:
    """Default-collate scalar columns; pass ragged signal columns through as `list[np.ndarray]`."""
    if not samples:
        return {}
    keys = samples[0].keys()
    out: dict = {}
    for k in keys:
        values = [s[k] for s in samples]
        if _is_ragged_float_column(values):
            out[k] = [np.asarray(v, dtype=np.float32) for v in values]
        else:
            out[k] = default_collate(values)
    return out
