# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""
By anaology with Sklean.
NOTE: Do we want to inherit directly from sklearn and thus use directly sklearn utils ?
"""

from sklearn.exceptions import NotFittedError  # Or use a native Paname one ?

from paname.utils.tags import get_tags


def _is_mia_fitted(estimator, attributes=None, all_or_any=all):
    """Determine if an estimator is fitted
    NOTE: From scikit-learn, paname_is_fitted instead
    """

    if attributes is not None:
        if not isinstance(attributes, (list, tuple)):
            attributes = [attributes]
        return all_or_any([hasattr(estimator, attr) for attr in attributes])

    if hasattr(estimator, "__paname_is_fitted__"):
        return estimator.__paname_is_fitted__()

    fitted_attrs = [v for v in vars(estimator) if v.endswith("_") and not v.startswith("__")]
    return len(fitted_attrs) > 0


def check_is_mia_fitted(mia, attributes=None, *, msg=None, all_or_any=all):
    """Perform is_fitted validation for estimator."""

    if msg is None:
        msg = (
            "This %(name)s instance is not fitted yet. Call 'fit' with "
            "appropriate arguments before using this estimator."
        )

    if not hasattr(mia, "fit_mia"):
        raise TypeError("%s is not an estimator instance." % (mia))

    tags = get_tags(mia)

    if not tags.requires_fit and attributes is None:
        return

    if not _is_mia_fitted(mia, attributes, all_or_any):
        raise NotFittedError(msg % {"name": type(mia).__name__})
