# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Derived configuration dataclasses for extraction objects.

Every extraction object (MIA, reconstruction, discoverable-extraction) exposes
its CLI-tunable constructor defaults through the :meth:`Configurable._get_config`
classmethod, which returns a dataclass describing those sensible defaults. For
the simple case the dataclass is derived automatically from the constructor
signature (see :func:`_derive_config`); an object that needs custom control can
override :meth:`Configurable._get_config` to return a hand-written dataclass.

The constructor is the single source of truth: each *scalar* constructor
parameter with a default value becomes a dataclass field defaulting to the same
value. Runtime-injected dependencies (model wrappers, shadow pools, extractors,
evaluators, ...) are either default-less or object-typed, and are therefore
excluded automatically.
"""

import inspect
import re
import types
from collections.abc import Mapping
from dataclasses import field, make_dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal, TypeVar, Union, get_args, get_origin, get_type_hints

import numpy as np


#: Concrete types treated as scalar, CLI-tunable configuration values, as opposed
#: to object-typed runtime dependencies. ``None`` is included so ``T | None``
#: (an optional scalar) counts as scalar too.
_SCALAR_TYPES: tuple[type, ...] = (int, float, bool, str, Path, type(None), np.integer, np.floating, np.bool_)


def config_group_name(registry_key: str) -> str:
    """Lowercase a registry key into a valid-identifier config group name.

    Camel-case boundaries (``NoiseLabelOnly``) become underscores and any
    run of non-alphanumeric characters is folded into a single underscore, so
    the result is always usable as a dataclass field name. Tyro renders the
    underscores back into kebab-case for CLI flags (``noise_label_only`` shows
    up as ``--configs.noise-label-only.*``).

    Note the acronym edge case ``LiRA`` deliberately splits to ``li_ra``: the
    derivation is a pure slug, with no hand-written exceptions.
    """
    # Split camel-case boundaries, then normalise separators and case.
    split = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", registry_key)
    return re.sub(r"[^A-Za-z0-9]+", "_", split).strip("_").lower()


def _is_scalar(annotation: Any) -> bool:
    """Return whether ``annotation`` denotes a scalar, CLI-tunable value.

    Scalar types (or unions / optionals thereof, and ``Literal``) are kept;
    object-typed runtime dependencies (protocols, wrappers, pools, extractors)
    are excluded.
    """
    origin = get_origin(annotation)
    args = get_args(annotation)
    if args and origin in (types.UnionType, Union):
        return all(_is_scalar(arg) for arg in args)
    if args:
        return origin is Literal
    return isinstance(annotation, type) and issubclass(annotation, _SCALAR_TYPES)


def _derive_config(cls: type) -> type | None:
    """Derive a ``Config`` dataclass from ``cls``'s constructor.

    Every constructor parameter with a default value and a scalar type becomes a
    dataclass field defaulting to the same value. Returns ``None`` when ``cls``
    exposes no tunable constructor parameter.
    """
    try:
        init_hints = {name: annotation for name, annotation in get_type_hints(cls.__init__).items() if name != "return"}
    except (NameError, TypeError):
        # An annotation could not be resolved (e.g. postponed or TYPE_CHECKING-only).
        # Fall back to the raw signature annotation, which is then treated as
        # non-scalar, so the parameter is simply excluded.
        init_hints = {}

    decls: list[tuple[str, Any, Any]] = []
    for name, param in inspect.signature(cls.__init__).parameters.items():
        if name == "self":
            continue
        if param.default is inspect.Parameter.empty:
            continue
        annotation = init_hints.get(name, param.annotation)
        if isinstance(annotation, str) or not _is_scalar(annotation):
            continue
        # Scalar defaults are immutable, so they can be used directly as dataclass
        # defaults without a default_factory.
        decls.append((name, annotation, param.default))
    if not decls:
        return None
    return make_dataclass(f"{cls.__name__}Config", decls)


class Configurable:
    """Give an extraction object a CLI-tunable ``Config`` dataclass.

    :meth:`_get_config` returns the object's ``Config`` dataclass holding its
    sensible constructor defaults, derived automatically from the constructor
    signature (see :func:`_derive_config`) and cached per class. An object that
    needs custom control overrides this method and returns a hand-written
    dataclass; the manual class always wins.
    """

    #: Per-class cache of the derived ``Config`` dataclass (``None`` when the
    #: class exposes no tunable constructor parameter).
    _config_cache: ClassVar[dict[type, type[Any] | None]] = {}

    @classmethod
    def _get_config(cls) -> type | None:
        """Return the object's ``Config`` dataclass, or ``None`` if not tunable.

        The dataclass is derived from the constructor and cached on first call.
        Override this in a subclass to return a hand-written dataclass instead.
        """
        if cls not in cls._config_cache:
            cls._config_cache[cls] = _derive_config(cls)
        return cls._config_cache[cls]


_RegistryKey = TypeVar("_RegistryKey", bound=str)


def build_config_container(
    registry: Mapping[_RegistryKey, tuple[type[Configurable], Any]],
    container_name: str,
) -> tuple[dict[str, str], type[Any]]:
    """Build the ``--configs`` container for a techniques registry.

    Given a ``*_REGISTRY`` mapping technique names to ``(class, kwargs)``, return
    a pair ``(name_to_group, Configs)`` where ``name_to_group`` maps each tunable
    technique to its group field name and ``Configs`` is a dataclass bundling
    every tunable technique's derived ``Config`` (see :meth:`Configurable._get_config`).
    Group names are slugged from the registry keys (see :func:`config_group_name`),
    so ``Min-k-prob`` shows up as ``--configs.min-k-prob.*``. Techniques without a
    tunable config are omitted.
    """
    group_names: dict[str, str] = {}
    fields: list[tuple[str, type, Any]] = []
    for name, (obj_class, _kwargs) in registry.items():
        cfg = obj_class._get_config()  # pylint: disable=protected-access
        if cfg is None:
            continue
        group = config_group_name(name)
        group_names[name] = group
        fields.append((group, cfg, field(default_factory=cfg)))  # pylint: disable=invalid-field-call
    return group_names, make_dataclass(container_name, fields)
