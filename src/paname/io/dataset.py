# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from functools import wraps
from typing import Any, Callable, Iterable, Optional, Protocol, Union

import datasets


class MIADataset:

    REQUIRED_COLUMN = "membership"

    def __init__(self, ds: datasets.Dataset):
        if not isinstance(ds, datasets.Dataset):
            raise TypeError("ds must be a datasets.Dataset")
        self._ds = ds
        self._ensure_column()

    def _ensure_column(self) -> None:
        if self.REQUIRED_COLUMN not in self._ds.column_names:
            raise KeyError("Dataset has no 'membership' feature.")
        # TODO: type error if not a boolean

    @property
    def dataset(self) -> datasets.Dataset:
        return self._ds

    def __getattr__(self, name: str):
        # when attribute is a callable method that returns a Dataset, we wrap the result
        attr = getattr(self._ds, name)
        if callable(attr):

            @wraps(attr)
            def _wrapped(*args, **kwargs):
                result = attr(*args, **kwargs)
                # if the result is a datasets.Dataset, rewrap
                if isinstance(result, datasets.Dataset):
                    return MIADataset(result)
                return result

            return _wrapped
        else:
            return attr

    # constructors
    @classmethod
    def from_dict(cls, mapping: dict) -> "MIADataset":
        return cls(datasets.Dataset.from_dict(mapping=mapping))

    # supported functionalities
    def map(self, *args, **kwargs):
        ds2 = self._ds.map(*args, **kwargs)
        return MIADataset(ds2)

    def select(self, *args, **kwargs):
        ds2 = self._ds.select(*args, **kwargs)
        return MIADataset(ds2)

    # methods to behave like wrapped dataset
    def __len__(self):
        return len(self._ds)

    def __getitem__(self, item):
        return self._ds[item]

    def with_format(self, str):
        return self.__class__(self._ds.with_format(str))

    def with_transform(
        self,
        transform: Optional[Callable],
        columns: Optional[list] = None,
        output_all_columns: bool = False,
    ):
        return self.__class__(self._ds.with_transform(transform, columns, output_all_columns))

    def select_columns(self, column_names: Union[str, list[str]], new_fingerprint: Optional[str] = None):
        return self._ds.select_columns(column_names, new_fingerprint)


class DataloaderBuilder(Protocol):
    def __call__(self, dataset: MIADataset) -> Iterable[Any]: ...
