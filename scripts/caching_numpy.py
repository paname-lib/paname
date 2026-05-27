"""
Signal cache for paname (v0.1).

Stores MIA signals on disk as .npz files. Each entry bundles the signal array
together with metadata (panam version, dtype, length, timestamp) inside a
single .npz so writes are atomic.

Invariant
---------
Cached signals are aligned positionally with the full, unshuffled dataset.
Signal extraction must iterate the dataset in canonical order with no
shuffling, no subset selection, and no filtering. Row i of a cached signal
corresponds to sample i of the dataset.
"""

from __future__ import annotations

import json
import logging
import os
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version as _pkg_version
from pathlib import Path
from typing import Protocol

import numpy as np


logger = logging.getLogger(__name__)


_PANAME_VERSION = _pkg_version("paname")


# ------------------- Key ------------------- #

# Filesystem-safe fingerprint characters: alphanumerics + a small set of
# separators that don't conflict with our "__" key separator or path semantics.
_FP_PATTERN = re.compile(r"^[A-Za-z0-9._@\-]+$")
_FP_MAX_LEN = 128


def _validate_fingerprint(name: str, value: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    if len(value) > _FP_MAX_LEN:
        raise ValueError(f"{name} exceeds {_FP_MAX_LEN} chars: {value!r}")
    if not _FP_PATTERN.fullmatch(value):
        raise ValueError(f"{name} contains disallowed characters: {value!r}. " f"Allowed: alphanumerics and . _ @ -")


@dataclass(frozen=True)
class SignalCachingKey:
    """Identity of a cached signal: (signal, model, dataset).

    each fingerpring must be alphanumerics or ``.``, ``_``, ``@``, ``-``.
    Saved on disk as ``{model_fp}__{signal}__{dataset_fp}.npz``.
    """

    signal: str
    model_fp: str
    dataset_fp: str

    def __post_init__(self) -> None:
        _validate_fingerprint("signal", self.signal)
        _validate_fingerprint("model_fp", self.model_fp)
        _validate_fingerprint("dataset_fp", self.dataset_fp)

    def filename(self) -> str:
        return f"{self.model_fp}__{self.signal}__{self.dataset_fp}.npz"


# ------------------- Errors ------------------- #


class CacheVersionMismatch(RuntimeError):
    """Raised when a cache entry was written by a different paname version."""


# ------------------- Protocol ------------------- #

#TODO delete cache that is too old ? Or command that show to user which size and where it is ?
class SignalCacheBackend(Protocol):
    """Protocol saving and loading MIA signals.

    Missing entries raise ``KeyError``.
    Paname version-mismatched entries raise :class:`CacheVersionMismatch`.

    We split serializing between :
        - tensor signals
        - sequence signals
    """

    def save_tensor(self, key: SignalCachingKey, signal: np.ndarray) -> None: ...
    def load_tensor(self, key: SignalCachingKey) -> np.ndarray: ...
    def save_sequence(self, key: SignalCachingKey, arrays: list[np.ndarray], dtype: np.dtype) -> None: ...
    def load_sequence(self, key: SignalCachingKey) -> list[np.ndarray]: ...
    def has(self, key: SignalCachingKey, expected_len: int | None = None) -> bool: ...


# ------------------- Numpy implementation ------------------- #


class NumpyCacheBackend:
    """Disk-backed cache using ``.npz`` files, one file per :class:`SignalCachingKey`.

    Each file contains:
      - ``data`` (and ``offsets`` for sequences) — the array(s).
      - ``_metadata`` — a JSON-encoded blob with paname_version, dtype, length,
        kind ("tensor" or "sequence"), and created_at.

    Writes are atomic: written to a unique tmp path, then ``Path.replace``'d
    into place.
    """

    _METADATA_KEY = "_metadata"

    def __init__(self, root_dir: Path | str):
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)

    # --- paths --- #

    def _path(self, key: SignalCachingKey) -> Path:
        return self.root_dir / key.filename()

    def _tmp_path(self, path: Path) -> Path:
        """TODO"""
        # PID + uuid: safe across processes writing the same key concurrently
        # (last-writer-wins, but no partial writes). The tmp name still ends
        # in `.npz` so np.savez doesn't append a second extension behind us.
        suffix = f".tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}.npz"
        return path.with_name(path.stem + suffix)

    # --- metadata & checks --- #

    @staticmethod
    def _build_metadata(signal_type: str, dtype: np.dtype, length: int) -> np.ndarray:
        # TODO rather signal_type is really a Signal (following dedicated issue)
        """Signal metadata stored alongside the array(s) in the same .npz."""
        meta = {
            "paname_version": _PANAME_VERSION,
            "signal_type": signal_type,
            "dtype": str(dtype),
            "length": int(length),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        return np.array(json.dumps(meta).encode("utf-8"))

    @staticmethod
    def _read_metadata(z: np.lib.npyio.NpzFile) -> dict:
        """get metadata dict from a loaded .npz file if it exists."""
        if NumpyCacheBackend._METADATA_KEY not in z.files:
            raise CacheVersionMismatch(
                "Cache entry has no metadata; written by an unknown version. " "Delete and regenerate."
            )
        raw = z[NumpyCacheBackend._METADATA_KEY].item()
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        return json.loads(raw)

    @staticmethod
    def _check_version(metadata: dict) -> None:
        cached = metadata.get("paname_version")
        if cached != _PANAME_VERSION:
            raise CacheVersionMismatch(
                f"Cache entry written by paname {cached}, current is " f"{_PANAME_VERSION}. Delete and regenerate."
            )

    # --- tensor serialization --- #

    def save_tensor(self, key: SignalCachingKey, signal: np.ndarray) -> None:
        if not isinstance(signal, np.ndarray):
            raise TypeError(f"signal must be np.ndarray, got {type(signal)}")
        if signal.ndim == 0:
            raise ValueError("signal must have at least one dimension")

        path = self._path(key)
        tmp = self._tmp_path(path)
        metadata = self._build_metadata(signal_type="tensor", dtype=signal.dtype, length=signal.shape[0])
        np.savez(tmp, data=signal, **{self._METADATA_KEY: metadata})
        tmp.replace(path)

    def load_tensor(self, key: SignalCachingKey) -> np.ndarray:
        path = self._path(key)
        if not path.exists():
            raise KeyError(key)
        with np.load(path, allow_pickle=False) as z:
            metadata = self._read_metadata(z)
            self._check_version(metadata)
            if metadata.get("signal_type") != "tensor":
                raise ValueError(
                    f"Entry {key.filename()} is signal_type={metadata.get('signal_type')}, "
                    f"expected 'tensor'. Use load_sequence instead."
                )
            return z["data"].copy()

    # --- sequence --- #

    def save_sequence(self, key: SignalCachingKey, arrays: list[np.ndarray], dtype: np.dtype) -> None:
        if not isinstance(arrays, list):
            raise TypeError(f"arrays must be a list, got {type(arrays)!r}")

        dtype = np.dtype(dtype)
        path = self._path(key)
        tmp = self._tmp_path(path)

        if len(arrays) == 0:
            logger.warning(
                "save_sequence called with an empty list for key=%s; " "storing a zero-length entry.",
                key.filename(),
            )
            flat = np.empty(0, dtype=dtype)
            offsets = np.array([0], dtype=np.int64)
        else:
            # concat and keep the offsets to split at loading time.
            flat = np.concatenate([np.asarray(a, dtype=dtype) for a in arrays])
            offsets = np.cumsum([0] + [len(a) for a in arrays]).astype(np.int64)

        metadata = self._build_metadata(signal_type="sequence", dtype=dtype, length=len(arrays))
        np.savez(tmp, data=flat, offsets=offsets, **{self._METADATA_KEY: metadata})
        tmp.replace(path)

    def load_sequence(self, key: SignalCachingKey) -> list[np.ndarray]:
        path = self._path(key)
        if not path.exists():
            raise KeyError(key)
        with np.load(path, allow_pickle=False) as z:
            metadata = self._read_metadata(z)
            self._check_version(metadata)
            if metadata.get("signal_type") != "sequence":
                raise ValueError(
                    f"Entry {key.filename()} is signal_type={metadata.get('signal_type')}, "
                    f"expected 'sequence'. Use load_tensor instead."
                )
            flat = z["data"]
            offsets = z["offsets"]
            return [flat[offsets[i] : offsets[i + 1]].copy() for i in range(len(offsets) - 1)]

    # --- Check existence of cache according to keys --- #

    def has(self, key: SignalCachingKey, expected_len: int | None = None) -> bool:
        """Add an optional length to check also that length match."""
        path = self._path(key)
        if not path.exists():
            return False
        try:
            with np.load(path, allow_pickle=False) as z:
                metadata = self._read_metadata(z)
                self._check_version(metadata)
        except (CacheVersionMismatch, ValueError, OSError, KeyError):
            return False
        if expected_len is not None and metadata.get("length") != expected_len:
            return False
        return True


if __name__ == "__main__":
    import tempfile

    logging.basicConfig(level=logging.INFO)

    with tempfile.TemporaryDirectory() as tmpdir:
        cache: SignalCacheBackend = NumpyCacheBackend(root_dir=tmpdir)

        N = 4

        # Tensor round-trip
        tensor_key = SignalCachingKey(signal="loss", model_fp="target", dataset_fp="audit")
        target_loss = np.random.normal(size=(N, 1))
        cache.save_tensor(tensor_key, target_loss)
        loaded = cache.load_tensor(tensor_key)
        assert np.allclose(loaded, target_loss)
        print("tensor load/save match")

        # Sequence round-trip
        seq_key = SignalCachingKey(signal="causallogprobs", model_fp="target", dataset_fp="audit")
        seq = [np.random.normal(size=np.random.randint(2, 5)) for _ in range(N)]
        cache.save_sequence(seq_key, seq, dtype=np.float64)
        loaded_seq = cache.load_sequence(seq_key)
        assert len(loaded_seq) == len(seq)
        for a, b in zip(loaded_seq, seq):
            assert np.allclose(a, b)
        print("sequence load/save match")

        # has()
        assert cache.has(tensor_key)
        assert cache.has(tensor_key, expected_len=N)
        assert not cache.has(tensor_key, expected_len=N + 1)
        missing = SignalCachingKey(signal="loss", model_fp="shadow_0", dataset_fp="audit")
        assert not cache.has(missing)
        print("has() works")

        # KeyError on missing
        try:
            cache.load_tensor(missing)
        except KeyError:
            print("KeyError on missing OK")

        # Empty sequence warns + round-trips
        empty_key = SignalCachingKey(signal="loss", model_fp="target", dataset_fp="empty")
        cache.save_sequence(empty_key, [], dtype=np.float32)
        assert cache.load_sequence(empty_key) == []
        print("empty sequence OK")

        # Bad fingerprint rejected
        try:
            SignalCachingKey(signal="loss", model_fp="../etc/passwd", dataset_fp="audit")
        except ValueError:
            print("path traversal rejected OK")
