# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Single source of truth for resolving torch device strings into ``torch.device``."""

from collections.abc import Iterator
from typing import Any, Protocol

import torch
import torch.nn as nn


class PlaceableModule(Protocol):
    """Structural interface for objects whose parameters can be placed on a torch device.

    Satisfied by ``torch.nn.Module``. Note that diffusers ``DiffusionPipeline``
    does **not** satisfy it: its ``parameters`` member is a config-dict
    property, so pipelines are placed with ``pipeline.to(device)`` directly.
    """

    def parameters(self) -> Iterator[nn.Parameter]:
        """Yield the object's parameters."""
        raise NotImplementedError

    def to(self, *args: Any, **kwargs: Any) -> Any:
        """Move the object's parameters and buffers to a device."""
        raise NotImplementedError


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    """Resolve a ``device`` argument into a concrete :class:`torch.device`.

    ``"auto"`` selects the best available accelerator in this order:

    1. **CUDA** when available (:func:`torch.cuda.is_available`);
    2. **MPS** (Apple Silicon) when available (:func:`torch.backends.mps.is_available`);
    3. **CPU** fallback.

    Any explicit device (string or :class:`torch.device`) is returned as a
    :class:`torch.device`, allowing users to select a specific CUDA index
    (e.g. ``"cuda:1"``) or force ``"cpu"`` / ``"mps"``. An explicitly
    requested accelerator is checked for availability (see ``Raises``).

    Parameters
    ----------
    device : str or torch.device, default="auto"
        Target device. ``"auto"`` auto-detects the best accelerator.

    Returns
    -------
    torch.device
        The resolved device. The return value is **always** a ``torch.device``.

    Raises
    ------
    TypeError
        If ``device`` is not a string or ``torch.device``.
    RuntimeError
        If the resolved device is an accelerator (CUDA or MPS) that is not
        actually available at runtime — e.g. an explicit ``"cuda"`` on a machine
        without a GPU, an out-of-range CUDA index, or ``"mps"`` when MPS is off.
    """
    if isinstance(device, torch.device):
        resolved = device
    elif isinstance(device, str):
        if device == "auto":
            return get_default_device()
        else:
            try:
                resolved = torch.device(device)
            except RuntimeError as e:
                raise ValueError(f"Invalid device for torch, got {device}") from e
    else:
        raise TypeError(f"device must be a str or a torch.device, got {type(device).__name__}: {device!r}")

    _assert_available(resolved)
    return resolved


def _assert_available(device: torch.device) -> None:
    """Raise a clear ``RuntimeError`` if an explicitly resolved accelerator is unavailable."""
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"Requested device {device} is unavailable: CUDA is not available.")
        if device.index is not None and (device.index < 0 or device.index >= torch.cuda.device_count()):
            raise RuntimeError(
                f"Requested device {device} is unavailable: CUDA index is outside the visible GPU range."
            )
    elif device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError(f"Requested device {device} is unavailable: MPS is not available.")


def get_default_device() -> torch.device:
    """Return the best accelerator currently available (``"auto"`` semantics).

    Preference order is CUDA, then MPS (Apple Silicon), then CPU.
    """

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def place_model_on_device(model: PlaceableModule, device: str | torch.device = "auto") -> torch.device:
    """Place ``model`` on ``device`` and return the device to send inputs to.

    A model whose parameters already live on several devices (for example
    after ``from_pretrained(device_map="auto")`` on a multi-GPU machine) is
    used in place: moving it to a single device would duplicate the full
    weights there and can exhaust memory. In that case ``device`` must be
    ``"auto"``; the returned device is the model's main input device.

    A model on a single device is placed as requested: ``"auto"`` keeps it
    on its current accelerator or moves it to the best available one, and an
    explicit target moves the model there, except that ``"cuda"`` without an
    index is already satisfied by any CUDA device (no cross-GPU copy).

    Parameters
    ----------
    model : PlaceableModule
        Model to place (typically a ``torch.nn.Module``).
    device : str or torch.device, default="auto"
        Target device, with the same semantics as :func:`resolve_device`.

    Returns
    -------
    torch.device
        Concrete device on which input tensors should be created.

    Raises
    ------
    ValueError
        If ``device`` is explicit while the model is already distributed
        across several devices.
    RuntimeError
        If an explicit ``device`` names an unavailable accelerator.
    """
    param_devices = {param.device for param in model.parameters()}

    if len(param_devices) > 1:
        if device != "auto":
            raise ValueError(
                f"Model is already distributed across devices {sorted(map(str, param_devices))}; "
                f"it cannot be moved to single device {device!r}. Pass device='auto' to run it in place."
            )
        # Inputs must be created on the first layer's device; the dispatch hooks
        # route activations to the other devices (offloaded layers run on CPU,
        # their parameters being parked on the meta device).
        input_device = next(model.parameters()).device
        return torch.device("cpu") if input_device.type == "meta" else input_device

    if not param_devices:
        target = get_default_device() if device == "auto" else resolve_device(device)
        if target.type == "cuda" and target.index is None:
            target = torch.device("cuda:0")
        model.to(target)
        return target

    model_device = next(iter(param_devices))
    if device == "auto":
        if model_device.type in ("cuda", "mps"):
            return model_device
        target = get_default_device()
    else:
        target = resolve_device(device)

    if model_device == target:
        return model_device
    if target.type == "cuda" and target.index is None and model_device.type == "cuda":
        return model_device
    model.to(target)
    return next(model.parameters()).device
