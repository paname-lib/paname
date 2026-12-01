# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Single source of truth for resolving torch device strings into ``torch.device``."""

import torch
from transformers import PreTrainedModel


def resolve_user_specified_device(device: str | torch.device | None = None) -> torch.device:
    """Resolve a ``device`` argument into a concrete :class:`torch.device`.

    ``None`` selects the best available accelerator in this order:

    1. **CUDA** when available (:func:`torch.cuda.is_available`);
    2. **MPS** (Apple Silicon) when available (:func:`torch.backends.mps.is_available`);
    3. **CPU** fallback.

    Any explicit device (string or :class:`torch.device`) is returned as a
    :class:`torch.device`, allowing users to select a specific CUDA index
    (e.g. ``"cuda:1"``) or force ``"cpu"`` / ``"mps"``. An explicitly
    requested accelerator is checked for availability (see ``Raises``).

    Parameters
    ----------
    device : str or torch.device or None, default=None
        Target device. ``None`` auto-detects the best accelerator.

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
    if device is None:
        return get_default_device()
    if isinstance(device, torch.device):
        resolved = device
    elif isinstance(device, str):
        try:
            resolved = torch.device(device)
        except RuntimeError as e:
            raise ValueError(f"Invalid device for torch, got {device}") from e
    else:
        raise TypeError(f"device must be None, a str or a torch.device, got {type(device).__name__}: {device!r}")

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


def map_model_to_user_specified_device(
    model: PreTrainedModel, device: str | torch.device | None = None
) -> torch.device:
    """Resolve a ``device`` argument into a concrete :class:`torch.device`, then map ``model`` to the
    resolved device if ``device`` argument is not None.
    Parameters
    ----------
    model : PreTrainedModel
        Model to map to the resolved device.
    device : str or torch.device or None, default=None
        Target device, with the same semantics as :func:`resolve_user_specified_device`.

    Returns
    -------
    torch.device
        Concrete device on which input tensors should be created.
    """

    if device is None:
        return model.device
    else:
        device = resolve_user_specified_device(device)
        # pyright does not resolve the @wraps(nn.Module.to) override on PreTrainedModel
        model.to(device)  # pyright: ignore[reportArgumentType]
        return device
