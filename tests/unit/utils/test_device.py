# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Unit tests for the shared torch-device resolution helper."""

import pytest
import torch
import torch.nn as nn

from paname.utils.device import place_model_on_device, resolve_device


class TestResolveDevice:
    def _patch_cuda(self, monkeypatch, available=True, device_count=1):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: device_count)

    def _patch_mps(self, monkeypatch, available=True):
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: available)

    @pytest.mark.parametrize(
        "device",
        [
            "cpu",
            torch.device("cpu"),
        ],
    )
    def test_cpu_device_resolution(self, device):
        assert resolve_device(device) == torch.device("cpu")

    @pytest.mark.parametrize(
        "device",
        [
            "cuda",
            torch.device("cuda"),
        ],
    )
    def test_explicit_cuda_available_passes(self, monkeypatch, device):
        self._patch_cuda(monkeypatch, available=True)

        assert resolve_device(device) == torch.device("cuda")

    def test_cuda_index_one_passes(self, monkeypatch):
        self._patch_cuda(monkeypatch, device_count=2)

        assert resolve_device("cuda:1") == torch.device("cuda:1")

    def test_cuda_index_zero_passes(self, monkeypatch):
        self._patch_cuda(monkeypatch, device_count=1)

        assert resolve_device("cuda:0") == torch.device("cuda:0")

    def test_explicit_mps_available_passes(self, monkeypatch):
        self._patch_cuda(monkeypatch, available=False)
        self._patch_mps(monkeypatch, available=True)

        assert resolve_device("mps") == torch.device("mps")

    @pytest.mark.parametrize(
        "cuda_available, mps_available, expected",
        [
            (True, True, "cuda"),
            (True, False, "cuda"),
            (False, True, "mps"),
            (False, False, "cpu"),
        ],
    )
    def test_auto_device_selection(
        self,
        monkeypatch,
        cuda_available,
        mps_available,
        expected,
    ):
        self._patch_cuda(monkeypatch, available=cuda_available)
        self._patch_mps(monkeypatch, available=mps_available)

        assert resolve_device("auto") == torch.device(expected)

    @pytest.mark.parametrize(
        "device",
        [
            "cuda",
            torch.device("cuda"),
        ],
    )
    def test_explicit_cuda_unavailable_raises(self, monkeypatch, device):
        self._patch_cuda(monkeypatch, available=False)

        with pytest.raises(RuntimeError, match="CUDA is not available"):
            resolve_device(device)

    @pytest.mark.parametrize(
        "device",
        [
            "cuda:1",
            torch.device("cuda:1"),
        ],
    )
    def test_cuda_index_out_of_range_raises(self, monkeypatch, device):
        self._patch_cuda(monkeypatch, available=True, device_count=1)

        with pytest.raises(RuntimeError, match="outside the visible GPU range"):
            resolve_device(device)

    def test_explicit_mps_unavailable_raises(self, monkeypatch):
        self._patch_mps(monkeypatch, available=False)

        with pytest.raises(RuntimeError, match="MPS is not available"):
            resolve_device("mps")

    @pytest.mark.parametrize(
        "device",
        [
            1999,
            None,
            [],
            {},
        ],
    )
    def test_invalid_type_raises(self, device):
        with pytest.raises(TypeError, match="device must be a str or a torch.device"):
            resolve_device(device)

    @pytest.mark.parametrize(
        "device",
        [
            "invalid_device",
            "",
            "cuda:abc",
        ],
    )
    def test_invalid_device_string_raises_value_error(self, device):
        with pytest.raises(ValueError, match="Invalid device for torch"):
            resolve_device(device)

    @pytest.mark.parametrize(
        "device",
        [
            "cpu",
            "auto",
            torch.device("cpu"),
        ],
    )
    def test_always_returns_torch_device(self, device):
        assert isinstance(resolve_device(device), torch.device)


class TestPlaceModelOnDevice:
    """Machine-independent behaviour of place_model_on_device (real GPU moves are covered
    in tests/unit/test_huggingface_wrapper_device.py)."""

    @staticmethod
    def _tiny_model() -> nn.Sequential:
        return nn.Sequential(nn.Linear(4, 8), nn.Linear(8, 4))

    def test_explicit_cpu_keeps_cpu_model(self):
        model = self._tiny_model()
        first_ptr = next(model.parameters()).data_ptr()

        assert place_model_on_device(model, "cpu") == torch.device("cpu")
        assert next(model.parameters()).data_ptr() == first_ptr

    def test_auto_keeps_cpu_model_without_accelerator(self, monkeypatch):
        model = self._tiny_model()
        first_ptr = next(model.parameters()).data_ptr()
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)

        assert place_model_on_device(model, "auto") == torch.device("cpu")
        assert next(model.parameters()).data_ptr() == first_ptr

    def test_auto_leaves_multi_device_model_in_place(self):
        model = self._tiny_model()
        model[1].to("meta")

        assert place_model_on_device(model, "auto") == torch.device("cpu")
        assert {param.device for param in model.parameters()} == {torch.device("cpu"), torch.device("meta")}

    def test_explicit_device_raises_for_multi_device_model(self):
        model = self._tiny_model()
        model[1].to("meta")

        with pytest.raises(ValueError, match="distributed across devices"):
            place_model_on_device(model, "cpu")

    def test_model_without_parameters(self):
        assert place_model_on_device(nn.Module(), "cpu") == torch.device("cpu")
