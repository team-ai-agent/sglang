# SPDX-License-Identifier: Apache-2.0
"""Audio VAE activations must also import on PyTorch without jit.script."""

import importlib
import importlib.util
import sys

import pytest
import torch

_VAE_MODULES = [
    "sglang.multimodal_gen.runtime.models.vaes.dac",
    "sglang.multimodal_gen.runtime.models.vaes.minimax_h3_audio_vae.bigvgan",
]


def _load_activation_module(name, monkeypatch):
    original = importlib.import_module(name)
    spec = importlib.util.spec_from_file_location(
        f"{name}_compat_test", original.__file__
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(params=_VAE_MODULES)
def activation_module(request, monkeypatch):
    # Load dependencies before changing the API, without replacing the VAE code.
    importlib.import_module(request.param)
    return request.param


@pytest.mark.parametrize("scripting_available", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("shape", [(2, 4, 16), (2, 4, 3, 8)])
def test_activation_import_and_numerics(
    activation_module, monkeypatch, scripting_available, dtype, shape
):
    script_calls = []
    original_script = getattr(torch.jit, "script", None)

    def script(fn):
        script_calls.append(fn)
        return original_script(fn) if original_script is not None else fn

    if scripting_available:
        monkeypatch.setattr(torch.jit, "script", script, raising=False)
    else:
        monkeypatch.delattr(torch.jit, "script", raising=False)
    module = _load_activation_module(activation_module, monkeypatch)
    assert len(script_calls) == int(scripting_available)

    torch.manual_seed(2301)
    x = torch.randn(*shape[:-1], shape[-1] * 2, dtype=dtype)[..., ::2]
    x.requires_grad_()
    alpha = torch.tensor([0.0, 0.1, 1.0, 3.0], dtype=dtype).reshape(1, 4, 1)
    alpha.requires_grad_()
    flattened = x.reshape(shape[0], shape[1], -1)
    if hasattr(module, "snakebeta"):
        beta = torch.tensor([0.0, 0.3, 1.0, 2.0], dtype=dtype).reshape(1, 4, 1)
        beta.requires_grad_()
        actual = module.snakebeta(x, alpha, beta)
        denominator = beta
        inputs = (x, alpha, beta)
    else:
        actual = module.snake(x, alpha)
        denominator = alpha
        inputs = (x, alpha)
    expected = (
        flattened
        + (denominator + 1e-9).reciprocal() * torch.sin(alpha * flattened).pow(2)
    ).reshape(shape)
    assert actual.shape == x.shape
    assert actual.dtype == x.dtype
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected)
    actual_grads = torch.autograd.grad(actual.sum(), inputs, retain_graph=True)
    expected_grads = torch.autograd.grad(expected.sum(), inputs)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad)
    if not scripting_available and hasattr(module, "_snake"):
        assert module.snake is module._snake


def test_scripting_errors_are_not_hidden(activation_module, monkeypatch):
    def fail_script(fn):
        raise RuntimeError("scripting failed")

    monkeypatch.setattr(torch.jit, "script", fail_script, raising=False)
    with pytest.raises(RuntimeError, match="scripting failed"):
        _load_activation_module(activation_module, monkeypatch)
