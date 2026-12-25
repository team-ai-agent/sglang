# SPDX-License-Identifier: Apache-2.0
"""Audio VAE activations must also work on builds without torch.jit.script."""

import importlib
from types import FunctionType

import pytest
import torch


@pytest.fixture(params=[False, True], ids=["native", "without-script"])
def audio_modules(request, monkeypatch):
    from sglang.multimodal_gen.runtime.models.vaes import dac
    from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_audio_vae import bigvgan

    try:
        with monkeypatch.context() as patch:
            if request.param:
                # Preload dependencies before simulating the removed API on older torch.
                patch.delattr(torch.jit, "script", raising=False)
            yield importlib.reload(dac), importlib.reload(bigvgan)
    finally:
        importlib.reload(dac)
        importlib.reload(bigvgan)


def test_activation_dispatch(audio_modules):
    dac, bigvgan = audio_modules
    if hasattr(torch.jit, "script"):
        assert isinstance(dac.snake, torch.jit.ScriptFunction)
        assert isinstance(bigvgan.snakebeta, torch.jit.ScriptFunction)
    else:
        assert dac.snake is dac._snake
        assert isinstance(bigvgan.snakebeta, FunctionType)


def test_audio_vae_model_registry(audio_modules):
    from sglang.multimodal_gen.runtime.models.registry import ModelRegistry

    for architecture in ("DAC", "MiniMaxH3AudioVAE"):
        model_class, resolved_architecture = ModelRegistry.resolve_model_cls(
            architecture
        )
        assert model_class.__name__ == architecture
        assert resolved_architecture == architecture


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
@pytest.mark.parametrize("shape", [(2, 3, 11), (2, 3, 5, 7)])
@pytest.mark.parametrize("activation", ["snake", "snakebeta"])
def test_activation_output_and_gradients(audio_modules, dtype, shape, activation):
    dac, bigvgan = audio_modules
    generator = torch.Generator().manual_seed(2301)
    x = torch.randn(*shape[:-1], shape[-1] * 2, generator=generator, dtype=dtype)[
        ..., ::2
    ]
    alpha = torch.rand(1, shape[1], 1, generator=generator, dtype=dtype) + 0.5
    beta = torch.rand(1, shape[1], 1, generator=generator, dtype=dtype) + 0.5
    inputs = [x, alpha] if activation == "snake" else [x, alpha, beta]
    actual_inputs = [value.detach().requires_grad_() for value in inputs]
    reference_inputs = [value.detach().clone().requires_grad_() for value in inputs]

    function = dac.snake if activation == "snake" else bigvgan.snakebeta
    actual = function(*actual_inputs)
    ref_x, ref_alpha = reference_inputs[:2]
    denominator = ref_alpha if activation == "snake" else reference_inputs[2]
    flattened = ref_x.reshape(shape[0], shape[1], -1)
    expected = (
        flattened
        + (denominator + 1e-9).reciprocal() * torch.sin(ref_alpha * flattened).pow(2)
    ).reshape(ref_x.shape)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual_gradients = torch.autograd.grad(actual.sum(), actual_inputs)
    expected_gradients = torch.autograd.grad(expected.sum(), reference_inputs)
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients):
        torch.testing.assert_close(actual_gradient, expected_gradient)


@pytest.mark.parametrize("logscale", [False, True])
def test_activation_modules(audio_modules, logscale):
    dac, bigvgan = audio_modules
    x = torch.linspace(-3, 3, 66).reshape(2, 3, 11)
    snake = dac.Snake1d(3)
    torch.testing.assert_close(snake(x), dac._snake(x, snake.alpha))

    snakebeta = bigvgan.SnakeBeta(3, alpha=0.5, alpha_logscale=logscale)
    alpha = snakebeta.alpha.reshape(1, 3, 1)
    beta = snakebeta.beta.reshape(1, 3, 1)
    if logscale:
        alpha, beta = alpha.exp(), beta.exp()
    expected = x + (beta + 1e-9).reciprocal() * torch.sin(alpha * x).pow(2)
    torch.testing.assert_close(snakebeta(x), expected)
