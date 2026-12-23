# SPDX-License-Identifier: Apache-2.0

import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor

from sglang.multimodal_gen.runtime.layers import linear


@pytest.fixture(scope="module")
def cpu_mesh():
    owns_default_group = not dist.is_initialized()
    if owns_default_group:
        fd, store_path = tempfile.mkstemp()
        os.close(fd)
        dist.init_process_group(
            "gloo", store=dist.FileStore(store_path, 1), rank=0, world_size=1
        )
        group = None
        mesh = init_device_mesh("cpu", (1,))
    else:
        group = dist.new_group(backend="gloo")
        mesh = DeviceMesh.from_group(group, "cpu")
    try:
        yield mesh
    finally:
        dist.destroy_process_group(group)
        if owns_default_group:
            Path(store_path).unlink(missing_ok=True)


@pytest.mark.parametrize("placement", [Shard(0), Replicate()])
@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_dtensor_weights_remain_unpacked(cpu_mesh, placement, device):
    weight = torch.randn(32, 64, device=device, dtype=torch.bfloat16)
    layer = nn.Linear(64, 32, bias=False, device=device, dtype=weight.dtype)
    layer.weight = nn.Parameter(
        distribute_tensor(weight, cpu_mesh, [placement]), requires_grad=False
    )
    original = layer.weight
    local = original.to_local().clone()
    layer.use_intel_amx_backend = True

    with (
        patch.object(linear, "USE_CPU_AMX", True),
        patch.object(linear, "_amx_process_weight_after_loading") as pack,
    ):
        linear.UnquantizedLinearMethod().process_weights_after_loading(layer)

    pack.assert_not_called()
    assert layer.weight is original
    assert isinstance(layer.weight, DTensor)
    assert layer.weight.placements == (placement,)
    assert not layer.use_intel_amx_backend
    if device == "cpu":
        torch.testing.assert_close(layer.weight.to_local(), local, rtol=0, atol=0)


@pytest.mark.parametrize("bias", [False, True])
def test_fsdp_forward_uses_unpacked_weights(cpu_mesh, bias):
    torch.manual_seed(2304)
    layer = linear.ReplicatedLinear(64, 32, bias=bias, params_dtype=torch.bfloat16)
    with torch.no_grad():
        layer.weight.normal_()
        if bias:
            layer.bias.normal_()
    x = torch.randn(2, 4, 64, dtype=torch.bfloat16)
    expected = F.linear(x, layer.weight, layer.bias)
    fully_shard(layer, mesh=cpu_mesh, reshard_after_forward=True)
    with patch.object(linear, "USE_CPU_AMX", True):
        layer.quant_method.process_weights_after_loading(layer)
    assert not layer.use_intel_amx_backend

    with torch.no_grad():
        for _ in range(2):
            output, _ = layer(x)
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
    assert isinstance(layer.weight, DTensor)


@pytest.mark.skipif(not linear.USE_CPU_AMX, reason="Requires CPU AMX kernels")
@pytest.mark.parametrize("bias", [False, True])
def test_dense_weights_keep_amx_backend(bias):
    torch.manual_seed(2304)
    layer = linear.ReplicatedLinear(64, 32, bias=bias, params_dtype=torch.bfloat16)
    with torch.no_grad():
        layer.weight.normal_()
        if bias:
            layer.bias.normal_()
    x = torch.randn(2, 4, 64, dtype=torch.bfloat16)
    expected = F.linear(x, layer.weight, layer.bias)

    layer.quant_method.process_weights_after_loading(layer)

    assert layer.use_intel_amx_backend
    with torch.no_grad():
        output, _ = layer(x)
    torch.testing.assert_close(output, expected)
