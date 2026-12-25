import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import sgl_kernel  # noqa: F401
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor

from sglang.multimodal_gen.runtime.layers.linear import (
    ReplicatedLinear,
    UnquantizedLinearMethod,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.cpu_test_utils import precision

register_cpu_ci(est_time=20, suite="extra-test-cpu-intel")

_LINEAR = "sglang.multimodal_gen.runtime.layers.linear"


def _check_fsdp_linear(rank: int, world_size: int, store_path: str) -> None:
    torch.set_num_threads(2)
    dist.init_process_group(
        "gloo",
        store=dist.FileStore(store_path, world_size),
        rank=rank,
        world_size=world_size,
    )
    try:
        torch.manual_seed(1234)
        mesh = init_device_mesh(
            "cpu", (1, world_size), mesh_dim_names=("replicate", "shard")
        )
        for out_features in (8, 64):
            for has_bias in (False, True):
                layer = ReplicatedLinear(
                    128, out_features, bias=has_bias, params_dtype=torch.bfloat16
                )
                with torch.no_grad():
                    layer.weight.normal_(std=0.02)
                    if layer.bias is not None:
                        layer.bias.normal_(std=0.02)
                weight = layer.weight.detach().clone()
                bias = layer.bias.detach().clone() if layer.bias is not None else None
                fully_shard(layer, mesh=mesh, reshard_after_forward=True)
                sharded_weight, sharded_bias = layer.weight, layer.bias
                assert isinstance(sharded_weight, DTensor)
                local_weight = sharded_weight.to_local().clone()
                layer.use_intel_amx_backend = True
                with (
                    patch(f"{_LINEAR}.USE_CPU_AMX", True),
                    patch(f"{_LINEAR}._amx_process_weight_after_loading") as pack,
                ):
                    layer.quant_method.process_weights_after_loading(layer)
                    pack.assert_not_called()
                assert layer.weight is sharded_weight
                assert layer.bias is sharded_bias
                assert not layer.use_intel_amx_backend
                torch.testing.assert_close(layer.weight.to_local(), local_weight)
                for shape in ((3, 128), (2, 3, 128)):
                    x = torch.randn(shape, dtype=torch.bfloat16)
                    expected = F.linear(x, weight, bias)
                    # Check another all-gather after the first forward reshards.
                    for _ in range(2):
                        with torch.no_grad():
                            actual, _ = layer(x)
                        torch.testing.assert_close(actual, expected)
                        assert isinstance(layer.weight, DTensor)
    finally:
        dist.destroy_process_group()


class TestDiffusionFSDPAMX(unittest.TestCase):
    def test_fsdp_keeps_row_major_parameters(self):
        for world_size in (1, 2):
            with self.subTest(world_size=world_size):
                fd, store_path = tempfile.mkstemp()
                os.close(fd)
                try:
                    mp.spawn(
                        _check_fsdp_linear,
                        args=(world_size, store_path),
                        nprocs=world_size,
                        join=True,
                    )
                finally:
                    Path(store_path).unlink(missing_ok=True)

    def test_plain_cpu_weights_still_use_amx(self):
        torch.manual_seed(1234)
        method = UnquantizedLinearMethod()
        for out_features in (64, 128):
            with self.subTest(out_features=out_features):
                layer = nn.Linear(128, out_features, dtype=torch.bfloat16)
                layer.requires_grad_(False)
                x = torch.randn(2, 3, 128, dtype=torch.bfloat16)
                expected = F.linear(x, layer.weight, layer.bias)
                with patch(f"{_LINEAR}.USE_CPU_AMX", True):
                    method.process_weights_after_loading(layer)
                self.assertTrue(layer.use_intel_amx_backend)
                self.assertEqual(layer.bias.dtype, torch.float32)
                actual = method.apply(layer, x, layer.bias)
                tolerance = precision[torch.bfloat16]
                torch.testing.assert_close(
                    actual, expected, atol=tolerance, rtol=tolerance
                )


if __name__ == "__main__":
    unittest.main()
