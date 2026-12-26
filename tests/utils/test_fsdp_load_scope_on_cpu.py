# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Check WORLD and subgroup full-state loading without allocating a GPU model."""

import ast
import copy
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from packaging import version

from verl.utils.checkpoint import fsdp_checkpoint_manager as checkpoint


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("subgroup", [False, True])
def test_full_state_load_preserves_world_broadcast_contract(rank, subgroup, monkeypatch):
    import torch.distributed.checkpoint.state_dict as state_dict

    setter = Mock()
    monkeypatch.setattr(state_dict, "set_model_state_dict", setter)
    path = Path(__file__).resolve().parents[2] / "verl/utils/fsdp_utils.py"
    function = next(
        n for n in ast.parse(path.read_text()).body if getattr(n, "name", None) == "fsdp2_load_full_state_dict"
    )
    namespace = {
        "torch": torch,
        "version": version,
        "get_device_id": lambda: "cpu",
        "dist": SimpleNamespace(get_rank=lambda: rank, get_global_rank=lambda group, index: 3, broadcast=Mock()),
    }
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])), str(path), "exec"), namespace)
    model = SimpleNamespace(named_buffers=lambda: [("buffer", object())])
    model.to = Mock(return_value=model)
    model.to_empty = Mock(return_value=model)
    group = object() if subgroup else None
    namespace["fsdp2_load_full_state_dict"](model, {}, process_group=group)
    assert setter.call_args.kwargs["options"].broadcast_from_rank0 is (not subgroup)
    assert model.to_empty.called is (not subgroup and rank != 0)
    assert model.to.called is (subgroup or rank == 0)
    assert namespace["dist"].broadcast.call_args.kwargs == {"src": 3 if subgroup else 0, "group": group}


def _checkpoint_tree():
    return {
        "model": {"weight": torch.arange(6.0).reshape(2, 3)},
        "optimizer": {"state": {0: {"step": torch.tensor(3.0), "exp_avg": torch.ones(2, 3)}}},
        "scheduler": {"last_epoch": 3, "lr": [1e-6]},
        "rng": ("MT19937", np.arange(8, dtype=np.uint32), 4, None),
    }


def test_checkpoint_signature_freezes_complete_values_and_ignores_mapping_order():
    expected = _checkpoint_tree()
    signature = checkpoint.checkpoint_state_signature(expected)
    actual = dict(reversed(list(copy.deepcopy(expected).items())))
    assert checkpoint.verify_checkpoint_state(signature, actual, "all") == signature
    assert signature["tensors"] == 3
    assert signature["arrays"] == 1
    expected["model"]["weight"][0, 0] += 1
    with pytest.raises(RuntimeError, match="model state differs"):
        checkpoint.verify_checkpoint_state(signature, expected, "model")


@pytest.mark.parametrize("fault", ["value", "dtype", "shape", "scalar", "missing", "sequence", "array", "key"])
def test_checkpoint_signature_rejects_state_changes(fault):
    expected = _checkpoint_tree()
    actual = copy.deepcopy(expected)
    if fault == "value":
        actual["optimizer"]["state"][0]["exp_avg"][1, 1] += 1
    elif fault == "dtype":
        actual["model"]["weight"] = actual["model"]["weight"].double()
    elif fault == "shape":
        actual["model"]["weight"] = actual["model"]["weight"].reshape(3, 2)
    elif fault == "scalar":
        actual["scheduler"]["last_epoch"] += 1
    elif fault == "missing":
        actual.pop("optimizer")
    elif fault == "sequence":
        actual["scheduler"]["lr"] = tuple(actual["scheduler"]["lr"])
    elif fault == "array":
        actual["rng"][1][0] += 1
    else:
        actual["optimizer"]["state"]["0"] = actual["optimizer"]["state"].pop(0)
    with pytest.raises(RuntimeError, match="state differs"):
        checkpoint.verify_checkpoint_state(checkpoint.checkpoint_state_signature(expected), actual, fault)


@pytest.mark.parametrize(
    "value", [torch.tensor(float("nan")), torch.tensor(float("inf")), float("inf"), np.array([float("nan")])]
)
def test_checkpoint_signature_rejects_nonfinite_state(value):
    with pytest.raises(ValueError, match="non-finite"):
        checkpoint.checkpoint_state_signature(value)


@pytest.mark.parametrize("value", [np.array([object()]), np.zeros(1, dtype=[("field", "i4")]), object()])
def test_checkpoint_signature_rejects_unsupported_values(value):
    with pytest.raises(TypeError):
        checkpoint.checkpoint_state_signature(value)


def test_checkpoint_signature_does_not_resolve_old_dtensor_process_groups(monkeypatch):
    class LocalShard:
        def __init__(self):
            self.local = torch.arange(6.0).reshape(2, 3)
            self.shape = torch.Size([4, 3])
            self.dtype = self.local.dtype
            self.placements = ["S(0)"]
            self.device_mesh = SimpleNamespace(
                mesh=torch.tensor([0, 1]), get_group=lambda: pytest.fail("Must not resolve an old process group")
            )

        def to_local(self):
            return self.local

    monkeypatch.setattr(checkpoint, "DTensor", LocalShard)
    saved = LocalShard()
    restored = LocalShard()
    signature = checkpoint.checkpoint_state_signature(saved)
    assert checkpoint.verify_checkpoint_state(signature, restored, "model") == signature
    restored.device_mesh.mesh = torch.tensor([0, 2])
    with pytest.raises(RuntimeError, match="state differs"):
        checkpoint.verify_checkpoint_state(signature, restored, "model")


def _checkpoint_manager_fixture(tmp_path, monkeypatch, *, corrupt=False):
    original = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(original.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    original(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    scheduler.step()
    saved = {
        "model": copy.deepcopy(original.state_dict()),
        "optim": copy.deepcopy(optimizer.state_dict()),
        "extra_state": {
            "lr_scheduler": scheduler.state_dict(),
            "rng": {"cpu": torch.tensor([1, 2], dtype=torch.uint8)},
        },
    }
    for component, state in saved.items():
        torch.save(state, tmp_path / f"{component}_world_size_1_rank_0.pt")
    restored = torch.nn.Linear(2, 2)
    target_optimizer = torch.optim.AdamW(restored.parameters(), lr=0.01)
    target_scheduler = torch.optim.lr_scheduler.LambdaLR(target_optimizer, lambda step: 1.0)
    manager = SimpleNamespace(
        rank=0,
        world_size=1,
        process_group=None,
        should_load_model=True,
        should_load_optimizer=True,
        should_load_extra=True,
        model=restored,
        optimizer=target_optimizer,
        lr_scheduler=target_scheduler,
    )
    manager.load_rng_state = lambda state: setattr(manager, "rng", copy.deepcopy(state))
    manager.get_rng_state = lambda: manager.rng
    manager._load_extra_state = lambda local_path, **kwargs: checkpoint.FSDPCheckpointManager._load_extra_state(
        manager, local_path, **kwargs
    )
    monkeypatch.setattr(checkpoint, "fsdp_version", lambda model: 2)
    monkeypatch.setattr(checkpoint, "get_fsdp_state_ctx", lambda *args: nullcontext())
    monkeypatch.setattr(checkpoint, "copy_to_local", lambda filename: filename)
    monkeypatch.setattr(checkpoint.torch.distributed, "barrier", lambda **kwargs: None)
    if corrupt:
        load = restored.load_state_dict

        def faulty_load(state):
            result = load(state)
            with torch.no_grad():
                restored.weight[0, 0] += 1
            return result

        restored.load_state_dict = faulty_load
    return manager


def test_strict_checkpoint_load_records_every_component(tmp_path, monkeypatch):
    manager = _checkpoint_manager_fixture(tmp_path, monkeypatch)
    output = tmp_path / "verification"
    monkeypatch.setenv("VERL_CHECKPOINT_VERIFY", "1")
    monkeypatch.setenv("VERL_CHECKPOINT_VERIFY_DIR", str(output))
    checkpoint.FSDPCheckpointManager.load_checkpoint(manager, str(tmp_path))
    record = json.loads(next(output.glob("*.json")).read_text())
    assert record["status"] == "verified"
    assert set(record["components"]) == {"model", "optimizer", "lr_scheduler", "rng"}
    assert all(item["algorithm"] == "sha256-full-local-state-v1" for item in record["components"].values())


def test_strict_checkpoint_load_never_records_success_after_corruption(tmp_path, monkeypatch):
    manager = _checkpoint_manager_fixture(tmp_path, monkeypatch, corrupt=True)
    output = tmp_path / "verification"
    monkeypatch.setenv("VERL_CHECKPOINT_VERIFY", "1")
    monkeypatch.setenv("VERL_CHECKPOINT_VERIFY_DIR", str(output))
    with pytest.raises(RuntimeError, match="model state differs"):
        checkpoint.FSDPCheckpointManager.load_checkpoint(manager, str(tmp_path))
    assert not list(output.glob("*.json"))


def test_checkpoint_load_default_does_not_compute_verification(tmp_path, monkeypatch):
    manager = _checkpoint_manager_fixture(tmp_path, monkeypatch)
    monkeypatch.delenv("VERL_CHECKPOINT_VERIFY", raising=False)
    monkeypatch.setattr(
        checkpoint,
        "checkpoint_state_signature",
        lambda value: pytest.fail("Default load must not add verification work"),
    )
    checkpoint.FSDPCheckpointManager.load_checkpoint(manager, str(tmp_path))


@pytest.mark.parametrize("fault", ["model_shard", "optimizer_shard", "extra_shard", "partial_load", "relative_output"])
def test_strict_checkpoint_verification_rejects_incomplete_inputs(tmp_path, monkeypatch, fault):
    manager = _checkpoint_manager_fixture(tmp_path, monkeypatch)
    monkeypatch.setenv("VERL_CHECKPOINT_VERIFY", "1")
    monkeypatch.setenv("VERL_CHECKPOINT_VERIFY_DIR", str(tmp_path / "verification"))
    components = {"model_shard": "model", "optimizer_shard": "optim", "extra_shard": "extra_state"}
    if fault in components:
        (tmp_path / f"{components[fault]}_world_size_1_rank_0.pt").unlink()
    elif fault == "partial_load":
        manager.should_load_optimizer = False
    else:
        monkeypatch.setenv("VERL_CHECKPOINT_VERIFY_DIR", "relative-directory")
    with pytest.raises((ValueError, RuntimeError), match="Strict checkpoint verification"):
        checkpoint.FSDPCheckpointManager.load_checkpoint(manager, str(tmp_path))
    assert not list((tmp_path / "verification").glob("*.json"))
