# Copyright 2026 Individual Contributor: LeonardW-sl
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

"""CPU tests for gated agent-loop worker reuse across a hybrid dynamic resize."""

import asyncio

import pytest
from omegaconf import OmegaConf

from verl.experimental.one_step_off_policy.ray_trainer import OneStepOffRayTrainer
from verl.experimental.one_step_off_policy.staging_backend import HostStagingConfig


class _FakeClient:
    def __init__(self, balancer):
        self._load_balancer = balancer


class _FakeManager:
    def __init__(self, balancer, workers):
        self.llm_client = _FakeClient(balancer)
        self.agent_loop_workers = list(workers)


class _FakeCheckpointManager:
    async def abort_replicas(self):
        return None

    async def sleep_replicas(self):
        return None


class _FakeServerManager:
    def __init__(self, *, balancer):
        self.rollout_replicas = []
        self.global_load_balancer = balancer
        self.rebuild_calls = []

    async def retire_hybrid_replicas_below(self, physical_rank, dormant=False):
        return {"shutdown": [], "slept": []}

    async def rebuild_hybrid_runtime(self, worker_group, start_rank=0):
        self.rebuild_calls.append((worker_group, start_rank))
        return {"kept": [], "retired": [], "woken": [], "launched": []}


class _FakeWorkerGroup:
    world_size = 8

    def subgroup(self, ranks, name_prefix=None):
        return object()

    def reset_rollout_server_handle(self):
        return None

    def reconfigure_checkpoint_engine(self, **kwargs):
        return None


def _make_trainer(*, reuse_enabled=True, manager=None, checkpoint_manager="default"):
    balancer = object()
    workers = [object(), object()]
    trainer = object.__new__(OneStepOffRayTrainer)
    trainer.hybrid_engine = True
    trainer.global_steps = 1
    agent = {"num_workers": 2}
    if reuse_enabled is not None:
        agent["reuse_on_resize"] = reuse_enabled
    trainer.config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "agent": agent,
                    "checkpoint_engine": {
                        "backend": "naive",
                        "engine_kwargs": {"naive": {"group_name": "g"}},
                    },
                    "tensor_model_parallel_size": 2,
                    "data_parallel_size": 1,
                    "pipeline_model_parallel_size": 1,
                }
            }
        }
    )
    trainer.async_rollout_manager = manager if manager is not None else _FakeManager(balancer, workers)
    trainer.llm_server_manager = _FakeServerManager(balancer=balancer)
    trainer.checkpoint_manager = _FakeCheckpointManager() if checkpoint_manager == "default" else checkpoint_manager
    trainer._physical_actor_rollout_wg = _FakeWorkerGroup()
    trainer._runtime_rollout_worker_group = object()
    trainer._latest_rollout_rebuild_metrics = {}
    trainer._host_staging_config = HostStagingConfig.from_dict({"dormant_rollout_replicas": False})
    trainer.init_calls = []
    trainer.killed_calls = []
    trainer.state_calls = []
    # Stub only the steps unrelated to worker reuse; keep the reuse path real.
    trainer._init_agent_loop_manager = lambda: trainer.init_calls.append(True)
    trainer._validate_hybrid_split = lambda **kwargs: 2
    trainer._rebuild_hybrid_training_runtime = lambda **kwargs: trainer.state_calls.append("train")
    trainer._set_hybrid_rollout_subgroup = lambda **kwargs: trainer.state_calls.append("rollout")
    trainer._refresh_dynamic_resize_checkpoint_group_name = lambda: None
    trainer._build_dynamic_resize_checkpoint_manager = lambda: None
    trainer._kill_ray_actors = lambda handles: trainer.killed_calls.extend(handles)
    return trainer, workers


def _run_destroy_and_rebuild(trainer):
    asyncio.run(trainer._destroy_dynamic_resize_runtime(actor_target=4))
    asyncio.run(trainer._rebuild_hybrid_dynamic_resize_runtime(actor_size=4, rollout_size=4))


def test_absent_flag_keeps_legacy_destroy_and_rebuild():
    trainer, workers = _make_trainer(reuse_enabled=None)
    _run_destroy_and_rebuild(trainer)
    assert trainer.killed_calls == workers
    assert trainer.init_calls == [True]
    assert trainer.state_calls == ["train", "rollout"]
    assert getattr(trainer, "_worker_reuse_binding", None) is None


def test_disabled_flag_keeps_legacy_destroy_and_rebuild():
    trainer, workers = _make_trainer(reuse_enabled=False)
    _run_destroy_and_rebuild(trainer)
    assert trainer.killed_calls == workers
    assert trainer.init_calls == [True]


def test_enabled_flag_reuses_exact_workers_and_balancer():
    trainer, workers = _make_trainer(reuse_enabled=True)
    manager = trainer.async_rollout_manager
    _run_destroy_and_rebuild(trainer)
    assert trainer.killed_calls == []
    assert trainer.init_calls == []
    assert trainer.async_rollout_manager is manager
    assert manager.agent_loop_workers == workers
    assert getattr(trainer, "_worker_reuse_binding", None) is None


def test_enabled_flag_fails_when_worker_set_changes():
    trainer, workers = _make_trainer(reuse_enabled=True)
    asyncio.run(trainer._destroy_dynamic_resize_runtime(actor_target=4))
    trainer.async_rollout_manager.agent_loop_workers = [object(), workers[1]]
    with pytest.raises(RuntimeError, match="worker reuse binding unavailable"):
        asyncio.run(trainer._rebuild_hybrid_dynamic_resize_runtime(actor_size=4, rollout_size=4))
    assert trainer.init_calls == []


def test_enabled_flag_fails_when_manager_balancer_changes():
    trainer, _ = _make_trainer(reuse_enabled=True)
    asyncio.run(trainer._destroy_dynamic_resize_runtime(actor_target=4))
    trainer.async_rollout_manager.llm_client._load_balancer = object()
    with pytest.raises(RuntimeError, match="worker reuse binding unavailable"):
        asyncio.run(trainer._rebuild_hybrid_dynamic_resize_runtime(actor_size=4, rollout_size=4))
    assert trainer.init_calls == []


def test_enabled_flag_fails_when_server_balancer_changes():
    trainer, _ = _make_trainer(reuse_enabled=True)
    asyncio.run(trainer._destroy_dynamic_resize_runtime(actor_target=4))
    trainer.llm_server_manager.global_load_balancer = object()
    with pytest.raises(RuntimeError, match="worker reuse binding unavailable"):
        asyncio.run(trainer._rebuild_hybrid_dynamic_resize_runtime(actor_size=4, rollout_size=4))
    assert trainer.init_calls == []


def test_enabled_flag_fails_when_load_balancer_missing():
    trainer, _ = _make_trainer(reuse_enabled=True, manager=_FakeManager(None, [object(), object()]))
    with pytest.raises(RuntimeError, match="live load balancer"):
        asyncio.run(trainer._destroy_dynamic_resize_runtime(actor_target=4))
    assert trainer.killed_calls == []


def test_enabled_flag_fails_when_checkpoint_manager_missing():
    trainer, _ = _make_trainer(reuse_enabled=True, checkpoint_manager=None)
    with pytest.raises(RuntimeError, match="quiescent"):
        asyncio.run(trainer._destroy_dynamic_resize_runtime(actor_target=4))
    assert trainer.killed_calls == []


def test_enabled_flag_nonhybrid_fails_before_any_state_change():
    trainer, _ = _make_trainer(reuse_enabled=True)
    trainer.hybrid_engine = False
    with pytest.raises(RuntimeError, match="hybrid_engine=true"):
        asyncio.run(trainer._destroy_dynamic_resize_runtime(actor_target=4))
    assert trainer.state_calls == []
    assert trainer.killed_calls == []
