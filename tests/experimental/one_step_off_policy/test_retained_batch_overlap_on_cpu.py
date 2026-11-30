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

"""Exercise the one-step scheduler and row balancing without device workers."""

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from verl import DataProto
from verl.experimental.one_step_off_policy.ray_trainer import OneStepOffRayTrainer
from verl.experimental.one_step_off_policy.resize_budget import ResizeBudgetConfig, ResizeBudgetController
from verl.experimental.one_step_off_policy.staging_backend import HostStagingConfig
from verl.experimental.one_step_off_policy.trace_utils import ResizeTraceConfig


class _WorkerGroup:
    def __init__(self, dp_size: int):
        self.world_size = dp_size
        self._dispatch_info = {"actor": {rank: rank for rank in range(dp_size)}}

    def _query_dispatch_info(self, role):
        return self._dispatch_info[role]


def _batch(tag: str, *, size=12):
    responses = torch.arange(size).reshape(size, 1) + 1000
    probs = -torch.arange(size, dtype=torch.float32).reshape(size, 1) / 100.0
    lengths = torch.tensor([(i % 4) + 1 for i in range(size)], dtype=torch.int64)
    attention = torch.zeros((size, 4), dtype=torch.int64)
    for row, length in enumerate(lengths.tolist()):
        attention[row, :length] = 1
    batch = DataProto.from_dict(
        tensors={"responses": responses, "rollout_log_probs": probs, "attention_mask": attention},
        non_tensors={"uid": np.array([f"{tag}-{i}" for i in range(size)], dtype=object)},
        meta_info={"timing": {}},
    )
    return batch


def _digest(batch):
    uids = list(batch.non_tensor_batch["uid"])
    responses = batch.batch["responses"][:, 0].tolist()
    probs = batch.batch["rollout_log_probs"][:, 0].tolist()
    return list(zip(uids, responses, probs, strict=True))


def _make_trainer(*, retain: bool, active=(4, 4), target=(6, 2), total_steps=3):
    trainer = object.__new__(OneStepOffRayTrainer)
    trainer.hybrid_engine = True
    trainer.global_steps = 1
    trainer.total_training_steps = total_steps
    trainer.epoch = 0
    trainer.is_last_step = False
    trainer.config = OmegaConf.create(
        {
            "trainer": {"balance_batch": True, "critic_warmup": 0},
            "actor_rollout_ref": {"rollout": {"temperature": 1.0}},
        }
    )
    trainer._dynamic_resize_enabled = True
    trainer._dynamic_resize_mode = "schedule"
    trainer._dynamic_resize_cfg = {
        "enable": True,
        "shared_pool": True,
        "hard_switch": {"enable": True, "retain_batch_for_overlap": retain},
        "schedule": [
            {
                "step": 1,
                "actor_pool": {"world_size": target[0]},
                "rollout_pool": {"world_size": target[1]},
            }
        ],
    }
    trainer._host_staging_config = HostStagingConfig.from_dict({"backend": "gpu_direct"})
    trainer._resize_budget_config = ResizeBudgetConfig(enable=False)
    trainer._resize_budget_controller = ResizeBudgetController(trainer._resize_budget_config)
    trainer._resize_controller = None
    trainer._resize_trace_config = ResizeTraceConfig()
    trainer._retain_batch_for_overlap = retain
    trainer._active_dynamic_resize_topology = {"actor_size": active[0], "rollout_size": active[1]}
    trainer.actor_rollout_wg = _WorkerGroup(active[0])
    trainer.actor_wg = trainer.actor_rollout_wg
    trainer.resource_pool_manager = SimpleNamespace(dynamic_resize_topology=None)
    trainer._latest_resize_control_metrics = trainer._default_resize_control_metrics()
    trainer._latest_resize_budget_metrics = trainer._default_resize_budget_metrics()
    trainer._latest_resize_handoff_metrics = trainer._default_resize_handoff_metrics()
    trainer.metrics = {}
    trainer.timing_raw = {}
    trainer.events = []
    trainer.trained = []
    trainer.balance_calls = []
    trainer.submitted = []
    return trainer


def _stub_step_io(trainer, *, gate_pass=True, action="expand_rollout", switch_error=None, active=(4, 4), target=(6, 2)):
    def gate(item):
        trainer.events.append(("gate", item["step"]))
        return gate_pass, action, {"resize/gate_pass": 1.0 if gate_pass else 0.0}

    async def switch(item, required_action, **kwargs):
        trainer.events.append(("switch", required_action))
        if switch_error is not None:
            raise switch_error
        trainer.actor_rollout_wg = _WorkerGroup(target[0])
        trainer.actor_wg = trainer.actor_rollout_wg
        trainer._active_dynamic_resize_topology = {"actor_size": target[0], "rollout_size": target[1]}
        return {"resize/hard_switch_success": 1.0, "resize/schedule_applied": 1.0}

    def sync():
        trainer.events.append(("normal_sync", trainer._get_dp_size(trainer.actor_rollout_wg, "actor")))

    async def generate(iterator):
        trainer.submitted.append(len(trainer.submitted) + 1)
        trainer.events.append(("dispatch",))
        return {}, {}, 0, _batch("next"), None

    trainer._gate_dynamic_resize_schedule_item = gate
    trainer._apply_dynamic_resize_hard_switch = switch
    trainer._fit_update_weights = sync
    trainer._async_gen_next_batch = generate

    original_balance = OneStepOffRayTrainer._balance_batch

    def balance(batch, metrics=None, **kwargs):
        trainer.balance_calls.append(trainer._get_dp_size(trainer.actor_rollout_wg, "actor"))
        return original_balance(trainer, batch, metrics=metrics, **kwargs)

    trainer._balance_batch = balance


def _stub_step_lifecycle(trainer):
    trainer._fit_prepare_step = lambda: setattr(
        trainer, "is_last_step", trainer.global_steps >= trainer.total_training_steps
    )
    trainer._fit_start_profile = lambda: None
    trainer._fit_validate = lambda: None
    trainer._fit_save_checkpoint = lambda: None
    trainer._fit_stop_profile = lambda: None
    trainer._fit_collect_metrics = lambda batch: None
    trainer._record_resize_control_observation = lambda batch: {}
    trainer._fit_experimental = lambda batch: None
    trainer._fit_postprocess_step = lambda: None
    trainer._fit_dump_data = lambda batch: None

    def consume(name):
        def inner(batch):
            trainer.events.append((name,))
            if name == "compute_reward":
                trainer.trained.append(_digest(batch))
            return batch

        return inner

    for name in (
        "compute_reward",
        "compute_log_prob",
        "compute_ref_log_prob",
        "compute_critic",
        "compute_advantage",
        "update_critic",
        "update_actor",
    ):
        setattr(trainer, f"_fit_{name}", consume(name))


async def _future(batch):
    return {}, {}, 0, batch, None


def _run_step(trainer, batch):
    return asyncio.run(trainer.fit_step(_future(batch), iter([])))



@pytest.mark.parametrize("active,target", [((4, 4), (6, 2)), ((6, 2), (2, 6))])
def test_retain_on_switch_before_training_in_both_directions(active, target):
    trainer = _make_trainer(retain=True, active=active, target=target)
    _stub_step_io(trainer, active=active, target=target)
    _stub_step_lifecycle(trainer)
    batch = _batch("retained")
    expected = _digest(batch)

    _run_step(trainer, batch)

    (consumed,) = trainer.trained
    assert sorted(consumed) == sorted(expected)
    assert trainer.submitted == [1]
    assert len([event for event in trainer.events if event[0] == "switch"]) == 1
    assert [event[0] for event in trainer.events].index("switch") < [event[0] for event in trainer.events].index(
        "compute_reward"
    )
    assert trainer.balance_calls == [target[0]]
    assert trainer.metrics.get("resize/retained_batch_switched") == 1.0


@pytest.mark.parametrize("active,target", [((4, 4), (6, 2)), ((6, 2), (2, 6))])
def test_retain_off_keeps_ordinary_end_of_step_switch(active, target):
    trainer = _make_trainer(retain=False, active=active, target=target)
    _stub_step_io(trainer, active=active, target=target)
    _stub_step_lifecycle(trainer)
    batch = _batch("ordinary")

    _run_step(trainer, batch)

    assert trainer.trained == [_digest(batch)]
    assert trainer.submitted == [1]
    assert len([event for event in trainer.events if event[0] == "switch"]) == 1
    assert [event[0] for event in trainer.events].index("compute_reward") < [event[0] for event in trainer.events].index(
        "switch"
    )
    assert trainer.metrics.get("resize/retained_batch_switched", 0.0) == 0.0


@pytest.mark.parametrize(
    "gate_pass,action",
    [(False, "expand_rollout"), (True, "hold")],
)
def test_rejected_or_hold_dispatches_immediately_without_switch(gate_pass, action):
    trainer = _make_trainer(retain=True)
    _stub_step_io(trainer, gate_pass=gate_pass, action=action)
    _stub_step_lifecycle(trainer)
    batch = _batch("rejected")

    _run_step(trainer, batch)

    assert trainer.trained == [_digest(batch)]
    assert trainer.submitted == [1]
    assert [event for event in trainer.events if event[0] == "switch"] == []
    assert trainer.metrics.get("resize/retained_batch_switched", 0.0) == 0.0
    event_names = [event[0] for event in trainer.events]
    assert event_names.index("dispatch") < event_names.index("compute_reward")


def test_last_step_consumes_only_the_existing_batch():
    trainer = _make_trainer(retain=True, total_steps=1)
    _stub_step_io(trainer)
    _stub_step_lifecycle(trainer)
    batch = _batch("last")

    result = _run_step(trainer, batch)

    assert result is None
    assert trainer.trained == [_digest(batch)]
    assert trainer.submitted == []


def test_switch_failure_stops_before_training_or_next_generation():
    trainer = _make_trainer(retain=True)
    _stub_step_io(trainer, switch_error=RuntimeError("switch failed"))
    _stub_step_lifecycle(trainer)

    with pytest.raises(RuntimeError, match="switch failed"):
        _run_step(trainer, _batch("failure"))

    assert trainer.trained == []
    assert trainer.submitted == []
    event_names = [event[0] for event in trainer.events]
    assert "compute_reward" not in event_names
    assert "update_actor" not in event_names
    assert "dispatch" not in event_names
