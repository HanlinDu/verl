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

"""CPU runtime regression for unified-trace lineage through real trainer control flow.

Executes the actual ``fit`` / ``fit_step`` / ``_fit_generate`` /
``_async_gen_next_batch`` / ``_restore_startup_fused_batch`` methods extracted from
the one-step trainer source.  Only expensive dependencies (Ray, torch workers,
checkpoint I/O, logger, reward model) are replaced by lightweight stand-ins; the
control-flow decisions, batch/weight-version bookkeeping and event emission are
the real code.  The emitted events are fed to the real offline analyzer so a
driver/analyzer contract drift fails here rather than on a live run.
"""

import ast
import asyncio
import copy
import hashlib
import itertools
import json
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "verl/experimental/one_step_off_policy/ray_trainer.py"
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_unified_trace as audit  # noqa: E402


class _Cfg(SimpleNamespace):
    """OmegaConf-like stand-in with both attribute and ``get`` access."""

    def get(self, key, default=None):
        return getattr(self, key, default)


METHODS = (
    "fit",
    "_fit_impl",
    "fit_step",
    "_fit_generate",
    "_finish_rollout_batch",
    "_async_gen_next_batch",
    "_restore_startup_fused_batch",
    "_track_consumed_dataloader",
)
BATCH_SIZE = 2
SAMPLES = 2
UUID_COUNTER = itertools.count(1)


class _Tensor:
    def __init__(self, values):
        self.values = [list(row) if isinstance(row, list) else row for row in values]

    def tolist(self):
        return self.values

    def sum(self, dim=-1):
        assert dim == -1
        return _Tensor([sum(row) for row in self.values])


def _flat(tensor):
    return [row[0] for row in tensor.values]


def _reorder(value, order):
    if isinstance(value, _Tensor):
        return _Tensor([value.values[index] for index in order])
    return [value[index] for index in order]


class _TensorDict(dict):
    def __len__(self):
        for tensor in self.values():
            return len(tensor.values)
        return 0


class _Batch:
    """Minimal DataProto-shaped batch carrying rows and generated responses."""

    def __init__(self, rows, responses=None, *, probabilities=False, attention=True):
        self.rows = list(rows)
        self.batch = _TensorDict()
        if responses is not None:
            self.batch["responses"] = _Tensor([[value] for value in responses])
        if attention:
            self.batch["attention_mask"] = _Tensor([[1, 2] for _ in rows])
        if probabilities:
            self.batch["rollout_log_probs"] = _Tensor([[float(value)] for value in responses])
        self.non_tensor_batch = {"index": list(rows), "uid": [f"uid-{row}" for row in rows]}
        self.meta_info = {"timing": {}}

    def __len__(self):
        return len(self.rows)

    def repeat(self, repeat_times, interleave):
        assert interleave is True
        rows = [row for row in self.rows for _ in range(repeat_times)]
        output = _Batch(rows, attention=False)
        for key, tensor in self.batch.items():
            output.batch[key] = _Tensor([row for row in tensor.values for _ in range(repeat_times)])
        output.non_tensor_batch = {
            key: [value for value in values for _ in range(repeat_times)]
            for key, values in self.non_tensor_batch.items()
        }
        output.meta_info = dict(self.meta_info)
        return output

    def union(self, other):
        assert isinstance(other, _Batch)
        assert other.rows == self.rows
        for key, tensor in other.batch.items():
            if key in self.batch:
                assert self.batch[key].values == tensor.values
            else:
                self.batch[key] = tensor
        for key, values in other.non_tensor_batch.items():
            if key in self.non_tensor_batch:
                assert self.non_tensor_batch[key] == list(values)
            else:
                self.non_tensor_batch[key] = list(values)
        return self

    def reorder(self, order):
        order = list(order)
        assert sorted(order) == list(range(len(self)))
        for container in (self.batch, self.non_tensor_batch):
            for key, value in list(container.items()):
                container[key] = _reorder(value, order)
        self.rows = [self.rows[index] for index in order]

    def digest(self):
        responses = _flat(self.batch["responses"]) if "responses" in self.batch else []
        probabilities = _flat(self.batch["rollout_log_probs"]) if "rollout_log_probs" in self.batch else []
        return list(zip(self.rows, responses, probabilities, strict=True))


def _strip_imports(node):
    node.body = [stmt for stmt in node.body if not isinstance(stmt, ast.Import | ast.ImportFrom)]
    nested = [stmt for stmt in ast.walk(node) if isinstance(stmt, ast.Import | ast.ImportFrom)]
    if nested:
        raise AssertionError(f"{node.name} imports outside its body; extend the harness namespace instead")
    return node


def _select(config, path, default=None):
    node = config
    for part in path.split("."):
        if node is None:
            return default
        node = node.get(part, default) if isinstance(node, dict) else getattr(node, part, default)
    return node


def _load_methods():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "OneStepOffRayTrainer")
    found = {node.name: node for node in cls.body if getattr(node, "name", None) in METHODS}
    missing = sorted(set(METHODS) - set(found))
    assert not missing, f"trainer is missing runtime methods: {missing}"
    namespace = {
        "Any": object,
        "asyncio": asyncio,
        "copy": copy,
        "os": os,
        "time": time,
        "DataProto": SimpleNamespace(from_single_dict=lambda batch: batch),
        "compute_response_mask": lambda batch: _Tensor([[1] for _ in range(len(batch))]),
        "marked_timer": lambda *_args, **_kwargs: nullcontext(),
        "np": SimpleNamespace(array=lambda values, dtype=None: list(values)),
        "OmegaConf": SimpleNamespace(
            select=lambda config, path, default=None: _select(config, path, default),
            to_container=lambda config, resolve=False: config,
        ),
        "torch": SimpleNamespace(sum=lambda tensor, dim=-1: tensor.sum(dim)),
        "tqdm": lambda total, initial, desc: SimpleNamespace(update=lambda value: None, close=lambda: None),
        "Tracking": lambda **_kwargs: SimpleNamespace(log=lambda **_kwargs: None),
        "logger": SimpleNamespace(warning=lambda *_args, **_kwargs: None),
        "uuid": SimpleNamespace(uuid4=lambda: f"{next(UUID_COUNTER):032x}"),
        "pprint": lambda _value: None,
    }
    module = ast.Module(body=[_strip_imports(found[name]) for name in METHODS], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(SOURCE), "exec"), namespace)
    return namespace


def _load_checkpoint_methods():
    """Run real checkpoint and data-protocol hooks without constructing GPU workers."""
    import torch

    from verl import DataProto

    base_source = ROOT / "verl/trainer/ppo/ray_trainer.py"
    base_tree = ast.parse(base_source.read_text())
    base = next(node for node in base_tree.body if isinstance(node, ast.ClassDef) and node.name == "RayPPOTrainer")
    base_names = {"_save_dataloader_checkpoint", "_load_dataloader_checkpoint"}
    base_methods = [
        _strip_imports(node) for node in base.body if getattr(node, "name", None) in base_names | {"_save_checkpoint"}
    ]
    tree = ast.parse(SOURCE.read_text())
    original = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "OneStepOffRayTrainer"
    )
    names = base_names | {
        "_track_consumed_dataloader",
        "_checkpoint_input_digest",
        "_checkpoint_generation_input_digest",
        "_dataloader_checkpoint_digest",
        "_create_continuous_iterator",
    }
    methods = [node for node in original.body if getattr(node, "name", None) in names]
    assert {node.name for node in methods} == names
    module = ast.Module(
        body=[
            ast.ClassDef(name="CheckpointBase", bases=[], keywords=[], body=base_methods, decorator_list=[]),
            ast.ClassDef(
                name="CheckpointTrainer",
                bases=[ast.Name(id="CheckpointBase", ctx=ast.Load())],
                keywords=[],
                body=methods,
                decorator_list=[],
            ),
        ],
        type_ignores=[],
    )
    namespace = {
        "torch": torch,
        "DataProto": DataProto,
        "os": os,
        "json": json,
        "hashlib": hashlib,
        "local_mkdir_safe": lambda path: Path(path).mkdir(parents=True, exist_ok=True),
    }
    exec(compile(ast.fix_missing_locations(module), str(SOURCE), "exec"), namespace)
    return namespace["CheckpointTrainer"]


class _CursorLoader:
    """Return a mutable state object so tests catch accidental snapshots by reference."""

    def __init__(self, batches):
        self.batches = batches
        self.position = {"cursor": 0}
        self.reads = 0
        self.batch_size = BATCH_SIZE
        self.num_workers = 0

    def __iter__(self):
        while self.position["cursor"] < len(self.batches):
            index = self.position["cursor"]
            self.position["cursor"] += 1
            yield self.batches[index]

    def __len__(self):
        return len(self.batches)

    def state_dict(self):
        self.reads += 1
        return self.position

    def load_state_dict(self, state):
        self.position = copy.deepcopy(state)


RUN_ID = "cpu-runtime"
BOOT_ID = "boot-1"
TIME_NAMESPACE = "time:[1]"


class _Recorder:
    """Recorder surface using the same monotonic clock as production."""

    def __init__(self):
        self.events = []
        self._last_ns = 0

    def mark(self, name, *, ns=None, **fields):
        stamp = max(time.monotonic_ns(), self._last_ns + 1) if ns is None else ns
        self._last_ns = max(self._last_ns, stamp)
        self.events.append(
            {
                "name": name,
                "ns": stamp,
                "source": "driver",
                "run_id": RUN_ID,
                "boot_id": BOOT_ID,
                "time_namespace": TIME_NAMESPACE,
                **fields,
            }
        )

    def flush(self):
        return None


def _emit_request_lineage(trace, batch_id, batch_sample_count, worker=0, worker_sample_count=None):
    """Emit the compact request-lineage contract the offline validator consumes.

    The real agent loop and LLM server produce these while a generation batch is
    in flight; here they stand in for that expensive dependency so the same
    analyzer can validate the driver's batch/version lineage end to end.
    """
    if worker_sample_count is None:
        worker_sample_count = batch_sample_count
    pid = 11 + worker
    replica_id = f"r{worker}"
    worker_counts = {
        "batch_sample_count": batch_sample_count,
        "worker_sample_count": worker_sample_count,
    }
    trace.mark("worker_init_begin", worker=worker, reused=False)
    trace.mark("worker_init_end", worker=worker, reused=False)
    trace.mark(
        "driver_worker_dispatch",
        batch=batch_id,
        worker=worker,
        sample_count=worker_sample_count,
        worker_pid=None,
    )
    trace.mark(
        "worker_batch_begin",
        batch=batch_id,
        worker=worker,
        worker_pid=pid,
        **worker_counts,
        reused=False,
    )
    for req in range(worker_sample_count):
        common = {
            "batch": batch_id,
            "req": req,
            "turn": 0,
            "worker": worker,
            "sample_index": req,
            "rollout_n": 0,
            "priority": req,
            "prompt_tokens": 10 + req,
        }
        trace.mark("client_enter", **common)
        trace.mark("allocator_req", **common)
        trace.mark("allocator_recv", **common)
        trace.mark("allocator_reply", replica_id=replica_id, **common)
        trace.mark("dispatch", replica_id=replica_id, **common)
        trace.mark("client_complete", response_tokens=5 + req, **common)
        trace.mark("client_reply", replica_id=replica_id, **common)
    trace.mark(
        "worker_batch_end",
        batch=batch_id,
        worker=worker,
        worker_pid=pid,
        **worker_counts,
        result_count=worker_sample_count,
    )
    trace.mark(
        "worker_result_ready",
        batch=batch_id,
        worker=worker,
        worker_pid=pid,
        **worker_counts,
        result_count=worker_sample_count,
    )
    trace.mark(
        "driver_worker_result",
        batch=batch_id,
        worker=worker,
        sample_count=worker_sample_count,
        ok=True,
        worker_pid=None,
    )
    trace.mark("driver_gathered", batch=batch_id, sample_count=batch_sample_count)
    trace.mark("batch_concat_end", batch=batch_id, sample_count=batch_sample_count)


SYNC_COUNTER = itertools.count(1)


def _emit_sync_outer(trace, step, weight_version, target_version, *, trainer_step=None):
    """Emit one complete non-naive sync_outer group (manager event contract).

    The recorder stamps each mark strictly later than the previous one, so the
    group is nested between the caller's ``sync_begin`` and ``sync_end`` (or
    between ``resize_switch_begin``/``end`` for a switch extra sync).
    """
    sync_id = f"sync-{next(SYNC_COUNTER)}"
    policy = False
    trace.mark(
        "sync_outer_begin",
        sync_id=sync_id,
        step=step,
        backend="nccl",
        naive=False,
        weight_version=target_version,
        trainer_step=step if trainer_step is None else trainer_step,
    )
    trace.mark(
        "kv_cache_release_resume_begin", sync_id=sync_id, step=step, operation="release", rebuild_group_policy=policy
    )
    trace.mark(
        "kv_cache_release_resume_end", sync_id=sync_id, step=step, operation="release", rebuild_group_policy=policy
    )
    trace.mark("prepare_group_begin", sync_id=sync_id, step=step, rebuild_group_policy=policy)
    trace.mark("prepare_group_end", sync_id=sync_id, step=step, rebuild_group_policy=policy)
    trace.mark("transfer_begin", sync_id=sync_id, step=step)
    trace.mark("transfer_end", sync_id=sync_id, step=step)
    trace.mark("teardown_group_begin", sync_id=sync_id, step=step, rebuild_group_policy=policy)
    trace.mark("teardown_group_end", sync_id=sync_id, step=step, rebuild_group_policy=policy)
    trace.mark(
        "kv_cache_release_resume_begin", sync_id=sync_id, step=step, operation="resume", rebuild_group_policy=policy
    )
    trace.mark(
        "kv_cache_release_resume_end", sync_id=sync_id, step=step, operation="resume", rebuild_group_policy=policy
    )
    trace.mark("sync_outer_end", sync_id=sync_id, step=step, backend="nccl", status="ok")


def _bound(func, owner):
    def call(*args, **kwargs):
        return func(owner, *args, **kwargs)

    return call


def _make_batches(count):
    return [_Batch([i * BATCH_SIZE + j for j in range(BATCH_SIZE)]) for i in range(count)]


def _install_driver(namespace, *, total_steps, defer_steps=(), fused=False):
    """Build a driver stand-in whose heavy collaborators are CPU-only fakes."""
    base_batches = _make_batches(total_steps + 1)
    observed = SimpleNamespace(
        generated=[],
        defer_decisions=[],
        submits=[],
        updates=[],
        syncs=[],
        restores=0,
    )

    class _RolloutManager:
        async def generate_sequences(self, batch):
            rows = batch.rows
            generated = _Batch(rows, [row for row in rows], probabilities=True)
            generated.non_tensor_batch = {key: list(values) for key, values in batch.non_tensor_batch.items()}
            identity = batch.meta_info.get("unified_trace")
            if identity is not None:
                _emit_request_lineage(driver._trace, identity["batch"], identity["sample_count"])
            observed.generated.append((identity, tuple(rows)))
            await asyncio.sleep(0)
            return generated

    driver = SimpleNamespace()
    driver.config = _Cfg(
        trainer=_Cfg(
            project_name="cpu-runtime",
            experiment_name="unified-trace",
            logger="console",
            val_before_train=False,
            val_only=False,
            balance_batch=False,
            critic_warmup=0,
            default_local_dir="/tmp",
            dynamic_resize={"enable": True, "shared_pool": {"enable": True}, "hard_switch": {"enable": True}},
        ),
        data=_Cfg(train_batch_size=BATCH_SIZE),
        actor_rollout_ref=_Cfg(rollout=_Cfg(n=SAMPLES, temperature=1.0)),
        global_profiler=_Cfg(steps=None),
    )
    driver.total_training_steps = total_steps
    driver.epoch = 0
    driver.async_rollout_manager = _RolloutManager()
    driver._trace = _Recorder()
    driver._trace_rollout_version = 0
    driver._trace_actor_version = 0
    driver._trace_batch_id = 0
    driver._trace_active_batch = 0
    driver._startup_fused_first_batch_pending = fused
    driver._layout = (2, 6) if fused else (4, 4)
    driver.global_steps = 0

    def _get_gen_batch(batch):
        gen_batch = _Batch(batch.rows, [-1] * len(batch))
        gen_batch.non_tensor_batch = {key: list(values) for key, values in batch.non_tensor_batch.items()}
        gen_batch.meta_info = {}
        return gen_batch

    def _create_continuous_iterator():
        return iter((0, batch) for batch in base_batches)

    def _fit_prepare_step():
        driver.is_last_step = driver.global_steps >= driver.total_training_steps

    def _fit_start_profile():
        return None

    def _fit_stop_profile():
        return None

    def _fit_compute_reward(batch):
        return batch

    def _fit_compute_log_prob(batch):
        return batch

    def _fit_compute_ref_log_prob(batch):
        return batch

    def _fit_compute_critic(batch):
        return batch

    def _fit_compute_advantage(batch):
        return batch

    def _fit_update_critic(batch):
        return batch

    def _fit_update_actor(batch):
        if driver.global_steps < driver.config.trainer.critic_warmup:
            return batch
        # Stand-in for the expensive actor update: preserve the real base
        # trainer's version bookkeeping and actor_update_* event contract.
        trace = getattr(driver, "_trace", None)
        before = getattr(driver, "_trace_actor_version", 0)
        consumed = getattr(driver, "_trace_active_batch", 0)
        if trace is not None:
            trace.mark("actor_update_begin", step=driver.global_steps, batch=consumed, version_before=before)
        driver._trace_actor_version = before + 1
        if getattr(driver, "_checkpoint_sync_active", False):
            driver._checkpoint_weight_version += 1
        if trace is not None:
            trace.mark(
                "actor_update_end",
                step=driver.global_steps,
                batch=consumed,
                version_before=before,
                version_after=driver._trace_actor_version,
            )

        observed.updates.append((driver.global_steps, consumed))
        return batch

    def _fit_dump_data(batch):
        return None

    def _fit_validate():
        return None

    def _fit_save_checkpoint():
        return None

    def _fit_collect_metrics(batch):
        return None

    def _fit_experimental(batch):
        return None

    def _fit_postprocess_step():
        driver.global_steps += 1

    def _record_resize_control_observation(*, batch):
        return {}

    def _normalize_dynamic_resize_schedule():
        return []

    def _should_defer_next_rollout_for_resize():
        decision = driver.global_steps in defer_steps
        observed.defer_decisions.append((driver.global_steps, decision))
        return decision

    async def _maybe_dynamic_resize():
        return {}

    def _load_checkpoint():
        return None

    def _validate():
        return {"val/test": 0}

    def _active_actor_size():
        return driver._layout[0]

    def _active_rollout_size():
        return driver._layout[1]

    def _pool_target_size(item):
        return int(item.get("size", 0))

    async def _apply_dynamic_resize_hard_switch(*, item, required_action, before_update=False):
        observed.restores += 1
        trace = getattr(driver, "_trace", None)
        startup = bool(getattr(driver, "_startup_fused_first_batch_pending", False))
        switch_kind = "startup_restore" if startup else "scheduled"
        if trace is not None:
            trace.mark(
                "resize_switch_begin",
                step=driver.global_steps,
                switch_kind=switch_kind,
                required_action=str(required_action),
            )
            # dynamic_resize_update_weights syncs directly, outside any step
            # sync_begin/end; the validator must accept it as a switch extra.
            _emit_sync_outer(
                trace,
                driver.global_steps - int(before_update),
                driver._trace_rollout_version,
                driver._trace_actor_version,
                trainer_step=driver.global_steps,
            )
        driver._trace_rollout_version = driver._trace_actor_version
        driver._layout = (4, 4)
        if trace is not None:
            trace.mark(
                "resize_switch_end",
                step=driver.global_steps,
                switch_kind=switch_kind,
                success=True,
            )
        return {"resize/hard_switch_success": 1.0}

    def _fit_update_weights():
        if driver.global_steps < driver.config.trainer.critic_warmup:
            return
        observed.syncs.append(driver.global_steps)
        trace = getattr(driver, "_trace", None)
        before = getattr(driver, "_trace_rollout_version", 0)
        target = getattr(driver, "_trace_actor_version", 0)
        if trace is not None:
            trace.mark("sync_begin", step=driver.global_steps, weight_version=before, target_version=target)
            _emit_sync_outer(trace, driver.global_steps, before, target)
        driver._trace_rollout_version = target
        if trace is not None:
            trace.mark("sync_end", step=driver.global_steps, weight_version=target, weight_version_before=before)

    for name, value in {
        "_get_gen_batch": _get_gen_batch,
        "_create_continuous_iterator": _create_continuous_iterator,
        "_fit_prepare_step": _fit_prepare_step,
        "_fit_start_profile": _fit_start_profile,
        "_fit_stop_profile": _fit_stop_profile,
        "_fit_compute_reward": _fit_compute_reward,
        "_fit_compute_log_prob": _fit_compute_log_prob,
        "_fit_compute_ref_log_prob": _fit_compute_ref_log_prob,
        "_fit_compute_critic": _fit_compute_critic,
        "_fit_compute_advantage": _fit_compute_advantage,
        "_fit_update_critic": _fit_update_critic,
        "_fit_update_actor": _fit_update_actor,
        "_fit_dump_data": _fit_dump_data,
        "_fit_validate": _fit_validate,
        "_fit_save_checkpoint": _fit_save_checkpoint,
        "_fit_collect_metrics": _fit_collect_metrics,
        "_fit_experimental": _fit_experimental,
        "_fit_postprocess_step": _fit_postprocess_step,
        "_record_resize_control_observation": _record_resize_control_observation,
        "_normalize_dynamic_resize_schedule": _normalize_dynamic_resize_schedule,
        "_should_defer_next_rollout_for_resize": _should_defer_next_rollout_for_resize,
        "_maybe_dynamic_resize": _maybe_dynamic_resize,
        "_load_checkpoint": _load_checkpoint,
        "_validate": _validate,
        "_active_actor_size": _active_actor_size,
        "_active_rollout_size": _active_rollout_size,
        "_pool_target_size": _pool_target_size,
        "_apply_dynamic_resize_hard_switch": _apply_dynamic_resize_hard_switch,
        "_fit_update_weights": _fit_update_weights,
    }.items():
        setattr(driver, name, value)

    for name in METHODS:
        setattr(driver, name, _bound(namespace[name], driver))

    driver.is_last_step = False
    return driver, observed


def _events(driver):
    return list(driver._trace.events)


def _precheck_failure_events():
    """Actual driver control flow with an explicitly synthetic worker fault."""
    driver, _observed = _install_driver(_load_methods(), total_steps=6, defer_steps=(2,))
    driver._normalize_dynamic_resize_schedule = lambda: [{"step": -1}, {"step": 2}, {"step": 4}]
    binding = {
        "case": "failure-cleanup",
        "profile": "h20-8",
        "run_id": "f" * 32,
        "candidate": {"synthetic": True},
    }
    captured = {}

    async def fail_resize(*, before_update=False):
        if driver.global_steps != 2:
            return {}
        driver._trace.mark("resize_proposal", step=2, decision="accepted", target_actor=6, target_rollout=2)
        driver._trace.mark(
            "resize_switch_begin",
            step=2,
            switch_kind="scheduled",
            from_actor=4,
            from_rollout=4,
            to_actor=6,
            to_rollout=2,
        )
        captured.update(
            schema=1,
            scope="candidate",
            case_binding=binding,
            run_id=binding["run_id"],
            rank=0,
            world_size=8,
            old_ranks=list(range(4)),
            new_ranks=list(range(6)),
            injection_point="precheck-before-target-build",
            error_type="RuntimeError",
            message=f"DRV1_RESIZE_PRECHECK_FAULT:{binding['run_id']}:rank0",
            boot_id=BOOT_ID,
            time_namespace=TIME_NAMESPACE,
            monotonic_ns=time.monotonic_ns(),
        )
        raise RuntimeError(captured["message"])

    driver._maybe_dynamic_resize = fail_resize
    with pytest.raises(RuntimeError, match="DRV1_RESIZE_PRECHECK_FAULT"):
        asyncio.run(driver.fit())
    events = _events(driver)
    clock = {
        "run_id": RUN_ID,
        "boot_id": BOOT_ID,
        "time_namespace": TIME_NAMESPACE,
        "source": "driver",
        "start_mono_ns": 0,
        "case_binding": binding,
    }
    return clock, events, captured


def test_failure_prefix_does_not_fabricate_a_successful_training_tail():
    clock, events, receipt = _precheck_failure_events()
    assert [item["step"] for item in _named(events, "fit_begin")[0]["scheduled_proposals"]] == [-1, 2, 4]
    result = audit.analyze_failure_prefix(clock, events, receipt)
    assert result["status"] == "expected_failure"
    assert result["completed_steps"] == [1]
    assert result["completed_actor_updates"] == [1, 2]
    assert len(result["completed_sync_ids"]) == 3
    with pytest.raises(ValueError, match="training_complete"):
        audit.analyze(clock, events)


@pytest.mark.parametrize("steps", [[-1, 1, 2, 4], [-1, 2, 2, 4], [-1, 4]])
def test_failure_prefix_still_requires_the_first_unique_training_proposal(steps):
    clock, events, receipt = _precheck_failure_events()
    _named(events, "fit_begin")[0]["scheduled_proposals"] = [{"step": step, "action": "resize"} for step in steps]
    with pytest.raises(ValueError, match="first scheduled proposal"):
        audit.analyze_failure_prefix(clock, events, receipt)


@pytest.mark.parametrize(
    "fault",
    [
        "wrong_clock",
        "wrong_binding",
        "missing_update",
        "extra_batch",
        "committed_layout",
        "after_failure_publish",
        "unplanned",
        "rejected",
        "wrong_target",
        "early_proposal",
    ],
)
def test_failure_prefix_rejects_unproven_or_inconsistent_failures(fault):
    clock, events, receipt = _precheck_failure_events()
    if fault == "wrong_clock":
        receipt["boot_id"] = "another-boot"
    elif fault == "wrong_binding":
        receipt["case_binding"] = {**receipt["case_binding"], "case": "resize"}
    elif fault == "missing_update":
        events = [event for event in events if not (event["name"] == "actor_update_end" and event["step"] == 2)]
    elif fault == "extra_batch":
        submit = dict(next(event for event in events if event["name"] == "gen_task_submit"), batch=99)
        events.append(submit)
    elif fault == "committed_layout":
        events.append({**events[-1], "name": "resize_switch_end", "success": True})
    elif fault == "after_failure_publish":
        next(event for event in events if event["name"] == "sync_outer_end")["ns"] = receipt["monotonic_ns"] + 1
    elif fault == "unplanned":
        next(event for event in events if event["name"] == "fit_begin")["scheduled_proposals"] = []
    else:
        proposal = next(event for event in events if event["name"] == "resize_proposal")
        if fault == "rejected":
            proposal["decision"] = "rejected"
        elif fault == "wrong_target":
            proposal["target_actor"] = 2
        else:
            proposal["ns"] = next(event for event in events if event["name"] == "actor_update_begin")["ns"]
    with pytest.raises(ValueError):
        audit.analyze_failure_prefix(clock, events, receipt)


def _checkpoint_driver(total_steps=6):
    checkpoint_class = _load_checkpoint_methods()
    driver, observed = _install_driver(_load_methods(), total_steps=total_steps)
    driver.config.trainer.total_epochs = 3
    driver.config.trainer.save_freq = 3
    driver._dynamic_resize_enabled = True
    driver.train_dataloader = _CursorLoader(_make_batches(7))
    driver._create_continuous_iterator = lambda: ((0, batch) for batch in driver.train_dataloader)
    driver._checkpoint_input_digest = lambda batch: hashlib.sha256(json.dumps(batch.rows).encode()).hexdigest()
    driver._checkpoint_generation_input_digest = lambda batch, source_batch_size: hashlib.sha256(
        json.dumps(batch.rows[:: driver.config.actor_rollout_ref.rollout.n]).encode()
    ).hexdigest()
    driver._dataloader_checkpoint_digest = checkpoint_class._dataloader_checkpoint_digest
    driver._save_dataloader_checkpoint = _bound(checkpoint_class._save_dataloader_checkpoint, driver)
    driver._load_dataloader_checkpoint = _bound(checkpoint_class._load_dataloader_checkpoint, driver)
    return driver, observed


def test_periodic_checkpoint_saves_consumed_cursor_not_the_prefetched_cursor(tmp_path):
    import torch

    driver, observed = _checkpoint_driver()
    checkpoint = tmp_path / "global_step_3"
    checkpoint.mkdir()
    cursor_at_save = []
    update = driver._fit_update_actor

    def checked_update(batch):
        assert "_drv1_loader_checkpoint" not in batch.meta_info
        return update(batch)

    driver._fit_update_actor = checked_update

    def save_periodically():
        if driver.global_steps == 3:
            cursor_at_save.append(driver.train_dataloader.position["cursor"])
            driver._save_dataloader_checkpoint(checkpoint)

    driver._fit_save_checkpoint = save_periodically
    asyncio.run(driver.fit())
    assert cursor_at_save == [4]
    assert torch.load(checkpoint / "data.pt", weights_only=False) == {"cursor": 3}
    metadata = json.loads((checkpoint / "drv1-dataloader.json").read_text())
    assert metadata["global_step"] == metadata["actor_updates_completed"] == 3
    assert metadata["boundary"] == "after_consumed_batch"
    assert len(_named(_events(driver), "dataloader_batch_consumed")) == 6
    resumed, continued = _checkpoint_driver()
    resumed.config.trainer.save_freq = -1

    def restore():
        resumed.global_steps = 3
        resumed._load_dataloader_checkpoint(checkpoint)

    resumed._load_checkpoint = restore
    asyncio.run(resumed.fit())
    assert [rows for _identity, rows in continued.generated] == [rows for _identity, rows in observed.generated][3:]
    assert _named(_events(resumed), "actor_update_begin")[0]["version_before"] == 3
    assert len(_named(_events(resumed), "dataloader_batch_consumed")) == 3
    _analyze(_events(resumed))


@pytest.mark.parametrize(
    "enabled,save_freq,restored,expected_reads",
    [(False, -1, False, 0), (False, 3, False, 0), (True, -1, False, 0), (True, 3, False, 2), (False, -1, True, 2)],
)
def test_loader_snapshots_are_inactive_on_the_default_or_noncheckpointing_path(
    enabled, save_freq, restored, expected_reads
):
    driver, _observed = _checkpoint_driver(total_steps=2)
    driver._dynamic_resize_enabled = enabled
    driver.config.trainer.save_freq = save_freq
    driver._consumed_checkpoint_format = restored
    asyncio.run(driver.fit())
    assert driver.train_dataloader.reads == expected_reads


def test_loader_error_is_not_replaced_by_unpacking_none():
    driver, _observed = _install_driver(_load_methods(), total_steps=2)
    original = OSError("synthetic data read failure")

    def broken():
        raise original
        yield

    with pytest.raises(OSError) as caught:
        asyncio.run(driver._async_gen_next_batch(broken()))
    assert caught.value is original


def test_loader_exhaustion_before_the_requested_step_is_an_explicit_failure():
    driver, _observed = _install_driver(_load_methods(), total_steps=2)
    driver.global_steps = 1
    driver.metrics = {}
    driver.timing_raw = {}

    async def exhausted():
        return None

    async def consume():
        await driver._fit_generate(asyncio.create_task(exhausted()), iter(()))

    with pytest.raises(RuntimeError, match="exhausted before requested training step 1"):
        asyncio.run(consume())


@pytest.mark.parametrize("completed,target", [(6, 6), (6, 4)])
def test_already_completed_resume_does_not_generate_train_or_publish_again(completed, target):
    driver, observed = _install_driver(_load_methods(), total_steps=target)

    def restore():
        driver.global_steps = completed
        driver._consumed_checkpoint_format = True
        driver._restored_actor_updates = completed

    driver._load_checkpoint = restore
    asyncio.run(driver.fit())
    assert observed.generated == observed.updates == observed.syncs == []
    assert _named(_events(driver), "resume_already_complete")[0]["actor_updates_completed"] == completed


def test_driver_propagates_the_explicit_checkpoint_actor_count():
    """Isolate counter propagation; real checkpoint hooks separately reject changed warmup."""
    driver, _observed = _install_driver(_load_methods(), total_steps=4)

    def restore():
        driver.global_steps = 3
        driver._consumed_checkpoint_format = True
        driver._restored_actor_updates = 0

    driver._load_checkpoint = restore
    driver._track_consumed_dataloader = lambda: False
    asyncio.run(driver.fit())
    assert _named(_events(driver), "actor_update_begin")[0]["version_before"] == 0
    assert _named(_events(driver), "actor_update_end")[0]["version_after"] == 1
    _analyze(_events(driver))


@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("checkpoint_step", [3, 4, 5])
def test_real_torchdata_resume_keeps_prompt_order_across_prefetch_and_epoch_boundaries(
    tmp_path, workers, checkpoint_step
):
    import torch
    from torchdata.stateful_dataloader import StatefulDataLoader
    from torchdata.stateful_dataloader.sampler import RandomSampler

    checkpoint_class = _load_checkpoint_methods()

    def trainer():
        dataset = list(range(12))
        loader = StatefulDataLoader(
            dataset,
            batch_size=3,
            sampler=RandomSampler(dataset, generator=torch.Generator().manual_seed(17)),
            num_workers=workers,
            timeout=20 if workers else 0,
        )
        owner = checkpoint_class()
        owner.train_dataloader = loader
        owner.config = _Cfg(trainer=_Cfg(total_epochs=3, save_freq=3))
        owner._dynamic_resize_enabled = True
        owner._trace = _Recorder()
        return owner

    original, resumed = trainer(), trainer()
    checkpoint = tmp_path / f"global_step_{checkpoint_step}"
    checkpoint.mkdir()
    try:
        iterator = original._create_continuous_iterator()
        control = []
        prefetched = None
        for step in range(1, 9):
            epoch, batch = next(iterator) if prefetched is None else prefetched
            prefetched = None
            control.append((epoch, batch.tolist()))
            if step == checkpoint_step:
                input_batch = SimpleNamespace(batch={"input_ids": batch.unsqueeze(1)})
                original._consumed_dataloader_checkpoint = {
                    "global_step": step,
                    "epoch": epoch,
                    "state": copy.deepcopy(original.train_dataloader.state_dict()),
                    "input_sha256": original._checkpoint_input_digest(input_batch),
                }
                prefetched = next(iterator)
                original.global_steps = original._trace_actor_version = step
                original._save_dataloader_checkpoint(checkpoint)
        resumed.global_steps = checkpoint_step
        resumed._load_dataloader_checkpoint(checkpoint)
        following = resumed._create_continuous_iterator()
        actual = []
        for _step in range(checkpoint_step + 1, 9):
            epoch, batch = next(following)
            actual.append((epoch, batch.tolist()))
        assert actual == control[checkpoint_step:]
        assert resumed._restored_actor_updates == checkpoint_step
    finally:
        for owner in (original, resumed):
            iterator = getattr(owner.train_dataloader, "_iterator", None)
            if hasattr(iterator, "_shutdown_workers"):
                iterator._shutdown_workers()


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "corrupt_data",
        "wrong_step",
        "wrong_epoch",
        "wrong_length",
        "warmup",
        "batch_size",
        "workers",
        "duplicate",
        "malformed",
    ],
)
def test_consumed_checkpoint_restore_rejects_missing_or_mismatched_evidence(tmp_path, fault):
    import torch

    checkpoint_class = _load_checkpoint_methods()
    trainer = checkpoint_class()
    trainer.config = _Cfg(trainer=_Cfg(total_epochs=3, save_freq=3))
    trainer._dynamic_resize_enabled = True
    trainer.train_dataloader = _CursorLoader(_make_batches(7))
    trainer.global_steps = trainer._trace_actor_version = 3
    trainer._consumed_dataloader_checkpoint = {
        "global_step": 3,
        "epoch": 0,
        "state": {"cursor": 3},
        "input_sha256": "a" * 64,
    }
    trainer._save_dataloader_checkpoint(tmp_path)
    path = tmp_path / "drv1-dataloader.json"
    if fault == "missing":
        path.unlink()
    elif fault == "corrupt_data":
        torch.save({"cursor": 4}, tmp_path / "data.pt")
    elif fault == "duplicate":
        path.write_text('{"schema":1,"schema":1}')
    elif fault == "malformed":
        path.write_text("[]")
    else:
        record = json.loads(path.read_text())
        fields = {
            "wrong_step": "global_step",
            "wrong_epoch": "epoch",
            "wrong_length": "steps_per_epoch",
            "warmup": "critic_warmup",
            "batch_size": "batch_size",
            "workers": "num_workers",
        }
        record[fields[fault]] = 99
        path.write_text(json.dumps(record))
    with pytest.raises(RuntimeError):
        trainer._load_dataloader_checkpoint(tmp_path)
    assert trainer.train_dataloader.position["cursor"] == 0


def test_prompt_fingerprint_covers_order_shape_dtype_and_optional_masks():
    import torch

    checkpoint_class = _load_checkpoint_methods()
    prompt = torch.tensor([[1, 2], [3, 4]], dtype=torch.int64)
    base = SimpleNamespace(batch={"input_ids": prompt})
    digest = checkpoint_class._checkpoint_input_digest(base)
    variants = (
        SimpleNamespace(batch={"input_ids": prompt.flip(0)}),
        SimpleNamespace(batch={"input_ids": prompt.reshape(1, 4)}),
        SimpleNamespace(batch={"input_ids": prompt.to(torch.int32)}),
        SimpleNamespace(batch={"input_ids": prompt, "attention_mask": torch.ones_like(prompt)}),
    )
    assert all(checkpoint_class._checkpoint_input_digest(variant) != digest for variant in variants)
    assert checkpoint_class._checkpoint_input_digest(base) == digest
    with pytest.raises(RuntimeError, match="input_ids"):
        checkpoint_class._checkpoint_input_digest(SimpleNamespace(batch={}))


def _tokenized_generation(samples=2):
    import torch

    from verl import DataProto

    rows = 2 * samples
    prompts = torch.tensor([[1, 2], [3, 4]], dtype=torch.int64).repeat_interleave(samples, dim=0)
    responses = torch.arange(11, 11 + rows).reshape(rows, 1)
    return DataProto.from_single_dict(
        {
            "prompts": prompts,
            "responses": responses,
            "input_ids": torch.cat([prompts, responses], dim=1),
            "attention_mask": torch.ones(rows, 3, dtype=torch.int64),
            "position_ids": torch.arange(3).repeat(rows, 1),
            "response_mask": torch.ones_like(responses),
        }
    )


def test_checkpoint_lineage_uses_generated_prompt_tokens_before_balancing(monkeypatch):
    import numpy as np
    import torch

    from verl import DataProto

    driver_methods = _load_methods()
    checkpoint_class = _load_checkpoint_methods()
    namespace = driver_methods["_async_gen_next_batch"].__globals__
    monkeypatch.setitem(namespace, "DataProto", DataProto)
    monkeypatch.setitem(namespace, "np", np)
    monkeypatch.setitem(namespace, "torch", torch)
    loader_state = {"cursor": 2}
    prompts = np.empty(2, dtype=object)
    prompts[0] = [{"role": "user", "content": "first"}]
    prompts[1] = [{"role": "user", "content": "second"}]
    original = {"sample_index": torch.arange(2), "raw_prompt": prompts}
    driver = SimpleNamespace(
        config=_Cfg(
            data=_Cfg(train_batch_size=2),
            actor_rollout_ref=_Cfg(rollout=_Cfg(n=2)),
            trainer=_Cfg(balance_batch=True),
        ),
        global_steps=1,
        _trace=None,
        train_dataloader=SimpleNamespace(state_dict=lambda: loader_state),
    )
    driver._track_consumed_dataloader = lambda: True
    driver._checkpoint_input_digest = checkpoint_class._checkpoint_input_digest
    generated_digest = getattr(checkpoint_class, "_checkpoint_generation_input_digest", None)
    driver._checkpoint_generation_input_digest = (
        _bound(generated_digest, driver) if generated_digest is not None else None
    )
    driver._get_gen_batch = lambda batch: batch
    driver._balance_batch = lambda batch, metrics: batch.reorder(torch.arange(len(batch) - 1, -1, -1))
    driver._finish_rollout_batch = _bound(driver_methods["_finish_rollout_batch"], driver)
    generated_inputs = []

    async def generate(batch):
        assert "input_ids" not in batch.batch
        assert [prompt[0]["content"] for prompt in batch.non_tensor_batch["raw_prompt"]] == [
            "first",
            "first",
            "second",
            "second",
        ]
        generated_inputs.append(len(batch))
        loader_state["cursor"] = 4
        return _tokenized_generation()

    driver.async_rollout_manager = SimpleNamespace(generate_sequences=generate)
    result = asyncio.run(
        driver_methods["_async_gen_next_batch"](driver, iter([(0, original)]), batch_id=1, weight_version=0)
    )
    batch = result[3]
    snapshot = batch.meta_info["_drv1_loader_checkpoint"]
    expected = DataProto.from_single_dict(
        {
            "input_ids": torch.tensor([[1, 2], [3, 4]], dtype=torch.int64),
            "attention_mask": torch.ones(2, 2, dtype=torch.int64),
            "position_ids": torch.arange(2).repeat(2, 1),
        }
    )
    assert generated_inputs == [4]
    assert snapshot["state"] == {"cursor": 2}
    assert snapshot["input_sha256"] == checkpoint_class._checkpoint_input_digest(expected)
    assert batch.batch["prompts"].tolist() == [[3, 4], [3, 4], [1, 2], [1, 2]]


@pytest.mark.parametrize("samples", [1, 2, 4])
def test_checkpoint_prompt_digest_excludes_responses_but_includes_prompt_masks_and_positions(samples):
    import torch

    trainer = _load_checkpoint_methods()()
    trainer.config = _Cfg(actor_rollout_ref=_Cfg(rollout=_Cfg(n=samples)))
    original = _tokenized_generation(samples)
    expected = trainer._checkpoint_generation_input_digest(original, 2)
    canonical = SimpleNamespace(
        batch={
            "input_ids": torch.tensor([[1, 2], [3, 4]], dtype=torch.int64),
            "attention_mask": torch.ones(2, 2, dtype=torch.int64),
            "position_ids": torch.arange(2).repeat(2, 1),
        }
    )
    assert expected == trainer._checkpoint_input_digest(canonical)
    changed_response = _tokenized_generation(samples)
    changed_response.batch["responses"].add_(50)
    changed_response.batch["input_ids"][:, 2:].add_(50)
    changed_response.batch["attention_mask"][:, 2:] = 0
    changed_response.batch["position_ids"][:, 2:] = 99
    assert trainer._checkpoint_generation_input_digest(changed_response, 2) == expected
    for name in ("input_ids", "attention_mask", "position_ids"):
        changed_prompt = _tokenized_generation(samples)
        changed_prompt.batch[name][:samples, 0] += 1
        if name == "input_ids":
            changed_prompt.batch["prompts"][:samples, 0] += 1
        assert trainer._checkpoint_generation_input_digest(changed_prompt, 2) != expected
    multimodal = _tokenized_generation(samples)
    positions = torch.arange(3).reshape(1, 1, 3).repeat(2 * samples, 3, 1)
    positions[:, 1] += 10
    positions[:, 2] += 20
    multimodal.batch["position_ids"] = positions
    expected_multimodal = SimpleNamespace(
        batch={
            "input_ids": original.batch["prompts"][::samples],
            "attention_mask": original.batch["attention_mask"][::samples, :2],
            "position_ids": positions[::samples, :, :2],
        }
    )
    assert trainer._checkpoint_generation_input_digest(multimodal, 2) == trainer._checkpoint_input_digest(
        expected_multimodal
    )


@pytest.mark.parametrize(
    "fault",
    [
        "missing_prompts",
        "missing_input_ids",
        "missing_attention_mask",
        "missing_position_ids",
        "non_cpu_prompts",
        "non_cpu_input_ids",
        "non_cpu_attention_mask",
        "non_cpu_position_ids",
        "sparse",
        "floating_tokens",
        "prefix_mismatch",
        "repeat_tokens",
        "repeat_masks",
        "repeat_positions",
        "short_mask",
        "short_positions",
        "wrong_position_rank",
        "wrong_source_count",
        "zero_samples",
        "boolean_samples",
    ],
)
def test_checkpoint_generated_lineage_rejects_invalid_or_inconsistent_actual_inputs(fault):
    import torch

    trainer = _load_checkpoint_methods()()
    trainer.config = _Cfg(actor_rollout_ref=_Cfg(rollout=_Cfg(n=2)))
    fields = dict(_tokenized_generation().batch.items())
    source_count = 2
    if fault.startswith("missing_"):
        del fields[fault.removeprefix("missing_")]
    elif fault.startswith("non_cpu_"):
        name = fault.removeprefix("non_cpu_")
        fields[name] = torch.empty_like(fields[name], device="meta")
    elif fault == "sparse":
        fields["prompts"] = fields["prompts"].to_sparse()
    elif fault == "floating_tokens":
        fields["prompts"] = fields["prompts"].float()
        fields["input_ids"] = fields["input_ids"].float()
    elif fault == "prefix_mismatch":
        fields["input_ids"][:2, 0] += 1
    elif fault == "repeat_tokens":
        fields["prompts"][1, 0] += 1
        fields["input_ids"][1, 0] += 1
    elif fault == "repeat_masks":
        fields["attention_mask"][1, 0] = 0
    elif fault == "repeat_positions":
        fields["position_ids"][1, 0] += 1
    elif fault == "short_mask":
        fields["attention_mask"] = fields["attention_mask"][:, :1]
    elif fault == "short_positions":
        fields["position_ids"] = fields["position_ids"][:, :1]
    elif fault == "wrong_position_rank":
        fields["position_ids"] = fields["position_ids"].unsqueeze(0)
    elif fault == "wrong_source_count":
        source_count = 3
    else:
        trainer.config.actor_rollout_ref.rollout.n = 0 if fault == "zero_samples" else True
        if fault == "boolean_samples":
            source_count = 4
    message = "ordinary CPU" if fault.startswith("non_cpu_") or fault == "sparse" else "Checkpoint"
    with pytest.raises(RuntimeError, match=message):
        trainer._checkpoint_generation_input_digest(SimpleNamespace(batch=fields), source_count)


@pytest.mark.parametrize("fault", ["missing_boundary", "metadata_write"])
def test_failed_data_checkpoint_does_not_advance_the_latest_tracker(tmp_path, monkeypatch, fault):
    import builtins

    checkpoint_class = _load_checkpoint_methods()
    trainer = checkpoint_class()
    trainer.config = _Cfg(
        trainer=_Cfg(total_epochs=3, save_freq=3, default_local_dir=str(tmp_path), default_hdfs_dir=None),
        actor_rollout_ref=_Cfg(actor=_Cfg(checkpoint={"async_save": False})),
    )
    trainer._dynamic_resize_enabled = True
    trainer.train_dataloader = _CursorLoader(_make_batches(7))
    trainer.global_steps = trainer._trace_actor_version = 3
    trainer.use_critic = False
    actor_saves = []
    trainer.actor_rollout_wg = SimpleNamespace(save_checkpoint=lambda *args, **kwargs: actor_saves.append(args))
    tracker = tmp_path / "latest_checkpointed_iteration.txt"
    tracker.write_text("2")
    if fault == "metadata_write":
        trainer._consumed_dataloader_checkpoint = {
            "global_step": 3,
            "epoch": 0,
            "state": {"cursor": 3},
            "input_sha256": "a" * 64,
        }
        original_open = builtins.open

        def fail_metadata(path, *args, **kwargs):
            if str(path).endswith("drv1-dataloader.json"):
                raise OSError("synthetic metadata disk failure")
            return original_open(path, *args, **kwargs)

        monkeypatch.setattr(builtins, "open", fail_metadata)
    with pytest.raises((RuntimeError, OSError)):
        trainer._save_checkpoint()
    assert actor_saves
    assert tracker.read_text() == "2"


def test_disabled_legacy_checkpoint_path_keeps_its_existing_loader_contract(tmp_path):
    import torch

    checkpoint_class = _load_checkpoint_methods()
    trainer = checkpoint_class()
    trainer.config = _Cfg(trainer=_Cfg(save_freq=3, total_epochs=3))
    trainer._dynamic_resize_enabled = False
    trainer.train_dataloader = _CursorLoader(_make_batches(7))
    trainer.train_dataloader.position["cursor"] = 4
    trainer.global_steps = 3
    trainer._save_dataloader_checkpoint(tmp_path)
    assert torch.load(tmp_path / "data.pt", weights_only=False) == {"cursor": 4}
    assert not (tmp_path / "drv1-dataloader.json").exists()
    trainer.train_dataloader.position["cursor"] = 0
    trainer._load_dataloader_checkpoint(tmp_path)
    assert trainer.train_dataloader.position["cursor"] == 4
    assert not getattr(trainer, "_consumed_checkpoint_format", False)


@pytest.mark.parametrize("fault", ["initial_count", "after_count"])
def test_analyzer_requires_the_actual_completed_actor_count(fault):
    driver, _observed = _install_driver(_load_methods(), total_steps=2)
    asyncio.run(driver.fit())
    events = copy.deepcopy(_events(driver))
    if fault == "initial_count":
        _named(events, "fit_begin")[0]["actor_updates_before"] = 99
    else:
        _named(events, "actor_update_end")[0]["version_after"] = 99
    with pytest.raises(ValueError, match="actor versions"):
        _analyze(events)


def _named(events, name):
    return [event for event in events if event["name"] == name]


def _analyze(events):
    clock = {
        "run_id": RUN_ID,
        "boot_id": BOOT_ID,
        "time_namespace": TIME_NAMESPACE,
        "source": "driver",
        "start_mono_ns": 0,
    }
    return audit.analyze(clock, events)


@pytest.mark.parametrize("tracing", [False, True])
@pytest.mark.parametrize("warmup", [False, True])
def test_real_actor_update_records_durable_metrics_without_extra_calls(tracing, warmup):
    from verl.utils.metric import reduce_metrics

    source = ROOT / "verl/experimental/separation/ray_trainer.py"
    tree = ast.parse(source.read_text())
    owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "SeparateRayPPOTrainer")
    method = next(node for node in owner.body if getattr(node, "name", None) == "_fit_update_actor")
    events = []
    calls = []

    def clock():
        assert tracing, "Disabled trace must not read an extra clock"
        return 123456

    def update(batch):
        calls.append(batch)
        return SimpleNamespace(meta_info={"metrics": {"actor/grad_norm": [0.4, 0.6], "actor/loss": [0.2, 0.4]}})

    namespace = {
        "DataProto": object,
        "marked_timer": lambda *args, **kwargs: nullcontext(),
        "reduce_metrics": reduce_metrics,
        "time": SimpleNamespace(monotonic_ns=clock),
    }
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
    driver = SimpleNamespace(
        config=SimpleNamespace(trainer=SimpleNamespace(critic_warmup=2 if warmup else 0)),
        global_steps=1,
        metrics={},
        timing_raw={},
        _trace=(
            SimpleNamespace(mark=lambda name, **fields: events.append({"name": name, **fields})) if tracing else None
        ),
        _trace_actor_version=4,
        _trace_active_batch=3,
        _checkpoint_sync_active=True,
        _checkpoint_weight_version=4,
        _update_actor=update,
    )
    batch = object()
    assert namespace["_fit_update_actor"](driver, batch) is batch
    assert calls == ([] if warmup else [batch])
    assert driver._trace_actor_version == driver._checkpoint_weight_version == (4 if warmup else 5)
    if tracing and not warmup:
        end = events[-1]
        assert end["name"] == "actor_update_end"
        assert end["ns"] == 123456
        assert end["metrics"]["actor/grad_norm"] == pytest.approx(0.5)
        assert end["metrics"]["actor/loss"] == pytest.approx(0.3)
        assert all(type(value) is float for value in end["metrics"].values())
    else:
        assert events == []


def test_normal_two_step_flow_keeps_batch_and_version_lineage():
    namespace = _load_methods()
    driver, observed = _install_driver(namespace, total_steps=2)
    asyncio.run(driver.fit())

    events = _events(driver)
    submits = _named(events, "gen_task_submit")
    assert [event["batch"] for event in submits] == [1, 2]
    assert [event["submit_path"] for event in submits] == ["initial", "async_next"]
    # Batch 2 is submitted before step 1's actor update, so both batches were
    # generated from version 0 under the one-step-off contract.
    assert [event["weight_version"] for event in submits] == [0, 0]
    assert [event["batch"] for event in _named(events, "gen_batch_begin")] == [1, 2]
    assert [event["batch"] for event in _named(events, "gen_batch_end")] == [1, 2]
    assert [event["batch"] for event in _named(events, "train_need_batch")] == [1, 2]
    assert [event["batch"] for event in _named(events, "train_batch_ready")] == [1, 2]
    assert [event["batch"] for event in _named(events, "step_begin")] == [1, 2]
    assert [event["batch"] for event in _named(events, "step_complete")] == [1, 2]
    assert [event["batch"] for event in _named(events, "actor_update_begin")] == [1, 2]
    assert [event["batch"] for event in _named(events, "actor_update_end")] == [1, 2]
    assert [event["version_before"] for event in _named(events, "actor_update_begin")] == [0, 1]
    assert [(event["weight_version"], event["target_version"]) for event in _named(events, "sync_begin")] == [
        (0, 0),
        (0, 0),
        (0, 1),
    ]
    assert [event["version_after"] for event in _named(events, "actor_update_end")] == [1, 2]
    assert driver._trace_actor_version == 2
    # The last actor update is not followed by another sync, so the rollout
    # side correctly remains one version behind under one-step-off.
    assert driver._trace_rollout_version == 1
    assert observed.updates == [(1, 1), (2, 2)]
    assert observed.syncs == [0, 1, 2]
    # The defer decision is only taken before the last step.
    assert observed.defer_decisions == [(1, False)]

    result = _analyze(events)
    assert [row["step"] for row in result["steps"]] == [1, 2]
    assert [row["batch"] for row in result["steps"]] == [1, 2]
    assert [row["weight_version"] for row in result["steps"]] == [0, 0]
    assert result["training_complete_ns"] == result["steps"][-1]["step_end_ns"]


def test_deferred_next_batch_uses_stable_identity():
    namespace = _load_methods()
    driver, observed = _install_driver(namespace, total_steps=2, defer_steps=(1,))
    asyncio.run(driver.fit())

    events = _events(driver)
    submits = _named(events, "gen_task_submit")
    assert [event["submit_path"] for event in submits] == ["initial", "deferred_next"]
    assert [event["batch"] for event in submits] == [1, 2]
    assert [event["weight_version"] for event in submits] == [0, 0]
    assert submits[1]["step"] == 1
    assert [event["batch"] for event in _named(events, "gen_batch_begin")] == [1, 2]
    assert [event["batch"] for event in _named(events, "train_need_batch")] == [1, 2]
    assert [event["batch"] for event in _named(events, "step_complete")] == [1, 2]
    assert observed.defer_decisions == [(1, True)]
    result = _analyze(events)
    assert [row["batch"] for row in result["steps"]] == [1, 2]
    assert [row["weight_version"] for row in result["steps"]] == [0, 0]


def test_startup_restore_runs_once_and_keeps_first_batch_lineage(monkeypatch):
    monkeypatch.setenv("VERL_STARTUP_FUSED_FIRST_BATCH", "1")
    namespace = _load_methods()
    driver, observed = _install_driver(namespace, total_steps=2, fused=True)
    asyncio.run(driver.fit())

    events = _events(driver)
    assert observed.restores == 1
    assert len(_named(events, "startup_restore_begin")) == 1
    assert len(_named(events, "startup_restore_end")) == 1
    restore_begin = _named(events, "startup_restore_begin")[0]
    restore_end = _named(events, "startup_restore_end")[0]
    assert restore_begin["batch"] == restore_end["batch"] == 1
    assert restore_begin["step"] == restore_end["step"] == 1
    assert [event["batch"] for event in _named(events, "gen_batch_begin")] == [1, 2]
    assert [event["batch"] for event in _named(events, "train_need_batch")] == [1, 2]
    result = _analyze(events)
    assert [row["batch"] for row in result["steps"]] == [1, 2]


def test_trace_disabled_driver_still_completes_control_flow():
    """Disabled baseline must remain inert while the real loop still runs."""
    namespace = _load_methods()
    driver, observed = _install_driver(namespace, total_steps=2)
    driver._trace = None
    asyncio.run(driver.fit())
    assert observed.updates == [(1, 1), (2, 2)]
    assert observed.syncs == [0, 1, 2]
    assert observed.defer_decisions == [(1, False)]


@pytest.mark.parametrize("managed", [False, True])
@pytest.mark.parametrize("warmup, expected_version", [(0, 3), (2, 2), (5, 0)])
def test_resume_initial_batch_uses_actual_actor_version(managed, warmup, expected_version):
    driver, observed = _install_driver(_load_methods(), total_steps=4)
    driver._checkpoint_sync_active = managed
    driver.config.trainer.critic_warmup = warmup
    driver._load_checkpoint = lambda: setattr(driver, "global_steps", 3)
    asyncio.run(driver.fit())
    initial = _named(_events(driver), "gen_task_submit")[0]
    assert initial["weight_version"] == expected_version
    assert _named(_events(driver), "gen_batch_begin")[0]["weight_version"] == expected_version
    assert _named(_events(driver), "gen_batch_end")[0]["weight_version"] == expected_version
    updates = _named(_events(driver), "actor_update_begin")
    if warmup <= 4:
        assert updates[0]["version_before"] == expected_version
    else:
        assert updates == []
    if managed:
        assert driver._checkpoint_weight_version == expected_version + int(warmup <= 4)
    _analyze(_events(driver))


@pytest.mark.parametrize("disabled", ["enable", "shared_pool", "hard_switch"])
def test_startup_fusion_rejects_disabled_resize_before_generation(monkeypatch, disabled):
    monkeypatch.setenv("VERL_STARTUP_FUSED_FIRST_BATCH", "1")
    driver, observed = _install_driver(_load_methods(), total_steps=2, fused=True)
    driver.config.trainer.dynamic_resize[disabled] = False if disabled == "enable" else {"enable": False}
    with pytest.raises(ValueError, match="shared_pool and hard_switch enabled"):
        asyncio.run(driver.fit())
    assert observed.generated == []
    assert observed.updates == []
    assert observed.restores == 0


def _retained_run(*, decision="accepted", traced=True, switch_step=2):
    driver, observed = _install_driver(_load_methods(), total_steps=3, defer_steps=(switch_step,))
    driver._retain_batch_for_overlap = True
    driver._normalize_dynamic_resize_schedule = lambda: [{"step": switch_step}]
    if not traced:
        driver._trace = None

    async def resize(*, before_update=False):
        if not before_update:
            return {}
        assert driver.global_steps == switch_step
        if driver._trace is not None:
            driver._trace.mark("resize_proposal", step=switch_step, decision=decision)
        switched = decision == "accepted"
        if switched:
            await driver._apply_dynamic_resize_hard_switch(item={}, required_action="expand_train", before_update=True)
        return {"resize/retained_batch_switched": float(switched)}

    driver._maybe_dynamic_resize = resize
    asyncio.run(driver.fit())
    return driver, observed


@pytest.mark.parametrize("decision", ["accepted", "rejected", "hold"])
@pytest.mark.parametrize("traced", [False, True])
def test_retained_sync_replacement_is_explicit_and_consumed_once(decision, traced):
    driver, observed = _retained_run(decision=decision, traced=traced)
    assert observed.syncs == ([0, 1, 3] if decision == "accepted" else [0, 1, 2, 3])
    assert observed.updates == [(1, 1), (2, 2), (3, 3)]
    assert len(observed.generated) == 3
    if traced:
        result = _analyze(_events(driver))
        assert [row["batch"] for row in result["steps"]] == [1, 2, 3]
        replacements = _named(_events(driver), "sync_replaced_by_resize")
        assert len(replacements) == int(decision == "accepted")


@pytest.mark.parametrize(
    "fault",
    ["missing_marker", "duplicate_marker", "missing_transfer", "wrong_version", "rejected", "duplicate_sync"],
)
def test_retained_sync_replacement_rejects_incomplete_or_duplicate_evidence(fault):
    driver, _ = _retained_run()
    events = [dict(event) for event in _events(driver)]
    marker = _named(events, "sync_replaced_by_resize")[0]
    switch = next(event for event in events if event["name"] == "resize_switch_begin")
    finish = next(event for event in events if event["name"] == "resize_switch_end")
    publication = next(
        event for event in events if event["name"] == "sync_outer_begin" and switch["ns"] <= event["ns"] <= finish["ns"]
    )
    if fault == "missing_marker":
        events.remove(marker)
    elif fault == "duplicate_marker":
        events.append(dict(marker))
    elif fault == "missing_transfer":
        events = [
            event
            for event in events
            if not (event["name"] == "transfer_end" and event.get("sync_id") == publication["sync_id"])
        ]
    elif fault == "wrong_version":
        publication["weight_version"] += 1
    elif fault == "rejected":
        _named(events, "resize_proposal")[0]["decision"] = "rejected"
    else:
        events.append(dict(publication, sync_id="duplicate-publication"))
    with pytest.raises(ValueError):
        _analyze(events)
