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
import itertools
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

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


def _emit_sync_outer(trace, step, weight_version, target_version):
    """Emit one complete non-naive sync_outer group (manager event contract).

    The recorder stamps each mark strictly later than the previous one, so the
    group is nested between the caller's ``sync_begin`` and ``sync_end`` (or
    between ``resize_switch_begin``/``end`` for a switch extra sync).
    """
    del weight_version, target_version  # versions are carried by driver sync events
    sync_id = f"sync-{next(SYNC_COUNTER)}"
    policy = False
    trace.mark("sync_outer_begin", sync_id=sync_id, step=step, backend="nccl", naive=False)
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
        # Stand-in for the expensive actor update: preserve the real base
        # trainer's version bookkeeping and actor_update_* event contract.
        trace = getattr(driver, "_trace", None)
        before = getattr(driver, "_trace_actor_version", 0)
        consumed = getattr(driver, "_trace_active_batch", 0)
        if trace is not None:
            trace.mark("actor_update_begin", step=driver.global_steps, batch=consumed, version_before=before)
        driver._trace_actor_version = before + 1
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

    async def _apply_dynamic_resize_hard_switch(*, item, required_action):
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
            _emit_sync_outer(trace, driver.global_steps, 0, 0)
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
