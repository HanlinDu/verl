# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
"""CPU execution of production lifecycle methods, replacing Ray/device/collective boundaries."""

import ast
import asyncio
import importlib.util
import json
import logging
import os
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "verl/checkpoint_engine/base.py"
NCCL = ROOT / "verl/checkpoint_engine/nccl_checkpoint_engine.py"


def _load(path, names, namespace):
    namespace.setdefault("__name__", __name__)
    tree = ast.parse(path.read_text())
    nodes = [node for node in tree.body if getattr(node, "name", None) in names]
    for node in nodes:
        if isinstance(node, ast.ClassDef):
            node.bases = []
            node.decorator_list = [
                decorator
                for decorator in node.decorator_list
                if isinstance(decorator, ast.Name) and decorator.id == "dataclass"
            ]
            for method in node.body:
                if isinstance(method, ast.FunctionDef | ast.AsyncFunctionDef):
                    method.decorator_list = [
                        decorator
                        for decorator in method.decorator_list
                        if isinstance(decorator, ast.Name) and decorator.id in {"classmethod", "staticmethod"}
                    ]
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[])),
            str(path),
            "exec",
        ),
        namespace,
    )
    return namespace


class _Ref:
    def __init__(self, value=None, error=None):
        self.value, self.error = value, error


class _Socket:
    def __init__(self):
        self.closed = False

    def close(self, linger=0):
        self.closed = True

    def bind(self, address):
        self.address = address

    connect = bind

    def setsockopt(self, *args, **kwargs):
        pass

    setsockopt_string = setsockopt
    send_string = setsockopt
    send_pyobj = setsockopt


class _Context:
    def __init__(self, runtime):
        self.runtime, self.terminated = runtime, False
        runtime.contexts.append(self)

    def socket(self, kind):
        self.sock = _Socket()
        return self.sock

    def term(self):
        self.terminated = True


class _NativeComm:
    def __init__(self, runtime, worker):
        self.runtime, self.worker = runtime, worker
        self.destroyed = False

    def destroy(self):
        self.runtime.destroy_attempts.append(self.worker)
        if self.worker in self.runtime.destroy_fail:
            raise RuntimeError("native destruction failed")
        self.destroyed = True


class _NativeGroup:
    def __init__(self, runtime, rank, world_size):
        self.runtime, self.rank, self.world_size = runtime, rank, world_size
        self._dev_comm_map = {}

    def destroy_group(self):
        for comms in self._dev_comm_map.values():
            for comm in comms:
                comm.destroy()
        self._dev_comm_map = None


class _Runtime:
    def __init__(self, record_dir=None):
        self.current = None
        self.contexts, self.calls, self.get_timeouts = [], [], []
        self.registries, self.workers = {}, {}
        self.init_fail, self.barrier_fail, self.destroy_fail, self.transfer_fail = set(), set(), set(), set()
        self.partial_native_fail = set()
        self.close_dispatch_fail = set()
        self.native_created, self.destroy_attempts = [], []
        self.events = []
        self.group_starts, self.group_ends, self.stores = [], [], []
        self.recorder_event_failures = set()
        self.record_dir = record_dir
        spec = importlib.util.spec_from_file_location(
            "lifecycle_test_weight_sync", ROOT / "verl/checkpoint_engine/weight_sync.py"
        )
        observation = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(observation)
        self.record = observation.record_sync_event
        self.nccl_util = SimpleNamespace(
            create_nccl_communicator=self.create_native,
            groupStart=self.group_start,
            groupEnd=self.group_end,
            get_nccl_unique_id=lambda: b"uid",
        )
        self.collective = SimpleNamespace(
            init_collective_group=self.init,
            destroy_collective_group=self.destroy,
            is_group_initialized=lambda name: name in self.registry,
            barrier=self.barrier,
            broadcast=self.broadcast,
        )
        self.collective_impl = SimpleNamespace(_group_mgr=SimpleNamespace())
        self.ray = SimpleNamespace(
            get=self.get,
            get_runtime_context=lambda: SimpleNamespace(
                get_actor_id=lambda: self.current,
                get_node_id=lambda: self.workers[self.current].node,
            ),
            get_gpu_ids=lambda: [self.workers[self.current].gpu],
            util=SimpleNamespace(get_node_ip_address=lambda: "127.0.0.1"),
            __version__="cpu-test",
        )
        cuda = SimpleNamespace(
            current_device=lambda: 0,
            get_device_properties=lambda device: SimpleNamespace(uuid=f"GPU-{self.workers[self.current].gpu}"),
            empty_cache=lambda: None,
            synchronize=lambda: None,
        )
        self.device_torch = SimpleNamespace(
            zeros=lambda size, **kwargs: torch.zeros(size, dtype=kwargs["dtype"]),
            cuda=cuda,
            uint8=torch.uint8,
            bfloat16=torch.bfloat16,
        )
        namespace = {
            "asyncio": asyncio,
            "time": time,
            "uuid": uuid,
            "os": os,
            "dataclass": dataclass,
            "_PROCESS_INCARNATION": None,
            "_NATIVE_CREATION_LOCK": threading.Lock(),
            "threading": threading,
            "torch": self.device_torch,
            "cp": SimpleNamespace(zeros=self.device_torch.zeros, uint8=torch.uint8, asarray=lambda x: x),
            "ray": self.ray,
            "collective": self.collective,
            "collective_impl": self.collective_impl,
            "nccl_util": self.nccl_util,
            "patch": patch,
            "record_sync_event": self.scoped_record_event,
            "current_trace": lambda: None,
            "zmq": SimpleNamespace(Context=lambda: _Context(self), PUB=1, SUB=2, IPV6=3, SUBSCRIBE=4, SNDMORE=5),
            "get_free_port": lambda ip: (12345, None),
            "is_valid_ipv6_address": lambda ip: False,
            "logger": logging.getLogger(__name__),
        }
        _load(NCCL, {"MasterMetadata", "BroadcastOperation", "NCCLCheckpointEngine"}, namespace)
        self.engine_cls = namespace["NCCLCheckpointEngine"]
        self.engine_namespace = namespace
        self.registry_cls = SimpleNamespace(get=lambda backend: self.engine_cls)
        manager_namespace = {
            "asyncio": asyncio,
            "time": time,
            "uuid": uuid,
            "ray": self.ray,
            "_CHECKPOINT_CLEANUP_TIMEOUT_SECONDS": 30.0,
            "logging": logging,
            "import_external_libs": lambda _: None,
            "CheckpointEngineRegistry": self.registry_cls,
            "record_sync_event": self.record_event,
            "current_trace": lambda: None,
        }
        _load(BASE, {"CheckpointEngineManager"}, manager_namespace)
        self.manager_cls = manager_namespace["CheckpointEngineManager"]

    @property
    def registry(self):
        return self.registries[self.current]

    def select(self, worker):
        self.current = worker
        self.collective_impl._group_mgr._name_group_map = self.registries[worker]

    def record_event(self, context, event, **fields):
        if context is not None:
            self.events.append({**context, **fields, "event": event})
        self.record(context, event, **fields)

    def scoped_record_event(self, context, event, **fields):
        if event in self.recorder_event_failures:
            raise OSError(f"recorder failed for {event}")
        return self.record_event(context, event, **fields)

    def group_start(self):
        self.group_starts.append(self.current)

    def group_end(self):
        self.group_ends.append(self.current)

    def make_store(self):
        class _Store:
            def __init__(self):
                self.killed = False

        store = _Store()
        self.stores.append((self.current, store))
        return store

    def create_native(self, *args, **kwargs):
        comm = _NativeComm(self, self.current)
        self.native_created.append(comm)
        return comm

    def init(self, world_size, rank, backend, name):
        self.calls.append((self.current, "register", rank, world_size))
        if self.current in self.init_fail:
            raise RuntimeError("registration failed")
        assert name not in self.registry
        self.registry[name] = _NativeGroup(self, rank, world_size)
        # Ray creates the detached UID store at native creation time, not at group registration.

    def barrier(self, name):
        self.calls.append((self.current, "barrier"))
        group = self.registry[name]
        if group._dev_comm_map:
            if self.current in self.barrier_fail:
                raise RuntimeError("barrier failed")
            return
        if group.rank == 0:
            self.make_store()
        self.group_start()
        comm = self.nccl_util.create_nccl_communicator(group.world_size, "uid", group.rank)
        self.group_end()
        if self.current in self.partial_native_fail:
            raise RuntimeError("native cache insertion failed")
        group._dev_comm_map["0"] = [comm]
        if self.current in self.barrier_fail:
            raise RuntimeError("barrier failed")

    def destroy(self, name):
        self.calls.append((self.current, "destroy"))
        # Reproduce Ray's unregister-before-native-destroy behavior.
        group = self.registry.pop(name)
        had_native_resources = bool(group._dev_comm_map)
        group.destroy_group()
        self.calls.append((self.current, "release_store"))
        if had_native_resources:
            for identity, store in self.stores:
                if identity == self.current:
                    store.killed = True

    def broadcast(self, bucket, src_rank, group_name):
        if self.current in self.transfer_fail:
            raise RuntimeError("transfer failed")

    def get(self, refs, timeout=None):
        if timeout is not None:
            self.get_timeouts.append(timeout)
        if isinstance(refs, list):
            return [self.get(ref) for ref in refs]
        if refs.error is not None:
            raise refs.error
        return refs.value

    def worker(self, identity, gpu, master=False, rebuild=True):
        self.registries[identity] = {}
        worker = SimpleNamespace(identity=identity, gpu=gpu, node="node0", engine=None)
        self.workers[identity] = worker
        self.engine_namespace["_PROCESS_INCARNATION"] = None
        self.select(identity)
        worker.engine = self.engine_cls(bucket_size=16, is_master=master, rebuild_group=rebuild)
        return worker

    def groups(self, actors=2, receivers=2, rebuild=True):
        actor_workers = [self.worker(f"a{i}", i, master=i == 0, rebuild=rebuild) for i in range(actors)]
        rollout_workers = [self.worker(f"r{i}", actors + i, rebuild=rebuild) for i in range(receivers)]
        return _WorkerGroup(self, actor_workers), _WorkerGroup(self, rollout_workers)

    def manager(self, actor, rollout, reuse=True, record=False):
        config = SimpleNamespace(
            backend="nccl",
            custom_backend_module=None,
            reuse_group=reuse,
            record_weight_sync=record,
            weight_sync_record_dir=str(self.record_dir) if record else None,
        )
        return self.manager_cls(config, actor, [], rollout_wg=rollout)


class _WorkerGroup:
    def __init__(self, runtime, workers):
        self.runtime, self.workers = runtime, workers
        self.world_size = len(workers)

    def subgroup(self, indices):
        return _WorkerGroup(self.runtime, [self.workers[index] for index in indices])

    def execute_checkpoint_engine(self, method, **kwargs):
        refs = []
        for index, worker in enumerate(self.workers):
            self.runtime.select(worker.identity)
            action = method[index]
            self.runtime.calls.append((worker.identity, action))
            if action == "close" and worker.identity in self.runtime.close_dispatch_fail:
                raise RuntimeError("close dispatch failed")
            try:
                value = getattr(worker.engine, action)(**{key: values[index] for key, values in kwargs.items()})
                refs.append(_Ref(value))
            except Exception as exc:
                refs.append(_Ref(error=exc))
        return refs

    def update_weights(self, global_steps=None, mode=None):
        refs = []
        for worker in self.workers:
            self.runtime.select(worker.identity)
            self.runtime.calls.append((worker.identity, "transfer", global_steps, mode))
            error = RuntimeError("transfer failed") if worker.identity in self.runtime.transfer_fail else None
            refs.append(_Ref(error=error))
        return refs


def _sync(manager, version, label=None):
    asyncio.run(
        manager.update_weights(
            version if label is None else label,
            weight_version=version,
            trainer_step=version + 1,
        )
    )


def _close(manager, reason="shutdown"):
    asyncio.run(manager.close(reason=reason))


@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize("record", [False, True])
@pytest.mark.parametrize("traced", [False, True])
def test_managed_and_legacy_sync_emit_complete_matching_phases(tmp_path, monkeypatch, reuse, record, traced):
    runtime = _Runtime(tmp_path)
    actor, rollout = runtime.groups()
    manager = runtime.manager(actor, rollout, reuse=reuse, record=record)
    events = []

    def mark(name, **fields):
        events.append({"name": name, "ns": time.monotonic_ns(), "source": "driver", **fields})

    recorder = SimpleNamespace(mark=mark) if traced else None
    monkeypatch.setitem(manager.update_weights.__func__.__globals__, "current_trace", lambda: recorder)
    spec = importlib.util.spec_from_file_location("sync_contract", ROOT / "scripts/unified_trace_sync.py")
    analyzer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(analyzer)
    _sync(manager, 0)
    _sync(manager, 1)
    assert len([call for call in runtime.calls if call[1] == "transfer"]) == 8
    if traced:
        assert len(analyzer.analyze_sync(events)) == 2
        outers = [event for event in events if event["name"] == "sync_outer_begin"]
        assert [event["weight_version"] for event in outers] == [0, 1]
        if reuse or record:
            assert manager._sync_context["sync_id"] == outers[-1]["sync_id"]
            successes = [event for event in runtime.events if event["event"] == "sync_success"]
            assert [event["sync_id"] for event in successes] == [event["sync_id"] for event in outers]
        incomplete = [event for event in events if event["name"] != "prepare_group_begin"]
        with pytest.raises(ValueError, match="prepare_group_begin"):
            analyzer.analyze_sync(incomplete)
    else:
        assert events == []
    _close(manager)


@pytest.mark.parametrize("interruption", [KeyboardInterrupt, SystemExit])
def test_cleanup_interruption_cannot_replace_sync_failure(tmp_path, monkeypatch, interruption):
    runtime = _Runtime(tmp_path)
    actor, rollout = runtime.groups()
    manager = runtime.manager(actor, rollout, record=True)
    runtime.transfer_fail.add("a0")
    close = manager.close

    async def interrupt_cleanup(*, reason):
        assert reason == "sync_failure"
        raise interruption("cleanup interrupted")

    monkeypatch.setattr(manager, "close", interrupt_cleanup)
    with pytest.raises(RuntimeError, match="transfer failed") as caught:
        _sync(manager, 0)
    assert any("cleanup also failed" in note.lower() for note in caught.value.__notes__)
    assert not [event for event in runtime.events if event["event"] == "sync_success"]
    asyncio.run(close(reason="test_cleanup"))


def test_same_signature_retains_actual_objects_and_releases_each_buffer(tmp_path):
    runtime = _Runtime(tmp_path)
    actor, rollout = runtime.groups()
    manager = runtime.manager(actor, rollout, record=True)
    _sync(manager, 0, label=17)
    generation = manager._group_generation
    native = tuple(runtime.native_created)
    _sync(manager, 1, label=18)
    assert manager._group_generation == generation
    assert tuple(runtime.native_created) == native
    assert len(native) == 3  # sender + ordered receivers, not the other actor
    assert not any(comm.destroyed for comm in native)
    for worker in actor.workers + rollout.workers:
        assert worker.engine.send_buf is None and worker.engine.recv_buf is None
        assert worker.engine.sync_context["weight_version"] == 1
        assert worker.engine.sync_context["legacy_global_steps"] == 18
    events = [json.loads(line) for path in tmp_path.glob("*.jsonl") for line in path.read_text().splitlines()]
    assert len([e for e in events if e["event"] == "native_communicator_create_success"]) == 3
    created = [e for e in events if e["event"] == "native_communicator_create_success"]
    assert all(e["evidence_scope"] == "native_create_call" and e["native_object_id"] for e in created)
    assert all(e["evidence_scope"] == "registration_only" for e in events if e["event"] == "group_register_success")
    assert all(
        e["evidence_scope"] == "barrier_after_native_create" for e in events if e["event"] == "native_group_ready"
    )
    reused = [e for e in events if e["event"] == "native_group_reuse"]
    assert len(reused) == 3
    assert all(e["group_generation"] == generation and e["native_resources"] for e in reused)
    assert all(e["source_identity"]["actor_id"] == "a0" for e in reused)
    assert all(e["monotonic_ns"] > 0 and e["wall_time_ns"] > 0 and e["process_incarnation"] for e in events)
    membership = [e for e in events if e["event"] == "group_membership"]
    assert [e["group_reused"] for e in membership] == [False, True]
    assert [m["role"] for m in membership[0]["members"]] == ["actor", "actor", "receiver", "receiver"]
    _close(manager)
    _close(manager)
    assert all(comm.destroyed for comm in native)
    assert len([call for call in runtime.calls if call[1] == "destroy"]) == 3
    assert all(context.terminated and context.sock.closed for context in runtime.contexts)
    assert all(0 <= timeout <= 30 for timeout in runtime.get_timeouts)
    assert len([e for e in runtime.events if e["event"] == "native_group_destroy_success"]) == 3
    assert all(
        e["evidence_scope"] == "ray_group_destroy_and_native_map_release"
        for e in runtime.events
        if e["event"] == "native_group_destroy_success"
    )
    assert len([e for e in runtime.events if e["event"] == "buffers_released"]) == 12


@pytest.mark.parametrize("receivers", [1, 3])
def test_controlled_resize_closes_old_members_before_new_generation(receivers):
    runtime = _Runtime()
    actor, rollout = runtime.groups()
    old_manager = runtime.manager(actor, rollout)
    _sync(old_manager, 0)
    old_generation = old_manager._group_generation
    old_native = tuple(runtime.native_created)
    _close(old_manager, "resize")
    assert all(comm.destroyed for comm in old_native)
    assert all(worker.engine._closed for worker in actor.workers + rollout.workers)
    # Production resize replaces engine instances after close and creates a new manager.
    new_actor = _WorkerGroup(runtime, [runtime.worker(f"new-a{i}", i, master=i == 0) for i in range(2)])
    new_rollout = _WorkerGroup(runtime, [runtime.worker(f"new-r{i}", i + 2) for i in range(receivers)])
    new_manager = runtime.manager(new_actor, new_rollout)
    _sync(new_manager, 1)
    assert new_manager._group_generation != old_generation
    assert len(new_manager._group_signature[0]) == 2 + receivers
    _close(new_manager)


@pytest.mark.parametrize(
    "change",
    ["restart", "gpu", "node", "order", "actor_role", "same_size_replace", "native_replace", "native_loss"],
)
def test_unexpected_identity_or_native_change_fails_without_rebuild(change):
    runtime = _Runtime()
    actor, rollout = runtime.groups()
    manager = runtime.manager(actor, rollout)
    _sync(manager, 0)
    created = len(runtime.native_created)
    receiver = rollout.workers[0]
    if change == "restart":
        receiver.engine._incarnation = "restarted"
    elif change == "gpu":
        receiver.gpu = 99
    elif change == "node":
        receiver.node = "different-node"
    elif change == "order":
        rollout.workers.reverse()
    elif change == "actor_role":
        actor.workers[1].engine._incarnation = "non-sender-reconfigured"
    elif change == "same_size_replace":
        rollout.workers[0] = runtime.worker("replacement", receiver.gpu)
    elif change == "native_replace":
        runtime.registries[receiver.identity]["default"]._dev_comm_map["0"] = [_NativeComm(runtime, receiver.identity)]
    else:
        runtime.registries[receiver.identity].pop("default")
    with pytest.raises(RuntimeError):
        _sync(manager, 1)
    assert manager._closed
    assert len(runtime.native_created) == created
    assert not any(call[1] == "transfer" and call[2] == 1 for call in runtime.calls)
    assert len([call for call in runtime.calls if call[1] == "close"]) == 4
    if manager._owned_groups:
        assert all(worker.engine._closed for group in manager._owned_groups for worker in group.workers)
    assert all(comm.destroyed for comm in runtime.native_created)
    if change in {"restart", "actor_role"}:
        assert manager._close_error is not None
        assert not [event for event in runtime.events if event["event"] == "group_close_success"]


def test_mixed_health_fails_all_members_without_partial_reinitialization():
    runtime = _Runtime()
    actor, rollout = runtime.groups()
    manager = runtime.manager(actor, rollout)
    _sync(manager, 0)
    rollout.workers[0].engine._healthy = False
    with pytest.raises(RuntimeError, match="healthy generation"):
        _sync(manager, 1)
    assert len(runtime.native_created) == 3
    assert len([call for call in runtime.calls if call[1] == "register"]) == 3
    assert all(worker.engine._closed for worker in actor.workers + rollout.workers)


@pytest.mark.parametrize("failure", ["transfer", "register", "barrier", "native_cache"])
def test_partial_failures_close_every_participant_preserving_original_error(failure):
    runtime = _Runtime()
    actor, rollout = runtime.groups()
    manager = runtime.manager(actor, rollout)
    factory = runtime.nccl_util.create_nccl_communicator
    target = rollout.workers[0].identity
    field = {
        "transfer": "transfer_fail",
        "register": "init_fail",
        "barrier": "barrier_fail",
        "native_cache": "partial_native_fail",
    }[failure]
    expected = {
        "transfer": "transfer failed",
        "register": "registration failed",
        "barrier": "barrier failed",
        "native_cache": "native cache insertion failed",
    }[failure]
    getattr(runtime, field).add(target)
    with pytest.raises(RuntimeError, match=expected):
        _sync(manager, 0)
    assert runtime.nccl_util.create_nccl_communicator == factory
    assert all(worker.engine._closed for worker in actor.workers + rollout.workers)
    assert all(
        worker.engine.send_buf is None and worker.engine.recv_buf is None for worker in actor.workers + rollout.workers
    )
    assert all(comm.destroyed for comm in runtime.native_created)
    assert not [e for e in runtime.events if e["event"] == "sync_success"]
    assert len([call for call in runtime.calls if call[1] == "close"]) == 4
    count = len(runtime.native_created)
    with pytest.raises(RuntimeError, match="closed"):
        _sync(manager, 1)
    assert len(runtime.native_created) == count


def test_native_destruction_failure_is_sticky_not_successful_unregister():
    runtime = _Runtime()
    actor, rollout = runtime.groups()
    manager = runtime.manager(actor, rollout)
    _sync(manager, 0)
    runtime.destroy_fail.add("r0")
    with pytest.raises(RuntimeError, match="cleanup failed"):
        _close(manager)
    assert runtime.registries["r0"] == {}  # Ray unregisters before calling the failing native destroy.
    assert not [
        event
        for event in runtime.events
        if event["event"] == "native_group_destroy_success" and event["member"]["actor_id"] == "r0"
    ]
    assert [
        event
        for event in runtime.events
        if event["event"] == "native_group_destroy_failure" and event["member"]["actor_id"] == "r0"
    ]
    assert not [e for e in runtime.events if e["event"] == "group_close_success"]
    assert len([call for call in runtime.calls if call[1] == "close"]) == 4
    assert all(context.terminated for context in runtime.contexts)
    attempts = tuple(runtime.destroy_attempts)
    with pytest.raises(RuntimeError, match="cleanup failed"):
        _close(manager)
    runtime.select("r0")
    with pytest.raises(RuntimeError, match="cleanup failed"):
        rollout.workers[0].engine.close()
    assert tuple(runtime.destroy_attempts) == attempts


@pytest.mark.parametrize(
    "reuse,record,rebuild,expected",
    [(False, False, True, 6), (False, True, True, 6), (False, True, False, 3), (True, False, True, 3)],
)
def test_flags_preserve_legacy_group_policy(reuse, record, rebuild, expected, tmp_path):
    runtime = _Runtime(tmp_path)
    actor, rollout = runtime.groups(rebuild=rebuild)
    manager = runtime.manager(actor, rollout, reuse=reuse, record=record)
    _sync(manager, 0, label=17)
    _sync(manager, 1, label=18)
    assert len(runtime.native_created) == expected
    if not reuse and not record:
        assert all(worker.engine.sync_context is None for worker in actor.workers + rollout.workers)
        assert not runtime.events
        assert not list(tmp_path.glob("*.jsonl"))
    else:
        _close(manager)
        assert all(comm.destroyed for comm in runtime.native_created)
    if record and rebuild:
        memberships = [e for e in runtime.events if e["event"] == "group_membership"]
        assert memberships[0]["group_generation"] != memberships[1]["group_generation"]
        assert [e["group_reused"] for e in memberships] == [False, False]


def test_actual_send_method_propagates_collective_failure_without_publishing_success():
    runtime = _Runtime()
    actor, rollout = runtime.groups()
    manager = runtime.manager(actor, rollout)
    _sync(manager, 0)
    successful_syncs_before_fault = [event for event in runtime.events if event["event"] == "sync_success"]
    sender = actor.workers[0]
    runtime.select(sender.identity)
    sender.engine.prepare(managed_group=True, role="actor", role_rank=0, sync_context=sender.engine.sync_context)
    namespace = runtime.engine_namespace
    namespace["torch"] = torch  # split/merge run on real small CPU tensors.

    async def ensure_async_iterator(items):
        for item in items:
            yield item

    namespace["ensure_async_iterator"] = ensure_async_iterator
    _load(BASE, {"TensorMeta", "split_weight_chunks"}, namespace)
    # The engine's CUDA synchronization remains the device boundary, not a real GPU call.
    namespace["torch"] = runtime.device_torch
    runtime.transfer_fail.add(sender.identity)
    with pytest.raises(RuntimeError, match="transfer failed"):
        asyncio.run(
            sender.engine.send_weights(iter([("weight", torch.arange(4, dtype=torch.float32))]), global_steps=17)
        )
    _close(manager, "transfer_failure")
    assert sender.engine.send_buf is None and sender.engine.recv_buf is None
    assert len(runtime.native_created) == 3
    assert sender.engine.rank is None
    assert all(comm.destroyed for comm in runtime.native_created)
    assert [event for event in runtime.events if event["event"] == "sync_success"] == successful_syncs_before_fault


@pytest.mark.parametrize("version", [None, -1, True, 1.5])
def test_explicit_actual_version_required_before_any_action(version):
    runtime = _Runtime()
    actor, rollout = runtime.groups()
    manager = runtime.manager(actor, rollout)
    runtime.calls.clear()
    with pytest.raises(ValueError, match="actual weight_version"):
        asyncio.run(manager.update_weights(17, weight_version=version))
    assert not runtime.calls


def test_close_attempts_later_members_even_when_dispatch_itself_fails():
    runtime = _Runtime()
    actor, rollout = runtime.groups()
    manager = runtime.manager(actor, rollout)
    _sync(manager, 0)
    runtime.close_dispatch_fail.add("a0")
    with pytest.raises(RuntimeError, match="cleanup failed"):
        _close(manager)
    assert len([call for call in runtime.calls if call[1] == "close"]) == 4
    assert actor.workers[1].engine._closed
    assert all(worker.engine._closed for worker in rollout.workers)
    assert len(runtime.get_timeouts) == 3


def test_finalize_native_failure_is_not_retried_or_reported_as_success(tmp_path):
    runtime = _Runtime(tmp_path)
    actor, rollout = runtime.groups()
    manager = runtime.manager(actor, rollout, reuse=False, record=True)
    runtime.destroy_fail.add("r0")
    with pytest.raises(RuntimeError, match="NCCL native cleanup failed"):
        _sync(manager, 0)
    assert runtime.destroy_attempts.count("r0") == 1
    assert all(worker.engine._closed for worker in actor.workers + rollout.workers)
    assert manager._close_error is not None
    assert not [event for event in runtime.events if event["event"] in {"sync_success", "group_close_success"}]


def test_close_timeout_is_bounded_and_not_treated_as_complete():
    runtime = _Runtime()
    actor, rollout = runtime.groups()
    manager = runtime.manager(actor, rollout)
    _sync(manager, 0)
    original_get = runtime.ray.get
    bounded = []

    def timeout_get(ref, timeout=None):
        if timeout is not None:
            bounded.append(timeout)
            raise TimeoutError("worker did not confirm cleanup")
        return original_get(ref)

    runtime.ray.get = timeout_get
    with pytest.raises(RuntimeError, match="cleanup failed"):
        _close(manager)
    assert len(bounded) == 4 and all(0 <= value <= 30 for value in bounded)
    assert len([call for call in runtime.calls if call[1] == "close"]) == 4
    assert not [event for event in runtime.events if event["event"] == "group_close_success"]


def test_managed_receiver_worker_executes_application_helper_only_for_context():
    calls = []

    async def helper(engine, adapter, global_steps):
        calls.append((engine, adapter, global_steps))

    worker_type = _load(BASE, {"CheckpointEngineWorker"}, {"apply_received_weights": helper})["CheckpointEngineWorker"]
    worker = worker_type.__new__(worker_type)
    worker.checkpoint_engine = SimpleNamespace(sync_context={"weight_version": 7})
    worker.server_adapter = object()
    asyncio.run(worker.update_weights(global_steps=17))
    assert calls == [(worker.checkpoint_engine, worker.server_adapter, 17)]

    def receive_weights(*, global_steps):
        calls.append(("receive", global_steps))
        return iter([("parameter", 3)])

    async def update_weights(weights, *, global_steps):
        calls.append(("apply", list(weights), global_steps))

    worker.checkpoint_engine = SimpleNamespace(receive_weights=receive_weights)
    worker.server_adapter = SimpleNamespace(update_weights=update_weights)
    asyncio.run(worker.update_weights(global_steps=18))
    assert calls[-2:] == [("receive", 18), ("apply", [("parameter", 3)], 18)]


def test_reentrant_native_creation_fails_closed_without_replacing_factory():
    runtime = _Runtime()
    actor, rollout = runtime.groups()
    manager = runtime.manager(actor, rollout)
    runtime.engine_namespace["_NATIVE_CREATION_LOCK"] = threading.Lock()
    runtime.engine_namespace["_NATIVE_CREATION_LOCK"].acquire()
    factory = runtime.nccl_util.create_nccl_communicator
    with pytest.raises(RuntimeError, match="Concurrent/reentrant"):
        _sync(manager, 0)
    assert runtime.nccl_util.create_nccl_communicator == factory
    assert not runtime.native_created
    assert all(worker.engine._closed for worker in actor.workers + rollout.workers)


@pytest.mark.parametrize("recorder_event", ["native_communicator_create_begin", "native_communicator_create_success"])
def test_recorder_fault_deferred_until_created_communicator_is_mapped(recorder_event, tmp_path):
    runtime = _Runtime(tmp_path)
    actor, rollout = runtime.groups()
    manager = runtime.manager(actor, rollout, record=True)
    runtime.recorder_event_failures.add(recorder_event)
    with pytest.raises(OSError, match="recorder failed"):
        asyncio.run(manager.update_weights(0, weight_version=0, trainer_step=1))
    sender = actor.workers[0]
    assert sender.engine._closed
    assert runtime.group_ends.count(sender.identity) == 1
    assert runtime.registries[sender.identity] == {}
    sender_resources = [comm for comm in runtime.native_created if comm.worker == sender.identity]
    assert len(sender_resources) == 1 and sender_resources[0].destroyed
    assert all(comm.destroyed for comm in runtime.native_created)
    assert all(worker.engine._closed for worker in actor.workers + rollout.workers)
    assert not [event for event in runtime.events if event["event"] == "sync_success"]
    assert [event for event in runtime.events if event["event"] == "sync_failure"]
    # Fail-closed cleanup may legitimately succeed; success is only forbidden for the sync itself.
    rank_zero_stores = [store for identity, store in runtime.stores if identity == sender.identity]
    assert len(rank_zero_stores) == 1 and rank_zero_stores[0].killed


@pytest.mark.parametrize("failure", ["factory", "native_cache"])
def test_rank_zero_partial_native_failure_never_claims_cleanup_success(failure, monkeypatch, tmp_path):
    runtime = _Runtime(tmp_path)
    actor, rollout = runtime.groups()
    manager = runtime.manager(actor, rollout, record=True)
    sender = actor.workers[0]
    original_error = RuntimeError("native factory failed")
    if failure == "factory":

        def fail_factory(*args, **kwargs):
            raise original_error

        monkeypatch.setattr(runtime.nccl_util, "create_nccl_communicator", fail_factory)
    else:
        runtime.partial_native_fail.add(sender.identity)
    expected = "native factory failed" if failure == "factory" else "native cache insertion failed"
    with pytest.raises(RuntimeError, match=expected) as caught:
        _sync(manager, 0)
    if failure == "factory":
        assert caught.value is original_error
    assert manager._close_error is not None
    assert "initialization resources cannot be confirmed released" in str(manager._close_error)
    assert not [event for event in runtime.events if event["event"] in {"sync_success", "group_close_success"}]
    assert not [
        event
        for event in runtime.events
        if event["event"] == "native_group_destroy_success" and event["member"]["actor_id"] == sender.identity
    ]
    stores = [store for identity, store in runtime.stores if identity == sender.identity]
    assert len(stores) == 1 and not stores[0].killed
    assert all(comm.destroyed for comm in runtime.native_created)
    assert all(worker.engine._closed for worker in actor.workers + rollout.workers)
    assert all(
        worker.engine.send_buf is None and worker.engine.recv_buf is None for worker in actor.workers + rollout.workers
    )
    attempts = list(runtime.destroy_attempts)
    calls = list(runtime.calls)
    with pytest.raises(RuntimeError) as repeated:
        _close(manager)
    assert repeated.value is manager._close_error
    assert runtime.destroy_attempts == attempts and runtime.calls == calls
