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

"""Real small-tensor application evidence without optional GPU-engine imports."""

import ast
import asyncio
import importlib.util
import json
import logging
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Generator

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]


def _load_file(name, relative_path):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sync = _load_file("isolated_weight_sync", "verl/checkpoint_engine/weight_sync.py")
buffers = _load_file("isolated_buffer_updates", "verl/workers/rollout/vllm_rollout/weight_update_utils.py")


def _load_methods(path, owner, names, **namespace):
    tree = ast.parse((ROOT / path).read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == owner)
    cls.bases, cls.keywords, cls.decorator_list = [], [], []
    cls.body = [node for node in cls.body if getattr(node, "name", None) in names]
    for node in cls.body:
        node.decorator_list = []
    module = ast.Module(body=[cls], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(ROOT / path), "exec"), namespace)
    return namespace[owner]


def _helper_with_recorder(recorder, failure_recorder):
    """Load the production helper with only its recorder injected."""
    return _load_file(
        f"isolated_weight_sync_{recorder.__name__}",
        "verl/checkpoint_engine/weight_sync.py",
    )


def _context(tmp_path, version=3, legacy=17):
    return {
        "sync_id": "sync-test",
        "weight_version": version,
        "trainer_step": 18,
        "legacy_global_steps": legacy,
        "group_generation": "generation-test",
        "record_dir": str(tmp_path),
    }


def _events(tmp_path):
    return [json.loads(line) for path in tmp_path.glob("weight-sync-*.jsonl") for line in path.read_text().splitlines()]


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(2, 3))
        self.b = torch.nn.Parameter(torch.zeros(1))

    @torch.no_grad()
    def load_weights(self, weights):
        parameters = dict(self.named_parameters())
        loaded = set()
        for name, tensor in weights:
            parameters[name].copy_(tensor)
            loaded.add(name)
        return loaded


def _runtime(
    monkeypatch,
    *,
    transform=None,
    receive_error=None,
    event_recorder=None,
    sender_boundary=None,
    device=None,
    device_uuid_resolver=None,
):
    """Run production adapter + loader; replace only IPC/vLLM service boundaries."""
    state = SimpleNamespace(buckets=[], rpc=[], labels=[], cache_clears=0, transforms=0, acks=0, callback_raised=False)
    model = _Model()

    class Receiver:
        def __init__(self, **kwargs):
            pass

        def receive_weights(self, on_bucket_received):
            for index, bucket in enumerate(state.buckets):
                try:
                    on_bucket_received(bucket)
                except BaseException:
                    state.callback_raised = True
                    raise
                # Mirrors the real receiver: ACK only after callback completion.
                state.acks += 1
                if receive_error is not None and index == 0:
                    raise receive_error

    def process_weights_after_loading(loaded_model, model_config, device):
        state.transforms += 1
        if transform is not None:
            transform(loaded_model)

    modules = {
        "vllm.platforms": {"current_platform": SimpleNamespace(device_type="cpu")},
        "vllm.model_executor.model_loader.utils": {"process_weights_after_loading": process_weights_after_loading},
        "verl.workers.rollout.vllm_rollout.bucketed_weight_transfer": {"BucketedWeightReceiver": Receiver},
    }
    for name, fields in modules.items():
        module = ModuleType(name)
        module.__dict__.update(fields)
        monkeypatch.setitem(sys.modules, name, module)

    loader_cls = _load_methods(
        "verl/workers/rollout/vllm_rollout/utils.py",
        "vLLMColocateWorkerExtension",
        {"update_weights_from_ipc", "_update_weights_from_ipc", "_update_weights", "_apply_buffer_updates_all_models"},
        torch=torch,
        LoadedWeightObserver=sync.LoadedWeightObserver,
        record_sync_event=event_recorder or sync.record_sync_event,
        record_sync_failure=sync.record_sync_failure,
        split_buffer_updates=buffers.split_buffer_updates,
        apply_buffer_updates=buffers.apply_buffer_updates,
        is_fp8_model=lambda _: False,
        patch_vllm_moe_model_weight_loader=lambda _: None,
        is_npu_available=False,
        get_torch_device=lambda: SimpleNamespace(current_device=lambda: 1),
        get_device_uuid=device_uuid_resolver or (lambda index: f"GPU-test-{index}"),
        logger=logging.getLogger(__name__),
    )
    loader = loader_cls()
    loader.model_runner = SimpleNamespace(model=model, vllm_config=SimpleNamespace())
    loader.device, loader.local_rank = device if device is not None else torch.device("cpu"), 0
    loader._is_qat_model = loader._is_modelopt_qat = False
    loader._iter_all_models = lambda: iter([model])
    loader._iter_all_models_with_config = lambda: iter([(model, None)])
    loader._get_zmq_handle = lambda: "isolated-cpu-ipc-boundary"

    class Sender:
        def __init__(self, **kwargs):
            pass

        async def async_send_weights(self, weights):
            if sender_boundary is not None:
                return await sender_boundary(weights, state)
            state.buckets.clear()
            if hasattr(weights, "__aiter__"):
                async for name, tensor in weights:
                    state.buckets.append([(name, tensor.detach().clone())])
            else:
                for name, tensor in weights:
                    state.buckets.append([(name, tensor.detach().clone())])

    adapter_cls = _load_methods(
        "verl/workers/rollout/vllm_rollout/vllm_rollout.py",
        "ServerAdapter",
        {"update_weights"},
        torch=torch,
        Generator=Generator,
        time=time,
        _validate_context=sync._validate_context,
        BucketedWeightSender=Sender,
        _should_expand_vllm_moe_params=lambda: False,
        logger=logging.getLogger(__name__),
    )
    adapter = adapter_cls()
    adapter.supports_weight_sync_observation = True
    adapter.config = SimpleNamespace(checkpoint_engine=SimpleNamespace(update_weights_bucket_megabytes=1))
    adapter.zmq_handle, adapter.use_shm = "isolated-cpu-ipc-boundary", False
    adapter._has_server, adapter.replica_rank, adapter.rollout_rank = True, 0, 0

    async def clear_cache():
        state.cache_clears += 1

    async def set_global_steps(value):
        state.labels.append(value)

    adapter.server_handle = SimpleNamespace(
        clear_kv_cache=SimpleNamespace(remote=clear_cache), set_global_steps=SimpleNamespace(remote=set_global_steps)
    )

    async def execute(method, non_block=False, kwargs=None):
        state.rpc.append((method, non_block, kwargs))

        async def existing_rpc_result():
            loader.update_weights_from_ipc(**kwargs)

        return existing_rpc_result()

    adapter._execute_method = execute
    return model, loader, adapter, state


def _engine(weights, context):
    engine = SimpleNamespace(sync_context=context, received_labels=[])

    def receive_weights(*, global_steps):
        engine.received_labels.append(global_steps)

        async def received():
            for item in weights:
                yield item

        return received()

    engine.receive_weights = receive_weights
    return engine


def test_actual_loaded_parameters_publish_independent_version_without_changing_legacy_label(monkeypatch, tmp_path):
    model, loader, adapter, state = _runtime(monkeypatch)
    source = [("w", torch.arange(6.0).reshape(2, 3)), ("b", torch.tensor([9.0]))]
    unchanged = [tensor.clone() for _, tensor in source]
    context = _context(tmp_path, version=3, legacy=17)
    context.update(member={"role": "receiver", "role_rank": 0}, rank=1)
    engine = _engine(source, context)
    asyncio.run(sync.apply_received_weights(engine, adapter, 17))
    for (name, tensor), original in zip(source, unchanged, strict=True):
        assert torch.equal(dict(model.named_parameters())[name], original)
        assert torch.equal(tensor, original)
    assert engine.received_labels == [17]
    assert state.labels == [17]
    assert state.cache_clears == state.transforms == 1
    assert loader.weight_version == adapter.weight_version == 3
    assert len(state.rpc) == 1  # context rides the original bucket-load RPC
    assert state.rpc[0][2]["weight_sync_context"] == context
    assert "weight_sync_skip_observation" not in state.rpc[0][2]
    event = next(item for item in _events(tmp_path) if item["event"] == "weight_apply_complete")
    assert event["legacy_global_steps"] == 17
    assert event["applied_weight_version"] == 3
    assert event["coordinator_member"] == context["member"]
    assert event["coordinator_rank"] == context["rank"]
    assert "member" not in event and "rank" not in event
    assert event["inference_local_rank"] == 0
    assert event["inference_device"] == "cpu"
    loaded = event["loaded_models"][0]
    assert loaded["proof_strength"] == "full-small"
    assert loaded["exact_compare_count"] == 2
    assert loaded["compared_element_count"] == 7
    assert loaded["skipped_layout_count"] == 0
    assert loaded["parameter_count"] == event["received"]["parameter_count"] == 2
    assert loaded["parameter_numel"] == event["received"]["parameter_numel"] == 7
    assert loaded["manifest"] == event["received"]["manifest"]


@pytest.mark.parametrize(("device", "device_index"), [("cuda:3", 3), ("cuda", 1)])
def test_cuda_observation_uses_boolean_platform_flag_and_actual_device_index(
    monkeypatch, tmp_path, device, device_index
):
    model, loader, adapter, state = _runtime(monkeypatch, device=torch.device(device))
    source = [("w", torch.ones(2, 3)), ("b", torch.tensor([4.0]))]
    engine = _engine(source, _context(tmp_path))
    asyncio.run(sync.apply_received_weights(engine, adapter, 17))
    assert torch.equal(model.w, source[0][1])
    assert state.acks == len(source)
    assert loader.weight_version == adapter.weight_version == 3
    event = next(item for item in _events(tmp_path) if item["event"] == "weight_apply_complete")
    assert event["inference_device_uuid"] == f"GPU-test-{device_index}"
    assert event["inference_device"] == device


@pytest.mark.parametrize("error_type", [OSError, RuntimeError, KeyboardInterrupt, SystemExit])
def test_device_identity_failure_drains_buckets_without_loading_or_publishing(monkeypatch, tmp_path, error_type):
    original = error_type("device identity unavailable")

    def fail(index):
        raise original

    model, loader, adapter, state = _runtime(monkeypatch, device=torch.device("cuda:0"), device_uuid_resolver=fail)
    state.buckets = [[("w", torch.ones(2, 3))], [("b", torch.tensor([4.0]))]]
    with pytest.raises(error_type) as raised:
        loader.update_weights_from_ipc(weight_sync_context=_context(tmp_path))
    assert raised.value is original
    assert state.acks == 2
    assert state.callback_raised is False
    assert state.transforms == 0
    assert torch.count_nonzero(model.w) == torch.count_nonzero(model.b) == 0
    assert not hasattr(loader, "weight_version")
    assert not hasattr(adapter, "weight_version")
    events = _events(tmp_path)
    assert [event["event"] for event in events] == ["weight_apply_failed"]
    assert events[0]["error_type"] == error_type.__name__


def test_device_identity_error_survives_secondary_drain_failure(monkeypatch, tmp_path):
    original = OSError("device identity unavailable")

    def fail(index):
        raise original

    model, loader, adapter, state = _runtime(
        monkeypatch,
        device=torch.device("cuda:0"),
        device_uuid_resolver=fail,
        receive_error=RuntimeError("secondary drain failure"),
    )
    state.buckets = [[("w", torch.ones(2, 3))], [("b", torch.tensor([4.0]))]]
    with pytest.raises(OSError) as raised:
        loader.update_weights_from_ipc(weight_sync_context=_context(tmp_path))
    assert raised.value is original
    assert any("secondary drain failure" in note for note in original.__notes__)
    assert state.acks == 1
    assert not hasattr(loader, "weight_version")
    assert [event["event"] for event in _events(tmp_path)] == ["weight_apply_failed"]


def test_disabled_path_keeps_exact_legacy_calls_and_never_samples(monkeypatch, tmp_path):
    def unexpected_sample(*args):
        raise AssertionError("disabled path must not sample or copy for observation")

    monkeypatch.setattr(sync, "_tensor_sample", unexpected_sample)
    model, loader, adapter, state = _runtime(monkeypatch)
    source = [("w", torch.ones(2, 3)), ("b", torch.tensor([4.0]))]
    engine = _engine(source, None)
    asyncio.run(sync.apply_received_weights(engine, adapter, 17))
    assert torch.equal(model.w, source[0][1])
    assert torch.equal(model.b, source[1][1])
    assert engine.received_labels == state.labels == [17]
    assert state.rpc[0][2] == {"use_shm": False}
    assert not hasattr(loader, "weight_version")
    assert not hasattr(adapter, "weight_version")
    assert not _events(tmp_path)


@pytest.mark.parametrize("stage", ["receive", "transform", "sample"])
def test_failed_real_application_never_publishes_version(monkeypatch, tmp_path, stage):
    original = RuntimeError(f"injected {stage} failure")

    @torch.no_grad()
    def transform(model):
        if stage == "transform":
            raise original
        if stage == "sample":
            model.w[0, 0] += 1  # corruption after loading, not the receive buffer

    model, loader, adapter, state = _runtime(
        monkeypatch, transform=transform, receive_error=original if stage == "receive" else None
    )
    source = [("w", torch.ones(2, 3)), ("b", torch.tensor([4.0]))]
    engine = _engine(source, _context(tmp_path))
    with pytest.raises((RuntimeError, ValueError)) as raised:
        asyncio.run(sync.apply_received_weights(engine, adapter, 17))
    if stage != "sample":
        assert raised.value is original
    else:
        assert "actual loaded parameter sample differs" in str(raised.value)
        assert source[0][1][0, 0].item() == 1  # compared actual loaded storage
    events = _events(tmp_path)
    assert not any(item["event"] in {"weight_apply_complete", "receive_apply_complete"} for item in events)
    assert {"weight_apply_failed", "receive_apply_failed"} <= {item["event"] for item in events}
    assert not hasattr(loader, "weight_version")
    assert not hasattr(adapter, "weight_version")
    assert state.labels == []


def test_incomplete_iterator_cannot_publish_success(tmp_path):
    model = _Model()

    class IncompleteAdapter:
        supports_weight_sync_observation = True

        async def update_weights(self, weights, global_steps, weight_sync_context):
            iterator = weights.__aiter__()
            name, tensor = await anext(iterator)
            model.load_weights([(name, tensor)])
            await iterator.aclose()

    source = [("w", torch.ones(2, 3)), ("b", torch.tensor([4.0]))]
    engine = _engine(source, _context(tmp_path))
    with pytest.raises(RuntimeError, match="before exhausting"):
        asyncio.run(sync.apply_received_weights(engine, IncompleteAdapter(), 17))
    assert torch.equal(model.w, source[0][1])
    assert model.b.item() == 0
    assert [item["event"] for item in _events(tmp_path)] == ["receive_apply_begin", "receive_apply_failed"]


def test_sampling_is_bounded_and_not_full_proof():
    source = torch.arange(128.0)
    model = torch.nn.Module()
    model.register_parameter("w", torch.nn.Parameter(source.clone()))
    observer = sync.LoadedWeightObserver()
    observer.observe("w", source)
    result = observer.complete([model])["loaded_models"][0]
    assert result["proof_strength"] == "sampled-match"
    assert result["compared_element_count"] == 64
    sampled = set(result["samples"][0]["indices"])
    unsampled = next(index for index in range(source.numel()) if index not in sampled)
    with torch.no_grad():
        model.w[unsampled] += 1
    assert observer.complete([model])["loaded_models"][0]["proof_strength"] == "sampled-match"
    with torch.no_grad():
        model.w[0] += 1
    with pytest.raises(ValueError, match="actual loaded parameter sample differs"):
        observer.complete([model])


def test_metadata_checks_and_unmapped_loaded_evidence_are_not_equality_proof():
    observer = sync.LoadedWeightObserver()
    observer.observe("source_only", torch.ones(2))
    observer.observe("different_shape", torch.ones(2))
    observer.observe("different_dtype", torch.ones(2, dtype=torch.float64))
    model = torch.nn.Module()
    model.register_parameter("packed", torch.nn.Parameter(torch.arange(3.0)))
    model.register_parameter("different_shape", torch.nn.Parameter(torch.ones(3)))
    model.register_parameter("different_dtype", torch.nn.Parameter(torch.ones(2)))
    result = observer.complete([model])["loaded_models"][0]
    assert result["proof_strength"] == "not-comparable"
    assert result["exact_compare_count"] == 0
    assert result["skipped_layout_count"] == 3
    assert result["missing_source_names"] == ["source_only"]
    assert result["shape_mismatches"] == ["different_shape"]
    assert result["dtype_mismatches"] == ["different_dtype"]
    assert result["samples"]  # evidence is from actual parameters despite no comparable source layout
    assert all(not item["compared_to_source"] for item in result["samples"])
    with pytest.raises(ValueError, match="duplicate weight"):
        observer.observe("source_only", torch.ones(2))


def test_recording_errors_are_not_silent_or_allowed_to_mask_apply_errors(caplog, tmp_path):
    context = _context(tmp_path / "not-a-directory")
    Path(context["record_dir"]).write_text("file")
    sync.record_sync_event(None, "disabled")
    sync.record_sync_event({"record_dir": None}, "disabled")
    with pytest.raises(FileExistsError):
        sync.record_sync_event(context, "cannot-record")
    original = RuntimeError("real apply failure")
    sync.record_sync_failure(context, "apply-failed", original)
    if callable(getattr(original, "add_note", None)):
        assert "recording also failed" in original.__notes__[0]
    else:
        assert "recording also failed; preserving original RuntimeError: real apply failure" in caplog.text


def test_failure_recording_logs_when_exception_notes_are_unavailable(caplog, tmp_path):
    class Python310Error(RuntimeError):
        add_note = None

    context = _context(tmp_path / "not-a-directory")
    Path(context["record_dir"]).write_text("file")
    original = Python310Error("original application error")
    sync.record_sync_failure(context, "apply-failed", original)
    assert "preserving original Python310Error: original application error" in caplog.text
    assert any(record.exc_info[1].__class__ is FileExistsError for record in caplog.records)
    assert not getattr(original, "__notes__", None)


def test_event_identity_and_monotonic_times_are_local_process_evidence(tmp_path):
    context = _context(tmp_path)
    sync.record_sync_event(context, "begin")
    sync.record_sync_event(context, "end")
    events = _events(tmp_path)
    assert len(list(tmp_path.glob("weight-sync-*.jsonl"))) == 1
    assert events[0]["pid"] == events[1]["pid"]
    assert events[0]["node"] == events[1]["node"]
    assert events[0]["process_incarnation"] == events[1]["process_incarnation"]
    assert events[0]["monotonic_ns"] <= events[1]["monotonic_ns"]
    assert all(item["wall_time_ns"] > 0 for item in events)


@pytest.mark.parametrize("error_on_send", [False, True])
def test_sender_observes_actual_consumed_tensors_and_never_marks_failed_send_success(tmp_path, error_on_send):
    source = [("w", torch.arange(6.0).reshape(2, 3)), ("b", torch.tensor([4.0]))]
    sink, labels = [], []
    context = _context(tmp_path)
    original = RuntimeError("send failed after consuming tensors")

    async def send_weights(weights, *, global_steps):
        labels.append(global_steps)
        for name, tensor in weights:
            sink.append((name, tensor.detach().clone()))
        if error_on_send:
            raise original

    cls = _load_methods(
        "verl/workers/engine_workers.py",
        "ActorRolloutRefWorker",
        {"update_weights"},
        WeightSyncManifest=sync.WeightSyncManifest,
        apply_received_weights=sync.apply_received_weights,
        record_sync_event=sync.record_sync_event,
        record_sync_failure=sync.record_sync_failure,
        logger=logging.getLogger(__name__),
    )
    worker = cls()
    worker.config = SimpleNamespace(rollout=SimpleNamespace(checkpoint_engine=SimpleNamespace(backend="nccl")))
    worker.actor = SimpleNamespace(engine=SimpleNamespace(get_per_tensor_param=lambda: (iter(source), None)))
    worker.checkpoint_engine = SimpleNamespace(rank=0, sync_context=context, send_weights=send_weights)
    if error_on_send:
        with pytest.raises(RuntimeError) as raised:
            asyncio.run(worker.update_weights(global_steps=17))
        assert raised.value is original
    else:
        asyncio.run(worker.update_weights(global_steps=17))
    assert labels == [17]
    assert len(sink) == len(source)
    assert all(
        left_name == right_name and torch.equal(left, right)
        for (left_name, left), (right_name, right) in zip(sink, source, strict=True)
    )
    events = _events(tmp_path)
    assert [item["event"] for item in events] == [
        "weight_send_begin",
        "weight_send_failed" if error_on_send else "weight_send_complete",
    ]
    if not error_on_send:
        assert events[-1]["sent"]["parameter_count"] == 2
        assert events[-1]["weight_version"] == 3
        assert events[-1]["legacy_global_steps"] == 17


@pytest.mark.parametrize("managed", [False, True])
@pytest.mark.parametrize("fail_release", [False, True])
def test_reconfigure_managed_close_precedes_creation_and_failure_prevents_allocation(managed, fail_release):
    events = []
    original = RuntimeError("release failed")

    def close(*, reason):
        events.append(("close", reason))
        if fail_release:
            raise original

    def finalize():
        events.append(("finalize", None))
        if fail_release:
            raise original

    old = SimpleNamespace(managed_group=managed, rebuild_group=False, group_name="old", close=close, finalize=finalize)
    replacement = object()

    def new(backend, **kwargs):
        events.append(("create", kwargs["group_name"]))
        return replacement

    cls = _load_methods(
        "verl/workers/engine_workers.py",
        "ActorRolloutRefWorker",
        {"reconfigure_checkpoint_engine"},
        torch=SimpleNamespace(distributed=SimpleNamespace(get_rank=lambda: 0)),
        CheckpointEngineRegistry=SimpleNamespace(new=new),
        import_external_libs=lambda _: None,
    )
    worker = cls()
    worker.checkpoint_engine = old
    worker.config = SimpleNamespace(
        rollout=SimpleNamespace(
            checkpoint_engine=SimpleNamespace(
                backend="nccl", update_weights_bucket_megabytes=1, engine_kwargs={}, custom_backend_module=None
            )
        )
    )
    if fail_release:
        with pytest.raises(RuntimeError) as raised:
            worker.reconfigure_checkpoint_engine(group_name="new")
        assert raised.value is original
    else:
        worker.reconfigure_checkpoint_engine(group_name="new")
    if managed:
        assert events == [("close", "reconfigure")] + ([] if fail_release else [("create", "new")])
        assert worker.checkpoint_engine is (old if fail_release else replacement)
    else:
        # Preserve the original finally/recreate behavior, including its failure case.
        assert events == [("finalize", None), ("create", "new")]
        assert worker.checkpoint_engine is replacement
        assert old.rebuild_group is True


def test_recording_disabled_with_active_context_avoids_all_tensor_observation(monkeypatch, tmp_path):
    def unexpected_sample(*args):
        raise AssertionError("record_dir=None must not sample")

    monkeypatch.setattr(sync, "_tensor_sample", unexpected_sample)
    model, loader, adapter, state = _runtime(monkeypatch)
    source = [("w", torch.ones(2, 3)), ("b", torch.tensor([4.0]))]
    context = _context(tmp_path)
    context["record_dir"] = None
    asyncio.run(sync.apply_received_weights(_engine(source, context), adapter, 17))
    assert torch.equal(model.w, source[0][1])
    assert state.labels == [17]
    assert loader.weight_version == adapter.weight_version == 3
    assert not _events(tmp_path)


def test_observation_budget_covers_at_most_sixteen_names_and_sixty_four_elements(monkeypatch):
    calls = []
    original = sync._tensor_sample

    def counted(tensor):
        result = original(tensor)
        calls.append(len(result["indices"]))
        return result

    monkeypatch.setattr(sync, "_tensor_sample", counted)
    observer = sync.LoadedWeightObserver()
    model = torch.nn.Module()
    for index in range(40):
        name, tensor = f"w{index}", torch.arange(128.0)
        observer.observe(name, tensor)
        model.register_parameter(name, torch.nn.Parameter(tensor.clone()))
    result = observer.complete([model])["loaded_models"][0]
    assert len(calls) == 32  # 16 source samples plus 16 actual-loaded samples
    assert max(calls) == 64
    assert result["exact_compare_count"] == len(result["samples"]) == 16
    assert result["proof_strength"] == "sampled-match"


@pytest.mark.parametrize("version,legacy", [(None, 17), (-1, 17), (True, 17), (3, 16)])
def test_invalid_observation_context_is_rejected_before_receiving(tmp_path, version, legacy):
    context = _context(tmp_path, version=version, legacy=legacy)
    engine = _engine([], context)
    with pytest.raises(ValueError):
        asyncio.run(sync.apply_received_weights(engine, SimpleNamespace(), 17))
    assert engine.received_labels == []
    assert not _events(tmp_path)


def test_worker_receive_runs_the_real_application_boundary(monkeypatch, tmp_path):
    model, loader, adapter, state = _runtime(monkeypatch)
    source = [("w", torch.ones(2, 3)), ("b", torch.tensor([4.0]))]
    cls = _load_methods(
        "verl/workers/engine_workers.py",
        "ActorRolloutRefWorker",
        {"update_weights"},
        apply_received_weights=sync.apply_received_weights,
    )
    worker = cls()
    worker.checkpoint_engine = _engine(source, _context(tmp_path))
    worker.rollout = adapter
    asyncio.run(worker.update_weights(global_steps=17, mode="receive"))
    assert torch.equal(model.w, source[0][1])
    assert torch.equal(model.b, source[1][1])
    assert loader.weight_version == 3
    assert state.labels == worker.checkpoint_engine.received_labels == [17]
    assert any(item["event"] == "weight_apply_complete" for item in _events(tmp_path))


def test_packed_model_application_succeeds_but_zero_comparable_names_is_not_proof(monkeypatch, tmp_path):
    model, loader, adapter, state = _runtime(monkeypatch)

    @torch.no_grad()
    def load_packed(weights):
        for name, tensor in weights:
            if name == "hf_query":
                model.w[0].copy_(tensor)
            elif name == "hf_key":
                model.w[1].copy_(tensor)
            elif name == "hf_bias":
                model.b.copy_(tensor)
            else:
                raise ValueError(name)

    model.load_weights = load_packed
    source = [("hf_query", torch.ones(3)), ("hf_key", torch.full((3,), 2.0)), ("hf_bias", torch.tensor([4.0]))]
    asyncio.run(sync.apply_received_weights(_engine(source, _context(tmp_path)), adapter, 17))
    assert torch.equal(model.w, torch.tensor([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]))
    assert model.b.item() == 4
    assert loader.weight_version == 3
    assert state.labels == [17]
    event = next(item for item in _events(tmp_path) if item["event"] == "weight_apply_complete")
    loaded = event["loaded_models"][0]
    assert loaded["exact_compare_count"] == 0
    assert loaded["skipped_layout_count"] == 3
    assert loaded["proof_strength"] == "not-comparable"


def test_begin_recording_failure_still_drains_every_bucket_before_raising(monkeypatch, tmp_path):
    helper = _load_file("helper_begin_failure", "verl/checkpoint_engine/weight_sync.py")
    original_recorder = helper.record_sync_event

    def fail_receive_begin(context, event, **fields):
        if event == "receive_apply_begin":
            raise FileExistsError("receive_apply_begin failed")
        return original_recorder(context, event, **fields)

    helper.apply_received_weights.__globals__["record_sync_event"] = fail_receive_begin
    state = SimpleNamespace(buckets=[], acks=0, labels=[])
    model = _Model()

    class Receiver:
        def __init__(self, **kwargs):
            pass

        def receive_weights(self, *, on_bucket_received):
            for bucket in state.buckets:
                on_bucket_received(bucket)
                state.acks += 1

    modules = {
        "vllm.platforms": {"current_platform": SimpleNamespace(device_type="cpu")},
        "vllm.model_executor.model_loader.utils": {"process_weights_after_loading": lambda *_: None},
        "verl.workers.rollout.vllm_rollout.bucketed_weight_transfer": {"BucketedWeightReceiver": Receiver},
    }
    for name, fields in modules.items():
        module = ModuleType(name)
        module.__dict__.update(fields)
        monkeypatch.setitem(sys.modules, name, module)

    loader_cls = _load_methods(
        "verl/workers/rollout/vllm_rollout/utils.py",
        "vLLMColocateWorkerExtension",
        {"update_weights_from_ipc", "_update_weights_from_ipc", "_update_weights", "_apply_buffer_updates_all_models"},
        torch=torch,
        LoadedWeightObserver=helper.LoadedWeightObserver,
        record_sync_event=fail_receive_begin,
        record_sync_failure=helper.record_sync_failure,
        split_buffer_updates=buffers.split_buffer_updates,
        apply_buffer_updates=buffers.apply_buffer_updates,
        is_fp8_model=lambda _: False,
        patch_vllm_moe_model_weight_loader=lambda _: None,
        logger=logging.getLogger(__name__),
    )
    loader = loader_cls()
    loader.model_runner = SimpleNamespace(model=model, vllm_config=SimpleNamespace())
    loader.device, loader.local_rank = torch.device("cpu"), 0
    loader._is_qat_model = loader._is_modelopt_qat = False
    loader._iter_all_models = lambda: iter([model])
    loader._iter_all_models_with_config = lambda: iter([(model, None)])
    loader._get_zmq_handle = lambda: "isolated-cpu-ipc-boundary"

    class DrainAdapter:
        supports_weight_sync_observation = True

        async def update_weights(self, weights, global_steps, weight_sync_context, **kwargs):
            state.buckets.clear()
            async for name, tensor in weights:
                state.buckets.append([(name, tensor.detach().clone())])
            state.labels.append(global_steps)
            loader.update_weights_from_ipc(weight_sync_context=weight_sync_context, **kwargs)

    source = [("w", torch.ones(2, 3)), ("b", torch.tensor([4.0]))]
    with pytest.raises(FileExistsError, match="receive_apply_begin failed"):
        asyncio.run(helper.apply_received_weights(_engine(source, _context(tmp_path)), DrainAdapter(), 17))
    assert [bucket[0][0] for bucket in state.buckets] == ["w", "b"]
    assert state.acks == 2
    assert state.labels == [17]
    assert torch.equal(model.w, torch.zeros(2, 3))
    assert model.b.item() == 0
    assert not hasattr(loader, "weight_version")


def test_bucket_observation_failure_drains_remaining_acks_without_later_load_or_version(monkeypatch, tmp_path):
    model, loader, adapter, state = _runtime(monkeypatch)
    real_observe_bucket = sync.LoadedWeightObserver.observe_bucket
    calls = []

    def fail_second_bucket(observer, weights):
        calls.append([name for name, _ in weights])
        if len(calls) == 2:
            raise RuntimeError("observed bucket sampling failed")
        return real_observe_bucket(observer, weights)

    monkeypatch.setattr(sync.LoadedWeightObserver, "observe_bucket", fail_second_bucket)
    source = [("w", torch.ones(2, 3)), ("b", torch.tensor([4.0]))]
    with pytest.raises(RuntimeError, match="observed bucket sampling failed"):
        asyncio.run(sync.apply_received_weights(_engine(source, _context(tmp_path)), adapter, 17))
    assert calls == [["w"], ["b"]]
    assert state.callback_raised is False
    assert state.acks == 2  # the failed bucket and all later buckets still ACK
    assert torch.equal(model.w, source[0][1])
    assert model.b.item() == 0  # no load after the first observation failure
    assert state.transforms == 0
    assert state.labels == []
    assert not hasattr(loader, "weight_version")
    events = _events(tmp_path)
    assert not any(item["event"] in {"weight_apply_complete", "receive_apply_complete"} for item in events)
    assert any(item["event"] == "weight_apply_failed" for item in events)


def test_success_event_failure_is_raised_only_after_all_buckets_are_acked(monkeypatch, tmp_path):
    def recording(context, event, **fields):
        if event == "weight_apply_complete":
            raise RuntimeError("success event recording failed after drain")
        return sync.record_sync_event(context, event, **fields)

    model, loader, adapter, state = _runtime(monkeypatch, event_recorder=recording)
    source = [("w", torch.ones(2, 3)), ("b", torch.tensor([4.0]))]
    with pytest.raises(RuntimeError, match="success event recording failed after drain"):
        asyncio.run(sync.apply_received_weights(_engine(source, _context(tmp_path)), adapter, 17))
    assert state.callback_raised is False
    assert state.acks == 2
    assert state.transforms == 1
    assert torch.equal(model.w, source[0][1])
    assert torch.equal(model.b, source[1][1])
    assert state.labels == []
    assert not hasattr(loader, "weight_version")
    assert not hasattr(adapter, "weight_version")
    events = _events(tmp_path)
    assert not any(item["event"] in {"weight_apply_complete", "receive_apply_complete"} for item in events)
    assert {"weight_apply_failed", "receive_apply_failed"} <= {item["event"] for item in events}


def test_sender_observation_failure_forwards_every_tensor_then_raises_without_success_event(monkeypatch, tmp_path):
    source = [("w", torch.arange(6.0).reshape(2, 3)), ("b", torch.tensor([4.0]))]
    sink, labels = [], []

    def fail_sample(tensor):
        raise RuntimeError("sender sample failed")

    monkeypatch.setattr(sync, "_tensor_sample", fail_sample)

    async def send_weights(weights, *, global_steps):
        labels.append(global_steps)
        for name, tensor in weights:
            sink.append((name, tensor.detach().clone()))

    cls = _load_methods(
        "verl/workers/engine_workers.py",
        "ActorRolloutRefWorker",
        {"update_weights"},
        WeightSyncManifest=sync.WeightSyncManifest,
        apply_received_weights=sync.apply_received_weights,
        record_sync_event=sync.record_sync_event,
        record_sync_failure=sync.record_sync_failure,
        logger=logging.getLogger(__name__),
    )
    worker = cls()
    worker.config = SimpleNamespace(rollout=SimpleNamespace(checkpoint_engine=SimpleNamespace(backend="nccl")))
    worker.actor = SimpleNamespace(engine=SimpleNamespace(get_per_tensor_param=lambda: (iter(source), None)))
    worker.checkpoint_engine = SimpleNamespace(rank=0, sync_context=_context(tmp_path), send_weights=send_weights)
    with pytest.raises(RuntimeError, match="sender sample failed"):
        asyncio.run(worker.update_weights(global_steps=17))
    assert labels == [17]
    assert [name for name, _ in sink] == ["w", "b"]
    assert all(torch.equal(sent, expected) for (_, sent), (_, expected) in zip(sink, source, strict=True))
    assert [item["event"] for item in _events(tmp_path)] == ["weight_send_begin", "weight_send_failed"]


def test_sender_begin_recording_failure_still_sends_all_tensors_before_raising(tmp_path, caplog):
    helper = _load_file("sender_begin_failure", "verl/checkpoint_engine/weight_sync.py")
    original_recorder = helper.record_sync_event

    def fail_send_begin(context, event, **fields):
        if event == "weight_send_begin":
            raise FileExistsError("weight_send_begin failed")
        return original_recorder(context, event, **fields)

    helper.record_sync_event = fail_send_begin
    source = [("w", torch.ones(2, 3)), ("b", torch.tensor([4.0]))]
    sink, labels = [], []

    async def send_weights(weights, *, global_steps):
        labels.append(global_steps)
        for name, tensor in weights:
            sink.append((name, tensor.detach().clone()))

    cls = _load_methods(
        "verl/workers/engine_workers.py",
        "ActorRolloutRefWorker",
        {"update_weights"},
        WeightSyncManifest=helper.WeightSyncManifest,
        apply_received_weights=helper.apply_received_weights,
        record_sync_event=helper.record_sync_event,
        record_sync_failure=helper.record_sync_failure,
        logger=logging.getLogger(__name__),
    )
    worker = cls()
    worker.config = SimpleNamespace(rollout=SimpleNamespace(checkpoint_engine=SimpleNamespace(backend="nccl")))
    worker.actor = SimpleNamespace(engine=SimpleNamespace(get_per_tensor_param=lambda: (iter(source), None)))
    worker.checkpoint_engine = SimpleNamespace(rank=0, sync_context=_context(tmp_path), send_weights=send_weights)
    with pytest.raises(FileExistsError, match="weight_send_begin failed"):
        asyncio.run(worker.update_weights(global_steps=17))
    assert labels == [17]
    assert [name for name, _ in sink] == ["w", "b"]
    assert all(torch.equal(sent, expected) for (_, sent), (_, expected) in zip(sink, source, strict=True))


def test_observation_error_is_preserved_when_bucket_drain_also_fails(monkeypatch, tmp_path):
    sample_error = RuntimeError("observed bucket sampling failed")
    drain_error = RuntimeError("bucket drain/cleanup failed")
    model, loader, adapter, state = _runtime(monkeypatch, receive_error=drain_error)

    def fail_first_bucket(observer, weights):
        raise sample_error

    monkeypatch.setattr(sync.LoadedWeightObserver, "observe_bucket", fail_first_bucket)
    source = [("w", torch.ones(2, 3)), ("b", torch.tensor([4.0]))]
    with pytest.raises(RuntimeError) as raised:
        asyncio.run(sync.apply_received_weights(_engine(source, _context(tmp_path)), adapter, 17))
    assert raised.value is sample_error
    if callable(getattr(sample_error, "add_note", None)):
        assert any("bucket drain/cleanup also failed" in note for note in sample_error.__notes__)
    assert state.acks == 1
    assert torch.equal(model.w, torch.zeros(2, 3))
    assert model.b.item() == 0
    assert not hasattr(loader, "weight_version")
    assert not hasattr(adapter, "weight_version")
    assert state.labels == []
