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

from types import SimpleNamespace

import pytest
import torch

from verl.experimental.one_step_off_policy.staging_backend import load_paged_optimizer_state_dict
from verl.workers import engine_workers
from verl.workers.engine_workers import TrainingWorker


@pytest.mark.parametrize("error_type", [RuntimeError, OSError, KeyboardInterrupt, SystemExit])
@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_resize_failure_preserves_original_error_and_never_commits(monkeypatch, error_type, cleanup_fails):
    from verl.utils import fsdp_resize

    original = error_type("original transfer failure")
    calls = []

    def transfer(*args, **kwargs):
        calls.append("transfer")
        raise original

    def abort():
        calls.append("abort")
        if cleanup_fails:
            raise RuntimeError("cleanup failure")

    def agreed(error, *args):
        assert error is None

    monkeypatch.setattr(fsdp_resize, "raise_if_any_failed", agreed)
    monkeypatch.setattr(engine_workers.torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(engine_workers.torch.distributed, "barrier", lambda **kwargs: None)
    monkeypatch.setattr(engine_workers.torch.distributed, "new_group", lambda **kwargs: object())
    monkeypatch.setattr(
        engine_workers, "get_torch_device", lambda: SimpleNamespace(reset_peak_memory_stats=lambda: None)
    )
    monkeypatch.setattr(engine_workers, "get_device_name", lambda: "cpu")
    monkeypatch.setattr(engine_workers, "get_device_id", lambda: 0)
    worker = object.__new__(TrainingWorker)
    worker.engine = SimpleNamespace(
        process_group=object(),
        check_gpu_direct_resize_supported=lambda: None,
        prepare_resize_target=lambda *args, **kwargs: None,
        transfer_resize_state=transfer,
        abort_resize=abort,
        commit_resize=lambda: pytest.fail("A failed resize must not commit the target"),
    )
    with pytest.raises(error_type) as raised:
        worker.resize_runtime([0], [0])
    assert raised.value is original
    assert calls == ["transfer", "abort"]
    if cleanup_fails:
        assert any("cleanup failure" in note for note in original.__notes__)


def test_resize_cleanup_logging_failure_cannot_replace_original_error(monkeypatch):
    def fail_logging(*args, **kwargs):
        raise OSError("diagnostic logger failed")

    monkeypatch.setattr(engine_workers.logger, "error", fail_logging)
    test_resize_failure_preserves_original_error_and_never_commits(monkeypatch, RuntimeError, True)


def test_resize_fault_is_agreed_before_build_or_commit(monkeypatch):
    from verl.utils import fsdp_resize

    calls = []

    def inject(*args):
        calls.append("injected")
        raise RuntimeError("controlled precheck failure")

    def agreed(error, *args):
        calls.append("agreed")
        assert "controlled precheck failure" in error
        raise RuntimeError(error)

    monkeypatch.setattr(fsdp_resize, "inject_resize_precheck_failure", inject)
    monkeypatch.setattr(fsdp_resize, "raise_if_any_failed", agreed)
    monkeypatch.setattr(engine_workers.torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(engine_workers.torch.distributed, "barrier", lambda **kwargs: None)
    monkeypatch.setattr(engine_workers.torch.distributed, "new_group", lambda **kwargs: object())
    monkeypatch.setattr(
        engine_workers, "get_torch_device", lambda: SimpleNamespace(reset_peak_memory_stats=lambda: None)
    )
    monkeypatch.setattr(engine_workers, "get_device_name", lambda: "cpu")
    monkeypatch.setattr(engine_workers, "get_device_id", lambda: 0)
    worker = object.__new__(TrainingWorker)
    worker.engine = SimpleNamespace(
        process_group=object(),
        check_gpu_direct_resize_supported=lambda: None,
        prepare_resize_target=lambda *args, **kwargs: pytest.fail("No target may be built after the failed precheck"),
        transfer_resize_state=lambda *args, **kwargs: pytest.fail("No state transfer may start"),
        abort_resize=lambda: calls.append("aborted"),
        commit_resize=lambda: pytest.fail("No failed target may be committed"),
    )
    with pytest.raises(RuntimeError, match="controlled precheck failure"):
        worker.resize_runtime([0], [0, 1])
    assert calls == ["injected", "agreed", "aborted"]


def test_available_disk_bytes_uses_existing_parent_for_missing_stage_path(tmp_path):
    missing_stage_path = tmp_path / "missing" / "stage"

    free_bytes = engine_workers._available_disk_bytes(str(missing_stage_path))

    assert isinstance(free_bytes, int)
    assert free_bytes > 0


def test_training_worker_resize_resource_snapshot_reports_available_resources(monkeypatch, tmp_path):
    class _FakeDevice:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def mem_get_info():
            return 1234, 5678

    monkeypatch.setattr(
        engine_workers.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=4321),
    )
    monkeypatch.setattr(
        engine_workers.shutil,
        "disk_usage",
        lambda path: SimpleNamespace(free=8765),
    )
    monkeypatch.setattr(engine_workers, "get_torch_device", lambda: _FakeDevice)

    worker = object.__new__(TrainingWorker)
    snapshot = worker.get_resize_resource_snapshot(str(tmp_path / "not-yet-created"))

    assert snapshot == {
        "host_free_bytes": 4321,
        "disk_free_bytes": 8765,
        "gpu_free_bytes": 1234,
    }


def test_training_worker_resize_resource_snapshot_allows_unknown_gpu(monkeypatch, tmp_path):
    class _FakeDevice:
        @staticmethod
        def is_available():
            return False

    monkeypatch.setattr(engine_workers, "get_torch_device", lambda: _FakeDevice)

    worker = object.__new__(TrainingWorker)
    snapshot = worker.get_resize_resource_snapshot(str(tmp_path))

    assert snapshot["host_free_bytes"] is None or snapshot["host_free_bytes"] > 0
    assert snapshot["disk_free_bytes"] is None or snapshot["disk_free_bytes"] > 0
    assert snapshot["gpu_free_bytes"] is None


def test_training_worker_stages_optimizer_for_dynamic_resize(tmp_path):
    class _FakeOptimizer:
        def state_dict(self):
            return {
                "state": {"p0": {"exp_avg": torch.ones(4)}},
                "param_groups": [{"params": ["p0"], "lr": 1e-4}],
            }

    worker = object.__new__(TrainingWorker)
    worker.engine = SimpleNamespace(optimizer=_FakeOptimizer())

    metrics = worker.stage_optimizer_for_dynamic_resize(
        str(tmp_path),
        {"enable": True, "stage_optimizer": True, "chunk_mb": 1},
    )
    restored = load_paged_optimizer_state_dict(str(tmp_path), "optim_state_rank_0")

    assert metrics["status"] == "staged"
    assert metrics["page_count"] == 1
    assert metrics["total_bytes"] > 0
    assert restored["param_groups"] == [{"params": ["p0"], "lr": 1e-4}]
    assert torch.equal(restored["state"]["p0"]["exp_avg"], torch.ones(4))
