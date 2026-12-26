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

"""Clock origin, source identity, lost records and overlap accounting, without training dependencies."""

import ast
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlunsplit

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_unified_trace as audit  # noqa: E402

spec = importlib.util.spec_from_file_location("trace_recording", ROOT / "verl/utils/unified_trace.py")
recording = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recording)


def enabled(tmp_path):
    trace = recording.start_driver_trace(
        {"trainer": {"default_local_dir": str(tmp_path), "unified_trace": {"enable": True}}}
    )
    return trace, Path(trace.context["directory"])


def test_no_artifacts_when_disabled(tmp_path):
    assert recording.start_driver_trace({"trainer": {"default_local_dir": str(tmp_path)}}) is None
    assert not list(tmp_path.iterdir())


def _proc_clock_fixture(tmp_path, monkeypatch, release="5.4.250-test"):
    namespace_directory = tmp_path / "self/ns"
    namespace_directory.mkdir(parents=True)
    for namespace in ("mnt", "pid", "user"):
        (namespace_directory / namespace).symlink_to(f"{namespace}:[123]")
    kernel_directory = tmp_path / "sys/kernel"
    kernel_directory.mkdir(parents=True)
    (kernel_directory / "osrelease").write_text(release)
    monkeypatch.setattr(recording.os, "uname", lambda: SimpleNamespace(sysname="Linux", release=release))
    return namespace_directory


def test_legacy_kernel_clock_identity_is_explicit(tmp_path, monkeypatch):
    _proc_clock_fixture(tmp_path, monkeypatch)
    assert recording.time_namespace_identity(tmp_path) == "linux-global-pre-5.6:5.4.250-test"


@pytest.mark.parametrize("release", ["5.4.250-test", "5.6.0", "6.12.1"])
def test_native_namespace_takes_precedence_over_kernel_version(tmp_path, monkeypatch, release):
    namespace_directory = _proc_clock_fixture(tmp_path, monkeypatch, release)
    (namespace_directory / "time").symlink_to("time:[456]")
    assert recording.time_namespace_identity(tmp_path) == "time:[456]"


@pytest.mark.parametrize("release", ["5.6.0", "6.12.1", "unknown"])
def test_missing_modern_or_unknown_clock_domain_is_rejected(tmp_path, monkeypatch, release):
    _proc_clock_fixture(tmp_path, monkeypatch, release)
    with pytest.raises(RuntimeError, match="Cannot establish"):
        recording.time_namespace_identity(tmp_path)


def test_clock_permission_error_is_not_a_legacy_kernel(tmp_path, monkeypatch):
    _proc_clock_fixture(tmp_path, monkeypatch)
    real_readlink = recording.os.readlink

    def readlink(source, **kwargs):
        if Path(source).name == "time":
            raise PermissionError("namespace access denied")
        return real_readlink(source, **kwargs)

    monkeypatch.setattr(recording.os, "readlink", readlink)
    with pytest.raises(PermissionError, match="access denied"):
        recording.time_namespace_identity(tmp_path)


@pytest.mark.parametrize("interface", ["time_for_children", "timens_offsets"])
def test_backported_time_interfaces_prevent_global_clock_fallback(tmp_path, monkeypatch, interface):
    namespace_directory = _proc_clock_fixture(tmp_path, monkeypatch)
    if interface == "time_for_children":
        (namespace_directory / interface).symlink_to("time:[456]")
    else:
        (tmp_path / "self" / interface).write_text("monotonic 0 0\n")
    with pytest.raises(RuntimeError, match="namespace"):
        recording.time_namespace_identity(tmp_path)


@pytest.mark.parametrize("namespace", ["mnt", "pid", "user"])
def test_incomplete_procfs_prevents_legacy_clock_fallback(tmp_path, monkeypatch, namespace):
    namespace_directory = _proc_clock_fixture(tmp_path, monkeypatch)
    (namespace_directory / namespace).unlink()
    with pytest.raises(RuntimeError, match="Incomplete"):
        recording.time_namespace_identity(tmp_path)


def test_procfs_kernel_identity_must_match(tmp_path, monkeypatch):
    _proc_clock_fixture(tmp_path, monkeypatch)
    (tmp_path / "sys/kernel/osrelease").write_text("5.4.0-another-kernel")
    with pytest.raises(RuntimeError, match="kernel identity"):
        recording.time_namespace_identity(tmp_path)


def test_invalid_native_clock_identity_is_rejected(tmp_path, monkeypatch):
    namespace_directory = _proc_clock_fixture(tmp_path, monkeypatch)
    (namespace_directory / "time").symlink_to("unknown")
    with pytest.raises(RuntimeError, match="Invalid time namespace"):
        recording.time_namespace_identity(tmp_path)


def _binding_environment():
    candidate = {
        "schema": 2,
        "repository": "HanlinDu/verl",
        "pr": 99,
        "base_sha": "e" * 40,
        "head_sha": "f" * 40,
        "merge_sha": "a" * 40,
        "tree": "b" * 40,
        "policy_sha256": "c" * 64,
    }
    return {
        "DRV1_RUN_ID": "d" * 32,
        "DRV1_CASE": "resize",
        "DRV1_PROFILE": "h20-8",
        "DRV1_CANDIDATE_SHA": candidate["merge_sha"],
        "DRV1_CANDIDATE_TREE": candidate["tree"],
        "DRV1_POLICY_SHA256": candidate["policy_sha256"],
        "DRV1_CANDIDATE_JSON": json.dumps(candidate),
    }


def test_case_binding_is_optional_but_complete_when_present():
    assert recording.case_binding_from_environment({}) is None
    environment = _binding_environment()
    binding = recording.case_binding_from_environment(environment)
    assert binding["run_id"] == environment["DRV1_RUN_ID"]
    assert binding["candidate"]["tree"] == environment["DRV1_CANDIDATE_TREE"]


@pytest.mark.parametrize("fault", ["missing", "run_id", "tree", "candidate", "case", "extra_metadata"])
def test_case_binding_rejects_partial_or_mismatched_identity(fault):
    environment = _binding_environment()
    if fault == "missing":
        environment.pop("DRV1_CANDIDATE_JSON")
    elif fault == "candidate":
        environment["DRV1_CANDIDATE_JSON"] = json.dumps({"merge_sha": "f" * 40})
    elif fault == "case":
        environment["DRV1_CASE"] = "../another"
    elif fault == "tree":
        environment["DRV1_CANDIDATE_TREE"] = "x" * 40
    elif fault == "extra_metadata":
        candidate = json.loads(environment["DRV1_CANDIDATE_JSON"])
        candidate["private_token"] = "must-not-be-recorded"
        environment["DRV1_CANDIDATE_JSON"] = json.dumps(candidate)
    else:
        environment["DRV1_RUN_ID"] = "not-an-identity"
    with pytest.raises(ValueError):
        recording.case_binding_from_environment(environment)


def test_resolved_config_redacts_credentials_without_mutating_input():
    original_url = urlunsplit(
        ("https", "@".join(("user:password", "example.invalid")), "/model", "token=private-token&revision=abc", "")
    )
    config = {
        "ray_kwargs": {"env_vars": {"HF_TOKEN": "private-value", "AWS_ACCESS_KEY_ID": "private-key"}},
        "data": {"max_prompt_length": 256, "tokenizer": "not-a-credential"},
        "url": original_url,
    }
    safe, fields = recording.redact_config(config)
    assert safe["ray_kwargs"]["env_vars"]["HF_TOKEN"] == "<redacted>"
    assert safe["ray_kwargs"]["env_vars"]["AWS_ACCESS_KEY_ID"] == "<redacted>"
    assert safe["data"] == config["data"]
    assert "password" not in safe["url"] and "private-token" not in safe["url"]
    assert "revision=abc" in safe["url"]
    assert "url" in fields
    assert config["ray_kwargs"]["env_vars"]["HF_TOKEN"] == "private-value"
    assert config["url"] == original_url


def test_malformed_url_in_config_does_not_break_training_diagnostics():
    original = {"pattern": "https://[a-z]"}
    safe, redacted = recording.redact_config(original)
    assert safe == {"pattern": "<redacted-url>"}
    assert redacted == ["pattern"]
    assert original["pattern"] == "https://[a-z]"


def test_bound_configuration_bytes_and_chunk_labels_are_verified(tmp_path):
    binding = recording.case_binding_from_environment(_binding_environment())
    recorder = recording.Recorder.__new__(recording.Recorder)
    recorder.source = "driver"
    recorder.context = {"case_binding": binding}
    recorder._directory = tmp_path
    events = []
    clock = {
        "origin": "driver",
        "source": "driver",
        "run_id": "native-run",
        "boot_id": "synthetic-boot",
        "time_namespace": "synthetic-time",
        "start_mono_ns": 1,
        "case_binding": binding,
    }

    def mark(name, **fields):
        events.append({**clock, "name": name, "seq": len(events), "ns": len(events) + 2, **fields})

    recorder.mark = mark
    recorder.write_resolved_config({"trainer": {"total_training_steps": 6}, "api_key": "private-key"})
    (tmp_path / "host-clock.json").write_text(json.dumps(clock))
    chunk = tmp_path / "events-driver-00000000.jsonl"
    chunk.write_text("".join(json.dumps(event) + "\n" for event in events))
    loaded_clock, loaded_events = audit.load_run(tmp_path)
    assert loaded_clock["case_binding"] == binding
    assert loaded_events[0]["sha256"] == hashlib.sha256((tmp_path / "resolved-config.json").read_bytes()).hexdigest()
    with pytest.raises(FileExistsError):
        recorder.write_resolved_config({})
    (tmp_path / "resolved-config.json").write_text("{}")
    with pytest.raises(ValueError, match="snapshot was modified"):
        audit.load_run(tmp_path)


@pytest.mark.parametrize("configured", [False, True])
def test_resolved_config_captures_actual_driver_switch_environment(tmp_path, monkeypatch, configured):
    recorder = recording.Recorder.__new__(recording.Recorder)
    recorder.source = "driver"
    recorder.context = {}
    recorder._directory = tmp_path
    events = []
    recorder.mark = lambda name, **fields: events.append({"name": name, **fields})
    values = {
        "VERL_STARTUP_FUSED_FIRST_BATCH": "1",
        "VERL_RESIZE_VERIFY": "1",
        "VERL_CHECKPOINT_VERIFY": "0",
        "VERL_CHECKPOINT_VERIFY_DIR": "/synthetic/checkpoint-evidence",
    }
    for key, value in values.items():
        if configured:
            monkeypatch.setenv(key, value)
        else:
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "synthetic-secret-must-not-export")
    monkeypatch.setenv("OTHER_RUNTIME_SETTING", "synthetic-unrelated-setting")
    recorder.write_resolved_config({"trainer": {"total_training_steps": 6}})
    path = tmp_path / "resolved-config.json"
    snapshot = json.loads(path.read_text())
    assert snapshot["environment"] == {key: value if configured else None for key, value in values.items()}
    assert "synthetic-secret-must-not-export" not in path.read_text()
    assert "synthetic-unrelated-setting" not in path.read_text()
    assert events[0]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_bound_trace_rejects_chunks_from_another_case(tmp_path):
    binding = recording.case_binding_from_environment(_binding_environment())
    clock = {
        "origin": "driver",
        "source": "driver",
        "run_id": "native",
        "boot_id": "synthetic",
        "time_namespace": "synthetic",
        "start_mono_ns": 0,
        "case_binding": binding,
    }
    (tmp_path / "host-clock.json").write_text(json.dumps(clock))
    event = {**clock, "case_binding": {**binding, "run_id": "e" * 32}, "name": "fit_begin", "ns": 1, "seq": 0}
    (tmp_path / "events-driver-00000000.jsonl").write_text(json.dumps(event) + "\n")
    with pytest.raises(ValueError, match="another DRV1 case"):
        audit.load_run(tmp_path)


def test_ray_runtime_environment_forwards_case_binding_at_call_time():
    source = ROOT / "verl/trainer/constants_ppo.py"
    tree = ast.parse(source.read_text())
    function = next(node for node in tree.body if getattr(node, "name", None) == "get_ppo_ray_runtime_env")
    function.body = [node for node in function.body if not isinstance(node, ast.ImportFrom)]
    environment = {
        **_binding_environment(),
        "VERL_STARTUP_FUSED_FIRST_BATCH": "1",
        "VERL_RESIZE_VERIFY": "1",
        "VERL_CHECKPOINT_VERIFY": "1",
        "VERL_CHECKPOINT_VERIFY_DIR": "/tmp/checkpoint-verification",
        "DRV1_RESIZE_FAULT_JSON": '{"scope":"synthetic-forwarding-test"}',
    }
    namespace = {
        "json": json,
        "os": type("Environment", (), {"environ": environment}),
        "PPO_RAY_RUNTIME_ENV": {"env_vars": {}},
        "RAY_JOB_CONFIG_JSON_ENV_VAR": "RAY_JOB_CONFIG_JSON_ENV_VAR",
        "_is_hopper_or_ampere": False,
        "CASE_ENV_KEYS": recording.CASE_ENV_KEYS,
    }
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
    result = namespace["get_ppo_ray_runtime_env"]()
    for key, value in environment.items():
        assert result["env_vars"][key] == value
    environment["DRV1_RUN_ID"] = "e" * 32
    assert namespace["get_ppo_ray_runtime_env"]()["env_vars"]["DRV1_RUN_ID"] == "e" * 32


@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt, SystemExit])
def test_strict_trace_failure_keeps_the_original_exception(error_type):
    original = error_type("original training failure")

    def fail():
        raise OSError("trace storage failed")

    trace = SimpleNamespace(flush=fail)
    recording.flush_trace(trace, original)
    assert original.__notes__ == ["Unified trace flush also failed: OSError"]
    with pytest.raises(OSError, match="trace storage"):
        recording.flush_trace(trace)


def test_read_multiple_sources_and_detect_missing_chunk(tmp_path):
    trace, path = enabled(tmp_path)
    worker = recording.Recorder(trace.context)
    worker.mark("worker_init_begin")
    assert not list(path.glob("*.jsonl"))
    worker.flush()
    worker.mark("worker_init_end")
    worker.flush()
    trace.mark("fit_begin")
    trace.flush()
    clock, events = audit.load_run(path)
    assert len({e["source"] for e in events}) == 2
    assert all(e["ns"] >= clock["start_mono_ns"] for e in events)
    next(path.glob(f"events-{worker.source}-00000000.jsonl")).unlink()
    with pytest.raises(ValueError, match="lost or repeated"):
        audit.load_run(path)


def test_clock_identity_is_shared_with_a_real_worker_process(tmp_path):
    trace, path = enabled(tmp_path)
    trace.mark("fit_begin")
    trace.flush()
    source = ROOT / "verl/utils/unified_trace.py"
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import json,runpy,sys; "
            "recorder=runpy.run_path(sys.argv[1])['Recorder'](json.loads(sys.argv[2])); "
            "recorder.mark('worker_init_begin'); recorder.flush()",
            str(source),
            json.dumps(trace.context),
        ],
        check=True,
        timeout=15,
    )
    clock, events = audit.load_run(path)
    assert len(events) == 2
    assert len({event["source"] for event in events}) == 2
    assert all(event["ns"] >= clock["start_mono_ns"] for event in events)
    assert all(event["time_namespace"] == clock["time_namespace"] for event in events)


@pytest.mark.parametrize("field", ["boot_id", "time_namespace", "run_id"])
def test_reject_incomparable_clock(tmp_path, field):
    trace, path = enabled(tmp_path)
    trace.mark("fit_begin")
    trace.flush()
    chunk = next(path.glob("*.jsonl"))
    event = json.loads(chunk.read_text())
    event[field] = "wrong"
    chunk.write_text(json.dumps(event))
    with pytest.raises(ValueError, match="incomparable"):
        audit.load_run(path)


def test_charge_nested_restore_and_sync_once():
    # The restore is inside the wait, the sync inside the restore; the train
    # intersects the right bound. Unattributed time must remain visible.
    assert audit.buckets(20, 40, [("wait", 15, 30), ("switch", 22, 28), ("sync", 24, 26), ("train", 32, 42)]) == {
        "train": 8,
        "wait": 4,
        "sync": 0,
        "switch": 6,
        "gap": 2,
    }


def six_steps():
    """Seconds, expressed as integer ticks here to make the example readable."""
    rows = []

    def emit(name, ns, **fields):
        rows.append(dict(name=name, ns=ns, source="driver", **fields))

    emit(
        "fit_begin",
        1,
        expected_first_step=1,
        expected_final_step=6,
        startup_restore_expected=False,
        scheduled_proposals=[],
        critic_warmup=0,
    )
    for k, (start, end, g0, g1, u0, u1) in enumerate(
        [
            (5, 20, 4, 8, 12, 18),
            (20, 29, 12, 21, 22, 28),
            (30, 43, 22, 34, 36, 42),
            (43, 55, 36, 45, 47, 53),
            (55, 67, 47, 57, 59, 65),
            (67, 78, 59, 69, 71, 77),
        ],
        start=1,
    ):
        version = max(0, k - 2)
        emit("gen_task_submit", g0, batch=k, step=k - 1, weight_version=version, expected_requests=2)
        emit("gen_batch_begin", g0, batch=k, weight_version=version)
        emit("gen_batch_end", g1, batch=k, weight_version=version, returned_samples=2)
        emit("step_begin", start, step=k, batch=k)
        emit("train_need_batch", start, step=k, batch=k)
        emit("train_batch_ready", g1, step=k, batch=k, got_samples=2)
        emit("actor_update_begin", u0, step=k, batch=k, version_before=k - 1)
        emit("actor_update_end", u1, step=k, batch=k, version_before=k - 1, version_after=k)
        emit("step_complete", end, step=k, batch=k)
    emit("training_complete", 78, step=6)
    return {"run_id": "example", "source": "driver", "start_mono_ns": 0}, rows


def test_six_step_driver_reconciliation(monkeypatch):
    clock, events = six_steps()
    # Request and checkpoint child records have dedicated tests. Isolate the
    # driver arithmetic here; sync is an observed subinterval of step three.
    monkeypatch.setattr(audit, "analyze_requests", lambda ev, batches, origin: dict.fromkeys(batches))
    monkeypatch.setattr(audit, "analyze_sync_for_run", lambda ev, fit, steps: [("sync", 34, 36)])
    report = audit.analyze(clock, events)
    third = report["steps"][2]
    assert (third["generation_ns"], third["remaining_wait_ns"], third["step_ns"]) == (12, 4, 13)
    assert (third["eta_overlap"], third["R_k"]) == (0.5, 2)
    assert third["buckets_ns"] == {"train": 6, "wait": 4, "sync": 2, "switch": 0, "gap": 1}
    assert (report["driver_elapsed_ns"], report["outside_steps_ns"]) == (78, 6)
    assert report["steps"][0]["eta_overlap"] is None
    for i, e in enumerate(events):
        if e["name"] in ("actor_update_end", "step_complete", "train_batch_ready", "gen_batch_end"):
            with pytest.raises(ValueError):
                audit.analyze(clock, events[:i] + events[i + 1 :])
