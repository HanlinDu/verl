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

import importlib.util
import json
import sys
from pathlib import Path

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
