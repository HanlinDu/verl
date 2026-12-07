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

"""Focused CPU tests for request-lineage validation and analytics."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_unified_trace as audit  # noqa: E402
from unified_trace_request_fixture import build_one_batch_fixture  # noqa: E402
from unified_trace_requests import _inflight_summary, analyze_requests  # noqa: E402

NS = 1_000_000_000
WORKER_NAMES = ("worker_batch_begin", "worker_batch_end", "worker_result_ready")


def _submit_and_analyze(events):
    clock, _ = build_one_batch_fixture()
    submit = next(event for event in events if event["name"] == "gen_task_submit")
    return analyze_requests(events, {1: submit}, clock["start_mono_ns"])


def _mutate(events, name, worker, **fields):
    for event in events:
        if event["name"] == name and event.get("worker") == worker:
            event.update(fields)
            return
    msg = f"missing {name} for worker {worker}"
    raise AssertionError(msg)


def test_fixture_lineage_breakdown_and_cli_path(tmp_path):
    clock, events = build_one_batch_fixture()
    submit = next(event for event in events if event["name"] == "gen_task_submit")
    result = analyze_requests(events, {1: submit}, clock["start_mono_ns"])
    row = result[1]
    assert row["expected_requests"] == 5
    assert row["request_count"] == 6
    assert row["worker_count"] == 2
    assert row["worker_sample_counts"] == {0: 2, 1: 3}
    assert row["winner"] == {"req": 0, "turn": 0, "worker": 0, "worker_reused": False}
    assert row["first_dispatch_breakdown_s"]["submit_to_dispatch_s"] == pytest.approx(14e-9)
    assert row["first_dispatch_breakdown_ns"]["worker_init_original_ns"] == 1
    assert set(row["first_dispatch_breakdown_s"]) == {
        "worker_init_original_begin_s",
        "worker_init_original_end_s",
        "worker_init_original_s",
        "worker_init_overlap_s",
        "submit_to_worker_init_begin_s",
        "submit_to_worker_ready_s",
        "worker_ready_to_client_enter_s",
        "client_enter_to_allocator_req_s",
        "allocator_req_to_recv_s",
        "allocator_recv_to_reply_s",
        "allocator_reply_to_dispatch_s",
        "submit_to_dispatch_s",
    }

    # Every worker event carries the same batch total and this worker's true
    # input/result counts; end and ready events also agree with the driver side.
    for name in WORKER_NAMES:
        worker_events = [event for event in events if event["name"] == name]
        assert [(event["worker"], event["worker_sample_count"]) for event in worker_events] == [(0, 2), (1, 3)]
        assert all(event["batch_sample_count"] == 5 for event in worker_events)
        if name != "worker_batch_begin":
            assert [(event["worker"], event["result_count"]) for event in worker_events] == [(0, 2), (1, 3)]

    # Full driver reconciliation and the actual subprocess CLI path.
    report = audit.analyze(clock, events)
    assert report["steps"][0]["requests"] == row

    directory = tmp_path / "run"
    directory.mkdir()
    (directory / "host-clock.json").write_text(json.dumps(clock))
    payload = "".join(json.dumps(event) + "\n" for event in events)
    (directory / "events-fixture-00000000.jsonl").write_text(payload)
    loaded_clock, loaded_events = audit.load_run(directory)
    assert audit.analyze(loaded_clock, loaded_events)["steps"][0]["requests"] == row
    cli = subprocess.run(
        [sys.executable, str(ROOT / "scripts/analyze_unified_trace.py"), str(directory)],
        capture_output=True,
        text=True,
    )
    assert cli.returncode == 0, cli.stderr
    assert json.loads(cli.stdout)["steps"][0]["requests"] == json.loads(json.dumps(row))


def test_reject_lost_request_event():
    _, events = build_one_batch_fixture()
    events = [
        event
        for event in events
        if not (event["name"] == "allocator_reply" and event["req"] == 1 and event["turn"] == 0)
    ]
    with pytest.raises(ValueError, match="allocator_reply request/turn coverage mismatch"):
        _submit_and_analyze(events)


def test_untagged_validation_batches_are_ignored():
    clock, events = build_one_batch_fixture()
    submit = next(event for event in events if event["name"] == "gen_task_submit")
    identity_fields = ("run_id", "boot_id", "time_namespace", "source", "seq")
    extra = {
        "name": "client_enter",
        "ns": clock["start_mono_ns"] + 999,
        "batch": 99,
        "req": 0,
        "turn": 0,
        **{key: value for key, value in events[0].items() if key in identity_fields},
    }
    result = analyze_requests(events + [extra], {1: submit}, clock["start_mono_ns"])
    assert set(result) == {1}


@pytest.mark.parametrize("name", WORKER_NAMES)
def test_reject_missing_worker_event(name):
    _, events = build_one_batch_fixture()
    events = [event for event in events if event["name"] != name]
    with pytest.raises(ValueError, match="worker event coverage mismatch"):
        _submit_and_analyze(events)


@pytest.mark.parametrize("name", ("worker_batch_end", "worker_result_ready"))
def test_reject_dropped_worker_result(name):
    _, events = build_one_batch_fixture()
    _mutate(events, name, worker=1, result_count=2)
    with pytest.raises(ValueError, match="batch 1 worker 1: .* result count mismatch"):
        _submit_and_analyze(events)


@pytest.mark.parametrize("name", WORKER_NAMES)
def test_reject_swapped_worker_result_counts(name):
    _, events = build_one_batch_fixture()
    _mutate(events, name, worker=0, worker_sample_count=3)
    _mutate(events, name, worker=1, worker_sample_count=2)
    with pytest.raises(ValueError, match="batch 1 worker 0: .* worker count mismatch"):
        _submit_and_analyze(events)


def test_reject_incorrect_worker_input_count():
    _, events = build_one_batch_fixture()
    _mutate(events, "driver_worker_dispatch", worker=1, sample_count=4)
    with pytest.raises(ValueError, match="batch 1 worker 1: .* worker count mismatch"):
        _submit_and_analyze(events)


@pytest.mark.parametrize("name", WORKER_NAMES)
def test_reject_incorrect_batch_total(name):
    _, events = build_one_batch_fixture()
    _mutate(events, name, worker=1, batch_sample_count=4)
    with pytest.raises(ValueError, match="batch 1 worker 1: .* batch count mismatch"):
        _submit_and_analyze(events)


def test_inflight_sweep_keeps_idle_seconds_and_subsecond_precision():
    intervals = [(0, 100_000_000), (200_000_000, 300_000_000), (2_500_000_000, 2_600_000_000)]
    summary = _inflight_summary(intervals, 0)
    assert len(summary["seconds"]) == 3
    assert summary["seconds"][0]["mean_inflight"] == pytest.approx(0.2)
    assert summary["seconds"][0]["max_inflight"] == 1
    assert summary["seconds"][1]["mean_inflight"] == 0
    assert summary["max"] == 1
    assert summary["mean_per_second"] == pytest.approx(0.1)
    assert _inflight_summary([(5, 5)], 0)["max"] == 0
    with pytest.raises(ValueError, match="reversed interval"):
        _inflight_summary([(6, 5)], 0)
