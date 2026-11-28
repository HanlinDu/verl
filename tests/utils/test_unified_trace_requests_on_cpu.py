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


def test_fixture_lineage_breakdown_and_cli_path(tmp_path):
    clock, events = build_one_batch_fixture()
    submit = next(e for e in events if e["name"] == "gen_task_submit")
    result = analyze_requests(events, {1: submit}, clock["start_mono_ns"])
    row = result[1]
    assert row["expected_requests"] == 2
    assert row["request_count"] == 4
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

    # Full driver reconciliation and the actual subprocess CLI path.
    report = audit.analyze(clock, events)
    assert report["steps"][0]["requests"] == row

    directory = tmp_path / "run"
    directory.mkdir()
    (directory / "host-clock.json").write_text(json.dumps(clock))
    payload = "".join(json.dumps(e) + "\n" for e in events)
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
    clock, events = build_one_batch_fixture()
    submit = next(e for e in events if e["name"] == "gen_task_submit")
    events = [e for e in events if not (e["name"] == "allocator_reply" and e["req"] == 1 and e["turn"] == 0)]
    with pytest.raises(ValueError, match="allocator_reply request/turn coverage mismatch"):
        analyze_requests(events, {1: submit}, clock["start_mono_ns"])


def test_untagged_validation_batches_are_ignored():
    clock, events = build_one_batch_fixture()
    submit = next(e for e in events if e["name"] == "gen_task_submit")
    extra = {
        "name": "client_enter",
        "ns": clock["start_mono_ns"] + 999,
        "batch": 99,
        "req": 0,
        "turn": 0,
        **{k: v for k, v in events[0].items() if k in ("run_id", "boot_id", "time_namespace", "source", "seq")},
    }
    result = analyze_requests(events + [extra], {1: submit}, clock["start_mono_ns"])
    assert set(result) == {1}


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
