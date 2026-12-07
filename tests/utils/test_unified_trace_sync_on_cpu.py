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

"""CPU-only checks for sync_outer validation and interval extraction."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import unified_trace_sync as sync_check  # noqa: E402

SOURCE = "test-source"


def event(name, ns, sync_id=None, step=1, naive=False, **fields):
    return {"name": name, "ns": ns, "sync_id": sync_id, "step": step, "naive": naive, "source": SOURCE, **fields}


def full_sync(sync_id="s1", step=1, base=100, policy=False):
    """A complete non-naive sync: outer 100..200 with five child pairs in order."""
    return [
        event("sync_outer_begin", base, sync_id=sync_id, step=step, naive=False),
        event(
            "kv_cache_release_resume_begin",
            base + 2,
            sync_id=sync_id,
            step=step,
            operation="release",
            rebuild_group_policy=policy,
        ),
        event(
            "kv_cache_release_resume_end",
            base + 8,
            sync_id=sync_id,
            step=step,
            operation="release",
            rebuild_group_policy=policy,
        ),
        event("prepare_group_begin", base + 10, sync_id=sync_id, step=step, rebuild_group_policy=policy),
        event("prepare_group_end", base + 20, sync_id=sync_id, step=step, rebuild_group_policy=policy),
        event("transfer_begin", base + 25, sync_id=sync_id, step=step),
        event("transfer_end", base + 60, sync_id=sync_id, step=step),
        event("teardown_group_begin", base + 65, sync_id=sync_id, step=step, rebuild_group_policy=policy),
        event("teardown_group_end", base + 75, sync_id=sync_id, step=step, rebuild_group_policy=policy),
        event(
            "kv_cache_release_resume_begin",
            base + 80,
            sync_id=sync_id,
            step=step,
            operation="resume",
            rebuild_group_policy=policy,
        ),
        event(
            "kv_cache_release_resume_end",
            base + 88,
            sync_id=sync_id,
            step=step,
            operation="resume",
            rebuild_group_policy=policy,
        ),
        event("sync_outer_end", base + 100, sync_id=sync_id, step=step, status="ok"),
    ]


def naive_sync(sync_id="n1", step=0, base=0):
    return [
        event("sync_outer_begin", base, sync_id=sync_id, step=step, naive=True),
        event("sync_outer_end", base + 5, sync_id=sync_id, step=step, status="ok"),
    ]


def test_complete_non_naive_and_naive_syncs():
    events = naive_sync() + full_sync()
    assert sync_check.analyze_sync(events) == [("sync", 0, 5), ("sync", 100, 200)]


def test_repeated_syncs_same_step_pair_unambiguously():
    events = full_sync("a", step=2, base=0) + full_sync("b", step=2, base=1000)
    assert sync_check.analyze_sync(events) == [("sync", 0, 100), ("sync", 1000, 1100)]


@pytest.mark.parametrize("drop", ["prepare_group_end", "transfer_end", "teardown_group_end"])
def test_missing_mandatory_child_fails(drop):
    events = [e for e in full_sync() if e["name"] != drop]
    with pytest.raises(ValueError, match="expected one|missing|unpaired"):
        sync_check.analyze_sync(events)


def test_missing_one_kv_operation_fails():
    events = [
        e for e in full_sync() if not (e["name"] == "kv_cache_release_resume_begin" and e.get("operation") == "resume")
    ]
    with pytest.raises(ValueError, match="expected one"):
        sync_check.analyze_sync(events)


def test_bad_phase_order_fails():
    events = full_sync()
    for e in events:
        if e["name"] == "transfer_begin":
            e["ns"] = 105  # before prepare_group_end (120)
    with pytest.raises(ValueError, match="phase order"):
        sync_check.analyze_sync(events)


def test_unpaired_outer_fails():
    events = [e for e in full_sync() if e["name"] != "sync_outer_end"]
    with pytest.raises(ValueError, match="unpaired"):
        sync_check.analyze_sync(events)


def test_orphan_child_fails():
    events = full_sync()
    events.append(event("transfer_begin", 50, sync_id="unknown"))
    with pytest.raises(ValueError, match="orphan"):
        sync_check.analyze_sync(events)


def test_naive_with_children_fails():
    events = naive_sync() + [event("transfer_begin", 2, sync_id="n1")]
    with pytest.raises(ValueError, match="unexpected transfer"):
        sync_check.analyze_sync(events)


def test_reversed_outer_fails():
    events = full_sync()
    for e in events:
        if e["name"] == "sync_outer_end":
            e["ns"] = 50
    with pytest.raises(ValueError, match="reversed"):
        sync_check.analyze_sync(events)


def test_error_status_fails():
    events = full_sync()
    for e in events:
        if e["name"] == "sync_outer_end":
            e["status"] = "error"
    with pytest.raises(ValueError, match="error status"):
        sync_check.analyze_sync(events)


def test_child_source_mismatch_fails():
    events = full_sync()
    for e in events:
        if e["name"] == "transfer_begin":
            e["source"] = "other"
    with pytest.raises(ValueError, match="source/step mismatch"):
        sync_check.analyze_sync(events)


def test_child_step_mismatch_fails():
    events = full_sync()
    for e in events:
        if e["name"] == "prepare_group_end":
            e["step"] = 99
    with pytest.raises(ValueError, match="source/step mismatch"):
        sync_check.analyze_sync(events)


def driver_sync(step, base, sync_id, policy=False):
    """A driver sync_begin/end pair wrapping one complete sync_outer group."""
    return [
        event("sync_begin", base, sync_id=None, step=step),
        *full_sync(sync_id, step=step, base=base, policy=policy),
        event("sync_end", base + 100, sync_id=None, step=step),
    ]


def run_events(steps, *, critic_warmup=0, startup=True, switches=0):
    events = [event("fit_begin", 0, sync_id=None, step=0, critic_warmup=critic_warmup)]
    base = 1000
    if startup:
        events += driver_sync(0, base, f"startup-{base}")
        base += 1000
    for step in steps:
        if step >= critic_warmup:
            events += driver_sync(step, base, f"step-{step}-{base}")
            base += 1000
    for index in range(switches):
        events.append(event("resize_switch_begin", base, sync_id=None, step=steps[0], switch_kind="scheduled"))
        events += full_sync(f"switch-{index}-{base}", step=steps[0], base=base + 1)
        events.append(event("resize_switch_end", base + 300, sync_id=None, step=steps[0], switch_kind="scheduled"))
        base += 1000
    return events


def test_validate_expected_sync_accepts_complete_run():
    steps = [1, 2]
    events = run_events(steps)
    assert len(sync_check.analyze_sync_for_run(events, events[0], steps)) == 3  # startup + two steps


def test_missing_entire_driver_sync_fails():
    steps = [1, 2]
    events = run_events(steps)
    dropped = [e for e in events if not (e["name"] in ("sync_begin", "sync_end") and e.get("step") == 2)]
    with pytest.raises(ValueError, match="driver sync steps"):
        sync_check.validate_expected_sync(dropped, events[0], steps)


def test_missing_entire_sync_outer_fails():
    steps = [1]
    events = run_events(steps)
    kept = []
    skipping = False
    for e in events:
        if e["name"] == "sync_outer_begin" and e.get("step") == 1:
            skipping = True
        if skipping:
            if e["name"] == "sync_outer_end" and e.get("step") == 1:
                skipping = False
            continue
        kept.append(e)
    with pytest.raises(ValueError, match="must wrap exactly one sync_outer"):
        sync_check.validate_expected_sync(kept, events[0], steps)


def test_switch_extra_sync_is_allowed():
    steps = [1]
    events = run_events(steps, switches=1)
    sync_check.validate_expected_sync(events, events[0], steps)
    assert len(sync_check.analyze_sync_for_run(events, events[0], steps)) == 3  # startup + step + switch extra


def test_unwrapped_extra_sync_fails():
    steps = [1]
    events = run_events(steps)
    events += full_sync("loose", step=1, base=100000)
    with pytest.raises(ValueError, match="not wrapped by a driver sync or switch"):
        sync_check.validate_expected_sync(events, events[0], steps)


def test_critic_warmup_skips_early_step_sync():
    steps = [1, 2, 3]
    events = run_events(steps, critic_warmup=2, startup=False)
    sync_check.validate_expected_sync(events, events[0], steps)
    stray = driver_sync(1, 100000, "stray")
    with pytest.raises(ValueError, match="driver sync steps"):
        sync_check.validate_expected_sync(events + stray, events[0], steps)


def test_startup_sync_required_when_warmup_zero():
    steps = [1]
    events = run_events(steps, startup=False)
    with pytest.raises(ValueError, match="driver sync steps"):
        sync_check.validate_expected_sync(events, events[0], steps)
