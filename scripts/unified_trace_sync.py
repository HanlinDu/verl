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

"""Read-only sync-outer validation and interval extraction for unified traces.

No Ray, torch or GPU imports. ``analyze_sync`` takes the flat event list emitted
by :mod:`verl.utils.unified_trace` and returns one ``("sync", start_ns, end_ns)``
tuple per ``sync_outer``. It fails closed on malformed, orphaned, duplicated,
or incomplete sync groups so a checker can never silently drop a group of events.

Event contract (owned by CheckpointEngineManager.update_weights):
  sync_outer_begin / sync_outer_end carry one ``sync_id`` for each sync attempt;
  every child event shares that ``sync_id`` and ``step``. A ``naive`` outer has
  no children. A non-naive outer must contain exactly:
    - kv_cache_release_resume_begin/end with operation="release"
    - kv_cache_release_resume_begin/end with operation="resume"
    - prepare_group_begin/end
    - transfer_begin/end
    - teardown_group_begin/end
  ``rebuild_group_policy`` on the group/kv events is the configured policy
  (first sync / resize / recovery), not evidence of a real collective rebuild.
"""

# Phases with a single begin/end pair per non-naive sync.
_SINGLE_PHASES = ("prepare_group", "transfer", "teardown_group")
# The KV phase has two disjoint pairs per non-naive sync.
_KV_PHASE = "kv_cache_release_resume"
_KV_OPERATIONS = ("release", "resume")


def _index(events, name, key="sync_id"):
    """Return ``key -> [event, ...]`` for one event name."""
    result = {}
    for event in events:
        if event["name"] != name:
            continue
        value = event.get(key)
        if value is None:
            raise ValueError(f"{name} missing {key}")
        result.setdefault(value, []).append(event)
    return result


def _one(rows, label):
    if len(rows) != 1:
        raise ValueError(f"expected one {label}; found {len(rows)}")
    return rows[0]


def analyze_sync(events):
    """Validate sync events and return ``[(bucket, start_ns, end_ns), ...]``.

    Only ``sync_outer`` spans are returned (bucket ``"sync"``). Source
    completeness, boot/time-namespace checks and sequence checks belong to the
    caller's ``load_run``; this helper checks pairing and phase completeness
    within the supplied event list.
    """
    outer_begins = _index(events, "sync_outer_begin")
    outer_ends = _index(events, "sync_outer_end")
    for label, table in (("sync_outer_begin", outer_begins), ("sync_outer_end", outer_ends)):
        for sync_id, rows in table.items():
            _one(rows, f"{label} sync_id={sync_id}")
    if set(outer_begins) != set(outer_ends):
        raise ValueError("unpaired sync_outer_begin/end")

    # Check that no child event references an unknown sync_id: a partial flush
    # must be detected, not silently accepted.
    for event in events:
        sync_id = event.get("sync_id")
        if sync_id and sync_id not in outer_begins:
            raise ValueError(f"orphan sync child for sync_id={sync_id}")

    single_begins = {phase: _index(events, f"{phase}_begin") for phase in _SINGLE_PHASES}
    single_ends = {phase: _index(events, f"{phase}_end") for phase in _SINGLE_PHASES}
    kv_begins = _index(events, f"{_KV_PHASE}_begin")
    kv_ends = _index(events, f"{_KV_PHASE}_end")

    spans = []
    for sync_id, begin_rows in outer_begins.items():
        begin = _one(begin_rows, f"sync_outer_begin sync_id={sync_id}")
        end = _one(outer_ends[sync_id], f"sync_outer_end sync_id={sync_id}")
        start_ns, end_ns = begin["ns"], end["ns"]
        if start_ns > end_ns:
            raise ValueError(f"reversed sync_outer for sync_id={sync_id}")
        if begin.get("step") != end.get("step"):
            raise ValueError(f"step mismatch for sync_id={sync_id}")
        if end.get("status") != "ok":
            raise ValueError(f"error status sync {sync_id}")
        if begin.get("source") != end.get("source"):
            raise ValueError(f"source mismatch for sync_id={sync_id}")

        naive = bool(begin.get("naive", False))
        if naive:
            for phase in _SINGLE_PHASES:
                if sync_id in single_begins[phase] or sync_id in single_ends[phase]:
                    raise ValueError(f"naive sync {sync_id} has unexpected {phase} phase")
            if sync_id in kv_begins or sync_id in kv_ends:
                raise ValueError(f"naive sync {sync_id} has unexpected KV phase")
        else:
            phase_bounds = {}
            for phase in _SINGLE_PHASES:
                b = single_begins[phase].get(sync_id, [])
                e = single_ends[phase].get(sync_id, [])
                b_event = _one(b, f"{phase}_begin sync_id={sync_id}")
                e_event = _one(e, f"{phase}_end sync_id={sync_id}")
                for child in (b_event, e_event):
                    if child.get("source") != begin.get("source") or child.get("step") != begin.get("step"):
                        raise ValueError(f"source/step mismatch for {phase} sync_id={sync_id}")
                if b_event["ns"] > e_event["ns"] or b_event["ns"] < start_ns or e_event["ns"] > end_ns:
                    raise ValueError(f"invalid {phase} bounds for sync_id={sync_id}")
                if b_event.get("rebuild_group_policy") != e_event.get("rebuild_group_policy"):
                    raise ValueError(f"inconsistent {phase} policy for sync_id={sync_id}")
                phase_bounds[phase] = (b_event["ns"], e_event["ns"])

            # Two disjoint KV pairs, one per operation, in time order release < resume.
            kv_bounds = {}
            for operation in _KV_OPERATIONS:
                b = [e for e in kv_begins.get(sync_id, []) if e.get("operation") == operation]
                e = [e for e in kv_ends.get(sync_id, []) if e.get("operation") == operation]
                b_event = _one(b, f"{_KV_PHASE}_begin operation={operation} sync_id={sync_id}")
                e_event = _one(e, f"{_KV_PHASE}_end operation={operation} sync_id={sync_id}")
                for child in (b_event, e_event):
                    if child.get("source") != begin.get("source") or child.get("step") != begin.get("step"):
                        raise ValueError(f"source/step mismatch for KV {operation} sync_id={sync_id}")
                if b_event["ns"] > e_event["ns"] or b_event["ns"] < start_ns or e_event["ns"] > end_ns:
                    raise ValueError(f"invalid KV {operation} bounds for sync_id={sync_id}")
                if b_event.get("rebuild_group_policy") != e_event.get("rebuild_group_policy"):
                    raise ValueError(f"inconsistent KV {operation} policy for sync_id={sync_id}")
                kv_bounds[operation] = (b_event["ns"], e_event["ns"])

            # release -> prepare -> transfer -> teardown -> resume (no overlap).
            ordered = [
                ("release", kv_bounds["release"]),
                ("prepare_group", phase_bounds["prepare_group"]),
                ("transfer", phase_bounds["transfer"]),
                ("teardown_group", phase_bounds["teardown_group"]),
                ("resume", kv_bounds["resume"]),
            ]
            for (left_name, left), (right_name, right) in zip(ordered, ordered[1:], strict=False):
                if left[1] > right[0]:
                    raise ValueError(f"phase order {left_name} -> {right_name} for sync_id={sync_id}")

        spans.append(("sync", start_ns, end_ns))

    return sorted(spans, key=lambda row: row[1])


def validate_expected_sync(events, fit, steps, *, interrupted_switch=None):
    """Check driver ``sync_begin``/``sync_end`` against the emitted ``sync_outer`` groups.

    Expected driver syncs are one per trained step (``step >= critic_warmup``)
    plus the pre-training startup sync at ``global_steps == 0`` when
    ``critic_warmup <= 0`` (or when ``fit["startup_sync_expected"]`` is set).
    A retained-batch step may explicitly replace its ordinary sync with one
    successful scheduled-switch publication of the actual pre-update version.
    Every driver sync must wrap exactly one ``sync_outer`` with the same step,
    source and time containment. Any remaining ``sync_outer`` is a switch extra
    sync and must lie inside a ``resize_switch_begin``/``resize_switch_end`` span.
    """
    driver = fit["source"]
    critic_warmup = int(fit.get("critic_warmup", 0) or 0)
    startup_step = int(fit.get("resume_global_step", 0) or 0)
    expected = {step for step in steps if step >= critic_warmup}
    startup = bool(fit.get("startup_sync_expected", critic_warmup <= startup_step))
    if startup:
        expected.add(startup_step)
    else:
        expected.discard(startup_step)

    replacements = _index(events, "sync_replaced_by_resize", "step")
    for step, markers in replacements.items():
        marker = _one(markers, f"sync_replaced_by_resize step={step}")
        if type(step) is not int or step not in steps or marker.get("source") != driver:
            raise ValueError(f"invalid replacement step/source for step {step}")
        proposals = [
            event
            for event in events
            if event["name"] == "resize_proposal" and event.get("step") == step and event.get("source") == driver
        ]
        proposal = _one(proposals, f"replacement resize_proposal step={step}")
        if proposal.get("decision") != "accepted":
            raise ValueError(f"replacement step {step} requires an accepted resize")
        ready = _one(
            [event for event in events if event["name"] == "train_batch_ready" and event.get("step") == step],
            f"replacement train_batch_ready step={step}",
        )
        if ready.get("source") != driver or ready.get("batch") != marker.get("batch") or ready["ns"] > marker["ns"]:
            raise ValueError(f"replacement step {step} has inconsistent retained batch")
        switches = [event for event in events if event["name"] == "resize_switch_begin" and event.get("step") == step]
        finishes = [event for event in events if event["name"] == "resize_switch_end" and event.get("step") == step]
        switch = _one(switches, f"replacement resize_switch_begin step={step}")
        finish = _one(finishes, f"replacement resize_switch_end step={step}")
        if (
            switch.get("source") != driver
            or finish.get("source") != driver
            or switch.get("switch_kind") != "scheduled"
            or finish.get("switch_kind") != "scheduled"
            or finish.get("success") is not True
            or not proposal["ns"] <= switch["ns"] <= finish["ns"] <= marker["ns"]
        ):
            raise ValueError(f"replacement step {step} requires a successful scheduled switch")
        publications = [
            event
            for event in events
            if event["name"] == "sync_outer_begin" and switch["ns"] <= event["ns"] <= finish["ns"]
        ]
        publication = _one(publications, f"replacement sync_outer_begin step={step}")
        completion = _one(
            [
                event
                for event in events
                if event["name"] == "sync_outer_end" and event.get("sync_id") == publication.get("sync_id")
            ],
            f"replacement sync_outer_end step={step}",
        )
        initial_version = fit.get("actor_updates_before", max(0, startup_step - max(1, critic_warmup) + 1))
        if type(initial_version) is not int or initial_version < 0:
            raise ValueError("invalid initial actor update count")
        version = initial_version + sum(previous >= critic_warmup for previous in steps if previous < step)
        if (
            publication.get("source") != driver
            or publication.get("trainer_step") != step
            or type(publication.get("weight_version")) is not int
            or type(marker.get("weight_version")) is not int
            or publication.get("weight_version") != version
            or marker.get("weight_version") != version
            or completion.get("source") != driver
            or completion.get("status") != "ok"
            or not publication["ns"] <= completion["ns"] <= finish["ns"]
        ):
            raise ValueError(f"replacement step {step} has invalid weight publication")
        updates = [event for event in events if event["name"] == "actor_update_begin" and event.get("step") == step]
        if any(event["ns"] < marker["ns"] for event in updates):
            raise ValueError(f"replacement step {step} must precede actor update")
    expected.difference_update(replacements)

    begins = _index(events, "sync_begin", "step")
    ends = _index(events, "sync_end", "step")
    for label, table in (("sync_begin", begins), ("sync_end", ends)):
        for step, rows in table.items():
            _one(rows, f"{label} step={step}")
    got = set(begins)
    if got != expected or set(ends) != expected:
        raise ValueError(f"driver sync steps {sorted(got)} / {sorted(ends)} do not match expected {sorted(expected)}")
    for step in sorted(expected):
        begin = _one(begins[step], f"sync_begin step={step}")
        end = _one(ends[step], f"sync_end step={step}")
        if begin["source"] != driver or end["source"] != driver:
            raise ValueError(f"driver sync step {step} has wrong source")
        if begin["ns"] > end["ns"]:
            raise ValueError(f"reversed driver sync step {step}")

    outer_begins = _index(events, "sync_outer_begin")
    outer_ends = _index(events, "sync_outer_end")
    if set(outer_begins) != set(outer_ends):
        raise ValueError("unpaired sync_outer_begin/end")
    outers = []
    for sync_id, rows in outer_begins.items():
        begin = _one(rows, f"sync_outer_begin sync_id={sync_id}")
        end = _one(outer_ends[sync_id], f"sync_outer_end sync_id={sync_id}")
        outers.append((sync_id, begin.get("step"), begin.get("source"), begin["ns"], end["ns"]))

    used = set()
    for step in sorted(expected):
        begin = begins[step][0]
        end = ends[step][0]
        matches = [
            row
            for row in outers
            if row[1] == step and row[2] == driver and begin["ns"] <= row[3] and row[4] <= end["ns"]
        ]
        if len(matches) != 1:
            raise ValueError(f"driver sync step {step} must wrap exactly one sync_outer; found {len(matches)}")
        used.add(matches[0][0])

    switch_begins = sorted((e for e in events if e["name"] == "resize_switch_begin"), key=lambda e: e["ns"])
    switch_ends = sorted((e for e in events if e["name"] == "resize_switch_end"), key=lambda e: e["ns"])
    if interrupted_switch is not None:
        if switch_begins != [interrupted_switch] or switch_ends:
            raise ValueError("failure prefix must have only its explicitly interrupted switch")
    elif len(switch_begins) != len(switch_ends):
        raise ValueError("unpaired resize_switch_begin/end")
    switch_spans = []
    completed_begins = [] if interrupted_switch is not None else switch_begins
    for begin, end in zip(completed_begins, switch_ends, strict=True):
        if begin["ns"] > end["ns"]:
            raise ValueError("reversed resize switch")
        switch_spans.append((begin["ns"], end["ns"]))

    for sync_id, _step, _source, start, end in outers:
        if sync_id in used:
            continue
        if not any(left <= start and end <= right for left, right in switch_spans):
            raise ValueError(f"sync_outer {sync_id} is not wrapped by a driver sync or switch")


def analyze_sync_for_run(events, fit, steps):
    """Validate expected driver syncs, then return ``sync_outer`` spans."""
    validate_expected_sync(events, fit, steps)
    return analyze_sync(events)
