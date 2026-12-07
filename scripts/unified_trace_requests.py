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

"""Request-lineage validation and per-batch analytics for unified traces.

Stdlib only.  Everything is joined by the driver-provided ``batch`` id plus the
per-turn request identity ``(req, turn)``; routing ids and local priorities are
never used as lineage.  Untagged batches/events are ignored (validation runs may
not carry the batch carrier).
"""

from __future__ import annotations

from collections import Counter, defaultdict

NS = 1_000_000_000
REQUEST_STAGES = (
    "client_enter",
    "allocator_req",
    "allocator_recv",
    "allocator_reply",
    "dispatch",
    "client_complete",
    "client_reply",
)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _int(event, field, batch):
    _require(field in event, f"batch {batch}: missing {field} on {event.get('name')}")
    value = event[field]
    _require(type(value) is int, f"batch {batch}: {field} must be int")
    return value


def _identity(identity, event, batch):
    for field in ("run_id", "boot_id", "time_namespace"):
        _require(field in event, f"batch {batch}: event missing {field}")
        identity.setdefault(field, event[field])
        _require(identity[field] == event[field], f"batch {batch}: inconsistent {field}")


def _clock(event, batch, origin_ns):
    ns = _int(event, "ns", batch)
    _require(ns >= origin_ns, f"batch {batch}: {event['name']} precedes clock origin")
    return ns


def _index(rows, name, batch, *fields):
    result = {}
    for event in rows.get(name, []):
        values = tuple(_int(event, field, batch) for field in fields)
        key = values[0] if len(values) == 1 else values
        _require(key not in result, f"batch {batch}: duplicate {name} {key}")
        result[key] = event
    return result


def _one(rows, name, batch):
    got = rows.get(name, [])
    _require(len(got) == 1, f"batch {batch}: expected one {name}, found {len(got)}")
    return got[0]


def _seconds(delta):
    return delta / NS


def _inflight_summary(intervals, origin_ns):
    """Exact half-open [start, end) sweep in whole seconds relative to origin."""
    _require(type(origin_ns) is int, "origin_ns must be int")
    _require(intervals, "in-flight summary requires intervals")
    edges = defaultdict(int)
    for start, end in intervals:
        _require(start <= end, "in-flight request has reversed interval")
        if start == end:
            continue
        edges[start] += 1
        edges[end] -= 1

    if not edges:
        return {"max": 0, "mean_per_second": 0.0, "seconds": []}
    times = sorted(edges)
    segments = []
    active = 0
    for i, left in enumerate(times[:-1]):
        active += edges[left]
        right = times[i + 1]
        if left < right:
            segments.append((left, right, active))
    span_start = times[0]
    span_end = times[-1]
    first_second = (span_start - origin_ns) // NS
    last_second = (span_end - 1 - origin_ns) // NS
    seconds = []
    for second in range(first_second, last_second + 1):
        lower = origin_ns + second * NS
        upper = lower + NS
        area = 0
        peak = 0
        for left, right, count in segments:
            overlap = min(right, upper) - max(left, lower)
            if overlap > 0:
                area += overlap * count
                peak = max(peak, count)
        seconds.append(
            {
                "second": second,
                "mean_inflight": area / NS,
                "max_inflight": peak,
                "active_ns": area,
            }
        )
    total = sum(row["active_ns"] for row in seconds)
    return {
        "max": max(row["max_inflight"] for row in seconds),
        "mean_per_second": total / (len(seconds) * NS),
        "seconds": seconds,
    }


def _worker_init_index(events, identity, origin_ns):
    """Pair worker_init_begin/end by (source, worker), keeping every generation."""
    begins = defaultdict(list)
    ends = defaultdict(list)
    for event in events:
        if event.get("name") == "worker_init_begin":
            _identity(identity, event, event.get("worker"))
            begins[(event.get("source"), _int(event, "worker", event.get("worker")))].append(
                (_clock(event, event.get("worker"), origin_ns), event)
            )
        elif event.get("name") == "worker_init_end":
            _identity(identity, event, event.get("worker"))
            ends[(event.get("source"), _int(event, "worker", event.get("worker")))].append(
                (_clock(event, event.get("worker"), origin_ns), event)
            )
    result = {}
    for key, start_rows in begins.items():
        end_rows = sorted(ends.get(key, []))
        _require(len(start_rows) == len(end_rows), f"worker {key}: init begin/end cardinality mismatch")
        starts = sorted(start_rows)
        for (begin_ns, _), (end_ns, end_event) in zip(starts, end_rows, strict=True):
            _require(begin_ns <= end_ns, f"worker {key}: reversed init")
            result.setdefault(key, []).append((begin_ns, end_ns, end_event))
    return result


def _latest_init(begin_index, source, worker, before_ns, batch):
    rows = [row for row in begin_index.get((source, worker), []) if row[1] <= before_ns]
    _require(rows, f"batch {batch}: no worker init before first dispatch for worker {worker}")
    return max(rows, key=lambda row: row[1])


def analyze_requests(events, batches, origin_ns):
    """Validate request lineage and return per-batch request analytics.

    ``batches`` maps ``int(batch) -> gen_task_submit``.  The submit event must
    carry ``expected_requests`` (number of samples, not LLM turns).
    """
    _require(type(origin_ns) is int, "origin_ns must be int")
    _require(isinstance(batches, dict), "batches must be dict")
    identity = {}
    by_batch = defaultdict(lambda: defaultdict(list))
    for event in events:
        _require(isinstance(event, dict) and "name" in event, "malformed event")
        name = event["name"]
        if name in ("worker_init_begin", "worker_init_end"):
            continue  # paired globally below
        if "batch" not in event or type(event["batch"]) is not int:
            continue  # untagged (validation) event
        batch = event["batch"]
        if batch not in batches:
            continue
        _identity(identity, event, batch)
        _clock(event, batch, origin_ns)
        by_batch[batch][name].append(event)
    worker_inits = _worker_init_index(events, identity, origin_ns)

    result = {}
    for batch, submit in sorted(batches.items()):
        _require(type(batch) is int, "batch keys must be int")
        _require(submit.get("name") == "gen_task_submit", f"batch {batch}: invalid submit event")
        _identity(identity, submit, batch)
        submit_ns = _clock(submit, batch, origin_ns)
        expected = _int(submit, "expected_requests", batch)
        _require(expected > 0, f"batch {batch}: expected_requests must be positive")
        rows = by_batch[batch]

        dispatch = _index(rows, "driver_worker_dispatch", batch, "worker")
        results = _index(rows, "driver_worker_result", batch, "worker")
        _require(set(dispatch) == set(results), f"batch {batch}: dispatch/result worker mismatch")

        ready = _index(rows, "worker_result_ready", batch, "worker")
        worker_end = _index(rows, "worker_batch_end", batch, "worker")
        worker_batch = _index(rows, "worker_batch_begin", batch, "worker")
        for group in (worker_batch, worker_end, ready):
            _require(group.keys() == dispatch.keys(), f"batch {batch}: worker event coverage mismatch")
            for worker, event in group.items():
                sent = _int(dispatch[worker], "sample_count", batch)
                label = f"batch {batch} worker {worker}: {event['name']}"
                _require(_int(event, "batch_sample_count", batch) == expected, f"{label} batch count mismatch")
                _require(_int(event, "worker_sample_count", batch) == sent, f"{label} worker count mismatch")
                if group is worker_batch:
                    _require(type(event.get("reused")) is bool, f"{label} missing reused")
                else:
                    _require(_int(event, "result_count", batch) == sent, f"{label} result count mismatch")
        for worker, event in dispatch.items():
            _require(_int(event, "sample_count", batch) > 0, f"batch {batch}: empty dispatch")
        for worker, event in results.items():
            _require(event.get("ok") is True, f"batch {batch}: failed worker result")
            _require(
                _int(event, "sample_count", batch) == _int(dispatch[worker], "sample_count", batch),
                f"batch {batch}: dispatch/result count mismatch",
            )
            _require(
                _clock(event, batch, origin_ns) >= _clock(dispatch[worker], batch, origin_ns),
                f"batch {batch}: reversed worker result",
            )
        _require(
            sum(_int(e, "sample_count", batch) for e in dispatch.values()) == expected,
            f"batch {batch}: dispatched count != expected_requests",
        )
        _require(
            sum(_int(e, "sample_count", batch) for e in results.values()) == expected,
            f"batch {batch}: returned count != expected_requests",
        )

        stage_events = {name: _index(rows, name, batch, "req", "turn") for name in REQUEST_STAGES}
        request_keys = sorted(stage_events["client_enter"])
        for name, indexed in stage_events.items():
            _require(set(indexed) == set(request_keys), f"batch {batch}: {name} request/turn coverage mismatch")
        _require(
            {req for req, _ in request_keys} == set(range(expected)), f"batch {batch}: request lineage missing samples"
        )
        turns = defaultdict(list)
        for req, turn in request_keys:
            turns[req].append(turn)
        for req, values in turns.items():
            _require(
                sorted(values) == list(range(len(values))),
                f"batch {batch} request {req}: turns are not contiguous from 0",
            )

        timings = {}
        sample_owner = {}
        for key in request_keys:
            ordered = [_clock(stage_events[name][key], batch, origin_ns) for name in REQUEST_STAGES]
            _require(
                all(a <= b for a, b in zip(ordered, ordered[1:], strict=False)),
                f"batch {batch} request/turn {key}: stage order violation",
            )
            events_at_key = {name: stage_events[name][key] for name in REQUEST_STAGES}
            worker = _int(events_at_key["client_enter"], "worker", batch)
            _require(worker in dispatch, f"batch {batch}: request uses unknown worker")
            _require(sample_owner.setdefault(key[0], worker) == worker, f"batch {batch}: sample changed worker")
            _require(
                all(_int(ev, "worker", batch) == worker for ev in events_at_key.values()),
                f"batch {batch}: request stages disagree on worker",
            )
            _require(
                _int(events_at_key["client_enter"], "sample_index", batch) >= 0, f"batch {batch}: invalid sample_index"
            )
            _require(_int(events_at_key["client_enter"], "rollout_n", batch) >= 0, f"batch {batch}: invalid rollout_n")
            _require(_int(events_at_key["client_enter"], "priority", batch) >= 0, f"batch {batch}: invalid priority")
            _require(
                _int(events_at_key["client_enter"], "prompt_tokens", batch) >= 0,
                f"batch {batch}: invalid prompt_tokens",
            )
            _require(
                _int(events_at_key["client_complete"], "response_tokens", batch) >= 0,
                f"batch {batch}: invalid response_tokens",
            )
            replicas = {
                events_at_key[name].get("replica_id") for name in ("allocator_reply", "dispatch", "client_reply")
            }
            _require(
                len(replicas) == 1 and None not in replicas,
                f"batch {batch} request/turn {key}: replica lineage mismatch",
            )
            timings[key] = dict(zip(REQUEST_STAGES, ordered, strict=True))

        samples_by_worker = Counter(sample_owner.values())
        for worker, event in dispatch.items():
            _require(
                samples_by_worker[worker] == _int(event, "sample_count", batch),
                f"batch {batch} worker {worker}: distinct sample count mismatch",
            )
        ready_ns = {worker: _clock(event, batch, origin_ns) for worker, event in ready.items()}
        for worker in ready:
            _require(
                ready_ns[worker] <= _clock(results[worker], batch, origin_ns),
                f"batch {batch}: worker_result_ready follows driver result",
            )
        last_ready = max(ready_ns.values())
        tail = {}
        for name in ("driver_gathered", "batch_concat_end"):
            event = _one(rows, name, batch)
            _require(_int(event, "sample_count", batch) == expected, f"batch {batch}: {name} count mismatch")
            tail[name] = _clock(event, batch, origin_ns)
        tail["last_worker_result_ready"] = last_ready
        _require(
            last_ready <= tail["driver_gathered"] <= tail["batch_concat_end"], f"batch {batch}: tail order violation"
        )

        # The winning request is the first actually dispatched one.  A
        # pre-initialized or reused worker is already ready at submit, so no
        # pre-submit init is charged and no negative value is reported.
        winner = min(request_keys, key=lambda key: (timings[key]["dispatch"], key))
        winner_dispatch = stage_events["dispatch"][winner]
        winner_source = winner_dispatch["source"]
        winner_worker = _int(stage_events["client_enter"][winner], "worker", batch)
        dispatch_ns = timings[winner]["dispatch"]
        init_begin, init_end, _ = _latest_init(worker_inits, winner_source, winner_worker, dispatch_ns, batch)
        enter_ns = timings[winner]["client_enter"]
        ready_ns = max(submit_ns, min(init_end, dispatch_ns))
        _require(
            ready_ns <= enter_ns,
            f"batch {batch}: winning request enters client before worker is ready",
        )
        init_overlap = max(0, min(init_end, dispatch_ns) - max(init_begin, submit_ns))
        breakdown_ns = {
            "worker_init_original_begin_ns": init_begin,
            "worker_init_original_end_ns": init_end,
            "worker_init_original_ns": init_end - init_begin,
            "worker_init_overlap_ns": init_overlap,
            "submit_to_worker_init_begin_ns": max(0, init_begin - submit_ns),
            "submit_to_worker_ready_ns": ready_ns - submit_ns,
            "worker_ready_to_client_enter_ns": enter_ns - ready_ns,
            "client_enter_to_allocator_req_ns": timings[winner]["allocator_req"] - enter_ns,
            "allocator_req_to_recv_ns": timings[winner]["allocator_recv"] - timings[winner]["allocator_req"],
            "allocator_recv_to_reply_ns": timings[winner]["allocator_reply"] - timings[winner]["allocator_recv"],
            "allocator_reply_to_dispatch_ns": dispatch_ns - timings[winner]["allocator_reply"],
            "submit_to_dispatch_ns": dispatch_ns - submit_ns,
        }
        intervals = [(timings[key]["dispatch"], timings[key]["client_complete"]) for key in request_keys]
        result[batch] = {
            "expected_requests": expected,
            "first_dispatch_breakdown_s": {
                key.removesuffix("_ns") + "_s": _seconds(value) for key, value in breakdown_ns.items()
            },
            "worker_count": len(dispatch),
            "worker_sample_counts": dict(samples_by_worker),
            "request_count": len(request_keys),
            "winner": {
                "req": winner[0],
                "turn": winner[1],
                "worker": winner_worker,
                "worker_reused": bool(worker_batch[winner_worker]["reused"]),
            },
            "worker_init_original_ns": {
                "begin": init_begin,
                "end": init_end,
                "reused_at_batch": bool(worker_batch[winner_worker]["reused"]),
            },
            "worker_dispatch_ns": {w: _clock(e, batch, origin_ns) for w, e in dispatch.items()},
            "worker_result_ns": {w: _clock(e, batch, origin_ns) for w, e in results.items()},
            "request_timings_ns": {f"{req}:{turn}": values for (req, turn), values in timings.items()},
            "first_dispatch_breakdown_ns": breakdown_ns,
            "tail_ns": tail,
            "tail_breakdown_s": {
                "result_to_gather_s": _seconds(tail["driver_gathered"] - tail["last_worker_result_ready"]),
                "gather_to_concat_s": _seconds(tail["batch_concat_end"] - tail["driver_gathered"]),
                "submit_to_concat_s": _seconds(tail["batch_concat_end"] - submit_ns),
            },
            "n_inflight": _inflight_summary(intervals, origin_ns),
        }
    return result
