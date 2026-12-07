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

"""Validate a single one-step trace and export JSON. No Ray, torch or GPU imports."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from unified_trace_requests import analyze_requests
from unified_trace_sync import analyze_sync_for_run


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_run(directory):
    directory = Path(directory)
    clock = json.loads((directory / "host-clock.json").read_text())
    require(clock["origin"] == "driver", "missing driver origin")
    require(not any(directory.glob("*.partial")), "unpublished source chunk")
    events = []
    next_seq = Counter()
    for path in sorted(directory.glob("events-*.jsonl")):
        with path.open() as stream:
            for line in stream:
                event = json.loads(line)
                require(
                    all(clock[k] == event[k] for k in ("run_id", "boot_id", "time_namespace")),
                    f"incomparable clocks or run: {path.name}",
                )
                source = event["source"]
                require(event["seq"] == next_seq[source], f"lost or repeated event in {source}")
                require(type(event["ns"]) is int and event["ns"] >= clock["start_mono_ns"], "invalid timestamp")
                next_seq[source] += 1
                events.append(event)
    return clock, events


def one(rows, name):
    require(len(rows) == 1, f"expected one {name}; found {len(rows)}")
    return rows[0]


def indexed(events, name, field):
    result = {}
    for e in events:
        if e["name"] == name:
            k = e[field]
            require(k not in result, f"duplicate {name}: {k}")
            result[k] = e
    return result


def interval(start, end, name):
    require(start <= end, f"reversed {name}")
    return start, end


def buckets(start, end, spans):
    # Intersect observed intervals with the full driver step. Restore/switch may
    # contain sync or be nested in wait: charge only the outer switch there.
    priority = ("switch", "sync", "train", "wait")
    edges = defaultdict(Counter)
    for bucket, left, right in spans:
        left, right = max(start, left), min(end, right)
        if left < right:
            edges[left][bucket] += 1
            edges[right][bucket] -= 1
    result = dict.fromkeys((*priority, "gap"), 0)
    active = Counter()
    last = start
    for t in sorted({*edges, end}):
        result[next((key for key in priority if active[key]), "gap")] += t - last
        active.update(edges[t])
        last = t
    return result


def switch_spans(by_name, fit, starts, ends):
    spans = []
    restores = int(fit["startup_restore_expected"])
    require(
        len(by_name["startup_restore_begin"]) == len(by_name["startup_restore_end"]) == restores,
        "unexpected or incomplete startup restore",
    )
    for begin, end in zip(by_name["startup_restore_begin"], by_name["startup_restore_end"], strict=True):
        spans.append(("switch", *interval(begin["ns"], end["ns"], "restore")))
    expected = Counter(item["step"] for item in fit["scheduled_proposals"] if item["step"] in starts)
    proposals = by_name["resize_proposal"]
    require(all(e["decision"] in ("accepted", "rejected", "hold") for e in proposals), "invalid decision")
    require(expected == Counter(e["step"] for e in proposals), "missing or extra resize proposal")
    accepted = Counter(e["step"] for e in proposals if e["decision"] == "accepted")
    begins = sorted(by_name["resize_switch_begin"], key=lambda e: e["ns"])
    finishes = sorted(by_name["resize_switch_end"], key=lambda e: e["ns"])
    expected_switches = Counter((k, "scheduled") for k in accepted.elements())
    if restores:
        expected_switches[(fit["expected_first_step"], "startup_restore")] += 1
    require(
        Counter((e["step"], e["switch_kind"]) for e in begins)
        == expected_switches
        == Counter((e["step"], e["switch_kind"]) for e in finishes),
        "switch does not match proposal or restore",
    )
    for begin, end in zip(begins, finishes, strict=True):
        k = begin["step"]
        require(k == end["step"] and starts[k]["ns"] <= begin["ns"] <= end["ns"] <= ends[k]["ns"], "invalid switch")
        require(begin["switch_kind"] == end["switch_kind"] and end["success"], "wrong switch outcome")
        if begin["switch_kind"] == "startup_restore":
            require(spans[0][1] <= begin["ns"] <= end["ns"] <= spans[0][2], "switch outside startup restore")
        spans.append(("switch", begin["ns"], end["ns"]))
    return spans


def analyze(clock, events):
    origin = clock["start_mono_ns"]
    by_name = defaultdict(list)
    for event in events:
        by_name[event["name"]].append(event)
    fit = one(by_name["fit_begin"], "fit_begin")
    done = one(by_name["training_complete"], "training_complete")
    src = clock["source"]
    require(fit["source"] == done["source"] == src, "wrong driver")
    starts = indexed(events, "step_begin", "step")
    ends = indexed(events, "step_complete", "step")
    steps = sorted(starts)
    require(
        steps and steps == list(range(fit["expected_first_step"], fit["expected_final_step"] + 1)), "unexpected steps"
    )
    require(set(ends) == set(steps), "missing step return")
    require(done["ns"] == ends[steps[-1]]["ns"], "training_complete is not last step return")
    submit = indexed(events, "gen_task_submit", "batch")
    gen = indexed(events, "gen_batch_begin", "batch")
    generated = indexed(events, "gen_batch_end", "batch")
    need = indexed(events, "train_need_batch", "step")
    ready = indexed(events, "train_batch_ready", "step")
    updates = indexed(events, "actor_update_begin", "step")
    updated = indexed(events, "actor_update_end", "step")
    require(set(need) == set(ready) == set(steps), "incomplete fetch")
    consumed = [need[k]["batch"] for k in steps]
    require(
        len(set(consumed)) == len(steps) and set(consumed) == set(gen) == set(generated) == set(submit),
        "missing, extra, or reused generation batch",
    )
    for table in (starts, ends, need, ready, submit, gen, generated, updates, updated):
        require(all(e["source"] == src for e in table.values()), "non-driver source on driver track")
    spans = analyze_sync_for_run(events, fit, steps)
    spans += switch_spans(by_name, fit, starts, ends)
    expected_updates = {k for k in steps if k >= fit["critic_warmup"]}
    require(set(updates) == set(updated) == expected_updates, "missing or extra actor update")
    requests = analyze_requests(events, submit, origin)
    result = []
    previous_end = fit["ns"]
    previous_update = None
    for step, batch in zip(steps, consumed, strict=True):
        start, end = interval(starts[step]["ns"], ends[step]["ns"], "step")
        require(starts[step]["source"] == ends[step]["source"] == src and previous_end <= start, "step order/source")
        previous_end = end
        g0, g1 = interval(gen[batch]["ns"], generated[batch]["ns"], "generation")
        w0, w1 = interval(need[step]["ns"], ready[step]["ns"], "wait")
        require(submit[batch]["ns"] <= g0 and g1 <= w1 and start <= w0 <= w1 <= end, "invalid batch ordering")
        require(ready[step]["batch"] == batch, "wrong ready batch")
        require(starts[step]["batch"] == ends[step]["batch"] == batch, "wrong step batch")
        require(
            submit[batch]["weight_version"] == gen[batch]["weight_version"] == generated[batch]["weight_version"],
            "generation version changed",
        )
        require(
            submit[batch]["expected_requests"] == generated[batch]["returned_samples"] == ready[step]["got_samples"],
            "generation/fetch sample count mismatch",
        )
        spans.append(("wait", w0, w1))
        u0 = u1 = duration = None
        if step in updates:
            u0, u1 = interval(updates[step]["ns"], updated[step]["ns"], "update")
            require(w1 <= u0 <= u1 <= end and updates[step]["batch"] == updated[step]["batch"] == batch, "wrong update")
            duration = u1 - u0
            spans.append(("train", u0, u1))
        overlap = None if previous_update is None else max(0, min(g1, previous_update[1]) - max(g0, previous_update[0]))
        result.append(
            {
                "step": step,
                "batch": batch,
                "step_begin_ns": start,
                "step_end_ns": end,
                "step_ns": end - start,
                "submit_step": submit[batch]["step"],
                "submit_ns": submit[batch]["ns"],
                "gen_begin_ns": g0,
                "gen_end_ns": g1,
                "generation_ns": g1 - g0,
                "need_ns": w0,
                "ready_ns": w1,
                "remaining_wait_ns": w1 - w0,
                "weight_version": submit[batch]["weight_version"],
                "version_before": updates[step]["version_before"] if step in updates else None,
                "version_after": updated[step]["version_after"] if step in updates else None,
                "update_begin_ns": u0,
                "update_end_ns": u1,
                "update_ns": duration,
                "R_k": (g1 - g0) / duration if duration else None,
                "eta_overlap": overlap / (g1 - g0) if overlap is not None and g1 > g0 else None,
                "requests": requests[batch],
            }
        )
        previous_update = (u0, u1) if u0 is not None else None
    for row in result:
        row["buckets_ns"] = buckets(row["step_begin_ns"], row["step_end_ns"], spans)
    whole = done["ns"] - origin
    return {
        "run_id": clock["run_id"],
        "driver_origin_ns": origin,
        "training_complete_ns": done["ns"],
        "driver_elapsed_ns": whole,
        "outside_steps_ns": whole - sum(r["step_ns"] for r in result),
        "steps": result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="run directory containing host-clock.json and source chunks")
    args = parser.parse_args()
    try:
        result = analyze(*load_run(args.directory))
        print(json.dumps(result, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"Incomplete or invalid unified trace: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
