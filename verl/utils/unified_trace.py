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

"""Process-local observation for the one-step training pipeline (Linux, shared output directory)."""

import json
import os
import time
import uuid
from pathlib import Path
from threading import Lock


class Recorder:
    def __init__(self, context):
        self.context = dict(context)
        self.pid = os.getpid()
        self.source = uuid.uuid4().hex
        self.identity = {
            "source": self.source,
            "run_id": context["run_id"],
            "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            "time_namespace": os.readlink("/proc/self/ns/time"),
        }
        self._directory = Path(context["directory"])
        self._buffer = []
        self._seq = 0
        self._chunk = 0
        self._lock = Lock()
        self._flush_lock = Lock()

    def mark(self, name, *, ns=None, **fields):
        # Producers only append. File I/O belongs to a flush at a safe boundary.
        with self._lock:
            stamp = time.monotonic_ns() if ns is None else ns
            self._buffer.append({**fields, **self.identity, "name": name, "ns": stamp, "seq": self._seq})
            self._seq += 1

    def flush(self):
        with self._flush_lock:
            with self._lock:
                events, self._buffer = self._buffer, []
            if not events:
                return
            path = self._directory / f"events-{self.source}-{self._chunk:08d}.jsonl"
            partial = path.with_suffix(".partial")
            # A failed publication propagates; never retry as a successful shorter chunk.
            with partial.open("x", encoding="utf-8") as stream:
                for event in events:
                    stream.write(json.dumps(event, separators=(",", ":"), allow_nan=False) + "\n")
            partial.replace(path)
            self._chunk += 1


_local = None


def current_trace():
    return _local if _local is not None and _local.pid == os.getpid() else None


def attach_trace(context):
    global _local
    if not context:
        return None
    recorder = current_trace()
    if recorder is None or recorder.context != context:
        _local = Recorder(context)
    return _local


def start_driver_trace(config):
    global _local
    trainer = config.get("trainer", {})
    if not trainer.get("unified_trace", {}).get("enable", False):
        _local = None
        return None
    start = time.monotonic_ns()
    wall = time.time_ns()  # Metadata only; no durations are computed with this clock.
    run_id = uuid.uuid4().hex
    directory = Path(trainer["default_local_dir"]).resolve() / "unified-trace" / run_id
    directory.mkdir(parents=True, exist_ok=False)
    trace = attach_trace({"run_id": run_id, "directory": str(directory)})
    clock = {**trace.identity, "start_mono_ns": start, "start_wall_ns": wall, "origin": "driver"}
    (directory / "host-clock.json").write_text(json.dumps(clock) + "\n", encoding="utf-8")
    return trace
