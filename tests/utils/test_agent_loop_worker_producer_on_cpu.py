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

"""Exercise the worker's real split-batch recording path without Ray or models."""

import ast
import asyncio
import json
import os
import runpy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[2]


def method(path, name, class_name=None):
    tree = ast.parse(path.read_text())
    parent = next(n for n in tree.body if getattr(n, "name", None) == class_name) if class_name else tree
    return next(n for n in parent.body if getattr(n, "name", None) == name)


def test_worker_counts_its_chunk_not_the_batch_label(tmp_path):
    source = ROOT / "verl/experimental/agent_loop/agent_loop.py"
    ns = {
        "Any": Any,
        "DataProto": list,
        "asyncio": asyncio,
        "os": os,
        "RolloutTraceConfig": SimpleNamespace(
            get_instance=lambda: SimpleNamespace(max_samples_per_step_per_worker=None)
        ),
    }
    methods = [
        method(ROOT / "verl/utils/unified_trace_request.py", "batch_identity"),
        method(source, "get_trajectory_info"),
        method(source, "generate_sequences", "AgentLoopWorker"),
    ]
    for node in methods:
        node.decorator_list = []
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(source), "exec"), ns)
    recorder = runpy.run_path(str(ROOT / "verl/utils/unified_trace.py"))["Recorder"]
    trace = recorder({"run_id": "local", "directory": str(tmp_path)})

    class Indices(list):
        def tolist(self):
            return list(self)

    class Chunk:
        meta_info = {"unified_trace": {"batch": 7, "sample_count": 24}}
        non_tensor_batch = {"index": Indices([10, 11, 12]), "agent_name": ["single"] * 3}

        def __len__(self):
            return len(self.non_tensor_batch["index"])

    async def process_sample(*args, request_scope, **kwargs):
        return request_scope["req"]

    worker = SimpleNamespace(
        _trace=trace,
        _worker_index=1,
        _worker_reused=False,
        rollout_config=SimpleNamespace(temperature=1, top_p=1, top_k=1, calculate_log_probs=True),
        _run_agent_loop=process_sample,
        _postprocess=lambda outputs, **kwargs: outputs,
    )
    assert asyncio.run(ns["generate_sequences"](worker, Chunk(), chunk_offset=5)) == [5, 6, 7]
    events = [json.loads(line) for p in sorted(tmp_path.glob("*.jsonl")) for line in p.read_text().splitlines()]
    assert [(e["name"], e["batch_sample_count"], e["worker_sample_count"], e.get("result_count")) for e in events] == [
        ("worker_batch_begin", 24, 3, None),
        ("worker_batch_end", 24, 3, 3),
        ("worker_result_ready", 24, 3, 3),
    ]
