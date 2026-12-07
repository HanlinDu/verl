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

"""Exercise the real LLMServerClient.generate method with AST-loaded source.

No Ray/torch/omegaconf imports: only the production method bodies are loaded,
matching the CPU runtime-test pattern used elsewhere in this repository.
"""

import ast
import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "verl/workers/rollout/llm_server.py"


class _TokenOutput:
    def __init__(self, token_ids, log_probs=None):
        self.token_ids = list(token_ids)
        self.log_probs = log_probs
        self.extra_fields = {}


class _Recorder:
    def __init__(self):
        self.events = []

    def mark(self, name, *, ns=None, **fields):
        self.events.append({"name": name, "ns": ns, **fields})

    def flush(self):
        return None


class _RemoteAsync:
    def __init__(self, fn):
        self._fn = fn

    async def remote(self, **kwargs):
        return await self._fn(**kwargs)


class _RemoteSync:
    def __init__(self, fn):
        self._fn = fn

    def remote(self, **kwargs):
        return self._fn(**kwargs)


class _Server:
    def __init__(self):
        self.generate = _RemoteAsync(self._generate)

    async def _generate(self, **kwargs):
        del kwargs
        return _TokenOutput([7, 8])


class _TracedBalancer:
    def __init__(self):
        self.acquire_server = _RemoteAsync(self._acquire)
        self.release_server = _RemoteSync(self._release)
        self.trace_fields = []
        self.released = []

    async def _acquire(self, request_id, trace_fields=None):
        del request_id
        self.trace_fields.append(trace_fields)
        return "r0", _Server()

    def _release(self, server_id):
        self.released.append(server_id)


class _UntracedBalancer:
    def __init__(self):
        self.acquire_server = _RemoteAsync(self._acquire)
        self.release_server = _RemoteSync(self._release)
        self.released = []

    async def _acquire(self, request_id):
        del request_id
        return "r0", _Server()

    def _release(self, server_id):
        self.released.append(server_id)


def _load_client_methods():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "LLMServerClient")
    wanted = {"generate", "_acquire_server", "_release_server"}
    found = {
        node.name: node
        for node in cls.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in wanted
    }
    assert set(found) == wanted, f"LLMServerClient is missing {sorted(wanted - set(found))}"
    for node in found.values():
        node.decorator_list = []

    namespace = {
        "Any": Any,
        "Optional": Optional,
        "TokenOutput": _TokenOutput,
        "uuid4": lambda: SimpleNamespace(hex="turn-id"),
        "current_trace": lambda: None,
        "current_request_scope": lambda: None,
        "ray": SimpleNamespace(actor=SimpleNamespace(ActorHandle=object)),
    }
    module = ast.Module(
        body=[found[name] for name in ("generate", "_acquire_server", "_release_server")],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(SOURCE), "exec"), namespace)

    class Client:
        pass

    for name in wanted:
        setattr(Client, name, namespace[name])
    return Client, namespace


def _config():
    return SimpleNamespace(actor_rollout_ref=SimpleNamespace(rollout=SimpleNamespace(name="vllm")))


def _scope():
    return {
        "batch": 3,
        "worker": 0,
        "req": 5,
        "sample_index": 2,
        "rollout_n": 1,
        "priority": 5,
        "turn": -1,
        "prompt_tokens": None,
        "response_tokens": None,
        "replica_id": None,
    }


def test_two_actual_turns_emit_unique_request_identity():
    Client, namespace = _load_client_methods()
    recorder = _Recorder()
    scope = _scope()
    namespace["current_trace"] = lambda: recorder
    namespace["current_request_scope"] = lambda: scope
    balancer = _TracedBalancer()
    client = Client.__new__(Client)
    client.config = _config()
    client._load_balancer = balancer

    async def run():
        await client.generate("r", prompt_ids=[1, 2], sampling_params={})
        await client.generate("r", prompt_ids=[1, 2, 3], sampling_params={})

    asyncio.run(run())

    by_name = {}
    for event in recorder.events:
        by_name.setdefault(event["name"], []).append(event)
    assert [e["turn"] for e in by_name["client_enter"]] == [0, 1]
    assert [e["req"] for e in by_name["client_enter"]] == [5, 5]
    assert [e["prompt_tokens"] for e in by_name["client_complete"]] == [2, 3]
    assert [e["response_tokens"] for e in by_name["client_complete"]] == [2, 2]
    assert [e["turn"] for e in by_name["allocator_req"]] == [0, 1]
    assert balancer.trace_fields[1]["req"] == 5
    assert balancer.trace_fields[1]["turn"] == 1
    assert balancer.released == ["r0", "r0"]


def test_untraced_acquire_keeps_request_id_only_signature():
    Client, namespace = _load_client_methods()
    namespace["current_trace"] = lambda: None
    namespace["current_request_scope"] = lambda: None
    balancer = _UntracedBalancer()
    client = Client.__new__(Client)
    client.config = _config()
    client._load_balancer = balancer

    output = asyncio.run(client.generate("r", prompt_ids=[1], sampling_params={}))
    assert output.token_ids == [7, 8]
    assert balancer.released == ["r0"]
