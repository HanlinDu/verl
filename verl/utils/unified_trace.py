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

import hashlib
import json
import os
import re
import time
import uuid
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

CASE_ENV_KEYS = (
    "DRV1_RUN_ID",
    "DRV1_CASE",
    "DRV1_PROFILE",
    "DRV1_CANDIDATE_SHA",
    "DRV1_CANDIDATE_TREE",
    "DRV1_POLICY_SHA256",
    "DRV1_CANDIDATE_JSON",
)
CONFIG_ENV_KEYS = (
    "VERL_STARTUP_FUSED_FIRST_BATCH",
    "VERL_RESIZE_VERIFY",
    "VERL_CHECKPOINT_VERIFY",
    "VERL_CHECKPOINT_VERIFY_DIR",
)


def case_binding_from_environment(environment=None):
    """Bind an acceptance run explicitly; ordinary tracing remains unbound."""
    environment = os.environ if environment is None else environment
    values = {key: environment.get(key) for key in CASE_ENV_KEYS}
    if not any(value is not None for value in values.values()):
        return None
    if not all(isinstance(value, str) and value for value in values.values()):
        raise ValueError("Incomplete DRV1 case binding")
    for key, size in (
        ("DRV1_RUN_ID", 32),
        ("DRV1_CANDIDATE_SHA", 40),
        ("DRV1_CANDIDATE_TREE", 40),
        ("DRV1_POLICY_SHA256", 64),
    ):
        if re.fullmatch(rf"[0-9a-f]{{{size}}}", values[key]) is None:
            raise ValueError(f"Invalid {key}")
    for key in ("DRV1_CASE", "DRV1_PROFILE"):
        if re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", values[key]) is None:
            raise ValueError(f"Invalid {key}")
    candidate = json.loads(values["DRV1_CANDIDATE_JSON"])
    allowed = {"schema", "repository", "pr", "base_sha", "head_sha", "merge_sha", "tree", "policy_sha256"}
    if not isinstance(candidate, dict) or set(candidate) != allowed:
        raise ValueError("Unexpected fields in DRV1 candidate binding")
    if (
        candidate.get("merge_sha") != values["DRV1_CANDIDATE_SHA"]
        or candidate.get("tree") != values["DRV1_CANDIDATE_TREE"]
        or candidate.get("policy_sha256") != values["DRV1_POLICY_SHA256"]
    ):
        raise ValueError("DRV1 candidate binding differs from the launch identity")
    if (
        type(candidate["schema"]) is not int
        or candidate["schema"] <= 0
        or type(candidate["pr"]) is not int
        or candidate["pr"] <= 0
        or not isinstance(candidate["repository"], str)
        or re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", candidate["repository"]) is None
        or any(
            not isinstance(candidate[key], str) or re.fullmatch(r"[0-9a-f]{40}", candidate[key]) is None
            for key in ("base_sha", "head_sha")
        )
    ):
        raise ValueError("Invalid DRV1 candidate metadata")
    return {
        "run_id": values["DRV1_RUN_ID"],
        "case": values["DRV1_CASE"],
        "profile": values["DRV1_PROFILE"],
        "candidate": candidate,
    }


def redact_config(config):
    """Keep reproducible settings without writing common credential fields to evidence."""
    redacted = []
    sensitive = {
        "TOKEN",
        "PASSWORD",
        "PASSWD",
        "SECRET",
        "CREDENTIALS",
        "API_KEY",
        "AUTHORIZATION",
        "AWSACCESSKEYID",
        "X-AMZ-CREDENTIAL",
        "X-AMZ-SIGNATURE",
        "X-AMZ-SECURITY-TOKEN",
    }
    suffixes = ("_TOKEN", "_PASSWORD", "_SECRET", "_API_KEY", "_ACCESS_KEY", "_ACCESS_KEY_ID")

    def secret(key):
        return key.upper() in sensitive or key.upper().endswith(suffixes)

    def visit(value, path):
        if isinstance(value, dict):
            result = {}
            for key, child in value.items():
                location = f"{path}.{key}" if path else str(key)
                if secret(str(key)):
                    result[key] = "<redacted>"
                    redacted.append(location)
                else:
                    result[key] = visit(child, location)
            return result
        if isinstance(value, list):
            return [visit(child, f"{path}[{index}]") for index, child in enumerate(value)]
        if isinstance(value, str) and value.startswith(("https://", "http://")):
            try:
                parsed = urlsplit(value)
            except ValueError:
                redacted.append(path)
                return "<redacted-url>"
            query = parse_qsl(parsed.query, keep_blank_values=True)
            if parsed.username is not None or any(secret(key) for key, _ in query):
                redacted.append(path)
                host = parsed.netloc.rsplit("@", 1)[-1]
                safe_query = [(key, "<redacted>" if secret(key) else item) for key, item in query]
                return urlunsplit((parsed.scheme, host, parsed.path, urlencode(safe_query), parsed.fragment))
        return value

    return visit(config, ""), redacted


def time_namespace_identity(proc_root=Path("/proc")):
    """Identify the monotonic clock domain without guessing on missing modern interfaces."""
    namespace_directory = proc_root / "self/ns"
    try:
        identity = os.readlink(namespace_directory / "time")
    except FileNotFoundError as missing:
        system = os.uname()
        version = re.match(r"^(\d+)\.(\d+)(?:[.-]|$)", system.release)
        if system.sysname != "Linux" or version is None or tuple(map(int, version.groups())) >= (5, 6):
            raise RuntimeError("Cannot establish time namespace on this kernel") from missing
        if (proc_root / "sys/kernel/osrelease").read_text().strip() != system.release:
            raise RuntimeError("Procfs kernel identity differs from the running kernel") from missing
        namespaces = {entry.name for entry in namespace_directory.iterdir()}
        if not {"mnt", "pid", "user"} <= namespaces or {"time", "time_for_children"} & namespaces:
            raise RuntimeError("Incomplete or inconsistent procfs namespace interfaces") from missing
        for namespace in ("mnt", "pid", "user"):
            if re.fullmatch(rf"{namespace}:\[\d+\]", os.readlink(namespace_directory / namespace)) is None:
                raise RuntimeError("Invalid procfs namespace identity") from missing
        try:
            (proc_root / "self/timens_offsets").lstat()
        except FileNotFoundError:
            return f"linux-global-pre-5.6:{system.release}"
        raise RuntimeError("Time namespace offsets exist without a namespace identity") from missing
    if re.fullmatch(r"time:\[\d+\]", identity) is None:
        raise RuntimeError("Invalid time namespace identity")
    return identity


class Recorder:
    def __init__(self, context):
        self.context = dict(context)
        self.pid = os.getpid()
        self.source = uuid.uuid4().hex
        self.identity = {
            "source": self.source,
            "run_id": context["run_id"],
            "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            "time_namespace": time_namespace_identity(),
            **({"case_binding": context["case_binding"]} if "case_binding" in context else {}),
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

    def write_resolved_config(self, config):
        """Capture the driver's resolved configuration once, before creating workers."""
        configuration, redacted = redact_config(config)
        snapshot = {
            "configuration": configuration,
            "environment": {key: os.environ.get(key) for key in CONFIG_ENV_KEYS},
            "redacted_paths": redacted,
            "source": self.source,
            "case_binding": self.context.get("case_binding"),
        }
        payload = (json.dumps(snapshot, sort_keys=True, allow_nan=False) + "\n").encode()
        filename = "resolved-config.json"
        with (self._directory / filename).open("xb") as stream:
            stream.write(payload)
        self.mark(
            "driver_config", filename=filename, sha256=hashlib.sha256(payload).hexdigest(), redacted_paths=redacted
        )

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


def flush_trace(trace, error=None):
    """A strict write failure is fatal, but must not replace an existing business error."""
    if trace is None:
        return
    if error is None:
        trace.flush()
        return
    try:
        trace.flush()
    except BaseException as recording_error:
        if hasattr(error, "add_note"):
            error.add_note(f"Unified trace flush also failed: {type(recording_error).__name__}")


def start_driver_trace(config):
    global _local
    trainer = config.get("trainer", {})
    if not trainer.get("unified_trace", {}).get("enable", False):
        _local = None
        return None
    binding = case_binding_from_environment()
    start = time.monotonic_ns()
    wall = time.time_ns()  # Metadata only; no durations are computed with this clock.
    run_id = uuid.uuid4().hex
    directory = Path(trainer["default_local_dir"]).resolve() / "unified-trace" / run_id
    directory.mkdir(parents=True, exist_ok=False)
    context = {"run_id": run_id, "directory": str(directory)}
    if binding is not None:
        context["case_binding"] = binding
    trace = attach_trace(context)
    clock = {**trace.identity, "start_mono_ns": start, "start_wall_ns": wall, "origin": "driver"}
    (directory / "host-clock.json").write_text(json.dumps(clock) + "\n", encoding="utf-8")
    return trace
