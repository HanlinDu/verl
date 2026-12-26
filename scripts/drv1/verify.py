# Copyright 2026 Individual Contributor: HanlinDu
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
"""Candidate-bound acceptance tooling adapted from #3 at e374a391831bc064a5aa95d58e98b78287aca22c."""

import argparse
import csv
import ctypes
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import shutil
import signal
import socket
import stat
import subprocess
import sys
import sysconfig
import tarfile
import threading
import time
import urllib.request
import uuid
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import unquote, urlsplit

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

REPOSITORY = "HanlinDu/verl"
SCHEMA = 2
POLICY_PATH = "scripts/drv1/acceptance-policy.json"
PROFILES = {"h20-8": ("H20", 1), "h20-16": ("H20", 2), "5090-8": ("5090", 1), "5090-16": ("5090", 2)}
GPU_MODEL_ALIASES = {
    "h20": ("h20", "nvidia h20"),
    "5090": (
        "5090",
        "nvidia 5090",
        "rtx 5090",
        "geforce rtx 5090",
        "nvidia rtx 5090",
        "nvidia geforce rtx 5090",
    ),
}
CASES = (
    "disabled",
    "fixed-layout",
    "resize",
    "startup-fused",
    "worker-reuse",
    "retained-batch",
    "group-reuse",
    "combined",
    "startup-group-reuse",
    "checkpoint-resume",
    "critic-gae",
    "failure-cleanup",
)
OBSERVATIONS = ("batch_once", "weights_consistent", "state_consistent", "trace_complete", "resources_released")
FEATURE_PATHS = {
    "resize_enabled": "trainer.dynamic_resize.enable",
    "hard_switch": "trainer.dynamic_resize.hard_switch.enable",
    "worker_reuse": "actor_rollout_ref.rollout.agent.reuse_on_resize",
    "retained_batch": "trainer.dynamic_resize.hard_switch.retain_batch_for_overlap",
    "group_reuse": "actor_rollout_ref.rollout.checkpoint_engine.reuse_group",
}
GPU_IMPORTS = ("torch", "ray", "vllm", "numpy", "transformers", "flash_attn", "cupy", "verl")
ENVIRONMENT_KEYS = (
    "PATH",
    "PYTHONPATH",
    "LD_LIBRARY_PATH",
    "LD_PRELOAD",
    "CUDA_HOME",
    "CUDA_PATH",
    "CUDA_VISIBLE_DEVICES",
    "NVIDIA_VISIBLE_DEVICES",
    "VIRTUAL_ENV",
    "OMP_NUM_THREADS",
    "TOKENIZERS_PARALLELISM",
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
    "RAY_ADDRESS",
)
ANALYZER_FILES = (
    "scripts/analyze_unified_trace.py",
    "scripts/unified_trace_sync.py",
    "scripts/unified_trace_requests.py",
)
CPU_SUITES = (
    "tests/experimental/one_step_off_policy",
    "tests/checkpoint_engine/test_group_reuse_on_cpu.py",
    "tests/checkpoint_engine/test_weight_sync_observation_on_cpu.py",
    "tests/workers/test_training_worker_resize_snapshot_on_cpu.py",
    "tests/workers/rollout/test_replica_on_cpu.py",
    "tests/workers/rollout/test_hybrid_replica_reuse_on_cpu.py",
    "tests/utils/test_fsdp_resize_on_cpu.py",
    "tests/utils/test_fsdp_load_scope_on_cpu.py",
    "tests/utils/test_unified_trace_on_cpu.py",
    "tests/utils/test_unified_trace_sync_on_cpu.py",
    "tests/utils/test_unified_trace_requests_on_cpu.py",
    "tests/utils/test_unified_trace_llm_client_on_cpu.py",
    "tests/utils/test_agent_loop_worker_producer_on_cpu.py",
    "tests/special_sanity/test_drv1_gate_on_cpu.py",
)
GOVERNANCE_FILES = {
    "AGENTS.md",
    "DRV1_INTEGRATION.md",
    "DRV1_STABILIZATION.md",
    ".github/CODEOWNERS",
    ".github/PULL_REQUEST_TEMPLATE.md",
    ".github/workflows/drv1.yml",
    ".github/workflows/drv1-acceptance.yml",
    ".github/workflows/v1-integration.yml",
    "tests/special_sanity/test_drv1_gate_on_cpu.py",
    "tests/special_sanity/check_license.py",
    "scripts/drv1/verify.py",
    "scripts/drv1/nccl_probe.py",
    "scripts/drv1/check_contracts.sh",
    "scripts/drv1/requirements-cpu.in",
    "scripts/drv1/requirements-cpu.txt",
    "scripts/drv1/requirements-build.txt",
    "scripts/drv1/requirements-contracts.txt",
    "scripts/drv1/plan.example.json",
    "scripts/drv1/site.example.json",
    "scripts/drv1/observations.example.json",
    POLICY_PATH,
}


def git(*args):
    """Use argument arrays, never shell interpolation."""
    return subprocess.check_output(["git", *args], text=True).strip()


def identity():
    """Include untracked, non-ignored files when deciding whether the checkout is clean."""
    return {
        "sha": git("rev-parse", "HEAD"),
        "tree": git("rev-parse", "HEAD^{tree}"),
        "clean": not bool(git("status", "--porcelain")),
    }


def save(path, value):
    """Write a newly created JSON artifact; never overwrite another run."""
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def decode_object(contents):
    """Decode a JSON object without accepting ambiguous duplicated keys."""

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicated JSON key: {key}")
            result[key] = value
        return result

    result = json.loads(contents, object_pairs_hook=unique)
    if not isinstance(result, dict):
        raise ValueError("Evidence must be a JSON object")
    return result


def load(path):
    """Read one unambiguous JSON artifact."""
    return decode_object(Path(path).read_text())


def digest(path):
    """Hash large logs without loading them into memory."""
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def tool_digest():
    """Bind evidence to these verifier bytes, independently of the tested checkout."""
    return digest(Path(__file__).resolve())


def validate_policy(policy):
    """A versioned, nonempty single-node scope; never a CLI-selected shortcut."""
    if not isinstance(policy, dict) or policy.get("schema") != SCHEMA:
        raise ValueError("Unsupported acceptance policy")
    profiles = policy.get("required_profiles")
    deferred = policy.get("deferred_profiles")
    scope = policy.get("scope", {})
    if (
        not isinstance(profiles, list)
        or not profiles
        or not all(isinstance(name, str) for name in profiles)
        or len(set(profiles)) != len(profiles)
        or any(name not in PROFILES or PROFILES[name][1] != 1 for name in profiles)
        or not isinstance(scope, dict)
        or type(scope.get("nodes")) is not int
        or scope["nodes"] != 1
        or type(scope.get("gpus_per_node")) is not int
        or scope["gpus_per_node"] != 8
        or not isinstance(deferred, list)
        or not all(isinstance(name, str) for name in deferred)
        or len(set(deferred)) != len(deferred)
        or set(deferred) != set(PROFILES) - set(profiles)
    ):
        raise ValueError("This release requires a nonempty, explicit single-node eight-GPU policy")
    return policy


def acceptance_policy():
    return validate_policy(load(Path(__file__).with_name("acceptance-policy.json")))


def policy_digest():
    acceptance_policy()
    return digest(Path(__file__).with_name("acceptance-policy.json"))


def tree_policy_digest(sha):
    """Hash the committed policy blob, not an ignored or working-tree replacement."""
    content = subprocess.check_output(["git", "show", f"{sha}:{POLICY_PATH}"])
    return hashlib.sha256(content).hexdigest()


def environment():
    """Record the interpreter, platform and complete installed package versions."""
    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "implementation": platform.python_implementation(),
        "python": sys.version,
        "requirements_sha256": digest(Path(__file__).with_name("requirements-cpu.txt")),
        "build_requirements_sha256": digest(Path(__file__).with_name("requirements-build.txt")),
        "packages": sorted(f"{item.metadata['Name']}=={item.version}" for item in importlib.metadata.distributions()),
    }


def input_stat_signature(metadata):
    """Exclude access time, which this read-only collector can change."""
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_mode,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
    )


def input_path_signature(path):
    """Bind both the requested link and its actual target during collection."""
    return (
        str(path.resolve(strict=True)),
        input_stat_signature(path.lstat()),
        input_stat_signature(path.stat()),
    )


def hash_input_file(path):
    """Hash complete regular-file bytes; reject replacement or mutation while reading."""
    before = input_path_signature(path)
    if not stat.S_ISREG(before[2][2]):
        raise ValueError(f"Input must be a regular file: {path}")
    checksum = hashlib.sha256()
    size = 0
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    with os.fdopen(descriptor, "rb") as stream:
        if input_stat_signature(os.fstat(stream.fileno())) != before[2]:
            raise ValueError(f"Input changed before opening: {path}")
        while chunk := stream.read(1024 * 1024):
            checksum.update(chunk)
            size += len(chunk)
        if input_stat_signature(os.fstat(stream.fileno())) != before[2]:
            raise ValueError(f"Input changed while hashing: {path}")
    if input_path_signature(path) != before or size != before[2][3]:
        raise ValueError(f"Input changed while hashing: {path}")
    return {"size_bytes": size, "sha256": checksum.hexdigest()}, before


def input_model_inventory(model):
    """Inventory every model file without silently omitting unreadable subtrees."""
    if not model.is_dir():
        raise ValueError(f"Model must be a local directory: {model}")
    directories = {}
    files = []

    def unreadable(error):
        raise error

    for directory, child_directories, filenames in os.walk(model, followlinks=False, onerror=unreadable):
        parent = Path(directory)
        directories[str(parent)] = input_path_signature(parent)
        for name in child_directories:
            if (parent / name).is_symlink():
                raise ValueError(f"Model directory symlinks are not supported: {parent / name}")
        files.extend(parent / name for name in filenames)
    if not files:
        raise ValueError("Model input contains no files")
    return sorted(files), directories


def input_content_digest(value):
    """Use path-independent, ordered content identities rather than site directory names."""
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def collect_inputs(model, train_files, val_files):
    """Collect model and ordered dataset identities without loading or executing the model."""
    paths = [model, *train_files, *val_files]
    if (
        not train_files
        or not val_files
        or any(not isinstance(value, str) or not Path(value).is_absolute() for value in paths)
    ):
        raise ValueError("Model and nonempty train/validation lists require explicit absolute paths")
    model = Path(model)
    if model.resolve(strict=True) == Path(model.anchor):
        raise ValueError("The filesystem root is not a model input directory")
    started_ns = time.time_ns()
    inventory, directories = input_model_inventory(model)
    observed = {}
    model_files = []
    for path in inventory:
        content, signature = hash_input_file(path)
        observed[path] = signature
        model_files.append({"name": path.relative_to(model).as_posix(), **content})
    data = {}
    for role, sources in (("train", train_files), ("validation", val_files)):
        records = []
        for source in sources:
            path = Path(source)
            content, signature = hash_input_file(path)
            if path in observed and observed[path] != signature:
                raise ValueError(f"Input changed between reads: {path}")
            observed[path] = signature
            records.append({"path": str(path), **content})
        data[role] = records
    final_inventory, final_directories = input_model_inventory(model)
    if inventory != final_inventory or directories != final_directories:
        raise ValueError("Model file tree changed during input collection")
    if any(input_path_signature(path) != signature for path, signature in observed.items()):
        raise ValueError("Input changed before collection completed")
    portable_data = {
        role: [{key: record[key] for key in ("size_bytes", "sha256")} for record in records]
        for role, records in data.items()
    }
    return {
        "schema": SCHEMA,
        "kind": "input-manifest",
        "algorithm": "sha256-full-input-tree-v1",
        "verifier_sha256": tool_digest(),
        "started_ns": started_ns,
        "finished_ns": time.time_ns(),
        "model_revision": input_content_digest(model_files),
        "data_revision": input_content_digest(portable_data),
        "model": {"path": str(model), "files": model_files},
        "data": data,
        "scope": "Observed input bytes only; not execution, state verification or GPU acceptance",
    }


def freeze_inputs(args):
    """Write fresh observations, optionally requiring unchanged inputs from a prior collection."""
    output = Path(args.output)
    model = Path(args.model)
    sources = [Path(value) for value in (*args.train_file, *args.val_file)]
    if not output.is_absolute():
        raise ValueError("Input manifest output requires an absolute path")
    if output.exists() or output.is_symlink():
        raise ValueError("Input manifest output already exists")
    if output.resolve().is_relative_to(model.resolve()) or any(
        output.resolve() == source.resolve() for source in sources
    ):
        raise ValueError("Input manifest output must be outside the model and data inputs")
    reference = None
    if args.reference:
        reference = Path(args.reference)
        if not reference.is_absolute() or not reference.is_file() or reference.is_symlink():
            raise ValueError("Input reference must be an absolute regular manifest file")
        reference_checksum = digest(reference)
        expected = load(reference)
        if digest(reference) != reference_checksum:
            raise ValueError("Input reference changed while reading")
    result = collect_inputs(args.model, args.train_file, args.val_file)
    if reference is not None:
        fields = (
            "schema",
            "kind",
            "algorithm",
            "verifier_sha256",
            "model_revision",
            "data_revision",
            "model",
            "data",
        )
        if any(expected.get(field) != result[field] for field in fields):
            raise ValueError("Observed inputs or collector differ from the reference manifest")
        if digest(reference) != reference_checksum:
            raise ValueError("Input reference changed during collection")
        result["reference_sha256"] = reference_checksum
    save(output, result)
    print(
        json.dumps(
            {
                "manifest": str(output),
                "sha256": digest(output),
                "model_revision": result["model_revision"],
                "data_revision": result["data_revision"],
                "reference_checked": reference is not None,
                "scope": result["scope"],
            }
        )
    )
    return 0


def distribution_inventory(search_paths):
    """Preserve shadowed installations and metadata selection without exporting package URLs."""
    installed = []
    selected = {}
    metadata_names = ("METADATA", "PKG-INFO", "RECORD", "WHEEL", "top_level.txt", "entry_points.txt", "direct_url.json")
    for distribution in importlib.metadata.distributions(path=search_paths):
        name, version = distribution.metadata["Name"], distribution.version
        if not isinstance(name, str) or not name.strip() or not isinstance(version, str) or not version.strip():
            raise ValueError("Installed distribution lacks a name or version")
        texts = {filename: distribution.read_text(filename) for filename in metadata_names}
        if not texts["METADATA"] and not texts["PKG-INFO"]:
            texts["legacy-egg-info"] = distribution.read_text("")
            if not texts["legacy-egg-info"]:
                raise ValueError(f"Installed distribution lacks readable metadata: {name}")
        record = {
            "name": canonicalize_name(name),
            "version": version,
            "location": str(Path(distribution.locate_file("")).resolve(strict=True)),
            "metadata_text_sha256": {
                filename: hashlib.sha256(text.encode("utf-8")).hexdigest()
                for filename, text in texts.items()
                if text is not None
            },
            "record_available": texts["RECORD"] is not None,
        }
        installed.append(record)
        selected.setdefault(record["name"], record)
    if not installed:
        raise ValueError("No installed Python distribution metadata was observed")
    return {
        "installed": sorted(installed, key=lambda record: json.dumps(record, sort_keys=True)),
        "selected_metadata": dict(sorted(selected.items())),
    }


def resolve_runtime_imports(search_paths):
    """Resolve top-level specs with the launch interpreter's actual import finders."""
    program = (
        "import importlib.util, json, sys\n"
        "sys.path[:] = json.loads(sys.argv[1])\n"
        "importlib.invalidate_caches()\n"
        "origins = {}\n"
        "for name in json.loads(sys.argv[2]):\n"
        "    spec = importlib.util.find_spec(name)\n"
        "    origins[name] = None if spec is None else spec.origin\n"
        "print(json.dumps(origins))\n"
    )
    result = subprocess.run(
        [sys.executable, "-B", "-c", program, json.dumps(search_paths), json.dumps(GPU_IMPORTS)],
        cwd=search_paths[0],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if result.returncode:
        raise ValueError(f"GPU import-origin probe failed with exit code {result.returncode}")
    resolved = json.loads(result.stdout)
    if not isinstance(resolved, dict) or set(resolved) != set(GPU_IMPORTS):
        raise ValueError("GPU import-origin probe returned an incomplete module inventory")
    origins = {}
    signatures = {}
    for name in GPU_IMPORTS:
        if not isinstance(resolved[name], str) or not Path(resolved[name]).is_absolute():
            raise ValueError(f"Required GPU runtime import has no regular-file origin: {name}")
        origin = Path(resolved[name])
        content, signature = hash_input_file(origin)
        origins[name] = {"path": str(origin), **content}
        signatures[origin] = signature
    return origins, signatures


def driver_environment():
    """Query the actual driver; a supplied image name or environment variable is not an observation."""
    argv = ["nvidia-smi", "--query-gpu=uuid,name,driver_version", "--format=csv,noheader,nounits"]
    result = subprocess.run(argv, capture_output=True, text=True, timeout=10, check=False)
    if result.returncode:
        raise ValueError(f"Driver query failed with exit code {result.returncode}: {result.stderr.strip()}")
    devices = {}
    for row in csv.reader(result.stdout.splitlines(), strict=True):
        if len(row) != 3:
            raise ValueError("Malformed driver identity row")
        identifier, name, version = [value.strip() for value in row]
        key = physical_gpu_uuid(identifier)
        if (
            key in devices
            or not name
            or not version
            or any(not part.isascii() or not part.isdecimal() for part in version.split("."))
        ):
            raise ValueError("Duplicate device or unavailable driver version")
        devices[key] = {"uuid": identifier, "name": name, "driver_version": version}
    if not devices:
        raise ValueError("Driver query returned no physical GPUs")
    return {
        "devices": [devices[key] for key in sorted(devices)],
        "query": {"argv": argv, "exit_code": result.returncode, "stdout": result.stdout, "stderr": result.stderr},
    }


def runtime_platform():
    """Record the interpreter ABI and platform rather than trusting a container label."""
    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "kernel_release": platform.release(),
        "kernel_version": platform.version(),
        "libc": list(platform.libc_ver()),
        "implementation": platform.python_implementation(),
        "python": sys.version,
        "soabi": sysconfig.get_config_var("SOABI"),
        "prefix": sys.prefix,
        "base_prefix": sys.base_prefix,
    }


def collect_site_environment():
    """Observe package metadata and import origins; this is not a hermetic image or install lock."""
    if platform.system() != "Linux":
        raise ValueError("GPU environment collection requires the actual Linux execution host")
    root = Path(git("rev-parse", "--show-toplevel")).resolve(strict=True)
    search_paths = [str(root), *(str(Path(value or os.getcwd()).resolve()) for value in sys.path[1:])]
    launcher_python = shutil.which("python3")
    executable = Path(sys.executable)
    if launcher_python is None or Path(launcher_python).parent.resolve() != executable.parent.resolve():
        raise ValueError("The launcher's PATH python3 is not in the collector's Python environment")
    started_ns = time.time_ns()
    driver = driver_environment()
    before_platform = runtime_platform()
    captured_environment = {key: os.environ.get(key) for key in ENVIRONMENT_KEYS}
    packages = distribution_inventory(search_paths)
    origins, signatures = resolve_runtime_imports(search_paths)
    interpreter, interpreter_signature = hash_input_file(executable)
    signatures[executable] = interpreter_signature
    launcher_content, launcher_signature = hash_input_file(Path(launcher_python))
    signatures[Path(launcher_python)] = launcher_signature
    if launcher_content != interpreter:
        raise ValueError("The launcher and collector Python binaries differ")
    configuration = Path(sys.prefix) / "pyvenv.cfg"
    venv_config = None
    if configuration.exists():
        content, signature = hash_input_file(configuration)
        signatures[configuration] = signature
        venv_config = {"path": str(configuration), **content}
    if Path(origins["verl"]["path"]).resolve() != (root / "verl" / "__init__.py").resolve(strict=True):
        raise ValueError("The selected verl import is not the current checkout")
    if distribution_inventory(search_paths) != packages or runtime_platform() != before_platform:
        raise ValueError("Python environment changed during collection")
    if {key: os.environ.get(key) for key in ENVIRONMENT_KEYS} != captured_environment:
        raise ValueError("Launch environment changed during collection")
    after_driver = driver_environment()
    if after_driver["devices"] != driver["devices"]:
        raise ValueError("Driver or GPU placement changed during environment collection")
    if resolve_runtime_imports(search_paths)[0] != origins:
        raise ValueError("Runtime import resolution changed during collection")
    if (shutil.which("python3") != launcher_python) or configuration.exists() != (venv_config is not None):
        raise ValueError("Python launcher or virtual environment configuration changed during collection")
    if any(input_path_signature(path) != signature for path, signature in signatures.items()):
        raise ValueError("Interpreter or import origin changed during collection")
    snapshot = {
        "coverage": "distribution-metadata-and-top-level-origins",
        "platform": before_platform,
        "interpreter": {"path": str(executable), **interpreter},
        "launcher_python3": {"path": launcher_python, **launcher_content},
        "venv_configuration": venv_config,
        "search_policy": "candidate-root-first-for-python-module-launch",
        "search_paths": search_paths,
        "packages": packages,
        "import_origins": origins,
        "environment": captured_environment,
        "driver_devices": driver["devices"],
    }
    return {
        "schema": SCHEMA,
        "kind": "environment-observation",
        "verifier_sha256": tool_digest(),
        "started_ns": started_ns,
        "finished_ns": time.time_ns(),
        "environment_id": "sha256:" + input_content_digest(snapshot),
        "snapshot": snapshot,
        "driver_queries": [driver["query"], after_driver["query"]],
        "scope": (
            "Observed metadata, interpreter and import origins; not full package bytes, an install lock or acceptance"
        ),
    }


def freeze_environment(args):
    """Save new observed environment evidence, optionally comparing a prior unchanged observation."""
    output = Path(args.output)
    if not output.is_absolute() or output.exists() or output.is_symlink():
        raise ValueError("Environment output must be a fresh absolute path")
    protected = [Path(git("rev-parse", "--show-toplevel")), Path(sys.prefix), Path(sys.base_prefix)]
    if any(output.resolve().is_relative_to(path.resolve()) for path in protected):
        raise ValueError("Environment output must be outside the checkout and Python installations")
    expected = None
    if args.reference:
        reference = Path(args.reference)
        if not reference.is_absolute() or not reference.is_file() or reference.is_symlink():
            raise ValueError("Environment reference must be an absolute regular manifest file")
        reference_checksum = digest(reference)
        expected = load(reference)
        if digest(reference) != reference_checksum:
            raise ValueError("Environment reference changed while reading")
    result = collect_site_environment()
    if expected is not None:
        fields = ("schema", "kind", "verifier_sha256", "environment_id", "snapshot")
        if any(expected.get(field) != result[field] for field in fields):
            raise ValueError("Observed runtime environment or collector differs from the reference")
        if digest(reference) != reference_checksum:
            raise ValueError("Environment reference changed during collection")
        result["reference_sha256"] = reference_checksum
    save(output, result)
    print(
        json.dumps(
            {
                "manifest": str(output),
                "sha256": digest(output),
                "environment_id": result["environment_id"],
                "reference_checked": expected is not None,
                "scope": result["scope"],
            }
        )
    )
    return 0


def locked_versions(filename="requirements-cpu.txt"):
    """Read exact CPU runtime or build pins, including direct wheel versions."""
    result = {}
    marker_environment = {
        "sys_platform": "linux",
        "platform_system": "Linux",
        "platform_machine": "x86_64",
        "python_version": "3.12",
        "python_full_version": "3.12.16",
        "implementation_name": "cpython",
        "platform_python_implementation": "CPython",
    }
    for line in Path(__file__).with_name(filename).read_text().splitlines():
        if not line or line[0].isspace() or line.startswith("#"):
            continue
        requirement = Requirement(line.rstrip("\\").strip())
        if requirement.marker and not requirement.marker.evaluate(marker_environment):
            continue
        if requirement.url:
            filename = Path(unquote(urlsplit(requirement.url).path)).name
            version = str(parse_wheel_filename(filename)[1])
        else:
            pins = list(requirement.specifier)
            if len(pins) != 1 or pins[0].operator != "==" or "*" in pins[0].version:
                raise ValueError("CPU lock must contain exact package pins")
            version = str(Version(pins[0].version))
        name = canonicalize_name(requirement.name)
        if name in result and result[name] != version:
            raise ValueError("Conflicting package pins in CPU lock")
        result[name] = version
    if not result:
        raise ValueError("CPU lock is empty")
    return result


def api(path, payload=None, token=None):
    """Use fixed GitHub endpoints; never forward credentials to artifact URLs."""
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "drv1-verifier"}
    if token:
        headers["Authorization"] = "Bearer " + token
    request = urllib.request.Request(
        "https://api.github.com/" + path,
        headers=headers,
        data=json.dumps(payload).encode() if payload is not None else None,
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def credential():
    """Read credentials only for an explicitly requested publication."""
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if token:
        return token
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_TRACE")}
    env.pop("GIT_CURL_VERBOSE", None)
    env["GIT_TERMINAL_PROMPT"] = "0"
    result = subprocess.run(
        ["git", "-c", "credential.interactive=false", "credential", "fill"],
        input="protocol=https\nhost=github.com\n\n",
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=False,
    )
    fields = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
    if result.returncode or not fields.get("password"):
        raise ValueError("GitHub authentication unavailable; configure Git credentials locally")
    return fields["password"]


def output_dir(value):
    """Require fresh evidence directories outside the checkout."""
    path = Path(value).resolve()
    root = Path(git("rev-parse", "--show-toplevel")).resolve()
    if path == root or root in path.parents:
        raise ValueError("Evidence must be outside the checkout")
    path.mkdir(parents=True, exist_ok=False)
    return path


def governance_only(paths):
    """Do not exempt arbitrary scripts or runtime files from GPU acceptance."""
    return bool(paths) and all(
        name in GOVERNANCE_FILES or (name.startswith("docs/") and name.endswith((".md", ".rst"))) for name in paths
    )


def prepare(args):
    """Fetch the exact current GitHub merge candidate without touching v1."""
    pr = api(f"repos/{REPOSITORY}/pulls/{args.pr}")
    if pr["base"]["repo"]["full_name"] != REPOSITORY or pr["base"]["ref"] != "v1" or pr["state"] != "open":
        raise ValueError("An open PR targeting HanlinDu/verl:v1 is required")
    if git("remote", "get-url", "origin") not in (
        "https://github.com/HanlinDu/verl.git",
        "git@github.com:HanlinDu/verl.git",
    ):
        raise ValueError("origin must be HanlinDu/verl")
    out = output_dir(args.output)
    git("fetch", "--no-tags", "origin", f"refs/pull/{args.pr}/merge")
    sha = git("rev-parse", "FETCH_HEAD")
    parents = git("rev-list", "--parents", "-n", "1", sha).split()[1:]
    latest = git("ls-remote", "origin", "refs/heads/v1").split()[0]
    if parents != [latest, pr["head"]["sha"]] or latest != pr["base"]["sha"]:
        raise ValueError("Merge candidate is stale or conflicted; prepare again after updating the PR")
    if tree_policy_digest(sha) != policy_digest():
        raise ValueError("The candidate must contain the same reviewed support policy as the trusted tool")
    candidate = {
        "schema": SCHEMA,
        "repository": REPOSITORY,
        "pr": args.pr,
        "base_sha": latest,
        "head_sha": pr["head"]["sha"],
        "merge_sha": sha,
        "tree": git("rev-parse", sha + "^{tree}"),
        "policy_sha256": policy_digest(),
    }
    save(out / "candidate.json", candidate)
    git("worktree", "add", "--detach", str(out / "checkout"), sha)
    print(json.dumps({"candidate": str(out / "candidate.json"), "checkout": str(out / "checkout"), **candidate}))


def run_command(argv, log, timeout, extra_env=None):
    """Run one command without publication credentials and retain failures/timeouts."""
    if not isinstance(argv, list) or not argv or not all(isinstance(value, str) for value in argv):
        raise ValueError("Commands must be nonempty JSON arrays of strings")
    if timeout <= 0:
        raise ValueError("Timeout must be positive")
    if extra_env and any(not key.startswith("DRV1_") for key in extra_env):
        raise ValueError("Only DRV1_ case bindings may be added to the child environment")
    started = time.time()
    excluded = {
        "GH_TOKEN",
        "GITHUB_TOKEN",
        "GIT_ASKPASS",
        "SSH_ASKPASS",
        "SSH_AUTH_SOCK",
        "GIT_CURL_VERBOSE",
        "PYTEST_ADDOPTS",
        "ACTIONS_RUNTIME_TOKEN",
        "ACTIONS_ID_TOKEN_REQUEST_TOKEN",
        "GITHUB_ENV",
        "GITHUB_OUTPUT",
        "GITHUB_PATH",
        "GITHUB_STATE",
        "GITHUB_STEP_SUMMARY",
    }
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in excluded and not key.startswith(("VSCODE_GIT_", "GIT_TRACE", "GIT_CONFIG_"))
    }
    env["GIT_TERMINAL_PROMPT"] = "0"
    root = git("rev-parse", "--show-toplevel")
    env["PYTHONPATH"] = root
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.update(extra_env or {})
    with Path(log).open("x") as stream:
        try:
            process = subprocess.Popen(
                argv, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True, env=env, cwd=root
            )
        except OSError as error:
            stream.write(f"{type(error).__name__}: {error}\n")
            code = 127
        else:

            def stop_child():
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait(timeout=10)

            try:
                code = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired as error:
                try:
                    stop_child()
                except BaseException as cleanup_error:
                    error.add_note(f"Child shutdown failed: {cleanup_error!r}")
                    raise error from None
                code = 124
            except BaseException as error:
                try:
                    stop_child()
                except BaseException as cleanup_error:
                    error.add_note(f"Child shutdown failed: {cleanup_error!r}")
                raise
    return {
        "argv": argv,
        "exit_code": code,
        "seconds": round(time.time() - started, 3),
        "log": Path(log).name,
        "sha256": digest(log),
    }


def gpu_model_matches(value, model):
    """Match explicit profile model aliases, never substrings of a different GPU SKU."""
    if not isinstance(value, str) or not isinstance(model, str):
        return False
    return " ".join(value.casefold().split()) in GPU_MODEL_ALIASES.get(model.strip().casefold(), ())


def physical_gpu_uuid(value):
    """Accept whole-device NVIDIA UUIDs, not logical ordinals or MIG slices."""
    if not isinstance(value, str) or not value.startswith("GPU-"):
        raise ValueError("A physical GPU UUID is required")
    if str(uuid.UUID(value[4:])) != value[4:].lower():
        raise ValueError("Malformed physical GPU UUID")
    return value.lower()


def cuda_physical_gpu_uuid(value):
    """Normalize a CUDA UUID only after matching a live whole-device NVIDIA query."""
    if not isinstance(value, str) or not value:
        raise ValueError("A CUDA device UUID is required")
    normalized = physical_gpu_uuid(value if value.startswith("GPU-") else "GPU-" + value)
    query = subprocess.run(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    observed = [physical_gpu_uuid(row.strip()) for row in query.stdout.splitlines()]
    if not observed or len(set(observed)) != len(observed):
        raise ValueError("Physical GPU UUID query is empty or duplicated")
    if normalized not in observed:
        raise ValueError("CUDA UUID does not match an observed physical GPU")
    return "GPU-" + normalized[4:]


def parse_gpu_resources(gpu_text, process_text):
    """Parse complete device and compute-process queries without defaulting unavailable data to zero."""
    devices = {}
    for row in csv.reader(gpu_text.splitlines(), strict=True):
        if len(row) != 3:
            raise ValueError("Malformed GPU resource row")
        identifier, name, memory = [value.strip() for value in row]
        key = physical_gpu_uuid(identifier)
        if key in devices or not name or not memory.isascii() or not memory.isdecimal():
            raise ValueError("Duplicate GPU or unavailable device memory")
        devices[key] = {"uuid": identifier, "name": name, "memory_mib": int(memory), "compute_pids": []}
    if not devices:
        raise ValueError("GPU resource query returned no devices")
    seen = set()
    for row in csv.reader(process_text.splitlines(), strict=True):
        if len(row) != 2:
            raise ValueError("Malformed GPU compute-process row")
        identifier, pid_text = [value.strip() for value in row]
        key = physical_gpu_uuid(identifier)
        if key not in devices or not pid_text.isascii() or not pid_text.isdecimal() or int(pid_text) <= 0:
            raise ValueError("Unknown GPU or invalid compute-process PID")
        pair = (key, int(pid_text))
        if pair in seen:
            raise ValueError("Duplicate GPU compute-process observation")
        seen.add(pair)
        devices[key]["compute_pids"].append(pair[1])
    for device in devices.values():
        device["compute_pids"].sort()
    return [devices[key] for key in sorted(devices)]


def append_resource_sample(log, record):
    """Durably retain raw observations, including failed queries."""
    with Path(log).open("a") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def sample_gpu_resources(log, phase, query_timeout=10):
    """Observe the whole visible server; leave missing samples missing."""
    record = {"phase": phase, "time_ns": time.time_ns(), "host": socket.gethostname(), "queries": []}
    queries = (
        ["nvidia-smi", "--query-gpu=uuid,name,memory.used", "--format=csv,noheader,nounits"],
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
    )
    try:
        for argv in queries:
            try:
                result = subprocess.run(argv, capture_output=True, text=True, timeout=query_timeout, check=False)
            except subprocess.TimeoutExpired as error:
                record["queries"].append(
                    {
                        "argv": argv,
                        "timed_out": True,
                        "stdout": error.stdout.decode(errors="replace")
                        if isinstance(error.stdout, bytes)
                        else error.stdout,
                        "stderr": error.stderr.decode(errors="replace")
                        if isinstance(error.stderr, bytes)
                        else error.stderr,
                    }
                )
                raise
            except OSError as error:
                record["queries"].append({"argv": argv, "spawn_error": f"{type(error).__name__}: {error}"})
                raise
            record["queries"].append(
                {"argv": argv, "exit_code": result.returncode, "stdout": result.stdout, "stderr": result.stderr}
            )
            if result.returncode:
                raise ValueError(f"GPU query failed with exit code {result.returncode}")
        record["gpus"] = parse_gpu_resources(*(query["stdout"] for query in record["queries"]))
    except (ValueError, OSError, csv.Error, subprocess.SubprocessError) as error:
        record["error"] = f"{type(error).__name__}: {error}"
        append_resource_sample(log, record)
        raise
    append_resource_sample(log, record)
    return record


def proc_children(pid, proc_root=Path("/proc")):
    """Read only kernel child lists, never command arguments or credential-bearing environments."""
    task_root = proc_root / str(pid) / "task"
    children = set()
    for task in list(task_root.iterdir()):
        try:
            content = (task / "children").read_text()
        except FileNotFoundError:
            if not task.exists():
                continue
            raise
        for value in content.split():
            if not value.isascii() or not value.isdecimal() or int(value) <= 0:
                raise ValueError("Malformed kernel child list")
            children.add(int(value))
    return children


def proc_identity(pid, proc_root=Path("/proc")):
    """Include start ticks to distinguish PID reuse; comm may contain spaces and parentheses."""
    text = (proc_root / str(pid) / "stat").read_text()
    prefix, separator, tail = text.rpartition(") ")
    fields = tail.split()
    if not separator or not prefix.startswith(f"{pid} (") or len(fields) < 20 or len(fields[0]) != 1:
        raise ValueError("Malformed process stat")
    values = [int(fields[index]) for index in (1, 2, 3, 19)]
    if any(value < 0 for value in values):
        raise ValueError("Malformed process identity")
    return {
        "pid": pid,
        "ppid": values[0],
        "pgrp": values[1],
        "session": values[2],
        "start_ticks": values[3],
        "state": fields[0],
    }


def owned_processes(proc_root=Path("/proc")):
    """Enumerate this dedicated supervisor's descendants, including adopted detached workers."""
    pending = list(proc_children(os.getpid(), proc_root))
    observed = {}
    while pending:
        pid = pending.pop()
        if pid in observed:
            continue
        try:
            before = proc_identity(pid, proc_root)
            children = proc_children(pid, proc_root)
            after = proc_identity(pid, proc_root)
        except FileNotFoundError:
            if not (proc_root / str(pid)).exists():
                continue
            raise
        if before["start_ticks"] != after["start_ticks"]:
            raise ValueError("Process identity changed during resource observation")
        observed[pid] = after
        pending.extend(children)
    return [observed[pid] for pid in sorted(observed)]


def child_reaper_state(enabled=None):
    """Use Linux's orphan adoption boundary inside a dedicated, single-threaded CLI process."""
    if platform.system() != "Linux" or threading.active_count() != 1:
        raise ValueError("Resource supervision requires a dedicated single-threaded Linux process")
    if signal.getsignal(signal.SIGCHLD) != signal.SIG_DFL:
        raise ValueError("Resource supervision requires default SIGCHLD handling to retain actual exit codes")
    library = ctypes.CDLL(None, use_errno=True)
    operation = 37 if enabled is None else 36
    current = ctypes.c_int()
    value = ctypes.byref(current) if enabled is None else ctypes.c_ulong(int(enabled))
    if library.prctl(ctypes.c_int(operation), value, ctypes.c_ulong(0), ctypes.c_ulong(0), ctypes.c_ulong(0)) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return current.value if enabled is None else None


def reap_owned_children():
    """A kernel ECHILD result, not an empty sampled PID list, proves the descendant boundary is empty."""
    reaped = []
    while True:
        try:
            pid, status = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return True, reaped
        if pid == 0:
            return False, reaped
        reaped.append({"pid": pid, "exit_code": os.waitstatus_to_exitcode(status)})


def resource_baseline_errors(sample, probe, profile):
    """Require the exact single-node probe placement before launching a workload."""
    model, nodes = PROFILES[profile]
    if nodes != 1:
        return ["This resource supervisor supports one node only"]
    expected = {physical_gpu_uuid(rank["uuid"]): rank["host"] for rank in probe["ranks"]}
    devices = sample["gpus"]
    errors = []
    if len(devices) != 8 or {physical_gpu_uuid(device["uuid"]) for device in devices} != set(expected):
        errors.append("Observed physical GPUs differ from the eight-device NCCL probe")
    if set(expected.values()) != {sample["host"]}:
        errors.append("Observed host differs from the NCCL probe")
    if any(not gpu_model_matches(device["name"], model) for device in devices):
        errors.append("Observed GPU model differs from the profile")
    if any(device["compute_pids"] for device in devices):
        errors.append("The resource baseline is not idle; no workload was launched")
    return errors


def resource_release_errors(baseline, final, children_empty):
    """Require complete physical placement and memory observations plus the kernel child barrier."""
    errors = []
    if not children_empty:
        errors.append("Owned job descendants remain or could not be excluded")
    before = {physical_gpu_uuid(device["uuid"]): device for device in baseline["gpus"]}
    after = {physical_gpu_uuid(device["uuid"]): device for device in final["gpus"]}
    if final["host"] != baseline["host"] or set(before) != set(after):
        return errors + ["Physical GPU placement changed during the job"]
    for key, device in after.items():
        if device["name"] != before[key]["name"] or device["memory_mib"] > before[key]["memory_mib"]:
            errors.append("GPU memory did not return to its observed baseline")
        if device["compute_pids"]:
            errors.append("GPU compute processes remain; ownership is not inferred from device usage")
    return errors


def supervise_resources(argv, out, probe, profile, bindings, timeout, settle_timeout):
    """Run one child job and preserve raw release observations without approving its correctness."""
    if (
        not argv
        or not math.isfinite(timeout)
        or timeout <= 0
        or not math.isfinite(settle_timeout)
        or settle_timeout < 0
    ):
        raise ValueError("A command, finite positive timeout and nonnegative settle timeout are required")
    sample_log = out / "resource-samples.jsonl"
    with sample_log.open("x"):
        pass
    baseline = final = command = None
    descendants = None
    children_empty = False
    enabled = False
    errors = []
    reaped = []
    interrupted = None
    try:
        append_resource_sample(
            sample_log,
            {
                "phase": "supervisor-start",
                "time_ns": time.time_ns(),
                "candidate": json.loads(bindings["DRV1_CANDIDATE_JSON"]),
                "run_id": bindings["DRV1_RUN_ID"],
                "case": bindings["DRV1_CASE"],
                "profile": bindings["DRV1_PROFILE"],
                "controller_pid": os.getpid(),
                "process_scope": "linux-subreaper",
            },
        )
        if child_reaper_state() != 0 or proc_children(os.getpid()):
            raise ValueError("Supervisor must start with no child processes and no existing subreaper ownership")
        baseline = sample_gpu_resources(sample_log, "baseline")
        baseline_errors = resource_baseline_errors(baseline, probe, profile)
        if baseline_errors:
            raise ValueError("; ".join(baseline_errors))
        if proc_children(os.getpid()):
            raise ValueError("Preflight left child processes; workload ownership is ambiguous")
        child_reaper_state(True)
        enabled = True
        if child_reaper_state() != 1:
            raise ValueError("Linux did not enable child subreaper ownership")
        try:
            command = run_command(argv, out / "job.log", timeout, bindings)
            save(out / "job.json", command)
            append_resource_sample(sample_log, {"phase": "job-exit", "time_ns": time.time_ns(), "command": command})
        except BaseException as error:
            interrupted = error
            errors.append(f"Job supervision failed: {type(error).__name__}: {error}")
        deadline = time.monotonic() + settle_timeout
        while True:
            final = sample_gpu_resources(sample_log, "after-exit")
            children_empty, exits = reap_owned_children()
            reaped.extend(exits)
            descendants = owned_processes()
            append_resource_sample(
                sample_log,
                {
                    "phase": "process-boundary",
                    "time_ns": time.time_ns(),
                    "children_empty": children_empty,
                    "descendants": descendants,
                    "adopted_process_exits": exits,
                },
            )
            release_errors = resource_release_errors(baseline, final, children_empty and not descendants)
            if not release_errors or time.monotonic() >= deadline:
                errors.extend(release_errors)
                break
            time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))
    except (ValueError, OSError, csv.Error, subprocess.SubprocessError) as error:
        errors.append(f"{type(error).__name__}: {error}")
    finally:
        if enabled:
            try:
                child_reaper_state(False)
                if child_reaper_state() != 0:
                    raise ValueError("Linux did not restore child subreaper state")
            except (ValueError, OSError) as error:
                errors.append(f"Could not restore subreaper state: {type(error).__name__}: {error}")
    raw_pids = {process["pid"] for process in descendants or []}
    samples = []
    if baseline is not None and final is not None:
        before = {physical_gpu_uuid(device["uuid"]): device for device in baseline["gpus"]}
        observed_ids = {physical_gpu_uuid(rank["uuid"]): rank["uuid"] for rank in probe["ranks"]}
        for device in final["gpus"]:
            key = physical_gpu_uuid(device["uuid"])
            if key not in before or key not in observed_ids:
                continue
            samples.append(
                {
                    "uuid": observed_ids[key],
                    "observed_uuid": device["uuid"],
                    "host": final["host"],
                    "baseline_mib": before[key]["memory_mib"],
                    "final_mib": device["memory_mib"],
                    "job_pids_remaining": sorted(raw_pids & set(device["compute_pids"])),
                    "observed_gpu_pids_remaining": device["compute_pids"],
                }
            )
    record = {
        "candidate": json.loads(bindings["DRV1_CANDIDATE_JSON"]),
        "run_id": bindings["DRV1_RUN_ID"],
        "case": bindings["DRV1_CASE"],
        "profile": bindings["DRV1_PROFILE"],
        "status": "failed" if errors or command is None else "released",
        "process_scope": "linux-subreaper",
        "descendant_barrier": "no-children" if children_empty and descendants == [] else "not-established",
        "job_processes_remaining": descendants if descendants or children_empty else None,
        "job_exit_code": command["exit_code"] if command is not None else None,
        "job_log": command["log"] if command is not None else None,
        "job_log_sha256": command["sha256"] if command is not None else None,
        "adopted_process_exits": reaped,
        "gpus": samples,
        "sampling_log": sample_log.name,
        "sampling_sha256": digest(sample_log),
        "errors": errors,
    }
    try:
        save(out / "resources.json", record)
    except BaseException as evidence_error:
        if interrupted is not None:
            interrupted.add_note(f"Resource evidence write failed: {evidence_error!r}")
            raise interrupted from None
        raise
    if interrupted is not None:
        raise interrupted
    return record


def observe_resources(args):
    """Collect candidate-bound resource evidence, never a full case or human verdict."""
    candidate, before = load(args.candidate), identity()
    check_candidate(candidate, before)
    probe = load(args.probe)
    errors = probe_errors(probe, candidate, args.profile)
    if errors:
        raise ValueError("; ".join(errors))
    if PROFILES[args.profile][1] != 1 or uuid.UUID(args.run_id).hex != args.run_id:
        raise ValueError("Resource supervision requires one node and a canonical run UUID")
    bindings = {
        "DRV1_CASE": args.case,
        "DRV1_RUN_ID": args.run_id,
        "DRV1_CANDIDATE_SHA": before["sha"],
        "DRV1_CANDIDATE_TREE": before["tree"],
        "DRV1_POLICY_SHA256": policy_digest(),
        "DRV1_CANDIDATE_JSON": json.dumps(candidate, sort_keys=True),
        "DRV1_PROFILE": args.profile,
    }
    out = output_dir(args.output)
    argv = args.job_argv[1:] if args.job_argv[:1] == ["--"] else args.job_argv
    record = supervise_resources(argv, out, probe, args.profile, bindings, args.timeout, args.settle_timeout)
    if identity() != before:
        raise ValueError("Candidate changed during resource supervision")
    print(
        json.dumps(
            {
                "resources": str(out / "resources.json"),
                "status": record["status"],
                "job_exit_code": record["job_exit_code"],
                "scope": "Resource observation only; native state, trace, input and independent review still required",
            }
        )
    )
    return record["job_exit_code"] if record["status"] == "released" else 125


def expected_test_files():
    """Every selected suite/file is mandatory; no existence-based silent skips."""
    result = set()
    for name in CPU_SUITES:
        path = Path(name)
        if path.is_dir():
            result.update(str(item) for item in path.rglob("test*.py"))
        elif path.is_file():
            result.add(name)
        else:
            raise ValueError(f"Required CPU suite missing: {name}")
    return result


def cpu(args):
    """Collect and run the full CPU selection in a clean candidate checkout."""
    before = identity()
    if not before["clean"]:
        raise ValueError("CPU acceptance requires a clean checkout; use check_contracts.sh for dirty-tree diagnosis")
    expected_test_files()
    out = output_dir(args.output)
    collection = run_command(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", *CPU_SUITES],
        out / "collection.log",
        900,
    )
    checks = [collection]
    if collection["exit_code"] == 0:
        checks.append(
            run_command(
                [sys.executable, "-m", "pytest", "-q", "-rs", *CPU_SUITES, "--junitxml=" + str(out / "junit.xml")],
                out / "pytest.log",
                900,
            )
        )
    report = {
        "schema": SCHEMA,
        "kind": "cpu",
        **before,
        "status": "passed" if len(checks) == 2 and all(check["exit_code"] == 0 for check in checks) else "failed",
        "checks": checks,
        "test_suites": list(CPU_SUITES),
        "environment": environment(),
        "verifier_sha256": tool_digest(),
        "policy_sha256": policy_digest(),
    }
    if identity() != before:
        report["status"] = "failed"
    if (out / "junit.xml").is_file():
        report["junit_sha256"] = digest(out / "junit.xml")
    report["errors"] = report_errors(report, {"tree": before["tree"], "merge_sha": before["sha"]}, "cpu", out)
    if report["errors"]:
        report["status"] = "failed"
    save(out / "report.json", report)
    print(json.dumps(report))
    return 0 if report["status"] == "passed" else 1


def check_candidate(candidate, current):
    """Reject stale schemas, dirty trees, substituted parents and repository identity."""
    fields = ("base_sha", "head_sha", "merge_sha", "tree")
    if candidate.get("schema") != SCHEMA or candidate.get("repository") != REPOSITORY:
        raise ValueError("Unsupported candidate manifest")
    if candidate.get("policy_sha256") != policy_digest():
        raise ValueError("Candidate belongs to another support policy")
    if type(candidate.get("pr")) is not int or candidate["pr"] <= 0:
        raise ValueError("Candidate requires a positive PR number")
    if any(
        not isinstance(candidate.get(key), str)
        or len(candidate[key]) != 40
        or any(character not in "0123456789abcdef" for character in candidate[key])
        for key in fields
    ):
        raise ValueError("Candidate requires complete hexadecimal commit/tree identities")
    if (
        current.get("clean") is not True
        or current["sha"] != candidate["merge_sha"]
        or current["tree"] != candidate["tree"]
    ):
        raise ValueError("A clean checkout of the exact recorded merge candidate is required")
    if git("rev-list", "--parents", "-n", "1", current["sha"]).split()[1:] != [
        candidate["base_sha"],
        candidate["head_sha"],
    ]:
        raise ValueError("Candidate parent commits do not match its manifest")
    if tree_policy_digest(current["sha"]) != policy_digest():
        raise ValueError("The committed candidate policy differs from the reviewed support policy")


def artifact_valid(directory, name, expected):
    """Accept only hashed, regular, direct children of the specified artifact directory."""
    if not isinstance(name, str) or not name or Path(name).name != name or name in (".", ".."):
        return False
    path = Path(directory) / name
    return path.is_file() and not path.is_symlink() and digest(path) == expected


def junit_identity(node):
    """Match pytest collection node IDs to xunit2 testcase identity."""
    filename, separator, qualified = node.partition("::")
    if not separator or not filename.endswith(".py"):
        raise ValueError(f"Invalid collected test ID: {node}")
    stem, parameter_start, parameters = qualified.partition("[")
    parts = stem.split("::")
    return ".".join([filename[:-3].replace("/", "."), *parts[:-1]]), parts[-1] + parameter_start + parameters


def cpu_test_errors(report, directory):
    """Cross-check full collection against actual testcase entries, not just XML totals."""
    errors = []
    if report.get("test_suites") != list(CPU_SUITES):
        errors.append("CPU suite selection differs from verifier")
    runtime = report.get("environment")
    if not isinstance(runtime, dict):
        return errors + ["CPU environment manifest is missing"]
    if runtime.get("system") != "Linux" or runtime.get("machine") != "x86_64":
        errors.append("Full CPU acceptance requires Linux")
    if runtime.get("implementation") != "CPython" or not str(runtime.get("python", "")).startswith("3.12."):
        errors.append("CPU acceptance requires CPython 3.12")
    if runtime.get("requirements_sha256") != digest(Path(__file__).with_name("requirements-cpu.txt")):
        errors.append("CPU environment uses another requirements lock")
    if runtime.get("build_requirements_sha256") != digest(Path(__file__).with_name("requirements-build.txt")):
        errors.append("CPU environment uses another build requirements lock")
    recorded_packages = runtime.get("packages", [])
    installed = {}
    if not isinstance(recorded_packages, list):
        errors.append("CPU installed package manifest is missing")
    else:
        for item in recorded_packages:
            if not isinstance(item, str) or item.count("==") != 1:
                errors.append("CPU package manifest has invalid entries")
                continue
            name, version = item.split("==")
            name = canonicalize_name(name)
            if name in installed:
                errors.append("CPU package manifest contains duplicate distributions")
            installed[name] = str(Version(version))
        versions = locked_versions()
        for name, version in locked_versions("requirements-build.txt").items():
            if versions.get(name) != version:
                errors.append("CPU runtime/build locks disagree: " + name)
        unlocked = set(installed) - set(versions) - {"verl"}
        if unlocked:
            errors.append("unlocked CPU packages: " + ", ".join(sorted(unlocked)))
        for name, version in versions.items():
            if installed.get(name) != version:
                errors.append("CPU package does not match lock: " + name)
    if not artifact_valid(directory, "junit.xml", report.get("junit_sha256")):
        return errors + ["missing or modified JUnit report"]
    root = ET.parse(directory / "junit.xml").getroot()
    cases = list(root.iter("testcase"))
    suites = list(root.iter("testsuite"))
    if not cases:
        errors.append("no CPU testcases executed")
    if sum(int(suite.get("tests", "0")) for suite in suites) != len(cases):
        errors.append("JUnit summary does not match testcase entries")
    if any(int(suite.get("errors", "0")) or int(suite.get("failures", "0")) for suite in suites):
        errors.append("JUnit contains failures")
    actual = [(case.get("classname", ""), case.get("name", "")) for case in cases]
    if len(set(actual)) != len(actual):
        errors.append("duplicated CPU testcase")
    for case in cases:
        if case.find("failure") is not None or case.find("error") is not None:
            errors.append("JUnit testcase contains failure/error")
        if case.find("skipped") is not None and (case.get("classname"), case.get("name")) != (
            "tests.experimental.one_step_off_policy.test_staging_backend_on_cpu",
            "test_paged_state_dict_can_be_read_back_as_local_pinned_pages",
        ):
            errors.append("unapproved CPU test skip")
    checks = report.get("checks", [])
    if len(checks) != 2 or [check.get("log") for check in checks] != ["collection.log", "pytest.log"]:
        return errors + ["CPU collection/execution commands are incomplete"]
    expected_collect = ["-m", "pytest", "--collect-only", "-q", *CPU_SUITES]
    expected_run = ["-m", "pytest", "-q", "-rs", *CPU_SUITES, "--junitxml=" + str(directory / "junit.xml")]
    if checks[0].get("argv", [])[1:] != expected_collect:
        errors.append("CPU collection command differs from required suite selection")
    recorded_run = checks[1].get("argv", [])[1:]
    if recorded_run[:-1] != expected_run[:-1] or not recorded_run or not recorded_run[-1].startswith("--junitxml="):
        errors.append("CPU execution command differs from required suite selection")
    if not artifact_valid(directory, "collection.log", checks[0].get("sha256")):
        return errors + ["missing or modified CPU collection"]
    nodes = [
        line.strip()
        for line in (directory / "collection.log").read_text().splitlines()
        if line.startswith("tests/") and "::" in line
    ]
    collected = [junit_identity(node) for node in nodes]
    if len(set(collected)) != len(collected) or set(collected) != set(actual):
        errors.append("JUnit does not cover every collected testcase exactly once")
    if {node.split("::", 1)[0] for node in nodes} != expected_test_files():
        errors.append("CPU collection omits required test modules")
    return errors


def report_errors(report, candidate, kind, directory):
    """Validate verifier, candidate, environment and every recorded command artifact."""
    directory = Path(directory)
    errors = []
    if report.get("schema") != SCHEMA or report.get("verifier_sha256") != tool_digest():
        errors.append("report uses another schema/verifier version")
    if report.get("policy_sha256") != policy_digest():
        errors.append("report belongs to another support policy")
    expected_status = "collected" if kind == "gpu" else "passed"
    if report.get("kind") != kind or report.get("status") != expected_status or report.get("clean") is not True:
        errors.append("missing successful, clean " + kind + " report")
    if report.get("tree") != candidate["tree"] or report.get("sha") != candidate["merge_sha"]:
        errors.append("report describes another candidate")
    checks = report.get("checks")
    if not isinstance(checks, list) or not checks or not all(isinstance(check, dict) for check in checks):
        return errors + ["commands failed or absent"]
    for check in checks:
        expected_code = 1 if kind == "gpu" and check.get("case") == "failure-cleanup" else 0
        if type(check.get("exit_code")) is not int or check["exit_code"] != expected_code:
            errors.append("commands failed or absent")
        if not check.get("argv") or not isinstance(check["argv"], list):
            errors.append("command argv is missing")
        if not artifact_valid(directory, check.get("log"), check.get("sha256")):
            errors.append("missing or modified command log")
    if kind == "cpu":
        errors.extend(cpu_test_errors(report, directory))
    return errors


def probe_errors(probe, candidate, profile):
    """Validate placement before any expensive training arm is started."""
    if not isinstance(probe, dict):
        return ["NCCL probe is malformed"]
    errors = []
    model, nodes = PROFILES[profile]
    if (
        probe.get("schema") != SCHEMA
        or probe.get("kind") != "nccl-probe"
        or probe.get("verifier_sha256") != tool_digest()
        or probe.get("policy_sha256") != policy_digest()
        or probe.get("probe_code_sha256") != digest(Path(__file__).with_name("nccl_probe.py"))
        or probe.get("clean") is not True
        or probe.get("profile") != profile
        or probe.get("status") != "passed"
        or probe.get("tree") != candidate["tree"]
        or probe.get("sha") != candidate["merge_sha"]
    ):
        errors.append("probe belongs to another profile/candidate/verifier")
    checks = probe.get("checks", [])
    if (
        not isinstance(checks, list)
        or len(checks) != 4
        or set(checks) != {"all_reduce", "broadcast", "all_gather", "ring_p2p"}
    ):
        errors.append("NCCL payload checks are incomplete")
    ranks = probe.get("ranks", [])
    if not isinstance(ranks, list) or not all(isinstance(rank, dict) for rank in ranks):
        return errors + ["NCCL rank evidence is malformed"]
    if any(
        type(rank.get("rank")) is not int
        or type(rank.get("local_rank")) is not int
        or not isinstance(rank.get("host"), str)
        or not rank["host"]
        or not isinstance(rank.get("uuid"), str)
        or not rank["uuid"]
        for rank in ranks
    ):
        return errors + ["NCCL rank/host/UUID fields are malformed"]
    hosts = [rank.get("host") for rank in ranks]
    if (
        len(ranks) != nodes * 8
        or {rank.get("rank") for rank in ranks} != set(range(nodes * 8))
        or not all(isinstance(host, str) and host for host in hosts)
        or len(set(hosts)) != nodes
        or any(type(rank.get("rank")) is not int or type(rank.get("local_rank")) is not int for rank in ranks)
    ):
        errors.append("expected 8 GPUs per node on the requested distinct nodes")
    try:
        identifiers = [physical_gpu_uuid(rank["uuid"]) for rank in ranks]
    except ValueError:
        return errors + ["physical GPU identities are malformed in the probe"]
    if len(set(identifiers)) != nodes * 8:
        errors.append("physical GPU identities are missing or duplicated in the probe")
    for host in set(hosts):
        local = [rank for rank in ranks if rank.get("host") == host]
        if {rank.get("local_rank") for rank in local} != set(range(8)) or any(
            not isinstance(rank.get("gpu"), str)
            or not gpu_model_matches(rank["gpu"], model)
            or rank.get("tree") != candidate["tree"]
            or rank.get("sha") != candidate["merge_sha"]
            or rank.get("clean") is not True
            for rank in local
        ):
            errors.append("GPU identity, per-node placement, or checkout mismatch")
    return errors


def gpu(args):
    """Collect every required arm; site adapters must write candidate-bound case evidence."""
    candidate, before = load(args.candidate), identity()
    check_candidate(candidate, before)
    plan = load(args.plan)
    if set(plan) != set(CASES):
        raise ValueError("GPU plan must name every required case exactly once")
    if any(
        not isinstance(argv, list) or not argv or not all(isinstance(value, str) for value in argv)
        for argv in plan.values()
    ):
        raise ValueError("Every GPU case requires an explicit argv array")
    probe = load(args.probe)
    errors = probe_errors(probe, candidate, args.profile)
    if errors:
        raise ValueError("; ".join(errors))
    out = output_dir(args.output)
    (out / "probe.json").write_bytes(Path(args.probe).read_bytes())
    (out / "plan.json").write_bytes(Path(args.plan).read_bytes())
    checks = []
    for name in CASES:
        run_id = uuid.uuid4().hex
        case_dir = out / name
        case_dir.mkdir()
        check = run_command(
            plan[name],
            out / (name + ".log"),
            args.timeout,
            {
                "DRV1_EVIDENCE_DIR": str(case_dir),
                "DRV1_CASE": name,
                "DRV1_RUN_ID": run_id,
                "DRV1_CANDIDATE_SHA": before["sha"],
                "DRV1_CANDIDATE_TREE": before["tree"],
                "DRV1_POLICY_SHA256": policy_digest(),
                "DRV1_CANDIDATE_JSON": json.dumps(candidate, sort_keys=True),
                "DRV1_PROFILE": args.profile,
            },
        )
        check.update({"case": name, "run_id": run_id})
        if (case_dir / "case.json").is_file():
            check["case_sha256"] = digest(case_dir / "case.json")
        check["artifact_errors"] = case_errors(check, candidate, args.profile, out, {}, probe, require_review=False)
        checks.append(check)
        if check["exit_code"] != (1 if name == "failure-cleanup" else 0) or check["artifact_errors"]:
            break
    report = {
        "schema": SCHEMA,
        "kind": "gpu",
        "policy_sha256": policy_digest(),
        **before,
        "profile": args.profile,
        "candidate": candidate,
        "verifier_sha256": tool_digest(),
        "environment": environment(),
        "status": "collected"
        if (
            len(checks) == len(CASES)
            and all(check["exit_code"] == (1 if check["case"] == "failure-cleanup" else 0) for check in checks)
            and not any(check["artifact_errors"] for check in checks)
            and identity() == before
        )
        else "failed",
        "probe": probe,
        "probe_sha256": digest(out / "probe.json"),
        "plan": plan,
        "plan_sha256": digest(out / "plan.json"),
        "checks": checks,
    }
    save(out / "report.json", report)
    print(
        json.dumps(
            {
                "report": str(out / "report.json"),
                "status": report["status"],
                "note": "Collection is not acceptance; artifacts and independent review remain required.",
            }
        )
    )
    return 0 if report["status"] == "collected" else 1


def case_configuration(name):
    """Required feature arms; fixed layouts use hybrid runtime without switching."""
    return {
        "resize_enabled": name != "disabled",
        "hard_switch": name not in {"disabled", "fixed-layout"},
        "startup_fused": name in {"startup-fused", "startup-group-reuse", "combined"},
        "worker_reuse": name in {"worker-reuse", "combined"},
        "retained_batch": name in {"retained-batch", "combined"},
        "group_reuse": name in {"group-reuse", "startup-group-reuse", "combined"},
    }


def diagnostic_recipe(args):
    """Describe a portable diagnostic recipe without claiming or publishing acceptance."""
    if args.case not in CASES or args.case in {"checkpoint-resume", "failure-cleanup"}:
        raise ValueError("This multi-phase case requires its dedicated state/fault adapter")
    values = (args.steps, args.samples, args.batch_size, args.mini_batch_size, args.response_length)
    if any(type(value) is not int or value <= 0 for value in values):
        raise ValueError("Training sizes and step counts must be positive integers")
    scheduled = args.case not in {"disabled", "fixed-layout"}
    if scheduled and args.steps < 6:
        raise ValueError("Resize recipes require both switches and subsequent training: at least six steps")
    if args.case != "critic-gae" and args.samples < 2:
        raise ValueError("GRPO diagnostics require multiple samples per prompt")
    if args.batch_size % args.mini_batch_size:
        raise ValueError("The training batch must contain whole PPO mini-batches")
    sizes = (2, 4, 6) if scheduled else (4,)
    if any(args.mini_batch_size * args.samples % size for size in sizes):
        raise ValueError("The global PPO mini-batch must be divisible across every tested actor layout")
    paths = {
        "MODEL_PATH": args.model,
        "TRAIN_FILE": args.train_file,
        "VAL_FILE": args.val_file,
        "CKPT_DIR": args.run_directory,
    }
    if any(not isinstance(value, str) or not Path(value).is_absolute() for value in paths.values()):
        raise ValueError("Model, data and output paths must be explicit absolute paths on the execution host")
    if Path(args.run_directory) == Path("/"):
        raise ValueError("The filesystem root cannot be a run directory")
    features = case_configuration(args.case)
    record = args.record_weight_sync if args.record_weight_sync is not None else args.case != "disabled"
    if type(record) is not bool or args.case == "disabled" and record:
        raise ValueError("Weight observation requires the supported hybrid runtime")
    environment = {
        **paths,
        "NUM_GPUS": "8",
        "SHARED_POOL_GPUS": "8",
        "ACTOR_STRATEGY": "fsdp2",
        "N_GPUS_ROLLOUT": "6" if features["startup_fused"] else "4",
        "TOTAL_TRAINING_STEPS": str(args.steps),
        "TRAIN_BATCH_SIZE": str(args.batch_size),
        "PPO_MINI_BATCH_SIZE": str(args.mini_batch_size),
        "RESIZE_STEP": "2" if scheduled else str(args.steps + 1),
        "FIRST_SPLIT_PLAN": "[6,2]",
        "SECOND_SPLIT_PLAN": "[2,6]",
        "RESIZE_MODE": "schedule",
        "HOST_STAGING_ENABLE": "true",
        "HOST_STAGING_BACKEND": "gpu_direct",
        "HOST_STAGING_CHUNK_MB": "256",
        "HOST_STAGING_STAGE_OPTIMIZER": "false",
        "HOST_STAGING_OPTIMIZER_RESTORE_POLICY": "deferred",
        "HOST_STAGING_PROGRESSIVE_SWAP": "true",
        "HOST_STAGING_HOST_PRELOAD_THRESHOLD": "0.85",
        "HOST_STAGING_CLEANUP": "true",
        "HOST_STAGING_PRECLEAR_KV": "true",
        "HYSTERESIS_ENABLE": "false",
        "HYSTERESIS_WINDOW": "2",
        "HYSTERESIS_UP_THRESHOLD": "1.15",
        "HYSTERESIS_DOWN_THRESHOLD": "0.9",
        "HYSTERESIS_MIN_DWELL": "1",
        "HYSTERESIS_COOLDOWN": "0",
        "HYSTERESIS_CONSECUTIVE": "1",
        "HYSTERESIS_MIN_OBSERVATIONS": "1",
        "BUDGET_PROTECTION_ENABLE": "false",
        "MEMORY_BUDGET_RATIO": "0.85",
        "COMM_CACHE_ENABLE": "false",
        "COMM_CACHE_RESERVE_SCHEDULE": "true",
        "USE_KL_LOSS": "false",
        "DYN_RESIZE_DATA_DIR": str(Path(args.run_directory) / "data"),
        "DATA_SOURCE": "openai/gsm8k",
        "HARD_SWITCH_ENABLE": str(features["hard_switch"]).lower(),
        "PROFILER_ENABLE": "false",
        "VERL_RESIZE_VERIFY": "1",
        "VERL_CHECKPOINT_VERIFY": "0",
        "VERL_STARTUP_FUSED_FIRST_BATCH": "1" if features["startup_fused"] else "0",
        "RAY_ADDRESS": "local",
        "RAY_DEDUP_LOGS": "0",
        "OMP_NUM_THREADS": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    checkpoint = "actor_rollout_ref.rollout.checkpoint_engine"
    overrides = [
        f"algorithm.adv_estimator={'gae' if args.case == 'critic-gae' else 'grpo'}",
        f"actor_rollout_ref.hybrid_engine={str(features['resize_enabled']).lower()}",
        f"trainer.dynamic_resize.enable={str(features['resize_enabled']).lower()}",
        f"actor_rollout_ref.rollout.agent.reuse_on_resize={str(features['worker_reuse']).lower()}",
        f"trainer.dynamic_resize.hard_switch.retain_batch_for_overlap={str(features['retained_batch']).lower()}",
        f"{checkpoint}.reuse_group={str(features['group_reuse']).lower()}",
        f"{checkpoint}.record_weight_sync={str(record).lower()}",
        f"{checkpoint}.weight_sync_record_dir={Path(args.run_directory) / 'weight-sync'}",
        "actor_rollout_ref.actor.entropy_coeff=0",
        f"actor_rollout_ref.rollout.n={args.samples}",
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1",
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1",
        "actor_rollout_ref.rollout.agent.num_workers=2",
        f"actor_rollout_ref.rollout.max_model_len={256 + args.response_length}",
        "actor_rollout_ref.rollout.max_num_seqs=16",
        "actor_rollout_ref.rollout.gpu_memory_utilization=0.15",
        "data.max_prompt_length=256",
        f"data.max_response_length={args.response_length}",
        f"data.train_max_samples={max(96, args.batch_size)}",
        "data.val_max_samples=24",
        "trainer.val_before_train=false",
        "trainer.unified_trace.enable=true",
        "ray_kwargs.ray_init.num_cpus=48",
        "+ray_kwargs.ray_init.include_dashboard=false",
    ]
    return {
        "kind": "diagnostic-recipe",
        "case": args.case,
        "scope": "Single-node eight-GPU diagnostic recipe; not a launcher, candidate report or GPU acceptance",
        "features": features,
        "environment": environment,
        "unset_environment": ["DRV1_RESIZE_FAULT_JSON", "DRV1_INPUT_MANIFEST"],
        "argv": ["bash", "verl/experimental/one_step_off_policy/shell/run_dynamic_resize.sh", *overrides],
        "required_controls": [
            "Run from the matching checkout with the intended GPU Python environment active.",
            "Require idle GPUs and a fresh output directory outside the checkout.",
            "Use a unique short RAY_TMPDIR, a supervised timeout and per-run process/resource observations.",
            "Bind source, actual inputs and environment; preserve raw trace, state checks and failures.",
            "Checkpoint/resume and deliberate failure collection need their dedicated multi-phase adapters.",
        ],
    }


def recipe(args):
    """Print a recipe only; do not run a process, access credentials or publish results."""
    print(json.dumps(diagnostic_recipe(args), indent=2))
    return 0


def execution_site(filename):
    """Validate an explicit single-node site without installing software or starting jobs."""
    path = Path(filename)
    if not path.is_absolute() or path.is_symlink() or not path.is_file():
        raise ValueError("The site must be an absolute regular JSON file")
    site = load(path)
    paths = ("model", "train_file", "val_file", "work_root", "ray_root")
    numbers = ("batch_size", "mini_batch_size", "samples", "response_length", "timeout", "settle_timeout")
    if (
        set(site) != {"schema", "profile", *paths, *numbers}
        or type(site["schema"]) is not int
        or site["schema"] != 1
        or site["profile"] != "h20-8"
    ):
        raise ValueError("Site schema 1 requires the complete, single-node H20 configuration")
    for key in paths:
        value = site[key]
        if not isinstance(value, str) or not Path(value).is_absolute():
            raise ValueError("Site paths must be explicit absolute paths: " + key)
        site[key] = str(Path(value).resolve())
    if not Path(site["model"]).is_dir() or any(not Path(site[key]).is_file() for key in ("train_file", "val_file")):
        raise ValueError("Site model and datasets must already exist; the adapter does not download inputs")
    if not Path(site["ray_root"]).is_dir() or len(os.fsencode(site["ray_root"])) > 16:
        raise ValueError("Ray requires an existing short temporary root of at most 16 bytes")
    roots = [Path(site[key]) for key in ("work_root", "ray_root")]
    checkout = Path(git("rev-parse", "--show-toplevel")).resolve()
    protected = [checkout, Path(sys.prefix).resolve(), Path(site["model"])]
    if (
        Path("/") in roots
        or any(roots[0].is_relative_to(item) or item.is_relative_to(roots[0]) for item in protected)
        or any(roots[1].is_relative_to(item) for item in protected)
    ):
        raise ValueError("Execution roots must not overlap the checkout, Python installation or model")
    if any(Path(site[key]).is_relative_to(roots[0]) for key in ("train_file", "val_file")):
        raise ValueError("Writable execution output must not contain the source datasets")
    if any(type(site[key]) is not int or site[key] <= 0 for key in numbers):
        raise ValueError("Site training sizes and time limits must be positive integers")
    diagnostic_recipe(
        argparse.Namespace(
            case="resize",
            model=site["model"],
            train_file=site["train_file"],
            val_file=site["val_file"],
            run_directory=str(roots[0] / "validation"),
            steps=6,
            record_weight_sync=True,
            **{key: site[key] for key in ("batch_size", "mini_batch_size", "samples", "response_length")},
        )
    )
    return site


def execution_plan(args):
    """Pin a complete executable plan to explicit site/probe bytes, without launching a workload."""
    site_checksum, probe_checksum = digest(args.site), digest(args.probe)
    site = execution_site(args.site)
    probe_path = Path(args.probe)
    if not probe_path.is_absolute() or probe_path.is_symlink() or not probe_path.is_file():
        raise ValueError("The probe must be an absolute regular artifact")
    probe = load(probe_path)
    current = identity()
    if not current["clean"] or probe_errors(
        probe, {"merge_sha": current["sha"], "tree": current["tree"]}, site["profile"]
    ):
        raise ValueError("A valid same-checkout NCCL probe is required before generating a plan")
    common = [
        sys.executable,
        str(Path(__file__).resolve()),
        "execute-case",
        "--site",
        str(Path(args.site)),
        "--site-sha256",
        site_checksum,
        "--probe",
        str(probe_path),
        "--probe-sha256",
        probe_checksum,
    ]
    plan = {name: [*common, "--case", name] for name in CASES}
    output = Path(args.output)
    if not output.is_absolute() or output.resolve().is_relative_to(Path(git("rev-parse", "--show-toplevel")).resolve()):
        raise ValueError("The execution plan requires a new absolute output file outside the checkout")
    if digest(args.site) != site_checksum or digest(args.probe) != probe_checksum or identity() != current:
        raise ValueError("Site, probe or checkout changed while creating the plan")
    save(output, plan)
    print(
        json.dumps(
            {
                "plan": str(output),
                "cases": list(CASES),
                "recommended_outer_timeout": 2 * (site["timeout"] + site["settle_timeout"]) + 3600,
                "scope": "Executable collection plan only; no jobs, review, publication or acceptance",
            }
        )
    )
    return 0


@contextmanager
def phase_environment(environment, bindings):
    """Apply only the versioned recipe and case bindings, restoring the caller even on interruption."""
    unset = {"DRV1_RESIZE_FAULT_JSON", "DRV1_INPUT_MANIFEST", "VERL_CHECKPOINT_VERIFY_DIR"}
    values = {**environment, **bindings}
    keys = unset | values.keys()
    previous = {key: os.environ.get(key) for key in keys}
    try:
        for key in unset:
            os.environ.pop(key, None)
        os.environ.update(values)
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def prepared_input_directory(site, binding):
    """Reuse only this plan's controlled conversion directory, never arbitrary existing data."""
    directory = Path(site["work_root"]) / "prepared-data"
    expected = {
        "schema": 1,
        "candidate": binding["candidate"],
        "site_sha256": input_content_digest(site),
        "sources": {site[key]: digest(site[key]) for key in ("train_file", "val_file")},
    }
    marker = directory / "drv1-prepared-inputs.json"
    if directory.is_symlink():
        raise ValueError("Prepared data directory must not be a symlink")
    if not directory.exists():
        directory.mkdir()
        save(marker, expected)
    allowed = {"drv1-prepared-inputs.json", "train.verl.parquet", "val.verl.parquet"}
    if (
        not directory.is_dir()
        or any(path.name not in allowed or path.is_symlink() or not path.is_file() for path in directory.iterdir())
        or not marker.is_file()
        or load(marker) != expected
    ):
        raise ValueError("Prepared input directory is foreign, changed or incomplete; use a fresh work root")
    return directory


def execution_phase(site, binding, workspace, phase, checkpoint=None):
    """Run one supervised training invocation and retain its actual input/environment/native evidence."""
    out = output_dir(workspace / phase)
    training = out / "training"
    base_case = "resize" if binding["case"] in {"checkpoint-resume", "failure-cleanup"} else binding["case"]
    specification = diagnostic_recipe(
        argparse.Namespace(
            case=base_case,
            model=site["model"],
            train_file=site["train_file"],
            val_file=site["val_file"],
            run_directory=str(training),
            steps=6,
            record_weight_sync=None,
            **{key: site[key] for key in ("batch_size", "mini_batch_size", "samples", "response_length")},
        )
    )
    ray_directory = Path(site["ray_root"]) / ("drv1-" + binding["run_id"][:16])
    ray_directory.mkdir(exist_ok=False)
    environment = specification["environment"]
    environment.update(
        PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", ""),
        PYTHONPATH=git("rev-parse", "--show-toplevel"),
        RAY_TMPDIR=str(ray_directory),
        DYN_RESIZE_DATA_DIR=str(prepared_input_directory(site, binding)),
        DRV1_INPUT_MANIFEST=str(out / "inputs-before.json"),
    )
    argv = specification["argv"]
    argv.extend(["trainer.critic_warmup=0", "data.seed=1"])
    if binding["case"] == "checkpoint-resume":
        if checkpoint is None:
            argv.append("trainer.save_freq=3")
        else:
            environment.update(
                N_GPUS_ROLLOUT="2",
                VERL_CHECKPOINT_VERIFY="1",
                VERL_CHECKPOINT_VERIFY_DIR=str(out / "checkpoint-loads"),
            )
            argv.extend(["trainer.resume_mode=resume_path", f"trainer.resume_from_path={checkpoint}"])
    elif binding["case"] == "failure-cleanup":
        environment["DRV1_RESIZE_FAULT_JSON"] = json.dumps(
            {
                "schema": 1,
                "scope": "candidate",
                "run_id": binding["run_id"],
                "rank": 0,
                "old_ranks": list(range(4)),
                "new_ranks": list(range(6)),
                "record_dir": str(out / "faults"),
            }
        )
    bindings = {
        "DRV1_CASE": binding["case"],
        "DRV1_RUN_ID": binding["run_id"],
        "DRV1_PROFILE": binding["profile"],
        "DRV1_CANDIDATE_JSON": json.dumps(binding["candidate"], sort_keys=True),
        "DRV1_CANDIDATE_SHA": binding["candidate"]["merge_sha"],
        "DRV1_CANDIDATE_TREE": binding["candidate"]["tree"],
        "DRV1_POLICY_SHA256": policy_digest(),
    }
    save(
        out / "recipe.json",
        {
            "case_binding": binding,
            "phase": phase,
            "environment": environment,
            "unset_environment": specification["unset_environment"] + ["VERL_CHECKPOINT_VERIFY_DIR"],
            "argv": argv,
            "verifier_sha256": tool_digest(),
        },
    )
    result = {
        "phase": phase,
        "run_id": binding["run_id"],
        "directory": str(out),
        "training_directory": str(training),
    }
    with phase_environment(environment, bindings):
        freeze_environment(argparse.Namespace(output=str(out / "environment-before.json"), reference=None))
        code = observe_resources(
            argparse.Namespace(
                candidate=workspace / "candidate.json",
                probe=workspace / "probe.json",
                profile=binding["profile"],
                case=binding["case"],
                run_id=binding["run_id"],
                output=out / "resources",
                job_argv=argv,
                timeout=site["timeout"],
                settle_timeout=site["settle_timeout"],
            )
        )
        resources = load(out / "resources" / "resources.json")
        result["supervisor_exit_code"] = code
        result["training_exit_code"] = resources.get("job_exit_code")
        expected_code = 1 if binding["case"] == "failure-cleanup" else 0
        if (
            code != expected_code
            or resources.get("status") != "released"
            or type(resources.get("job_exit_code")) is not int
            or resources["job_exit_code"] != expected_code
        ):
            save(out / "phase.json", {**result, "status": "failed"})
            raise ValueError(f"{phase} training/resource collection returned {code}, expected {expected_code}")
        before = load(out / "inputs-before.json")
        freeze_inputs(
            argparse.Namespace(
                model=before["model"]["path"],
                train_file=[item["path"] for item in before["data"]["train"]],
                val_file=[item["path"] for item in before["data"]["validation"]],
                reference=str(out / "inputs-before.json"),
                output=str(out / "inputs-after.json"),
            )
        )
        freeze_environment(
            argparse.Namespace(
                reference=str(out / "environment-before.json"),
                output=str(out / "environment-after.json"),
            )
        )
        clocks = list((training / "unified-trace").glob("*/host-clock.json"))
        if len(clocks) != 1 or load(clocks[0]).get("case_binding") != binding:
            raise ValueError("Exactly one native driver run with the actual phase binding is required")
        result["native_directory"] = str(clocks[0].parent)
        if binding["case"] != "failure-cleanup":
            code = collect_trace(
                argparse.Namespace(
                    candidate=workspace / "candidate.json",
                    profile=binding["profile"],
                    case=binding["case"],
                    run_id=binding["run_id"],
                    directory=clocks[0].parent,
                    output=out / "native-export",
                )
            )
            if code:
                raise ValueError("Native phase analysis failed; no complete case may be published")
    save(out / "phase.json", {**result, "status": "collected"})
    return result


def execute_case(args):
    """Execute one pinned candidate-bound case; never infer acceptance from successful collection."""
    if platform.system() != "Linux" or threading.active_count() != 1:
        raise ValueError("The execution adapter requires a dedicated single-threaded Linux process")
    if digest(args.site) != args.site_sha256 or digest(args.probe) != args.probe_sha256:
        raise ValueError("Site or probe changed after the execution plan was created")
    site = execution_site(args.site)
    candidate = decode_object(os.environ["DRV1_CANDIDATE_JSON"])
    current = identity()
    check_candidate(candidate, current)
    binding = {
        "candidate": candidate,
        "case": args.case,
        "run_id": os.environ["DRV1_RUN_ID"],
        "profile": site["profile"],
    }
    expected = {
        "DRV1_CASE": args.case,
        "DRV1_PROFILE": site["profile"],
        "DRV1_POLICY_SHA256": policy_digest(),
        "DRV1_CANDIDATE_SHA": current["sha"],
        "DRV1_CANDIDATE_TREE": current["tree"],
    }
    if not immutable_revision(binding["run_id"], (32,)) or any(
        os.environ.get(key) != value for key, value in expected.items()
    ):
        raise ValueError("Adapter bindings differ from the GPU collector and current candidate")
    probe = load(args.probe)
    errors = probe_errors(probe, candidate, site["profile"])
    if errors:
        raise ValueError("; ".join(errors))
    destination = Path(os.environ["DRV1_EVIDENCE_DIR"])
    if (
        not destination.is_absolute()
        or destination.name != args.case
        or destination.is_symlink()
        or not destination.is_dir()
        or any(destination.iterdir())
        or destination.resolve().is_relative_to(Path(git("rev-parse", "--show-toplevel")).resolve())
    ):
        raise ValueError("The collector must reserve an empty external directory for this exact case")
    workspace = output_dir(Path(site["work_root"]) / (args.case + "-" + binding["run_id"]))
    save(workspace / "candidate.json", candidate)
    copy_evidence(args.site, workspace / "site.json")
    copy_evidence(args.probe, workspace / "probe.json")
    if digest(workspace / "site.json") != args.site_sha256 or digest(workspace / "probe.json") != args.probe_sha256:
        raise ValueError("Site or probe changed while preparing the execution workspace")
    phases = []
    previous_handler = signal.getsignal(signal.SIGTERM)

    def terminate(signum, frame):
        raise KeyboardInterrupt("Execution adapter received SIGTERM")

    signal.signal(signal.SIGTERM, terminate)
    try:
        control = execution_phase(site, binding, workspace, "control")
        phases.append(control)
        control_dir = Path(control["directory"])
        common = {
            "candidate": workspace / "candidate.json",
            "probe": workspace / "probe.json",
            "profile": site["profile"],
            "run_id": binding["run_id"],
            "output": workspace / "assembled" / args.case,
            **{
                key: control_dir / (key.replace("_", "-") + ".json")
                for key in ("inputs_before", "inputs_after", "environment_before", "environment_after")
            },
        }
        if args.case == "checkpoint-resume":
            checkpoint = Path(control["training_directory"]) / "global_step_3"
            checkpoint_args = {
                "candidate": workspace / "candidate.json",
                "profile": site["profile"],
                "run_id": binding["run_id"],
                "checkpoint": checkpoint,
            }
            before = workspace / "checkpoint-before.json"
            after = workspace / "checkpoint-after.json"
            freeze_checkpoint(argparse.Namespace(**checkpoint_args, reference=None, output=before))
            resumed = execution_phase(site, {**binding, "run_id": uuid.uuid4().hex}, workspace, "resume", checkpoint)
            phases.append(resumed)
            resume_dir = Path(resumed["directory"])
            freeze_checkpoint(argparse.Namespace(**checkpoint_args, reference=str(before), output=after))
            for kind, keys in (
                ("inputs", ("model_revision", "data_revision", "model", "data")),
                ("environment", ("environment_id", "snapshot")),
            ):
                records = [load(directory / (kind + "-before.json")) for directory in (control_dir, resume_dir)]
                if any(records[0][key] != records[1][key] for key in keys):
                    raise ValueError("Control and resume differ in observed inputs or environment")
            proof = workspace / "checkpoint-proof"
            code = collect_checkpoint_resume(
                argparse.Namespace(
                    candidate=common["candidate"],
                    profile=site["profile"],
                    run_id=binding["run_id"],
                    resume_run_id=resumed["run_id"],
                    control=control_dir / "native-export",
                    resume=resume_dir / "native-export",
                    checkpoint_before=before,
                    checkpoint_after=after,
                    loads=resume_dir / "checkpoint-loads",
                    control_resources=control_dir / "resources",
                    resume_resources=resume_dir / "resources",
                    output=proof,
                )
            )
            if code:
                raise ValueError("Checkpoint proof collection failed")
            code = assemble_checkpoint_case(argparse.Namespace(**common, proof=proof))
        elif args.case == "failure-cleanup":
            code = assemble_failure_case(
                argparse.Namespace(
                    **common,
                    directory=control["native_directory"],
                    training_directory=control["training_directory"],
                    fault=control_dir / "faults" / f"resize-fault-{binding['run_id']}-rank0.json",
                    weights=Path(control["training_directory"]) / "weight-sync",
                    resources=control_dir / "resources",
                )
            )
        else:
            code = assemble_normal_case(
                argparse.Namespace(
                    **common,
                    case=args.case,
                    native=control_dir / "native-export",
                    resources=control_dir / "resources",
                )
            )
        if code:
            raise ValueError("Case assembly failed; its exit code cannot substitute for the training outcome")
        if identity() != current or digest(args.site) != args.site_sha256 or digest(args.probe) != args.probe_sha256:
            raise ValueError("Candidate, site or probe changed during execution")
        assembled = common["output"]
        for source in sorted(assembled.rglob("*")):
            relative = source.relative_to(assembled)
            if source.is_symlink():
                raise ValueError("Assembled evidence may not contain symlinks")
            if source.is_dir():
                (destination / relative).mkdir()
            elif relative != Path("case.json"):
                copy_evidence(source, destination / relative)
        copy_evidence(workspace / "site.json", destination / "execution-site.json")
        for phase in phases:
            for name in (
                "recipe.json",
                "phase.json",
                "inputs-before.json",
                "inputs-after.json",
                "environment-before.json",
                "environment-after.json",
            ):
                copy_evidence(Path(phase["directory"]) / name, destination / (phase["phase"] + "-" + name))
        save(
            destination / "execution.json",
            {
                "status": "collected",
                "case_binding": binding,
                "phases": phases,
                "verifier_sha256": tool_digest(),
                "site_sha256": args.site_sha256,
                "probe_sha256": args.probe_sha256,
                "scope": "Collection only; independent review and acceptance gate still required",
            },
        )
        record = load(assembled / "case.json")
        record["artifacts"] = {path.name: digest(path) for path in destination.iterdir() if path.is_file()}
        save(destination / "case.json", record)
        code = 1 if args.case == "failure-cleanup" else 0
        check = {
            "case": args.case,
            "run_id": binding["run_id"],
            "exit_code": code,
            "case_sha256": digest(destination / "case.json"),
        }
        errors = case_errors(check, candidate, site["profile"], destination.parent, {}, probe, require_review=False)
        if errors:
            raise ValueError("; ".join(errors))
        save(workspace / "execution-result.json", {"status": "assembled", "adapter_exit_code": code, "phases": phases})
        print(json.dumps({"case": str(destination / "case.json"), "status": "assembled", "adapter_exit_code": code}))
        return code
    except BaseException as error:
        try:
            save(
                workspace / "execution-result.json",
                {"status": "failed", "error_type": type(error).__name__, "message": str(error), "phases": phases},
            )
        except BaseException as evidence_error:
            error.add_note(f"Execution failure receipt could not be written: {evidence_error!r}")
        raise
    finally:
        signal.signal(signal.SIGTERM, previous_handler)


def immutable_revision(value, lengths=(40, 64)):
    """Require immutable model/data content IDs, not mutable names such as main/latest."""
    return (
        isinstance(value, str) and len(value) in lengths and all(character in "0123456789abcdef" for character in value)
    )


def expected_transitions(profile):
    """Topology counts are global worker counts, not per-node device indices."""
    nodes = PROFILES[profile][1]
    return [[4 * nodes, 4 * nodes, 6 * nodes, 2 * nodes], [6 * nodes, 2 * nodes, 2 * nodes, 6 * nodes]]


def config_value(config, path):
    """Read a required resolved Hydra value without silently inventing a default."""
    value = config
    for key in path.split("."):
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


def comparison_config(config, allowed):
    """Ignore only the named treatment flag and output-location bookkeeping."""
    result = json.loads(json.dumps(config))
    for key in allowed:
        result.pop(key, None)
    paths = [FEATURE_PATHS[key] for key in allowed if key in FEATURE_PATHS]
    paths += [
        "trainer.default_local_dir",
        "trainer.experiment_name",
        "trainer.unified_trace.context",
        "trainer.dynamic_resize.trace.path",
        "actor_rollout_ref.dynamic_resize.trace.path",
        "actor_rollout_ref.rollout.checkpoint_engine.weight_sync_record_dir",
        "global_profiler.save_dir",
    ]
    for path in paths:
        parts = path.split(".")
        parent = config_value(result.get("hydra", {}), ".".join(parts[:-1]))
        if isinstance(parent, dict):
            parent.pop(parts[-1], None)
    return result


def native_event_identity(event):
    """Identify an actual producer event without treating batch IDs as cross-run identities."""
    if any(not isinstance(event.get(key), str) or not event[key] for key in ("run_id", "source")) or any(
        type(event.get(key)) is not int or event[key] < 0 for key in ("seq", "ns")
    ):
        raise ValueError("Native evidence lacks a producer event identity")
    return {key: event[key] for key in ("run_id", "source", "seq", "ns")}


def native_training_updates(events, first_step, last_step, version_before, *, require_nonzero=True):
    """Validate completed actor updates and their existing metrics, not reconstructed console output."""
    if any(type(value) is not int for value in (first_step, last_step, version_before)) or not (
        0 < first_step <= last_step and version_before >= 0
    ):
        raise ValueError("Native training evidence requires a valid step/version interval")
    updates = [event for event in events if event.get("name") == "actor_update_end"]
    for event in updates:
        native_event_identity(event)
    updates.sort(key=lambda event: event["ns"])
    if any(type(event.get("step")) is not int for event in updates) or [event.get("step") for event in updates] != list(
        range(first_step, last_step + 1)
    ):
        raise ValueError("Native actor updates do not cover the required steps exactly once")
    batches = set()
    identities = set()
    sources = {}
    result = []
    for offset, event in enumerate(updates):
        reference = native_event_identity(event)
        identity_key = (event["run_id"], event["source"], event["seq"])
        if identity_key in identities or sources.setdefault(event["run_id"], event["source"]) != event["source"]:
            raise ValueError("Actor updates have duplicate event identities or inconsistent driver sources")
        identities.add(identity_key)
        batch = event.get("batch")
        if type(batch) is not int or batch < 0 or (event["run_id"], batch) in batches:
            raise ValueError("Native actor update is missing a batch or consumes it twice")
        batches.add((event["run_id"], batch))
        if (
            type(event.get("version_before")) is not int
            or type(event.get("version_after")) is not int
            or event["version_before"] != version_before + offset
            or event["version_after"] != version_before + offset + 1
        ):
            raise ValueError("Native actor update versions do not count completed updates")
        metrics = event.get("metrics")
        if not isinstance(metrics, dict) or not {"actor/grad_norm", "actor/lr"} <= metrics.keys():
            raise ValueError("Native actor update lacks durable gradient/LR metrics")
        losses = {"actor/loss", "actor/pg_loss"} & metrics.keys()
        required = losses | {"actor/grad_norm", "actor/lr"}
        if not losses or any(
            type(metrics[key]) not in (int, float) or not math.isfinite(metrics[key]) for key in required
        ):
            raise ValueError("Native actor update loss/gradient/LR metrics are missing or nonfinite")
        if metrics["actor/grad_norm"] < 0 or metrics["actor/lr"] < 0:
            raise ValueError("Native actor update has negative gradient norm or learning rate")
        result.append(
            {
                "event": reference,
                "step": event["step"],
                "batch": batch,
                "version_before": event["version_before"],
                "version_after": event["version_after"],
                "metrics": {key: metrics[key] for key in sorted(required)},
            }
        )
    if require_nonzero and not any(
        update["metrics"]["actor/grad_norm"] > 0 and update["metrics"]["actor/lr"] > 0 for update in result
    ):
        raise ValueError("No completed actor update has both a nonzero gradient and positive learning rate")
    return result


def native_transfer_checks(events, case, profile, *, checkpoint_phase=None):
    """Associate each genuine transfer result with its completed switch; no checks means no transfer proof."""
    selected = [
        event
        for event in events
        if event.get("name") in {"resize_switch_begin", "resize_switch_end", "resize_state_check"}
    ]
    for event in selected:
        native_event_identity(event)
        if event["name"] != "resize_state_check" and any(
            type(event.get(key)) is not int or event[key] <= 0
            for key in ("from_actor", "from_rollout", "to_actor", "to_rollout")
        ):
            raise ValueError("Native switch has an invalid layout")
    selected.sort(key=lambda event: (event["ns"], event["source"], event["seq"]))
    if case in {"disabled", "fixed-layout"}:
        if selected:
            raise ValueError("A fixed/disabled baseline must not contain a state transfer")
        return []
    if case == "failure-cleanup" or case == "checkpoint-resume" and checkpoint_phase not in {"control", "resume"}:
        raise ValueError("This case requires its dedicated multi-phase or failure evidence")
    if case != "checkpoint-resume" and checkpoint_phase is not None:
        raise ValueError("Checkpoint phase selection is not a normal-case override")
    expected = [("scheduled", transition) for transition in expected_transitions(profile)]
    if checkpoint_phase == "resume":
        expected = expected[1:]
    if case_configuration(case)["startup_fused"]:
        expected.insert(0, ("startup_restore", [value * PROFILES[profile][1] for value in (2, 6, 4, 4)]))
    completed = []
    active = None
    checks = {}
    required_roles = {"actor", "critic"} if case == "critic-gae" else {"actor"}
    for event in selected:
        if event["name"] == "resize_switch_begin":
            if active is not None or len(completed) >= len(expected):
                raise ValueError("Native switch intervals overlap or exceed the required transitions")
            active, checks = event, {}
            kind, layout = expected[len(completed)]
            if (
                event.get("switch_kind") != kind
                or [event.get(key) for key in ("from_actor", "from_rollout", "to_actor", "to_rollout")] != layout
            ):
                raise ValueError("Native state transition differs from the required layout sequence")
            if type(event.get("step")) is not int or event["step"] <= 0:
                raise ValueError("Native switch lacks a training step")
            continue
        if active is None or any(event.get(key) != active.get(key) for key in ("run_id", "source", "step")):
            raise ValueError("Native state evidence is outside its actual switch interval")
        if event["ns"] <= active["ns"] or event["seq"] <= active["seq"]:
            raise ValueError("Native switch evidence is not ordered after its begin event")
        if event["name"] == "resize_state_check":
            role = event.get("role")
            if role not in required_roles or role in checks:
                raise ValueError("Native switch has an unexpected or duplicate state-check role")
            if (
                any(
                    not isinstance(event.get(key), list) or any(type(rank) is not int for rank in event[key])
                    for key in ("old_ranks", "new_ranks")
                )
                or event.get("old_ranks") != list(range(active["from_actor"]))
                or event.get("new_ranks") != list(range(active["to_actor"]))
                or type(event.get("verified")) is not int
                or event["verified"] != 1
                or any(
                    type(event.get(key)) is not int or event[key] <= 0
                    for key in ("tensor_count", "verified_scalar_count")
                )
                or type(event.get("optimizer_tensor_count")) is not int
                or event["optimizer_tensor_count"] < 0
            ):
                raise ValueError("Native transfer lacks verified model/optimizer/scalar state for its actual ranks")
            if event["optimizer_tensor_count"] == 0 and (
                active["switch_kind"] != "startup_restore"
                or any(update.get("name") == "actor_update_end" and update["ns"] < event["ns"] for update in events)
            ):
                raise ValueError("Empty optimizer tensors are only valid before the first startup actor update")
            checks[role] = event
            continue
        if event.get("success") is not True or any(
            event.get(key) != active.get(key)
            for key in ("switch_kind", "from_actor", "from_rollout", "to_actor", "to_rollout")
        ):
            raise ValueError("Native state verification is not followed by a successful matching switch")
        if checks.keys() != required_roles or any(
            event["ns"] <= check["ns"] or event["seq"] <= check["seq"] for check in checks.values()
        ):
            raise ValueError("Native switch is missing an in-interval actor/critic state verification")
        completed.append(
            {
                "begin": native_event_identity(active),
                "end": native_event_identity(event),
                "step": event["step"],
                "kind": event["switch_kind"],
                "layout": [event[key] for key in ("from_actor", "from_rollout", "to_actor", "to_rollout")],
                "checks": [checks[role] for role in sorted(checks)],
            }
        )
        active = None
    if active is not None or len(completed) != len(expected):
        raise ValueError("Native state evidence does not complete every required switch")
    return completed


def normal_state_evidence(events, case, profile, steps, candidate, run_id):
    """Distinguish no transfer from verified transfer, while requiring actual training in both cases."""
    if case not in CASES or case in {"checkpoint-resume", "failure-cleanup"}:
        raise ValueError("Normal-state assembly cannot replace checkpoint or fault evidence")
    if type(steps) is not int or steps < 6:
        raise ValueError("Normal-state evidence requires at least six completed training steps")
    updates = native_training_updates(events, 1, steps, 0)
    if len({update["event"]["run_id"] for update in updates}) != 1:
        raise ValueError("A normal case must not splice actor updates from multiple native runs")
    switches = native_transfer_checks(events, case, profile)
    native_run_id = updates[0]["event"]["run_id"]
    if any(
        switch["begin"]["run_id"] != native_run_id or switch["begin"]["source"] != updates[0]["event"]["source"]
        for switch in switches
    ):
        raise ValueError("State transfers and actor updates belong to different native runs")
    if any(not any(update["event"]["ns"] > switch["end"]["ns"] for update in updates) for switch in switches):
        raise ValueError("Every successful resize requires actual post-switch actor training")
    return {
        "training": {"candidate": candidate, "run_id": run_id, "native_run_id": native_run_id, "updates": updates},
        "state": {
            "candidate": candidate,
            "run_id": run_id,
            "status": "passed" if switches else "not_applicable",
            "comparison": "gpu_direct_transfer" if switches else "no_layout_transition",
            "components": (["model", "optimizer", "scheduler"] + (["critic"] if case == "critic-gae" else []))
            if switches
            else [],
            "switches": switches,
        },
    }


def checkpoint_resume_observations(raw, binding):
    """Validate the six-step control / step-three restore experiment, not two unrelated successful jobs."""
    if (
        raw.get("case_binding") != binding
        or binding["case"] != "checkpoint-resume"
        or binding["profile"] not in PROFILES
    ):
        raise ValueError("Checkpoint validation requires its exact case/profile binding")
    candidate, run_id = binding["candidate"], binding["run_id"]
    resume_run_id = raw.get("resume_run_id")
    if not immutable_revision(resume_run_id, (32,)) or resume_run_id == run_id:
        raise ValueError("Resume requires its own recorded run ID, distinct from the control run")
    nodes = PROFILES[binding["profile"]][1]
    actor_world = 6 * nodes
    checkpoint = raw["checkpoint"]
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("metadata"), dict):
        raise ValueError("Checkpoint identity is malformed")
    metadata = checkpoint["metadata"]
    directory = checkpoint.get("path")
    before_files, after_files = checkpoint["files_before"], checkpoint["files_after"]
    required_files = {"data.pt", "drv1-dataloader.json"} | {
        f"actor/{component}_world_size_{actor_world}_rank_{rank}.pt"
        for component in ("model", "optim", "extra_state")
        for rank in range(actor_world)
    }
    if (
        not isinstance(directory, str)
        or not Path(directory).is_absolute()
        or Path(directory).name != "global_step_3"
        or not isinstance(before_files, dict)
        or before_files != after_files
        or not required_files <= before_files.keys()
        or type(metadata.get("schema")) is not int
        or metadata["schema"] != 1
        or metadata.get("case_binding") != binding
        or metadata.get("boundary") != "after_consumed_batch"
        or metadata.get("pending_rollout") != "regenerate_after_resume"
        or any(
            type(metadata.get(key)) is not int for key in ("global_step", "actor_updates_completed", "critic_warmup")
        )
        or metadata["global_step"] != 3
        or metadata["actor_updates_completed"] != 3
        or metadata["critic_warmup"] != 0
        or metadata.get("data_sha256") != before_files["data.pt"].get("sha256")
        or decode_object(checkpoint["metadata_text"]) != metadata
        or hashlib.sha256(checkpoint["metadata_text"].encode()).hexdigest()
        != before_files["drv1-dataloader.json"].get("sha256")
        or not immutable_revision(metadata.get("last_input_sha256"), (64,))
    ):
        raise ValueError("Checkpoint identity, complete six-rank files or consumed boundary is invalid")
    for name, entry in before_files.items():
        if (
            not isinstance(name, str)
            or Path(name).is_absolute()
            or ".." in Path(name).parts
            or not isinstance(entry, dict)
            or type(entry.get("size_bytes")) is not int
            or entry["size_bytes"] <= 0
            or not immutable_revision(entry.get("sha256"), (64,))
        ):
            raise ValueError("Checkpoint inventory contains an invalid file identity")
    phases = {}
    raw_phases = {}
    prompt_orders = {}
    for name, first, version, initial_actor in (("control", 1, 0, 4), ("resume", 4, 3, 6)):
        phase = raw[name]
        phase_binding = {**binding, "run_id": run_id if name == "control" else resume_run_id}
        config = phase["config"]
        if config.get("case_binding") != phase_binding or not isinstance(config.get("environment"), dict):
            raise ValueError("Checkpoint phase configuration is unbound or missing")
        hydra = config["configuration"]
        rollout_alias = config_value(hydra, "actor_rollout_ref.rollout.n_gpus_per_node")
        if type(rollout_alias) is not int or rollout_alias != config_value(hydra, "rollout.n_gpus_per_node"):
            raise ValueError("Checkpoint rollout topology aliases are missing or inconsistent")
        if (
            config_value(hydra, "trainer.total_training_steps") != 6
            or config_value(hydra, "trainer.critic_warmup") != 0
            or config_value(hydra, "trainer.nnodes") != nodes
            or config_value(hydra, "rollout.nnodes") != nodes
            or config_value(hydra, "trainer.n_gpus_per_node") != initial_actor
            or config_value(hydra, "rollout.n_gpus_per_node") != 8 - initial_actor
            or config_value(hydra, "actor_rollout_ref.actor.strategy") != "fsdp2"
            or config_value(hydra, "algorithm.adv_estimator") != "grpo"
            or config["environment"].get("VERL_RESIZE_VERIFY") != "1"
            or config["environment"].get("VERL_STARTUP_FUSED_FIRST_BATCH") not in (None, "0")
        ):
            raise ValueError("Checkpoint phase does not use the declared six-step FSDP2/GRPO recipe")
        if name == "control":
            if config_value(hydra, "trainer.save_freq") != 3 or config_value(hydra, "trainer.resume_mode") != "disable":
                raise ValueError("Control must periodically checkpoint during training, not just save its final step")
        elif (
            config_value(hydra, "trainer.resume_mode") != "resume_path"
            or config_value(hydra, "trainer.resume_from_path") != directory
            or config_value(hydra, "trainer.save_freq") != -1
            or config["environment"].get("VERL_CHECKPOINT_VERIFY") != "1"
            or not isinstance(config["environment"].get("VERL_CHECKPOINT_VERIFY_DIR"), str)
            or not Path(config["environment"]["VERL_CHECKPOINT_VERIFY_DIR"]).is_absolute()
            or Path(config["environment"]["VERL_CHECKPOINT_VERIFY_DIR"]).is_relative_to(directory)
        ):
            raise ValueError("Resume must restore the exact step-three checkpoint with strict state verification")
        events = phase["events"]
        if not isinstance(events, list) or not all(isinstance(event, dict) for event in events):
            raise ValueError("Checkpoint phase events are malformed")
        fits = [event for event in events if event.get("name") == "fit_begin"]
        if len(fits) != 1 or fits[0].get("actor_updates_before") != version:
            raise ValueError("Checkpoint phase has an incorrect initial actor update count")
        updates = native_training_updates(events, first, 6, version)
        native_ids = {update["event"]["run_id"] for update in updates}
        if len(native_ids) != 1 or fits[0]["run_id"] not in native_ids:
            raise ValueError("Checkpoint phase splices multiple native runs")
        transfers = native_transfer_checks(events, "checkpoint-resume", binding["profile"], checkpoint_phase=name)
        trace = phase["trace"]
        if (
            trace.get("candidate") != candidate
            or trace.get("run_id") != phase_binding["run_id"]
            or trace.get("native_run_id") != next(iter(native_ids))
            or trace.get("status") != "passed"
            or trace.get("analysis_exit_code") != 0
            or trace.get("steps_completed") != 6
            or trace.get("executed_steps") != 7 - first
            or trace.get("transitions") != [switch["layout"] for switch in transfers]
        ):
            raise ValueError("Checkpoint phase summary differs from its actual native execution")
        resources = phase["resources"]
        devices = resources.get("gpus", [])
        if (
            any(resources.get(key) != value for key, value in phase_binding.items())
            or resources.get("status") != "released"
            or resources.get("errors") != []
            or resources.get("process_scope") != "linux-subreaper"
            or resources.get("descendant_barrier") != "no-children"
            or type(resources.get("job_exit_code")) is not int
            or resources["job_exit_code"] != 0
            or resources.get("job_processes_remaining") != []
            or not isinstance(devices, list)
            or len(devices) != 8 * nodes
        ):
            raise ValueError("Checkpoint phase has incomplete job exit or resource release evidence")
        identities = set()
        for device in devices:
            identifier = physical_gpu_uuid(device["uuid"])
            if (
                identifier in identities
                or identifier != physical_gpu_uuid(device.get("observed_uuid"))
                or not isinstance(device.get("host"), str)
                or not device["host"]
                or type(device.get("baseline_mib")) is not int
                or type(device.get("final_mib")) is not int
                or not 0 <= device["final_mib"] <= device["baseline_mib"]
                or device.get("job_pids_remaining") != []
                or device.get("observed_gpu_pids_remaining") != []
            ):
                raise ValueError("Checkpoint phase did not release every observed physical GPU")
            identities.add(identifier)
        if any(not any(update["event"]["ns"] > switch["end"]["ns"] for update in updates) for switch in transfers):
            raise ValueError("Checkpoint phase lacks training after its resize")
        prompts = sorted(
            (event for event in events if event.get("name") == "dataloader_batch_consumed"),
            key=lambda event: event["step"],
        )
        if [event.get("step") for event in prompts] != list(range(first, 7)):
            raise ValueError("Checkpoint phase is missing consumed prompt boundaries")
        for prompt, update in zip(prompts, updates, strict=True):
            native_event_identity(prompt)
            if (
                prompt["run_id"] != update["event"]["run_id"]
                or prompt["source"] != update["event"]["source"]
                or prompt.get("batch") != update["batch"]
                or prompt["ns"] >= update["event"]["ns"]
                or type(prompt.get("epoch")) is not int
                or not immutable_revision(prompt.get("input_sha256"), (64,))
            ):
                raise ValueError("Prompt boundary is not linked to its actual actor update")
        prompt_orders[name] = {event["step"]: (event["epoch"], event["input_sha256"]) for event in prompts}
        phases[name] = {"native_run_id": next(iter(native_ids)), "updates": updates, "switches": transfers}
        raw_phases[name] = events
    comparable = []
    for name in ("control", "resume"):
        config = comparison_config({"hydra": raw[name]["config"]["configuration"]}, set())
        for path in (
            "trainer.n_gpus_per_node",
            "rollout.n_gpus_per_node",
            "actor_rollout_ref.rollout.n_gpus_per_node",
            "trainer.save_freq",
            "trainer.resume_mode",
            "trainer.resume_from_path",
        ):
            parent_path, key = path.rsplit(".", 1)
            parent = config_value(config["hydra"], parent_path)
            if isinstance(parent, dict):
                parent.pop(key, None)
        environment = dict(raw[name]["config"]["environment"])
        environment.pop("VERL_CHECKPOINT_VERIFY", None)
        environment.pop("VERL_CHECKPOINT_VERIFY_DIR", None)
        comparable.append((config, environment))
    if comparable[0] != comparable[1]:
        raise ValueError("Checkpoint phases differ in undeclared model/data/training settings")
    placements = [
        {(physical_gpu_uuid(device["uuid"]), device["host"]) for device in raw[name]["resources"]["gpus"]}
        for name in ("control", "resume")
    ]
    if placements[0] != placements[1]:
        raise ValueError("Control and resume did not execute on the same physical GPU placement")
    if phases["control"]["native_run_id"] == phases["resume"]["native_run_id"]:
        raise ValueError("Checkpoint resume requires a distinct native execution")
    if any(prompt_orders["control"][step] != prompt_orders["resume"][step] for step in (4, 5, 6)):
        raise ValueError("Resume skipped, repeated or changed the consumed prompt sequence")
    if prompt_orders["control"][3] != (metadata["epoch"], metadata["last_input_sha256"]):
        raise ValueError("Checkpoint metadata differs from the actual consumed step-three input")
    markers = {}
    for phase, event_name in (("control", "dataloader_checkpoint_saved"), ("resume", "dataloader_checkpoint_loaded")):
        matches = [event for event in raw_phases[phase] if event.get("name") == event_name and event.get("step") == 3]
        if len(matches) != 1:
            raise ValueError("Checkpoint save/load boundary is missing or duplicated")
        event = matches[0]
        native_event_identity(event)
        if (
            event["run_id"] != phases[phase]["native_run_id"]
            or event.get("data_sha256") != metadata["data_sha256"]
            or event.get("input_sha256") != metadata["last_input_sha256"]
            or event.get("epoch") != metadata["epoch"]
            or event.get("actor_updates_completed") != 3
            or event.get("boundary") != "after_consumed_batch"
            or event.get("pending_rollout") != "regenerate_after_resume"
        ):
            raise ValueError("Native checkpoint boundary differs from the exact restored input")
        markers[phase] = event
    control_updates = phases["control"]["updates"]
    if not control_updates[2]["event"]["ns"] < markers["control"]["ns"] < control_updates[3]["event"]["ns"]:
        raise ValueError("Checkpoint was not saved between the third and fourth completed updates")
    if markers["resume"]["ns"] >= phases["resume"]["updates"][0]["event"]["ns"]:
        raise ValueError("Checkpoint load is not before resumed training")
    records = raw["rank_loads"]
    if (
        not isinstance(records, list)
        or len(records) != actor_world
        or not all(isinstance(record, dict) for record in records)
        or {record.get("rank") for record in records} != set(range(actor_world))
    ):
        raise ValueError("Strict checkpoint verification requires every actor rank")
    components = {"model", "optimizer", "lr_scheduler", "rng"}
    for record in records:
        if (
            record.get("case_binding") != {**binding, "run_id": resume_run_id}
            or record.get("checkpoint") != str(Path(directory) / "actor")
            or type(record.get("rank")) is not int
            or type(record.get("world_size")) is not int
            or record["world_size"] != actor_world
            or record.get("status") != "verified"
            or set(record.get("components", {})) != components
        ):
            raise ValueError("Rank checkpoint state belongs to another checkpoint or run")
        for component, signature in record["components"].items():
            if (
                signature.get("algorithm") != "sha256-full-local-state-v1"
                or not immutable_revision(signature.get("sha256"), (64,))
                or any(
                    type(signature.get(key)) is not int or signature[key] < 0
                    for key in ("tensors", "tensor_elements", "tensor_bytes", "arrays", "scalars")
                )
                or component in {"model", "optimizer"}
                and min(signature["tensors"], signature["tensor_bytes"]) <= 0
                or component == "lr_scheduler"
                and signature["scalars"] <= 1
                or component == "rng"
                and (signature["tensors"] < 2 or signature["arrays"] < 1)
            ):
                raise ValueError("Checkpoint component lacks full local-state signature evidence")
    return {
        "candidate": candidate,
        "run_id": run_id,
        "checkpoint": directory,
        "checkpoint_step": 3,
        "resume_run_id": resume_run_id,
        "phases": phases,
        "prompt_sequence": [
            {"step": step, "epoch": prompt_orders["resume"][step][0], "input_sha256": prompt_orders["resume"][step][1]}
            for step in (4, 5, 6)
        ],
        "verified_ranks": list(range(actor_world)),
        "verified_components": sorted(components),
        "scope": "Control and resumed executions verified separately; not bitwise-identical rollout trajectories",
    }


def freeze_checkpoint(args):
    """Observe a newly produced, bound step-three checkpoint without loading or changing it."""
    candidate, current = load(args.candidate), identity()
    check_candidate(candidate, current)
    if args.profile != "h20-8" or uuid.UUID(args.run_id).hex != args.run_id:
        raise ValueError("Checkpoint input collection requires the single-node profile and a canonical run ID")
    binding = {"candidate": candidate, "run_id": args.run_id, "case": "checkpoint-resume", "profile": args.profile}
    checkpoint = Path(args.checkpoint)
    output = Path(args.output)
    if not checkpoint.is_absolute() or checkpoint.is_symlink() or checkpoint.name != "global_step_3":
        raise ValueError("Select the explicit regular step-three checkpoint directory")
    if (
        not output.is_absolute()
        or output.exists()
        or output.is_symlink()
        or output.resolve().is_relative_to(checkpoint.resolve())
    ):
        raise ValueError("Checkpoint observation requires a fresh output outside its inputs")
    metadata_path = checkpoint / "drv1-dataloader.json"
    if metadata_path.is_symlink():
        raise ValueError("Checkpoint metadata cannot be an artifact symlink")
    metadata_text = metadata_path.read_bytes().decode("utf-8")
    metadata = decode_object(metadata_text)
    if metadata.get("case_binding") != binding or metadata.get("global_step") != 3:
        raise ValueError("Checkpoint has no matching consumed-boundary candidate provenance")
    inventory, directories = input_model_inventory(checkpoint)
    files, signatures = {}, {}
    for path in inventory:
        if path.is_symlink():
            raise ValueError("Checkpoint shards and metadata must be regular files")
        content, signature = hash_input_file(path)
        files[path.relative_to(checkpoint).as_posix()] = content
        signatures[path] = signature
    if (
        input_model_inventory(checkpoint) != (inventory, directories)
        or any(input_path_signature(path) != signature for path, signature in signatures.items())
        or hashlib.sha256(metadata_text.encode()).hexdigest() != files["drv1-dataloader.json"]["sha256"]
    ):
        raise ValueError("Checkpoint changed while its inputs were collected")
    required = {"data.pt", "drv1-dataloader.json"} | {
        f"actor/{component}_world_size_6_rank_{rank}.pt"
        for component in ("model", "optim", "extra_state")
        for rank in range(6)
    }
    if not required <= files.keys() or metadata.get("data_sha256") != files["data.pt"]["sha256"]:
        raise ValueError("Checkpoint does not contain all matching six-rank state inputs")
    result = {
        "schema": SCHEMA,
        "kind": "checkpoint-inputs",
        "case_binding": binding,
        "verifier_sha256": tool_digest(),
        "path": str(checkpoint),
        "files": files,
        "metadata": metadata,
        "metadata_text": metadata_text,
        "scope": "Checkpoint input bytes only; restoration and continued training remain separate evidence",
    }
    if args.reference:
        reference_path = Path(args.reference)
        if not reference_path.is_absolute() or not reference_path.is_file() or reference_path.is_symlink():
            raise ValueError("Checkpoint reference must be an absolute regular artifact")
        reference_digest = digest(reference_path)
        reference = load(reference_path)
        fields = ("schema", "kind", "case_binding", "verifier_sha256", "path", "files", "metadata", "metadata_text")
        if any(reference.get(field) != result[field] for field in fields):
            raise ValueError("Checkpoint inputs differ from the original observation")
        if digest(reference_path) != reference_digest:
            raise ValueError("Checkpoint reference changed during collection")
        result["reference_sha256"] = reference_digest
    if identity() != current:
        raise ValueError("Candidate changed during checkpoint input collection")
    save(output, result)
    print(json.dumps({"manifest": str(output), "sha256": digest(output), "scope": result["scope"]}))
    return 0


def collect_checkpoint_resume(args):
    """Collect the real control/resume relationship; do not invent a complete case or an operator review."""
    candidate, current = load(args.candidate), identity()
    check_candidate(candidate, current)
    if args.profile != "h20-8":
        raise ValueError("This checkpoint collector does not claim multi-node or other hardware support")
    binding = {"candidate": candidate, "run_id": args.run_id, "case": "checkpoint-resume", "profile": args.profile}
    resume_binding = {**binding, "run_id": args.resume_run_id}
    before, after = load(args.checkpoint_before), load(args.checkpoint_after)
    if (
        before.get("kind") != "checkpoint-inputs"
        or before.get("case_binding") != binding
        or before.get("verifier_sha256") != tool_digest()
        or after.get("reference_sha256") != digest(args.checkpoint_before)
        or any(
            before.get(field) != after.get(field)
            for field in (
                "schema",
                "kind",
                "case_binding",
                "verifier_sha256",
                "path",
                "files",
                "metadata",
                "metadata_text",
            )
        )
    ):
        raise ValueError("Checkpoint input observations are missing, changed or unbound")
    control = read_native_export(args.control, binding)
    resumed = read_native_export(args.resume, resume_binding)
    records_directory = Path(args.loads).resolve(strict=True)
    if resumed["config"]["environment"].get("VERL_CHECKPOINT_VERIFY_DIR") != str(records_directory):
        raise ValueError("Load records do not come from the directory captured by the actual resume driver")
    record_files = sorted(records_directory.glob("checkpoint-load-*.json"))
    if len(record_files) != 6 or any(path.is_symlink() for path in record_files):
        raise ValueError("Exactly six regular actor checkpoint load records are required")
    checkpoint_id = hashlib.sha256(str(Path(before["path"]) / "actor").encode()).hexdigest()
    if {path.name for path in record_files} != {f"checkpoint-load-{checkpoint_id}-{rank}.json" for rank in range(6)}:
        raise ValueError("Load record filenames do not identify this exact checkpoint and rank set")
    raw = {
        "case_binding": binding,
        "resume_run_id": args.resume_run_id,
        "checkpoint": {
            "path": before["path"],
            "files_before": before["files"],
            "files_after": after["files"],
            "metadata": before["metadata"],
            "metadata_text": before["metadata_text"],
        },
        "control": {key: control[key] for key in ("events", "config", "trace")},
        "resume": {key: resumed[key] for key in ("events", "config", "trace")},
        "rank_loads": [load(path) for path in record_files],
    }
    for phase, directory in (("control", args.control_resources), ("resume", args.resume_resources)):
        directory = Path(directory)
        resources = load(directory / "resources.json")
        if not artifact_valid(
            directory, resources.get("job_log"), resources.get("job_log_sha256")
        ) or not artifact_valid(directory, resources.get("sampling_log"), resources.get("sampling_sha256")):
            raise ValueError("Checkpoint phase resource logs are missing or modified")
        raw[phase]["resources"] = resources
    observations = checkpoint_resume_observations(raw, binding)
    if identity() != current:
        raise ValueError("Candidate changed during checkpoint resume collection")
    out = output_dir(args.output)
    for phase, source in (("control", Path(args.control)), ("resume", Path(args.resume))):
        for name in ("trace.json", "trace-native.tar", "analysis.log", "collection.json"):
            copy_evidence(source / name, out / (phase + "-" + name))
        if (
            load(out / (phase + "-trace.json")) != raw[phase]["trace"]
            or digest(out / (phase + "-trace-native.tar")) != raw[phase]["trace"].get("sha256")
            or digest(out / (phase + "-analysis.log")) != raw[phase]["trace"].get("analysis_sha256")
        ):
            raise ValueError("Native phase artifacts changed after validation")
    for phase, directory in (("control", args.control_resources), ("resume", args.resume_resources)):
        directory = Path(directory)
        resources = raw[phase]["resources"]
        for name in ("resources.json", resources["job_log"], resources["sampling_log"]):
            copy_evidence(directory / name, out / (phase + "-" + name))
        if (
            load(out / (phase + "-resources.json")) != resources
            or digest(out / (phase + "-" + resources["job_log"])) != resources["job_log_sha256"]
            or digest(out / (phase + "-" + resources["sampling_log"])) != resources["sampling_sha256"]
        ):
            raise ValueError("Phase resource evidence changed after validation")
    copy_evidence(args.checkpoint_before, out / "checkpoint-before.json")
    copy_evidence(args.checkpoint_after, out / "checkpoint-after.json")
    for path in record_files:
        copy_evidence(path, out / path.name)
    if [load(out / path.name) for path in record_files] != raw["rank_loads"]:
        raise ValueError("Rank state records changed after validation")
    save(out / "checkpoint-native.json", raw)
    save(
        out / "checkpoint-resume.json",
        {
            **observations,
            "log": "checkpoint-native.json",
            "sha256": digest(out / "checkpoint-native.json"),
            "artifacts": {path.name: digest(path) for path in out.iterdir() if path.is_file()},
        },
    )
    print(
        json.dumps(
            {"evidence": str(out / "checkpoint-resume.json"), "status": "collected", "scope": observations["scope"]}
        )
    )
    return 0


def read_checkpoint_bundle(directory, binding):
    """Recheck retained phase/rank artifacts rather than trusting an embedded checkpoint summary."""
    directory = Path(directory)
    proof = load(directory / "checkpoint-resume.json")
    artifacts = proof.get("artifacts")
    if not isinstance(artifacts, dict) or not artifacts:
        raise ValueError("Checkpoint proof must retain its original artifact inventory")
    required = {"checkpoint-native.json", "checkpoint-before.json", "checkpoint-after.json"} | {
        phase + "-" + name
        for phase in ("control", "resume")
        for name in ("collection.json", "trace.json", "trace-native.tar", "analysis.log", "resources.json")
    }
    if not required <= artifacts.keys():
        raise ValueError("Checkpoint proof omits required original artifacts")
    if any(not artifact_valid(directory, name, checksum) for name, checksum in artifacts.items()):
        raise ValueError("Checkpoint proof artifact is missing or modified")
    if proof.get("log") != "checkpoint-native.json" or not artifact_valid(directory, proof["log"], proof.get("sha256")):
        raise ValueError("Checkpoint proof has no valid native source")
    raw = load(directory / proof["log"])
    observations = checkpoint_resume_observations(raw, binding)
    if any(proof.get(key) != value for key, value in observations.items()):
        raise ValueError("Checkpoint summary differs from its original observations")
    before = load(directory / "checkpoint-before.json")
    after = load(directory / "checkpoint-after.json")
    if (
        before.get("schema") != SCHEMA
        or before.get("kind") != "checkpoint-inputs"
        or before.get("case_binding") != binding
        or before.get("verifier_sha256") != tool_digest()
        or before.get("path") != raw["checkpoint"]["path"]
        or before.get("files") != raw["checkpoint"]["files_before"]
        or before.get("metadata") != raw["checkpoint"]["metadata"]
        or before.get("metadata_text") != raw["checkpoint"]["metadata_text"]
        or after.get("reference_sha256") != digest(directory / "checkpoint-before.json")
        or any(
            before.get(key) != after.get(key)
            for key in (
                "schema",
                "kind",
                "case_binding",
                "verifier_sha256",
                "path",
                "files",
                "metadata",
                "metadata_text",
            )
        )
    ):
        raise ValueError("Checkpoint input manifests do not match the retained proof")
    for phase in ("control", "resume"):
        record = raw[phase]
        phase_binding = {**binding, "run_id": binding["run_id"] if phase == "control" else raw["resume_run_id"]}
        prefix = phase + "-"
        collection_name = prefix + "collection.json"
        trace_name = prefix + "trace.json"
        archive_name = prefix + "trace-native.tar"
        analysis_name = prefix + "analysis.log"
        resource_name = prefix + "resources.json"
        required.update((collection_name, trace_name, archive_name, analysis_name, resource_name))
        collection = load(directory / collection_name)
        trace = load(directory / trace_name)
        resources = load(directory / resource_name)
        if (
            collection.get("case_binding") != phase_binding
            or collection.get("status") != "collected"
            or collection.get("verifier_sha256") != tool_digest()
            or trace != record["trace"]
            or trace.get("sha256") != digest(directory / archive_name)
            or trace.get("analysis_sha256") != digest(directory / analysis_name)
            or trace.get("analyzer_sha256") != {name: digest(Path(name)) for name in ANALYZER_FILES}
            or resources != record["resources"]
        ):
            raise ValueError("Checkpoint phase artifacts do not match their bound observations")
        expected_files = collection.get("source_sha256")
        if (
            not isinstance(expected_files, dict)
            or not {"host-clock.json", "resolved-config.json"} < expected_files.keys()
            or any(
                name not in {"host-clock.json", "resolved-config.json"}
                and not (name.startswith("events-") and name.endswith(".jsonl") and Path(name).name == name)
                for name in expected_files
            )
        ):
            raise ValueError("Checkpoint phase has an invalid native file inventory")
        contents = {}
        with tarfile.open(directory / archive_name) as archive:
            members = archive.getmembers()
            if len(members) != len(expected_files) or {member.name for member in members} != set(expected_files):
                raise ValueError("Checkpoint phase archive has a different native inventory")
            for member in members:
                if not member.isfile():
                    raise ValueError("Checkpoint phase archive must contain only regular producer files")
                with archive.extractfile(member) as stream:
                    payload = stream.read()
                if hashlib.sha256(payload).hexdigest() != expected_files[member.name]:
                    raise ValueError("Checkpoint phase archive differs from the analyzed bytes")
                contents[member.name] = payload
        clock = decode_object(contents["host-clock.json"])
        config = decode_object(contents["resolved-config.json"])
        events = [
            decode_object(line)
            for name in sorted(contents)
            if name.startswith("events-")
            for line in contents[name].splitlines()
        ]
        if (
            clock.get("case_binding") != phase_binding
            or clock.get("run_id") != trace["native_run_id"]
            or config != record["config"]
            or events != record["events"]
        ):
            raise ValueError("Checkpoint phase source JSON differs from its actual native archive")
        for key, checksum_key in (("job_log", "job_log_sha256"), ("sampling_log", "sampling_sha256")):
            name = resources.get(key)
            if not isinstance(name, str) or not name or Path(name).name != name or name in (".", ".."):
                raise ValueError("Checkpoint resource log is not a direct artifact")
            required.add(prefix + name)
            if prefix + name not in artifacts:
                raise ValueError("Checkpoint proof omits an original resource log")
            if not artifact_valid(directory, prefix + name, resources.get(checksum_key)):
                raise ValueError("Checkpoint phase resource log is missing or modified")
    checkpoint_id = hashlib.sha256(str(Path(raw["checkpoint"]["path"]) / "actor").encode()).hexdigest()
    for record in raw["rank_loads"]:
        name = f"checkpoint-load-{checkpoint_id}-{record['rank']}.json"
        required.add(name)
        if name not in artifacts:
            raise ValueError("Checkpoint proof omits an original rank record")
        if load(directory / name) != record:
            raise ValueError("Checkpoint rank summary differs from its original load record")
    if not required <= artifacts.keys():
        raise ValueError("Checkpoint proof omits required original artifacts")
    return raw, proof


def assemble_checkpoint_case(args):
    """Finish a checkpoint case from validated control/resume evidence, without running or approving it."""
    if args.profile != "h20-8" or Path(args.output).name != "checkpoint-resume":
        raise ValueError("Checkpoint case assembly requires h20-8 and a fresh checkpoint-resume directory")
    candidate, current = load(args.candidate), identity()
    check_candidate(candidate, current)
    probe = load(args.probe)
    errors = probe_errors(probe, candidate, args.profile)
    if errors:
        raise ValueError("; ".join(errors))
    binding = {"candidate": candidate, "run_id": args.run_id, "case": "checkpoint-resume", "profile": args.profile}
    source = Path(args.proof).resolve(strict=True)
    raw, proof = read_checkpoint_bundle(source, binding)
    out = output_dir(args.output)
    for name in proof["artifacts"]:
        copy_evidence(source / name, out / name)
    copy_evidence(source / "checkpoint-resume.json", out / "checkpoint-resume.json")
    control = raw["control"]
    for original, alias in (
        ("control-trace.json", "trace.json"),
        ("control-trace-native.tar", "trace-native.tar"),
        ("control-analysis.log", "analysis.log"),
        ("control-resources.json", "resources.json"),
        ("control-" + control["resources"]["job_log"], control["resources"]["job_log"]),
        ("control-" + control["resources"]["sampling_log"], control["resources"]["sampling_log"]),
    ):
        copy_evidence(out / original, out / alias)
    for original, name in (
        (args.inputs_before, "inputs-before.json"),
        (args.inputs_after, "inputs-after.json"),
        (args.environment_before, "environment-before.json"),
        (args.environment_after, "environment-after.json"),
    ):
        copy_evidence(original, out / name)
    inputs = observation_pair(out / "inputs-before.json", out / "inputs-after.json", "input-manifest")
    environment = observation_pair(
        out / "environment-before.json", out / "environment-after.json", "environment-observation"
    )
    config = assembled_configuration(control["config"], inputs, environment, "checkpoint-resume", binding)
    if {physical_gpu_uuid(device["uuid"]) for device in environment["snapshot"]["driver_devices"]} != {
        physical_gpu_uuid(rank["uuid"]) for rank in probe["ranks"]
    }:
        raise ValueError("Checkpoint environment and probe use different physical GPUs")
    updates = [event for event in control["events"] if event.get("name") == "actor_update_end"]
    transfers = [
        event
        for event in control["events"]
        if event.get("name") in {"resize_switch_begin", "resize_switch_end", "resize_state_check"}
    ]
    save(out / "resolved-config.json", config)
    save(out / "native-config.json", control["config"])
    save(out / "native-training.json", {"case_binding": binding, "updates": updates})
    save(
        out / "native-state.json",
        {
            "case_binding": binding,
            "events": transfers,
            "checks": [event for event in transfers if event["name"] == "resize_state_check"],
        },
    )
    save(
        out / "training.json",
        {
            "candidate": candidate,
            "run_id": args.run_id,
            "updates": proof["phases"]["control"]["updates"],
            "log": "native-training.json",
            "sha256": digest(out / "native-training.json"),
        },
    )
    save(
        out / "state.json",
        {
            "candidate": candidate,
            "run_id": args.run_id,
            "status": "passed",
            "comparison": "gpu_direct_transfer",
            "components": ["model", "optimizer", "scheduler"],
            "switches": proof["phases"]["control"]["switches"],
            "log": "native-state.json",
            "sha256": digest(out / "native-state.json"),
        },
    )
    save(
        out / "case.json",
        {
            "schema": SCHEMA,
            **binding,
            **{key: config[key] for key in ("model_revision", "data_revision", "environment_id")},
            "steps_completed": 6,
            "phase_executed_updates": {"control": 6, "resume": 3},
            "transitions": expected_transitions(args.profile),
            "startup_transition": None,
            "artifacts": {path.name: digest(path) for path in out.iterdir() if path.is_file()},
        },
    )
    check = {
        "case": "checkpoint-resume",
        "run_id": args.run_id,
        "exit_code": 0,
        "case_sha256": digest(out / "case.json"),
    }
    errors = case_errors(check, candidate, args.profile, out.parent, {}, probe, require_review=False)
    if identity() != current:
        errors.append("Candidate changed during checkpoint assembly")
    save(out / "assembly.json", {"status": "failed" if errors else "assembled", "errors": errors})
    if errors:
        raise ValueError("; ".join(errors))
    print(
        json.dumps(
            {"case": str(out / "case.json"), "status": "assembled", "scope": "Independent review remains required"}
        )
    )
    return 0


def failure_observations(raw, binding, job_text):
    """Link a controlled precheck receipt, valid prefix, real error and unchanged layout."""
    if binding["case"] != "failure-cleanup" or raw.get("case_binding") != binding:
        raise ValueError("Failure evidence has a different case binding")
    fault, prefix, clock, events = raw["fault"], raw["prefix"], raw["clock"], raw["events"]
    world = 8 * PROFILES[binding["profile"]][1]
    marker = f"DRV1_RESIZE_PRECHECK_FAULT:{binding['run_id']}:rank0"
    if (
        fault.get("schema") != 1
        or fault.get("scope") != "candidate"
        or fault.get("case_binding") != binding
        or fault.get("run_id") != binding["run_id"]
        or fault.get("rank") != 0
        or fault.get("world_size") != world
        or fault.get("old_ranks") != list(range(world // 2))
        or fault.get("new_ranks") != list(range(3 * world // 4))
        or fault.get("injection_point") != "precheck-before-target-build"
        or fault.get("error_type") != "RuntimeError"
        or fault.get("message") != marker
        or fault.get("boot_id") != clock.get("boot_id")
        or fault.get("time_namespace") != clock.get("time_namespace")
        or clock.get("case_binding") != binding
        or prefix.get("status") != "expected_failure"
        or prefix.get("case_binding") != binding
        or prefix.get("native_run_id") != clock.get("run_id")
        or prefix.get("completed_steps") != [1]
        or prefix.get("completed_actor_updates") != [1, 2]
        or prefix.get("failed_step") != 2
        or prefix.get("failed_transition") != [world // 2, world // 2, 3 * world // 4, world // 4]
        or prefix.get("fault_marker") != marker
    ):
        raise ValueError("Failure is not the declared, clock-comparable precheck injection")
    text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", job_text)
    if re.search(r"RuntimeError:\s*" + re.escape(marker), text) is None:
        raise ValueError("The original injected RuntimeError is absent from the actual job error")
    updates = native_training_updates(events, 1, 2, 0, require_nonzero=False)
    switches = [event for event in events if event.get("name") == "resize_switch_begin"]
    proposals = [event for event in events if event.get("name") == "resize_proposal"]
    if (
        len(switches) != 1
        or len(proposals) != 1
        or switches[0].get("step") != 2
        or proposals[0].get("step") != 2
        or proposals[0].get("decision") != "accepted"
        or [proposals[0].get("target_actor"), proposals[0].get("target_rollout")] != [3 * world // 4, world // 4]
        or not updates[-1]["event"]["ns"] <= proposals[0]["ns"] <= switches[0]["ns"]
        or switches[0]["ns"] < updates[-1]["event"]["ns"]
        or switches[0]["ns"] > fault["monotonic_ns"]
        or any(
            event.get("name") in {"resize_switch_end", "resize_state_check", "training_complete"} for event in events
        )
        or raw.get("disk_checkpoint_entries") != []
    ):
        raise ValueError("Failure evidence reports an unexpected transfer, commit or disk checkpoint")
    complete = [event for event in events if event.get("name") == "sync_outer_end"]
    sync_ids = {event["sync_id"] for event in complete}
    if (
        len(complete) != len(sync_ids)
        or set(prefix.get("completed_sync_ids", [])) != sync_ids
        or any(event["ns"] >= switches[0]["ns"] or event.get("status") != "ok" for event in complete)
    ):
        raise ValueError("Successful weight publication is missing, duplicated or after the failed resize")
    starts = {event["sync_id"]: event for event in events if event.get("name") == "sync_outer_begin"}
    observed = set()
    applied = set()
    for event in raw["weight_records"]:
        if event.get("event") not in {"weight_apply_complete", "receive_apply_complete", "weight_sync_complete"}:
            continue
        sync_id = event.get("sync_id")
        if sync_id not in sync_ids or event.get("weight_version") != starts[sync_id].get("weight_version"):
            raise ValueError("Weight records publish an unvalidated sync or version after the failure boundary")
        if event["event"] == "weight_apply_complete":
            identity = (
                sync_id,
                event.get("process_incarnation"),
                physical_gpu_uuid(event.get("inference_device_uuid")),
            )
            if identity in applied or not isinstance(identity[1], str) or not identity[1]:
                raise ValueError("Weight application evidence is duplicated or lacks process identity")
            applied.add(identity)
            models = event.get("loaded_models")
            if (
                not isinstance(models, list)
                or not models
                or any(
                    not isinstance(model, dict)
                    or model.get("proof_strength") not in {"full-small", "sampled-match"}
                    or type(model.get("exact_compare_count")) is not int
                    or model["exact_compare_count"] <= 0
                    for model in models
                )
            ):
                raise ValueError("Pre-fault weight application lacks actual comparison observations")
            observed.add(sync_id)
    if observed != sync_ids:
        raise ValueError("Missing pre-fault weight observations cannot be treated as no publication")
    for sync_id in sync_ids:
        devices = [device for publication, _process, device in applied if publication == sync_id]
        if len(devices) != world // 2 or len(set(devices)) != len(devices):
            raise ValueError("Every pre-fault sync must observe each physical rollout GPU exactly once")
    return {
        "candidate": binding["candidate"],
        "run_id": binding["run_id"],
        "status": "expected_failure",
        "fault_marker": marker,
        "failed_step": 2,
        "completed_steps": 1,
        "completed_actor_updates": updates,
        "layout_committed": False,
        "validated_sync_ids": sorted(sync_ids),
        "scope": (
            "Precheck interruption and causal publication evidence; not successful training or full rollout equality"
        ),
    }


def read_failure_bundle(directory, binding, probe):
    """Rebuild a controlled failure from its retained producer, fault and weight files."""
    directory = Path(directory)
    proof = load(directory / "failure.json")
    artifacts = proof.get("artifacts")
    required = {
        "failure-native.json",
        "fault.json",
        "failure-prefix.json",
        "native-source.json",
        "trace-native.tar",
        "analysis.log",
        "resources.json",
    }
    if not isinstance(artifacts, dict) or not required <= artifacts.keys():
        raise ValueError("Failure proof omits required original artifacts")
    if any(not artifact_valid(directory, name, checksum) for name, checksum in artifacts.items()):
        raise ValueError("Failure proof artifact is missing or modified")
    if proof.get("log") != "failure-native.json" or proof.get("sha256") != artifacts["failure-native.json"]:
        raise ValueError("Failure proof has no valid native source")
    raw = load(directory / proof["log"])
    source = load(directory / "native-source.json")
    expected_files = source.get("source_sha256")
    if (
        source.get("case_binding") != binding
        or source.get("verifier_sha256") != tool_digest()
        or not isinstance(expected_files, dict)
        or not {"host-clock.json", "resolved-config.json"} < expected_files.keys()
        or any(
            name not in {"host-clock.json", "resolved-config.json"}
            and not (name.startswith("events-") and name.endswith(".jsonl") and Path(name).name == name)
            for name in expected_files
        )
    ):
        raise ValueError("Failure proof has an invalid native file inventory")
    contents = {}
    with tarfile.open(directory / "trace-native.tar") as archive:
        members = archive.getmembers()
        if len(members) != len(expected_files) or {member.name for member in members} != set(expected_files):
            raise ValueError("Failure archive has a different native inventory")
        for member in members:
            if not member.isfile():
                raise ValueError("Failure archive must contain only regular producer files")
            with archive.extractfile(member) as stream:
                payload = stream.read()
            if hashlib.sha256(payload).hexdigest() != expected_files[member.name]:
                raise ValueError("Failure archive differs from the analyzed bytes")
            contents[member.name] = payload
    events = [
        decode_object(line)
        for name in sorted(contents)
        if name.startswith("events-")
        for line in contents[name].splitlines()
    ]
    if (
        decode_object(contents["host-clock.json"]) != raw["clock"]
        or decode_object(contents["resolved-config.json"]) != raw["config"]
        or events != raw["events"]
        or load(directory / "fault.json") != raw["fault"]
        or load(directory / "failure-prefix.json") != raw["prefix"]
    ):
        raise ValueError("Failure observations differ from their original producer files")
    snapshots = [event for event in events if event.get("name") == "driver_config"]
    if (
        len(snapshots) != 1
        or snapshots[0].get("source") != raw["clock"].get("source")
        or snapshots[0].get("sha256") != expected_files["resolved-config.json"]
        or raw["config"].get("case_binding") != binding
    ):
        raise ValueError("Failure configuration is not bound to the actual driver")
    weights = proof.get("weight_files")
    if (
        not isinstance(weights, list)
        or not weights
        or weights != sorted(set(weights))
        or any(
            not name.startswith("observed-weight-sync-") or not name.endswith(".jsonl") or name not in artifacts
            for name in weights
        )
        or set(weights) != {name for name in artifacts if name.startswith("observed-weight-sync-")}
    ):
        raise ValueError("Failure proof omits its original weight inventory")
    records = [decode_object(line) for name in weights for line in (directory / name).read_text().splitlines()]
    devices = {physical_gpu_uuid(rank["uuid"]) for rank in probe["ranks"]}
    if records != raw["weight_records"] or any(
        physical_gpu_uuid(record.get("inference_device_uuid")) not in devices
        for record in records
        if record.get("event") == "weight_apply_complete"
    ):
        raise ValueError("Failure weights differ from the original records or probed physical GPUs")
    resources = load(directory / "resources.json")
    for key, checksum_key in (("job_log", "job_log_sha256"), ("sampling_log", "sampling_sha256")):
        name = resources.get(key)
        if name not in artifacts or not artifact_valid(directory, name, resources.get(checksum_key)):
            raise ValueError("Failure proof omits an original resource log")
    observations = failure_observations(raw, binding, (directory / resources["job_log"]).read_text())
    if (
        any(proof.get(key) != value for key, value in observations.items())
        or "expected one training_complete; found 0" not in (directory / "analysis.log").read_text()
    ):
        raise ValueError("Failure summary differs from its actual observations")
    return raw, observations


def assemble_failure_case(args):
    """Keep the expected nonzero training result separate from strict evidence collection."""
    if args.profile != "h20-8" or Path(args.output).name != "failure-cleanup":
        raise ValueError("Failure assembly requires h20-8 and a fresh failure-cleanup directory")
    candidate, current = load(args.candidate), identity()
    check_candidate(candidate, current)
    probe = load(args.probe)
    errors = probe_errors(probe, candidate, args.profile)
    if errors:
        raise ValueError("; ".join(errors))
    binding = {"candidate": candidate, "run_id": args.run_id, "case": "failure-cleanup", "profile": args.profile}
    original = Path(args.directory).resolve(strict=True)
    clock = load(original / "host-clock.json")
    if clock.get("case_binding") != binding or any(original.glob("*.partial")):
        raise ValueError("Failure native trace is unbound or still contains unpublished chunks")
    files = [original / "host-clock.json", original / "resolved-config.json", *sorted(original.glob("events-*.jsonl"))]
    if len(files) < 3 or any(not path.is_file() or path.is_symlink() for path in files):
        raise ValueError("Failure native trace requires regular clock, configuration and event files")
    out = output_dir(args.output)
    native = out / "native"
    native.mkdir()
    hashes = {path.name: copy_evidence(path, native / path.name) for path in files}
    copy_evidence(args.fault, out / "fault.json")
    fault = load(out / "fault.json")
    if Path(args.fault).name != f"resize-fault-{args.run_id}-rank0.json" or fault.get("record_dir") != str(
        Path(args.fault).resolve().parent
    ):
        raise ValueError("Fault receipt did not come from its declared fresh record directory")
    analyzer = str(Path("scripts/analyze_unified_trace.py").resolve())
    prefix_check = run_command(
        [sys.executable, analyzer, str(native), "--failure-prefix", str(out / "fault.json")],
        out / "failure-prefix.json",
        180,
    )
    if prefix_check["exit_code"] != 0:
        raise ValueError("Failure prefix has invalid structure, lineage or fault provenance")
    analysis = run_command([sys.executable, analyzer, str(native)], out / "analysis.log", 180)
    if (
        analysis["exit_code"] != 1
        or "expected one training_complete; found 0" not in (out / "analysis.log").read_text()
    ):
        raise ValueError("Normal analyzer did not report the expected interrupted training outcome")
    resources_dir = Path(args.resources).resolve(strict=True)
    resources = load(resources_dir / "resources.json")
    if resources.get("job_exit_code") != 1 or resources.get("status") != "released":
        raise ValueError("The controlled failure must exit one without timing out and release its resources")
    copy_evidence(resources_dir / "resources.json", out / "resources.json")
    for name, checksum in (
        (resources.get("job_log"), resources.get("job_log_sha256")),
        (resources.get("sampling_log"), resources.get("sampling_sha256")),
    ):
        if not artifact_valid(resources_dir, name, checksum):
            raise ValueError("Failure resource or job log is missing")
        copy_evidence(resources_dir / name, out / name)
    for source, name in (
        (args.inputs_before, "inputs-before.json"),
        (args.inputs_after, "inputs-after.json"),
        (args.environment_before, "environment-before.json"),
        (args.environment_after, "environment-after.json"),
    ):
        copy_evidence(source, out / name)
    inputs = observation_pair(out / "inputs-before.json", out / "inputs-after.json", "input-manifest")
    environment = observation_pair(
        out / "environment-before.json", out / "environment-after.json", "environment-observation"
    )
    native_config = load(native / "resolved-config.json")
    config = assembled_configuration(native_config, inputs, environment, "failure-cleanup", binding)
    weights_dir = Path(args.weights).resolve(strict=True)
    training_dir = Path(args.training_directory).resolve(strict=True)
    if (
        config["record_weight_sync"] is not True
        or config_value(config["hydra"], "actor_rollout_ref.rollout.checkpoint_engine.weight_sync_record_dir")
        != str(weights_dir)
        or config_value(config["hydra"], "trainer.default_local_dir") != str(training_dir)
        or config_value(config["hydra"], "trainer.save_freq") != -1
        or original != training_dir / "unified-trace" / clock["run_id"]
    ):
        raise ValueError("Failure inputs do not match actual driver recording/output configuration")
    weight_files = sorted(weights_dir.glob("weight-sync-*.jsonl"))
    if not weight_files:
        raise ValueError("Failure case requires real weight observation files")
    records = []
    weight_hashes = {}
    for path in weight_files:
        name = "observed-" + path.name
        weight_hashes[path.name] = copy_evidence(path, out / name)
        records.extend(decode_object(line) for line in (out / name).read_text().splitlines())
    events = [
        decode_object(line) for path in sorted(native.glob("events-*.jsonl")) for line in path.read_text().splitlines()
    ]
    raw = {
        "case_binding": binding,
        "clock": clock,
        "config": native_config,
        "fault": fault,
        "prefix": load(out / "failure-prefix.json"),
        "events": events,
        "weight_records": records,
        "disk_checkpoint_entries": [path.name for path in training_dir.glob("global_step_*")],
    }
    observations = failure_observations(raw, binding, (out / resources["job_log"]).read_text())
    with tarfile.open(out / "trace-native.tar", "x") as archive:
        for path in sorted(native.iterdir()):
            archive.add(path, arcname=path.name, recursive=False)
    save(out / "failure-native.json", raw)
    save(
        out / "native-source.json",
        {"case_binding": binding, "source_sha256": hashes, "verifier_sha256": tool_digest()},
    )
    save(
        out / "failure.json",
        {
            **observations,
            "log": "failure-native.json",
            "sha256": digest(out / "failure-native.json"),
            "weight_files": sorted("observed-" + name for name in weight_hashes),
            "artifacts": {path.name: digest(path) for path in out.iterdir() if path.is_file()},
        },
    )
    save(out / "resolved-config.json", config)
    save(
        out / "trace.json",
        {
            "candidate": candidate,
            "run_id": args.run_id,
            "native_run_id": clock["run_id"],
            "status": "expected_failure",
            "analysis_exit_code": 1,
            "steps_completed": 1,
            "transitions": [],
            "failure_injected": True,
            "failure_stage": "resize",
            "error_type": "RuntimeError",
            "log": "trace-native.tar",
            "sha256": digest(out / "trace-native.tar"),
            "analysis_log": "analysis.log",
            "analysis_sha256": digest(out / "analysis.log"),
            "analyzer_sha256": {name: digest(Path(name)) for name in ANALYZER_FILES},
        },
    )
    save(
        out / "state.json",
        {
            "candidate": candidate,
            "run_id": args.run_id,
            "status": "aborted",
            "components": ["model", "optimizer", "scheduler"],
            "layout_committed": False,
            "log": "failure-native.json",
            "sha256": digest(out / "failure-native.json"),
        },
    )
    save(
        out / "case.json",
        {
            "schema": SCHEMA,
            **binding,
            **{key: config[key] for key in ("model_revision", "data_revision", "environment_id")},
            "steps_completed": 1,
            "transitions": [],
            "startup_transition": None,
            "artifacts": {path.name: digest(path) for path in out.iterdir() if path.is_file()},
        },
    )
    check = {"case": "failure-cleanup", "run_id": args.run_id, "exit_code": 1, "case_sha256": digest(out / "case.json")}
    errors = case_errors(check, candidate, args.profile, out.parent, {}, probe, require_review=False)
    final_files = [original / "host-clock.json", original / "resolved-config.json", *original.glob("events-*.jsonl")]
    if (
        identity() != current
        or {path.name: digest(path) for path in final_files} != hashes
        or any(original.glob("*.partial"))
        or {path.name: digest(path) for path in weights_dir.glob("weight-sync-*.jsonl")} != weight_hashes
        or digest(Path(args.fault)) != digest(out / "fault.json")
        or list(training_dir.glob("global_step_*"))
    ):
        errors.append("Candidate or failure trace changed during assembly")
    save(out / "assembly.json", {"status": "failed" if errors else "assembled", "errors": errors})
    if errors:
        raise ValueError("; ".join(errors))
    print(json.dumps({"case": str(out / "case.json"), "status": "assembled", "training_exit_code": 1}))
    return 0


def observation_pair(before_path, after_path, kind):
    """Require the collector's actual before/after pair, not a hand-entered revision string."""
    before, after = load(before_path), load(after_path)
    fields = (
        ("algorithm", "model", "data", "model_revision", "data_revision")
        if kind == "input-manifest"
        else ("snapshot", "environment_id")
    )
    if any(
        record.get("schema") != SCHEMA or record.get("kind") != kind or record.get("verifier_sha256") != tool_digest()
        for record in (before, after)
    ):
        raise ValueError("Observation pair belongs to another collector or artifact kind")
    if any(before.get(field) != after.get(field) for field in fields) or after.get("reference_sha256") != digest(
        before_path
    ):
        raise ValueError("Observations are changed or not linked to their actual reference")
    if kind == "input-manifest":
        if before.get("algorithm") != "sha256-full-input-tree-v1":
            raise ValueError("Unsupported input content identity algorithm")
        model = before["model"]
        data = before["data"]
        if (
            not isinstance(model, dict)
            or not isinstance(data, dict)
            or not isinstance(model.get("path"), str)
            or not Path(model["path"]).is_absolute()
            or not isinstance(model.get("files"), list)
            or not model["files"]
        ):
            raise ValueError("Observed model input is incomplete")
        names = []
        for entry in model["files"]:
            if not isinstance(entry, dict):
                raise ValueError("Model content manifest contains a malformed entry")
            name = entry.get("name")
            if (
                not isinstance(name, str)
                or not name
                or Path(name).is_absolute()
                or ".." in Path(name).parts
                or type(entry.get("size_bytes")) is not int
                or entry["size_bytes"] < 0
                or not immutable_revision(entry.get("sha256"), (64,))
            ):
                raise ValueError("Model content manifest contains an invalid entry")
            names.append(name)
        if len(set(names)) != len(names):
            raise ValueError("Model content manifest contains duplicated paths")
        portable_data = {}
        for role in ("train", "validation"):
            if not isinstance(data.get(role), list) or not data[role]:
                raise ValueError("Observed data input is incomplete")
            portable_data[role] = []
            for entry in data[role]:
                if not isinstance(entry, dict):
                    raise ValueError("Data content manifest contains a malformed entry")
                if (
                    not isinstance(entry.get("path"), str)
                    or not Path(entry["path"]).is_absolute()
                    or type(entry.get("size_bytes")) is not int
                    or entry["size_bytes"] < 0
                    or not immutable_revision(entry.get("sha256"), (64,))
                ):
                    raise ValueError("Data content manifest contains an invalid entry")
                portable_data[role].append({key: entry[key] for key in ("size_bytes", "sha256")})
        expected_revisions = (input_content_digest(model["files"]), input_content_digest(portable_data))
        if (before["model_revision"], before["data_revision"]) != expected_revisions:
            raise ValueError("Input revision does not match its observed content manifest")
    else:
        snapshot = before.get("snapshot")
        required = {
            "coverage",
            "platform",
            "interpreter",
            "launcher_python3",
            "venv_configuration",
            "search_policy",
            "search_paths",
            "packages",
            "import_origins",
            "environment",
            "driver_devices",
        }
        if (
            not isinstance(snapshot, dict)
            or set(snapshot) != required
            or snapshot.get("coverage") != "distribution-metadata-and-top-level-origins"
            or snapshot.get("search_policy") != "candidate-root-first-for-python-module-launch"
            or any(
                not isinstance(snapshot[key], dict) for key in ("platform", "packages", "import_origins", "environment")
            )
            or snapshot["platform"].get("system") != "Linux"
            or not snapshot["packages"].get("installed")
            or set(snapshot["import_origins"]) != set(GPU_IMPORTS)
        ):
            raise ValueError("Environment observation is incomplete or has an unsupported coverage claim")
        if before["environment_id"] != "sha256:" + input_content_digest(snapshot):
            raise ValueError("Environment identity does not match its observed snapshot")
    return before


def copy_evidence(source, target):
    """Copy a stable regular artifact to a new path without silently following artifact links."""
    source, target = Path(source), Path(target)
    if not source.is_file() or source.is_symlink():
        raise ValueError(f"Evidence must be a regular artifact: {source}")
    checksum = digest(source)
    with source.open("rb") as reader, target.open("xb") as writer:
        while chunk := reader.read(1024 * 1024):
            writer.write(chunk)
    if digest(source) != checksum or digest(target) != checksum:
        raise ValueError(f"Evidence changed during copying: {source}")
    return checksum


def assembled_configuration(native_config, inputs, environment, case, binding):
    """Derive case labels from the captured driver configuration and actual input observations."""
    if native_config.get("case_binding") != binding:
        raise ValueError("Driver configuration belongs to another case")
    hydra = native_config.get("configuration")
    captured = native_config.get("environment")
    keys = {
        "VERL_STARTUP_FUSED_FIRST_BATCH",
        "VERL_RESIZE_VERIFY",
        "VERL_CHECKPOINT_VERIFY",
        "VERL_CHECKPOINT_VERIFY_DIR",
    }
    if not isinstance(hydra, dict) or not isinstance(captured, dict) or set(captured) != keys:
        raise ValueError("Actual driver configuration or switch environment is missing")
    actual = {key: config_value(hydra, path) for key, path in FEATURE_PATHS.items()}
    actual["startup_fused"] = captured["VERL_STARTUP_FUSED_FIRST_BATCH"] == "1"
    if actual != case_configuration(case):
        raise ValueError("Actual driver feature arm differs from the requested case")
    if case not in {"disabled", "fixed-layout"} and captured["VERL_RESIZE_VERIFY"] != "1":
        raise ValueError("Transfer cases require actual driver-side resize verification")
    if config_value(hydra, "actor_rollout_ref.model.path") != inputs["model"]["path"]:
        raise ValueError("Observed model differs from the actual driver input")
    for role, field in (("train", "train_files"), ("validation", "val_files")):
        paths = config_value(hydra, "data." + field)
        paths = [paths] if isinstance(paths, str) else paths
        if paths != [entry["path"] for entry in inputs["data"][role]]:
            raise ValueError("Observed data differs from the actual prepared driver input")
    return {
        **actual,
        "hydra": hydra,
        "environment": captured,
        "record_weight_sync": config_value(hydra, "actor_rollout_ref.rollout.checkpoint_engine.record_weight_sync"),
        "model_revision": inputs["model_revision"],
        "data_revision": inputs["data_revision"],
        "environment_id": environment["environment_id"],
    }


def read_native_export(native, binding):
    """Read a complete, same-collector export with its exact producer bytes and analyzer artifacts."""
    native = Path(native).resolve(strict=True)
    collection = load(native / "collection.json")
    if (
        collection.get("status") != "collected"
        or collection.get("case_binding") != binding
        or collection.get("verifier_sha256") != tool_digest()
    ):
        raise ValueError("Native export belongs to another case or collector")
    expected_files = collection["source_sha256"]
    source_directory = native / "native"
    if (
        source_directory.is_symlink()
        or not isinstance(expected_files, dict)
        or not {"host-clock.json", "resolved-config.json"} < expected_files.keys()
        or any(
            name not in {"host-clock.json", "resolved-config.json"}
            and not (name.startswith("events-") and name.endswith(".jsonl") and Path(name).name == name)
            for name in expected_files
        )
        or {path.name for path in source_directory.iterdir()} != set(expected_files)
    ):
        raise ValueError("Native export file inventory is incomplete")
    if any(not artifact_valid(source_directory, name, checksum) for name, checksum in expected_files.items()):
        raise ValueError("Native export bytes differ from their recorded producer files")
    source_events = [
        json.loads(line)
        for path in sorted(source_directory.glob("events-*.jsonl"))
        for line in path.read_text().splitlines()
    ]
    trace = load(native / "trace.json")
    if (
        trace.get("candidate") != binding["candidate"]
        or trace.get("run_id") != binding["run_id"]
        or trace.get("status") != "passed"
        or trace.get("analysis_exit_code") != 0
        or trace.get("analyzer_sha256") != {name: digest(Path(name)) for name in ANALYZER_FILES}
        or not artifact_valid(native, trace.get("log"), trace.get("sha256"))
        or not artifact_valid(native, trace.get("analysis_log"), trace.get("analysis_sha256"))
    ):
        raise ValueError("Native analyzer artifacts are incomplete or mismatched")
    with tarfile.open(native / "trace-native.tar") as archive:
        members = archive.getmembers()
        if len(members) != len(expected_files) or {member.name for member in members} != set(expected_files):
            raise ValueError("Native trace archive has a different file inventory")
        for member in members:
            if not member.isfile() or member.size != (source_directory / member.name).stat().st_size:
                raise ValueError("Native trace archive contains an invalid member")
            with archive.extractfile(member) as stream:
                checksum = hashlib.file_digest(stream, "sha256").hexdigest()
            if checksum != expected_files[member.name]:
                raise ValueError("Native trace archive differs from the analyzed producer bytes")
    native_clock = load(source_directory / "host-clock.json")
    if native_clock.get("case_binding") != binding:
        raise ValueError("Native clock belongs to another case")
    for filename, field, event_name in (
        ("native-state.json", "checks", "resize_state_check"),
        ("native-training.json", "updates", "actor_update_end"),
    ):
        raw = load(native / filename)
        if (
            raw.get("case_binding") != binding
            or raw.get("native_run_id") != native_clock["run_id"]
            or raw.get(field) != [event for event in source_events if event.get("name") == event_name]
        ):
            raise ValueError("Native exported observations differ from their actual producer events")
    if any(not artifact_valid(source_directory, name, checksum) for name, checksum in expected_files.items()):
        raise ValueError("Native export changed during reading")
    return {
        "events": source_events,
        "config": load(source_directory / "resolved-config.json"),
        "trace": trace,
        "collection": collection,
    }


def assemble_normal_case(args):
    """Assemble actual normal-case artifacts; never run training, publish, or write a human verdict."""
    if args.case not in CASES or args.case in {"checkpoint-resume", "failure-cleanup"}:
        raise ValueError("Checkpoint and fault cases require dedicated multi-phase assembly")
    if Path(args.output).name != args.case:
        raise ValueError("The assembled directory name must match its case for independent validation")
    candidate, before = load(args.candidate), identity()
    check_candidate(candidate, before)
    probe = load(args.probe)
    if PROFILES[args.profile][1] != 1:
        raise ValueError("This case assembler does not claim multi-node support")
    errors = probe_errors(probe, candidate, args.profile)
    if errors:
        raise ValueError("; ".join(errors))
    binding = {"candidate": candidate, "run_id": args.run_id, "case": args.case, "profile": args.profile}
    native = Path(args.native).resolve(strict=True)
    resource_directory = Path(args.resources).resolve(strict=True)
    native_data = read_native_export(native, binding)
    expected_files = native_data["collection"]["source_sha256"]
    source_directory = native / "native"
    source_events = native_data["events"]
    out = output_dir(args.output)
    for name in ("trace.json", "trace-native.tar", "analysis.log", "native-state.json", "native-training.json"):
        copy_evidence(native / name, out / name)
    copy_evidence(source_directory / "resolved-config.json", out / "native-config.json")
    copy_evidence(native / "collection.json", out / "native-collection.json")
    copy_evidence(resource_directory / "resources.json", out / "resources.json")
    resources = load(out / "resources.json")
    if resources.get("job_log") != "job.log" or resources.get("sampling_log") != "resource-samples.jsonl":
        raise ValueError("Resource export must retain the supervisor's known raw artifact names")
    for name, checksum in (
        (resources.get("job_log"), resources.get("job_log_sha256")),
        (resources.get("sampling_log"), resources.get("sampling_sha256")),
    ):
        if not artifact_valid(resource_directory, name, checksum):
            raise ValueError("Resource source artifacts are missing or modified")
        copy_evidence(resource_directory / name, out / name)
    for source, name in (
        (args.inputs_before, "inputs-before.json"),
        (args.inputs_after, "inputs-after.json"),
        (args.environment_before, "environment-before.json"),
        (args.environment_after, "environment-after.json"),
    ):
        copy_evidence(source, out / name)
    inputs = observation_pair(out / "inputs-before.json", out / "inputs-after.json", "input-manifest")
    environment = observation_pair(
        out / "environment-before.json", out / "environment-after.json", "environment-observation"
    )
    if {physical_gpu_uuid(device["uuid"]) for device in environment["snapshot"]["driver_devices"]} != {
        physical_gpu_uuid(rank["uuid"]) for rank in probe["ranks"]
    }:
        raise ValueError("Environment observation and NCCL probe use different physical GPUs")
    config = assembled_configuration(load(out / "native-config.json"), inputs, environment, args.case, binding)
    steps = config_value(config["hydra"], "trainer.total_training_steps")
    observations = normal_state_evidence(source_events, args.case, args.profile, steps, candidate, args.run_id)
    trace = load(out / "trace.json")
    actual_transitions = [
        switch["layout"] for switch in observations["state"]["switches"] if switch["kind"] == "scheduled"
    ]
    startup = [switch["layout"] for switch in observations["state"]["switches"] if switch["kind"] == "startup_restore"]
    if (
        trace.get("steps_completed") != steps
        or trace.get("executed_steps") != steps
        or trace.get("native_run_id") != observations["training"]["native_run_id"]
        or trace.get("transitions") != actual_transitions
        or trace.get("startup_transition") != (startup[0] if startup else None)
    ):
        raise ValueError("Exported trace summary differs from actual native progress or switches")
    save(out / "resolved-config.json", config)
    save(
        out / "training.json",
        {**observations["training"], "log": "native-training.json", "sha256": digest(out / "native-training.json")},
    )
    save(
        out / "state.json",
        {**observations["state"], "log": "native-state.json", "sha256": digest(out / "native-state.json")},
    )
    save(
        out / "case.json",
        {
            "schema": SCHEMA,
            **binding,
            "model_revision": inputs["model_revision"],
            "data_revision": inputs["data_revision"],
            "environment_id": environment["environment_id"],
            "steps_completed": steps,
            "transitions": actual_transitions,
            "startup_transition": startup[0] if startup else None,
            "artifacts": {path.name: digest(path) for path in out.iterdir() if path.is_file()},
        },
    )
    check = {
        "case": args.case,
        "run_id": args.run_id,
        "exit_code": resources.get("job_exit_code"),
        "case_sha256": digest(out / "case.json"),
    }
    errors = case_errors(check, candidate, args.profile, out.parent, {}, probe, require_review=False)
    if resources.get("job_exit_code") != 0:
        errors.append("A normal training case must exit zero")
    if identity() != before or any(
        not artifact_valid(source_directory, name, checksum) for name, checksum in expected_files.items()
    ):
        errors.append("Candidate or native evidence changed during assembly")
    save(out / "assembly.json", {"status": "failed" if errors else "assembled", "errors": errors})
    if errors:
        raise ValueError("; ".join(errors))
    print(
        json.dumps(
            {"case": str(out / "case.json"), "status": "assembled", "scope": "Independent review still required"}
        )
    )
    return 0


def case_errors(check, candidate, profile, directory, review, probe, *, require_review=True):
    """Reject evidence spliced across runs, altered artifacts and incomplete release observations."""
    name = check["case"]
    case_dir = directory / name
    if case_dir.is_symlink() or not artifact_valid(case_dir, "case.json", check.get("case_sha256")):
        return ["missing or modified case evidence: " + name]
    record = load(case_dir / "case.json")
    errors = []
    if not isinstance(review, dict):
        return ["operator case review is malformed"]
    if (
        record.get("schema") != SCHEMA
        or record.get("candidate") != candidate
        or record.get("case") != name
        or record.get("profile") != profile
        or record.get("run_id") != check.get("run_id")
    ):
        errors.append("case evidence belongs to another run/candidate")
    for field in ("model_revision", "data_revision", "environment_id"):
        if not isinstance(record.get(field), str) or not record[field].strip():
            errors.append("missing case binding: " + field)
    if not immutable_revision(record.get("model_revision")) or not immutable_revision(record.get("data_revision")):
        errors.append("model/data bindings must be immutable commit or content hashes")
    image_id = record.get("environment_id", "")
    if not isinstance(image_id, str) or not immutable_revision(image_id.removeprefix("sha256:"), (64,)):
        errors.append("environment binding must be an immutable image/manifest digest")
    artifacts = record.get("artifacts", {})
    required = {"resolved-config.json", "trace.json", "resources.json", "state.json"}
    if name != "failure-cleanup":
        required.add("training.json")
    if name == "checkpoint-resume":
        required.add("checkpoint-resume.json")
    if name == "failure-cleanup":
        required.add("failure.json")
    if not isinstance(artifacts, dict) or not required <= artifacts.keys():
        return errors + ["case config/trace/resource artifacts are incomplete"]
    for filename, checksum in artifacts.items():
        if not artifact_valid(case_dir, filename, checksum):
            errors.append("missing or modified case artifact: " + filename)
    if errors:
        return errors
    config = load(case_dir / "resolved-config.json")
    if any(config.get(key) is not value for key, value in case_configuration(name).items()):
        errors.append("case enables the wrong feature arm")
    hydra = config.get("hydra", {})
    if not isinstance(hydra, dict) or any(
        config_value(hydra, path) is not config.get(key) for key, path in FEATURE_PATHS.items()
    ):
        errors.append("feature labels differ from the full resolved Hydra configuration")
    for path in ("actor_rollout_ref.model.path", "data.train_files"):
        value = config_value(hydra, path)
        if not value or not (
            isinstance(value, str) or isinstance(value, list) and all(isinstance(item, str) and item for item in value)
        ):
            errors.append("resolved model/data input is missing: " + path)
    for path in ("data.train_batch_size", "actor_rollout_ref.rollout.n", "trainer.total_training_steps"):
        value = config_value(hydra, path)
        if type(value) is not int or value <= 0:
            errors.append("resolved positive training value is missing: " + path)
    if config_value(hydra, "actor_rollout_ref.actor.strategy") != "fsdp2":
        errors.append("this acceptance profile requires the actual FSDP2 actor strategy")
    if name != "disabled" and config_value(hydra, "trainer.dynamic_resize.handoff.backend") != "gpu_direct":
        errors.append("this acceptance profile must not select a disk handoff backend")
    if name == "critic-gae" and config_value(hydra, "algorithm.adv_estimator") != "gae":
        errors.append("critic arm must actually enable GAE")
    nodes = PROFILES[profile][1]
    initial = (2, 6) if case_configuration(name)["startup_fused"] else (4, 4)
    if (
        config_value(hydra, "trainer.nnodes") != nodes
        or config_value(hydra, "rollout.nnodes") != nodes
        or config_value(hydra, "trainer.n_gpus_per_node") != initial[0]
        or config_value(hydra, "rollout.n_gpus_per_node") != initial[1]
    ):
        errors.append("resolved initial layout differs from the requested arm/profile")
    if config_value(hydra, "trainer.unified_trace.enable") is not True:
        errors.append("production unified trace must be enabled in every acceptance arm")
    captured_env = config.get("environment")
    if not isinstance(captured_env, dict) or config.get("startup_fused") is not (
        captured_env.get("VERL_STARTUP_FUSED_FIRST_BATCH") == "1"
    ):
        errors.append("startup flag differs from the captured process environment")
    for field in ("model_revision", "data_revision", "environment_id"):
        if config.get(field) != record.get(field):
            errors.append("resolved configuration differs from the case binding")
    if type(config.get("record_weight_sync")) is not bool:
        errors.append("weight recording policy is missing")
    elif config_value(hydra, "actor_rollout_ref.rollout.checkpoint_engine.record_weight_sync") is not config.get(
        "record_weight_sync"
    ):
        errors.append("weight recording differs from the full resolved configuration")
    trace = load(case_dir / "trace.json")
    expected_trace_status = "expected_failure" if name == "failure-cleanup" else "passed"
    if (
        trace.get("candidate") != candidate
        or trace.get("run_id") != check.get("run_id")
        or trace.get("status") != expected_trace_status
        or trace.get("steps_completed") != record.get("steps_completed")
        or trace.get("transitions") != record.get("transitions")
        or not artifact_valid(case_dir, trace.get("log"), trace.get("sha256"))
        or not artifact_valid(case_dir, trace.get("analysis_log"), trace.get("analysis_sha256"))
    ):
        errors.append("raw trace/analyzer evidence is incomplete or from another run")
    expected_analysis_code = 1 if name == "failure-cleanup" else 0
    if type(trace.get("analysis_exit_code")) is not int or trace["analysis_exit_code"] != expected_analysis_code:
        errors.append("analyzer outcome does not match the intended case")
    if name == "failure-cleanup" and (
        trace.get("failure_injected") is not True
        or trace.get("failure_stage") not in {"resize", "weight_sync"}
        or trace.get("error_type") not in {"RuntimeError", "KeyboardInterrupt"}
    ):
        errors.append("intentional failure evidence is missing")
    if trace.get("analyzer_sha256") != {name: digest(Path(name)) for name in ANALYZER_FILES}:
        errors.append("trace was analyzed by a different analyzer version")
    resources = load(case_dir / "resources.json")
    samples = resources.get("gpus", [])
    if (
        resources.get("candidate") != candidate
        or resources.get("run_id") != check.get("run_id")
        or resources.get("case") != name
        or resources.get("profile") != profile
    ):
        errors.append("resource evidence belongs to another run/candidate")
    if (
        resources.get("status") != "released"
        or resources.get("errors") != []
        or resources.get("process_scope") != "linux-subreaper"
        or resources.get("descendant_barrier") != "no-children"
        or type(resources.get("job_exit_code")) is not int
        or resources.get("job_exit_code") != check.get("exit_code")
        or not artifact_valid(case_dir, resources.get("job_log"), resources.get("job_log_sha256"))
    ):
        errors.append("resource supervision or job exit evidence is incomplete")
    required_gpus = PROFILES[profile][1] * 8
    if (
        not isinstance(samples, list)
        or len(samples) != required_gpus
        or not all(isinstance(sample, dict) for sample in samples)
    ):
        errors.append("resource evidence lacks every physical GPU")
    else:
        identifiers = [sample.get("uuid") for sample in samples]
        if not all(isinstance(value, str) and value for value in identifiers) or len(set(identifiers)) != required_gpus:
            errors.append("physical GPU identities are missing or duplicated")
        try:
            if any(
                physical_gpu_uuid(sample.get("observed_uuid")) != physical_gpu_uuid(sample.get("uuid"))
                for sample in samples
            ):
                errors.append("observed physical GPU identity differs from its resource binding")
        except ValueError:
            errors.append("resource evidence lacks a valid observed physical GPU UUID")
        if {(sample.get("uuid"), sample.get("host")) for sample in samples} != {
            (rank.get("uuid"), rank.get("host")) for rank in probe.get("ranks", [])
        }:
            errors.append("resource GPU identities differ from the NCCL probe")
        if any(
            type(sample.get("baseline_mib")) is not int
            or type(sample.get("final_mib")) is not int
            or sample["baseline_mib"] < 0
            or sample["final_mib"] < 0
            or sample["final_mib"] > sample["baseline_mib"]
            or sample.get("job_pids_remaining") != []
            or sample.get("observed_gpu_pids_remaining") != []
            for sample in samples
        ):
            errors.append("GPU memory/process resources did not return to baseline")
    if resources.get("job_processes_remaining") != []:
        errors.append("job processes remain after exit")
    if not artifact_valid(case_dir, resources.get("sampling_log"), resources.get("sampling_sha256")):
        errors.append("raw resource samples are missing")
    state = load(case_dir / "state.json")
    expected_state_status = (
        "aborted"
        if name == "failure-cleanup"
        else "not_applicable"
        if name in {"disabled", "fixed-layout"}
        else "passed"
    )
    components = {"model", "optimizer", "scheduler"} | ({"critic"} if name == "critic-gae" else set())
    if (
        state.get("candidate") != candidate
        or state.get("run_id") != check.get("run_id")
        or state.get("status") != expected_state_status
        or not isinstance(state.get("components"), list)
        or (
            state["components"] != []
            if name in {"disabled", "fixed-layout"}
            else not components <= set(state["components"])
        )
        or not artifact_valid(case_dir, state.get("log"), state.get("sha256"))
    ):
        errors.append("state comparison evidence is incomplete or from another run")
    if name in {"disabled", "fixed-layout"} and (
        state.get("comparison") != "no_layout_transition" or state.get("switches") != []
    ):
        errors.append("baseline state evidence must explicitly declare no transfer, never fabricated comparisons")
    if name != "failure-cleanup":
        training = load(case_dir / "training.json")
        if (
            training.get("candidate") != candidate
            or training.get("run_id") != check.get("run_id")
            or not artifact_valid(case_dir, training.get("log"), training.get("sha256"))
        ):
            errors.append("native training evidence is missing or from another run")
        else:
            try:
                raw_training = load(case_dir / training["log"])
                expected_binding = {
                    "candidate": candidate,
                    "run_id": check["run_id"],
                    "case": name,
                    "profile": profile,
                }
                if raw_training.get("case_binding") != expected_binding:
                    raise ValueError("Native training data belongs to another case")
                updates = native_training_updates(
                    raw_training["updates"], 1, config_value(hydra, "trainer.total_training_steps"), 0
                )
                if training.get("updates") != updates:
                    errors.append("training summary differs from actual native actor events")
                if name != "checkpoint-resume":
                    if not artifact_valid(case_dir, state.get("log"), state.get("sha256")):
                        raise ValueError("Native state source is missing or invalid")
                    raw_state = load(case_dir / state["log"])
                    if raw_state.get("case_binding") != expected_binding or raw_state.get("checks") != [
                        event for event in raw_state["events"] if event.get("name") == "resize_state_check"
                    ]:
                        raise ValueError("Native state source binding or checks are inconsistent")
                    rebuilt = normal_state_evidence(
                        [*raw_training["updates"], *raw_state["events"]],
                        name,
                        profile,
                        config_value(hydra, "trainer.total_training_steps"),
                        candidate,
                        check["run_id"],
                    )
                    if any(
                        state.get(field) != rebuilt["state"][field]
                        for field in ("status", "comparison", "components", "switches")
                    ):
                        errors.append("state summary differs from actual native transfer and training events")
            except (ValueError, KeyError, TypeError):
                errors.append("native training updates, versions or finite metrics are incomplete")
    if name == "failure-cleanup" and state.get("layout_committed") is not False:
        errors.append("failed resize must not commit the target layout")
    if name == "failure-cleanup":
        try:
            binding = {"candidate": candidate, "run_id": check["run_id"], "case": name, "profile": profile}
            raw_failure, observed = read_failure_bundle(case_dir, binding, probe)
            if (
                raw_failure["config"]["configuration"] != hydra
                or raw_failure["config"]["environment"] != config["environment"]
                or trace.get("native_run_id") != raw_failure["clock"]["run_id"]
                or record.get("steps_completed") != observed["completed_steps"]
                or record.get("transitions") != []
                or record.get("startup_transition") is not None
                or trace.get("failure_stage") != "resize"
                or trace.get("error_type") != "RuntimeError"
                or trace.get("log") != "trace-native.tar"
                or trace.get("analysis_log") != "analysis.log"
                or state.get("log") != "failure-native.json"
                or config_value(hydra, "trainer.total_training_steps") != 6
            ):
                errors.append("failure prefix differs from the enclosing case artifacts")
        except (ValueError, KeyError, TypeError, OSError, tarfile.TarError):
            errors.append("controlled failure evidence is incomplete or inconsistent")
    if name == "checkpoint-resume":
        if record.get("phase_executed_updates") != {"control": 6, "resume": 3}:
            errors.append("checkpoint case must distinguish control and resumed update counts")
        proof = load(case_dir / "checkpoint-resume.json")
        if not artifact_valid(case_dir, proof.get("log"), proof.get("sha256")):
            errors.append("checkpoint control/resume source evidence is missing")
        else:
            try:
                binding = {"candidate": candidate, "run_id": check["run_id"], "case": name, "profile": profile}
                raw_checkpoint, observations = read_checkpoint_bundle(case_dir, binding)
                control = raw_checkpoint["control"]
                if (
                    control["config"]["configuration"] != hydra
                    or control["config"]["environment"] != config["environment"]
                    or training.get("updates") != observations["phases"]["control"]["updates"]
                    or state.get("switches") != observations["phases"]["control"]["switches"]
                    or resources != control["resources"]
                    or any(
                        trace.get(field) != control["trace"].get(field)
                        for field in ("native_run_id", "steps_completed", "executed_steps", "transitions")
                    )
                ):
                    errors.append("checkpoint control evidence differs from the enclosing case artifacts")
            except (ValueError, KeyError, TypeError, OSError, tarfile.TarError):
                errors.append("checkpoint phases, prompt sequence or rank states are incomplete")
    expected_steps = 1 if name == "failure-cleanup" else 6
    if type(record.get("steps_completed")) is not int or record["steps_completed"] < expected_steps:
        errors.append("insufficient training steps")
    if name != "failure-cleanup" and record.get("steps_completed") != config_value(
        hydra, "trainer.total_training_steps"
    ):
        errors.append("training did not complete the configured step count")
    if require_review:
        if review.get("run_id") != check.get("run_id") or review.get("log_sha256") != check.get("sha256"):
            errors.append("operator review belongs to another run/log")
        if review.get("case_sha256") != check.get("case_sha256"):
            errors.append("operator review does not cover the current case evidence")
        if any(not isinstance(review.get(key), str) or not review[key].strip() for key in ("reviewed_by", "notes")):
            errors.append("operator case review is missing")
        required_observations = (
            (
                "original_failure_preserved",
                "layout_not_committed",
                "no_successful_weight_publish",
                "trace_complete",
                "resources_released",
            )
            if name == "failure-cleanup"
            else OBSERVATIONS
        )
        if any(review.get(key) is not True for key in required_observations):
            errors.append("batch/version/state/trace/resource observations are incomplete")
        if name != "failure-cleanup" and review.get("finite_loss") is not True:
            errors.append("finite-loss observation is missing")
    if name not in {"disabled", "fixed-layout", "failure-cleanup"}:
        if record.get("transitions") != expected_transitions(profile):
            errors.append("both scheduled resize directions are required")
        if require_review and review.get("post_resize_training") is not True:
            errors.append("post-resize training observation is missing")
    elif name != "failure-cleanup" and record.get("transitions") != []:
        errors.append("fixed/disabled arm must not resize")
    if name in {"startup-fused", "startup-group-reuse", "combined"}:
        if record.get("startup_transition") != [value * PROFILES[profile][1] for value in (2, 6, 4, 4)]:
            errors.append("startup restore transition is missing")
    if require_review and name == "checkpoint-resume" and review.get("checkpoint_resume") is not True:
        errors.append("checkpoint/resume observation is missing")
    if require_review and name == "critic-gae" and review.get("critic_state_consistent") is not True:
        errors.append("critic/GAE state observation is missing")
    if require_review and name == "failure-cleanup" and review.get("original_failure_preserved") is not True:
        errors.append("original failure and cleanup observation is missing")
    return errors


def gpu_errors(report, candidate, profile, directory, reviews=None):
    """Validate one hardware diagnostic; publication scope comes from the frozen policy."""
    directory = Path(directory)
    errors = report_errors(report, candidate, "gpu", directory)
    for name in ("probe", "plan"):
        if not artifact_valid(directory, name + ".json", report.get(name + "_sha256")):
            errors.append("missing or modified " + name)
        elif load(directory / (name + ".json")) != report.get(name):
            errors.append(name + " content differs from its report")
    if errors:
        return errors
    probe = report.get("probe", {})
    if report.get("profile") != profile or report.get("candidate") != candidate:
        errors.append("report belongs to another profile/candidate")
    errors.extend(probe_errors(probe, candidate, profile))
    if errors:
        return errors
    checks = report.get("checks", [])
    if not isinstance(checks, list) or not all(isinstance(check, dict) for check in checks):
        return errors + ["all required training cases must run"]
    if [check.get("case") for check in checks] != list(CASES):
        return errors + ["all required training cases must run"]
    run_ids = [check.get("run_id") for check in checks]
    if not all(isinstance(value, str) and value for value in run_ids) or len(set(run_ids)) != len(run_ids):
        return errors + ["GPU case run identities are missing or reused"]
    reviews = reviews or {}
    valid_cases = set()
    bindings = set()
    for check in checks:
        if check.get("argv") != report.get("plan", {}).get(check["case"]):
            errors.append("case command differs from its recorded plan")
        found = case_errors(check, candidate, profile, directory, reviews.get(check["case"], {}), probe)
        errors.extend(f"{check['case']}: {error}" for error in found)
        if not found:
            valid_cases.add(check["case"])
            config = load(directory / check["case"] / "resolved-config.json")
            bindings.add(tuple(config[key] for key in ("model_revision", "data_revision", "environment_id")))
    if len(bindings) > 1:
        errors.append("GPU arms use different model/data/environment revisions")
    for control, treatment in (
        ("resize", "worker-reuse"),
        ("resize", "retained-batch"),
        ("resize", "group-reuse"),
        ("startup-fused", "startup-group-reuse"),
    ):
        paths = [directory / name / "resolved-config.json" for name in (control, treatment)]
        if control in valid_cases and treatment in valid_cases:
            configs = [load(path) for path in paths]
            allowed = {
                key
                for key in case_configuration(control)
                if case_configuration(control)[key] != case_configuration(treatment)[key]
            }
            comparable = [comparison_config(config, allowed) for config in configs]
            if comparable[0] != comparable[1]:
                errors.append(f"unmatched controlled comparison: {control}/{treatment}")
    return errors


def gate(args):
    """Dry-run by default; never approve, merge, or relax hardware policy."""
    candidate, current = load(args.candidate), identity()
    check_candidate(candidate, current)
    paths = git("diff", "--name-only", candidate["base_sha"], current["sha"]).splitlines()
    errors = report_errors(load(args.cpu), candidate, "cpu", Path(args.cpu).resolve().parent)
    reviews = load(args.observations) if getattr(args, "observations", None) else {}
    if reviews and reviews.get("candidate") != candidate:
        errors.append("operator review belongs to another candidate")
    reports = {}
    for filename in args.gpu:
        report = load(filename)
        profile = report.get("profile")
        if profile in reports or profile not in PROFILES:
            errors.append("duplicate or unknown GPU profile")
        reports[profile] = (report, Path(filename).resolve().parent)
    policy = acceptance_policy()
    required = [] if governance_only(paths) else policy["required_profiles"]
    for profile in reports:
        if profile not in required:
            errors.append("GPU report is outside the frozen release scope: " + profile)
    for profile in required:
        if profile not in reports:
            errors.append("missing GPU evidence: " + profile)
        else:
            report, directory = reports[profile]
            errors.extend(
                profile + ": " + error
                for error in gpu_errors(
                    report, candidate, profile, directory, reviews.get("profiles", {}).get(profile, {})
                )
            )
    result = {
        "status": "blocked" if errors else "passed",
        "candidate": candidate,
        "required_gpu_profiles": required,
        "support_scope": policy["scope"],
        "errors": errors,
        "human_pr_approval": "separately required; this tool never approves or merges a PR",
    }
    print(json.dumps(result, indent=2))
    if errors:
        return 1
    if args.publish:
        if not args.evidence_url or not args.evidence_url.startswith("https://"):
            raise ValueError("A durable HTTPS evidence URL is required for publishing")
        token = credential()
        if api("user", token=token)["login"].lower() != "hanlindu":
            raise ValueError("Only HanlinDu publishes drv1/acceptance")
        pr = api(f"repos/{REPOSITORY}/pulls/{candidate['pr']}", token=token)
        if (
            pr["state"] != "open"
            or pr["base"]["ref"] != "v1"
            or pr["base"]["sha"] != candidate["base_sha"]
            or pr["head"]["sha"] != candidate["head_sha"]
            or git("ls-remote", "origin", "refs/heads/v1").split()[0] != candidate["base_sha"]
        ):
            raise ValueError("PR changed or v1 advanced; prepare and validate again")
        api(
            f"repos/{REPOSITORY}/statuses/{candidate['head_sha']}",
            {
                "state": "success",
                "context": "drv1/acceptance",
                "target_url": args.evidence_url,
                "description": "Verified candidate tree " + candidate["tree"][:12],
            },
            token=token,
        )
    return 0


def post_merge(args):
    """Verify the actual merged tree without substituting a source-branch identity."""
    candidate, current = load(args.candidate), identity()
    if not current["clean"] or current["tree"] != candidate["tree"]:
        raise ValueError("Integrated tree differs from the tested tree")
    if git("rev-list", "--parents", "-n", "1", "HEAD").split()[1:] != [candidate["base_sha"], candidate["head_sha"]]:
        raise ValueError("Expected a merge commit with the validated parents")
    if git("ls-remote", "origin", "refs/heads/v1").split()[0] != current["sha"]:
        raise ValueError("Checkout is not the current remote v1")
    print(json.dumps({"status": "tree_verified", **current, "next": "Run v1 CI and post-merge training smoke."}))


def collect_trace(args):
    """Export a genuine bound producer trace; never manufacture state or release observations."""
    candidate = load(args.candidate)
    before = identity()
    check_candidate(candidate, before)
    directory = Path(args.directory).resolve()
    clock = load(directory / "host-clock.json")
    expected = {"run_id": args.run_id, "case": args.case, "profile": args.profile, "candidate": candidate}
    if clock.get("case_binding") != expected:
        raise ValueError("Native trace belongs to another case/run/candidate")
    if args.case == "failure-cleanup":
        raise ValueError("Failure collection requires explicit fault provenance; parse errors are not fault injection")
    if any(directory.glob("*.partial")):
        raise ValueError("Native trace still contains unpublished chunks")
    files = [
        directory / "host-clock.json",
        directory / "resolved-config.json",
        *sorted(directory.glob("events-*.jsonl")),
    ]
    if len(files) < 3 or any(not path.is_file() or path.is_symlink() for path in files):
        raise ValueError("Native trace requires regular clock, configuration and event files")
    out = output_dir(args.output)
    copied = out / "native"
    copied.mkdir()
    source_hashes = {}
    for source in files:
        source_hashes[source.name] = digest(source)
        with (copied / source.name).open("xb") as stream:
            stream.write(source.read_bytes())
        if digest(copied / source.name) != source_hashes[source.name]:
            raise ValueError("Native trace changed while it was being copied")
    check = run_command(
        [sys.executable, str(Path("scripts/analyze_unified_trace.py").resolve()), str(copied)],
        out / "analysis.log",
        180,
    )
    if check["exit_code"]:
        save(out / "collection.json", {"status": "failed", "case_binding": expected, "analysis": check})
        print(json.dumps({"status": "failed", "output": str(out), "analysis_exit_code": check["exit_code"]}))
        return 1
    if identity() != before:
        raise ValueError("Candidate checkout changed during native trace analysis")
    current_files = [
        directory / "host-clock.json",
        directory / "resolved-config.json",
        *sorted(directory.glob("events-*.jsonl")),
    ]
    if any(directory.glob("*.partial")) or any(path.is_symlink() for path in current_files):
        raise ValueError("Native trace changed while it was being analyzed")
    if {path.name: digest(path) for path in current_files} != source_hashes:
        raise ValueError("Native trace changed while it was being analyzed")
    result = load(out / "analysis.log")
    events = [
        json.loads(line) for path in sorted(copied.glob("events-*.jsonl")) for line in path.read_text().splitlines()
    ]
    switches = [event for event in events if event["name"] == "resize_switch_end"]
    transitions = []
    startup = None
    for event in switches:
        layout = [event.get(key) for key in ("from_actor", "from_rollout", "to_actor", "to_rollout")]
        if not all(type(value) is int and value > 0 for value in layout):
            raise ValueError("Native switch is missing its actual layout")
        if event["switch_kind"] == "scheduled":
            transitions.append(layout)
        else:
            if startup is not None:
                raise ValueError("Native trace contains duplicate startup restores")
            startup = layout
    with tarfile.open(out / "trace-native.tar", "x") as archive:
        for source in sorted(copied.iterdir()):
            archive.add(source, arcname=source.name, recursive=False)
    steps = result.get("steps", [])
    if not steps:
        raise ValueError("Native analyzer returned no completed training steps")
    state_checks = [event for event in events if event["name"] == "resize_state_check"]
    save(
        out / "native-state.json",
        {
            "case_binding": expected,
            "native_run_id": clock["run_id"],
            "checks": state_checks,
            "events": [
                event
                for event in events
                if event["name"] in {"resize_switch_begin", "resize_switch_end", "resize_state_check"}
            ],
            "scope": "Raw production transfer results, not a fabricated state-verification verdict",
        },
    )
    save(
        out / "native-training.json",
        {
            "case_binding": expected,
            "native_run_id": clock["run_id"],
            "updates": [event for event in events if event["name"] == "actor_update_end"],
            "scope": "Raw completed actor events, not a fabricated training verdict",
        },
    )
    save(
        out / "trace.json",
        {
            "candidate": candidate,
            "run_id": args.run_id,
            "native_run_id": clock["run_id"],
            "status": "passed",
            "analysis_exit_code": 0,
            "steps_completed": steps[-1]["step"],
            "executed_steps": len(steps),
            "transitions": transitions,
            "startup_transition": startup,
            "log": "trace-native.tar",
            "sha256": digest(out / "trace-native.tar"),
            "analysis_log": "analysis.log",
            "analysis_sha256": digest(out / "analysis.log"),
            "analyzer_sha256": {name: digest(Path(name)) for name in ANALYZER_FILES},
        },
    )
    save(
        out / "collection.json",
        {
            "status": "collected",
            "verifier_sha256": tool_digest(),
            "case_binding": expected,
            "source_sha256": source_hashes,
            "analysis": check,
            "scope": "One native trace only; state/resources/review and full-case acceptance remain required",
        },
    )
    print(json.dumps({"status": "collected", "output": str(out), "native_run_id": clock["run_id"]}))
    return 0


def main():
    """All publication is explicit and separate from candidate execution."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    command = sub.add_parser("prepare")
    command.add_argument("--pr", type=int, required=True)
    command.add_argument("--output", required=True)
    command.set_defaults(func=prepare)
    command = sub.add_parser("cpu")
    command.add_argument("--output", required=True)
    command.set_defaults(func=cpu)
    command = sub.add_parser("gpu")
    command.add_argument("--candidate", required=True)
    command.add_argument("--profile", choices=PROFILES, required=True)
    command.add_argument("--probe", required=True)
    command.add_argument("--plan", required=True)
    command.add_argument("--timeout", type=int, default=1800)
    command.add_argument("--output", required=True)
    command.set_defaults(func=gpu)
    command = sub.add_parser("gate")
    command.add_argument("--candidate", required=True)
    command.add_argument("--cpu", required=True)
    command.add_argument("--gpu", nargs="*", default=[])
    command.add_argument("--observations")
    command.add_argument("--publish", action="store_true")
    command.add_argument("--evidence-url")
    command.set_defaults(func=gate)
    command = sub.add_parser("post-merge")
    command.add_argument("--candidate", required=True)
    command.set_defaults(func=post_merge)
    command = sub.add_parser("collect-trace")
    command.add_argument("--candidate", required=True)
    command.add_argument("--directory", required=True)
    command.add_argument("--case", choices=CASES, required=True)
    command.add_argument("--profile", choices=PROFILES, required=True)
    command.add_argument("--run-id", required=True)
    command.add_argument("--output", required=True)
    command.set_defaults(func=collect_trace)
    command = sub.add_parser("recipe")
    command.add_argument("--case", choices=CASES, required=True)
    command.add_argument("--model", required=True)
    command.add_argument("--train-file", required=True)
    command.add_argument("--val-file", required=True)
    command.add_argument("--run-directory", required=True)
    command.add_argument("--steps", type=int, default=6)
    command.add_argument("--samples", type=int, default=4)
    command.add_argument("--batch-size", type=int, default=24)
    command.add_argument("--mini-batch-size", type=int, default=12)
    command.add_argument("--response-length", type=int, default=512)
    command.add_argument("--record-weight-sync", action=argparse.BooleanOptionalAction, default=None)
    command.set_defaults(func=recipe)
    command = sub.add_parser("make-plan")
    command.add_argument("--site", required=True)
    command.add_argument("--probe", required=True)
    command.add_argument("--output", required=True)
    command.set_defaults(func=execution_plan)
    command = sub.add_parser("execute-case")
    command.add_argument("--site", required=True)
    command.add_argument("--site-sha256", required=True)
    command.add_argument("--probe", required=True)
    command.add_argument("--probe-sha256", required=True)
    command.add_argument("--case", choices=CASES, required=True)
    command.set_defaults(func=execute_case)
    command = sub.add_parser("freeze-inputs")
    command.add_argument("--model", required=True)
    command.add_argument("--train-file", action="append", required=True)
    command.add_argument("--val-file", action="append", required=True)
    command.add_argument("--reference")
    command.add_argument("--output", required=True)
    command.set_defaults(func=freeze_inputs)
    command = sub.add_parser("freeze-environment")
    command.add_argument("--reference")
    command.add_argument("--output", required=True)
    command.set_defaults(func=freeze_environment)
    command = sub.add_parser("observe-resources")
    command.add_argument("--candidate", required=True)
    command.add_argument("--probe", required=True)
    command.add_argument("--profile", choices=PROFILES, required=True)
    command.add_argument("--case", choices=CASES, required=True)
    command.add_argument("--run-id", required=True)
    command.add_argument("--timeout", type=float, default=1200)
    command.add_argument("--settle-timeout", type=float, default=60)
    command.add_argument("--output", required=True)
    command.add_argument("job_argv", nargs=argparse.REMAINDER)
    command.set_defaults(func=observe_resources)
    command = sub.add_parser("assemble-normal-case")
    command.add_argument("--candidate", required=True)
    command.add_argument("--probe", required=True)
    command.add_argument("--case", choices=CASES, required=True)
    command.add_argument("--profile", choices=PROFILES, required=True)
    command.add_argument("--run-id", required=True)
    command.add_argument("--native", required=True)
    command.add_argument("--resources", required=True)
    command.add_argument("--inputs-before", required=True)
    command.add_argument("--inputs-after", required=True)
    command.add_argument("--environment-before", required=True)
    command.add_argument("--environment-after", required=True)
    command.add_argument("--output", required=True)
    command.set_defaults(func=assemble_normal_case)
    command = sub.add_parser("freeze-checkpoint")
    command.add_argument("--candidate", required=True)
    command.add_argument("--profile", choices=PROFILES, required=True)
    command.add_argument("--run-id", required=True)
    command.add_argument("--checkpoint", required=True)
    command.add_argument("--reference")
    command.add_argument("--output", required=True)
    command.set_defaults(func=freeze_checkpoint)
    command = sub.add_parser("collect-checkpoint-resume")
    command.add_argument("--candidate", required=True)
    command.add_argument("--profile", choices=PROFILES, required=True)
    command.add_argument("--run-id", required=True)
    command.add_argument("--resume-run-id", required=True)
    command.add_argument("--control", required=True)
    command.add_argument("--resume", required=True)
    command.add_argument("--checkpoint-before", required=True)
    command.add_argument("--checkpoint-after", required=True)
    command.add_argument("--loads", required=True)
    command.add_argument("--control-resources", required=True)
    command.add_argument("--resume-resources", required=True)
    command.add_argument("--output", required=True)
    command.set_defaults(func=collect_checkpoint_resume)
    command = sub.add_parser("assemble-checkpoint-case")
    command.add_argument("--candidate", required=True)
    command.add_argument("--probe", required=True)
    command.add_argument("--profile", choices=PROFILES, required=True)
    command.add_argument("--run-id", required=True)
    command.add_argument("--proof", required=True)
    command.add_argument("--inputs-before", required=True)
    command.add_argument("--inputs-after", required=True)
    command.add_argument("--environment-before", required=True)
    command.add_argument("--environment-after", required=True)
    command.add_argument("--output", required=True)
    command.set_defaults(func=assemble_checkpoint_case)
    command = sub.add_parser("assemble-failure-case")
    command.add_argument("--candidate", required=True)
    command.add_argument("--probe", required=True)
    command.add_argument("--profile", choices=PROFILES, required=True)
    command.add_argument("--run-id", required=True)
    command.add_argument("--directory", required=True)
    command.add_argument("--training-directory", required=True)
    command.add_argument("--fault", required=True)
    command.add_argument("--weights", required=True)
    command.add_argument("--resources", required=True)
    command.add_argument("--inputs-before", required=True)
    command.add_argument("--inputs-after", required=True)
    command.add_argument("--environment-before", required=True)
    command.add_argument("--environment-after", required=True)
    command.add_argument("--output", required=True)
    command.set_defaults(func=assemble_failure_case)
    args = parser.parse_args()
    try:
        return args.func(args) or 0
    except (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError, ET.ParseError) as error:
        print(f"BLOCKED: {type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
