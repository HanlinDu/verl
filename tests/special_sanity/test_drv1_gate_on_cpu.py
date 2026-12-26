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
"""#3 verifier regressions. All GPU fixtures are synthetic, never GPU execution evidence."""

import ast
import asyncio
import copy
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import os
import runpy
import shutil
import signal
import subprocess
import sys
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import pytest

SPEC = importlib.util.spec_from_file_location("drv1_verify", Path(__file__).parents[2] / "scripts/drv1/verify.py")
verify = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verify)


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


@pytest.fixture
def evidence(tmp_path):
    """Build synthetic collection/JUnit covering the selected modules, not a claimed real run."""
    candidate = {
        "schema": verify.SCHEMA,
        "repository": verify.REPOSITORY,
        "policy_sha256": verify.policy_digest(),
        "pr": 99,
        "merge_sha": "a" * 40,
        "tree": "b" * 40,
        "base_sha": "c" * 40,
        "head_sha": "d" * 40,
    }
    nodes = [name + "::test_synthetic_fixture" for name in sorted(verify.expected_test_files())]
    (tmp_path / "collection.log").write_text("\n".join(nodes) + "\n")
    (tmp_path / "pytest.log").write_text("Synthetic validation fixture, not CPU acceptance.\n")
    root = ET.Element("testsuites")
    suite = ET.SubElement(root, "testsuite", tests=str(len(nodes)), failures="0", errors="0")
    for node in nodes:
        classname, name = verify.junit_identity(node)
        ET.SubElement(suite, "testcase", classname=classname, name=name)
    ET.ElementTree(root).write(tmp_path / "junit.xml")
    checks = [
        {
            "argv": [sys.executable, "-m", "pytest", "--collect-only", "-q", *verify.CPU_SUITES],
            "exit_code": 0,
            "log": "collection.log",
            "sha256": verify.digest(tmp_path / "collection.log"),
        },
        {
            "argv": [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-rs",
                *verify.CPU_SUITES,
                "--junitxml=" + str(tmp_path / "junit.xml"),
            ],
            "exit_code": 0,
            "log": "pytest.log",
            "sha256": verify.digest(tmp_path / "pytest.log"),
        },
    ]
    report = {
        "schema": verify.SCHEMA,
        "verifier_sha256": verify.tool_digest(),
        "kind": "cpu",
        "policy_sha256": verify.policy_digest(),
        "status": "passed",
        "clean": True,
        "sha": candidate["merge_sha"],
        "tree": candidate["tree"],
        "checks": checks,
        "test_suites": list(verify.CPU_SUITES),
        "environment": {
            "system": "Linux",
            "machine": "x86_64",
            "implementation": "CPython",
            "python": "3.12.16 synthetic",
            "packages": [f"{name}=={version}" for name, version in verify.locked_versions().items()],
            "requirements_sha256": verify.digest(Path(verify.__file__).with_name("requirements-cpu.txt")),
            "build_requirements_sha256": verify.digest(Path(verify.__file__).with_name("requirements-build.txt")),
        },
        "junit_sha256": verify.digest(tmp_path / "junit.xml"),
    }
    return candidate, report, tmp_path


def test_complete_cpu_fixture_passes_validator_only(evidence):
    candidate, report, directory = evidence
    assert not verify.report_errors(report, candidate, "cpu", directory)


@pytest.mark.parametrize("artifact", ["pytest.log", "collection.log", "junit.xml"])
def test_cpu_artifacts_must_match_their_recorded_hash(evidence, artifact):
    candidate, report, directory = evidence
    (directory / artifact).write_text("changed after validation")
    assert verify.report_errors(report, candidate, "cpu", directory)


@pytest.mark.parametrize(
    "field,value",
    [
        ("sha", "e" * 40),
        ("tree", "f" * 40),
        ("clean", False),
        ("status", "failed"),
        ("schema", 1),
        ("verifier_sha256", "f" * 64),
    ],
)
def test_stale_or_failed_cpu_evidence_is_blocked(evidence, field, value):
    candidate, report, directory = evidence
    report[field] = value
    assert verify.report_errors(report, candidate, "cpu", directory)


@pytest.mark.parametrize(
    "fault",
    [
        "summary_only",
        "summary_mismatch",
        "hidden_failure",
        "duplicate",
        "missing_collected_case",
        "missing_module",
        "unapproved_skip",
        "skip_name_in_wrong_module",
        "wrong_command",
        "wrong_platform",
    ],
)
def test_cpu_report_cannot_hide_omitted_or_failed_tests(evidence, fault):
    candidate, report, directory = evidence
    root = ET.parse(directory / "junit.xml").getroot()
    suite = root.find("testsuite")
    first = suite.find("testcase")
    if fault == "summary_only":
        suite.clear()
        suite.set("tests", "100")
    elif fault == "summary_mismatch":
        suite.set("tests", "100000")
    elif fault == "hidden_failure":
        ET.SubElement(first, "failure", message="not reflected in summary")
    elif fault == "duplicate":
        suite.append(copy.deepcopy(first))
        suite.set("tests", str(len(list(suite))))
    elif fault in {"missing_collected_case", "missing_module"}:
        suite.remove(first)
        suite.set("tests", str(len(list(suite))))
        if fault == "missing_module":
            rows = (directory / "collection.log").read_text().splitlines()[1:]
            (directory / "collection.log").write_text("\n".join(rows) + "\n")
            report["checks"][0]["sha256"] = verify.digest(directory / "collection.log")
    elif fault in {"unapproved_skip", "skip_name_in_wrong_module"}:
        ET.SubElement(first, "skipped")
        if fault == "skip_name_in_wrong_module":
            first.set("name", "test_paged_state_dict_can_be_read_back_as_local_pinned_pages")
    elif fault == "wrong_command":
        report["checks"][1]["argv"].insert(-1, "-k=only_one")
    else:
        report["environment"]["system"] = "Darwin"
    ET.ElementTree(root).write(directory / "junit.xml")
    report["junit_sha256"] = verify.digest(directory / "junit.xml")
    assert verify.report_errors(report, candidate, "cpu", directory)


def test_only_the_known_qualified_pin_memory_skip_is_allowed(evidence):
    candidate, report, directory = evidence
    classname = "tests.experimental.one_step_off_policy.test_staging_backend_on_cpu"
    name = "test_paged_state_dict_can_be_read_back_as_local_pinned_pages"
    root = ET.parse(directory / "junit.xml").getroot()
    case = next(item for item in root.iter("testcase") if item.get("classname") == classname)
    case.set("name", name)
    ET.SubElement(case, "skipped", message="accelerator pin-memory support unavailable")
    ET.ElementTree(root).write(directory / "junit.xml")
    module = classname.replace(".", "/") + ".py"
    content = (
        (directory / "collection.log").read_text().replace(module + "::test_synthetic_fixture", module + "::" + name)
    )
    (directory / "collection.log").write_text(content)
    report["junit_sha256"] = verify.digest(directory / "junit.xml")
    report["checks"][0]["sha256"] = verify.digest(directory / "collection.log")
    assert not verify.report_errors(report, candidate, "cpu", directory)


@pytest.mark.parametrize(
    "paths,expected",
    [
        (["DRV1_INTEGRATION.md", "scripts/drv1/verify.py"], True),
        (["docs/start/install.rst"], True),
        (["docs/conf.py"], False),
        (["scripts/drv1/arbitrary_runtime.py"], False),
        ([], False),
        (["verl/experimental/one_step_off_policy/ray_trainer.py"], False),
        (["requirements.txt"], False),
        (["examples/train.sh"], False),
        (["DRV1_INTEGRATION.md", "verl/workers/engine_workers.py"], False),
    ],
)
def test_runtime_change_cannot_use_documentation_exemption(paths, expected):
    assert verify.governance_only(paths) is expected


def set_nested(config, path, value):
    parts = path.split(".")
    for key in parts[:-1]:
        config = config.setdefault(key, {})
    config[parts[-1]] = value


def refresh_case(report, reviews, directory, name):
    """Rehash intentionally edited synthetic data so negative tests exercise semantics."""
    check = next(item for item in report["checks"] if item["case"] == name)
    case_dir = directory / name
    record = verify.load(case_dir / "case.json")
    record["artifacts"] = {item.name: verify.digest(item) for item in case_dir.iterdir() if item.name != "case.json"}
    write(case_dir / "case.json", record)
    check["case_sha256"] = verify.digest(case_dir / "case.json")
    reviews[name]["case_sha256"] = check["case_sha256"]


def gpu_fixture(evidence):
    """Synthetic multi-node fixtures only; no CUDA is used or claimed by these tests."""
    candidate, _cpu, directory = evidence
    profile = "h20-16"
    probe = {
        "schema": verify.SCHEMA,
        "kind": "nccl-probe",
        "policy_sha256": verify.policy_digest(),
        "probe_code_sha256": verify.digest(Path(verify.__file__).with_name("nccl_probe.py")),
        "profile": profile,
        "status": "passed",
        "clean": True,
        "verifier_sha256": verify.tool_digest(),
        "tree": candidate["tree"],
        "sha": candidate["merge_sha"],
        "checks": ["all_reduce", "broadcast", "all_gather", "ring_p2p"],
        "ranks": [
            {
                "rank": rank,
                "local_rank": rank % 8,
                "host": "synthetic-node" + str(rank // 8),
                "uuid": f"GPU-00000000-0000-0000-0000-{rank + 1:012x}",
                "gpu": "NVIDIA H20",
                "tree": candidate["tree"],
                "sha": candidate["merge_sha"],
                "clean": True,
            }
            for rank in range(16)
        ],
    }
    plan = {name: [sys.executable, "-c", "print('synthetic fixture only')"] for name in verify.CASES}
    write(directory / "probe.json", probe)
    write(directory / "plan.json", plan)
    report = {
        "schema": verify.SCHEMA,
        "kind": "gpu",
        "policy_sha256": verify.policy_digest(),
        "profile": profile,
        "candidate": candidate,
        "status": "collected",
        "clean": True,
        "sha": candidate["merge_sha"],
        "tree": candidate["tree"],
        "verifier_sha256": verify.tool_digest(),
        "checks": [],
        "probe": probe,
        "plan": plan,
        "probe_sha256": verify.digest(directory / "probe.json"),
        "plan_sha256": verify.digest(directory / "plan.json"),
    }
    reviews = {}
    for name in verify.CASES:
        case_dir = directory / name
        case_dir.mkdir()
        run_id = "synthetic-" + name
        log = directory / (name + ".log")
        log.write_text("Synthetic validation data; NOT A REAL GPU RUN\n")
        check = {
            "case": name,
            "run_id": run_id,
            "argv": plan[name],
            "exit_code": 1 if name == "failure-cleanup" else 0,
            "log": log.name,
            "sha256": verify.digest(log),
        }
        report["checks"].append(check)
        bindings = {"model_revision": "e" * 40, "data_revision": "f" * 64, "environment_id": "sha256:" + "0" * 64}
        config = {
            **verify.case_configuration(name),
            **bindings,
            "record_weight_sync": True,
            "hydra": {},
            "environment": {
                "VERL_STARTUP_FUSED_FIRST_BATCH": "1" if verify.case_configuration(name)["startup_fused"] else "0"
            },
        }
        for key, path in verify.FEATURE_PATHS.items():
            set_nested(config["hydra"], path, config[key])
        set_nested(config["hydra"], "actor_rollout_ref.rollout.checkpoint_engine.record_weight_sync", True)
        set_nested(config["hydra"], "trainer.total_training_steps", 6)
        set_nested(config["hydra"], "trainer.nnodes", 2)
        set_nested(config["hydra"], "rollout.nnodes", 2)
        set_nested(config["hydra"], "trainer.n_gpus_per_node", 2 if config["startup_fused"] else 4)
        set_nested(config["hydra"], "rollout.n_gpus_per_node", 6 if config["startup_fused"] else 4)
        set_nested(config["hydra"], "actor_rollout_ref.rollout.n_gpus_per_node", 6 if config["startup_fused"] else 4)
        set_nested(config["hydra"], "trainer.unified_trace.enable", True)
        set_nested(config["hydra"], "actor_rollout_ref.model.path", "synthetic-model-not-downloaded")
        set_nested(config["hydra"], "actor_rollout_ref.actor.strategy", "fsdp2")
        set_nested(config["hydra"], "trainer.dynamic_resize.handoff.backend", "gpu_direct")
        set_nested(config["hydra"], "data.train_files", ["synthetic-data-not-loaded.parquet"])
        set_nested(config["hydra"], "data.train_batch_size", 16)
        set_nested(config["hydra"], "actor_rollout_ref.rollout.n", 2)
        set_nested(config["hydra"], "algorithm.adv_estimator", "gae" if name == "critic-gae" else "grpo")
        write(case_dir / "resolved-config.json", config)
        steps = 1 if name == "failure-cleanup" else 6
        transitions = (
            [] if name in {"disabled", "fixed-layout", "failure-cleanup"} else verify.expected_transitions(profile)
        )
        for artifact in ("raw-trace.log", "analysis.log", "sampling.log", "state.log", "job.log"):
            (case_dir / artifact).write_text("synthetic artifact; no hardware execution\n")
        write(
            case_dir / "trace.json",
            {
                "candidate": candidate,
                "run_id": run_id,
                "status": "expected_failure" if name == "failure-cleanup" else "passed",
                "steps_completed": steps,
                "analysis_exit_code": 1 if name == "failure-cleanup" else 0,
                "failure_injected": name == "failure-cleanup",
                "failure_stage": "resize" if name == "failure-cleanup" else None,
                "error_type": "RuntimeError" if name == "failure-cleanup" else None,
                "transitions": transitions,
                "log": "raw-trace.log",
                "sha256": verify.digest(case_dir / "raw-trace.log"),
                "analysis_log": "analysis.log",
                "analysis_sha256": verify.digest(case_dir / "analysis.log"),
                "analyzer_sha256": {name: verify.digest(Path(name)) for name in verify.ANALYZER_FILES},
            },
        )
        write(
            case_dir / "resources.json",
            {
                "candidate": candidate,
                "run_id": run_id,
                "status": "released",
                "errors": [],
                "case": name,
                "profile": profile,
                "process_scope": "linux-subreaper",
                "descendant_barrier": "no-children",
                "job_exit_code": check["exit_code"],
                "job_log": "job.log",
                "job_log_sha256": verify.digest(case_dir / "job.log"),
                "job_processes_remaining": [],
                "gpus": [
                    {
                        "uuid": rank["uuid"],
                        "observed_uuid": rank["uuid"],
                        "host": rank["host"],
                        "baseline_mib": 0,
                        "final_mib": 0,
                        "job_pids_remaining": [],
                        "observed_gpu_pids_remaining": [],
                    }
                    for rank in probe["ranks"]
                ],
                "sampling_log": "sampling.log",
                "sampling_sha256": verify.digest(case_dir / "sampling.log"),
            },
        )
        write(
            case_dir / "state.json",
            {
                "candidate": candidate,
                "run_id": run_id,
                "status": "aborted"
                if name == "failure-cleanup"
                else "not_applicable"
                if name in {"disabled", "fixed-layout"}
                else "passed",
                "comparison": "no_layout_transition" if name in {"disabled", "fixed-layout"} else "gpu_direct_transfer",
                "switches": [],
                "layout_committed": name != "failure-cleanup",
                "components": []
                if name in {"disabled", "fixed-layout"}
                else ["model", "optimizer", "scheduler", "critic"],
                "log": "state.log",
                "sha256": verify.digest(case_dir / "state.log"),
            },
        )
        if name != "failure-cleanup":
            updates = [
                {
                    "name": "actor_update_end",
                    "run_id": f"synthetic-native-{name}-{int(name == 'checkpoint-resume' and step > 3)}",
                    "source": "synthetic-driver",
                    "seq": step,
                    "ns": step * 100,
                    "step": step,
                    "batch": step if name != "checkpoint-resume" or step <= 3 else step - 3,
                    "version_before": step - 1,
                    "version_after": step,
                    "metrics": {"actor/pg_loss": 0.1, "actor/grad_norm": 1.0, "actor/lr": 1e-6},
                }
                for step in range(1, 7)
            ]
            if name != "checkpoint-resume":
                events = synthetic_normal_events(name, profile)
                updates = [event for event in events if event["name"] == "actor_update_end"]
                raw_state_events = [
                    event
                    for event in events
                    if event["name"] in {"resize_switch_begin", "resize_switch_end", "resize_state_check"}
                ]
                write(
                    case_dir / "state.log",
                    {
                        "case_binding": {"candidate": candidate, "run_id": run_id, "case": name, "profile": profile},
                        "events": raw_state_events,
                        "checks": [event for event in raw_state_events if event["name"] == "resize_state_check"],
                    },
                )
                derived = verify.normal_state_evidence(events, name, profile, 6, candidate, run_id)
                write(
                    case_dir / "state.json",
                    {**derived["state"], "log": "state.log", "sha256": verify.digest(case_dir / "state.log")},
                )
            write(
                case_dir / "native-training.json",
                {
                    "case_binding": {"candidate": candidate, "run_id": run_id, "case": name, "profile": profile},
                    "updates": updates,
                },
            )
            write(
                case_dir / "training.json",
                {
                    "candidate": candidate,
                    "run_id": run_id,
                    "updates": verify.native_training_updates(updates, 1, 6, 0),
                    "log": "native-training.json",
                    "sha256": verify.digest(case_dir / "native-training.json"),
                },
            )
        if name == "checkpoint-resume":
            binding = {"candidate": candidate, "run_id": run_id, "case": name, "profile": profile}
            raw = synthetic_checkpoint_evidence(binding)
            for phase in ("control", "resume"):
                overrides = raw[phase]["config"]["configuration"]
                full = copy.deepcopy(config["hydra"])
                full["trainer"].update(overrides["trainer"])
                full["rollout"].update(overrides["rollout"])
                set_nested(full, "actor_rollout_ref.rollout.n_gpus_per_node", full["rollout"]["n_gpus_per_node"])
                raw[phase]["config"]["configuration"] = full
            config["hydra"] = raw["control"]["config"]["configuration"]
            config["environment"] = raw["control"]["config"]["environment"]
            raw["control"]["resources"] = verify.load(case_dir / "resources.json")
            raw["resume"]["resources"] = {
                **copy.deepcopy(raw["control"]["resources"]),
                "run_id": raw["resume_run_id"],
            }
            write(case_dir / "resolved-config.json", config)
            trace = verify.load(case_dir / "trace.json")
            trace.update(raw["control"]["trace"])
            write(case_dir / "trace.json", trace)
            observations = verify.checkpoint_resume_observations(raw, binding)
            control_updates = [event for event in raw["control"]["events"] if event["name"] == "actor_update_end"]
            write(case_dir / "native-training.json", {"case_binding": binding, "updates": control_updates})
            training = verify.load(case_dir / "training.json")
            training["updates"] = observations["phases"]["control"]["updates"]
            training["sha256"] = verify.digest(case_dir / "native-training.json")
            write(case_dir / "training.json", training)
            state = verify.load(case_dir / "state.json")
            state["switches"] = observations["phases"]["control"]["switches"]
            write(case_dir / "state.json", state)
            write_synthetic_checkpoint_bundle(case_dir, raw)
            write(case_dir / "resources.json", raw["control"]["resources"])
            trace.update(raw["control"]["trace"])
            write(case_dir / "trace.json", trace)
            for name_in_phase in ("trace-native.tar", "analysis.log"):
                (case_dir / name_in_phase).write_bytes((case_dir / ("control-" + name_in_phase)).read_bytes())
        if name == "failure-cleanup":
            binding = {"candidate": candidate, "run_id": run_id, "case": name, "profile": profile}
            raw = synthetic_failure_evidence(binding)
            job_text = "RuntimeError: " + raw["fault"]["message"] + "\n"
            (case_dir / "job.log").write_text(job_text)
            resources = verify.load(case_dir / "resources.json")
            resources["job_log_sha256"] = verify.digest(case_dir / "job.log")
            write(case_dir / "resources.json", resources)
            write_synthetic_failure_bundle(case_dir, raw, config)
            trace = verify.load(case_dir / "trace.json")
            trace.update(
                native_run_id=raw["clock"]["run_id"],
                log="trace-native.tar",
                sha256=verify.digest(case_dir / "trace-native.tar"),
                analysis_sha256=verify.digest(case_dir / "analysis.log"),
            )
            write(case_dir / "trace.json", trace)
            state = verify.load(case_dir / "state.json")
            state.update(log="failure-native.json", sha256=verify.digest(case_dir / "failure-native.json"))
            write(case_dir / "state.json", state)
        write(
            case_dir / "case.json",
            {
                "schema": verify.SCHEMA,
                "candidate": candidate,
                "profile": profile,
                "case": name,
                "run_id": run_id,
                **bindings,
                "steps_completed": steps,
                "phase_executed_updates": {"control": 6, "resume": 3} if name == "checkpoint-resume" else None,
                "transitions": transitions,
                "startup_transition": [4, 12, 8, 8] if config["startup_fused"] else None,
            },
        )
        reviews[name] = {
            "reviewed_by": "SYNTHETIC FIXTURE",
            "notes": "No GPU execution took place.",
            "run_id": run_id,
            "log_sha256": check["sha256"],
            "post_resize_training": True,
            "checkpoint_resume": True,
            "critic_state_consistent": True,
            "original_failure_preserved": True,
            "layout_not_committed": True,
            "no_successful_weight_publish": True,
            "finite_loss": True,
            **dict.fromkeys(verify.OBSERVATIONS, True),
        }
        refresh_case(report, reviews, directory, name)
    return candidate, report, directory, reviews


def test_complete_synthetic_gpu_evidence_passes_validator_only(evidence):
    candidate, report, directory, reviews = gpu_fixture(evidence)
    assert not verify.gpu_errors(report, candidate, "h20-16", directory, reviews)


def synthetic_normal_events(case, profile="h20-8"):
    """Only event-contract fixtures: verified flags here are not GPU state evidence."""
    events = []

    def mark(name, step, stamp, **fields):
        events.append(
            {
                "name": name,
                "run_id": "synthetic-native",
                "source": "synthetic-driver",
                "seq": len(events),
                "ns": stamp,
                "step": step,
                **fields,
            }
        )

    def switch(step, stamp, kind, layout):
        fields = dict(zip(("from_actor", "from_rollout", "to_actor", "to_rollout"), layout, strict=True))
        mark("resize_switch_begin", step, stamp, switch_kind=kind, **fields)
        for offset, role in enumerate(("actor", "critic") if case == "critic-gae" else ("actor",), 1):
            mark(
                "resize_state_check",
                step,
                stamp + offset,
                role=role,
                old_ranks=list(range(layout[0])),
                new_ranks=list(range(layout[2])),
                verified=1,
                tensor_count=2,
                optimizer_tensor_count=0 if kind == "startup_restore" else 4,
                verified_scalar_count=3,
            )
        mark("resize_switch_end", step, stamp + 4, switch_kind=kind, success=True, **fields)

    if verify.case_configuration(case)["startup_fused"]:
        switch(1, 10, "startup_restore", [value * verify.PROFILES[profile][1] for value in (2, 6, 4, 4)])
    for step in range(1, 7):
        mark(
            "actor_update_end",
            step,
            step * 100,
            batch=step,
            version_before=step - 1,
            version_after=step,
            metrics={"actor/pg_loss": 0.1, "actor/grad_norm": 1.0, "actor/lr": 1e-6},
        )
        if case not in {"disabled", "fixed-layout"} and step in (2, 4):
            switch(step, step * 100 + 10, "scheduled", verify.expected_transitions(profile)[0 if step == 2 else 1])
    return events


def synthetic_failure_evidence(binding):
    """A failed CPU driver prefix and fake weight observations, never a GPU failure result."""
    root = Path(__file__).resolve().parents[2]
    harness = runpy.run_path(str(root / "tests/experimental/one_step_off_policy/test_unified_trace_runtime_on_cpu.py"))
    clock, events, fault = harness["_precheck_failure_events"]()
    world = 8 * verify.PROFILES[binding["profile"]][1]
    clock.update(origin="driver", case_binding=binding)
    fault.update(
        case_binding=binding,
        run_id=binding["run_id"],
        world_size=world,
        old_ranks=list(range(world // 2)),
        new_ranks=list(range(3 * world // 4)),
        record_dir="/synthetic/fault",
        message=f"DRV1_RESIZE_PRECHECK_FAULT:{binding['run_id']}:rank0",
    )
    for index, event in enumerate(events):
        event.update(seq=index, case_binding=binding)
        if event["name"] == "resize_switch_begin":
            event.update(from_actor=world // 2, from_rollout=world // 2, to_actor=3 * world // 4, to_rollout=world // 4)
        if event["name"] == "resize_proposal":
            event.update(target_actor=3 * world // 4, target_rollout=world // 4)
        if event["name"] == "actor_update_end":
            event["metrics"] = {"actor/pg_loss": 0.0, "actor/grad_norm": 0.0, "actor/lr": 1e-6}
    prefix = harness["audit"].analyze_failure_prefix(clock, events, fault)
    records = [
        {
            "event": "weight_apply_complete",
            "sync_id": event["sync_id"],
            "weight_version": event["weight_version"],
            "process_incarnation": f"synthetic-inference-process-{rank}",
            "inference_device_uuid": f"GPU-00000000-0000-0000-0000-{rank + 1:012x}",
            "loaded_models": [{"proof_strength": "sampled-match", "exact_compare_count": 1}],
        }
        for event in events
        if event["name"] == "sync_outer_begin"
        for rank in range(world // 2, world)
    ]
    return {
        "case_binding": binding,
        "clock": clock,
        "fault": fault,
        "prefix": prefix,
        "events": events,
        "weight_records": records,
        "disk_checkpoint_entries": [],
    }


def write_synthetic_failure_bundle(directory, raw, config):
    """Retain explicit fake producer bytes for gate tests, never hardware evidence."""
    binding = raw["case_binding"]
    raw["config"] = {
        "case_binding": binding,
        "source": raw["clock"]["source"],
        "configuration": config["hydra"],
        "environment": config["environment"],
        "redacted_paths": [],
    }
    config_payload = json.dumps(raw["config"]).encode()
    raw["events"].insert(
        0,
        {
            **raw["events"][0],
            "name": "driver_config",
            "ns": raw["clock"]["start_mono_ns"],
            "filename": "resolved-config.json",
            "sha256": hashlib.sha256(config_payload).hexdigest(),
        },
    )
    for index, event in enumerate(raw["events"]):
        event["seq"] = index
    payloads = {
        "host-clock.json": json.dumps(raw["clock"]).encode(),
        "resolved-config.json": config_payload,
        "events-driver-00000000.jsonl": "".join(json.dumps(event) + "\n" for event in raw["events"]).encode(),
    }
    with tarfile.open(directory / "trace-native.tar", "w") as archive:
        for name, payload in payloads.items():
            member = tarfile.TarInfo(name)
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))
    write(
        directory / "native-source.json",
        {
            "case_binding": binding,
            "source_sha256": {name: hashlib.sha256(payload).hexdigest() for name, payload in payloads.items()},
            "verifier_sha256": verify.tool_digest(),
        },
    )
    write(directory / "failure-native.json", raw)
    write(directory / "fault.json", raw["fault"])
    write(directory / "failure-prefix.json", raw["prefix"])
    weights = "observed-weight-sync-synthetic.jsonl"
    (directory / weights).write_text("".join(json.dumps(record) + "\n" for record in raw["weight_records"]))
    (directory / "analysis.log").write_text("synthetic: expected one training_complete; found 0\n")
    paths = [
        "failure-native.json",
        "fault.json",
        "failure-prefix.json",
        "native-source.json",
        "trace-native.tar",
        "analysis.log",
        "resources.json",
        "job.log",
        "sampling.log",
        weights,
    ]
    observed = verify.failure_observations(raw, binding, (directory / "job.log").read_text())
    write(
        directory / "failure.json",
        {
            **observed,
            "log": "failure-native.json",
            "sha256": verify.digest(directory / "failure-native.json"),
            "weight_files": [weights],
            "artifacts": {name: verify.digest(directory / name) for name in paths},
        },
    )


def test_controlled_failure_evidence_keeps_zero_signal_updates_distinct_from_successful_training(evidence):
    candidate, _report, _directory = evidence
    binding = {"candidate": candidate, "run_id": "f" * 32, "case": "failure-cleanup", "profile": "h20-8"}
    raw = synthetic_failure_evidence(binding)
    observed = verify.failure_observations(raw, binding, "RuntimeError: " + raw["fault"]["message"])
    assert observed["status"] == "expected_failure"
    assert observed["layout_committed"] is False
    assert len(observed["completed_actor_updates"]) == 2
    assert len(observed["validated_sync_ids"]) == 3


@pytest.mark.parametrize(
    "fault",
    [
        "wrong_marker",
        "wrong_clock",
        "committed",
        "disk",
        "missing_weights",
        "new_publication",
        "wrong_weight_version",
        "missing_device",
        "duplicate_device",
    ],
)
def test_controlled_failure_rejects_ordinary_or_incomplete_errors(evidence, fault):
    candidate, _report, _directory = evidence
    binding = {"candidate": candidate, "run_id": "f" * 32, "case": "failure-cleanup", "profile": "h20-8"}
    raw = synthetic_failure_evidence(binding)
    job_text = "RuntimeError: " + raw["fault"]["message"]
    if fault == "wrong_marker":
        job_text = "RuntimeError: unrelated worker crash"
    elif fault == "wrong_clock":
        raw["fault"]["time_namespace"] = "time:[other]"
    elif fault == "committed":
        raw["events"].append({**raw["events"][-1], "name": "resize_switch_end"})
    elif fault == "disk":
        raw["disk_checkpoint_entries"] = ["global_step_2"]
    elif fault == "missing_weights":
        raw["weight_records"] = []
    elif fault == "new_publication":
        raw["weight_records"].append({**raw["weight_records"][0], "sync_id": "unproven-sync"})
    elif fault == "wrong_weight_version":
        raw["weight_records"][0]["weight_version"] = 99
    elif fault == "missing_device":
        raw["weight_records"].pop(0)
    else:
        raw["weight_records"][0]["inference_device_uuid"] = raw["weight_records"][1]["inference_device_uuid"]
    with pytest.raises(ValueError):
        verify.failure_observations(raw, binding, job_text)


def synthetic_checkpoint_evidence(binding):
    """A deliberately synthetic multi-phase fixture, never a checkpoint loaded on GPUs."""
    candidate, run_id, profile = binding["candidate"], binding["run_id"], binding["profile"]
    nodes = verify.PROFILES[profile][1]
    world = 6 * nodes
    resume_run_id = "e" * 32 if run_id != "e" * 32 else "f" * 32
    directory = "/synthetic/control/global_step_3"
    prompt_hashes = {step: hashlib.sha256(f"synthetic-prompt-{step}".encode()).hexdigest() for step in range(1, 7)}
    data_hash = hashlib.sha256(b"synthetic data state").hexdigest()
    metadata = {
        "schema": 1,
        "case_binding": binding,
        "boundary": "after_consumed_batch",
        "pending_rollout": "regenerate_after_resume",
        "global_step": 3,
        "epoch": 0,
        "steps_per_epoch": 4,
        "batch_size": 24,
        "num_workers": 0,
        "actor_updates_completed": 3,
        "critic_warmup": 0,
        "data_sha256": data_hash,
        "last_input_sha256": prompt_hashes[3],
    }
    metadata_text = json.dumps(metadata, sort_keys=True) + "\n"
    files = {
        f"actor/{component}_world_size_{world}_rank_{rank}.pt": {
            "size_bytes": 1,
            "sha256": hashlib.sha256(f"synthetic-{component}-{rank}".encode()).hexdigest(),
        }
        for component in ("model", "optim", "extra_state")
        for rank in range(world)
    }
    files["data.pt"] = {"size_bytes": 20, "sha256": data_hash}
    files["drv1-dataloader.json"] = {
        "size_bytes": len(metadata_text.encode()),
        "sha256": hashlib.sha256(metadata_text.encode()).hexdigest(),
    }
    raw = {
        "case_binding": binding,
        "resume_run_id": resume_run_id,
        "checkpoint": {
            "path": directory,
            "files_before": files,
            "files_after": copy.deepcopy(files),
            "metadata": metadata,
            "metadata_text": metadata_text,
        },
    }
    for phase, first, initial in (("control", 1, 4), ("resume", 4, 6)):
        phase_binding = {**binding, "run_id": run_id if phase == "control" else resume_run_id}
        events = synthetic_normal_events("resize", profile)
        if phase == "resume":
            events = [event for event in events if event["step"] >= 4]
        for event in events:
            event["run_id"] = "synthetic-" + phase
        events.append(
            {
                "name": "fit_begin",
                "run_id": "synthetic-" + phase,
                "source": "synthetic-driver",
                "ns": 0,
                "seq": 0,
                "actor_updates_before": first - 1,
            }
        )
        for step in range(first, 7):
            events.append(
                {
                    "name": "dataloader_batch_consumed",
                    "run_id": "synthetic-" + phase,
                    "source": "synthetic-driver",
                    "ns": step * 100 - 1,
                    "seq": 0,
                    "step": step,
                    "batch": step,
                    "epoch": (step - 1) // 4,
                    "input_sha256": prompt_hashes[step],
                }
            )
        events.append(
            {
                "name": "dataloader_checkpoint_saved" if phase == "control" else "dataloader_checkpoint_loaded",
                "run_id": "synthetic-" + phase,
                "source": "synthetic-driver",
                "ns": 305 if phase == "control" else 350,
                "seq": 0,
                "step": 3,
                "epoch": 0,
                "actor_updates_completed": 3,
                "data_sha256": data_hash,
                "input_sha256": prompt_hashes[3],
                "boundary": "after_consumed_batch",
                "pending_rollout": "regenerate_after_resume",
            }
        )
        events.sort(key=lambda event: event["ns"])
        for index, event in enumerate(events):
            event["seq"] = index
        hydra = {
            "trainer": {
                "total_training_steps": 6,
                "critic_warmup": 0,
                "nnodes": nodes,
                "n_gpus_per_node": initial,
                "save_freq": 3 if phase == "control" else -1,
                "resume_mode": "disable" if phase == "control" else "resume_path",
                "resume_from_path": None if phase == "control" else directory,
            },
            "rollout": {"nnodes": nodes, "n_gpus_per_node": 8 - initial},
            "actor_rollout_ref": {
                "actor": {"strategy": "fsdp2"},
                "rollout": {"n_gpus_per_node": 8 - initial},
            },
            "algorithm": {"adv_estimator": "grpo"},
            "data": {"train_files": "/synthetic/shared/train.parquet", "train_batch_size": 24},
        }
        raw[phase] = {
            "events": events,
            "config": {
                "case_binding": phase_binding,
                "configuration": hydra,
                "environment": {
                    "VERL_RESIZE_VERIFY": "1",
                    "VERL_STARTUP_FUSED_FIRST_BATCH": "0",
                    "VERL_CHECKPOINT_VERIFY": "0" if phase == "control" else "1",
                    "VERL_CHECKPOINT_VERIFY_DIR": None if phase == "control" else "/synthetic/resume/load-records",
                },
            },
            "trace": {
                "candidate": candidate,
                "run_id": phase_binding["run_id"],
                "native_run_id": "synthetic-" + phase,
                "status": "passed",
                "analysis_exit_code": 0,
                "steps_completed": 6,
                "executed_steps": 7 - first,
                "transitions": verify.expected_transitions(profile)[0 if phase == "control" else 1 :],
            },
            "resources": {
                **phase_binding,
                "status": "released",
                "errors": [],
                "process_scope": "linux-subreaper",
                "descendant_barrier": "no-children",
                "job_exit_code": 0,
                "job_processes_remaining": [],
                "job_log": "job.log",
                "job_log_sha256": hashlib.sha256(b"synthetic phase log").hexdigest(),
                "sampling_log": "resource-samples.jsonl",
                "sampling_sha256": hashlib.sha256(b"synthetic samples").hexdigest(),
                "gpus": [
                    {
                        "uuid": f"GPU-00000000-0000-0000-0000-{rank + 1:012x}",
                        "observed_uuid": f"GPU-00000000-0000-0000-0000-{rank + 1:012x}",
                        "host": "synthetic-node" + str(rank // 8),
                        "baseline_mib": 0,
                        "final_mib": 0,
                        "job_pids_remaining": [],
                        "observed_gpu_pids_remaining": [],
                    }
                    for rank in range(nodes * 8)
                ],
            },
        }
    raw["rank_loads"] = [
        {
            "case_binding": {**binding, "run_id": resume_run_id},
            "checkpoint": directory + "/actor",
            "rank": rank,
            "world_size": world,
            "status": "verified",
            "components": {
                component: {
                    "algorithm": "sha256-full-local-state-v1",
                    "sha256": hashlib.sha256(f"synthetic-{component}-{rank}".encode()).hexdigest(),
                    "tensors": 0 if component == "lr_scheduler" else 2,
                    "tensor_elements": 0 if component == "lr_scheduler" else 8,
                    "tensor_bytes": 0 if component == "lr_scheduler" else 32,
                    "arrays": int(component == "rng"),
                    "scalars": 4,
                }
                for component in ("model", "optimizer", "lr_scheduler", "rng")
            },
        }
        for rank in range(world)
    ]
    return raw


def write_synthetic_checkpoint_bundle(directory, raw):
    """Materialize a self-consistent test bundle; every GPU/state value remains synthetic."""
    binding = raw["case_binding"]
    paths = {"checkpoint-native.json", "checkpoint-before.json", "checkpoint-after.json"}
    checkpoint = raw["checkpoint"]
    before = {
        "schema": verify.SCHEMA,
        "kind": "checkpoint-inputs",
        "case_binding": binding,
        "verifier_sha256": verify.tool_digest(),
        "path": checkpoint["path"],
        "files": checkpoint["files_before"],
        "metadata": checkpoint["metadata"],
        "metadata_text": checkpoint["metadata_text"],
    }
    write(directory / "checkpoint-before.json", before)
    write(
        directory / "checkpoint-after.json",
        {**before, "reference_sha256": verify.digest(directory / "checkpoint-before.json")},
    )
    for phase in ("control", "resume"):
        record = raw[phase]
        phase_binding = {**binding, "run_id": binding["run_id"] if phase == "control" else raw["resume_run_id"]}
        contents = {
            "host-clock.json": json.dumps(
                {"case_binding": phase_binding, "run_id": record["trace"]["native_run_id"]}
            ).encode(),
            "resolved-config.json": json.dumps(record["config"]).encode(),
            "events-synthetic-00000000.jsonl": "".join(json.dumps(event) + "\n" for event in record["events"]).encode(),
        }
        archive_name = phase + "-trace-native.tar"
        with tarfile.open(directory / archive_name, "w") as archive:
            for name, payload in contents.items():
                member = tarfile.TarInfo(name)
                member.size = len(payload)
                archive.addfile(member, io.BytesIO(payload))
        analysis_name = phase + "-analysis.log"
        (directory / analysis_name).write_text('{"scope":"synthetic analyzer fixture, not GPU execution"}\n')
        trace = record["trace"]
        trace.update(
            log="trace-native.tar",
            sha256=verify.digest(directory / archive_name),
            analysis_log="analysis.log",
            analysis_sha256=verify.digest(directory / analysis_name),
            analyzer_sha256={name: verify.digest(Path(name)) for name in verify.ANALYZER_FILES},
        )
        write(directory / (phase + "-trace.json"), trace)
        write(
            directory / (phase + "-collection.json"),
            {
                "status": "collected",
                "case_binding": phase_binding,
                "verifier_sha256": verify.tool_digest(),
                "source_sha256": {name: hashlib.sha256(payload).hexdigest() for name, payload in contents.items()},
            },
        )
        paths.update((archive_name, analysis_name, phase + "-trace.json", phase + "-collection.json"))
        resources = record["resources"]
        for key, checksum_key, fallback in (
            ("job_log", "job_log_sha256", b"synthetic phase log"),
            ("sampling_log", "sampling_sha256", b"synthetic samples"),
        ):
            original = directory / resources[key]
            payload = original.read_bytes() if original.exists() else fallback
            name = phase + "-" + resources[key]
            (directory / name).write_bytes(payload)
            resources[checksum_key] = verify.digest(directory / name)
            paths.add(name)
        write(directory / (phase + "-resources.json"), resources)
        paths.add(phase + "-resources.json")
    checkpoint_id = hashlib.sha256(str(Path(checkpoint["path"]) / "actor").encode()).hexdigest()
    for record in raw["rank_loads"]:
        name = f"checkpoint-load-{checkpoint_id}-{record['rank']}.json"
        write(directory / name, record)
        paths.add(name)
    write(directory / "checkpoint-native.json", raw)
    proof = {
        **verify.checkpoint_resume_observations(raw, binding),
        "log": "checkpoint-native.json",
        "sha256": verify.digest(directory / "checkpoint-native.json"),
        "artifacts": {name: verify.digest(directory / name) for name in paths},
    }
    write(directory / "checkpoint-resume.json", proof)
    return proof


def test_checkpoint_bundle_retains_the_actual_phase_and_rank_files(evidence):
    candidate, _report, directory = evidence
    binding = {"candidate": candidate, "run_id": "d" * 32, "case": "checkpoint-resume", "profile": "h20-8"}
    raw = synthetic_checkpoint_evidence(binding)
    write_synthetic_checkpoint_bundle(directory, raw)
    collected, proof = verify.read_checkpoint_bundle(directory, binding)
    assert collected == raw
    assert proof["verified_ranks"] == list(range(6))


@pytest.mark.parametrize("fault", ["missing_rank_file", "changed_phase_file", "spliced_events", "missing_inventory"])
def test_checkpoint_bundle_cannot_replace_original_records_with_a_valid_summary(evidence, fault):
    candidate, _report, directory = evidence
    binding = {"candidate": candidate, "run_id": "d" * 32, "case": "checkpoint-resume", "profile": "h20-8"}
    raw = synthetic_checkpoint_evidence(binding)
    proof = write_synthetic_checkpoint_bundle(directory, raw)
    if fault == "missing_rank_file":
        next(directory.glob("checkpoint-load-*.json")).unlink()
    elif fault == "changed_phase_file":
        (directory / "resume-analysis.log").write_text("replaced")
    elif fault == "spliced_events":
        raw["resume"]["events"][0]["extra_unproven_field"] = True
        write(directory / "checkpoint-native.json", raw)
        proof["sha256"] = proof["artifacts"]["checkpoint-native.json"] = verify.digest(
            directory / "checkpoint-native.json"
        )
        write(directory / "checkpoint-resume.json", proof)
    else:
        del proof["artifacts"]
        write(directory / "checkpoint-resume.json", proof)
    with pytest.raises((ValueError, OSError)):
        verify.read_checkpoint_bundle(directory, binding)


def test_checkpoint_bundle_does_not_read_an_unlisted_required_artifact(evidence, monkeypatch):
    candidate, _report, directory = evidence
    binding = {"candidate": candidate, "run_id": "d" * 32, "case": "checkpoint-resume", "profile": "h20-8"}
    raw = synthetic_checkpoint_evidence(binding)
    proof = write_synthetic_checkpoint_bundle(directory, raw)
    del proof["artifacts"]["checkpoint-before.json"]
    write(directory / "checkpoint-resume.json", proof)
    original = verify.load

    def guarded(path):
        if Path(path).name == "checkpoint-before.json":
            pytest.fail("Unlisted evidence must be rejected before opening it")
        return original(path)

    monkeypatch.setattr(verify, "load", guarded)
    with pytest.raises(ValueError, match="omits"):
        verify.read_checkpoint_bundle(directory, binding)


def test_checkpoint_evidence_requires_control_and_resume_as_separate_executions(evidence):
    candidate, _report, _directory = evidence
    binding = {"candidate": candidate, "run_id": "d" * 32, "case": "checkpoint-resume", "profile": "h20-8"}
    raw = synthetic_checkpoint_evidence(binding)
    result = verify.checkpoint_resume_observations(raw, binding)
    assert len(result["phases"]["control"]["updates"]) == 6
    assert len(result["phases"]["resume"]["updates"]) == 3
    assert result["verified_ranks"] == list(range(6))
    assert [item["step"] for item in result["prompt_sequence"]] == [4, 5, 6]
    assert result["verified_components"] == ["lr_scheduler", "model", "optimizer", "rng"]


def test_checkpoint_declared_topology_change_includes_resolved_rollout_alias(evidence):
    candidate, _report, _directory = evidence
    binding = {"candidate": candidate, "run_id": "d" * 32, "case": "checkpoint-resume", "profile": "h20-8"}
    raw = synthetic_checkpoint_evidence(binding)
    for phase, count in (("control", 4), ("resume", 2)):
        set_nested(raw[phase]["config"]["configuration"], "actor_rollout_ref.rollout.n_gpus_per_node", count)
    result = verify.checkpoint_resume_observations(raw, binding)
    assert result["verified_ranks"] == list(range(6))
    assert [entry["step"] for entry in result["prompt_sequence"]] == [4, 5, 6]


def test_checkpoint_equal_but_incorrect_rollout_aliases_are_rejected(evidence):
    candidate, _report, _directory = evidence
    binding = {"candidate": candidate, "run_id": "d" * 32, "case": "checkpoint-resume", "profile": "h20-8"}
    raw = synthetic_checkpoint_evidence(binding)
    for phase in ("control", "resume"):
        set_nested(raw[phase]["config"]["configuration"], "actor_rollout_ref.rollout.n_gpus_per_node", 3)
    with pytest.raises(ValueError, match="rollout topology aliases"):
        verify.checkpoint_resume_observations(raw, binding)


@pytest.mark.parametrize("phase", ["control", "resume"])
@pytest.mark.parametrize("fault", ["missing", "null", "boolean", "float", "string", "wrong_count"])
def test_checkpoint_rollout_alias_is_validated_before_topology_normalization(evidence, phase, fault):
    candidate, _report, _directory = evidence
    binding = {"candidate": candidate, "run_id": "d" * 32, "case": "checkpoint-resume", "profile": "h20-8"}
    raw = synthetic_checkpoint_evidence(binding)
    config = raw[phase]["config"]["configuration"]
    if fault == "missing":
        del config["actor_rollout_ref"]["rollout"]["n_gpus_per_node"]
    else:
        count = config["rollout"]["n_gpus_per_node"]
        value = {"null": None, "boolean": True, "float": float(count), "string": str(count), "wrong_count": 3}[fault]
        config["actor_rollout_ref"]["rollout"]["n_gpus_per_node"] = value
    with pytest.raises(ValueError, match="rollout topology aliases"):
        verify.checkpoint_resume_observations(raw, binding)


@pytest.mark.parametrize(
    "key,control,resume",
    [("temperature", 0.7, 0.8), ("tensor_model_parallel_size", 2, 1), ("dtype", "bfloat16", "float16")],
)
def test_checkpoint_topology_alias_does_not_exempt_other_rollout_settings(evidence, key, control, resume):
    candidate, _report, _directory = evidence
    binding = {"candidate": candidate, "run_id": "d" * 32, "case": "checkpoint-resume", "profile": "h20-8"}
    raw = synthetic_checkpoint_evidence(binding)
    raw["control"]["config"]["configuration"]["actor_rollout_ref"]["rollout"][key] = control
    raw["resume"]["config"]["configuration"]["actor_rollout_ref"]["rollout"][key] = resume
    with pytest.raises(ValueError, match="undeclared model/data/training"):
        verify.checkpoint_resume_observations(raw, binding)


@pytest.mark.parametrize(
    "fault",
    [
        "only_final_save",
        "different_data",
        "changed_input",
        "missing_rank",
        "duplicate_rank",
        "wrong_checkpoint",
        "missing_rng",
        "empty_optimizer",
        "wrong_counter",
        "missing_prompt",
        "wrong_prompt",
        "wrong_epoch",
        "missing_saved_marker",
        "late_load",
        "wrong_raw_metadata",
        "same_native_run",
        "same_phase_run",
        "resume_resource_leak",
        "wrong_resource_run",
        "resume_exit",
    ],
)
def test_checkpoint_evidence_rejects_spliced_incomplete_or_skipped_state(evidence, fault):
    candidate, _report, _directory = evidence
    binding = {"candidate": candidate, "run_id": "d" * 32, "case": "checkpoint-resume", "profile": "h20-8"}
    raw = synthetic_checkpoint_evidence(binding)
    if fault == "only_final_save":
        raw["control"]["config"]["configuration"]["trainer"]["save_freq"] = 6
    elif fault == "different_data":
        raw["resume"]["config"]["configuration"]["data"]["train_files"] = "/synthetic/another.parquet"
    elif fault == "changed_input":
        raw["checkpoint"]["files_after"]["data.pt"]["sha256"] = "0" * 64
    elif fault == "missing_rank":
        raw["rank_loads"].pop()
    elif fault == "duplicate_rank":
        raw["rank_loads"][-1]["rank"] = 0
    elif fault == "wrong_checkpoint":
        raw["rank_loads"][0]["checkpoint"] = "/synthetic/other/actor"
    elif fault == "missing_rng":
        del raw["rank_loads"][0]["components"]["rng"]
    elif fault == "empty_optimizer":
        raw["rank_loads"][0]["components"]["optimizer"]["tensors"] = 0
    elif fault == "wrong_counter":
        next(event for event in raw["resume"]["events"] if event["name"] == "fit_begin")["actor_updates_before"] = 0
    elif fault in {"missing_prompt", "wrong_prompt", "wrong_epoch"}:
        event = next(event for event in raw["resume"]["events"] if event["name"] == "dataloader_batch_consumed")
        if fault == "missing_prompt":
            raw["resume"]["events"].remove(event)
        elif fault == "wrong_prompt":
            event["input_sha256"] = "0" * 64
        else:
            event["epoch"] = 99
    elif fault == "missing_saved_marker":
        raw["control"]["events"] = [
            event for event in raw["control"]["events"] if event["name"] != "dataloader_checkpoint_saved"
        ]
    elif fault == "late_load":
        next(event for event in raw["resume"]["events"] if event["name"] == "dataloader_checkpoint_loaded")["ns"] = 9999
    elif fault == "wrong_raw_metadata":
        raw["checkpoint"]["metadata_text"] += " "
    elif fault == "same_phase_run":
        raw["resume_run_id"] = binding["run_id"]
    elif fault == "resume_resource_leak":
        raw["resume"]["resources"]["gpus"][0]["final_mib"] = 1
    elif fault == "wrong_resource_run":
        raw["resume"]["resources"]["run_id"] = binding["run_id"]
    elif fault == "resume_exit":
        raw["resume"]["resources"]["job_exit_code"] = 124
    else:
        for event in raw["resume"]["events"]:
            event["run_id"] = "synthetic-control"
        raw["resume"]["trace"]["native_run_id"] = "synthetic-control"
    with pytest.raises(ValueError):
        verify.checkpoint_resume_observations(raw, binding)


@pytest.fixture
def checkpoint_inputs(evidence, monkeypatch):
    candidate, _report, directory = evidence
    binding = {"candidate": candidate, "run_id": "d" * 32, "case": "checkpoint-resume", "profile": "h20-8"}
    raw = synthetic_checkpoint_evidence(binding)
    checkpoint = directory / "control" / "global_step_3"
    (checkpoint / "actor").mkdir(parents=True)
    for component in ("model", "optim", "extra_state"):
        for rank in range(6):
            (checkpoint / "actor" / f"{component}_world_size_6_rank_{rank}.pt").write_bytes(
                b"synthetic shard, not tensors"
            )
    (checkpoint / "data.pt").write_bytes(b"synthetic data state")
    (checkpoint / "drv1-dataloader.json").write_text(raw["checkpoint"]["metadata_text"])
    write(directory / "checkpoint-candidate.json", candidate)
    monkeypatch.setattr(verify, "check_candidate", lambda *_args: None)
    args = SimpleNamespace(
        candidate=directory / "checkpoint-candidate.json",
        profile="h20-8",
        run_id=binding["run_id"],
        checkpoint=checkpoint,
        reference=None,
        output=directory / "checkpoint-before.json",
    )
    return args, raw


def test_checkpoint_input_collection_hashes_actual_bytes_without_deserializing(checkpoint_inputs, capsys):
    args, _raw = checkpoint_inputs
    assert verify.freeze_checkpoint(args) == 0
    before = verify.load(args.output)
    assert before["kind"] == "checkpoint-inputs"
    assert len(before["files"]) == 20
    assert before["files"]["data.pt"]["sha256"] == verify.digest(args.checkpoint / "data.pt")
    assert "status" not in before
    original = args.output.read_bytes()
    args.reference = args.output
    args.output = args.output.with_name("checkpoint-after.json")
    assert verify.freeze_checkpoint(args) == 0
    assert verify.load(args.output)["reference_sha256"] == hashlib.sha256(original).hexdigest()
    assert args.reference.read_bytes() == original
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["manifest"] == str(args.output)


@pytest.mark.parametrize("fault", ["missing_shard", "changed_data", "symlink", "wrong_binding", "wrong_step"])
def test_checkpoint_input_collection_rejects_incomplete_or_rebound_inputs(checkpoint_inputs, fault):
    args, _raw = checkpoint_inputs
    shard = args.checkpoint / "actor" / "model_world_size_6_rank_0.pt"
    if fault == "missing_shard":
        shard.unlink()
    elif fault == "changed_data":
        (args.checkpoint / "data.pt").write_bytes(b"changed")
    elif fault == "symlink":
        source = shard.with_name("other.bin")
        shard.rename(source)
        shard.symlink_to(source)
    else:
        path = args.checkpoint / "drv1-dataloader.json"
        record = verify.load(path)
        if fault == "wrong_binding":
            record["case_binding"]["run_id"] = "e" * 32
        else:
            record["global_step"] = 4
        write(path, record)
    with pytest.raises(ValueError):
        verify.freeze_checkpoint(args)
    assert not args.output.exists()


def test_checkpoint_reference_rehashes_shards_and_rejects_changes(checkpoint_inputs):
    args, _raw = checkpoint_inputs
    assert verify.freeze_checkpoint(args) == 0
    args.reference = args.output
    args.output = args.output.with_name("changed-after.json")
    (args.checkpoint / "actor" / "optim_world_size_6_rank_0.pt").write_bytes(b"modified optimizer")
    with pytest.raises(ValueError, match="differ"):
        verify.freeze_checkpoint(args)
    assert not args.output.exists()


def test_checkpoint_resume_collector_keeps_rank_and_phase_artifacts(checkpoint_inputs, monkeypatch, capsys):
    args, raw = checkpoint_inputs
    assert verify.freeze_checkpoint(args) == 0
    before = args.output
    args.reference = before
    args.output = before.with_name("checkpoint-after.json")
    assert verify.freeze_checkpoint(args) == 0
    directory = before.parent
    loads = directory / "loads"
    loads.mkdir()
    raw["checkpoint"]["path"] = str(args.checkpoint)
    raw["resume"]["config"]["configuration"]["trainer"]["resume_from_path"] = str(args.checkpoint)
    raw["resume"]["config"]["environment"]["VERL_CHECKPOINT_VERIFY_DIR"] = str(loads)
    checkpoint_id = hashlib.sha256(str(args.checkpoint / "actor").encode()).hexdigest()
    for record in raw["rank_loads"]:
        record["checkpoint"] = str(args.checkpoint / "actor")
        write(loads / f"checkpoint-load-{checkpoint_id}-{record['rank']}.json", record)
    phases = {}
    resource_directories = {}
    for phase in ("control", "resume"):
        source = directory / phase / "native"
        source.mkdir(parents=True)
        for name in ("trace.json", "trace-native.tar", "analysis.log", "collection.json"):
            (source / name).write_text("synthetic export fixture; not GPU evidence")
        raw[phase]["trace"]["sha256"] = verify.digest(source / "trace-native.tar")
        raw[phase]["trace"]["analysis_sha256"] = verify.digest(source / "analysis.log")
        write(source / "trace.json", raw[phase]["trace"])
        phases[source] = raw[phase]
        resources = directory / phase / "resources"
        resources.mkdir()
        record = raw[phase]["resources"]
        (resources / "job.log").write_bytes(b"synthetic phase log")
        (resources / "resource-samples.jsonl").write_bytes(b"synthetic samples")
        write(resources / "resources.json", record)
        resource_directories[phase] = resources
    monkeypatch.setattr(verify, "read_native_export", lambda path, _binding: phases[path])
    monkeypatch.setattr(verify, "credential", lambda: pytest.fail("Checkpoint collection must not publish"))
    request = SimpleNamespace(
        candidate=args.candidate,
        profile=args.profile,
        run_id=args.run_id,
        resume_run_id=raw["resume_run_id"],
        control=directory / "control/native",
        resume=directory / "resume/native",
        checkpoint_before=before,
        checkpoint_after=args.output,
        loads=loads,
        control_resources=resource_directories["control"],
        resume_resources=resource_directories["resume"],
        output=directory / "collected-checkpoint",
    )
    capsys.readouterr()
    assert verify.collect_checkpoint_resume(request) == 0
    result = verify.load(request.output / "checkpoint-resume.json")
    assert result["verified_ranks"] == list(range(6))
    assert verify.artifact_valid(request.output, result["log"], result["sha256"])
    assert len(list(request.output.glob("checkpoint-load-*.json"))) == 6
    assert not (request.output / "case.json").exists()
    assert "reviewed_by" not in result


def test_gate_no_longer_accepts_a_resume_checkbox_without_checkpoint_proof(evidence):
    candidate, report, directory, reviews = gpu_fixture(evidence)
    case_dir = directory / "checkpoint-resume"
    (case_dir / "checkpoint-resume.json").unlink()
    refresh_case(report, reviews, directory, "checkpoint-resume")
    assert reviews["checkpoint-resume"]["checkpoint_resume"] is True
    assert verify.gpu_errors(report, candidate, "h20-16", directory, reviews)


@pytest.mark.parametrize(
    "case", [case for case in verify.CASES if case not in {"checkpoint-resume", "failure-cleanup"}]
)
def test_normal_state_assembly_distinguishes_real_checks_from_no_transfer(case):
    result = verify.normal_state_evidence(
        synthetic_normal_events(case), case, "h20-8", 6, {"synthetic": True}, "case-run"
    )
    assert len(result["training"]["updates"]) == 6
    state = result["state"]
    if case in {"disabled", "fixed-layout"}:
        assert state["status"] == "not_applicable"
        assert state["comparison"] == "no_layout_transition"
        assert state["components"] == state["switches"] == []
    else:
        assert state["status"] == "passed" and state["comparison"] == "gpu_direct_transfer"
        assert len(state["switches"]) == (3 if verify.case_configuration(case)["startup_fused"] else 2)
        assert ("critic" in state["components"]) is (case == "critic-gae")


@pytest.mark.parametrize(
    "fault",
    [
        "missing_step",
        "duplicate_batch",
        "wrong_version",
        "missing_metrics",
        "nan_loss",
        "zero_gradient",
        "zero_lr",
        "source",
    ],
)
def test_native_training_proof_cannot_be_reconstructed_from_incomplete_events(fault):
    events = synthetic_normal_events("disabled")
    if fault == "missing_step":
        events.pop()
    elif fault == "duplicate_batch":
        events[1]["batch"] = events[0]["batch"]
    elif fault == "wrong_version":
        events[1]["version_after"] = 0
    elif fault == "missing_metrics":
        del events[0]["metrics"]
    elif fault == "nan_loss":
        events[0]["metrics"]["actor/pg_loss"] = float("nan")
    elif fault in {"zero_gradient", "zero_lr"}:
        for event in events:
            event["metrics"]["actor/grad_norm" if fault == "zero_gradient" else "actor/lr"] = 0.0
    else:
        events[1]["source"] = "another-driver"
    with pytest.raises(ValueError):
        verify.normal_state_evidence(events, "disabled", "h20-8", 6, {}, "case-run")


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "duplicate",
        "unverified",
        "empty_optimizer",
        "wrong_ranks",
        "wrong_source",
        "outside",
        "failed_end",
        "critic",
    ],
)
def test_transfer_state_requires_exactly_one_verified_role_inside_each_switch(fault):
    case = "critic-gae" if fault == "critic" else "resize"
    events = synthetic_normal_events(case)
    check = next(event for event in events if event["name"] == "resize_state_check")
    if fault in {"missing", "critic"}:
        target = next(event for event in events if event.get("role") == "critic") if fault == "critic" else check
        events.remove(target)
    elif fault == "duplicate":
        duplicate = {**check, "ns": check["ns"] + 1}
        events.append(duplicate)
    elif fault == "unverified":
        check["verified"] = 0
    elif fault == "empty_optimizer":
        check["optimizer_tensor_count"] = 0
    elif fault == "wrong_ranks":
        check["new_ranks"] = [0, 1]
    elif fault == "wrong_source":
        check["source"] = "another-source"
    elif fault == "outside":
        check["ns"] = 9999
    else:
        next(event for event in events if event["name"] == "resize_switch_end")["success"] = False
    with pytest.raises(ValueError):
        verify.normal_state_evidence(events, case, "h20-8", 6, {}, "case-run")


def test_startup_empty_optimizer_is_not_a_blanket_exemption():
    events = synthetic_normal_events("startup-fused")
    assert (
        verify.normal_state_evidence(events, "startup-fused", "h20-8", 6, {}, "case-run")["state"]["status"] == "passed"
    )
    next(event for event in events if event["name"] == "actor_update_end")["ns"] = 9
    with pytest.raises(ValueError, match="before the first startup"):
        verify.normal_state_evidence(events, "startup-fused", "h20-8", 6, {}, "case-run")


def test_resize_without_following_actor_training_is_not_complete():
    events = synthetic_normal_events("resize")
    for event in events:
        if event["name"] in {"resize_switch_begin", "resize_switch_end", "resize_state_check"} and event["step"] == 4:
            event["step"] = 6
            event["ns"] += 200
    with pytest.raises(ValueError, match="post-switch actor training"):
        verify.normal_state_evidence(events, "resize", "h20-8", 6, {}, "case-run")


@pytest.mark.parametrize("case", ["checkpoint-resume", "failure-cleanup"])
def test_normal_assembly_cannot_claim_multiphase_or_failure_evidence(case):
    with pytest.raises(ValueError, match="cannot replace"):
        verify.normal_state_evidence([], case, "h20-8", 6, {}, "case-run")


@pytest.mark.parametrize("case", ["disabled", "fixed-layout"])
def test_no_transfer_baselines_still_reject_actual_transfer_events(case):
    with pytest.raises(ValueError, match="must not contain"):
        verify.normal_state_evidence(synthetic_normal_events("resize"), case, "h20-8", 6, {}, "case-run")


@pytest.mark.parametrize("fault", ["fake_passed", "missing_training", "inconsistent_training"])
def test_baseline_no_transfer_status_does_not_waive_training_evidence(evidence, fault):
    candidate, report, directory, reviews = gpu_fixture(evidence)
    case_dir = directory / "disabled"
    if fault == "fake_passed":
        state = verify.load(case_dir / "state.json")
        state.update(status="passed", components=["model", "optimizer", "scheduler"])
        write(case_dir / "state.json", state)
    elif fault == "missing_training":
        (case_dir / "training.json").unlink()
    else:
        training = verify.load(case_dir / "training.json")
        training["updates"][0]["version_after"] = 99
        write(case_dir / "training.json", training)
    refresh_case(report, reviews, directory, "disabled")
    assert verify.gpu_errors(report, candidate, "h20-16", directory, reviews)


@pytest.mark.parametrize("case", ["disabled", "resize"])
def test_gate_rebuilds_state_from_raw_events_instead_of_trusting_the_summary(evidence, case):
    candidate, report, directory, reviews = gpu_fixture(evidence)
    case_dir = directory / case
    state = verify.load(case_dir / "state.json")
    raw = verify.load(case_dir / "state.log")
    if case == "disabled":
        raw["events"] = [
            event for event in synthetic_normal_events("resize", "h20-16") if event["name"] != "actor_update_end"
        ]
    else:
        next(event for event in raw["events"] if event["name"] == "resize_state_check")["verified"] = 0
    raw["checks"] = [event for event in raw["events"] if event["name"] == "resize_state_check"]
    write(case_dir / "state.log", raw)
    state["sha256"] = verify.digest(case_dir / "state.log")
    write(case_dir / "state.json", state)
    refresh_case(report, reviews, directory, case)
    assert verify.gpu_errors(report, candidate, "h20-16", directory, reviews)


@pytest.mark.parametrize(
    "problem",
    [
        "single_host",
        "wrong_model",
        "duplicate_rank",
        "wrong_checkout",
        "missing_case",
        "missing_probe_check",
        "old_tool",
        "duplicate_gpu",
        "missing_review",
        "stale_review",
        "missing_raw_trace",
        "no_state",
        "missing_resources",
        "nonzero_memory",
        "leftover_process",
        "resource_wrong_gpu",
        "wrong_case_tree",
        "wrong_run",
        "missing_steps",
        "wrong_directions",
        "wrong_arm",
        "wrong_hydra",
        "unmatched_pair",
        "missing_resume",
        "missing_critic",
        "missing_cleanup",
        "wrong_command",
    ],
)
def test_incomplete_or_cross_run_gpu_evidence_is_blocked(evidence, problem):
    candidate, report, directory, reviews = gpu_fixture(evidence)
    if problem == "single_host":
        for rank in report["probe"]["ranks"]:
            rank["host"] = "one-node"
    elif problem == "wrong_model":
        report["probe"]["ranks"][0]["gpu"] = "RTX 5090"
    elif problem == "duplicate_rank":
        report["probe"]["ranks"][0]["rank"] = 1
    elif problem == "wrong_checkout":
        report["probe"]["ranks"][0]["tree"] = "e" * 40
    elif problem == "missing_case":
        report["checks"].pop()
    elif problem == "missing_probe_check":
        report["probe"]["checks"] = []
    elif problem == "old_tool":
        report["verifier_sha256"] = "e" * 64
    elif problem == "duplicate_gpu":
        report["probe"]["ranks"][0]["uuid"] = report["probe"]["ranks"][1]["uuid"]
    elif problem == "missing_review":
        reviews.pop("resize")
    elif problem == "stale_review":
        reviews["resize"]["case_sha256"] = "f" * 64
    elif problem in {"missing_resume", "missing_critic", "missing_cleanup"}:
        case, field = {
            "missing_resume": ("checkpoint-resume", "checkpoint_resume"),
            "missing_critic": ("critic-gae", "critic_state_consistent"),
            "missing_cleanup": ("failure-cleanup", "original_failure_preserved"),
        }[problem]
        reviews[case][field] = False
    elif problem == "wrong_command":
        report["checks"][0]["argv"] = ["false"]
    else:
        name = "startup-group-reuse" if problem == "unmatched_pair" else "resize"
        case_dir = directory / name
        if problem in {"missing_raw_trace", "no_state", "missing_resources"}:
            filename = {
                "missing_raw_trace": "raw-trace.log",
                "no_state": "state.json",
                "missing_resources": "resources.json",
            }[problem]
            (case_dir / filename).unlink()
        elif problem in {"nonzero_memory", "leftover_process", "resource_wrong_gpu"}:
            record = verify.load(case_dir / "resources.json")
            if problem == "nonzero_memory":
                record["gpus"][0]["final_mib"] = 1
            elif problem == "leftover_process":
                record["job_processes_remaining"] = [12345]
            else:
                record["gpus"][0]["uuid"] = "different-gpu"
            write(case_dir / "resources.json", record)
        elif problem in {"wrong_case_tree", "wrong_run", "missing_steps", "wrong_directions"}:
            record = verify.load(case_dir / "case.json")
            if problem == "wrong_case_tree":
                record["candidate"]["tree"] = "f" * 40
            elif problem == "wrong_run":
                record["run_id"] = "another-run"
            elif problem == "missing_steps":
                record["steps_completed"] = 1
            else:
                record["transitions"] = [[4, 4, 6, 2]]
            write(case_dir / "case.json", record)
        else:
            config = verify.load(case_dir / "resolved-config.json")
            if problem == "wrong_arm":
                config["worker_reuse"] = True
            elif problem == "wrong_hydra":
                set_nested(config["hydra"], verify.FEATURE_PATHS["group_reuse"], True)
            else:
                config["record_weight_sync"] = False
                set_nested(config["hydra"], "actor_rollout_ref.rollout.checkpoint_engine.record_weight_sync", False)
            write(case_dir / "resolved-config.json", config)
        refresh_case(report, reviews, directory, name)
    write(directory / "probe.json", report["probe"])
    report["probe_sha256"] = verify.digest(directory / "probe.json")
    assert verify.gpu_errors(report, candidate, "h20-16", directory, reviews)


@pytest.mark.parametrize("code", [0, 7])
def test_command_exit_code_is_retained(tmp_path, code):
    result = verify.run_command(
        [sys.executable, "-c", f"print('command output'); raise SystemExit({code})"], tmp_path / "command.log", 10
    )
    assert result["exit_code"] == code
    assert "command output" in (tmp_path / "command.log").read_text()


def test_spawn_error_is_retained(tmp_path):
    result = verify.run_command(["/missing/drv1/program"], tmp_path / "spawn.log", 10)
    assert result["exit_code"] == 127
    assert "FileNotFoundError" in (tmp_path / "spawn.log").read_text()


def test_timeout_is_not_a_success(tmp_path):
    result = verify.run_command([sys.executable, "-c", "import time; time.sleep(60)"], tmp_path / "timeout.log", 0.1)
    assert result["exit_code"] == 124


@pytest.mark.parametrize("interrupted", [False, True])
def test_command_shutdown_races_preserve_the_original_outcome(tmp_path, monkeypatch, interrupted):
    original = KeyboardInterrupt("synthetic interrupt") if interrupted else subprocess.TimeoutExpired(["job"], 1)
    calls = []

    def wait(timeout):
        calls.append(timeout)
        if len(calls) == 1:
            raise original
        return 0

    def already_exited(pid, received_signal):
        assert pid == 123456 and received_signal == signal.SIGTERM
        raise ProcessLookupError("synthetic exited child group")

    monkeypatch.setattr(verify, "git", lambda *args: str(tmp_path))
    monkeypatch.setattr(verify.subprocess, "Popen", lambda *args, **kwargs: SimpleNamespace(pid=123456, wait=wait))
    monkeypatch.setattr(verify.os, "killpg", already_exited)
    if interrupted:
        with pytest.raises(KeyboardInterrupt) as caught:
            verify.run_command(["job"], tmp_path / "job.log", 1)
        assert caught.value is original
    else:
        assert verify.run_command(["job"], tmp_path / "job.log", 1)["exit_code"] == 124
    assert len(calls) == 2


def test_command_shutdown_failure_does_not_replace_interrupt(tmp_path, monkeypatch):
    original = KeyboardInterrupt("synthetic interruption")

    def wait(timeout):
        raise original

    def cannot_signal(*args):
        raise PermissionError("synthetic cleanup failure")

    monkeypatch.setattr(verify, "git", lambda *args: str(tmp_path))
    monkeypatch.setattr(verify.subprocess, "Popen", lambda *args, **kwargs: SimpleNamespace(pid=123456, wait=wait))
    monkeypatch.setattr(verify.os, "killpg", cannot_signal)
    with pytest.raises(KeyboardInterrupt) as caught:
        verify.run_command(["job"], tmp_path / "job.log", 1)
    assert caught.value is original
    assert "synthetic cleanup failure" in " ".join(original.__notes__)


def resource_fixture():
    """Synthetic device data only; never an observation of this machine's GPUs."""
    devices = [
        {
            "uuid": f"GPU-00000000-0000-0000-0000-{index + 1:012x}",
            "name": "NVIDIA H20",
            "memory_mib": 0,
            "compute_pids": [],
        }
        for index in range(8)
    ]
    baseline = {"host": "synthetic-host", "gpus": devices}
    probe = {"ranks": [{"uuid": device["uuid"], "host": baseline["host"]} for device in devices]}
    return baseline, probe


@pytest.mark.parametrize(
    "model,observed,expected",
    [
        ("H20", "H20", True),
        ("H20", "NVIDIA H20", True),
        ("H20", " nViDiA   H20 ", True),
        ("5090", "5090", True),
        ("5090", "NVIDIA 5090", True),
        ("5090", "NVIDIA GeForce RTX 5090", True),
        ("5090", "GeForce RTX 5090", True),
        ("5090", "RTX 5090", True),
        ("5090", "NVIDIA RTX 5090", True),
        ("H20", "NVIDIA GH200", False),
        ("H20", "NVIDIA H200", False),
        ("H20", "NVIDIA H20D", False),
        ("H20", "NVIDIA H20-compatible", False),
        ("H20", "AMD H20", False),
        ("5090", "NVIDIA GeForce RTX 5090 D", False),
        ("5090", "NVIDIA GeForce RTX 5090D", False),
        ("5090", "NVIDIA GeForce RTX 5090 Laptop GPU", False),
        ("5090", "NVIDIA RTX 4090", False),
        ("H20", None, False),
        ("H20", 20, False),
        ("H20", "", False),
        ("unknown", "NVIDIA H20", False),
    ],
)
def test_gpu_model_matching_uses_only_explicit_profile_aliases(model, observed, expected):
    assert verify.gpu_model_matches(observed, model) is expected


@pytest.mark.parametrize("stage", ["probe", "resources"])
@pytest.mark.parametrize("observed_model", ["NVIDIA GH200", "NVIDIA H200", "NVIDIA H20D", "NVIDIA H20-compatible"])
def test_gpu_model_admission_rejects_similar_sku_names(evidence, stage, observed_model):
    if stage == "probe":
        candidate, report, _directory, _reviews = gpu_fixture(evidence)
        probe = copy.deepcopy(report["probe"])
        probe["profile"] = "h20-8"
        probe["ranks"] = probe["ranks"][:8]
        assert verify.probe_errors(probe, candidate, "h20-8") == []
        probe["ranks"][0]["gpu"] = observed_model
        assert verify.probe_errors(probe, candidate, "h20-8")
    else:
        baseline, probe = resource_fixture()
        assert verify.resource_baseline_errors(baseline, probe, "h20-8") == []
        baseline["gpus"][0]["name"] = observed_model
        assert verify.resource_baseline_errors(baseline, probe, "h20-8")


@pytest.mark.parametrize(
    "identifier",
    [
        "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
        "GPU-not-a-uuid",
        "0",
        "MIG-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
        "GPU-{aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee}",
        "GPU-urn:uuid:aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
    ],
)
def test_probe_rejects_nonphysical_uuid_records(evidence, identifier):
    candidate, report, _directory, _reviews = gpu_fixture(evidence)
    probe = report["probe"]
    assert verify.probe_errors(probe, candidate, "h20-16") == []
    probe["ranks"][0]["uuid"] = identifier
    assert any("physical GPU" in error for error in verify.probe_errors(probe, candidate, "h20-16"))


def test_probe_rejects_case_variant_duplicate_physical_uuids(evidence):
    candidate, report, _directory, _reviews = gpu_fixture(evidence)
    probe = report["probe"]
    probe["ranks"][0]["uuid"] = "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    probe["ranks"][1]["uuid"] = "GPU-AAAAAAAA-BBBB-CCCC-DDDD-EEEEEEEEEEEE"
    assert any("physical GPU" in error for error in verify.probe_errors(probe, candidate, "h20-16"))


@pytest.mark.parametrize(
    "identifier",
    [
        "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
        "AAAAAAAA-BBBB-CCCC-DDDD-EEEEEEEEEEEE",
        "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
        "GPU-AAAAAAAA-BBBB-CCCC-DDDD-EEEEEEEEEEEE",
    ],
)
def test_cuda_uuid_is_normalized_only_after_live_physical_match(monkeypatch, identifier):
    canonical = "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    calls = []

    def query(argv, **kwargs):
        calls.append(argv)
        assert argv == ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader,nounits"]
        assert kwargs == {"capture_output": True, "text": True, "timeout": 10, "check": True}
        return subprocess.CompletedProcess(argv, 0, stdout=canonical + "\n")

    monkeypatch.setattr(verify.subprocess, "run", query)
    assert verify.cuda_physical_gpu_uuid(identifier) == canonical
    assert len(calls) == 1


@pytest.mark.parametrize(
    "identifier",
    [None, 0, "", "0", "MIG-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee", "GPU-{aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee}"],
)
def test_malformed_cuda_uuid_never_uses_an_ordinal_fallback(monkeypatch, identifier):
    monkeypatch.setattr(verify.subprocess, "run", lambda *_args, **_kwargs: pytest.fail("No fallback query"))
    with pytest.raises(ValueError):
        verify.cuda_physical_gpu_uuid(identifier)


@pytest.mark.parametrize(
    "output",
    [
        "",
        "\n",
        "N/A\n",
        "GPU-not-a-uuid\n",
        "MIG-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee\n",
        "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee\nGPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee\n",
        "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee\nGPU-AAAAAAAA-BBBB-CCCC-DDDD-EEEEEEEEEEEE\n",
    ],
)
def test_cuda_uuid_rejects_missing_malformed_or_duplicate_physical_query(monkeypatch, output):
    monkeypatch.setattr(
        verify.subprocess, "run", lambda argv, **_kwargs: subprocess.CompletedProcess(argv, 0, stdout=output)
    )
    with pytest.raises(ValueError):
        verify.cuda_physical_gpu_uuid("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")


def test_cuda_uuid_must_not_substitute_another_observed_device(monkeypatch):
    monkeypatch.setattr(
        verify.subprocess,
        "run",
        lambda argv, **_kwargs: subprocess.CompletedProcess(
            argv, 0, stdout="GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee\n"
        ),
    )
    with pytest.raises(ValueError, match="does not match an observed physical GPU"):
        verify.cuda_physical_gpu_uuid("ffffffff-ffff-ffff-ffff-ffffffffffff")


@pytest.mark.parametrize(
    "failure",
    [
        subprocess.CalledProcessError(1, ["nvidia-smi"]),
        subprocess.TimeoutExpired(["nvidia-smi"], 10),
        FileNotFoundError("nvidia-smi"),
    ],
)
def test_cuda_uuid_query_failures_are_not_reported_as_identity_success(monkeypatch, failure):
    def query(*_args, **_kwargs):
        raise failure

    monkeypatch.setattr(verify.subprocess, "run", query)
    with pytest.raises(type(failure)) as caught:
        verify.cuda_physical_gpu_uuid("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")
    assert caught.value is failure


def test_gpu_resource_parser_preserves_physical_identity_and_shared_pids():
    baseline, _probe = resource_fixture()
    devices = baseline["gpus"]
    gpu_text = "\n".join(f"{device['uuid']}, {device['name']}, 12" for device in devices)
    process_text = f"{devices[0]['uuid']}, 41\n{devices[1]['uuid']}, 41\n"
    parsed = verify.parse_gpu_resources(gpu_text, process_text)
    assert len(parsed) == 8
    assert all(device["memory_mib"] == 12 for device in parsed)
    assert parsed[0]["compute_pids"] == parsed[1]["compute_pids"] == [41]
    assert all(device["compute_pids"] == [] for device in parsed[2:])


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "na",
        "negative",
        "fractional",
        "duplicate",
        "logical_id",
        "mig",
        "bad_pid",
        "unknown_gpu",
        "duplicate_pid",
    ],
)
def test_gpu_resource_parser_never_turns_missing_or_invalid_samples_into_zero(fault):
    baseline, _probe = resource_fixture()
    device = baseline["gpus"][0]
    gpu_text = f"{device['uuid']}, NVIDIA H20, 0"
    process_text = ""
    if fault == "missing":
        gpu_text = ""
    elif fault in {"na", "negative", "fractional"}:
        gpu_text = f"{device['uuid']}, NVIDIA H20, " + {"na": "[N/A]", "negative": "-1", "fractional": "0.5"}[fault]
    elif fault == "duplicate":
        gpu_text += "\n" + gpu_text
    elif fault == "logical_id":
        gpu_text = "0, NVIDIA H20, 0"
    elif fault == "mig":
        gpu_text = f"MIG-{device['uuid'][4:]}, NVIDIA H20, 0"
    elif fault == "bad_pid":
        process_text = f"{device['uuid']}, N/A"
    elif fault == "unknown_gpu":
        process_text = f"{baseline['gpus'][1]['uuid']}, 42"
    else:
        process_text = f"{device['uuid']}, 42\n{device['uuid']}, 42\n"
    with pytest.raises(ValueError):
        verify.parse_gpu_resources(gpu_text, process_text)


@pytest.mark.parametrize("fault", ["spawn", "timeout", "nonzero", "bad_csv"])
def test_failed_gpu_queries_are_retained_without_zero_device_samples(tmp_path, monkeypatch, fault):
    def query(argv, **kwargs):
        assert kwargs["timeout"] == 10
        if fault == "spawn":
            raise FileNotFoundError("synthetic unavailable nvidia-smi")
        if fault == "timeout":
            raise subprocess.TimeoutExpired(argv, 10, output=b"partial data")
        if fault == "nonzero":
            return SimpleNamespace(returncode=3, stdout="", stderr="synthetic query failure")
        return SimpleNamespace(returncode=0, stdout="malformed resource CSV", stderr="")

    monkeypatch.setattr(verify.subprocess, "run", query)
    log = tmp_path / "samples.jsonl"
    with pytest.raises((ValueError, OSError, subprocess.SubprocessError)):
        verify.sample_gpu_resources(log, "baseline")
    record = json.loads(log.read_text())
    assert record["phase"] == "baseline" and record["error"]
    assert "gpus" not in record
    assert record["queries"][0]["argv"][0] == "nvidia-smi"
    if fault == "timeout":
        assert record["queries"][0]["stdout"] == "partial data"


def test_process_identity_handles_parentheses_in_comm_and_start_ticks(tmp_path):
    process = tmp_path / "321"
    process.mkdir()
    fields = ["S", "12", "321", "321", *["0"] * 15, "98765", "0"]
    (process / "stat").write_text("321 (worker with ) parentheses) " + " ".join(fields))
    assert verify.proc_identity(321, tmp_path) == {
        "pid": 321,
        "ppid": 12,
        "pgrp": 321,
        "session": 321,
        "start_ticks": 98765,
        "state": "S",
    }
    (process / "stat").write_text("322 (reused) " + " ".join(fields))
    with pytest.raises(ValueError, match="Malformed"):
        verify.proc_identity(321, tmp_path)


def test_kernel_child_lists_cover_all_threads_and_do_not_hide_permissions(tmp_path, monkeypatch):
    tasks = tmp_path / "123" / "task"
    for tid, content in (("123", "201 202"), ("124", "203 202")):
        (tasks / tid).mkdir(parents=True)
        (tasks / tid / "children").write_text(content)
    assert verify.proc_children(123, tmp_path) == {201, 202, 203}
    original = Path.read_text

    def denied(path, *args, **kwargs):
        if path.name == "children":
            raise PermissionError("synthetic permission failure")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", denied)
    with pytest.raises(PermissionError):
        verify.proc_children(123, tmp_path)


def test_owned_process_observation_rejects_pid_reuse(monkeypatch):
    replies = iter([{"start_ticks": 12}, {"start_ticks": 13}])
    monkeypatch.setattr(verify, "proc_children", lambda pid, *args: {123456} if pid == os.getpid() else set())
    monkeypatch.setattr(verify, "proc_identity", lambda *args: next(replies))
    with pytest.raises(ValueError, match="identity changed"):
        verify.owned_processes()


@pytest.mark.parametrize("empty", [False, True])
def test_child_reaping_uses_the_kernel_barrier_not_a_pid_sample(monkeypatch, empty):
    replies = iter([(123, 3 << 8), (0, 0)])

    def waitpid(pid, options):
        assert pid == -1 and options == os.WNOHANG
        reply = next(replies)
        if reply == (0, 0) and empty:
            raise ChildProcessError()
        return reply

    monkeypatch.setattr(verify.os, "waitpid", waitpid)
    barrier, exits = verify.reap_owned_children()
    assert barrier is empty
    assert exits == [{"pid": 123, "exit_code": 3}]


def test_subreaper_refuses_sigchld_handlers_that_can_discard_exit_status(monkeypatch):
    monkeypatch.setattr(verify.platform, "system", lambda: "Linux")
    monkeypatch.setattr(verify.threading, "active_count", lambda: 1)
    monkeypatch.setattr(verify.signal, "getsignal", lambda *args: signal.SIG_IGN)
    monkeypatch.setattr(verify.ctypes, "CDLL", lambda *args, **kwargs: pytest.fail("Must reject before changing prctl"))
    with pytest.raises(ValueError, match="SIGCHLD"):
        verify.child_reaper_state()


@pytest.fixture
def resource_supervisor(tmp_path, monkeypatch):
    baseline, probe = resource_fixture()
    state = {"enabled": 0}

    def reaper(enabled=None):
        if enabled is None:
            return state["enabled"]
        state["enabled"] = int(enabled)

    def sample(log, phase, query_timeout=10):
        record = {**copy.deepcopy(baseline), "phase": phase, "synthetic_fixture": True}
        verify.append_resource_sample(log, record)
        return record

    monkeypatch.setattr(verify, "child_reaper_state", reaper)
    monkeypatch.setattr(verify, "proc_children", lambda *args: set())
    monkeypatch.setattr(verify, "owned_processes", lambda: [])
    monkeypatch.setattr(verify, "reap_owned_children", lambda: (True, []))
    monkeypatch.setattr(verify, "sample_gpu_resources", sample)
    bindings = {
        "DRV1_CANDIDATE_JSON": json.dumps({"synthetic": True}),
        "DRV1_RUN_ID": "synthetic-run",
        "DRV1_CASE": "resize",
        "DRV1_PROFILE": "h20-8",
    }
    return SimpleNamespace(out=tmp_path, probe=probe, bindings=bindings, state=state, baseline=baseline)


@pytest.mark.parametrize("exit_code", [0, 1, 7])
def test_resource_supervision_preserves_actual_job_exit(resource_supervisor, exit_code):
    fixture = resource_supervisor
    result = verify.supervise_resources(
        [sys.executable, "-c", f"print('synthetic CPU child'); raise SystemExit({exit_code})"],
        fixture.out,
        fixture.probe,
        "h20-8",
        fixture.bindings,
        10,
        0,
    )
    assert result["status"] == "released"
    assert result["job_exit_code"] == exit_code
    assert result["descendant_barrier"] == "no-children"
    assert result["job_processes_remaining"] == []
    assert fixture.state["enabled"] == 0
    assert verify.digest(fixture.out / result["job_log"]) == result["job_log_sha256"]
    assert verify.digest(fixture.out / result["sampling_log"]) == result["sampling_sha256"]
    samples = [json.loads(line) for line in (fixture.out / "resource-samples.jsonl").read_text().splitlines()]
    assert [sample["phase"] for sample in samples] == [
        "supervisor-start",
        "baseline",
        "job-exit",
        "after-exit",
        "process-boundary",
    ]
    assert samples[0]["run_id"] == fixture.bindings["DRV1_RUN_ID"]
    assert samples[-1]["children_empty"] is True and samples[-1]["descendants"] == []


@pytest.mark.parametrize(
    "fault", ["host", "busy", "missing_device", "wrong_model", "preexisting_child", "existing_reaper"]
)
def test_resource_preflight_failures_never_start_a_workload(resource_supervisor, monkeypatch, fault):
    fixture = resource_supervisor
    if fault == "host":
        fixture.probe["ranks"][0]["host"] = "another-host"
    elif fault == "busy":
        fixture.baseline["gpus"][0]["compute_pids"] = [999]
    elif fault == "missing_device":
        fixture.baseline["gpus"].pop()
    elif fault == "wrong_model":
        fixture.baseline["gpus"][0]["name"] = "another GPU"
    elif fault == "preexisting_child":
        monkeypatch.setattr(verify, "proc_children", lambda *args: {999})
    else:
        fixture.state["enabled"] = 1
    monkeypatch.setattr(verify, "run_command", lambda *args: pytest.fail("Preflight must fail before launching"))
    result = verify.supervise_resources(["job"], fixture.out, fixture.probe, "h20-8", fixture.bindings, 10, 0)
    assert result["status"] == "failed" and result["job_exit_code"] is None
    assert result["errors"] and result["gpus"] == []
    assert result["descendant_barrier"] == "not-established"
    assert fixture.state["enabled"] == int(fault == "existing_reaper")


@pytest.mark.parametrize("fault", ["memory", "foreign_gpu_pid", "unknown_children", "sample_failure"])
def test_resource_release_requires_complete_memory_and_child_evidence(resource_supervisor, monkeypatch, fault):
    fixture = resource_supervisor
    original = verify.sample_gpu_resources
    if fault == "unknown_children":
        monkeypatch.setattr(verify, "reap_owned_children", lambda: (False, []))

    def sample(log, phase, query_timeout=10):
        result = original(log, phase, query_timeout)
        if phase == "after-exit":
            if fault == "memory":
                result["gpus"][0]["memory_mib"] = 1
            elif fault == "foreign_gpu_pid":
                result["gpus"][0]["compute_pids"] = [999]
            elif fault == "sample_failure":
                raise PermissionError("synthetic final sample unavailable")
        return result

    monkeypatch.setattr(verify, "sample_gpu_resources", sample)
    result = verify.supervise_resources(
        [sys.executable, "-c", "pass"], fixture.out, fixture.probe, "h20-8", fixture.bindings, 10, 0
    )
    assert result["status"] == "failed" and result["job_exit_code"] == 0
    assert result["errors"]
    assert fixture.state["enabled"] == 0
    if fault == "unknown_children":
        assert result["job_processes_remaining"] is None and result["descendant_barrier"] == "not-established"
    if fault == "foreign_gpu_pid":
        assert result["gpus"][0]["job_pids_remaining"] == []
        assert result["gpus"][0]["observed_gpu_pids_remaining"] == [999]


def test_resource_supervision_retains_timeout_without_calling_it_injected_failure(resource_supervisor):
    fixture = resource_supervisor
    result = verify.supervise_resources(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        fixture.out,
        fixture.probe,
        "h20-8",
        fixture.bindings,
        0.05,
        0,
    )
    assert result["job_exit_code"] == 124
    assert "failure_injected" not in result


def test_child_barrier_is_checked_after_the_last_gpu_query(resource_supervisor, monkeypatch):
    fixture = resource_supervisor
    original = verify.sample_gpu_resources
    state = {"child_appeared": False}

    def sampler(log, phase, query_timeout=10):
        result = original(log, phase, query_timeout)
        if phase == "after-exit":
            state["child_appeared"] = True
        return result

    monkeypatch.setattr(verify, "sample_gpu_resources", sampler)
    monkeypatch.setattr(verify, "reap_owned_children", lambda: (not state["child_appeared"], []))
    record = verify.supervise_resources(
        [sys.executable, "-c", "pass"], fixture.out, fixture.probe, "h20-8", fixture.bindings, 10, 0
    )
    assert record["status"] == "failed"
    assert record["descendant_barrier"] == "not-established"


def test_resource_interruption_is_not_replaced_by_release_observation_failure(resource_supervisor, monkeypatch):
    fixture = resource_supervisor
    original = KeyboardInterrupt("synthetic original interruption")
    sampler = verify.sample_gpu_resources

    def interrupted(*args):
        raise original

    def unavailable(log, phase, query_timeout=10):
        if phase == "after-exit":
            raise PermissionError("synthetic secondary observation failure")
        return sampler(log, phase, query_timeout)

    monkeypatch.setattr(verify, "run_command", interrupted)
    monkeypatch.setattr(verify, "sample_gpu_resources", unavailable)
    with pytest.raises(KeyboardInterrupt) as caught:
        verify.supervise_resources(["job"], fixture.out, fixture.probe, "h20-8", fixture.bindings, 10, 0)
    assert caught.value is original and fixture.state["enabled"] == 0
    record = verify.load(fixture.out / "resources.json")
    assert record["status"] == "failed" and record["job_exit_code"] is None
    assert "secondary observation failure" in " ".join(record["errors"])


def test_resource_evidence_write_failure_does_not_replace_interruption(resource_supervisor, monkeypatch):
    fixture = resource_supervisor
    original = KeyboardInterrupt("synthetic original interruption")

    def interrupted(*args):
        raise original

    def failed_write(*args):
        raise OSError("synthetic disk full")

    monkeypatch.setattr(verify, "run_command", interrupted)
    monkeypatch.setattr(verify, "save", failed_write)
    with pytest.raises(KeyboardInterrupt) as caught:
        verify.supervise_resources(["job"], fixture.out, fixture.probe, "h20-8", fixture.bindings, 10, 0)
    assert caught.value is original and fixture.state["enabled"] == 0
    assert "synthetic disk full" in " ".join(original.__notes__)
    assert not (fixture.out / "resources.json").exists()


def test_subreaper_restore_failure_cannot_be_a_released_result(resource_supervisor, monkeypatch):
    fixture = resource_supervisor
    original = verify.child_reaper_state

    def failed_restore(enabled=None):
        if enabled is False:
            raise PermissionError("synthetic restore failure")
        return original(enabled)

    monkeypatch.setattr(verify, "child_reaper_state", failed_restore)
    record = verify.supervise_resources(
        [sys.executable, "-c", "pass"], fixture.out, fixture.probe, "h20-8", fixture.bindings, 10, 0
    )
    assert record["status"] == "failed"
    assert "restore failure" in " ".join(record["errors"])


@pytest.mark.parametrize(
    "field,value",
    [
        ("status", "failed"),
        ("errors", ["unresolved observation failure"]),
        ("process_scope", "sampled-pids-only"),
        ("descendant_barrier", "not-established"),
        ("job_exit_code", 124),
        ("job_exit_code", False),
        ("job_log_sha256", "0" * 64),
        ("job_processes_remaining", None),
    ],
)
def test_gate_requires_resource_supervisor_evidence(evidence, field, value):
    candidate, report, directory, reviews = gpu_fixture(evidence)
    case_dir = directory / "resize"
    resources = verify.load(case_dir / "resources.json")
    resources[field] = value
    write(case_dir / "resources.json", resources)
    refresh_case(report, reviews, directory, "resize")
    assert verify.gpu_errors(report, candidate, "h20-16", directory, reviews)


def test_unattributed_gpu_pids_still_block_release_acceptance(evidence):
    candidate, report, directory, reviews = gpu_fixture(evidence)
    case_dir = directory / "resize"
    resources = verify.load(case_dir / "resources.json")
    resources["gpus"][0]["observed_gpu_pids_remaining"] = [999]
    assert resources["gpus"][0]["job_pids_remaining"] == []
    write(case_dir / "resources.json", resources)
    refresh_case(report, reviews, directory, "resize")
    assert verify.gpu_errors(report, candidate, "h20-16", directory, reviews)


@pytest.mark.parametrize("observed_uuid", [None, "0", "GPU-ffffffff-ffff-ffff-ffff-ffffffffffff"])
def test_gate_requires_the_actual_observed_physical_uuid(evidence, observed_uuid):
    candidate, report, directory, reviews = gpu_fixture(evidence)
    case_dir = directory / "resize"
    resources = verify.load(case_dir / "resources.json")
    resources["gpus"][0]["observed_uuid"] = observed_uuid
    write(case_dir / "resources.json", resources)
    refresh_case(report, reviews, directory, "resize")
    assert verify.gpu_errors(report, candidate, "h20-16", directory, reviews)


@pytest.mark.skipif(sys.platform != "linux", reason="Native Linux subreaper contract; not a macOS GPU test")
def test_native_linux_subreaper_observes_detached_orphan_and_reaps_it(tmp_path):
    verifier = str(Path(verify.__file__).resolve())
    release = str(tmp_path / "release")
    child_code = (
        "import os,pathlib,time\n"
        "if os.fork() == 0:\n"
        "    os.setsid()\n"
        "    deadline=time.monotonic()+5\n"
        f"    while not pathlib.Path({release!r}).exists() and time.monotonic()<deadline: time.sleep(0.01)\n"
        "    os._exit(3)\n"
        "os._exit(0)\n"
    )
    program = f"""
import importlib.util, pathlib, subprocess, sys, time
spec = importlib.util.spec_from_file_location("drv1_verify", {verifier!r})
verify = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify)
assert verify.child_reaper_state() == 0
assert verify.proc_children(__import__("os").getpid()) == set()
verify.child_reaper_state(True)
try:
    child = subprocess.Popen([sys.executable, "-c", {child_code!r}])
    assert child.wait(timeout=5) == 0
    assert verify.reap_owned_children()[0] is False
    descendants = verify.owned_processes()
    assert len(descendants) == 1 and descendants[0]["start_ticks"] > 0
    pathlib.Path({release!r}).touch()
    deadline = time.monotonic() + 5
    exits = []
    while True:
        empty, reaped = verify.reap_owned_children()
        exits.extend(reaped)
        if empty:
            break
        assert time.monotonic() < deadline
        time.sleep(0.01)
    assert exits == [{{"pid": descendants[0]["pid"], "exit_code": 3}}]
    assert verify.owned_processes() == []
finally:
    pathlib.Path({release!r}).touch()
    verify.child_reaper_state(False)
"""
    result = subprocess.run([sys.executable, "-B", "-c", program], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stdout + result.stderr


def test_training_child_does_not_inherit_publication_credentials_or_test_filters(tmp_path, monkeypatch):
    keys = [
        "GH_TOKEN",
        "GITHUB_TOKEN",
        "GIT_ASKPASS",
        "SSH_ASKPASS",
        "SSH_AUTH_SOCK",
        "GIT_CONFIG_COUNT",
        "PYTEST_ADDOPTS",
        "ACTIONS_RUNTIME_TOKEN",
        "ACTIONS_ID_TOKEN_REQUEST_TOKEN",
        "GITHUB_ENV",
        "GITHUB_OUTPUT",
    ]
    for key in keys:
        monkeypatch.setenv(key, "synthetic-secret")
    monkeypatch.setenv("GIT_CONFIG_COUNT", "0")
    monkeypatch.setenv("PYTHONPATH", "/another/editable/checkout")
    log = tmp_path / "environment.log"
    result = verify.run_command(
        [
            sys.executable,
            "-c",
            f"import os; assert not (set({keys!r}) & set(os.environ)); print(os.environ['PYTHONPATH'])",
        ],
        log,
        10,
    )
    assert result["exit_code"] == 0
    assert log.read_text().strip() == verify.git("rev-parse", "--show-toplevel")
    assert "synthetic-secret" not in log.read_text()


@pytest.mark.parametrize("name", ["../outside.log", "/tmp/outside.log", "", ".", "child/log"])
def test_artifact_paths_cannot_escape_evidence(tmp_path, name):
    assert not verify.artifact_valid(tmp_path, name, "a" * 64)


def test_symlink_artifacts_are_rejected(tmp_path):
    target = tmp_path / "actual"
    target.write_text("data")
    (tmp_path / "alias").symlink_to(target)
    assert not verify.artifact_valid(tmp_path, "alias", verify.digest(target))


def test_duplicate_json_keys_are_rejected(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"status":"failed","status":"passed"}')
    with pytest.raises(ValueError, match="Duplicated"):
        verify.load(path)


@pytest.mark.parametrize("fault", ["dirty", "sha", "tree", "parents", "schema", "repository", "short_sha"])
def test_candidate_identity_is_fail_closed(evidence, monkeypatch, fault):
    candidate, _report, _directory = evidence
    current = {"sha": candidate["merge_sha"], "tree": candidate["tree"], "clean": True}
    parents = [candidate["base_sha"], candidate["head_sha"]]
    if fault == "dirty":
        current["clean"] = False
    elif fault in {"sha", "tree"}:
        current[fault] = "f" * 40
    elif fault == "parents":
        parents.reverse()
    elif fault == "schema":
        candidate["schema"] = 1
    elif fault == "repository":
        candidate["repository"] = "another/repository"
    else:
        candidate["head_sha"] = "abcd"
    monkeypatch.setattr(verify, "git", lambda *args: " ".join([current["sha"], *parents]))
    with pytest.raises(ValueError):
        verify.check_candidate(candidate, current)


@pytest.mark.parametrize("runtime", [False, True])
def test_gate_never_self_approves_or_publishes_without_explicit_request(evidence, monkeypatch, capsys, runtime):
    candidate, cpu, directory = evidence
    verify.save(directory / "candidate.json", candidate)
    verify.save(directory / "report.json", cpu)
    monkeypatch.setattr(
        verify, "identity", lambda: {"sha": candidate["merge_sha"], "tree": candidate["tree"], "clean": True}
    )
    monkeypatch.setattr(verify, "check_candidate", lambda *args: None)
    monkeypatch.setattr(
        verify, "git", lambda *args: "verl/workers/engine_workers.py" if runtime else "DRV1_INTEGRATION.md"
    )
    monkeypatch.setattr(verify, "credential", lambda: pytest.fail("No publication credentials may be read"))
    monkeypatch.setattr(verify, "api", lambda *args, **kwargs: pytest.fail("No GitHub mutation may occur"))
    args = SimpleNamespace(
        candidate=directory / "candidate.json", cpu=directory / "report.json", gpu=[], observations=None, publish=False
    )
    assert verify.gate(args) == int(runtime)
    result = json.loads(capsys.readouterr().out)
    required = verify.acceptance_policy()["required_profiles"]
    assert result["required_gpu_profiles"] == (required if runtime else [])
    assert "separately required" in result["human_pr_approval"]
    if runtime:
        assert len(result["errors"]) == len(required)


@pytest.mark.parametrize(
    "fault", ["lock", "build_lock", "missing_build_lock", "package", "unlocked_package", "interpreter", "machine"]
)
def test_cpu_environment_must_match_the_frozen_target(evidence, fault):
    candidate, report, directory = evidence
    if fault == "lock":
        report["environment"]["requirements_sha256"] = "0" * 64
    elif fault == "build_lock":
        report["environment"]["build_requirements_sha256"] = "0" * 64
    elif fault == "missing_build_lock":
        report["environment"].pop("build_requirements_sha256")
    elif fault == "package":
        report["environment"]["packages"] = [
            item for item in report["environment"]["packages"] if not item.startswith("torch==")
        ]
    elif fault == "unlocked_package":
        report["environment"]["packages"].append("unlocked-example==1.0")
    elif fault == "interpreter":
        report["environment"]["python"] = "3.11.0"
    else:
        report["environment"]["machine"] = "aarch64"
    assert verify.report_errors(report, candidate, "cpu", directory)


def test_cpu_runtime_lock_must_contain_build_pins(evidence, monkeypatch):
    candidate, report, directory = evidence
    original = verify.locked_versions

    def missing_builder(filename="requirements-cpu.txt"):
        versions = original(filename)
        if filename == "requirements-cpu.txt":
            versions.pop("wheel")
        return versions

    monkeypatch.setattr(verify, "locked_versions", missing_builder)
    errors = verify.report_errors(report, candidate, "cpu", directory)
    assert "CPU runtime/build locks disagree: wheel" in errors


def _recipe_args(case="resize", **changes):
    values = {
        "case": case,
        "model": "/models/model",
        "train_file": "/data/train.parquet",
        "val_file": "/data/test.parquet",
        "run_directory": "/evidence/unique-run",
        "steps": 6,
        "samples": 4,
        "batch_size": 24,
        "mini_batch_size": 12,
        "response_length": 512,
        "record_weight_sync": None,
    }
    values.update(changes)
    return SimpleNamespace(**values)


@pytest.fixture
def executor_inputs(evidence, input_files, monkeypatch):
    """Synthetic candidate/probe and opaque model bytes; no runnable GPU workload or acceptance."""
    candidate, report, directory, _reviews = gpu_fixture(evidence)
    probe = copy.deepcopy(report["probe"])
    probe.update(profile="h20-8", ranks=probe["ranks"][:8])
    for rank in probe["ranks"]:
        rank["host"] = "synthetic-host"
    probe_path = directory / "executor-probe.json"
    write(probe_path, probe)
    site = {
        "schema": 1,
        "profile": "h20-8",
        "model": input_files.model,
        "train_file": input_files.train_file[0],
        "val_file": input_files.val_file[0],
        "work_root": str(directory / "executor-work"),
        "ray_root": "/tmp",
        "batch_size": 24,
        "mini_batch_size": 12,
        "samples": 4,
        "response_length": 64,
        "timeout": 1200,
        "settle_timeout": 60,
    }
    site_path = directory / "executor-site.json"
    write(site_path, site)
    current = {"sha": candidate["merge_sha"], "tree": candidate["tree"], "clean": True}
    monkeypatch.setattr(verify, "identity", lambda: dict(current))
    original_git = verify.git

    def candidate_git(*args):
        if args[0] == "rev-list":
            return " ".join(candidate[key] for key in ("merge_sha", "base_sha", "head_sha"))
        return original_git(*args)

    monkeypatch.setattr(verify, "git", candidate_git)
    monkeypatch.setattr(verify, "tree_policy_digest", lambda _sha: verify.policy_digest())
    monkeypatch.setattr(verify, "credential", lambda: pytest.fail("Execution must not use publishing credentials"))
    monkeypatch.setattr(verify, "api", lambda *args: pytest.fail("Execution must not publish"))
    request = SimpleNamespace(
        site=str(site_path),
        site_sha256=verify.digest(site_path),
        probe=str(probe_path),
        probe_sha256=verify.digest(probe_path),
        case="resize",
    )
    return SimpleNamespace(
        request=request,
        site=site,
        current=current,
        candidate=candidate,
        directory=directory,
        binding={"candidate": candidate, "case": "resize", "profile": "h20-8", "run_id": "f" * 32},
    )


def test_execution_plan_pins_every_case_without_starting_jobs(executor_inputs, monkeypatch):
    fixture = executor_inputs
    monkeypatch.setattr(verify, "run_command", lambda *args: pytest.fail("Plan generation must not execute"))
    output = fixture.directory / "executable-plan.json"
    args = SimpleNamespace(site=fixture.request.site, probe=fixture.request.probe, output=str(output))
    assert verify.execution_plan(args) == 0
    plan = verify.load(output)
    assert list(plan) == list(verify.CASES)
    for name, argv in plan.items():
        assert argv[:3] == [sys.executable, str(Path(verify.__file__).resolve()), "execute-case"]
        assert argv[-2:] == ["--case", name]
        assert argv[argv.index("--site-sha256") + 1] == fixture.request.site_sha256
        assert argv[argv.index("--probe-sha256") + 1] == fixture.request.probe_sha256
    assert not Path(fixture.site["work_root"]).exists()


@pytest.mark.parametrize("fault", ["foreign", "symlink", "source_changed", "output_link"])
def test_prepared_input_directory_never_overwrites_foreign_or_changed_inputs(executor_inputs, fault):
    fixture = executor_inputs
    root = Path(fixture.site["work_root"])
    root.mkdir()
    prepared = root / "prepared-data"
    if fault == "foreign":
        prepared.mkdir()
        (prepared / "existing").write_text("preserve this")
    elif fault == "symlink":
        prepared.symlink_to(fixture.site["model"], target_is_directory=True)
    else:
        assert verify.prepared_input_directory(fixture.site, fixture.binding) == prepared
        assert verify.prepared_input_directory(fixture.site, {**fixture.binding, "run_id": "e" * 32}) == prepared
        if fault == "source_changed":
            Path(fixture.site["train_file"]).write_bytes(b"changed synthetic input")
        else:
            (prepared / "train.verl.parquet").symlink_to(fixture.site["train_file"])
    with pytest.raises(ValueError):
        verify.prepared_input_directory(fixture.site, fixture.binding)
    if fault == "foreign":
        assert (prepared / "existing").read_text() == "preserve this"


@pytest.mark.parametrize(
    "fault",
    ["profile", "root", "model_output", "relative", "missing_data", "unknown_key", "samples", "boolean_timeout"],
)
def test_execution_site_rejects_unsafe_or_incomplete_configuration(executor_inputs, fault):
    fixture = executor_inputs
    site = fixture.site
    if fault == "profile":
        site["profile"] = "h20-16"
    elif fault == "root":
        site["work_root"] = "/"
    elif fault == "model_output":
        site["work_root"] = site["model"]
    elif fault == "relative":
        site["train_file"] = "relative.parquet"
    elif fault == "missing_data":
        site["val_file"] += ".missing"
    elif fault == "unknown_key":
        site["skip_verification"] = True
    elif fault == "samples":
        site["samples"] = 1
    else:
        site["timeout"] = True
    write(Path(fixture.request.site), site)
    with pytest.raises(ValueError):
        verify.execution_site(fixture.request.site)
    assert not (fixture.directory / "executor-work").exists()


@pytest.mark.parametrize("case,phase", [(case, "control") for case in verify.CASES] + [("checkpoint-resume", "resume")])
def test_execution_phase_preserves_each_real_recipe_and_collector_order(executor_inputs, monkeypatch, case, phase):
    fixture = executor_inputs
    binding = {**fixture.binding, "case": case}
    workspace = verify.output_dir(Path(fixture.site["work_root"]) / case)
    site = {**fixture.site, "ray_root": str(fixture.directory)}
    calls = []

    def environment(args):
        calls.append("environment-after" if args.reference else "environment-before")
        write(Path(args.output), {"synthetic": True})
        return 0

    def supervise(args):
        calls.append("supervise")
        assert args.case == case and args.run_id == binding["run_id"]
        assert os.environ["DRV1_CASE"] == case
        assert os.environ["RAY_ADDRESS"] == "local"
        assert os.environ["PYTHONPATH"] == str(Path.cwd())
        assert os.environ["VERL_STARTUP_FUSED_FIRST_BATCH"] == (
            "1" if verify.case_configuration(case)["startup_fused"] else "0"
        )
        if case == "failure-cleanup":
            fault = json.loads(os.environ["DRV1_RESIZE_FAULT_JSON"])
            assert fault["scope"] == "candidate" and fault["new_ranks"] == list(range(6))
        else:
            assert "DRV1_RESIZE_FAULT_JSON" not in os.environ
        if case == "checkpoint-resume":
            if phase == "control":
                assert "trainer.save_freq=3" in args.job_argv
            else:
                assert "trainer.resume_mode=resume_path" in args.job_argv
                assert "trainer.save_freq=3" not in args.job_argv
                assert os.environ["N_GPUS_ROLLOUT"] == "2"
                assert os.environ["VERL_CHECKPOINT_VERIFY"] == "1"
                assert os.environ["VERL_CHECKPOINT_VERIFY_DIR"] == str(workspace / phase / "checkpoint-loads")
        write(
            Path(os.environ["DRV1_INPUT_MANIFEST"]),
            {
                "model": {"path": site["model"]},
                "data": {"train": [{"path": site["train_file"]}], "validation": [{"path": site["val_file"]}]},
            },
        )
        native = Path(os.environ["CKPT_DIR"]) / "unified-trace" / "synthetic-native"
        native.mkdir(parents=True)
        write(native / "host-clock.json", {"case_binding": binding})
        code = 1 if case == "failure-cleanup" else 0
        Path(args.output).mkdir()
        write(Path(args.output) / "resources.json", {"job_exit_code": code, "status": "released"})
        return code

    def inputs(args):
        calls.append("inputs-after")
        assert args.reference.endswith("inputs-before.json")
        write(Path(args.output), {"synthetic": True})
        return 0

    def native(args):
        calls.append("native")
        assert args.case == case
        return 0

    monkeypatch.setattr(verify, "freeze_environment", environment)
    monkeypatch.setattr(verify, "observe_resources", supervise)
    monkeypatch.setattr(verify, "freeze_inputs", inputs)
    monkeypatch.setattr(verify, "collect_trace", native)
    monkeypatch.setenv("DRV1_RESIZE_FAULT_JSON", "must-be-cleared-for-this-job")
    before = dict(os.environ)
    checkpoint = workspace / "global_step_3" if phase == "resume" else None
    result = verify.execution_phase(site, binding, workspace, phase, checkpoint)
    assert dict(os.environ) == before
    assert result["training_exit_code"] == (1 if case == "failure-cleanup" else 0)
    assert calls == ["environment-before", "supervise", "inputs-after", "environment-after"] + (
        [] if case == "failure-cleanup" else ["native"]
    )
    assert (Path(result["directory"]) / "recipe.json").is_file()


@pytest.mark.parametrize(
    "case,code", [("resize", 1), ("failure-cleanup", 0), ("failure-cleanup", 124), ("resize", 125)]
)
def test_execution_phase_cannot_mask_training_or_supervision_errors(executor_inputs, monkeypatch, case, code):
    fixture = executor_inputs
    binding = {**fixture.binding, "case": case}
    workspace = verify.output_dir(Path(fixture.site["work_root"]) / case)
    site = {**fixture.site, "ray_root": str(fixture.directory)}
    monkeypatch.setattr(verify, "freeze_environment", lambda args: None)

    def supervise(args):
        Path(args.output).mkdir()
        write(
            Path(args.output) / "resources.json",
            {
                "job_exit_code": 0 if code == 125 else code,
                "status": "failed" if code == 125 else "released",
            },
        )
        return code

    monkeypatch.setattr(verify, "observe_resources", supervise)
    monkeypatch.setattr(verify, "collect_trace", lambda args: pytest.fail("Failed training must not be assembled"))
    before = dict(os.environ)
    with pytest.raises(ValueError, match="training/resource collection returned"):
        verify.execution_phase(site, binding, workspace, "control")
    assert dict(os.environ) == before
    receipt = verify.load(workspace / "control" / "phase.json")
    assert receipt["supervisor_exit_code"] == code
    assert receipt["training_exit_code"] == (0 if code == 125 else code)


@pytest.fixture
def prepared_executor(executor_inputs, monkeypatch):
    fixture = executor_inputs
    monkeypatch.setattr(verify.platform, "system", lambda: "Linux")
    bindings = {
        "DRV1_CANDIDATE_JSON": json.dumps(fixture.candidate),
        "DRV1_RUN_ID": fixture.binding["run_id"],
        "DRV1_PROFILE": "h20-8",
        "DRV1_CANDIDATE_SHA": fixture.current["sha"],
        "DRV1_CANDIDATE_TREE": fixture.current["tree"],
        "DRV1_POLICY_SHA256": verify.policy_digest(),
    }
    for key, value in bindings.items():
        monkeypatch.setenv(key, value)
    return fixture


@pytest.mark.parametrize(
    "case,assembly_code", [(case, 0) for case in verify.CASES] + [("resize", 1), ("failure-cleanup", 1)]
)
def test_execute_case_routes_multiphase_collection_without_inventing_gpu_proof(
    prepared_executor, monkeypatch, case, assembly_code
):
    fixture = prepared_executor
    request = fixture.request
    request.case = case
    destination = fixture.directory / "published-fixture" / case
    destination.mkdir(parents=True)
    monkeypatch.setenv("DRV1_CASE", case)
    monkeypatch.setenv("DRV1_EVIDENCE_DIR", str(destination))
    phases = []
    assemblies = []

    def phase(site, binding, workspace, label, checkpoint=None):
        out = verify.output_dir(workspace / label)
        assert (checkpoint is not None) == (label == "resume")
        if checkpoint is not None:
            assert checkpoint == workspace / "control" / "training" / "global_step_3"
        for name in ("recipe.json", "phase.json"):
            write(out / name, {"synthetic": True})
        for suffix in ("before", "after"):
            write(
                out / ("inputs-" + suffix + ".json"),
                {
                    "model_revision": "synthetic",
                    "data_revision": "synthetic",
                    "model": {},
                    "data": {},
                },
            )
            write(out / ("environment-" + suffix + ".json"), {"environment_id": "synthetic", "snapshot": {}})
        result = {
            "phase": label,
            "run_id": binding["run_id"],
            "directory": str(out),
            "training_directory": str(out / "training"),
            "native_directory": str(out / "training" / "unified-trace"),
            "training_exit_code": 1 if case == "failure-cleanup" else 0,
        }
        phases.append(result)
        return result

    def assemble(kind, args):
        assemblies.append(kind)
        assert Path(args.output).name == case
        if kind == "failure":
            assert str(args.fault).endswith(f"resize-fault-{fixture.binding['run_id']}-rank0.json")
        out = verify.output_dir(args.output)
        write(out / "case.json", {"artifacts": {}, "scope": "Unit routing fixture, not acceptance"})
        write(out / "raw.log.json", {"synthetic": True})
        return assembly_code

    monkeypatch.setattr(verify, "execution_phase", phase)
    monkeypatch.setattr(verify, "freeze_checkpoint", lambda args: write(Path(args.output), {"synthetic": True}) or 0)
    monkeypatch.setattr(verify, "collect_checkpoint_resume", lambda args: 0)
    monkeypatch.setattr(verify, "assemble_normal_case", lambda args: assemble("normal", args))
    monkeypatch.setattr(verify, "assemble_checkpoint_case", lambda args: assemble("checkpoint", args))
    monkeypatch.setattr(verify, "assemble_failure_case", lambda args: assemble("failure", args))
    monkeypatch.setattr(verify, "case_errors", lambda *args, **kwargs: [])
    if assembly_code:
        with pytest.raises(ValueError, match="Case assembly failed"):
            verify.execute_case(request)
        assert list(destination.iterdir()) == []
        return
    assert verify.execute_case(request) == (1 if case == "failure-cleanup" else 0)
    assert assemblies == [
        "checkpoint" if case == "checkpoint-resume" else "failure" if case == "failure-cleanup" else "normal"
    ]
    assert len(phases) == (2 if case == "checkpoint-resume" else 1)
    assert len({item["run_id"] for item in phases}) == len(phases)
    published = verify.load(destination / "case.json")
    assert verify.digest(destination / "execution.json") == published["artifacts"]["execution.json"]
    assert verify.load(destination / "execution.json")["phases"] == phases
    assert verify.digest(destination / "execution-site.json") == request.site_sha256


@pytest.mark.parametrize("fault", ["dirty", "site", "probe", "binding", "destination"])
def test_execute_case_rejects_invalid_preflight_before_any_job(prepared_executor, monkeypatch, fault):
    fixture = prepared_executor
    destination = fixture.directory / "adapter-output" / fixture.request.case
    destination.mkdir(parents=True)
    monkeypatch.setenv("DRV1_CASE", fixture.request.case)
    monkeypatch.setenv("DRV1_EVIDENCE_DIR", str(destination))
    monkeypatch.setattr(verify, "execution_phase", lambda *args: pytest.fail("Preflight must not start a job"))
    if fault == "dirty":
        fixture.current["clean"] = False
    elif fault in {"site", "probe"}:
        with Path(getattr(fixture.request, fault)).open("a") as stream:
            stream.write("\n")
    elif fault == "binding":
        monkeypatch.setenv("DRV1_CASE", "combined")
    else:
        (destination / "existing-evidence").write_text("must not be overwritten")
    with pytest.raises(ValueError):
        verify.execute_case(fixture.request)
    assert not Path(fixture.site["work_root"]).exists()


def test_execute_case_preserves_interrupt_and_restores_signal_handler(prepared_executor, monkeypatch):
    fixture = prepared_executor
    destination = fixture.directory / "adapter-output" / fixture.request.case
    destination.mkdir(parents=True)
    monkeypatch.setenv("DRV1_CASE", fixture.request.case)
    monkeypatch.setenv("DRV1_EVIDENCE_DIR", str(destination))
    original = signal.getsignal(signal.SIGTERM)

    def interrupt(*args):
        signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)

    monkeypatch.setattr(verify, "execution_phase", interrupt)
    with pytest.raises(KeyboardInterrupt, match="received SIGTERM"):
        verify.execute_case(fixture.request)
    assert signal.getsignal(signal.SIGTERM) == original
    workspace = Path(fixture.site["work_root"]) / ("resize-" + fixture.binding["run_id"])
    assert verify.load(workspace / "execution-result.json")["error_type"] == "KeyboardInterrupt"
    assert list(destination.iterdir()) == []


def test_phase_environment_restores_every_temporary_setting_after_interruption(monkeypatch):
    monkeypatch.setenv("VERL_CHECKPOINT_VERIFY_DIR", "/original")
    monkeypatch.setenv("DRV1_RESIZE_FAULT_JSON", "original fault setting")
    before = dict(os.environ)
    with pytest.raises(KeyboardInterrupt):
        with verify.phase_environment({"RAY_ADDRESS": "local"}, {"DRV1_RUN_ID": "f" * 32}):
            assert "VERL_CHECKPOINT_VERIFY_DIR" not in os.environ
            assert "DRV1_RESIZE_FAULT_JSON" not in os.environ
            raise KeyboardInterrupt()
    assert dict(os.environ) == before


def test_phase_comparison_ignores_profiler_output_but_not_profiler_behavior():
    control = {"hydra": {"global_profiler": {"save_dir": "/control/profiler", "enabled": False}}}
    resumed = copy.deepcopy(control)
    resumed["hydra"]["global_profiler"]["save_dir"] = "/resume/profiler"
    assert verify.comparison_config(control, set()) == verify.comparison_config(resumed, set())
    resumed["hydra"]["global_profiler"]["enabled"] = True
    assert verify.comparison_config(control, set()) != verify.comparison_config(resumed, set())


@pytest.mark.parametrize("corrupt", [False, True])
def test_execute_case_rechecks_real_assembler_artifacts_after_copy(normal_case_artifacts, monkeypatch, corrupt):
    """Replay CPU-produced native data through the real assembler/gate, never a GPU execution."""
    normal = normal_case_artifacts
    root = normal.candidate.parent
    inputs = verify.load(normal.inputs_before)
    site_path = root / "site-for-real-assembly.json"
    write(
        site_path,
        {
            "schema": 1,
            "profile": "h20-8",
            "model": inputs["model"]["path"],
            "train_file": inputs["data"]["train"][0]["path"],
            "val_file": inputs["data"]["validation"][0]["path"],
            "work_root": str(root / "real-assembly-work"),
            "ray_root": "/tmp",
            "batch_size": 24,
            "mini_batch_size": 12,
            "samples": 4,
            "response_length": 64,
            "timeout": 1200,
            "settle_timeout": 60,
        },
    )
    candidate, current = verify.load(normal.candidate), verify.identity()
    destination = root / "published-case" / "disabled"
    destination.mkdir(parents=True)
    for key, value in {
        "DRV1_CANDIDATE_JSON": json.dumps(candidate),
        "DRV1_CASE": "disabled",
        "DRV1_RUN_ID": normal.run_id,
        "DRV1_PROFILE": "h20-8",
        "DRV1_POLICY_SHA256": verify.policy_digest(),
        "DRV1_CANDIDATE_SHA": current["sha"],
        "DRV1_CANDIDATE_TREE": current["tree"],
        "DRV1_EVIDENCE_DIR": str(destination),
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(verify.platform, "system", lambda: "Linux")

    def phase(site, binding, workspace, label):
        out = verify.output_dir(workspace / label)
        for key in ("inputs_before", "inputs_after", "environment_before", "environment_after"):
            shutil.copyfile(getattr(normal, key), out / (key.replace("_", "-") + ".json"))
        shutil.copytree(normal.native, out / "native-export")
        resources = out / "resources"
        resources.mkdir()
        record = verify.load(normal.resources / "resources.json")
        for name in ("resources.json", record["job_log"], record["sampling_log"]):
            shutil.copyfile(normal.resources / name, resources / name)
        for name in ("recipe.json", "phase.json"):
            write(out / name, {"synthetic": True})
        return {"phase": label, "run_id": normal.run_id, "directory": str(out)}

    monkeypatch.setattr(verify, "execution_phase", phase)
    if corrupt:
        original_copy = verify.copy_evidence

        def damage_copy(source, target):
            result = original_copy(source, target)
            if Path(target) == destination / "native-training.json":
                Path(target).write_text('{"synthetic_corruption": true}\n')
            return result

        monkeypatch.setattr(verify, "copy_evidence", damage_copy)
    request = SimpleNamespace(
        site=str(site_path),
        site_sha256=verify.digest(site_path),
        probe=str(normal.probe),
        probe_sha256=verify.digest(normal.probe),
        case="disabled",
    )
    if corrupt:
        with pytest.raises(ValueError):
            verify.execute_case(request)
    else:
        assert verify.execute_case(request) == 0
        assert verify.load(destination / "case.json")["steps_completed"] == 6
        assert verify.load(destination / "state.json")["status"] == "not_applicable"


@pytest.mark.parametrize(
    "case", [case for case in verify.CASES if case not in {"checkpoint-resume", "failure-cleanup"}]
)
def test_portable_recipe_preserves_feature_arms_without_private_defaults(case):
    result = verify.diagnostic_recipe(_recipe_args(case))
    features = verify.case_configuration(case)
    assert result["kind"] == "diagnostic-recipe"
    assert result["features"] == features
    assert result["unset_environment"] == ["DRV1_RESIZE_FAULT_JSON", "DRV1_INPUT_MANIFEST"]
    env = result["environment"]
    assert env["MODEL_PATH"] == "/models/model"
    assert env["N_GPUS_ROLLOUT"] == ("6" if features["startup_fused"] else "4")
    assert env["HOST_STAGING_BACKEND"] == "gpu_direct"
    assert env["VERL_STARTUP_FUSED_FIRST_BATCH"] == ("1" if features["startup_fused"] else "0")
    assert "trainer.unified_trace.enable=true" in result["argv"]
    assert f"actor_rollout_ref.rollout.agent.reuse_on_resize={str(features['worker_reuse']).lower()}" in result["argv"]
    assert not any(
        argument.startswith("+actor_rollout_ref.rollout.agent.reuse_on_resize") for argument in result["argv"]
    )
    assert not any("/root/code" in value or "/Users/" in value for value in env.values())
    assert "candidate" not in result and "status" not in result


@pytest.mark.parametrize("case", ["checkpoint-resume", "failure-cleanup", "unknown"])
def test_recipe_does_not_fake_multiphase_or_fault_execution(case):
    with pytest.raises(ValueError, match="dedicated"):
        verify.diagnostic_recipe(_recipe_args(case))


@pytest.mark.parametrize(
    "changes",
    [
        {"steps": 0},
        {"steps": 5},
        {"samples": 1},
        {"samples": True},
        {"batch_size": 25},
        {"batch_size": 20, "mini_batch_size": 10},
        {"model": "model-from-an-implicit-private-directory"},
        {"run_directory": "/"},
        {"case": "disabled", "record_weight_sync": True},
    ],
)
def test_recipe_rejects_ambiguous_or_incompatible_settings(changes):
    with pytest.raises(ValueError):
        verify.diagnostic_recipe(_recipe_args(**changes))


def test_recipe_printing_never_runs_or_publishes(monkeypatch, capsys):
    monkeypatch.setattr(verify, "run_command", lambda *args: pytest.fail("Recipe generation must not execute"))
    monkeypatch.setattr(verify, "credential", lambda: pytest.fail("Recipe generation must not read credentials"))
    monkeypatch.setattr(verify, "api", lambda *args: pytest.fail("Recipe generation must not publish"))
    assert verify.recipe(_recipe_args("disabled")) == 0
    result = json.loads(capsys.readouterr().out)
    assert "actor_rollout_ref.hybrid_engine=false" in result["argv"]
    assert "actor_rollout_ref.rollout.checkpoint_engine.record_weight_sync=false" in result["argv"]


@pytest.fixture
def input_files(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"synthetic_fixture": true}\n')
    (model / "weights").mkdir()
    (model / "weights" / "shard.bin").write_bytes(b"synthetic weights\n" * 100000)
    train = tmp_path / "train.parquet"
    train.write_bytes(b"synthetic train; not real parquet")
    validation = tmp_path / "validation.parquet"
    validation.write_bytes(b"synthetic validation; not real parquet")
    return SimpleNamespace(
        model=str(model),
        train_file=[str(train)],
        val_file=[str(validation)],
        output=str(tmp_path / "inputs-before.json"),
        reference=None,
    )


def test_input_manifest_hashes_full_contents_without_claiming_execution(input_files, monkeypatch, capsys):
    monkeypatch.setattr(verify, "run_command", lambda *args: pytest.fail("Input collection must not run training"))
    monkeypatch.setattr(verify, "credential", lambda: pytest.fail("Input collection must not read credentials"))
    monkeypatch.setattr(verify, "api", lambda *args: pytest.fail("Input collection must not publish"))
    assert verify.freeze_inputs(input_files) == 0
    manifest = verify.load(input_files.output)
    summary = json.loads(capsys.readouterr().out)
    assert summary["sha256"] == verify.digest(Path(input_files.output))
    assert summary["reference_checked"] is False
    assert manifest["kind"] == "input-manifest"
    assert "status" not in manifest and "candidate" not in manifest
    assert manifest["started_ns"] <= manifest["finished_ns"]
    assert [item["name"] for item in manifest["model"]["files"]] == ["config.json", "weights/shard.bin"]
    for item in manifest["model"]["files"]:
        raw = (Path(input_files.model) / item["name"]).read_bytes()
        assert item["sha256"] == hashlib.sha256(raw).hexdigest()
        assert item["size_bytes"] == len(raw)
    assert manifest["data"]["train"][0]["sha256"] == verify.digest(Path(input_files.train_file[0]))
    assert manifest["data"]["validation"][0]["sha256"] == verify.digest(Path(input_files.val_file[0]))
    assert "synthetic train" not in Path(input_files.output).read_text()


def test_input_content_identities_are_portable_but_preserve_roles_order_and_multiplicity(input_files, tmp_path):
    before = verify.collect_inputs(input_files.model, input_files.train_file, input_files.val_file)
    relocated = tmp_path / "relocated"
    relocated.mkdir()
    for entry in before["model"]["files"]:
        target = relocated / entry["name"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((Path(input_files.model) / entry["name"]).read_bytes())
    train_copy = tmp_path / "renamed-data.bin"
    train_copy.write_bytes(Path(input_files.train_file[0]).read_bytes())
    after = verify.collect_inputs(str(relocated), [str(train_copy)], input_files.val_file)
    assert after["model_revision"] == before["model_revision"]
    assert after["data_revision"] == before["data_revision"]
    datasets = [*input_files.train_file, *input_files.val_file]
    ordered = verify.collect_inputs(input_files.model, datasets, input_files.val_file)
    reversed_inputs = verify.collect_inputs(input_files.model, datasets[::-1], input_files.val_file)
    repeated = verify.collect_inputs(input_files.model, input_files.train_file * 2, input_files.val_file)
    swapped_roles = verify.collect_inputs(input_files.model, input_files.val_file, input_files.train_file)
    assert (
        len(
            {
                before["data_revision"],
                ordered["data_revision"],
                reversed_inputs["data_revision"],
                repeated["data_revision"],
                swapped_roles["data_revision"],
            }
        )
        == 5
    )


def test_input_model_names_and_all_bytes_contribute_to_identity(input_files):
    before = verify.collect_inputs(input_files.model, input_files.train_file, input_files.val_file)
    weights = Path(input_files.model) / "weights" / "shard.bin"
    with weights.open("r+b") as stream:
        stream.seek(1024 * 1024)
        stream.write(b"changed weights")
    changed = verify.collect_inputs(input_files.model, input_files.train_file, input_files.val_file)
    assert changed["model_revision"] != before["model_revision"]
    assert changed["data_revision"] == before["data_revision"]
    weights.rename(weights.with_name("renamed.bin"))
    renamed = verify.collect_inputs(input_files.model, input_files.train_file, input_files.val_file)
    assert renamed["model_revision"] != changed["model_revision"]


def test_input_manifest_supports_regular_file_symlinks_but_never_executes_model_code(input_files, tmp_path):
    blob = tmp_path / "external-blob"
    blob.write_bytes(b"content-addressed cache weights")
    model = Path(input_files.model)
    (model / "linked.bin").symlink_to(blob)
    marker = tmp_path / "must-not-exist"
    (model / "model.py").write_text(f"open({str(marker)!r}, 'w').write('executed')\n")
    manifest = verify.collect_inputs(input_files.model, input_files.train_file, input_files.val_file)
    linked = next(item for item in manifest["model"]["files"] if item["name"] == "linked.bin")
    assert linked["sha256"] == verify.digest(blob)
    assert not marker.exists()


@pytest.mark.parametrize(
    "fault",
    [
        "relative_model",
        "relative_train",
        "relative_val",
        "root",
        "missing",
        "file",
        "empty",
        "empty_train",
        "empty_val",
    ],
)
def test_input_collection_rejects_implicit_or_missing_inputs(input_files, tmp_path, fault):
    if fault == "relative_model":
        input_files.model = "model"
    elif fault == "relative_train":
        input_files.train_file = ["train.parquet"]
    elif fault == "relative_val":
        input_files.val_file = ["validation.parquet"]
    elif fault == "root":
        input_files.model = "/"
    elif fault == "missing":
        input_files.train_file = [str(tmp_path / "missing")]
    elif fault == "file":
        input_files.model = input_files.train_file[0]
    elif fault == "empty":
        empty = tmp_path / "empty"
        empty.mkdir()
        input_files.model = str(empty)
    elif fault == "empty_train":
        input_files.train_file = []
    elif fault == "empty_val":
        input_files.val_file = []
    with pytest.raises((ValueError, OSError)):
        verify.freeze_inputs(input_files)
    assert not Path(input_files.output).exists()


@pytest.mark.parametrize("fault", ["directory_link", "broken_link", "fifo", "dataset_directory"])
def test_input_collection_rejects_unreadable_or_nonregular_entries(input_files, tmp_path, fault):
    if fault == "directory_link":
        (Path(input_files.model) / "unvisited").symlink_to(tmp_path, target_is_directory=True)
    elif fault == "broken_link":
        (Path(input_files.model) / "unvisited").symlink_to(tmp_path / "missing")
    elif fault == "fifo":
        os.mkfifo(Path(input_files.model) / "unvisited")
    else:
        input_files.train_file = [input_files.model]
    with pytest.raises((ValueError, OSError)):
        verify.freeze_inputs(input_files)
    assert not Path(input_files.output).exists()


def test_input_walk_permission_errors_are_not_silently_skipped(input_files, monkeypatch):
    def fail_walk(model, *, followlinks, onerror):
        onerror(PermissionError("synthetic unreadable subtree"))
        return iter(())

    monkeypatch.setattr(verify.os, "walk", fail_walk)
    with pytest.raises(PermissionError, match="unreadable subtree"):
        verify.freeze_inputs(input_files)
    assert not Path(input_files.output).exists()


@pytest.mark.parametrize("fault", ["bytes", "added_file", "removed_file", "symlink_target"])
def test_input_mutation_after_an_earlier_file_hash_is_rejected(input_files, tmp_path, monkeypatch, fault):
    first = Path(input_files.model) / "config.json"
    if fault == "symlink_target":
        target = tmp_path / "config-target"
        target.write_bytes(first.read_bytes())
        first.unlink()
        first.symlink_to(target)
    original = verify.hash_input_file
    changed = False

    def mutate_after_hash(path):
        nonlocal changed
        result = original(path)
        if path == first and not changed:
            changed = True
            if fault == "bytes":
                first.write_text('{"modified": true}\n')
            elif fault == "added_file":
                (first.parent / "extra.json").write_text("{}")
            elif fault == "removed_file":
                first.unlink()
            else:
                replacement = tmp_path / "replacement"
                replacement.write_bytes(first.read_bytes())
                first.unlink()
                first.symlink_to(replacement)
        return result

    monkeypatch.setattr(verify, "hash_input_file", mutate_after_hash)
    with pytest.raises((ValueError, OSError)):
        verify.freeze_inputs(input_files)
    assert not Path(input_files.output).exists()


def test_input_file_change_while_reading_is_rejected(input_files, monkeypatch):
    target = Path(input_files.model) / "weights" / "shard.bin"
    original = verify.hashlib.sha256

    class MutatingDigest:
        def __init__(self):
            self.digest = original()
            self.changed = False

        def update(self, chunk):
            self.digest.update(chunk)
            if not self.changed:
                self.changed = True
                with target.open("ab") as stream:
                    stream.write(b"concurrent mutation")

        def hexdigest(self):
            return self.digest.hexdigest()

    monkeypatch.setattr(verify.hashlib, "sha256", MutatingDigest)
    with pytest.raises(ValueError, match="changed while hashing"):
        verify.hash_input_file(target)


@pytest.mark.parametrize("fault", ["relative", "existing", "inside_model", "data_file", "broken_link"])
def test_input_manifest_output_cannot_overwrite_or_contaminate_inputs(input_files, tmp_path, fault):
    if fault == "relative":
        input_files.output = "relative-inputs.json"
    elif fault == "existing":
        Path(input_files.output).write_text("preserve me")
    elif fault == "inside_model":
        input_files.output = str(Path(input_files.model) / "new-manifest.json")
    elif fault == "data_file":
        input_files.output = input_files.train_file[0]
    else:
        Path(input_files.output).symlink_to(tmp_path / "missing")
    before = Path(input_files.train_file[0]).read_bytes()
    with pytest.raises(ValueError):
        verify.freeze_inputs(input_files)
    assert Path(input_files.train_file[0]).read_bytes() == before
    if fault == "existing":
        assert Path(input_files.output).read_text() == "preserve me"


def test_input_manifest_reference_rehashes_actual_files(input_files, tmp_path, capsys):
    assert verify.freeze_inputs(input_files) == 0
    original = Path(input_files.output).read_bytes()
    input_files.reference = input_files.output
    input_files.output = str(tmp_path / "inputs-after.json")
    assert verify.freeze_inputs(input_files) == 0
    capsys.readouterr()
    after = verify.load(input_files.output)
    assert after["reference_sha256"] == hashlib.sha256(original).hexdigest()
    assert Path(input_files.reference).read_bytes() == original
    Path(input_files.train_file[0]).write_bytes(b"changed data")
    input_files.output = str(tmp_path / "must-not-save.json")
    with pytest.raises(ValueError, match="differ from the reference"):
        verify.freeze_inputs(input_files)
    assert not Path(input_files.output).exists()


@pytest.mark.parametrize("fault", ["kind", "algorithm", "model_revision", "data_revision", "verifier_sha256", "model"])
def test_input_reference_cannot_substitute_fabricated_identity(input_files, tmp_path, fault):
    verify.freeze_inputs(input_files)
    reference = verify.load(input_files.output)
    reference[fault] = "synthetic-invalid-reference"
    write(Path(input_files.output), reference)
    input_files.reference = input_files.output
    input_files.output = str(tmp_path / "must-not-save.json")
    with pytest.raises(ValueError, match="differ from the reference"):
        verify.freeze_inputs(input_files)
    assert not Path(input_files.output).exists()


@pytest.mark.parametrize("fault", ["symlink", "missing", "relative", "duplicate_keys"])
def test_input_reference_must_be_an_unambiguous_regular_manifest(input_files, tmp_path, fault):
    verify.freeze_inputs(input_files)
    original = input_files.output
    input_files.reference = original
    input_files.output = str(tmp_path / "after.json")
    if fault == "symlink":
        reference = tmp_path / "linked.json"
        reference.symlink_to(original)
        input_files.reference = str(reference)
    elif fault == "missing":
        input_files.reference = str(tmp_path / "missing.json")
    elif fault == "relative":
        input_files.reference = "inputs-before.json"
    else:
        Path(original).write_text('{"kind": "input-manifest", "kind": "forged"}')
    with pytest.raises((ValueError, OSError)):
        verify.freeze_inputs(input_files)
    assert not Path(input_files.output).exists()


def test_input_reference_changes_during_collection_are_rejected(input_files, tmp_path, monkeypatch):
    verify.freeze_inputs(input_files)
    input_files.reference = input_files.output
    input_files.output = str(tmp_path / "after.json")
    original = verify.collect_inputs

    def change_reference(*args):
        result = original(*args)
        with Path(input_files.reference).open("a") as stream:
            stream.write("\n")
        return result

    monkeypatch.setattr(verify, "collect_inputs", change_reference)
    with pytest.raises(ValueError, match="reference changed during collection"):
        verify.freeze_inputs(input_files)
    assert not Path(input_files.output).exists()


@pytest.mark.parametrize("kind", ["cpu", "gpu"])
def test_input_manifest_is_not_execution_acceptance(evidence, input_files, kind):
    candidate, _report, directory = evidence
    manifest = verify.collect_inputs(input_files.model, input_files.train_file, input_files.val_file)
    if kind == "cpu":
        assert verify.report_errors(manifest, candidate, kind, directory)
    else:
        assert verify.gpu_errors(manifest, candidate, "h20-8", directory)


def test_freeze_inputs_cli_produces_observations_and_nonzero_on_mismatch(input_files, tmp_path, monkeypatch):
    argv = [
        "verify.py",
        "freeze-inputs",
        "--model",
        input_files.model,
        "--train-file",
        input_files.train_file[0],
        "--val-file",
        input_files.val_file[0],
        "--output",
        input_files.output,
    ]
    monkeypatch.setattr(sys, "argv", argv)
    assert verify.main() == 0
    Path(input_files.val_file[0]).write_bytes(b"changed validation data")
    argv[-1] = str(tmp_path / "after.json")
    argv.extend(["--reference", input_files.output])
    assert verify.main() == 1
    assert not (tmp_path / "after.json").exists()


class SyntheticDistribution:
    """Metadata-only fixture, not a distribution installed on the GPU server."""

    def __init__(self, name, version, root, *, record=True):
        self.metadata = {"Name": name}
        self.version = version
        self.root = root
        self.texts = {
            "METADATA": f"Name: {name}\nVersion: {version}\nHome-page: https://synthetic-secret@example.invalid/\n",
            "RECORD": "synthetic-file,synthetic-digest,1\n" if record else None,
            "direct_url.json": '{"url": "https://synthetic-token@example.invalid/package.whl"}',
        }

    def locate_file(self, filename):
        return self.root / filename

    def read_text(self, filename):
        return self.texts.get(filename)


@pytest.fixture
def site_environment(tmp_path, monkeypatch):
    root, site, shadow = (tmp_path / name for name in ("checkout", "site", "shadow"))
    for directory in (root, site, shadow):
        directory.mkdir()
    for module in verify.GPU_IMPORTS:
        package = (root if module == "verl" else site) / module
        package.mkdir()
        (package / "__init__.py").write_text("raise RuntimeError('synthetic module must not execute')\n")
    packages = [
        SyntheticDistribution("numpy", "2.2.6", site),
        SyntheticDistribution("numpy", "1.26.4", shadow),
        SyntheticDistribution("legacy-example", "1.0", site, record=False),
    ]
    baseline, _probe = resource_fixture()
    driver = {
        "devices": [
            {"uuid": device["uuid"], "name": device["name"], "driver_version": "999.1"} for device in baseline["gpus"]
        ],
        "query": {"argv": ["nvidia-smi", "synthetic"], "exit_code": 0, "stdout": "synthetic", "stderr": ""},
    }
    monkeypatch.setattr(verify.platform, "system", lambda: "Linux")
    monkeypatch.setattr(verify, "runtime_platform", lambda: {"system": "Linux", "python": "synthetic Python"})
    monkeypatch.setattr(verify, "driver_environment", lambda: copy.deepcopy(driver))
    monkeypatch.setattr(verify, "git", lambda *args: str(root))
    monkeypatch.setattr(verify.shutil, "which", lambda *args: str(Path(sys.executable).with_name("python3")))
    monkeypatch.setattr(verify.importlib.metadata, "distributions", lambda **kwargs: iter(packages))
    monkeypatch.setattr(
        sys, "path", [str(root / "scripts"), str(site), str(tmp_path / "absent-stdlib.zip"), *sys.path[1:]]
    )
    return SimpleNamespace(root=root, site=site, shadow=shadow, packages=packages, driver=driver, directory=tmp_path)


def test_environment_inventory_preserves_shadowed_distributions_and_record_gaps(site_environment):
    fixture = site_environment
    record = verify.collect_site_environment()
    snapshot = record["snapshot"]
    packages = snapshot["packages"]
    assert {package["version"] for package in packages["installed"] if package["name"] == "numpy"} == {
        "2.2.6",
        "1.26.4",
    }
    assert packages["selected_metadata"]["numpy"]["version"] == "2.2.6"
    assert packages["selected_metadata"]["legacy-example"]["record_available"] is False
    assert snapshot["import_origins"]["numpy"]["path"] == str(fixture.site / "numpy" / "__init__.py")
    assert snapshot["import_origins"]["verl"]["path"] == str(fixture.root / "verl" / "__init__.py")
    assert record["environment_id"] == "sha256:" + verify.input_content_digest(snapshot)
    assert snapshot["coverage"] == "distribution-metadata-and-top-level-origins"
    assert "candidate" not in record and "status" not in record
    assert len(record["driver_queries"]) == 2
    encoded = json.dumps(record)
    assert "synthetic-secret" not in encoded and "synthetic-token" not in encoded


@pytest.mark.parametrize("precedence", ["fallback", "override"])
def test_environment_resolves_editable_imports_in_fresh_interpreter(site_environment, monkeypatch, precedence):
    fixture = site_environment
    editable = fixture.directory / "editable-source" / "vllm" / "__init__.py"
    editable.parent.mkdir(parents=True)
    editable.write_text("raise RuntimeError('editable package must not be imported by the collector')\n")
    if precedence == "fallback":
        (fixture.site / "vllm" / "__init__.py").unlink()
        (fixture.site / "vllm").rmdir()
    startup = fixture.directory / "startup"
    startup.mkdir()
    registration = (
        "sys.meta_path.append(EditableFinder)"
        if precedence == "fallback"
        else "sys.meta_path.insert(0, EditableFinder)"
    )
    (startup / "sitecustomize.py").write_text(
        "import importlib.util\nimport sys\n"
        "class EditableFinder:\n"
        "    @classmethod\n"
        "    def find_spec(cls, fullname, path=None, target=None):\n"
        "        if fullname == 'vllm':\n"
        f"            return importlib.util.spec_from_file_location(fullname, {str(editable)!r})\n"
        "        return None\n"
        f"{registration}\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(startup))
    stale_module = SimpleNamespace(
        __spec__=importlib.util.spec_from_file_location("vllm", str(fixture.site / "numpy" / "__init__.py"))
    )
    monkeypatch.setitem(sys.modules, "vllm", stale_module)
    original_path = list(sys.path)
    observation = verify.collect_site_environment()
    assert observation["snapshot"]["import_origins"]["vllm"]["path"] == str(editable)
    assert (
        observation["snapshot"]["import_origins"]["vllm"]["sha256"] == hashlib.sha256(editable.read_bytes()).hexdigest()
    )
    assert sys.modules["vllm"] is stale_module
    assert sys.path == original_path


@pytest.mark.parametrize(
    "fault", ["nonzero", "timeout", "malformed", "missing", "extra", "relative", "nonregular", "missing_file"]
)
def test_environment_import_probe_failures_stay_closed(site_environment, monkeypatch, fault):
    fixture = site_environment
    paths = [str(fixture.root), *sys.path[1:]]
    resolved = {
        name: str((fixture.root if name == "verl" else fixture.site) / name / "__init__.py")
        for name in verify.GPU_IMPORTS
    }
    if fault == "missing":
        del resolved["vllm"]
    elif fault == "extra":
        resolved["unexpected"] = resolved["vllm"]
    elif fault == "relative":
        resolved["vllm"] = "vllm/__init__.py"
    elif fault == "nonregular":
        resolved["vllm"] = str(fixture.site / "vllm")
    elif fault == "missing_file":
        resolved["vllm"] = str(fixture.site / "vllm" / "missing.py")

    def probe(argv, **kwargs):
        assert argv[:3] == [sys.executable, "-B", "-c"]
        assert json.loads(argv[-2]) == paths
        assert json.loads(argv[-1]) == list(verify.GPU_IMPORTS)
        assert kwargs["cwd"] == str(fixture.root) and kwargs["timeout"] == 30
        if fault == "timeout":
            raise subprocess.TimeoutExpired(argv, 30)
        return SimpleNamespace(
            returncode=3 if fault == "nonzero" else 0,
            stdout="synthetic-private-token" if fault == "malformed" else json.dumps(resolved),
            stderr="synthetic-private-token",
        )

    monkeypatch.setattr(verify.subprocess, "run", probe)
    with pytest.raises((ValueError, OSError, subprocess.TimeoutExpired)) as error:
        verify.resolve_runtime_imports(paths)
    assert "synthetic-private-token" not in str(error.value)


@pytest.mark.parametrize(
    ("metadata_path", "digest_key"),
    [
        ("PyGObject-3.48.2.egg-info", "legacy-egg-info"),
        ("PyGObject-3.48.2.egg-info/PKG-INFO", "PKG-INFO"),
        ("pygobject-3.48.2.dist-info/METADATA", "METADATA"),
    ],
)
def test_environment_inventory_reads_native_metadata_layouts(tmp_path, metadata_path, digest_key):
    source = tmp_path / metadata_path
    source.parent.mkdir(parents=True, exist_ok=True)
    metadata = (
        "Metadata-Version: 2.1\nName: PyGObject\nVersion: 3.48.2\n"
        "Home-page: https://synthetic-private-token@example.invalid/\n"
    )
    source.write_text(metadata)
    before = verify.distribution_inventory([str(tmp_path)])
    package = before["selected_metadata"]["pygobject"]
    assert package["name"] == "pygobject" and package["version"] == "3.48.2"
    assert package["record_available"] is False
    assert package["metadata_text_sha256"][digest_key] == hashlib.sha256(metadata.encode()).hexdigest()
    assert "synthetic-private-token" not in json.dumps(before)
    changed = metadata + "Summary: changed metadata with unchanged package version\n"
    source.write_text(changed)
    after = verify.distribution_inventory([str(tmp_path)])
    assert before != after
    assert (
        after["selected_metadata"]["pygobject"]["metadata_text_sha256"][digest_key]
        == hashlib.sha256(changed.encode()).hexdigest()
    )


@pytest.mark.parametrize("metadata", ["", "Name: PyGObject\n", "Version: 3.48.2\n"])
def test_environment_inventory_rejects_incomplete_file_egg_info(tmp_path, metadata):
    (tmp_path / "PyGObject-3.48.2.egg-info").write_text(metadata)
    with pytest.raises(ValueError, match="lacks a name or version"):
        verify.distribution_inventory([str(tmp_path)])


def test_environment_capture_never_serializes_arbitrary_credentials(site_environment, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-secret-token")
    monkeypatch.setenv("GH_TOKEN", "synthetic-secret-token")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    monkeypatch.setenv("RAY_TMPDIR", "/synthetic/per-case-output")
    record = verify.collect_site_environment()
    assert record["snapshot"]["environment"]["CUDA_VISIBLE_DEVICES"] == "0,1,2,3,4,5,6,7"
    encoded = json.dumps(record)
    assert "synthetic-secret-token" not in encoded
    assert "/synthetic/per-case-output" not in encoded


def test_environment_id_changes_for_same_version_origin_edits(site_environment):
    before = verify.collect_site_environment()
    origin = site_environment.site / "numpy" / "__init__.py"
    origin.write_text("raise RuntimeError('different synthetic origin, unchanged package version')\n")
    after = verify.collect_site_environment()
    assert before["snapshot"]["packages"] == after["snapshot"]["packages"]
    assert before["environment_id"] != after["environment_id"]


def test_environment_id_reflects_shadow_selection_order(site_environment):
    before = verify.collect_site_environment()
    site_environment.packages[:2] = site_environment.packages[:2][::-1]
    after = verify.collect_site_environment()
    assert before["snapshot"]["packages"]["installed"] == after["snapshot"]["packages"]["installed"]
    assert after["snapshot"]["packages"]["selected_metadata"]["numpy"]["version"] == "1.26.4"
    assert before["environment_id"] != after["environment_id"]


@pytest.mark.parametrize("fault", ["missing", "another_prefix"])
def test_environment_collector_cannot_describe_a_different_launcher_python(site_environment, monkeypatch, fault):
    other = site_environment.directory / "other-env" / "bin"
    other.mkdir(parents=True)
    launcher = other / "python3"
    launcher.symlink_to(Path(sys.executable).resolve())
    monkeypatch.setattr(verify.shutil, "which", lambda *args: None if fault == "missing" else str(launcher))
    monkeypatch.setattr(verify, "driver_environment", lambda: pytest.fail("Wrong Python must fail before GPU queries"))
    with pytest.raises(ValueError, match="PATH python3"):
        verify.collect_site_environment()


@pytest.mark.parametrize("fault", ["name", "version", "metadata", "no_packages", "missing_origin"])
def test_incomplete_environment_observations_fail_closed(site_environment, fault):
    fixture = site_environment
    if fault == "name":
        fixture.packages[0].metadata["Name"] = None
    elif fault == "version":
        fixture.packages[0].version = None
    elif fault == "metadata":
        fixture.packages[0].texts["METADATA"] = None
    elif fault == "no_packages":
        fixture.packages.clear()
    else:
        (fixture.root / "verl" / "__init__.py").unlink()
    with pytest.raises((ValueError, OSError)):
        verify.collect_site_environment()


@pytest.mark.parametrize("fault", ["metadata", "driver", "origin", "launch_environment"])
def test_environment_changes_during_collection_are_rejected(site_environment, monkeypatch, fault):
    original = verify.resolve_runtime_imports
    changed = False

    def change_after_resolution(paths):
        nonlocal changed
        result = original(paths)
        if not changed:
            changed = True
            if fault == "metadata":
                site_environment.packages[0].version = "99.0"
            elif fault == "driver":
                site_environment.driver["devices"][0]["driver_version"] = "999.2"
            elif fault == "origin":
                (site_environment.site / "numpy" / "__init__.py").write_text("pass\n")
            else:
                monkeypatch.setenv("LD_LIBRARY_PATH", "/synthetic/changed")
        return result

    monkeypatch.setattr(verify, "resolve_runtime_imports", change_after_resolution)
    with pytest.raises(ValueError, match="changed"):
        verify.collect_site_environment()


@pytest.mark.parametrize("fault", ["nonzero", "timeout", "empty", "na", "duplicate", "bad_uuid"])
def test_environment_driver_identity_must_be_observed(tmp_path, monkeypatch, fault):
    baseline, _probe = resource_fixture()
    line = f"{baseline['gpus'][0]['uuid']}, NVIDIA H20, 999.1"
    stdout = {
        "empty": "",
        "na": line.replace("999.1", "[N/A]"),
        "duplicate": line + "\n" + line,
        "bad_uuid": "0, NVIDIA H20, 999.1",
    }.get(fault, line)

    def query(argv, **kwargs):
        assert kwargs["timeout"] == 10
        if fault == "timeout":
            raise subprocess.TimeoutExpired(argv, 10)
        return SimpleNamespace(returncode=3 if fault == "nonzero" else 0, stdout=stdout, stderr="synthetic")

    monkeypatch.setattr(verify.subprocess, "run", query)
    with pytest.raises((ValueError, subprocess.TimeoutExpired)):
        verify.driver_environment()


def test_environment_reference_is_reobserved_not_merely_copied(site_environment, capsys):
    fixture = site_environment
    args = SimpleNamespace(output=str(fixture.directory / "environment-before.json"), reference=None)
    assert verify.freeze_environment(args) == 0
    before = verify.load(args.output)
    args.reference, args.output = args.output, str(fixture.directory / "environment-after.json")
    assert verify.freeze_environment(args) == 0
    after = verify.load(args.output)
    assert after["environment_id"] == before["environment_id"]
    assert after["reference_sha256"] == verify.digest(Path(args.reference))
    capsys.readouterr()
    fixture.driver["devices"][0]["driver_version"] = "999.2"
    args.output = str(fixture.directory / "must-not-save.json")
    with pytest.raises(ValueError, match="differs from the reference"):
        verify.freeze_environment(args)
    assert not Path(args.output).exists()


@pytest.mark.parametrize("fault", ["relative", "existing", "inside_checkout", "reference_kind"])
def test_environment_output_and_reference_guards(site_environment, fault):
    fixture = site_environment
    args = SimpleNamespace(output=str(fixture.directory / "environment.json"), reference=None)
    if fault == "relative":
        args.output = "environment.json"
    elif fault == "existing":
        Path(args.output).write_text("preserve me")
    elif fault == "inside_checkout":
        args.output = str(fixture.root / "environment.json")
    else:
        reference = fixture.directory / "reference.json"
        write(reference, {"kind": "gpu"})
        args.reference = str(reference)
    with pytest.raises(ValueError):
        verify.freeze_environment(args)
    if fault == "existing":
        assert Path(args.output).read_text() == "preserve me"


@pytest.mark.parametrize("kind", ["cpu", "gpu"])
def test_environment_inventory_is_not_execution_acceptance(evidence, site_environment, kind):
    candidate, _report, directory = evidence
    observation = verify.collect_site_environment()
    if kind == "cpu":
        assert verify.report_errors(observation, candidate, kind, directory)
    else:
        assert verify.gpu_errors(observation, candidate, "h20-8", directory)


@pytest.mark.parametrize("kind", ["cpu", "gpu"])
def test_recipe_is_never_accepted_as_execution_evidence(evidence, kind):
    candidate, _report, directory = evidence
    plan = verify.diagnostic_recipe(_recipe_args())
    errors = verify.report_errors(plan, candidate, kind, directory)
    assert f"missing successful, clean {kind} report" in errors


def test_dirty_worktree_cannot_become_cpu_acceptance(monkeypatch, tmp_path):
    monkeypatch.setattr(verify, "identity", lambda: {"sha": "a" * 40, "tree": "b" * 40, "clean": False})
    monkeypatch.setattr(verify, "output_dir", lambda *_args: pytest.fail("No evidence directory may be allocated"))
    with pytest.raises(ValueError, match="clean checkout"):
        verify.cpu(SimpleNamespace(output=tmp_path / "report"))


def test_gpu_preflight_blocks_bad_probe_before_any_training(evidence, monkeypatch):
    candidate, report, directory, _reviews = gpu_fixture(evidence)
    verify.save(directory / "candidate.json", candidate)
    report["probe"]["ranks"].pop()
    write(directory / "probe.json", report["probe"])
    monkeypatch.setattr(
        verify, "identity", lambda: {"sha": candidate["merge_sha"], "tree": candidate["tree"], "clean": True}
    )
    monkeypatch.setattr(verify, "check_candidate", lambda *_args: None)
    monkeypatch.setattr(verify, "run_command", lambda *_args, **_kwargs: pytest.fail("No training may start"))
    args = SimpleNamespace(
        candidate=directory / "candidate.json",
        profile="h20-16",
        probe=directory / "probe.json",
        plan=directory / "plan.json",
        output=directory / "unused",
    )
    with pytest.raises(ValueError, match="GPUs"):
        verify.gpu(args)


def test_zero_exit_without_case_artifacts_is_failed_collection(evidence, monkeypatch, capsys):
    candidate, _report, directory, _reviews = gpu_fixture(evidence)
    verify.save(directory / "candidate.json", candidate)
    output = directory / "empty-collection"
    output.mkdir()
    monkeypatch.setattr(
        verify, "identity", lambda: {"sha": candidate["merge_sha"], "tree": candidate["tree"], "clean": True}
    )
    monkeypatch.setattr(verify, "check_candidate", lambda *_args: None)
    monkeypatch.setattr(verify, "output_dir", lambda *_args: output)

    def no_artifacts(argv, log, timeout, extra_env):
        assert extra_env["DRV1_CASE"] == "disabled"
        log.write_text("synthetic command with no training or artifacts")
        return {"argv": argv, "exit_code": 0, "log": log.name, "sha256": verify.digest(log)}

    monkeypatch.setattr(verify, "run_command", no_artifacts)
    args = SimpleNamespace(
        candidate=directory / "candidate.json",
        profile="h20-16",
        probe=directory / "probe.json",
        plan=directory / "plan.json",
        timeout=10,
        output=output,
    )
    assert verify.gpu(args) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "failed"
    saved = verify.load(output / "report.json")
    assert len(saved["checks"]) == 1
    assert saved["checks"][0]["artifact_errors"]


@pytest.mark.parametrize("name", ["resize", "failure-cleanup"])
def test_expected_failure_is_not_a_successful_training_trace(evidence, name):
    candidate, report, directory, reviews = gpu_fixture(evidence)
    trace_path = directory / name / "trace.json"
    trace = verify.load(trace_path)
    trace["status"] = "passed" if name == "failure-cleanup" else "expected_failure"
    trace["analysis_exit_code"] = 0 if name == "failure-cleanup" else 1
    write(trace_path, trace)
    refresh_case(report, reviews, directory, name)
    assert verify.gpu_errors(report, candidate, "h20-16", directory, reviews)


@pytest.mark.parametrize("reuse", [False, True])
def test_run_identity_is_required_and_unique_even_if_all_links_agree(evidence, reuse):
    candidate, report, directory, reviews = gpu_fixture(evidence)
    name = "fixed-layout" if reuse else "disabled"
    run_id = report["checks"][0]["run_id"] if reuse else None
    check = next(item for item in report["checks"] if item["case"] == name)
    check["run_id"] = run_id
    reviews[name]["run_id"] = run_id
    for filename in ("case.json", "trace.json", "resources.json", "state.json"):
        path = directory / name / filename
        record = verify.load(path)
        record["run_id"] = run_id
        write(path, record)
    refresh_case(report, reviews, directory, name)
    assert "GPU case run identities are missing or reused" in verify.gpu_errors(
        report, candidate, "h20-16", directory, reviews
    )


def test_nccl_probe_implementation_is_bound_to_evidence(evidence):
    candidate, report, directory, reviews = gpu_fixture(evidence)
    report["probe"]["probe_code_sha256"] = "f" * 64
    write(directory / "probe.json", report["probe"])
    report["probe_sha256"] = verify.digest(directory / "probe.json")
    assert verify.gpu_errors(report, candidate, "h20-16", directory, reviews)


@pytest.mark.parametrize(
    "node, expected",
    [
        ("tests/test_case.py::test_one", ("tests.test_case", "test_one")),
        ("tests/test_case.py::Suite::test_one[a::b]", ("tests.test_case.Suite", "test_one[a::b]")),
        ("tests/a[b]/test_case.py::test_one[x[y::z]]", ("tests.a[b].test_case", "test_one[x[y::z]]")),
    ],
)
def test_junit_mapping_preserves_parameter_separators(node, expected):
    assert verify.junit_identity(node) == expected


@pytest.mark.parametrize("fault", ["empty", "unknown", "multi", "duplicate", "nodes", "deferred"])
def test_release_policy_cannot_silently_remove_or_expand_the_single_node_gate(fault):
    policy = copy.deepcopy(verify.acceptance_policy())
    if fault == "empty":
        policy["required_profiles"] = []
    elif fault == "unknown":
        policy["required_profiles"] = ["anything"]
    elif fault == "multi":
        policy["required_profiles"] = ["h20-16"]
    elif fault == "duplicate":
        policy["required_profiles"] *= 2
    elif fault == "nodes":
        policy["scope"]["nodes"] = True
    else:
        policy["deferred_profiles"] = []
    with pytest.raises(ValueError):
        verify.validate_policy(policy)


def test_candidate_must_commit_the_same_reviewed_support_policy(evidence, monkeypatch):
    candidate, _report, _directory = evidence
    current = {"sha": candidate["merge_sha"], "tree": candidate["tree"], "clean": True}
    monkeypatch.setattr(
        verify, "git", lambda *args: " ".join([current["sha"], candidate["base_sha"], candidate["head_sha"]])
    )
    monkeypatch.setattr(verify, "tree_policy_digest", lambda *_args: verify.policy_digest())
    verify.check_candidate(candidate, current)
    monkeypatch.setattr(verify, "tree_policy_digest", lambda *_args: "0" * 64)
    with pytest.raises(ValueError, match="committed candidate policy"):
        verify.check_candidate(candidate, current)


def test_native_trace_collection_uses_the_real_analyzer_without_claiming_gpu_acceptance(evidence, monkeypatch, capsys):
    candidate, _report, directory = evidence
    root = Path(__file__).resolve().parents[2]
    harness = runpy.run_path(str(root / "tests/experimental/one_step_off_policy/test_unified_trace_runtime_on_cpu.py"))
    runtime = runpy.run_path(str(root / "verl/utils/unified_trace.py"))
    raw = directory / "producer-output"
    raw.mkdir()
    binding = {"run_id": "d" * 32, "case": "disabled", "profile": "h20-8", "candidate": candidate}
    driver, _observed = harness["_install_driver"](harness["_load_methods"](), total_steps=2)
    recorder = runtime["Recorder"].__new__(runtime["Recorder"])
    recorder._directory = raw
    recorder.context = {"case_binding": binding}
    recorder.source = "driver"
    recorder.mark = driver._trace.mark
    recorder.write_resolved_config({"trainer": {"total_training_steps": 2}})
    asyncio.run(driver.fit())
    events = driver._trace.events
    for index, event in enumerate(events):
        event.update({"seq": index, "case_binding": binding})
    clock = {
        "origin": "driver",
        "source": "driver",
        "run_id": harness["RUN_ID"],
        "boot_id": harness["BOOT_ID"],
        "time_namespace": harness["TIME_NAMESPACE"],
        "start_mono_ns": events[0]["ns"] - 1,
        "case_binding": binding,
    }
    write(raw / "host-clock.json", clock)
    (raw / "events-driver-00000000.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
    verify.save(directory / "candidate.json", candidate)
    monkeypatch.setattr(verify, "check_candidate", lambda *_args: None)
    output = directory / "collected-native"
    args = SimpleNamespace(
        candidate=directory / "candidate.json",
        directory=raw,
        case="disabled",
        profile="h20-8",
        run_id=binding["run_id"],
        output=output,
    )
    assert verify.collect_trace(args) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "collected"
    summary = verify.load(output / "trace.json")
    assert summary["steps_completed"] == 2
    assert summary["executed_steps"] == 2
    assert summary["transitions"] == []
    assert summary["analysis_exit_code"] == 0
    assert (output / "trace-native.tar").is_file()
    assert not (output / "case.json").exists()
    assert not (output / "state.json").exists()
    assert not (output / "resources.json").exists()
    assert "full-case acceptance remain required" in verify.load(output / "collection.json")["scope"]
    args.run_id = "e" * 32
    args.output = directory / "must-not-be-created"
    with pytest.raises(ValueError, match="another case"):
        verify.collect_trace(args)
    assert not args.output.exists()


@pytest.fixture
def normal_case_artifacts(evidence, input_files, site_environment, resource_supervisor, monkeypatch):
    """CPU-only fake producer plus real analyzer/assemblers; no GPU execution or review is claimed."""
    candidate, _cpu, directory = evidence
    _candidate, gpu, _directory, _reviews = gpu_fixture(evidence)
    probe = copy.deepcopy(gpu["probe"])
    probe["profile"] = "h20-8"
    probe["ranks"] = probe["ranks"][:8]
    for rank in probe["ranks"]:
        rank["host"] = "synthetic-host"
    write(directory / "probe-normal.json", probe)
    write(directory / "candidate-normal.json", candidate)
    run_id = "d" * 32
    binding = {"candidate": candidate, "run_id": run_id, "case": "disabled", "profile": "h20-8"}
    for key, value in {
        "VERL_STARTUP_FUSED_FIRST_BATCH": "0",
        "VERL_RESIZE_VERIFY": "1",
        "VERL_CHECKPOINT_VERIFY": "0",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("VERL_CHECKPOINT_VERIFY_DIR", raising=False)
    verify.freeze_inputs(input_files)
    inputs_before = Path(input_files.output)
    input_files.reference = str(inputs_before)
    input_files.output = str(directory / "inputs-after.json")
    verify.freeze_inputs(input_files)
    environment_args = SimpleNamespace(output=str(directory / "environment-before.json"), reference=None)
    verify.freeze_environment(environment_args)
    environment_before = Path(environment_args.output)
    environment_args.reference = str(environment_before)
    environment_args.output = str(directory / "environment-after.json")
    verify.freeze_environment(environment_args)
    config = verify.load(directory / "disabled" / "resolved-config.json")["hydra"]
    set_nested(config, "trainer.nnodes", 1)
    set_nested(config, "rollout.nnodes", 1)
    set_nested(config, "actor_rollout_ref.model.path", input_files.model)
    set_nested(config, "data.train_files", input_files.train_file)
    set_nested(config, "data.val_files", input_files.val_file)
    set_nested(config, "actor_rollout_ref.rollout.checkpoint_engine.record_weight_sync", False)
    project_root = Path(__file__).resolve().parents[2]
    harness = runpy.run_path(
        str(project_root / "tests/experimental/one_step_off_policy/test_unified_trace_runtime_on_cpu.py")
    )
    set_nested(config, "data.train_batch_size", harness["BATCH_SIZE"])
    set_nested(config, "actor_rollout_ref.rollout.n", harness["SAMPLES"])
    runtime = runpy.run_path(str(project_root / "verl/utils/unified_trace.py"))
    driver, _observed = harness["_install_driver"](harness["_load_methods"](), total_steps=6)
    mark = driver._trace.mark

    def synthetic_metrics(name, **fields):
        if name == "actor_update_end":
            fields["metrics"] = {"actor/pg_loss": 0.1, "actor/grad_norm": 1.0, "actor/lr": 1e-6}
        mark(name, **fields)

    driver._trace.mark = synthetic_metrics
    raw = directory / "normal-producer"
    raw.mkdir()
    recorder = runtime["Recorder"].__new__(runtime["Recorder"])
    recorder._directory = raw
    recorder.context = {"case_binding": binding}
    recorder.source = "driver"
    recorder.mark = synthetic_metrics
    recorder.write_resolved_config(config)
    asyncio.run(driver.fit())
    events = driver._trace.events
    for index, event in enumerate(events):
        event.update({"seq": index, "case_binding": binding})
    clock = {
        "origin": "driver",
        "source": "driver",
        "run_id": harness["RUN_ID"],
        "boot_id": harness["BOOT_ID"],
        "time_namespace": harness["TIME_NAMESPACE"],
        "start_mono_ns": events[0]["ns"] - 1,
        "case_binding": binding,
    }
    write(raw / "host-clock.json", clock)
    (raw / "events-driver-00000000.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
    monkeypatch.setattr(verify, "check_candidate", lambda *_args: None)
    native_args = SimpleNamespace(
        candidate=directory / "candidate-normal.json",
        directory=raw,
        case="disabled",
        profile="h20-8",
        run_id=run_id,
        output=directory / "normal-native-export",
    )
    assert verify.collect_trace(native_args) == 0
    resource_supervisor.bindings.update(
        DRV1_CANDIDATE_JSON=json.dumps(candidate), DRV1_RUN_ID=run_id, DRV1_CASE="disabled"
    )
    observed_resources = verify.supervise_resources(
        [sys.executable, "-c", "print('synthetic CPU command; not GPU training')"],
        resource_supervisor.out,
        resource_supervisor.probe,
        "h20-8",
        resource_supervisor.bindings,
        10,
        0,
    )
    assert observed_resources["status"] == "released"
    return SimpleNamespace(
        candidate=directory / "candidate-normal.json",
        probe=directory / "probe-normal.json",
        case="disabled",
        profile="h20-8",
        run_id=run_id,
        native=native_args.output,
        resources=resource_supervisor.out,
        inputs_before=inputs_before,
        inputs_after=Path(input_files.output),
        environment_before=environment_before,
        environment_after=Path(environment_args.output),
        output=directory / "assembled" / "disabled",
    )


def test_normal_case_assembly_uses_real_analyzer_output_but_never_claims_gpu_acceptance(
    normal_case_artifacts, monkeypatch, capsys
):
    args = normal_case_artifacts
    capsys.readouterr()
    monkeypatch.setattr(verify, "run_command", lambda *args: pytest.fail("Assembly must not execute workloads"))
    monkeypatch.setattr(verify, "credential", lambda: pytest.fail("Assembly must not access publishing credentials"))
    monkeypatch.setattr(verify, "api", lambda *args: pytest.fail("Assembly must not publish"))
    assert verify.assemble_normal_case(args) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "assembled"
    record = verify.load(args.output / "case.json")
    state = verify.load(args.output / "state.json")
    training = verify.load(args.output / "training.json")
    assert record["steps_completed"] == len(training["updates"]) == 6
    assert state["status"] == "not_applicable" and state["components"] == []
    assert "reviewed_by" not in record
    assert verify.load(args.output / "assembly.json") == {"status": "assembled", "errors": []}
    with pytest.raises(ValueError, match="dedicated multi-phase"):
        verify.assemble_normal_case(SimpleNamespace(**{**vars(args), "case": "failure-cleanup"}))


@pytest.fixture
def failure_case_artifacts(normal_case_artifacts, resource_supervisor):
    """Use the CPU driver harness and an actual exit-one process with explicitly fake GPUs."""
    args = normal_case_artifacts
    root = args.candidate.parent
    binding = {
        "candidate": verify.load(args.candidate),
        "run_id": "f" * 32,
        "case": "failure-cleanup",
        "profile": "h20-8",
    }
    raw = synthetic_failure_evidence(binding)
    training = root / "failure-training"
    native = training / "unified-trace" / raw["clock"]["run_id"]
    weights, faults = root / "failure-weights", root / "failure-receipts"
    for directory in (native, weights, faults):
        directory.mkdir(parents=True)
    config = verify.load(args.native / "native" / "resolved-config.json")
    config["case_binding"] = binding
    for field, key in verify.FEATURE_PATHS.items():
        set_nested(config["configuration"], key, verify.case_configuration("failure-cleanup")[field])
    for key, value in {
        "trainer.default_local_dir": str(training),
        "trainer.save_freq": -1,
        "actor_rollout_ref.rollout.checkpoint_engine.record_weight_sync": True,
        "actor_rollout_ref.rollout.checkpoint_engine.weight_sync_record_dir": str(weights),
    }.items():
        set_nested(config["configuration"], key, value)
    write(native / "resolved-config.json", config)
    raw["events"].insert(
        0,
        {
            **raw["events"][0],
            "name": "driver_config",
            "ns": raw["clock"]["start_mono_ns"],
            "filename": "resolved-config.json",
            "sha256": verify.digest(native / "resolved-config.json"),
        },
    )
    for index, event in enumerate(raw["events"]):
        event["seq"] = index
    write(native / "host-clock.json", raw["clock"])
    (native / "events-driver-00000000.jsonl").write_text("".join(json.dumps(event) + "\n" for event in raw["events"]))
    raw["fault"]["record_dir"] = str(faults)
    receipt = faults / f"resize-fault-{binding['run_id']}-rank0.json"
    write(receipt, raw["fault"])
    (weights / "weight-sync-synthetic.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in raw["weight_records"])
    )
    resources = root / "failure-resources"
    resources.mkdir()
    resource_supervisor.bindings.update(DRV1_RUN_ID=binding["run_id"], DRV1_CASE=binding["case"])
    observed = verify.supervise_resources(
        [sys.executable, "-c", f"raise RuntimeError({raw['fault']['message']!r})"],
        resources,
        resource_supervisor.probe,
        "h20-8",
        resource_supervisor.bindings,
        10,
        0,
    )
    assert observed["job_exit_code"] == 1 and observed["status"] == "released"
    return SimpleNamespace(
        **{
            **vars(args),
            "case": binding["case"],
            "run_id": binding["run_id"],
            "directory": native,
            "training_directory": training,
            "fault": receipt,
            "weights": weights,
            "resources": resources,
            "output": args.output.parent / "failure-cleanup",
        }
    )


def test_failure_assembly_preserves_nonzero_training_and_normal_analysis(failure_case_artifacts, monkeypatch, capsys):
    args = failure_case_artifacts
    capsys.readouterr()
    monkeypatch.setattr(verify, "credential", lambda: pytest.fail("Assembly must not access publishing credentials"))
    monkeypatch.setattr(verify, "api", lambda *args: pytest.fail("Assembly must not publish"))
    assert verify.assemble_failure_case(args) == 0
    assert json.loads(capsys.readouterr().out)["training_exit_code"] == 1
    case = verify.load(args.output / "case.json")
    trace = verify.load(args.output / "trace.json")
    assert case["steps_completed"] == 1 and trace["analysis_exit_code"] == 1
    assert verify.load(args.output / "failure-prefix.json")["completed_actor_updates"] == [1, 2]
    assert "expected one training_complete; found 0" in (args.output / "analysis.log").read_text()
    assert verify.load(args.output / "assembly.json") == {"status": "assembled", "errors": []}
    assert "reviewed_by" not in case
    assert verify.load(args.output / "resources.json")["job_exit_code"] == 1


@pytest.mark.parametrize("fault", ["marker", "timeout", "checkpoint", "weight_record", "unknown_gpu"])
def test_failure_assembly_rejects_unproven_abort(failure_case_artifacts, fault):
    args = failure_case_artifacts
    if fault in {"marker", "timeout"}:
        resources = verify.load(args.resources / "resources.json")
        if fault == "marker":
            (args.resources / resources["job_log"]).write_text("RuntimeError: unrelated failure\n")
            resources["job_log_sha256"] = verify.digest(args.resources / resources["job_log"])
        else:
            resources["job_exit_code"] = 124
        write(args.resources / "resources.json", resources)
    elif fault == "checkpoint":
        (args.training_directory / "global_step_2").mkdir()
    else:
        path = args.weights / "weight-sync-synthetic.jsonl"
        records = [json.loads(line) for line in path.read_text().splitlines()]
        if fault == "weight_record":
            records.pop()
        else:
            records[0]["inference_device_uuid"] = "GPU-00000000-0000-0000-0000-000000000099"
        path.write_text("".join(json.dumps(record) + "\n" for record in records))
    with pytest.raises(ValueError):
        verify.assemble_failure_case(args)


@pytest.mark.parametrize("changed", ["weights", "native"])
def test_failure_assembly_rejects_new_source_files_during_assembly(failure_case_artifacts, monkeypatch, changed):
    args = failure_case_artifacts
    original = verify.read_failure_bundle

    def mutate_source(*parameters):
        result = original(*parameters)
        target = (
            args.weights / "weight-sync-late.jsonl" if changed == "weights" else args.directory / "events-late.jsonl"
        )
        target.write_text("")
        return result

    monkeypatch.setattr(verify, "read_failure_bundle", mutate_source)
    with pytest.raises(ValueError, match="changed during assembly"):
        verify.assemble_failure_case(args)


@pytest.mark.parametrize(
    "changed",
    ["steps", "configuration", "trace_run", "original_fault", "raw_events", "missing_weight_inventory", "archive"],
)
def test_failure_gate_rejects_detached_summaries_and_originals(evidence, changed):
    candidate, report, directory, reviews = gpu_fixture(evidence)
    case_dir = directory / "failure-cleanup"
    proof = verify.load(case_dir / "failure.json")
    if changed == "steps":
        for name in ("case.json", "trace.json"):
            record = verify.load(case_dir / name)
            record["steps_completed"] = 0
            write(case_dir / name, record)
    elif changed == "configuration":
        record = verify.load(case_dir / "resolved-config.json")
        set_nested(record["hydra"], "trainer.total_training_steps", 99)
        write(case_dir / "resolved-config.json", record)
    elif changed == "trace_run":
        record = verify.load(case_dir / "trace.json")
        record["native_run_id"] = "different-driver"
        write(case_dir / "trace.json", record)
    elif changed == "original_fault":
        record = verify.load(case_dir / "fault.json")
        record["message"] = "detached fault"
        write(case_dir / "fault.json", record)
        proof["artifacts"]["fault.json"] = verify.digest(case_dir / "fault.json")
    elif changed == "raw_events":
        record = verify.load(case_dir / "failure-native.json")
        record["events"][0]["ns"] += 1
        write(case_dir / "failure-native.json", record)
        proof["sha256"] = proof["artifacts"]["failure-native.json"] = verify.digest(case_dir / "failure-native.json")
    elif changed == "missing_weight_inventory":
        del proof["artifacts"][proof["weight_files"][0]]
    else:
        (case_dir / "trace-native.tar").write_bytes(b"not a native archive")
        proof["artifacts"]["trace-native.tar"] = verify.digest(case_dir / "trace-native.tar")
        trace = verify.load(case_dir / "trace.json")
        trace["sha256"] = proof["artifacts"]["trace-native.tar"]
        write(case_dir / "trace.json", trace)
    write(case_dir / "failure.json", proof)
    refresh_case(report, reviews, directory, "failure-cleanup")
    assert verify.gpu_errors(report, candidate, "h20-16", directory, reviews)


@pytest.mark.parametrize(
    "fault", ["input_id", "environment_coverage", "raw_training", "wrong_resource_run", "native_bytes", "unhashed_job"]
)
def test_case_assembly_rejects_missing_modified_and_cross_run_artifacts(normal_case_artifacts, fault):
    args = normal_case_artifacts
    if fault == "input_id":
        before, after = verify.load(args.inputs_before), verify.load(args.inputs_after)
        before["model_revision"] = after["model_revision"] = "0" * 64
        write(args.inputs_before, before)
        after["reference_sha256"] = verify.digest(args.inputs_before)
        write(args.inputs_after, after)
    elif fault == "environment_coverage":
        before, after = verify.load(args.environment_before), verify.load(args.environment_after)
        before["snapshot"]["coverage"] = after["snapshot"]["coverage"] = "pretend-complete-image"
        for record in (before, after):
            record["environment_id"] = "sha256:" + verify.input_content_digest(record["snapshot"])
        write(args.environment_before, before)
        after["reference_sha256"] = verify.digest(args.environment_before)
        write(args.environment_after, after)
    elif fault == "raw_training":
        path = args.native / "native-training.json"
        record = verify.load(path)
        record["updates"][0]["metrics"]["actor/lr"] = 99.0
        write(path, record)
    elif fault == "wrong_resource_run":
        path = args.resources / "resources.json"
        record = verify.load(path)
        record["run_id"] = "e" * 32
        write(path, record)
    elif fault == "native_bytes":
        (args.native / "native" / "resolved-config.json").write_text("{}")
    else:
        (args.resources / "job.log").write_text("replaced job log")
    with pytest.raises(ValueError):
        verify.assemble_normal_case(args)
    if (args.output / "assembly.json").exists():
        assert verify.load(args.output / "assembly.json")["status"] == "failed"


def test_comparison_ignores_output_bookkeeping_but_not_observation_policy():
    before = {"hydra": {}}
    after = {"hydra": {}}
    for config, suffix in ((before, "control"), (after, "treatment")):
        set_nested(config["hydra"], "trainer.unified_trace.context", {"run_id": suffix})
        set_nested(config["hydra"], "actor_rollout_ref.rollout.checkpoint_engine.weight_sync_record_dir", "/" + suffix)
        set_nested(config["hydra"], "actor_rollout_ref.rollout.checkpoint_engine.record_weight_sync", True)
        set_nested(config["hydra"], "data.train_files", ["/shared-prepared/train.parquet"])
    assert verify.comparison_config(before, set()) == verify.comparison_config(after, set())
    set_nested(after["hydra"], "actor_rollout_ref.rollout.checkpoint_engine.record_weight_sync", False)
    assert verify.comparison_config(before, set()) != verify.comparison_config(after, set())


def test_checkpoint_case_assembly_produces_a_complete_bound_case_without_review(
    normal_case_artifacts, monkeypatch, capsys
):
    normal = normal_case_artifacts
    candidate = verify.load(normal.candidate)
    binding = {
        "candidate": candidate,
        "run_id": normal.run_id,
        "case": "checkpoint-resume",
        "profile": normal.profile,
    }
    raw = synthetic_checkpoint_evidence(binding)
    base = verify.load(normal.native / "native/resolved-config.json")["configuration"]
    for phase, actor_size in (("control", 4), ("resume", 6)):
        hydra = copy.deepcopy(base)
        hydra["trainer"].update(raw[phase]["config"]["configuration"]["trainer"])
        hydra["rollout"].update(raw[phase]["config"]["configuration"]["rollout"])
        for key, path in verify.FEATURE_PATHS.items():
            set_nested(hydra, path, verify.case_configuration("checkpoint-resume")[key])
        set_nested(hydra, "actor_rollout_ref.rollout.checkpoint_engine.record_weight_sync", True)
        set_nested(hydra, "algorithm.adv_estimator", "grpo")
        set_nested(hydra, "trainer.n_gpus_per_node", actor_size)
        set_nested(hydra, "actor_rollout_ref.rollout.n_gpus_per_node", 8 - actor_size)
        raw[phase]["config"]["configuration"] = hydra
        for device in raw[phase]["resources"]["gpus"]:
            device["host"] = "synthetic-host"
    proof_dir = normal.output.parent / "checkpoint-proof"
    proof_dir.mkdir(parents=True)
    write_synthetic_checkpoint_bundle(proof_dir, raw)
    request = SimpleNamespace(
        candidate=normal.candidate,
        probe=normal.probe,
        profile=normal.profile,
        run_id=normal.run_id,
        proof=proof_dir,
        inputs_before=normal.inputs_before,
        inputs_after=normal.inputs_after,
        environment_before=normal.environment_before,
        environment_after=normal.environment_after,
        output=normal.output.parent / "checkpoint-resume",
    )
    capsys.readouterr()
    monkeypatch.setattr(verify, "run_command", lambda *args: pytest.fail("Assembly must not launch training"))
    monkeypatch.setattr(verify, "credential", lambda: pytest.fail("Assembly must not read publication credentials"))
    assert verify.assemble_checkpoint_case(request) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "assembled"
    case = verify.load(request.output / "case.json")
    assert case["phase_executed_updates"] == {"control": 6, "resume": 3}
    assert case["steps_completed"] == 6
    assert "reviewed_by" not in case
    assert verify.load(request.output / "assembly.json") == {"status": "assembled", "errors": []}
    verify.read_checkpoint_bundle(request.output, binding)


@pytest.fixture
def gpu_bootstrap_fixture(tmp_path):
    tool = tmp_path / "tool"
    tool.mkdir()
    script = tool / "bootstrap_gpu.sh"
    original = Path(__file__).parents[2] / "scripts/drv1/bootstrap_gpu.sh"
    shutil.copyfile(original, script)
    wheelhouse = tmp_path / "wheels"
    wheelhouse.mkdir()
    contents = b"Synthetic integrity fixture, not an installable wheel.\n"
    wheel = wheelhouse / "sample-1.0-py3-none-any.whl"
    wheel.write_bytes(contents)
    checksum = hashlib.sha256(contents).hexdigest()
    profile = {
        "schema": 1,
        "profile": "h20-8-cu130",
        "python": {"implementation": "CPython", "major": 3, "minor": 12},
        "platform": {"system": "Linux", "machine": "x86_64"},
        "uv_version": "0.9.5",
        "package_count": 1,
        "packages": [
            {
                "name": "sample",
                "version": "1.0",
                "filename": wheel.name,
                "sha256": checksum,
                "metadata_sha256": "0" * 64,
                "bytes": len(contents),
            }
        ],
    }
    manifest = tool / "gpu-h20-cu130-artifacts.json"
    write(manifest, profile)
    requirements = tool / "requirements-gpu-h20-cu130.txt"
    requirements.write_text(f"sample==1.0 --hash=sha256:{checksum}\n")
    return SimpleNamespace(
        script=script,
        wheelhouse=wheelhouse,
        wheel=wheel,
        manifest=manifest,
        requirements=requirements,
        profile=profile,
        output=tmp_path / "new-output",
    )


def run_gpu_bootstrap_fixture(fixture):
    return subprocess.run(
        [
            "bash",
            str(fixture.script),
            "--wheelhouse",
            str(fixture.wheelhouse),
            "--output",
            str(fixture.output),
            "--verify-only",
        ],
        env={**os.environ, "PYTHON": sys.executable},
        capture_output=True,
        text=True,
        timeout=20,
    )


def test_gpu_bootstrap_verifies_artifacts_without_claiming_execution(gpu_bootstrap_fixture):
    fixture = gpu_bootstrap_fixture
    result = run_gpu_bootstrap_fixture(fixture)
    assert result.returncode == 0, result.stderr
    receipt = verify.load(fixture.output / "bootstrap.json")
    assert receipt["status"] == "verified-artifacts-only"
    assert receipt["gpu_acceptance"] is False
    assert receipt["commands"] == []
    assert not (fixture.output / "venv").exists()
    assert receipt["manifest_sha256"] == verify.digest(fixture.manifest)


@pytest.mark.parametrize(
    "defect",
    [
        "missing",
        "changed-bytes",
        "symlink",
        "unsafe-name",
        "duplicate-package",
        "count-mismatch",
        "boolean-size",
        "bad-metadata-hash",
        "bad-version",
        "bad-profile",
        "requirements",
        "crlf-requirements",
        "duplicate-json-key",
    ],
)
def test_gpu_bootstrap_rejects_incomplete_or_ambiguous_artifacts(gpu_bootstrap_fixture, defect):
    fixture = gpu_bootstrap_fixture
    package = fixture.profile["packages"][0]
    if defect == "missing":
        fixture.wheel.unlink()
    elif defect == "changed-bytes":
        fixture.wheel.write_bytes(b"x" * package["bytes"])
    elif defect == "symlink":
        actual = fixture.wheel.with_suffix(".original")
        fixture.wheel.rename(actual)
        fixture.wheel.symlink_to(actual)
    elif defect == "unsafe-name":
        package["filename"] = "../outside.whl"
    elif defect == "duplicate-package":
        fixture.profile["packages"].append(copy.deepcopy(package))
        fixture.profile["package_count"] = 2
    elif defect == "count-mismatch":
        fixture.profile["package_count"] = 2
    elif defect == "boolean-size":
        package["bytes"] = True
    elif defect == "bad-metadata-hash":
        package["metadata_sha256"] = "unverified"
    elif defect == "bad-version":
        package["version"] = "1.0\n--extra-index-url=https://invalid.example"
    elif defect == "bad-profile":
        fixture.profile["profile"] = "unreviewed"
    elif defect == "requirements":
        fixture.requirements.write_text("sample==2.0\n")
    elif defect == "crlf-requirements":
        fixture.requirements.write_bytes(fixture.requirements.read_bytes().replace(b"\n", b"\r\n"))
    write(fixture.manifest, fixture.profile)
    if defect == "duplicate-json-key":
        text = fixture.manifest.read_text().replace('"schema": 1', '"schema": 1, "schema": 1')
        fixture.manifest.write_text(text)
    result = run_gpu_bootstrap_fixture(fixture)
    assert result.returncode != 0
    assert not fixture.output.exists()
    assert json.loads(result.stderr)["status"] == "failed"


@pytest.mark.parametrize("kind", ["directory", "file", "symlink"])
def test_gpu_bootstrap_never_changes_existing_output(gpu_bootstrap_fixture, kind):
    fixture = gpu_bootstrap_fixture
    if kind == "file":
        fixture.output.write_text("existing user data")
        protected = fixture.output
    else:
        actual = fixture.output if kind == "directory" else fixture.output.with_name("original-output")
        actual.mkdir()
        protected = actual / "keep.txt"
        protected.write_text("existing user data")
        if kind == "symlink":
            fixture.output.symlink_to(actual)
    result = run_gpu_bootstrap_fixture(fixture)
    assert result.returncode != 0
    assert protected.read_text() == "existing user data"
    if kind != "file":
        assert sorted(path.name for path in fixture.output.iterdir()) == ["keep.txt"]


@pytest.mark.parametrize("tamper", [False, True])
def test_gpu_bootstrap_metadata_hashes_raw_bytes_not_normalized_text(tmp_path, monkeypatch, tamper):
    script = (Path(__file__).parents[2] / "scripts/drv1/bootstrap_gpu.sh").read_text()
    embedded = script.split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    assignment = next(
        node
        for node in ast.walk(ast.parse(embedded))
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "installed_check" for target in node.targets)
    )
    checker = ast.literal_eval(assignment.value)
    metadata_file = tmp_path / "sample-1.0.dist-info/METADATA"
    metadata_file.parent.mkdir()
    raw = b"Metadata-Version: 2.1\r\nName: sample\r\nVersion: 1.0\r\n"
    metadata_file.write_bytes(raw.replace(b"\r\n", b"\n") if tamper else raw)
    manifest = tmp_path / "manifest.json"
    write(
        manifest,
        {"packages": [{"name": "sample", "version": "1.0", "metadata_sha256": hashlib.sha256(raw).hexdigest()}]},
    )
    distribution = SimpleNamespace(
        metadata={"Name": "sample"},
        version="1.0",
        files=[Path("sample-1.0.dist-info/METADATA")],
        locate_file=lambda entry: tmp_path / entry,
        read_text=lambda name: pytest.fail("Text decoding must not replace the original metadata bytes"),
    )
    monkeypatch.setattr(importlib.metadata, "distributions", lambda: [distribution])
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["metadata-check", str(manifest)])
    if tamper:
        with pytest.raises(AssertionError):
            exec(compile(checker, "<bootstrap-metadata-test>", "exec"), {})
    else:
        exec(compile(checker, "<bootstrap-metadata-test>", "exec"), {})


def test_gpu_profile_data_is_portable_and_not_a_governance_only_change():
    directory = Path(__file__).parents[2] / "scripts/drv1"
    manifest = verify.load(directory / "gpu-h20-cu130-artifacts.json")
    packages = manifest["packages"]
    assert len(packages) == manifest["package_count"] == 243
    assert len({package["name"] for package in packages}) == len(packages)
    expected = "".join(
        f"{package['name']}=={package['version']} --hash=sha256:{package['sha256']}\n"
        for package in sorted(packages, key=lambda item: item["name"])
    )
    assert (directory / "requirements-gpu-h20-cu130.txt").read_bytes() == expected.encode()
    serialized = json.dumps(manifest)
    assert all(private not in serialized for private in ("/Users/", "/root/", "/file_system/", "GPU-"))
    for filename in ("bootstrap_gpu.sh", "gpu-h20-cu130-artifacts.json", "requirements-gpu-h20-cu130.txt"):
        assert not verify.governance_only(["scripts/drv1/" + filename])
