# Copyright 2026 Bytedance Ltd. and/or its affiliates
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

"""Exercise actual trainer ownership/version methods without optional GPU imports."""

import ast
import asyncio
import logging
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[3]
TRAINER = ROOT / "verl/experimental/one_step_off_policy/ray_trainer.py"
PARENT = ROOT / "verl/experimental/separation/ray_trainer.py"


def _methods(path, owner, names, **namespace):
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == owner)
    cls.bases = []
    cls.keywords = []
    cls.body = [n for n in cls.body if getattr(n, "name", None) in names]
    for node in cls.body:
        node.decorator_list = [d for d in node.decorator_list if isinstance(d, ast.Name) and d.id == "staticmethod"]
    namespace.setdefault("time", time)
    namespace.setdefault("os", os)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), str(path), "exec"), namespace)
    return namespace[owner]


def _config():
    return OmegaConf.create(
        {
            "actor_rollout_ref": {
                "hybrid_engine": True,
                "rollout": {"name": "vllm", "checkpoint_engine": {"backend": "nccl", "reuse_group": True}},
            },
            "trainer": {
                "nnodes": 1,
                "dynamic_resize": {"enable": True, "handoff": {"enable": True, "backend": "gpu_direct"}},
            },
            "rollout": {"nnodes": 1},
        }
    )


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("actor_rollout_ref.hybrid_engine", False),
        ("actor_rollout_ref.rollout.checkpoint_engine.backend", "naive"),
        ("actor_rollout_ref.rollout.name", "sglang"),
        ("actor_rollout_ref.rollout.checkpoint_manager_class", "custom.Manager"),
        ("actor_rollout_ref.rollout.checkpoint_engine.custom_backend_module", "custom_backend"),
        ("trainer.nnodes", 2),
        ("rollout.nnodes", 2),
        ("trainer.dynamic_resize.handoff.backend", "disk"),
        ("trainer.dynamic_resize.handoff.enable", False),
    ],
)
def test_unsupported_opt_in_is_rejected_before_training(key, value):
    cls = _methods(TRAINER, "OneStepOffRayTrainer", {"_validate_checkpoint_sync_config"}, OmegaConf=OmegaConf)
    config = _config()
    OmegaConf.update(config, key, value, force_add=True)
    with pytest.raises(ValueError, match="requires builtin"):
        cls._validate_checkpoint_sync_config(config)
    config.actor_rollout_ref.rollout.checkpoint_engine.reuse_group = False
    assert cls._validate_checkpoint_sync_config(config) is False


def test_observation_only_requires_a_destination():
    cls = _methods(TRAINER, "OneStepOffRayTrainer", {"_validate_checkpoint_sync_config"}, OmegaConf=OmegaConf)
    config = _config()
    config.actor_rollout_ref.rollout.checkpoint_engine.reuse_group = False
    config.actor_rollout_ref.rollout.checkpoint_engine.record_weight_sync = True
    with pytest.raises(ValueError, match="record_dir"):
        cls._validate_checkpoint_sync_config(config)
    config.actor_rollout_ref.rollout.checkpoint_engine.weight_sync_record_dir = "/tmp/example-events"
    assert cls._validate_checkpoint_sync_config(config) is True


@pytest.mark.parametrize("failure", [None, "training", "cleanup", "both"])
def test_fit_owns_release_and_never_masks_training_failure(failure):
    cls = _methods(TRAINER, "OneStepOffRayTrainer", {"fit"}, logger=logging.getLogger(__name__))
    trainer = cls()
    trainer._checkpoint_sync_active = True
    state = {"alive": True, "calls": 0}
    training_error = RuntimeError("training failed")
    cleanup_error = RuntimeError("release failed")

    async def run():
        assert state["alive"]
        if failure in ("training", "both"):
            raise training_error
        return "early or normal completion"

    async def close(reason):
        state["calls"] += 1
        state["reason"] = reason
        if failure in ("cleanup", "both"):
            raise cleanup_error
        state["alive"] = False

    trainer._fit_impl = run
    trainer.checkpoint_manager = SimpleNamespace(close=close)
    if failure:
        with pytest.raises(RuntimeError) as caught:
            asyncio.run(trainer.fit())
        assert caught.value is (training_error if failure in ("training", "both") else cleanup_error)
        if failure == "both" and hasattr(training_error, "add_note"):
            assert "release failed" in " ".join(training_error.__notes__)
    else:
        assert asyncio.run(trainer.fit()) == "early or normal completion"
    assert state["calls"] == 1
    assert state["alive"] == (failure in ("cleanup", "both"))
    assert state["reason"] == ("training_error" if failure in ("training", "both") else "training_exit")


@pytest.mark.parametrize("training_error_type", [RuntimeError, KeyboardInterrupt, asyncio.CancelledError])
@pytest.mark.parametrize("logging_error_type", [OSError, KeyboardInterrupt])
@pytest.mark.parametrize("unprintable_cleanup", [False, True])
def test_fit_preserves_primary_failure_when_cleanup_diagnostics_also_fail(
    training_error_type, logging_error_type, unprintable_cleanup
):
    records = []

    class FailingHandler(logging.Handler):
        def emit(self, record):
            records.append(record)
            raise logging_error_type("cleanup logger failed")

    class UnprintableCleanupError(RuntimeError):
        def __repr__(self):
            raise OSError("cleanup repr failed")

    diagnostic_logger = logging.Logger("drv1-failing-cleanup-handler", level=logging.ERROR)
    diagnostic_logger.addHandler(FailingHandler())
    diagnostic_logger.propagate = False
    cls = _methods(TRAINER, "OneStepOffRayTrainer", {"fit"}, logger=diagnostic_logger)
    trainer = cls()
    trainer._checkpoint_sync_active = True
    training_error = training_error_type("training failed")
    cleanup_error = UnprintableCleanupError("release failed") if unprintable_cleanup else RuntimeError("release failed")
    releases = []

    async def run():
        raise training_error

    async def close(reason):
        releases.append(reason)
        raise cleanup_error

    trainer._fit_impl = run
    trainer.checkpoint_manager = SimpleNamespace(close=close)
    with pytest.raises(BaseException) as caught:
        asyncio.run(trainer.fit())
    assert caught.value is training_error
    assert releases == ["training_error"]
    assert len(records) == 1
    detail = "UnprintableCleanupError" if unprintable_cleanup else "release failed"
    assert any(detail in note for note in training_error.__notes__)
    assert any(
        "cleanup logging also failed" in note and logging_error_type.__name__ in note
        for note in training_error.__notes__
    )


def test_failed_group_release_prevents_service_retirement():
    cls = _methods(TRAINER, "OneStepOffRayTrainer", {"_destroy_dynamic_resize_runtime", "_reuse_agent_loop_workers"})
    trainer = cls()
    trainer._checkpoint_sync_active = True
    trainer.hybrid_engine = True
    state = {"quiescent": False, "retired": False}

    async def abort():
        state["quiescent"] = True

    async def close(reason):
        assert state["quiescent"]
        raise RuntimeError("old group still owned")

    async def retire(*args, **kwargs):
        state["retired"] = True
        return {"shutdown": [], "slept": []}

    trainer.checkpoint_manager = SimpleNamespace(abort_replicas=abort, close=close)
    trainer.llm_server_manager = SimpleNamespace(retire_hybrid_replicas_below=retire)
    with pytest.raises(RuntimeError, match="old group still owned"):
        asyncio.run(trainer._destroy_dynamic_resize_runtime(actor_target=6))
    assert state == {"quiescent": True, "retired": False}


def test_actual_versions_follow_successful_updates_not_legacy_step_labels():
    cls = _methods(
        PARENT,
        "SeparateRayPPOTrainer",
        {"_fit_update_actor", "_fit_update_weights"},
        DataProto=object,
        marked_timer=lambda *args, **kwargs: nullcontext(),
        reduce_metrics=lambda values: values,
    )
    trainer = cls()
    trainer._checkpoint_sync_active = True
    trainer._checkpoint_weight_version = 0
    trainer.global_steps = 1
    trainer.config = SimpleNamespace(trainer=SimpleNamespace(critic_warmup=0))
    trainer.metrics = {}
    trainer.timing_raw = {}
    state = {"model": 0, "received": []}

    def update(batch):
        state["model"] += batch
        return SimpleNamespace(meta_info={"metrics": {"actual_model": state["model"]}})

    def sync(legacy, *, weight_version, trainer_step):
        # This receiver captures real model state at each actual call boundary.
        state["received"].append((legacy, trainer_step, weight_version, state["model"]))

    trainer._update_actor = update
    trainer.checkpoint_manager = SimpleNamespace(update_weights=sync)
    trainer._fit_update_weights()
    trainer._fit_update_actor(1)
    trainer.global_steps = 2
    trainer._fit_update_weights()
    assert state["received"] == [(1, 1, 0, 0), (2, 2, 1, 1)]

    def failed_update(batch):
        raise RuntimeError("actor update failed")

    trainer._update_actor = failed_update
    with pytest.raises(RuntimeError, match="actor update failed"):
        trainer._fit_update_actor(1)
    assert trainer._checkpoint_weight_version == 1
    trainer.config.trainer.critic_warmup = 3
    trainer._fit_update_actor(1)
    assert trainer._checkpoint_weight_version == 1


@pytest.mark.parametrize("restored,warmup,expected", [(0, 0, 0), (4, 0, 4), (4, 3, 2), (1, 3, 0)])
def test_restored_completed_updates_are_initialized_before_initial_publication(monkeypatch, restored, warmup, expected):
    cls = _methods(TRAINER, "OneStepOffRayTrainer", {"_fit_impl"}, OmegaConf=OmegaConf, pprint=lambda _: None)
    parent = _methods(
        PARENT,
        "SeparateRayPPOTrainer",
        {"_fit_update_weights"},
        marked_timer=lambda *args, **kwargs: nullcontext(),
    )
    tracker = ModuleType("verl.utils.tracking")
    tracker.Tracking = lambda **kwargs: SimpleNamespace(log=lambda **fields: None)
    monkeypatch.setitem(sys.modules, "verl.utils.tracking", tracker)
    trainer = cls()
    trainer._checkpoint_sync_active = True
    trainer.config = OmegaConf.create(
        {
            "trainer": {
                "project_name": "local",
                "experiment_name": "restore",
                "logger": [],
                "critic_warmup": warmup,
                "val_before_train": True,
                "val_only": True,
            }
        }
    )
    trainer.timing_raw = {}
    publications = []

    def restore():
        trainer.global_steps = restored

    def publish(legacy, *, weight_version, trainer_step):
        publications.append((legacy, weight_version, trainer_step))

    trainer._load_checkpoint = restore
    trainer._fit_update_weights = parent._fit_update_weights.__get__(trainer)
    trainer._validate = lambda: {"valid": True}
    trainer.checkpoint_manager = SimpleNamespace(update_weights=publish)
    asyncio.run(trainer._fit_impl())
    assert trainer._checkpoint_weight_version == expected
    assert publications == ([(restored, expected, restored)] if restored >= warmup else [])
