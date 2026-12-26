# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
# Copyright 2025 Meituan Ltd. and/or its affiliates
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
"""
This trainer supports model-agonistic model initialization with huggingface
"""

import asyncio
import copy
import hashlib
import json
import logging
import os
import shutil
import time
import uuid
from contextlib import nullcontext
from dataclasses import dataclass
from pprint import pprint
from typing import Any, Optional

import numpy as np
import ray
import torch
from omegaconf import DictConfig, OmegaConf, open_dict
from torch.utils.data import Dataset, Sampler
from tqdm import tqdm

from verl import DataProto
from verl.experimental.one_step_off_policy.resize_budget import (
    ResizeBudgetConfig,
    ResizeBudgetController,
    ResizeBudgetSnapshot,
)
from verl.experimental.one_step_off_policy.resize_controller import (
    ACTION_HOLD,
    ACTION_TO_CODE,
    ResizeController,
    ResizeControllerConfig,
)
from verl.experimental.one_step_off_policy.resize_metrics import build_resize_observation
from verl.experimental.one_step_off_policy.staging_backend import (
    HostStagingConfig,
    build_checkpoint_artifact_manifest,
    create_restore_session_manifest,
    finalize_restore_session_manifest,
    has_restore_session_manifest,
    read_restore_session_manifest,
    update_restore_session_manifest,
    write_host_staging_manifest,
    write_paged_state_manifest,
)
from verl.experimental.one_step_off_policy.trace_utils import (
    append_resize_trace,
    build_resize_trace_config,
    resize_trace_span,
)
from verl.experimental.separation.ray_trainer import SeparateRayPPOTrainer
from verl.experimental.separation.utils import dynamic_resize_shared_pool_enabled
from verl.single_controller.ray import RayClassWithInitArgs, RayWorkerGroup
from verl.single_controller.ray.base import split_resource_pool
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.ray_trainer import (
    ResourcePoolManager,
    compute_response_mask,
)
from verl.trainer.ppo.reward import extract_reward
from verl.trainer.ppo.utils import Role, WorkerType, need_critic, need_reference_policy, need_reward_model
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.debug import marked_timer
from verl.utils.import_utils import load_class_from_fqn
from verl.utils.tracking import ValidationGenerationsLogger
from verl.workers.rollout.llm_server import LLMServerManager

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


@dataclass(frozen=True)
class _AgentLoopReuseBinding:
    """Exact actor identities that must survive a hybrid resize with reuse enabled."""

    load_balancer: Any
    workers: tuple

    @classmethod
    def capture(cls, manager) -> "_AgentLoopReuseBinding":
        load_balancer = getattr(getattr(manager, "llm_client", None), "_load_balancer", None)
        if load_balancer is None:
            raise RuntimeError("[one-step-off][resize] worker reuse requires a live load balancer")
        workers = tuple(getattr(manager, "agent_loop_workers", None) or ())
        if not workers:
            raise RuntimeError("[one-step-off][resize] worker reuse requires a live agent-loop manager")
        return cls(load_balancer=load_balancer, workers=workers)

    def matches(self, manager) -> bool:
        load_balancer = getattr(getattr(manager, "llm_client", None), "_load_balancer", None)
        if load_balancer is not self.load_balancer:
            return False
        current = getattr(manager, "agent_loop_workers", None) or ()
        return len(current) == len(self.workers) and all(a is b for a, b in zip(current, self.workers, strict=True))


class OneStepOffRayTrainer(SeparateRayPPOTrainer):
    def __init__(
        self,
        config,
        tokenizer,
        role_worker_mapping: dict[Role, WorkerType],
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls: type[RayWorkerGroup] = RayWorkerGroup,
        processor=None,
        train_dataset: Optional[Dataset] = None,
        val_dataset: Optional[Dataset] = None,
        collate_fn=None,
        train_sampler: Optional[Sampler] = None,
        device_name=None,
    ):
        """
        Initialize distributed PPO trainer with Ray backend.
        Note that this trainer runs on the driver process on a single CPU/GPU node.

        Args:
            config: Configuration object containing training parameters.
            tokenizer: Tokenizer used for encoding and decoding text.
            role_worker_mapping (dict[Role, WorkerType]): Mapping from roles to worker classes.
            resource_pool_manager (ResourcePoolManager): Manager for Ray resource pools.
            ray_worker_group_cls (RayWorkerGroup, optional): Class for Ray worker groups. Defaults to RayWorkerGroup.
            processor: Optional data processor, used for multimodal data
            train_dataset (Optional[Dataset], optional): Training dataset. Defaults to None.
            val_dataset (Optional[Dataset], optional): Validation dataset. Defaults to None.
            collate_fn: Function to collate data samples into batches.
            train_sampler (Optional[Sampler], optional): Sampler for the training dataset. Defaults to None.
            device_name (str, optional): Device name for training (e.g., "cuda", "cpu"). Defaults to None.
        """

        # Store the tokenizer for text processing
        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config

        if os.environ.get("VERL_STARTUP_FUSED_FIRST_BATCH") == "1" and not all(
            OmegaConf.select(config, f"trainer.dynamic_resize.{key}", default=False)
            for key in ("enable", "shared_pool.enable", "hard_switch.enable")
        ):
            raise ValueError("startup-fused first batch requires dynamic resize, shared_pool and hard_switch enabled")
        self.hybrid_engine = config.actor_rollout_ref.hybrid_engine
        if self.hybrid_engine and not OmegaConf.select(config, "trainer.dynamic_resize.enable", default=False):
            raise ValueError("one-step-off hybrid workers require trainer.dynamic_resize.enable=true")
        self._checkpoint_sync_active = self._validate_checkpoint_sync_config(config)
        if not self.hybrid_engine:
            role_worker_mapping.pop(Role.Rollout, None)

        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_reference_policy = need_reference_policy(self.config)

        self.use_rm = need_reward_model(self.config)

        self.use_critic = need_critic(self.config)

        self.ray_worker_group_cls = ray_worker_group_cls
        self.device_name = device_name if device_name else self.config.trainer.device
        self.validation_generations_logger = ValidationGenerationsLogger(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
        )

        # if ref_in_actor is True, the reference policy will be actor without lora applied
        lora_rank = config.actor_rollout_ref.model.get("lora", {}).get("rank", 0)
        if lora_rank <= 0:
            lora_rank = config.actor_rollout_ref.model.get("lora_rank", 0)
        self.ref_in_actor = lora_rank > 0 or config.actor_rollout_ref.model.get("lora_adapter_path") is not None

        # define in-reward KL control
        # kl loss control currently not suppoorted
        if self.config.algorithm.use_kl_in_reward:
            self.kl_ctrl_in_reward = core_algos.get_kl_controller(self.config.algorithm.kl_ctrl)

        self.use_prefix_grouper = self.config.actor_rollout_ref.actor.get("use_prefix_grouper", False)

        self._create_dataloader(train_dataset, val_dataset, collate_fn, train_sampler)

        # ==================== SeparateRayPPOTrainer config ====================

        self.global_steps = 0
        self.epoch = 0
        self.max_steps_duration = 0
        self.progress_bar = None
        self.logger = None
        self.is_last_step = False
        self.prev_step_profile = False
        self.curr_step_profile = False
        self.next_step_profile = False
        self.last_val_metrics = {}
        self.metrics = {}
        self.timing_raw = {}
        # reward message
        self.future_reward = None
        self.reward_tensor = None
        self.reward_extra_infos_dict = {}
        self._dynamic_resize_cfg = self._get_dynamic_resize_cfg()
        self._dynamic_resize_enabled = bool(self._dynamic_resize_cfg.get("enable", False))
        self._dynamic_resize_mode = str(self._dynamic_resize_cfg.get("mode", "schedule"))
        self._resize_controller = self._build_resize_controller()
        self._resize_budget_config = ResizeBudgetConfig.from_dict(self._dynamic_resize_cfg.get("budget_protection", {}))
        self._resize_budget_controller = ResizeBudgetController(self._resize_budget_config)
        self._host_staging_config = HostStagingConfig.from_dict(
            self._dynamic_resize_cfg.get("handoff", {"enable": False})
        )
        hard_switch = self._cfg_to_plain_dict(self._dynamic_resize_cfg.get("hard_switch"))
        self._retain_batch_for_overlap = bool(
            hard_switch.get("retain_batch_for_overlap", False) and self._dynamic_resize_hard_switch_enabled()
        )
        if self._retain_batch_for_overlap:
            steps = [int(item["step"]) for item in self._normalize_dynamic_resize_schedule()]
            if len(steps) != len(set(steps)):
                raise ValueError("retained-batch scheduling requires at most one proposal per step")
        self._resize_trace_config = build_resize_trace_config(self.config)
        self._latest_resize_control_metrics: dict[str, float | str | int] = self._default_resize_control_metrics()
        self._latest_resize_budget_metrics: dict[str, float | str | int] = self._default_resize_budget_metrics()
        self._latest_resize_handoff_metrics: dict[str, float | str | int] = self._default_resize_handoff_metrics()
        self._latest_gpu_direct_resize_metrics: dict[str, float | str | int] = {}
        from verl.utils.unified_trace import current_trace

        self._trace = current_trace()
        self._trace_rollout_version = 0
        self._trace_actor_version = 0
        self._trace_batch_id = 0
        self._trace_active_batch = 0

    @staticmethod
    def _validate_checkpoint_sync_config(config) -> bool:
        """Reject unsupported opt-in paths before constructing models or workers."""
        prefix = "actor_rollout_ref.rollout.checkpoint_engine"
        reuse = bool(OmegaConf.select(config, f"{prefix}.reuse_group", default=False))
        record = bool(OmegaConf.select(config, f"{prefix}.record_weight_sync", default=False))
        if not (reuse or record):
            return False
        supported = (
            OmegaConf.select(config, f"{prefix}.backend") == "nccl"
            and bool(OmegaConf.select(config, "actor_rollout_ref.hybrid_engine", default=False))
            and OmegaConf.select(config, "actor_rollout_ref.rollout.name") == "vllm"
            and int(OmegaConf.select(config, "trainer.nnodes", default=1)) == 1
            and int(OmegaConf.select(config, "rollout.nnodes", default=1)) == 1
            and bool(OmegaConf.select(config, "trainer.dynamic_resize.enable", default=False))
            and bool(OmegaConf.select(config, "trainer.dynamic_resize.handoff.enable", default=False))
            and OmegaConf.select(config, "trainer.dynamic_resize.handoff.backend") == "gpu_direct"
            and not OmegaConf.select(config, f"{prefix}.custom_backend_module")
            and not OmegaConf.select(config, "actor_rollout_ref.rollout.checkpoint_manager_class")
        )
        if not supported:
            raise ValueError(
                "checkpoint group reuse/observation requires builtin single-node hybrid vLLM NCCL GPU-direct"
            )
        directory = OmegaConf.select(config, f"{prefix}.weight_sync_record_dir")
        if record and (not isinstance(directory, str) or not directory.strip()):
            raise ValueError("record_weight_sync requires weight_sync_record_dir")
        return True

    @staticmethod
    def _cfg_to_plain_dict(cfg) -> dict[str, Any]:
        if cfg is None:
            return {}
        if isinstance(cfg, dict):
            return dict(cfg)
        try:
            return OmegaConf.to_container(cfg, resolve=True) or {}
        except Exception:
            return dict(cfg) if hasattr(cfg, "items") else {}

    def _get_dynamic_resize_cfg(self) -> dict[str, Any]:
        return self._cfg_to_plain_dict(OmegaConf.select(self.config, "trainer.dynamic_resize"))

    def _build_resize_controller(self) -> ResizeController | None:
        if not self._dynamic_resize_enabled:
            return None
        if self._dynamic_resize_mode != "schedule_with_hysteresis":
            return None
        controller_cfg = ResizeControllerConfig.from_dict(self._dynamic_resize_cfg.get("hysteresis", {}))
        if not controller_cfg.enable:
            return None
        return ResizeController(controller_cfg)

    def _default_resize_control_metrics(self) -> dict[str, float | str | int]:
        return {
            "resize/enabled": 1.0 if self._dynamic_resize_enabled else 0.0,
            "resize/mode": self._dynamic_resize_mode,
            "resize/controller_enabled": 1.0 if self._resize_controller is not None else 0.0,
            "resize/rollout_train_ratio": 0.0,
            "resize/avg_rollout_time_s": 0.0,
            "resize/avg_train_time_s": 0.0,
            "resize/hysteresis_signal": ACTION_HOLD,
            "resize/hysteresis_signal_code": ACTION_TO_CODE[ACTION_HOLD],
            "resize/hysteresis_decision": ACTION_HOLD,
            "resize/hysteresis_decision_code": ACTION_TO_CODE[ACTION_HOLD],
            "resize/required_action": ACTION_HOLD,
            "resize/required_action_code": ACTION_TO_CODE[ACTION_HOLD],
            "resize/window_fill": 0,
            "resize/dwell_remaining": 0,
            "resize/cooldown_remaining": 0,
            "resize/gate_pass": -1.0,
            "resize/schedule_triggered": 0.0,
            "resize/schedule_applied": 0.0,
            "resize/pending_resource_switch": 0.0,
            "resize/unsupported_reason": "",
            "resize/hard_switch_enabled": 1.0 if self._dynamic_resize_hard_switch_enabled() else 0.0,
            "resize/active_actor_size": 0.0,
            "resize/active_rollout_size": 0.0,
            "resize/target_actor_size": 0.0,
            "resize/target_rollout_size": 0.0,
        }

    def _default_resize_budget_metrics(self) -> dict[str, float | str | int]:
        return {
            "resize/budget_enabled": 1.0 if self._resize_budget_config.enable else 0.0,
            "resize/budget_ratio": self._resize_budget_config.memory_budget_ratio,
            "resize/budget_blocked": 0.0,
            "resize/budget_reason": "",
            "resize/budget_effective_backend": self._host_staging_config.effective_backend(),
            "resize/budget_estimated_stage_bytes": 0.0,
            "resize/budget_estimated_host_peak_bytes": 0.0,
            "resize/budget_estimated_gpu_peak_bytes": 0.0,
        }

    def _default_resize_handoff_metrics(self) -> dict[str, float | str | int]:
        return {
            "resize/handoff_enabled": 1.0 if self._host_staging_config.enable else 0.0,
            "resize/handoff_backend": self._host_staging_config.effective_backend(),
            "resize/handoff_stage_optimizer": 1.0 if self._host_staging_config.stage_optimizer else 0.0,
            "resize/handoff_optimizer_restore_policy": self._host_staging_config.optimizer_restore_policy,
            "resize/handoff_preclear_rollout_kv_cache": 1.0
            if self._host_staging_config.preclear_rollout_kv_cache
            else 0.0,
            "resize/handoff_manifest_written": 0.0,
            "resize/handoff_restore_session_status": "",
            "resize/handoff_stage_dir": "",
            "resize/handoff_session_id": "",
            "resize/handoff_error": "",
            "resize/handoff_model_artifact_count": 0.0,
            "resize/handoff_optimizer_artifact_count": 0.0,
            "resize/handoff_staged_model_bytes": 0.0,
            "resize/handoff_staged_optimizer_bytes": 0.0,
            "resize/handoff_optimizer_restore_status": "",
            "resize/handoff_optimizer_restore_skipped_ranks": 0.0,
            "resize/handoff_optimizer_restore_rank_count": 0.0,
            "resize/handoff_optimizer_restore_reason": "",
            "resize/handoff_optimizer_stage_status": "",
            "resize/handoff_optimizer_stage_rank_count": 0.0,
            "resize/handoff_optimizer_stage_page_count": 0.0,
            "resize/handoff_optimizer_stage_bytes": 0.0,
            "resize/gpu_direct_status": "disabled",
            "resize/gpu_direct_verified": 0.0,
            "resize/gpu_direct_tensor_count": 0.0,
            "resize/gpu_direct_optimizer_tensor_count": 0.0,
            "resize/gpu_direct_net_recv_bytes": 0.0,
            "resize/gpu_direct_self_copy_bytes": 0.0,
            "resize/gpu_direct_transfer_seconds": 0.0,
            "resize/gpu_direct_peak_alloc_bytes": 0.0,
            "resize/rollout_replicas_kept": 0.0,
            "resize/rollout_replicas_retired": 0.0,
            "resize/rollout_replicas_slept": 0.0,
            "resize/rollout_replicas_woken": 0.0,
            "resize/rollout_replicas_launched": 0.0,
            "resize/rollout_rebuild_seconds": 0.0,
            "resize/hard_switch_seconds": 0.0,
        }

    def _build_resize_control_metrics(self, snapshot: dict[str, float | str | int]) -> dict[str, float | str | int]:
        metrics = self._default_resize_control_metrics()
        for key, value in snapshot.items():
            metrics[f"resize/{key}"] = value
        metrics["resize/enabled"] = 1.0 if self._dynamic_resize_enabled else 0.0
        metrics["resize/mode"] = self._dynamic_resize_mode
        metrics["resize/controller_enabled"] = 1.0 if self._resize_controller is not None else 0.0
        return metrics

    def _dynamic_resize_hard_switch_enabled(self) -> bool:
        hard_switch_cfg = self._cfg_to_plain_dict(self._dynamic_resize_cfg.get("hard_switch"))
        return bool(
            self._dynamic_resize_enabled
            and self._dynamic_resize_cfg.get("shared_pool", False)
            and hard_switch_cfg.get("enable", False)
        )

    def _dynamic_resize_item_for_current_step(self) -> dict[str, Any] | None:
        if not self._dynamic_resize_enabled:
            return None
        for item in self._normalize_dynamic_resize_schedule():
            if int(item.get("step", -1)) == self.global_steps:
                return item
        return None

    def _should_defer_next_rollout_for_resize(self) -> bool:
        return self._dynamic_resize_hard_switch_enabled() and self._dynamic_resize_item_for_current_step() is not None

    def _record_resize_control_observation(self, *, batch: DataProto) -> dict[str, float | str | int]:
        if not self._dynamic_resize_enabled:
            self._latest_resize_control_metrics = self._default_resize_control_metrics()
            return dict(self._latest_resize_control_metrics)

        observation = build_resize_observation(timing_raw=self.timing_raw, batch=batch)
        if self._resize_controller is not None:
            snapshot = self._resize_controller.observe(step=self.global_steps, observation=observation)
            metrics = self._build_resize_control_metrics(snapshot)
        else:
            rollout_time_s = observation["rollout_time_s"]
            train_time_s = observation["train_time_s"]
            metrics = self._default_resize_control_metrics()
            metrics.update(
                {
                    "resize/rollout_train_ratio": rollout_time_s / max(train_time_s, 1e-6),
                    "resize/avg_rollout_time_s": rollout_time_s,
                    "resize/avg_train_time_s": train_time_s,
                    "resize/gate_pass": 1.0,
                }
            )
        self._latest_resize_control_metrics = metrics
        append_resize_trace(
            self._resize_trace_config,
            {
                "event": "resize_observation",
                "step": self.global_steps,
                "observation": observation,
                "metrics": metrics,
            },
        )
        return dict(metrics)

    def _normalize_dynamic_resize_schedule(self) -> list[dict[str, Any]]:
        schedule = self._dynamic_resize_cfg.get("schedule", []) or []
        if isinstance(schedule, dict):
            schedule = list(schedule.values())
        if not isinstance(schedule, list):
            raise TypeError(f"trainer.dynamic_resize.schedule must be a list or dict, got {type(schedule).__name__}")
        normalized = []
        for item in schedule:
            if not isinstance(item, dict):
                raise TypeError(
                    f"Each trainer.dynamic_resize.schedule item must be a dict, got {type(item).__name__}: {item!r}"
                )
            normalized.append(item)
        return normalized

    @staticmethod
    def _pool_target_size(spec: Any) -> int | None:
        if spec is None:
            return None
        if isinstance(spec, int):
            return spec
        if not isinstance(spec, dict):
            return None
        if "world_size" in spec:
            return int(spec["world_size"])
        if "n_gpus" in spec:
            return int(spec["n_gpus"])
        if "size" not in spec:
            return None
        size = spec["size"]
        if isinstance(size, int):
            return size
        if isinstance(size, list | tuple):
            index = int(spec.get("index", 0))
            if index < 0 or index >= len(size):
                raise ValueError(f"dynamic resize pool index {index} out of range for size={size}")
            return int(size[index])
        return None

    def _active_actor_size(self) -> int:
        actor_wg = getattr(self, "actor_wg", None) or getattr(self, "actor_rollout_wg", None)
        if actor_wg is None:
            topology = getattr(self, "_active_dynamic_resize_topology", None) or {}
            if "actor_size" in topology:
                return int(topology["actor_size"])
            return 0
        world_size = getattr(actor_wg, "world_size", None)
        if world_size is not None:
            return int(world_size)
        return len(getattr(actor_wg, "workers", []) or [])

    def _active_rollout_size(self) -> int:
        manager = getattr(self, "llm_server_manager", None)
        if manager is None:
            topology = getattr(self, "_active_dynamic_resize_topology", None) or {}
            if "rollout_size" in topology:
                return int(topology["rollout_size"])
            return 0
        replicas = getattr(manager, "rollout_replicas", []) or []
        worker_count = sum(len(getattr(replica, "workers", []) or []) for replica in replicas)
        if worker_count > 0:
            return worker_count
        return len(getattr(manager, "server_handles", []) or [])

    def _dynamic_resize_active_topology_metrics(self) -> dict[str, float]:
        active_actor = float(self._active_actor_size())
        active_rollout = float(self._active_rollout_size())
        return {
            "resize/active_actor_size": active_actor,
            "resize/active_rollout_size": active_rollout,
            "resize/target_actor_size": active_actor,
            "resize/target_rollout_size": active_rollout,
        }

    def _dynamic_resize_budget_enabled(self) -> bool:
        return bool(getattr(getattr(self, "_resize_budget_config", None), "enable", False))

    def _estimate_dynamic_resize_model_bytes(self, item: dict[str, Any]) -> int:
        for key in ("estimated_stage_bytes", "estimated_model_bytes"):
            value = item.get(key)
            if value is not None:
                try:
                    return max(int(value), 0)
                except (TypeError, ValueError):
                    pass

        model_path = OmegaConf.select(self.config, "actor_rollout_ref.model.path")
        if not model_path or not os.path.exists(str(model_path)):
            return 0
        if os.path.isfile(str(model_path)):
            return os.path.getsize(str(model_path))

        total = 0
        for root, _, files in os.walk(str(model_path)):
            for file_name in files:
                if file_name.endswith((".safetensors", ".bin", ".pt", ".pth")):
                    try:
                        total += os.path.getsize(os.path.join(root, file_name))
                    except OSError:
                        pass
        return int(total)

    def _get_dynamic_resize_resource_snapshot(
        self, worker_group, staging_path: str | None = None
    ) -> ResizeBudgetSnapshot:
        if worker_group is None:
            return ResizeBudgetSnapshot()
        try:
            snapshot = worker_group.execute_rank_zero_sync("get_resize_resource_snapshot", staging_path)
        except Exception as exc:
            logger.warning("[one-step-off][resize][budget] failed to collect resource snapshot: %s", exc)
            return ResizeBudgetSnapshot()
        return ResizeBudgetSnapshot.from_dict(snapshot)

    def _gate_dynamic_resize_budget(self, item: dict[str, Any]) -> tuple[bool, dict[str, float | str | int]]:
        metrics = self._default_resize_budget_metrics()
        if not self._dynamic_resize_budget_enabled():
            return True, metrics

        model_bytes = self._estimate_dynamic_resize_model_bytes(item)
        stage_bytes = model_bytes
        stage_optimizer = bool(getattr(self._host_staging_config, "stage_optimizer", False))
        estimated_host_peak_bytes = int(
            item.get("estimated_host_peak_bytes") or model_bytes * (3.0 if stage_optimizer else 1.25)
        )
        estimated_gpu_peak_bytes = int(item.get("estimated_gpu_peak_bytes") or model_bytes)
        metrics.update(
            {
                "resize/budget_estimated_stage_bytes": float(stage_bytes),
                "resize/budget_estimated_host_peak_bytes": float(estimated_host_peak_bytes),
                "resize/budget_estimated_gpu_peak_bytes": float(estimated_gpu_peak_bytes),
            }
        )

        actor_wg = getattr(self, "actor_wg", None) or getattr(self, "actor_rollout_wg", None)
        snapshot = self._get_dynamic_resize_resource_snapshot(actor_wg, self._dynamic_resize_checkpoint_step_folder())
        export_decision = self._resize_budget_controller.evaluate_export(
            requested_backend=self._host_staging_config.effective_backend(),
            snapshot=snapshot,
            estimated_host_peak_bytes=estimated_host_peak_bytes,
            estimated_stage_bytes=stage_bytes,
        )
        metrics.update(
            {
                "resize/budget_blocked": 1.0 if export_decision.blocked else 0.0,
                "resize/budget_reason": export_decision.reason,
                "resize/budget_effective_backend": export_decision.effective_backend,
            }
        )
        if not export_decision.allow_resize:
            return False, metrics

        restore_decision = self._resize_budget_controller.evaluate_restore(
            snapshot=snapshot,
            estimated_gpu_peak_bytes=estimated_gpu_peak_bytes,
        )
        metrics.update(
            {
                "resize/budget_blocked": 1.0 if restore_decision.blocked else 0.0,
                "resize/budget_reason": restore_decision.reason,
            }
        )
        return restore_decision.allow_resize, metrics

    def _gate_dynamic_resize_schedule_item(
        self, item: dict[str, Any]
    ) -> tuple[bool, str, dict[str, float | str | int]]:
        active_actor = self._active_actor_size()
        active_rollout = self._active_rollout_size()
        actor_target, rollout_target = self._dynamic_resize_target_sizes(
            item, active_actor=active_actor, active_rollout=active_rollout
        )

        if self._resize_controller is not None:
            required_action = self._resize_controller.infer_required_action(
                active_actor=active_actor,
                active_rollout=active_rollout,
                actor_target=actor_target,
                rollout_target=rollout_target,
            )
            gate_pass, snapshot = self._resize_controller.gate(step=self.global_steps, required_action=required_action)
            metrics = self._build_resize_control_metrics(snapshot)
        else:
            required_action = ACTION_HOLD
            actor_delta = actor_target - active_actor
            rollout_delta = rollout_target - active_rollout
            if rollout_delta > 0 and actor_delta < 0:
                required_action = "expand_rollout"
            elif actor_delta > 0 and rollout_delta < 0:
                required_action = "expand_train"
            gate_pass = True
            metrics = dict(self._latest_resize_control_metrics)
            metrics.update(
                {
                    "resize/required_action": required_action,
                    "resize/required_action_code": ACTION_TO_CODE.get(required_action, 0.0),
                    "resize/gate_pass": 1.0,
                }
            )

        metrics.update(
            {
                "resize/schedule_triggered": 1.0,
                "resize/active_actor_size": float(active_actor),
                "resize/active_rollout_size": float(active_rollout),
                "resize/target_actor_size": float(actor_target),
                "resize/target_rollout_size": float(rollout_target),
            }
        )
        if gate_pass and required_action != ACTION_HOLD:
            budget_pass, budget_metrics = self._gate_dynamic_resize_budget(item)
            metrics.update(budget_metrics)
            if not budget_pass:
                gate_pass = False
                metrics["resize/gate_pass"] = 0.0
        return gate_pass, required_action, metrics

    def _dynamic_resize_target_sizes(
        self, item: dict[str, Any], *, active_actor: int | None = None, active_rollout: int | None = None
    ) -> tuple[int, int]:
        actor_target = self._pool_target_size(item.get("actor_pool"))
        rollout_target = self._pool_target_size(item.get("rollout_pool"))
        if active_actor is None:
            active_actor = self._active_actor_size()
        if active_rollout is None:
            active_rollout = self._active_rollout_size()
        actor_target = active_actor if actor_target is None else actor_target
        rollout_target = active_rollout if rollout_target is None else rollout_target

        topology = getattr(self.resource_pool_manager, "dynamic_resize_topology", None)
        if topology is not None and actor_target + rollout_target != topology.total_size:
            raise ValueError(
                "dynamic resize target actor_pool + rollout_pool must equal shared pool size "
                f"{topology.total_size}, got actor={actor_target}, rollout={rollout_target}"
            )
        return int(actor_target), int(rollout_target)

    def _dynamic_resize_checkpoint_step_folder(self) -> str:
        checkpoint_folder = self.config.trainer.default_local_dir
        if not os.path.isabs(checkpoint_folder):
            checkpoint_folder = os.path.join(os.getcwd(), checkpoint_folder)
        return os.path.join(checkpoint_folder, f"global_step_{self.global_steps}")

    def _dynamic_resize_transient_checkpoint_folder(self) -> str:
        """Scratch folder for a resize checkpoint that must not seed a resume.

        It is deliberately outside the ``global_step_<N>`` namespace: the
        normal resume path only follows ``latest_checkpointed_iteration.txt``,
        and keeping this folder separate also prevents retention or a later
        normal save from treating it as a training checkpoint.
        """
        checkpoint_folder = self.config.trainer.default_local_dir
        if not os.path.isabs(checkpoint_folder):
            checkpoint_folder = os.path.join(os.getcwd(), checkpoint_folder)
        return os.path.join(
            checkpoint_folder,
            ".dynamic_resize_transient",
            f"global_step_{self.global_steps}_{uuid.uuid4().hex}",
        )

    def _save_dynamic_resize_transient_checkpoint(self, checkpoint_step_folder: str) -> None:
        """Save only worker state needed to rebuild the actor runtime.

        Unlike ``_save_checkpoint`` this does not write dataloader state, a
        remote/HDFS copy, or ``latest_checkpointed_iteration.txt``, and the
        workers do not register the folder for retention. The checkpoint is
        therefore usable by the current hard switch but is never selected by
        the next process start.
        """
        strategy = str(OmegaConf.select(self.config, "actor_rollout_ref.actor.strategy", default=""))
        if strategy not in {"fsdp", "fsdp2"}:
            raise RuntimeError(
                "transient resize checkpoint saving currently requires actor_rollout_ref.actor.strategy "
                f"in {{fsdp, fsdp2}}, got {strategy!r}"
            )
        actor_path = os.path.join(checkpoint_step_folder, "actor")
        self.actor_rollout_wg.save_checkpoint(
            actor_path,
            None,
            self.global_steps,
            max_ckpt_to_keep=None,
            save_full_model_for_dynamic_resize=True,
            transient=True,
        )
        if self.use_critic:
            critic_path = os.path.join(checkpoint_step_folder, str(Role.Critic))
            self.critic_wg.save_checkpoint(
                critic_path,
                None,
                self.global_steps,
                max_ckpt_to_keep=None,
                save_full_model_for_dynamic_resize=True,
                transient=True,
            )

    @staticmethod
    def _remove_dynamic_resize_transient_checkpoint(checkpoint_step_folder: str) -> None:
        try:
            shutil.rmtree(checkpoint_step_folder)
        except FileNotFoundError:
            pass
        except Exception as exc:
            logger.warning(
                "[one-step-off][resize] failed to remove transient checkpoint %s: %s",
                checkpoint_step_folder,
                exc,
            )

    @staticmethod
    def _dynamic_resize_handoff_stage_dir(global_step_folder: str) -> str:
        return os.path.join(global_step_folder, "dynamic_resize_handoff")

    @staticmethod
    def _checkpoint_artifact_file_names(checkpoint_dir: str, prefixes: tuple[str, ...]) -> list[str]:
        if not os.path.isdir(checkpoint_dir):
            return []
        names = []
        for file_name in os.listdir(checkpoint_dir):
            if any(file_name.startswith(prefix) for prefix in prefixes):
                names.append(file_name)
        return sorted(names)

    @staticmethod
    def _dynamic_resize_optimizer_restore_summary(actor_checkpoint_dir: str) -> dict[str, float | str | int]:
        if not os.path.isdir(actor_checkpoint_dir):
            return {}
        statuses = []
        for file_name in sorted(os.listdir(actor_checkpoint_dir)):
            if not file_name.startswith("dynamic_resize_optimizer_restore_status_rank_") or not file_name.endswith(
                ".json"
            ):
                continue
            path = os.path.join(actor_checkpoint_dir, file_name)
            try:
                with open(path, encoding="utf-8") as f:
                    statuses.append(json.load(f))
            except Exception as exc:
                logger.warning(
                    "[one-step-off][resize][handoff] failed to read optimizer restore status %s: %s", path, exc
                )
        if not statuses:
            return {}

        skipped_count = sum(1 for item in statuses if item.get("status") == "skipped")
        if skipped_count:
            status = "skipped"
        elif all(item.get("status") == "loaded" for item in statuses):
            status = "loaded"
        else:
            status = "unknown"
        reason = next((str(item.get("reason", "")) for item in statuses if item.get("reason")), "")
        return {
            "optimizer_restore_status": status,
            "optimizer_restore_reason": reason,
            "optimizer_restore_rank_count": len(statuses),
            "optimizer_restore_skipped_rank_count": skipped_count,
        }

    @staticmethod
    def _dynamic_resize_optimizer_restore_metrics(
        summary: dict[str, float | str | int],
    ) -> dict[str, float | str | int]:
        if not summary:
            return {}
        return {
            "resize/handoff_optimizer_restore_status": str(summary.get("optimizer_restore_status", "")),
            "resize/handoff_optimizer_restore_reason": str(summary.get("optimizer_restore_reason", "")),
            "resize/handoff_optimizer_restore_rank_count": float(summary.get("optimizer_restore_rank_count", 0) or 0),
            "resize/handoff_optimizer_restore_skipped_ranks": float(
                summary.get("optimizer_restore_skipped_rank_count", 0) or 0
            ),
        }

    def _stage_dynamic_resize_optimizer_handoff(self, global_step_folder: str) -> dict[str, float | str | int]:
        metrics = self._default_resize_handoff_metrics()
        if not self._host_staging_config.enable or not self._host_staging_config.stage_optimizer:
            return metrics

        stage_dir = self._dynamic_resize_handoff_stage_dir(global_step_folder)
        actor_wg = getattr(self, "actor_wg", None) or getattr(self, "actor_rollout_wg", None)
        if actor_wg is None:
            metrics.update(
                {
                    "resize/handoff_optimizer_stage_status": "unavailable",
                    "resize/handoff_error": "actor_worker_group_unavailable",
                }
            )
            return metrics

        try:
            stage_fn = getattr(actor_wg, "stage_optimizer_for_dynamic_resize", None)
            if callable(stage_fn):
                rank_results = stage_fn(stage_dir, self._host_staging_config.to_manifest_dict())
            else:
                rank_results = actor_wg.execute_all_sync(
                    "stage_optimizer_for_dynamic_resize",
                    stage_dir,
                    self._host_staging_config.to_manifest_dict(),
                )
        except Exception as exc:
            logger.warning("[one-step-off][resize][handoff] failed to stage optimizer state: %s", exc)
            metrics.update(
                {
                    "resize/handoff_optimizer_stage_status": "failed",
                    "resize/handoff_stage_dir": stage_dir,
                    "resize/handoff_error": str(exc),
                }
            )
            return metrics

        staged_results = [item for item in rank_results if isinstance(item, dict) and item.get("status") == "staged"]
        page_count = sum(int(item.get("page_count", 0) or 0) for item in staged_results)
        total_bytes = sum(int(item.get("total_bytes", 0) or 0) for item in staged_results)
        if staged_results and len(staged_results) == len(rank_results):
            stage_status = "staged"
        elif staged_results:
            stage_status = "partial"
        else:
            stage_status = "skipped"

        if staged_results:
            update_restore_session_manifest(
                stage_dir,
                status="optimizer_staged",
                optimizer_page_count=page_count,
                staged_optimizer_bytes=total_bytes,
                last_error="",
            )

        metrics.update(
            {
                "resize/handoff_optimizer_stage_status": stage_status,
                "resize/handoff_optimizer_stage_rank_count": float(len(staged_results)),
                "resize/handoff_optimizer_stage_page_count": float(page_count),
                "resize/handoff_optimizer_stage_bytes": float(total_bytes),
                "resize/handoff_stage_dir": stage_dir,
                "resize/handoff_error": "",
            }
        )
        return metrics

    def _prepare_dynamic_resize_handoff_session(self, global_step_folder: str) -> dict[str, float | str | int]:
        metrics = self._default_resize_handoff_metrics()
        if not self._host_staging_config.enable:
            return metrics

        stage_dir = self._dynamic_resize_handoff_stage_dir(global_step_folder)
        actor_checkpoint_dir = os.path.join(global_step_folder, "actor")
        session_id = f"dynamic_resize_step_{self.global_steps}_{uuid.uuid4().hex}"
        try:
            write_host_staging_manifest(stage_dir, self._host_staging_config)
            model_manifest = build_checkpoint_artifact_manifest(
                actor_checkpoint_dir,
                prefix="checkpoint_model",
                file_names=self._checkpoint_artifact_file_names(
                    actor_checkpoint_dir, ("dynamic_resize_full_model.pt", "model_world_size_")
                ),
            )
            optimizer_manifest = build_checkpoint_artifact_manifest(
                actor_checkpoint_dir,
                prefix="checkpoint_optimizer",
                file_names=self._checkpoint_artifact_file_names(actor_checkpoint_dir, ("optim_world_size_",)),
            )
            write_paged_state_manifest(stage_dir, "checkpoint_model", model_manifest)
            write_paged_state_manifest(stage_dir, "checkpoint_optimizer", optimizer_manifest)
            manifest = create_restore_session_manifest(
                stage_dir,
                backend=self._host_staging_config.effective_backend(),
                service_name=self._host_staging_config.service_name,
                session_id=session_id,
                optimizer_restore_policy=self._host_staging_config.optimizer_restore_policy,
                model_manifest=model_manifest,
                optimizer_manifest=optimizer_manifest,
            )
        except Exception as exc:
            logger.warning("[one-step-off][resize][handoff] failed to write handoff manifest: %s", exc)
            metrics.update(
                {
                    "resize/handoff_manifest_written": 0.0,
                    "resize/handoff_stage_dir": stage_dir,
                    "resize/handoff_session_id": session_id,
                    "resize/handoff_error": str(exc),
                }
            )
            return metrics

        metrics.update(
            {
                "resize/handoff_manifest_written": 1.0,
                "resize/handoff_restore_session_status": manifest.get("status", ""),
                "resize/handoff_stage_dir": stage_dir,
                "resize/handoff_session_id": manifest.get("session_id", session_id),
                "resize/handoff_error": "",
                "resize/handoff_model_artifact_count": float(manifest.get("model_page_count", 0) or 0),
                "resize/handoff_optimizer_artifact_count": float(manifest.get("optimizer_page_count", 0) or 0),
                "resize/handoff_staged_model_bytes": float(manifest.get("staged_model_bytes", 0) or 0),
                "resize/handoff_staged_optimizer_bytes": float(manifest.get("staged_optimizer_bytes", 0) or 0),
            }
        )
        return metrics

    def _complete_dynamic_resize_handoff_session(self, global_step_folder: str) -> dict[str, float | str | int]:
        metrics = self._default_resize_handoff_metrics()
        if not self._host_staging_config.enable:
            return metrics

        stage_dir = self._dynamic_resize_handoff_stage_dir(global_step_folder)
        if not has_restore_session_manifest(stage_dir):
            metrics.update(
                {
                    "resize/handoff_stage_dir": stage_dir,
                    "resize/handoff_error": "restore_session_manifest_missing",
                }
            )
            return metrics

        optimizer_restore_summary = self._dynamic_resize_optimizer_restore_summary(
            os.path.join(global_step_folder, "actor")
        )
        if optimizer_restore_summary:
            update_restore_session_manifest(stage_dir, **optimizer_restore_summary)

        try:
            manifest = finalize_restore_session_manifest(stage_dir)
        except Exception as exc:
            logger.warning("[one-step-off][resize][handoff] failed to finalize handoff manifest: %s", exc)
            try:
                manifest = read_restore_session_manifest(stage_dir)
            except Exception:
                manifest = {}
            metrics.update(
                {
                    "resize/handoff_manifest_written": 1.0,
                    "resize/handoff_restore_session_status": manifest.get("status", ""),
                    "resize/handoff_stage_dir": stage_dir,
                    "resize/handoff_session_id": manifest.get("session_id", ""),
                    "resize/handoff_error": str(exc),
                    "resize/handoff_model_artifact_count": float(manifest.get("model_page_count", 0) or 0),
                    "resize/handoff_optimizer_artifact_count": float(manifest.get("optimizer_page_count", 0) or 0),
                    "resize/handoff_staged_model_bytes": float(manifest.get("staged_model_bytes", 0) or 0),
                    "resize/handoff_staged_optimizer_bytes": float(manifest.get("staged_optimizer_bytes", 0) or 0),
                    **self._dynamic_resize_optimizer_restore_metrics(optimizer_restore_summary),
                }
            )
            return metrics

        metrics.update(
            {
                "resize/handoff_manifest_written": 1.0,
                "resize/handoff_restore_session_status": manifest.get("status", ""),
                "resize/handoff_stage_dir": stage_dir,
                "resize/handoff_session_id": manifest.get("session_id", ""),
                "resize/handoff_error": "",
                "resize/handoff_model_artifact_count": float(manifest.get("model_page_count", 0) or 0),
                "resize/handoff_optimizer_artifact_count": float(manifest.get("optimizer_page_count", 0) or 0),
                "resize/handoff_staged_model_bytes": float(manifest.get("staged_model_bytes", 0) or 0),
                "resize/handoff_staged_optimizer_bytes": float(manifest.get("staged_optimizer_bytes", 0) or 0),
                **self._dynamic_resize_optimizer_restore_metrics(optimizer_restore_summary),
            }
        )
        return metrics

    def _load_dynamic_resize_checkpoint(self, global_step_folder: str) -> None:
        actor_path = os.path.join(global_step_folder, "actor")
        critic_path = os.path.join(global_step_folder, str(Role.Critic))
        self.actor_rollout_wg.load_checkpoint(actor_path, del_local_after_load=False)
        if self.use_critic:
            self.critic_wg.load_checkpoint(critic_path, del_local_after_load=False)

    def _gpu_direct_actor_model_resize_enabled(self) -> bool:
        return bool(
            self.hybrid_engine
            and self._host_staging_config.enable
            and self._host_staging_config.effective_backend() == "gpu_direct"
        )

    def _active_actor_ranks(self) -> list[int]:
        active_topology = getattr(self, "_active_dynamic_resize_topology", None) or {}
        actor_source = int(active_topology.get("actor_size", 0) or 0)
        if actor_source <= 0:
            raise RuntimeError("active actor topology is unavailable for GPU-direct resize")
        return list(range(actor_source))

    def _resize_actor_runtime_gpu_direct(self, actor_ranks: list[int]) -> dict[str, float | str | int]:
        """Move the live actor runtime to ``actor_ranks`` shard-to-shard; no checkpoint is written or read."""
        old_ranks = self._active_actor_ranks()
        results = self._physical_actor_rollout_wg.resize_actor_runtime(
            old_ranks, actor_ranks, low_memory=self._host_staging_config.gpu_direct_low_memory
        )
        members = [result for result in results if result.get("status") == "member"]
        if len(members) != len(actor_ranks):
            raise RuntimeError(f"GPU-direct resize produced {len(members)} actor ranks, expected {len(actor_ranks)}")
        tensor_counts = {int(result.get("tensor_count", 0)) for result in members}
        if len(tensor_counts) != 1:
            raise RuntimeError(f"GPU-direct resize returned inconsistent tensor counts: {tensor_counts}")
        net_recv = sum(int(result.get("net_recv_bytes", 0)) for result in members)
        self_copy = sum(int(result.get("self_copy_bytes", 0)) for result in members)
        seconds = max(float(result.get("transfer_seconds", 0.0)) for result in members)
        verified = min(int(result.get("verified", 0)) for result in members)
        verified_scalars = min(int(result.get("verified_scalar_count", 0)) for result in members)
        logger.info(
            "[one-step-off][resize] actor runtime moved %s -> %s ranks on GPU: tensors=%s optimizer_tensors=%s "
            "net_recv_bytes=%s self_copy_bytes=%s seconds=%.2f verified=%s verified_scalars=%s",
            old_ranks,
            actor_ranks,
            next(iter(tensor_counts)),
            max(int(result.get("optimizer_tensor_count", 0)) for result in members),
            net_recv,
            self_copy,
            seconds,
            verified,
            verified_scalars,
        )
        for result in results:
            logger.debug("[one-step-off][resize] actor rank %s: %s", result.get("rank"), result)
        trace = getattr(self, "_trace", None)
        if trace is not None:
            trace.mark(
                "resize_state_check",
                step=self.global_steps,
                role="actor",
                old_ranks=old_ranks,
                new_ranks=actor_ranks,
                verified=verified,
                verified_scalar_count=verified_scalars,
                tensor_count=next(iter(tensor_counts)),
                optimizer_tensor_count=max(int(result.get("optimizer_tensor_count", 0)) for result in members),
            )
        return {
            "resize/gpu_direct_status": "moved",
            "resize/gpu_direct_verified": float(verified),
            "resize/gpu_direct_verified_scalar_count": float(verified_scalars),
            "resize/gpu_direct_tensor_count": float(next(iter(tensor_counts))),
            "resize/gpu_direct_optimizer_tensor_count": float(
                max(int(result.get("optimizer_tensor_count", 0)) for result in members)
            ),
            "resize/gpu_direct_net_recv_bytes": float(net_recv),
            "resize/gpu_direct_self_copy_bytes": float(self_copy),
            "resize/gpu_direct_transfer_seconds": seconds,
            "resize/gpu_direct_peak_alloc_bytes": float(max(int(r.get("peak_alloc_bytes", 0)) for r in members)),
        }

    def _resize_critic_runtime_gpu_direct(self, critic_ranks: list[int]) -> dict[str, float | str | int]:
        """Move the critic runtime shard-to-shard onto ``critic_ranks`` (same topology as the actor)."""
        old_ranks = self._active_actor_ranks()
        results = self._physical_critic_wg.resize_runtime(
            old_ranks, critic_ranks, low_memory=self._host_staging_config.gpu_direct_low_memory
        )
        members = [result for result in results if result.get("status") == "member"]
        if len(members) != len(critic_ranks):
            raise RuntimeError(f"GPU-direct critic resize produced {len(members)} ranks, expected {len(critic_ranks)}")
        tensor_counts = {int(result.get("tensor_count", 0)) for result in members}
        if len(tensor_counts) != 1:
            raise RuntimeError(f"GPU-direct critic resize returned inconsistent tensor counts: {tensor_counts}")
        seconds = max(float(result.get("transfer_seconds", 0.0)) for result in members)
        verified = min(int(result.get("verified", 0)) for result in members)
        verified_scalars = min(int(result.get("verified_scalar_count", 0)) for result in members)
        logger.info(
            "[one-step-off][resize] critic runtime moved %s -> %s ranks on GPU: tensors=%s net_recv_bytes=%s "
            "seconds=%.2f verified=%s verified_scalars=%s",
            old_ranks,
            critic_ranks,
            max(int(result.get("tensor_count", 0)) for result in members),
            sum(int(result.get("net_recv_bytes", 0)) for result in members),
            seconds,
            verified,
            verified_scalars,
        )
        for result in results:
            logger.debug("[one-step-off][resize] critic rank %s: %s", result.get("rank"), result)
        trace = getattr(self, "_trace", None)
        if trace is not None:
            trace.mark(
                "resize_state_check",
                step=self.global_steps,
                role="critic",
                old_ranks=old_ranks,
                new_ranks=critic_ranks,
                verified=verified,
                verified_scalar_count=verified_scalars,
                tensor_count=next(iter(tensor_counts)),
                optimizer_tensor_count=max(int(result.get("optimizer_tensor_count", 0)) for result in members),
            )
        return {
            "resize/gpu_direct_critic_net_recv_bytes": float(sum(int(r.get("net_recv_bytes", 0)) for r in members)),
            "resize/gpu_direct_critic_transfer_seconds": seconds,
            "resize/gpu_direct_critic_verified": float(verified),
            "resize/gpu_direct_critic_verified_scalar_count": float(verified_scalars),
        }

    def _split_dynamic_resize_resource_pools(self, *, actor_size: int, rollout_size: int) -> None:
        topology = getattr(self.resource_pool_manager, "dynamic_resize_topology", None)
        if topology is None:
            raise ValueError("dynamic resize hard switch requires shared pool topology")
        if actor_size + rollout_size != topology.total_size:
            raise ValueError(
                f"dynamic resize split must sum to {topology.total_size}, "
                f"got actor={actor_size}, rollout={rollout_size}"
            )

        shared_pool = self.resource_pool_manager.resource_pool_dict[topology.shared_pool_name]
        actor_pool, rollout_pool = split_resource_pool(shared_pool, [actor_size, rollout_size])
        self.resource_pool_manager.resource_pool_dict["dynamic_resize_actor_pool"] = actor_pool
        self.resource_pool_manager.resource_pool_dict["dynamic_resize_rollout_pool"] = rollout_pool
        for role in [Role.Actor, Role.ActorRollout, Role.Critic, Role.RefPolicy]:
            if role in self.resource_pool_manager.mapping:
                self.resource_pool_manager.mapping[role] = "dynamic_resize_actor_pool"
        self._dynamic_resize_rollout_resource_pool = rollout_pool
        self._active_dynamic_resize_topology = {"actor_size": actor_size, "rollout_size": rollout_size}

    @staticmethod
    def _kill_ray_actors(handles) -> None:
        for handle in list(handles or []):
            try:
                ray.kill(handle, no_restart=True)
            except Exception as exc:
                logger.debug("[one-step-off][resize] ignoring Ray actor kill failure: %s", exc)

    def _reuse_agent_loop_workers(self) -> bool:
        config = getattr(self, "config", None)
        if config is None:
            return False
        return bool(OmegaConf.select(config, "actor_rollout_ref.rollout.agent.reuse_on_resize", default=False))

    async def _destroy_dynamic_resize_runtime(self, *, actor_target: int | None = None) -> None:
        checkpoint_manager = getattr(self, "checkpoint_manager", None)
        reuse = self._reuse_agent_loop_workers()
        manager = getattr(self, "async_rollout_manager", None)
        if reuse:
            if not self.hybrid_engine:
                raise RuntimeError("[one-step-off][resize] worker reuse requires hybrid_engine=true")
            if checkpoint_manager is None:
                raise RuntimeError("[one-step-off][resize] worker reuse requires quiescent rollout replicas")
            self._worker_reuse_binding = _AgentLoopReuseBinding.capture(manager)
        if checkpoint_manager is not None:
            try:
                await checkpoint_manager.abort_replicas()
                if not self.hybrid_engine:
                    await checkpoint_manager.sleep_replicas()
            except Exception as exc:
                raise RuntimeError("Cannot resize before rollout replicas are quiescent") from exc
            if getattr(self, "_checkpoint_sync_active", False):
                # Keep old members reachable until their owned group is released.
                await checkpoint_manager.close(reason="resize")

        if manager is not None and not reuse:
            self._kill_ray_actors(getattr(manager, "agent_loop_workers", []))

        llm_server_manager = getattr(self, "llm_server_manager", None)
        self._latest_rollout_rebuild_metrics = {}
        if llm_server_manager is not None and self.hybrid_engine and actor_target is not None:
            # Hybrid: only the replicas whose GPUs become training ranks go away, and they go away now so
            # the training side finds the memory free -- killed, or (dormant_rollout_replicas) put to sleep so
            # they can be woken instead of relaunched when the GPUs come back. The remaining replicas keep
            # their engines, weights and KV cache (paused by abort_replicas, resumed by the final update_weights).
            retired = await llm_server_manager.retire_hybrid_replicas_below(
                actor_target, dormant=self._host_staging_config.dormant_rollout_replicas
            )
            if retired["shutdown"] or retired["slept"]:
                logger.info(
                    "[one-step-off][resize] rollout replicas ahead of the training rebuild: shut down %s, parked %s",
                    retired["shutdown"],
                    retired["slept"],
                )
            self._latest_rollout_rebuild_metrics["resize/rollout_replicas_retired"] = float(len(retired["shutdown"]))
            self._latest_rollout_rebuild_metrics["resize/rollout_replicas_slept"] = float(len(retired["slept"]))

        if llm_server_manager is not None:
            if not self.hybrid_engine:
                for replica in getattr(llm_server_manager, "rollout_replicas", []) or []:
                    self._kill_ray_actors(getattr(replica, "workers", []))
                self._kill_ray_actors(getattr(llm_server_manager, "server_handles", []))
                load_balancer = getattr(llm_server_manager, "global_load_balancer", None)
                if load_balancer is not None:
                    self._kill_ray_actors([load_balancer])

        if not self.hybrid_engine:
            for worker_group in getattr(self, "all_wg", {}).values():
                self._kill_ray_actors(getattr(worker_group, "workers", []))

    def _build_dynamic_resize_checkpoint_manager(self) -> None:
        checkpoint_manager_class_fqn = self.config.actor_rollout_ref.rollout.get("checkpoint_manager_class")
        if checkpoint_manager_class_fqn:
            CheckpointEngineManager = load_class_from_fqn(checkpoint_manager_class_fqn, "CheckpointEngineManager")
        else:
            from verl.checkpoint_engine import CheckpointEngineManager

        checkpoint_manager_kwargs = dict(
            config=omega_conf_to_dataclass(self.config.actor_rollout_ref.rollout.checkpoint_engine),
            actor_wg=self.actor_rollout_wg,
            replicas=self.llm_server_manager.get_replicas(),
        )
        if not checkpoint_manager_class_fqn:
            checkpoint_manager_kwargs["rollout_wg"] = getattr(self, "_runtime_rollout_worker_group", None)
        self.checkpoint_manager = CheckpointEngineManager(**checkpoint_manager_kwargs)

    def _rebuild_hybrid_training_runtime(self, actor_size: int, *, gpu_direct: bool = False) -> None:
        """Rebuild training subgroups while retaining the physical Ray actors.

        With ``gpu_direct`` the live actor runtime is moved shard-to-shard onto the new subgroup instead of
        being shut down and re-read from disk.
        """
        physical_actor_wg = self._physical_actor_rollout_wg
        physical_world_size = physical_actor_wg.world_size
        if actor_size <= 0 or actor_size > physical_world_size:
            raise ValueError(f"actor_size must be in [1, {physical_world_size}], got {actor_size}")

        actor_ranks = list(range(actor_size))
        physical_critic_wg = getattr(self, "_physical_critic_wg", None)
        physical_ref_wg = getattr(self, "_physical_ref_policy_wg", None)
        if gpu_direct and physical_ref_wg is not None:
            raise NotImplementedError("GPU-direct resize does not cover a separate reference worker group")

        if gpu_direct:
            # Build the new runtimes beside the old ones, move the state shard-to-shard, then retire the old
            # ones. Groups are created/destroyed inside the workers in a deterministic order.
            self._latest_gpu_direct_resize_metrics = self._resize_actor_runtime_gpu_direct(actor_ranks)
            if physical_critic_wg is not None:
                self._latest_gpu_direct_resize_metrics.update(self._resize_critic_runtime_gpu_direct(actor_ranks))
        else:
            physical_actor_wg.shutdown_actor_runtime()
            physical_actor_wg.destroy_actor_process_group()

            if physical_critic_wg is not None:
                physical_critic_wg.shutdown_runtime()
                physical_critic_wg.destroy_process_group()

            if physical_ref_wg is not None:
                physical_ref_wg.shutdown_runtime()
                physical_ref_wg.destroy_process_group()

            # Every physical rank must create groups in the same order, including
            # ranks which become rollout-only after this transition.
            physical_actor_wg.prepare_actor_process_group(actor_ranks)
            if physical_critic_wg is not None:
                physical_critic_wg.prepare_process_group(actor_ranks)
            if physical_ref_wg is not None:
                physical_ref_wg.prepare_process_group(actor_ranks)

        self.actor_wg = physical_actor_wg.subgroup(actor_ranks, name_prefix="hybrid_actor")
        self.actor_rollout_wg = self.actor_wg
        if not gpu_direct:
            self.actor_wg.reinitialize_actor_runtime()

        if physical_critic_wg is not None:
            self.critic_wg = physical_critic_wg.subgroup(actor_ranks, name_prefix="hybrid_critic")
            if not gpu_direct:
                self.critic_wg.reinitialize_runtime()

        if physical_ref_wg is not None:
            self.ref_policy_wg = physical_ref_wg.subgroup(actor_ranks, name_prefix="hybrid_ref")
            self.ref_policy_wg.reinitialize_runtime()
        elif self.actor_role == Role.ActorRolloutRef:
            self.ref_policy_wg = self.actor_wg

    def _validate_hybrid_split(self, *, actor_size: int, rollout_size: int) -> int:
        physical_world_size = self._physical_actor_rollout_wg.world_size
        if actor_size <= 0 or rollout_size <= 0:
            raise ValueError(f"hybrid split sizes must be positive, got actor={actor_size}, rollout={rollout_size}")
        if actor_size + rollout_size != physical_world_size:
            raise ValueError(
                f"hybrid resize split must sum to the physical worker size {physical_world_size}, "
                f"got actor={actor_size}, rollout={rollout_size}"
            )

        rollout_world_size = (
            self.config.actor_rollout_ref.rollout.tensor_model_parallel_size
            * self.config.actor_rollout_ref.rollout.data_parallel_size
            * self.config.actor_rollout_ref.rollout.pipeline_model_parallel_size
        )
        if actor_size % rollout_world_size != 0 or rollout_size % rollout_world_size != 0:
            raise ValueError(
                f"hybrid split sizes must be divisible by rollout world size {rollout_world_size}, "
                f"got actor={actor_size}, rollout={rollout_size}"
            )
        data_config = self.config.get("data")
        if data_config is not None and data_config.get("train_batch_size") is not None:
            effective_batch_size = int(data_config.train_batch_size) * int(
                self.config.actor_rollout_ref.rollout.get("n", 1)
            )
            if effective_batch_size % actor_size != 0:
                raise ValueError(
                    f"effective train batch size {effective_batch_size} must be divisible by actor_size {actor_size}"
                )
        return rollout_world_size

    def _set_hybrid_rollout_subgroup(self, *, actor_size: int) -> None:
        physical_worker_group = self._physical_actor_rollout_wg
        self._runtime_rollout_worker_group = physical_worker_group.subgroup(
            list(range(actor_size, physical_worker_group.world_size)),
            name_prefix="hybrid_rollout",
        )

    def _refresh_dynamic_resize_checkpoint_group_name(self) -> None:
        checkpoint_engine_config = self.config.actor_rollout_ref.rollout.checkpoint_engine
        if checkpoint_engine_config.get("backend") not in {"nccl", "hccl"}:
            return
        backend = checkpoint_engine_config.get("backend")
        engine_kwargs = checkpoint_engine_config.get("engine_kwargs")
        if engine_kwargs is None:
            engine_kwargs = {}
            checkpoint_engine_config.engine_kwargs = engine_kwargs
        with open_dict(engine_kwargs):
            backend_kwargs = engine_kwargs.get(backend)
            if backend_kwargs is None:
                backend_kwargs = {}
                engine_kwargs[backend] = backend_kwargs
            backend_kwargs_context = (
                open_dict(backend_kwargs) if isinstance(backend_kwargs, DictConfig) else nullcontext()
            )
            with backend_kwargs_context:
                backend_kwargs["group_name"] = f"dynamic_resize_{self.global_steps}_{uuid.uuid4().hex}"
                backend_kwargs["rebuild_group"] = True
            engine_kwargs[backend] = backend_kwargs

    async def _rebuild_hybrid_dynamic_resize_runtime(self, *, actor_size: int, rollout_size: int) -> None:
        rollout_world_size = self._validate_hybrid_split(actor_size=actor_size, rollout_size=rollout_size)
        physical_worker_group = self._physical_actor_rollout_wg

        self._rebuild_hybrid_training_runtime(
            actor_size=actor_size, gpu_direct=self._gpu_direct_actor_model_resize_enabled()
        )
        self._set_hybrid_rollout_subgroup(actor_size=actor_size)
        physical_worker_group.reset_rollout_server_handle()
        rollout_rebuild_start = time.perf_counter()
        rebuild = await self.llm_server_manager.rebuild_hybrid_runtime(
            self._runtime_rollout_worker_group,
            start_rank=actor_size // rollout_world_size,
        )
        rollout_metrics = getattr(self, "_latest_rollout_rebuild_metrics", None) or {}
        rollout_metrics.update(
            {
                "resize/rollout_replicas_kept": float(len(rebuild.get("kept", []))),
                "resize/rollout_replicas_woken": float(len(rebuild.get("woken", []))),
                "resize/rollout_replicas_launched": float(len(rebuild.get("launched", []))),
                "resize/rollout_replicas_retired": float(
                    rollout_metrics.get("resize/rollout_replicas_retired", 0.0) + len(rebuild.get("retired", []))
                ),
                "resize/rollout_rebuild_seconds": time.perf_counter() - rollout_rebuild_start,
            }
        )
        self._latest_rollout_rebuild_metrics = rollout_metrics
        if self._reuse_agent_loop_workers():
            binding = getattr(self, "_worker_reuse_binding", None)
            manager = getattr(self, "async_rollout_manager", None)
            if (
                binding is None
                or manager is None
                or not binding.matches(manager)
                or getattr(self.llm_server_manager, "global_load_balancer", None) is not binding.load_balancer
            ):
                raise RuntimeError("[one-step-off][resize] worker reuse binding unavailable; refusing resize")
            self._worker_reuse_binding = None
        else:
            self._init_agent_loop_manager()
        self._refresh_dynamic_resize_checkpoint_group_name()
        checkpoint_engine_config = self.config.actor_rollout_ref.rollout.checkpoint_engine
        backend_kwargs = checkpoint_engine_config.engine_kwargs[checkpoint_engine_config.backend]
        physical_worker_group.reconfigure_checkpoint_engine(
            group_name=backend_kwargs.group_name,
            rebuild_group=True,
        )
        self._build_dynamic_resize_checkpoint_manager()

    def _rebuild_dynamic_resize_runtime(self, *, actor_size: int, rollout_size: int) -> None:
        if not self.hybrid_engine:
            self._split_dynamic_resize_resource_pools(actor_size=actor_size, rollout_size=rollout_size)
        self._refresh_dynamic_resize_checkpoint_group_name()
        mapped_pool_names = set(self.resource_pool_manager.mapping.values())
        self.resource_pool_to_cls = {
            pool: {}
            for pool_name, pool in self.resource_pool_manager.resource_pool_dict.items()
            if pool_name in mapped_pool_names
        }
        self._create_worker_classes()
        self._init_worker_groups()
        self._init_models()
        self._init_async_rollout_manager()
        self._build_dynamic_resize_checkpoint_manager()

    async def _apply_dynamic_resize_hard_switch(
        self, *, item: dict[str, Any], required_action: str, before_update: bool = False
    ) -> dict[str, float | str | int]:
        """Run a hard switch, using a scratch checkpoint only for the disk-backed first step."""
        first_batch_pending = bool(getattr(self, "_startup_fused_first_batch_pending", False))
        gpu_direct = self._gpu_direct_actor_model_resize_enabled()
        # GPU-direct moves live state inside the rebuild, so it never needs a scratch checkpoint.
        transient = first_batch_pending and not gpu_direct
        transient_folder = self._dynamic_resize_transient_checkpoint_folder() if transient else None
        with resize_trace_span(self._resize_trace_config, "resize_hard_switch", step=self.global_steps):
            try:
                result = await self._apply_dynamic_resize_hard_switch_impl(
                    item=item,
                    required_action=required_action,
                    before_update=before_update,
                    checkpoint_step_folder=transient_folder,
                    transient=transient,
                )
            except BaseException as error:
                if transient_folder is not None:
                    try:
                        with resize_trace_span(
                            self._resize_trace_config, "resize_hard_switch_cleanup", step=self.global_steps
                        ):
                            self._remove_dynamic_resize_transient_checkpoint(transient_folder)
                    except BaseException as cleanup_error:
                        if hasattr(error, "add_note"):
                            error.add_note(f"Transient checkpoint cleanup failed: {type(cleanup_error).__name__}")
                raise
            else:
                if transient_folder is not None:
                    with resize_trace_span(
                        self._resize_trace_config, "resize_hard_switch_cleanup", step=self.global_steps
                    ):
                        self._remove_dynamic_resize_transient_checkpoint(transient_folder)
                return result

    async def _apply_dynamic_resize_hard_switch_impl(
        self,
        *,
        item: dict[str, Any],
        required_action: str,
        before_update: bool = False,
        checkpoint_step_folder: str | None = None,
        transient: bool = False,
    ) -> dict[str, float | str | int]:
        actor_target, rollout_target = self._dynamic_resize_target_sizes(item)
        metrics: dict[str, float | str | int] = {
            "resize/hard_switch_enabled": 1.0,
            "resize/hard_switch_attempted": 1.0,
            "resize/hard_switch_success": 0.0,
        }
        if not dynamic_resize_shared_pool_enabled(self.config):
            reason = "shared_pool_required_for_hard_switch"
            metrics.update({"resize/unsupported_reason": reason, "resize/pending_resource_switch": 1.0})
            return metrics

        switch_start = time.perf_counter()
        _trace = getattr(self, "_trace", None)
        if _trace is not None:
            _switch_source = (
                "startup_restore" if getattr(self, "_startup_fused_first_batch_pending", False) else "scheduled"
            )
            _from_actor = self._active_actor_size()
            _from_rollout = self._active_rollout_size()
            _trace.mark(
                "resize_switch_begin",
                step=self.global_steps,
                from_actor=_from_actor,
                from_rollout=_from_rollout,
                to_actor=actor_target,
                to_rollout=rollout_target,
                switch_kind=_switch_source,
            )
        gpu_direct = self._gpu_direct_actor_model_resize_enabled()
        if gpu_direct:
            # The training state moves GPU-to-GPU inside the rebuild; nothing is written to or read from
            # disk and a failure aborts the run instead of falling back.
            optimizer_stage_metrics: dict[str, float | str | int] = {}
            checkpoint_step_folder = None
        else:
            if transient and checkpoint_step_folder is None:
                raise RuntimeError("transient resize checkpoint requires an isolated checkpoint folder")
            checkpoint_step_folder = checkpoint_step_folder or self._dynamic_resize_checkpoint_step_folder()
            with (
                marked_timer("dynamic_resize_save_checkpoint", self.timing_raw, color="green"),
                resize_trace_span(self._resize_trace_config, "resize_hard_switch_handoff_save", step=self.global_steps),
            ):
                if transient:
                    self._save_dynamic_resize_transient_checkpoint(checkpoint_step_folder)
                else:
                    self._save_checkpoint(save_full_model_for_dynamic_resize=True)
                metrics.update(self._prepare_dynamic_resize_handoff_session(checkpoint_step_folder))
                optimizer_stage_metrics = self._stage_dynamic_resize_optimizer_handoff(checkpoint_step_folder)
                metrics.update(optimizer_stage_metrics)

        with resize_trace_span(self._resize_trace_config, "resize_hard_switch_destroy", step=self.global_steps):
            await self._destroy_dynamic_resize_runtime(actor_target=actor_target)

        with marked_timer("dynamic_resize_rebuild_runtime", self.timing_raw, color="green"):
            self._latest_gpu_direct_resize_metrics = {}
            with resize_trace_span(self._resize_trace_config, "resize_hard_switch_rebuild", step=self.global_steps):
                if self.hybrid_engine:
                    await self._rebuild_hybrid_dynamic_resize_runtime(
                        actor_size=actor_target,
                        rollout_size=rollout_target,
                    )
                else:
                    self._rebuild_dynamic_resize_runtime(actor_size=actor_target, rollout_size=rollout_target)

            if gpu_direct:
                metrics.update(self._latest_gpu_direct_resize_metrics)
            else:
                with resize_trace_span(self._resize_trace_config, "resize_hard_switch_restore", step=self.global_steps):
                    self._load_dynamic_resize_checkpoint(checkpoint_step_folder)
                    metrics.update(self._complete_dynamic_resize_handoff_session(checkpoint_step_folder))
                metrics.update(
                    {
                        key: value
                        for key, value in optimizer_stage_metrics.items()
                        if key.startswith("resize/handoff_optimizer_stage")
                    }
                )
                if optimizer_stage_metrics.get("resize/handoff_error") and not metrics.get("resize/handoff_error"):
                    metrics["resize/handoff_error"] = optimizer_stage_metrics["resize/handoff_error"]

        with (
            marked_timer("dynamic_resize_update_weights", self.timing_raw, color="green"),
            resize_trace_span(self._resize_trace_config, "resize_hard_switch_update_weights", step=self.global_steps),
        ):
            version = self.global_steps
            if before_update:
                previous = self.global_steps - 1
                version = previous if previous >= self.config.trainer.critic_warmup else 0
            if getattr(self, "_checkpoint_sync_active", False):
                await self.checkpoint_manager.update_weights(
                    version,
                    weight_version=self._checkpoint_weight_version,
                    trainer_step=self.global_steps,
                )
            else:
                await self.checkpoint_manager.update_weights(
                    version,
                    weight_version=self._trace_actor_version,
                    trainer_step=self.global_steps,
                )
        # The switch re-synced the live actor weights onto the rebuilt rollout;
        # record it so a following deferred submit reports the actual version.
        if getattr(self, "_trace", None) is not None:
            self._trace_rollout_version = getattr(self, "_trace_actor_version", 0)

        self._active_dynamic_resize_topology = {"actor_size": actor_target, "rollout_size": rollout_target}
        # After the handoff-session metrics, which carry defaults for these keys.
        metrics.update(getattr(self, "_latest_rollout_rebuild_metrics", None) or {})
        metrics.update(
            {
                "resize/hard_switch_seconds": time.perf_counter() - switch_start,
                "resize/schedule_applied": 1.0,
                "resize/pending_resource_switch": 0.0,
                "resize/hard_switch_success": 1.0,
                "resize/active_actor_size": float(actor_target),
                "resize/active_rollout_size": float(rollout_target),
                "resize/target_actor_size": float(actor_target),
                "resize/target_rollout_size": float(rollout_target),
                "resize/unsupported_reason": "",
            }
        )
        if self._resize_controller is not None:
            snapshot = self._resize_controller.mark_resize_applied(step=self.global_steps, action=required_action)
            metrics.update(self._build_resize_control_metrics(snapshot))
        if _trace is not None:
            _trace.mark(
                "resize_switch_end",
                step=self.global_steps,
                from_actor=_from_actor,
                from_rollout=_from_rollout,
                to_actor=actor_target,
                to_rollout=rollout_target,
                switch_kind=_switch_source,
                success=True,
            )
        return metrics

    async def _maybe_dynamic_resize(self, *, before_update: bool = False) -> dict[str, float | str | int]:
        if not self._dynamic_resize_enabled:
            return {}

        metrics = {
            **getattr(self, "_latest_resize_control_metrics", {}),
            **getattr(self, "_latest_resize_budget_metrics", {}),
            **getattr(self, "_latest_resize_handoff_metrics", {}),
        }
        schedule_seen = False
        switched = False
        for item in self._normalize_dynamic_resize_schedule():
            if int(item.get("step", -1)) != self.global_steps:
                continue
            schedule_seen = True

            with resize_trace_span(self._resize_trace_config, "resize_schedule_gate", step=self.global_steps):
                gate_pass, required_action, gate_metrics = self._gate_dynamic_resize_schedule_item(item)
            metrics.update(gate_metrics)
            if not gate_pass:
                _trace = getattr(self, "_trace", None)
                if _trace is not None:
                    _target_actor, _target_rollout = self._dynamic_resize_target_sizes(item)
                    _trace.mark(
                        "resize_proposal",
                        step=self.global_steps,
                        target_actor=_target_actor,
                        target_rollout=_target_rollout,
                        required_action=str(required_action),
                        decision="rejected",
                        reason="gate",
                    )
                logger.info(
                    "[one-step-off][resize][gate] skip scheduled resize: step=%s required_action=%s",
                    self.global_steps,
                    required_action,
                )
                continue

            if required_action == ACTION_HOLD:
                _trace = getattr(self, "_trace", None)
                if _trace is not None:
                    _target_actor, _target_rollout = self._dynamic_resize_target_sizes(item)
                    _trace.mark(
                        "resize_proposal",
                        step=self.global_steps,
                        target_actor=_target_actor,
                        target_rollout=_target_rollout,
                        required_action=str(required_action),
                        decision="hold",
                        reason="schedule_hold",
                    )
                metrics.update({"resize/schedule_applied": 1.0, "resize/pending_resource_switch": 0.0})
                if self._resize_controller is not None:
                    snapshot = self._resize_controller.mark_resize_applied(
                        step=self.global_steps, action=required_action
                    )
                    metrics.update(self._build_resize_control_metrics(snapshot))
                continue

            if self._dynamic_resize_hard_switch_enabled():
                _trace = getattr(self, "_trace", None)
                if _trace is not None:
                    _target_actor, _target_rollout = self._dynamic_resize_target_sizes(item)
                    _trace.mark(
                        "resize_proposal",
                        step=self.global_steps,
                        target_actor=_target_actor,
                        target_rollout=_target_rollout,
                        required_action=str(required_action),
                        decision="accepted",
                        reason="hard_switch",
                    )
                if before_update:
                    # A disk checkpoint named for this step would falsely advertise a completed update.
                    if not self._gpu_direct_actor_model_resize_enabled():
                        raise ValueError("retaining a batch across a switch requires GPU-direct handoff")
                    result = await self._apply_dynamic_resize_hard_switch(
                        item=item, required_action=required_action, before_update=True
                    )
                    if not result.get("resize/hard_switch_success"):
                        raise RuntimeError("retained-batch switch did not complete; refusing to dispatch")
                    switched = True
                    metrics.update(result)
                else:
                    metrics.update(
                        await self._apply_dynamic_resize_hard_switch(item=item, required_action=required_action)
                    )
                continue

            reason = "dynamic_resize_hard_switch_disabled"
            _trace = getattr(self, "_trace", None)
            if _trace is not None:
                _target_actor, _target_rollout = self._dynamic_resize_target_sizes(item)
                _trace.mark(
                    "resize_proposal",
                    step=self.global_steps,
                    target_actor=_target_actor,
                    target_rollout=_target_rollout,
                    required_action=str(required_action),
                    decision="rejected",
                    reason=reason,
                )
            metrics.update(
                {
                    "resize/schedule_applied": 0.0,
                    "resize/pending_resource_switch": 1.0,
                    "resize/unsupported_reason": reason,
                }
            )
            logger.warning(
                "[one-step-off][resize] schedule passed gate at step=%s but resource switching is deferred: %s",
                self.global_steps,
                reason,
            )

        if not schedule_seen:
            metrics.update(self._dynamic_resize_active_topology_metrics())
        self._latest_resize_control_metrics = metrics
        append_resize_trace(
            self._resize_trace_config,
            {"event": "resize_schedule", "step": self.global_steps, "metrics": metrics},
        )
        self._latest_resize_budget_metrics = {
            key: value for key, value in metrics.items() if key.startswith("resize/budget_")
        }
        self._latest_resize_handoff_metrics = {
            key: value for key, value in metrics.items() if key.startswith("resize/handoff_")
        }
        result = dict(metrics)
        if before_update:
            result["resize/retained_batch_switched"] = int(switched)
        return result

    def _worker_group_options(self):
        """Reserve hybrid startup rendezvous before prelaunching rollout servers."""
        options = dict(super()._worker_group_options())
        if dynamic_resize_shared_pool_enabled(self.config) and getattr(self, "hybrid_engine", False):
            options["reserve_global_store"] = True
        return options

    def _init_resource_pools(self):
        self.resource_pool_manager.create_resource_pool()
        self._dynamic_resize_rollout_resource_pool = None
        if dynamic_resize_shared_pool_enabled(self.config) and getattr(self, "hybrid_engine", False):
            topology = getattr(self.resource_pool_manager, "dynamic_resize_topology", None)
            if topology is None:
                raise ValueError("trainer.dynamic_resize.shared_pool requires dynamic resize pool topology")
            self._active_dynamic_resize_topology = {
                "actor_size": topology.initial_actor_size,
                "rollout_size": topology.initial_rollout_size,
            }
        elif dynamic_resize_shared_pool_enabled(self.config):
            topology = getattr(self.resource_pool_manager, "dynamic_resize_topology", None)
            if topology is None:
                raise ValueError("trainer.dynamic_resize.shared_pool requires dynamic resize pool topology")
            shared_pool = self.resource_pool_manager.resource_pool_dict[topology.shared_pool_name]
            actor_pool, rollout_pool = split_resource_pool(
                shared_pool,
                [topology.initial_actor_size, topology.initial_rollout_size],
            )
            self.resource_pool_manager.resource_pool_dict["dynamic_resize_actor_pool"] = actor_pool
            self.resource_pool_manager.resource_pool_dict["dynamic_resize_rollout_pool"] = rollout_pool
            for role in [Role.Actor, Role.ActorRollout, Role.Critic, Role.RefPolicy]:
                if role in self.resource_pool_manager.mapping:
                    self.resource_pool_manager.mapping[role] = "dynamic_resize_actor_pool"
            self._dynamic_resize_rollout_resource_pool = rollout_pool
            self._active_dynamic_resize_topology = {
                "actor_size": topology.initial_actor_size,
                "rollout_size": topology.initial_rollout_size,
            }

        mapped_pool_names = set(self.resource_pool_manager.mapping.values())
        self.resource_pool_to_cls = {
            pool: {}
            for pool_name, pool in self.resource_pool_manager.resource_pool_dict.items()
            if pool_name in mapped_pool_names
        }

    def _create_actor_rollout_classes(self):
        if not self.hybrid_engine:
            actor_role = Role.Actor
        else:
            actor_role = Role.ActorRolloutRef if Role.ActorRolloutRef in self.role_worker_mapping else Role.ActorRollout
        self.actor_role = actor_role
        for role in [actor_role]:
            resource_pool = self.resource_pool_manager.get_resource_pool(role)
            role_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[role],
                config=self.config.actor_rollout_ref,
                role=str(role),
            )
            self.resource_pool_to_cls[resource_pool][str(role)] = role_cls

    def _init_models(self):
        # Shared-pool dynamic resize: build the training runtimes directly on the initial actor ranks
        # instead of on every physical rank followed by a shrink.
        initial_actor_ranks = None
        if dynamic_resize_shared_pool_enabled(self.config) and self.hybrid_engine:
            topology = self.resource_pool_manager.dynamic_resize_topology
            self._physical_actor_rollout_wg = self.all_wg[str(self.actor_role)]  # needed by the split check
            rollout_world_size = self._validate_hybrid_split(
                actor_size=topology.initial_actor_size,
                rollout_size=topology.initial_rollout_size,
            )
            initial_actor_ranks = list(range(topology.initial_actor_size))
            # Before any training runtime exists: vLLM sizes its memory budget against the free memory it
            # sees at start-up, so the replicas on the initial actor GPUs can only be launched now.
            self._prelaunch_hybrid_rollout_pool(dormant_below=topology.initial_actor_size // rollout_world_size)

        if self.use_critic:
            self.critic_wg = self.all_wg[str(Role.Critic)]
            if initial_actor_ranks is None:
                self.critic_wg.reset()
            else:
                self.critic_wg.reset_on(initial_actor_ranks)
            # assign critic loss
            from functools import partial

            from verl.workers.utils.losses import value_loss

            value_loss_ = partial(value_loss, config=self.orig_critic_cfg)
            self.critic_wg.set_loss_fn(value_loss_)

        if self.use_reference_policy and not self.ref_in_actor and self.actor_role != Role.ActorRolloutRef:
            self.ref_policy_wg = self.all_wg[str(Role.RefPolicy)]
            self.ref_policy_wg.init_model(actor_ranks=initial_actor_ranks)

        self.rm_wg = None
        if self.use_rm:
            self.rm_wg = self.all_wg[str(Role.RewardModel)]
            self.rm_wg.init_model()

        self.actor_wg = self.all_wg[str(self.actor_role)]
        self._physical_actor_rollout_wg = self.actor_wg
        self.actor_wg.init_model(actor_ranks=initial_actor_ranks)
        self.actor_rollout_wg = self.actor_wg
        if self.actor_role == Role.ActorRolloutRef:
            self.ref_policy_wg = self.actor_rollout_wg

        if self.use_critic:
            self._physical_critic_wg = self.critic_wg
        if self.use_reference_policy and not self.ref_in_actor and self.actor_role != Role.ActorRolloutRef:
            self._physical_ref_policy_wg = self.ref_policy_wg

        if initial_actor_ranks is not None:
            if self._gpu_direct_actor_model_resize_enabled():
                # Fail at startup, not at the first resize, if an engine cannot move shard-to-shard.
                self._physical_actor_rollout_wg.check_gpu_direct_resize_supported()
                if getattr(self, "_physical_critic_wg", None) is not None:
                    self._physical_critic_wg.check_gpu_direct_resize_supported()
            # The runtimes already live on the initial ranks; only the logical subgroups are needed.
            self.actor_wg = self._physical_actor_rollout_wg.subgroup(initial_actor_ranks, name_prefix="hybrid_actor")
            self.actor_rollout_wg = self.actor_wg
            if self.actor_role == Role.ActorRolloutRef:
                self.ref_policy_wg = self.actor_wg
            if getattr(self, "_physical_critic_wg", None) is not None:
                self.critic_wg = self._physical_critic_wg.subgroup(initial_actor_ranks, name_prefix="hybrid_critic")
            if getattr(self, "_physical_ref_policy_wg", None) is not None:
                self.ref_policy_wg = self._physical_ref_policy_wg.subgroup(
                    initial_actor_ranks, name_prefix="hybrid_ref"
                )
            self._set_hybrid_rollout_subgroup(actor_size=len(initial_actor_ranks))
            self._active_dynamic_resize_topology = {
                "actor_size": topology.initial_actor_size,
                "rollout_size": topology.initial_rollout_size,
            }

    def _init_async_rollout_manager(self):
        # create async rollout manager and request scheduler
        assert self.config.actor_rollout_ref.rollout.mode == "async"
        rollout_worker_group = (
            getattr(self, "_runtime_rollout_worker_group", self.actor_rollout_wg) if self.hybrid_engine else None
        )
        rollout_start_rank = 0
        active_topology = getattr(self, "_active_dynamic_resize_topology", None)
        if self.hybrid_engine and active_topology is not None and rollout_worker_group is not self.actor_rollout_wg:
            rollout_world_size = (
                self.config.actor_rollout_ref.rollout.tensor_model_parallel_size
                * self.config.actor_rollout_ref.rollout.data_parallel_size
                * self.config.actor_rollout_ref.rollout.pipeline_model_parallel_size
            )
            rollout_start_rank = int(active_topology["actor_size"]) // rollout_world_size

        prelaunched = getattr(self, "_prelaunched_llm_server_manager", None)
        if prelaunched is not None:
            self.llm_server_manager = prelaunched
            self._prelaunched_llm_server_manager = None
        else:
            self.llm_server_manager = LLMServerManager.create(
                config=self.config,
                worker_group=rollout_worker_group,
                rollout_resource_pool=getattr(self, "_dynamic_resize_rollout_resource_pool", None),
                start_rank=rollout_start_rank,
            )
        self.async_rollout_mode = True
        self._init_agent_loop_manager()

    def _prelaunch_hybrid_rollout_pool(self, *, dormant_below: int) -> None:
        """Launch one vLLM replica on every GPU pair of the shared pool, parking those on the actor GPUs.

        With ``handoff.dormant_rollout_replicas`` every pair gets its replica once, at start-up: the ones on
        the initial actor GPUs (``replica_rank < dormant_below``) go to sleep right away and are woken by the
        first switch that hands their GPUs to rollout, so no switch ever launches a replica. Launching all
        pairs concurrently costs the same wall time as launching the rollout pairs alone.
        ``_init_async_rollout_manager`` adopts the manager built here.
        """
        self._prelaunched_llm_server_manager = None
        if not self._host_staging_config.dormant_rollout_replicas:
            return
        self._prelaunched_llm_server_manager = LLMServerManager.create(
            config=self.config,
            worker_group=self._physical_actor_rollout_wg,
            rollout_resource_pool=getattr(self, "_dynamic_resize_rollout_resource_pool", None),
            dormant_below=dormant_below,
        )

    def _init_agent_loop_manager(self):
        """Create agent-loop workers for the current rollout server client."""
        enable_agent_reward_loop = not self.use_rm or self.config.reward.reward_model.enable_resource_pool
        reward_loop_worker_handles = self.reward_loop_manager.reward_loop_workers if enable_agent_reward_loop else None

        manager_class_fqn = self.config.actor_rollout_ref.rollout.get("agent", {}).get("agent_loop_manager_class")
        if manager_class_fqn:
            AgentLoopManager = load_class_from_fqn(manager_class_fqn, "AgentLoopManager")
        else:
            from verl.experimental.agent_loop import AgentLoopManager

        self.async_rollout_manager = AgentLoopManager.create(
            config=self.config,
            llm_client=self.llm_server_manager.get_client(),
            reward_loop_worker_handles=reward_loop_worker_handles,
        )

    def _create_continuous_iterator(self):
        """
        Create a continuous data iterator across epoch
        """
        start_epoch = getattr(self, "_resume_data_epoch", 0)
        for epoch in range(start_epoch, self.config.trainer.total_epochs):
            iterator = iter(self.train_dataloader)
            for batch_dict in iterator:
                yield epoch, batch_dict

    def _track_consumed_dataloader(self):
        """Avoid loader snapshots when checkpointing is off or the legacy default path is used."""
        return getattr(self, "_consumed_checkpoint_format", False) or (
            int(self.config.trainer.get("save_freq", -1)) > 0 and getattr(self, "_dynamic_resize_enabled", False)
        )

    @staticmethod
    def _checkpoint_input_digest(batch):
        """Identify the actual prompt tensors without logging token IDs or synchronizing a GPU."""
        checksum = hashlib.sha256()
        for name in ("input_ids", "attention_mask", "position_ids"):
            if name not in batch.batch:
                if name == "input_ids":
                    raise RuntimeError("Checkpoint input lineage requires actual input_ids")
                continue
            tensor = batch.batch[name]
            if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu" or tensor.layout != torch.strided:
                raise RuntimeError("Checkpoint input lineage requires ordinary CPU prompt tensors")
            tensor = tensor.detach().contiguous()
            header = json.dumps({"name": name, "dtype": str(tensor.dtype), "shape": list(tensor.shape)}, sort_keys=True)
            encoded = header.encode()
            checksum.update(len(encoded).to_bytes(8, "big"))
            checksum.update(encoded)
            checksum.update(tensor.view(torch.uint8).numpy().tobytes())
        return checksum.hexdigest()

    def _checkpoint_generation_input_digest(self, batch, source_batch_size):
        """Hash actual prompt prefixes in loader order before response-dependent balancing."""
        samples = self.config.actor_rollout_ref.rollout.n
        if type(samples) is not int or samples <= 0 or type(source_batch_size) is not int or source_batch_size <= 0:
            raise RuntimeError("Checkpoint prompt lineage requires positive source and sample counts")
        tensors = batch.batch
        names = ("prompts", "input_ids", "attention_mask", "position_ids")
        if tensors is None or any(name not in tensors for name in names):
            raise RuntimeError("Checkpoint prompt lineage requires complete generated prompt tensors")
        if any(
            not isinstance(tensors[name], torch.Tensor)
            or tensors[name].device.type != "cpu"
            or tensors[name].layout != torch.strided
            for name in names
        ):
            raise RuntimeError("Checkpoint prompt lineage requires ordinary CPU generated tensors")
        prompts, inputs = tensors["prompts"], tensors["input_ids"]
        if (
            prompts.ndim != 2
            or inputs.ndim != 2
            or prompts.shape[0] != source_batch_size * samples
            or inputs.shape[0] != prompts.shape[0]
            or prompts.shape[1] <= 0
            or inputs.shape[1] < prompts.shape[1]
            or prompts.dtype not in (torch.int32, torch.int64)
            or inputs.dtype != prompts.dtype
            or tensors["attention_mask"].shape != inputs.shape
            or tensors["position_ids"].ndim not in (2, 3)
            or tensors["position_ids"].shape[0] != prompts.shape[0]
            or tensors["position_ids"].shape[-1] != inputs.shape[1]
        ):
            raise RuntimeError("Checkpoint generated prompt shapes or token types do not match")
        width = prompts.shape[1]
        if not torch.equal(prompts, inputs[:, :width]):
            raise RuntimeError("Checkpoint prompts differ from the actual generated input prefix")
        canonical = {}
        for name in ("input_ids", "attention_mask", "position_ids"):
            prefix = tensors[name][..., :width]
            grouped = prefix.reshape(source_batch_size, samples, *prefix.shape[1:])
            if not torch.equal(grouped, grouped[:, :1].expand_as(grouped)):
                raise RuntimeError("Checkpoint completions disagree on their repeated prompt inputs")
            canonical[name] = prefix[::samples]
        return self._checkpoint_input_digest(DataProto.from_single_dict(canonical))

    @staticmethod
    def _dataloader_checkpoint_digest(filename):
        checksum = hashlib.sha256()
        with open(filename, "rb") as stream:
            while chunk := stream.read(1024 * 1024):
                checksum.update(chunk)
        return checksum.hexdigest()

    def _save_dataloader_checkpoint(self, checkpoint_folder):
        """Save consumed input, not a loader already advanced by the next rollout task."""
        if not self._track_consumed_dataloader():
            return super()._save_dataloader_checkpoint(checkpoint_folder)
        snapshot = getattr(self, "_consumed_dataloader_checkpoint", None)
        if (
            snapshot is None
            or snapshot["global_step"] != self.global_steps
            or type(snapshot.get("epoch")) is not int
            or not 0 <= snapshot["epoch"] < self.config.trainer.total_epochs
            or not isinstance(snapshot.get("state"), dict)
            or not isinstance(snapshot.get("input_sha256"), str)
            or len(snapshot["input_sha256"]) != 64
            or any(character not in "0123456789abcdef" for character in snapshot["input_sha256"])
        ):
            raise RuntimeError("No consumed dataloader boundary exists for this checkpoint step")
        actor_updates = getattr(self, "_trace_actor_version", None)
        if type(actor_updates) is not int or not 0 <= actor_updates <= self.global_steps:
            raise RuntimeError("Checkpoint is missing the actual completed actor update count")
        data_path = os.path.join(checkpoint_folder, "data.pt")
        torch.save(snapshot["state"], data_path)
        data_hash = self._dataloader_checkpoint_digest(data_path)
        metadata = {
            "schema": 1,
            "boundary": "after_consumed_batch",
            "global_step": self.global_steps,
            "epoch": snapshot["epoch"],
            "steps_per_epoch": len(self.train_dataloader),
            "batch_size": getattr(self.train_dataloader, "batch_size", None),
            "num_workers": getattr(self.train_dataloader, "num_workers", 0),
            "actor_updates_completed": actor_updates,
            "critic_warmup": int(self.config.trainer.get("critic_warmup", 0) or 0),
            "data_sha256": data_hash,
            "last_input_sha256": snapshot["input_sha256"],
            "pending_rollout": "regenerate_after_resume",
            "case_binding": getattr(getattr(self, "_trace", None), "context", {}).get("case_binding"),
        }
        with open(os.path.join(checkpoint_folder, "drv1-dataloader.json"), "w", encoding="utf-8") as stream:
            json.dump(metadata, stream, sort_keys=True, allow_nan=False)
            stream.write("\n")
        trace = getattr(self, "_trace", None)
        if trace is not None:
            trace.mark(
                "dataloader_checkpoint_saved",
                step=self.global_steps,
                epoch=snapshot["epoch"],
                actor_updates_completed=actor_updates,
                data_sha256=data_hash,
                input_sha256=snapshot["input_sha256"],
                boundary="after_consumed_batch",
                pending_rollout="regenerate_after_resume",
            )

    def _load_dataloader_checkpoint(self, checkpoint_folder):
        """Restore the exact consumed cursor, including sampler state at epoch boundaries."""
        metadata_path = os.path.join(checkpoint_folder, "drv1-dataloader.json")
        if not os.path.exists(metadata_path):
            if getattr(self, "_dynamic_resize_enabled", False):
                raise RuntimeError(
                    "Dynamic-resize resume requires a consumed-boundary dataloader checkpoint; "
                    "legacy data.pt may include unconsumed prefetch and cannot be silently promoted"
                )
            return super()._load_dataloader_checkpoint(checkpoint_folder)

        def unique_fields(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise RuntimeError(f"Duplicated dataloader checkpoint field: {key}")
                result[key] = value
            return result

        with open(metadata_path, encoding="utf-8") as stream:
            metadata = json.load(stream, object_pairs_hook=unique_fields)
        if (
            not isinstance(metadata, dict)
            or type(metadata.get("schema")) is not int
            or metadata["schema"] != 1
            or metadata.get("boundary") != "after_consumed_batch"
            or metadata.get("pending_rollout") != "regenerate_after_resume"
            or type(metadata.get("global_step")) is not int
            or metadata["global_step"] != self.global_steps
            or type(metadata.get("epoch")) is not int
            or not 0 <= metadata["epoch"] < self.config.trainer.total_epochs
            or type(metadata.get("steps_per_epoch")) is not int
            or metadata["steps_per_epoch"] != len(self.train_dataloader)
            or metadata.get("batch_size") != getattr(self.train_dataloader, "batch_size", None)
            or type(metadata.get("num_workers")) is not int
            or metadata["num_workers"] != getattr(self.train_dataloader, "num_workers", 0)
            or type(metadata.get("actor_updates_completed")) is not int
            or not 0 <= metadata["actor_updates_completed"] <= self.global_steps
            or type(metadata.get("critic_warmup")) is not int
            or metadata["critic_warmup"] != int(self.config.trainer.get("critic_warmup", 0) or 0)
            or not isinstance(metadata.get("last_input_sha256"), str)
            or len(metadata["last_input_sha256"]) != 64
            or any(character not in "0123456789abcdef" for character in metadata["last_input_sha256"])
        ):
            raise RuntimeError("Dataloader checkpoint metadata does not match this training position")
        data_path = os.path.join(checkpoint_folder, "data.pt")
        if self._dataloader_checkpoint_digest(data_path) != metadata.get("data_sha256"):
            raise RuntimeError("Dataloader checkpoint bytes differ from the consumed-boundary record")
        state = torch.load(data_path, weights_only=False)
        if self._dataloader_checkpoint_digest(data_path) != metadata["data_sha256"]:
            raise RuntimeError("Dataloader checkpoint changed during restore")
        self.train_dataloader.load_state_dict(state)
        self._resume_data_epoch = metadata["epoch"]
        self._consumed_checkpoint_format = True
        self._restored_actor_updates = metadata["actor_updates_completed"]
        trace = getattr(self, "_trace", None)
        if trace is not None:
            trace.mark(
                "dataloader_checkpoint_loaded",
                step=self.global_steps,
                epoch=metadata["epoch"],
                actor_updates_completed=metadata["actor_updates_completed"],
                data_sha256=metadata["data_sha256"],
                input_sha256=metadata["last_input_sha256"],
                boundary="after_consumed_batch",
                pending_rollout="regenerate_after_resume",
            )

    async def _async_gen_next_batch(self, continuous_iterator, *, batch_id=None, weight_version=None):
        """
        Call parameter synchronization and asynchronous sequence generation.
        Optional identity arguments are captured at submit time for tracing.
        """
        if batch_id is None:
            batch_id = getattr(self, "_trace_batch_id", 0)
        if weight_version is None:
            weight_version = getattr(self, "_trace_rollout_version", 0)
        try:
            epoch, batch_dict = next(continuous_iterator)
        except StopIteration:
            return None
        loader_checkpoint = None
        if self._track_consumed_dataloader():
            loader_checkpoint = {"epoch": epoch, "state": copy.deepcopy(self.train_dataloader.state_dict())}

        metrics = {}
        timing_raw = {}

        # Create the initial batch from the data loader
        batch = DataProto.from_single_dict(batch_dict)
        source_batch_size = len(batch) if loader_checkpoint is not None else None

        # add uid to batch
        batch.non_tensor_batch["uid"] = np.array([str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object)

        gen_batch = self._get_gen_batch(batch)

        # pass global_steps to trace
        gen_batch.meta_info["global_steps"] = self.global_steps
        if getattr(self, "_trace", None) is not None:
            gen_batch.meta_info["unified_trace"] = {
                "batch": batch_id,
                "sample_count": int(self.config.data.train_batch_size) * int(self.config.actor_rollout_ref.rollout.n),
            }
        gen_batch_output = gen_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)

        # async generation
        if getattr(self, "_trace", None) is not None:
            self._trace.mark("gen_batch_begin", step=self.global_steps, batch=batch_id, weight_version=weight_version)
        with marked_timer("generate_async", timing_raw, color="purple"):
            gen_batch_output = await self.async_rollout_manager.generate_sequences(gen_batch_output)
        if getattr(self, "_trace", None) is not None:
            self._trace.mark(
                "gen_batch_end",
                step=self.global_steps,
                batch=batch_id,
                weight_version=weight_version,
                returned_samples=len(gen_batch_output),
            )
        if loader_checkpoint is not None:
            loader_checkpoint["input_sha256"] = self._checkpoint_generation_input_digest(
                gen_batch_output, source_batch_size
            )

        # repeat to align with repeated responses in rollout
        batch = batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
        batch = batch.union(gen_batch_output)

        if getattr(self, "_startup_fused_first_batch_pending", False):
            await self._restore_startup_fused_batch(batch, metrics, timing_raw)

        if "response_mask" not in batch.batch.keys():
            batch.batch["response_mask"] = compute_response_mask(batch)
        if not getattr(self, "_retain_batch_for_overlap", False):
            self._finish_rollout_batch(batch, metrics)
        if loader_checkpoint is not None:
            batch.meta_info["_drv1_loader_checkpoint"] = loader_checkpoint
        return metrics, timing_raw, epoch, batch, None

    def _finish_rollout_batch(self, batch, metrics):
        # Partition exactly once on the layout that will consume these rows. DataProto.reorder
        # keeps token ids, rollout log probabilities, masks and sample identities together.
        if self.config.trainer.balance_batch:
            self._balance_batch(batch, metrics=metrics)
        batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

    async def _restore_startup_fused_batch(self, batch, metrics, timing_raw):
        """Restore the training split after generation, before balancing the retained rows."""
        layout = (self._active_actor_size(), self._active_rollout_size())
        if self.global_steps != 1 or layout != (2, 6):
            raise RuntimeError(
                f"startup-fused first batch requires step one with an active actor/rollout split of 2/6, got "
                f"step={self.global_steps} split={layout}"
            )
        expected = int(self.config.data.train_batch_size) * int(self.config.actor_rollout_ref.rollout.n)
        if len(batch) != expected or not {"responses", "rollout_log_probs"}.issubset(batch.batch.keys()):
            raise RuntimeError(
                "startup-fused first batch requires the complete first generation including rollout_log_probs, "
                f"got {len(batch)} samples of {expected} with keys {sorted(batch.batch.keys())}"
            )
        restore = {
            "step": 1,
            "actor_pool": {"mode": "split", "from_pool": "shared_pool", "index": 0, "size": [4, 4]},
            "rollout_pool": {"mode": "split", "from_pool": "shared_pool", "index": 1, "size": [4, 4]},
            "release_old": False,
        }
        if getattr(self, "_trace", None) is not None:
            self._trace.mark(
                "startup_restore_begin",
                step=self.global_steps,
                batch=self._trace_active_batch,
                from_split=[self._active_actor_size(), self._active_rollout_size()],
                to_split=[4, 4],
                expected=True,
            )
        with marked_timer("startup_fused_restore", timing_raw):
            restore_metrics = await self._apply_dynamic_resize_hard_switch(item=restore, required_action="expand_train")
        if getattr(self, "_trace", None) is not None:
            self._trace.mark(
                "startup_restore_end",
                step=self.global_steps,
                batch=self._trace_active_batch,
                from_split=[2, 6],
                to_split=[4, 4],
                expected=True,
                success=restore_metrics.get("resize/hard_switch_success") == 1.0,
            )
        if restore_metrics.get("resize/hard_switch_success") != 1.0:
            raise RuntimeError("startup-fused first batch failed to restore the actor/rollout split")
        if (self._active_actor_size(), self._active_rollout_size()) != (4, 4):
            raise RuntimeError("startup-fused first batch restore returned without the required 4/4 split")
        metrics.update(restore_metrics)
        self._startup_fused_first_batch_pending = False

    @staticmethod
    @ray.remote
    def _launch_individual_rewards(batch, config, tokenizer):
        reward_tensor, reward_extra_info = extract_reward(batch)
        return reward_tensor, reward_extra_info

    async def fit(self):
        """Own opt-in groups through normal, early and exceptional training exit."""
        if not getattr(self, "_checkpoint_sync_active", False):
            return await self._fit_impl()
        try:
            result = await self._fit_impl()
        except BaseException as error:
            manager = getattr(self, "checkpoint_manager", None)
            if manager is not None:
                try:
                    await manager.close(reason="training_error")
                except BaseException as cleanup_error:
                    try:
                        cleanup_detail = repr(cleanup_error)
                    except BaseException:
                        cleanup_detail = type(cleanup_error).__name__
                    try:
                        error.add_note(f"Checkpoint group cleanup also failed: {cleanup_detail}")
                    except BaseException:
                        pass
                    try:
                        logger.exception("Checkpoint group cleanup failed while stopping training")
                    except BaseException as logging_error:
                        try:
                            error.add_note(f"Checkpoint cleanup logging also failed: {type(logging_error).__name__}")
                        except BaseException:
                            pass
            raise
        else:
            manager = getattr(self, "checkpoint_manager", None)
            if manager is not None:
                await manager.close(reason="training_exit")
            return result

    async def _fit_impl(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC
        to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """

        _fit_begin_ns = time.monotonic_ns()
        from verl.utils.tracking import Tracking

        self.logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0

        # load checkpoint and update weights before doing anything
        self._startup_fused_first_batch_pending = os.environ.get("VERL_STARTUP_FUSED_FIRST_BATCH") == "1"
        if self._startup_fused_first_batch_pending and not all(
            OmegaConf.select(self.config, f"trainer.dynamic_resize.{key}", default=False)
            for key in ("enable", "shared_pool.enable", "hard_switch.enable")
        ):
            raise ValueError("startup-fused first batch requires dynamic resize, shared_pool and hard_switch enabled")
        self._load_checkpoint()
        if self._startup_fused_first_batch_pending and self.global_steps != 0:
            raise RuntimeError("startup-fused first batch requires a fresh training run")
        first_actor_step = max(1, int(self.config.trainer.critic_warmup))
        restored_version = getattr(
            self, "_restored_actor_updates", max(0, int(self.global_steps) - first_actor_step + 1)
        )
        self._trace_actor_version = restored_version
        self._trace_rollout_version = restored_version
        if getattr(self, "_checkpoint_sync_active", False):
            # A restored step names completed updates, excluding critic-only warmup.
            self._checkpoint_weight_version = restored_version
        if getattr(self, "_consumed_checkpoint_format", False) and self.global_steps >= self.total_training_steps:
            if getattr(self, "_trace", None) is not None:
                self._trace.mark(
                    "resume_already_complete",
                    step=self.global_steps,
                    target_step=self.total_training_steps,
                    actor_updates_completed=restored_version,
                )
            return
        self._fit_update_weights()

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            self.logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        # add tqdm
        self.progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        self.last_val_metrics = None
        self.max_steps_duration = 0

        if getattr(self, "_trace", None) is not None:
            scheduled = [
                {"step": int(item.get("step", -1)), "action": str(item.get("action", "resize"))}
                for item in self._normalize_dynamic_resize_schedule()
            ]
            self._trace.mark(
                "fit_begin",
                ns=_fit_begin_ns,
                expected_first_step=self.global_steps,
                expected_final_step=self.total_training_steps,
                resume_global_step=self.global_steps - 1,
                actor_updates_before=restored_version,
                total_training_steps=self.total_training_steps,
                critic_warmup=int(self.config.trainer.get("critic_warmup", 0) or 0),
                startup_restore_expected=bool(self._startup_fused_first_batch_pending),
                scheduled_proposals=scheduled,
                expected_requests=int(self.config.data.train_batch_size) * int(self.config.actor_rollout_ref.rollout.n),
            )

        self.prev_step_profile = False
        self.curr_step_profile = (
            self.global_steps in self.config.global_profiler.steps
            if self.config.global_profiler.steps is not None
            else False
        )
        self.next_step_profile = False

        # across epoch iterator
        continuous_iterator = self._create_continuous_iterator()
        # Start the first asynchronous generation task.
        self._trace_batch_id = 0
        _trace = getattr(self, "_trace", None)
        self._trace_batch_id = getattr(self, "_trace_batch_id", 0) + 1
        initial_batch_id = self._trace_batch_id
        self._trace_active_batch = initial_batch_id
        if _trace is not None:
            _trace.mark(
                "gen_task_submit",
                batch=initial_batch_id,
                step=self.global_steps - 1,
                weight_version=self._trace_rollout_version,
                submit_path="initial",
                expected_requests=int(self.config.data.train_batch_size) * int(self.config.actor_rollout_ref.rollout.n),
            )
            batch_data_future = asyncio.create_task(
                self._async_gen_next_batch(
                    continuous_iterator, batch_id=initial_batch_id, weight_version=self._trace_rollout_version
                )
            )
        else:
            batch_data_future = asyncio.create_task(self._async_gen_next_batch(continuous_iterator))
        while batch_data_future is not None:
            _trace = getattr(self, "_trace", None)
            _step = self.global_steps
            # The batch consumed this step is the one assigned by the previous submit.
            _entry_batch = getattr(self, "_trace_batch_id", 0)
            self._trace_active_batch = _entry_batch
            if _trace is not None:
                _trace.mark("step_begin", step=_step, epoch=getattr(self, "epoch", 0), batch=_entry_batch)
            batch_data_future = await self.fit_step(batch_data_future, continuous_iterator)
            if self.is_last_step:
                _complete_ns = time.monotonic_ns()
                if _trace is not None:
                    _trace.mark(
                        "step_complete",
                        ns=_complete_ns,
                        step=_step,
                        epoch=getattr(self, "epoch", 0),
                        batch=_entry_batch,
                    )
                    _trace.mark(
                        "training_complete", ns=_complete_ns, step=_step, expected_final_step=self.total_training_steps
                    )
                    _trace.flush()
                return
            if _trace is not None:
                _trace.mark("step_complete", step=_step, epoch=getattr(self, "epoch", 0), batch=_entry_batch)
                _trace.flush()

    async def fit_step(self, batch_data_future, continuous_iterator):
        """
        Single-step training template method. Handles all logic for one training step.

        Flow:
        1. Pre-step processing -> 2. Get batch -> 3. Generate sequences ->
        4. Compute reward -> 5. Compute log_prob -> 6. Compute reward ->
        7. Compute advantage -> 8. Update critic -> 9. Update actor -> 10. Post-step processing

        Args:
            batch_data_future: batch future
        """
        self.metrics = {"training/global_step": self.global_steps, "training/epoch": self.epoch}
        self.timing_raw = {}
        # reward message
        self.future_reward = None
        self.reward_tensor = None
        self.reward_extra_infos_dict = {}
        _step = self.global_steps
        self._trace_active_batch = getattr(self, "_trace_batch_id", 0)

        self._fit_prepare_step()
        self._fit_start_profile()

        with marked_timer("step", self.timing_raw):
            batch, batch_data_future = await self._fit_generate(batch_data_future, continuous_iterator)

            # await asyncio.sleep(0) ensures:
            # Asynchronous tasks can start executing immediately
            # The event loop can handle other pending coroutines
            # Prevents computations in a certain phase from blocking the entire asynchronous workflow
            #
            # The purpose here is to ensure that after triggering
            # `self.async_rollout_manager.generate_sequences(gen_batch_output)`,
            # the subsequent relevant logic can proceed in a timely manner
            await asyncio.sleep(0)
            batch = self._fit_compute_reward(batch)
            await asyncio.sleep(0)
            batch = self._fit_compute_log_prob(batch)
            await asyncio.sleep(0)
            batch = self._fit_compute_ref_log_prob(batch)
            await asyncio.sleep(0)
            batch = self._fit_compute_critic(batch)
            await asyncio.sleep(0)
            batch = self._fit_compute_advantage(batch)
            await asyncio.sleep(0)
            batch = self._fit_update_critic(batch)
            await asyncio.sleep(0)
            batch = self._fit_update_actor(batch)
            await asyncio.sleep(0)
            self._fit_dump_data(batch)
            await asyncio.sleep(0)

        self._fit_validate()
        await asyncio.sleep(0)
        self._fit_save_checkpoint()
        await asyncio.sleep(0)
        self._fit_stop_profile()
        self._fit_collect_metrics(batch)
        self.metrics.update(self._record_resize_control_observation(batch=batch))
        self._fit_experimental(batch)
        early = getattr(self, "_early_resize_metrics", None)
        if early is None:
            self.metrics.update(await self._maybe_dynamic_resize())
        else:
            self.metrics.update(early)
            self._early_resize_metrics = None
        if batch_data_future is None and not self.is_last_step:
            self._trace_batch_id = getattr(self, "_trace_batch_id", 0) + 1
            next_batch_id = self._trace_batch_id
            if getattr(self, "_trace", None) is not None:
                self._trace.mark(
                    "gen_task_submit",
                    batch=next_batch_id,
                    step=_step,
                    weight_version=self._trace_rollout_version,
                    submit_path="deferred_next",
                    expected_requests=int(self.config.data.train_batch_size)
                    * int(self.config.actor_rollout_ref.rollout.n),
                )
                batch_data_future = asyncio.create_task(
                    self._async_gen_next_batch(
                        continuous_iterator, batch_id=next_batch_id, weight_version=self._trace_rollout_version
                    )
                )
            else:
                batch_data_future = asyncio.create_task(self._async_gen_next_batch(continuous_iterator))
            await asyncio.sleep(0)
        self._fit_postprocess_step()
        return batch_data_future

    async def _fit_generate(self, batch_data_future, continuous_iterator):
        metrics = self.metrics
        timing_raw = self.timing_raw
        _trace = getattr(self, "_trace", None)

        with marked_timer("gen", timing_raw, color="red"):
            if _trace is not None:
                _trace.mark(
                    "train_need_batch",
                    step=self.global_steps,
                    batch=self._trace_active_batch,
                    expected_requests=int(self.config.data.train_batch_size)
                    * int(self.config.actor_rollout_ref.rollout.n),
                )
            result = await batch_data_future
            if result is None:
                raise RuntimeError(f"Dataloader exhausted before requested training step {self.global_steps}")
            _metrics, _timing_raw, epoch, batch, future_reward = result
            loader_checkpoint = batch.meta_info.pop("_drv1_loader_checkpoint", None)
            if self._track_consumed_dataloader():
                if loader_checkpoint is None or loader_checkpoint["epoch"] != epoch:
                    raise RuntimeError("The consumed rollout batch is missing its dataloader boundary")
                self._consumed_dataloader_checkpoint = {
                    **loader_checkpoint,
                    "global_step": self.global_steps,
                }
                if _trace is not None:
                    _trace.mark(
                        "dataloader_batch_consumed",
                        step=self.global_steps,
                        epoch=epoch,
                        batch=self._trace_active_batch,
                        input_sha256=loader_checkpoint["input_sha256"],
                    )
            if _trace is not None:
                _trace.mark(
                    "train_batch_ready",
                    step=self.global_steps,
                    batch=self._trace_active_batch,
                    got_samples=len(batch),
                )
            batch.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature
            timing_raw.update(batch.meta_info["timing"])
            timing_raw.update(_timing_raw)
            metrics.update(_metrics)
            batch.meta_info.pop("timing", None)

        retain = getattr(self, "_retain_batch_for_overlap", False)
        defer = not self.is_last_step and self._should_defer_next_rollout_for_resize()
        early = None
        if retain and defer:
            # The current future is drained; no next batch has been submitted. Gate on the
            # previous completed observation, not on an update that has not happened yet.
            early = await self._maybe_dynamic_resize(before_update=True)
            self._early_resize_metrics = early
        if retain:
            self._finish_rollout_batch(batch, metrics)
        if early is None or not early["resize/retained_batch_switched"]:
            with marked_timer("sync_rollout_weights", timing_raw, color="purple"):
                self._fit_update_weights()
        elif _trace is not None:
            _trace.mark(
                "sync_replaced_by_resize",
                step=self.global_steps,
                batch=self._trace_active_batch,
                weight_version=self._trace_rollout_version,
            )

        # async next generation (the defer switch only applies before the last step)
        submit_next = not self.is_last_step and (not defer or early is not None)
        if _trace is not None and not self.is_last_step:
            trace_reason = (
                "retained_batch_early"
                if early is not None
                else "scheduled_hard_switch"
                if defer
                else "no_deferred_switch"
            )
            _trace.mark(
                "rollout_defer_decision",
                step=self.global_steps,
                defer=not submit_next,
                reason=trace_reason,
            )
        if submit_next:
            self._trace_batch_id = getattr(self, "_trace_batch_id", 0) + 1
            next_batch_id = self._trace_batch_id
            if _trace is not None:
                _trace.mark(
                    "gen_task_submit",
                    batch=next_batch_id,
                    step=self.global_steps,
                    weight_version=self._trace_rollout_version,
                    submit_path="async_next",
                    expected_requests=int(self.config.data.train_batch_size)
                    * int(self.config.actor_rollout_ref.rollout.n),
                )
                batch_data_future = asyncio.create_task(
                    self._async_gen_next_batch(
                        continuous_iterator, batch_id=next_batch_id, weight_version=self._trace_rollout_version
                    )
                )
            else:
                batch_data_future = asyncio.create_task(self._async_gen_next_batch(continuous_iterator))
            await asyncio.sleep(0)
        else:
            batch_data_future = None

        return batch, batch_data_future
