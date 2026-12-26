# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

import hashlib
import json
import logging
import math
import os
import warnings
from dataclasses import asdict, dataclass
from glob import glob
from typing import Optional

import numpy as np
import torch
import torch.distributed
from accelerate import init_empty_weights
from omegaconf import DictConfig
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import ShardedOptimStateDictConfig, ShardedStateDictConfig, StateDictType
from torch.distributed.tensor import DTensor
from transformers import GenerationConfig, PreTrainedTokenizer, ProcessorMixin
from transformers.dynamic_module_utils import custom_object_save

from verl.utils.device import is_cuda_available
from verl.utils.fs import copy_to_local, is_non_local, local_mkdir_safe
from verl.utils.fsdp_utils import fsdp2_load_full_state_dict, fsdp_version, get_fsdp_full_state_dict, get_fsdp_state_ctx
from verl.utils.logger import log_with_rank
from verl.utils.transformers_compat import drop_tied_target_keys, get_auto_model_for_vision2seq

from .checkpoint_manager import BaseCheckpointManager

# Setup logging
logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))

_DYNAMIC_RESIZE_FULL_MODEL = "dynamic_resize_full_model.pt"
_DYNAMIC_RESIZE_OPTIMIZER_STATUS_PREFIX = "dynamic_resize_optimizer_restore_status"


def checkpoint_state_signature(value):
    """Hash complete local state values without resolving serialized process-group handles."""
    counts = {"tensors": 0, "tensor_elements": 0, "tensor_bytes": 0, "arrays": 0, "scalars": 0}

    def normalize(item):
        if isinstance(item, torch.Tensor | DTensor):
            local = item.to_local() if isinstance(item, DTensor) else item
            local = local.detach().resolve_conj().resolve_neg().contiguous()
            if (local.is_floating_point() or local.is_complex()) and not bool(torch.isfinite(local).all()):
                raise ValueError("Checkpoint tensor contains non-finite values")
            contents = local.reshape(-1).view(torch.uint8).cpu().numpy()
            counts["tensors"] += 1
            counts["tensor_elements"] += local.numel()
            counts["tensor_bytes"] += contents.nbytes
            result = {
                "kind": "tensor",
                "dtype": str(item.dtype),
                "shape": list(item.shape),
                "local_shape": list(local.shape),
                "sha256": hashlib.sha256(memoryview(contents)).hexdigest(),
            }
            if isinstance(item, DTensor):
                result["placements"] = [str(placement) for placement in item.placements]
                result["mesh"] = item.device_mesh.mesh.tolist()
            return result
        if isinstance(item, np.ndarray):
            if item.dtype.hasobject or item.dtype.fields is not None:
                raise TypeError("Object or structured arrays cannot provide checkpoint state evidence")
            if np.issubdtype(item.dtype, np.inexact) and not bool(np.isfinite(item).all()):
                raise ValueError("Checkpoint array contains non-finite values")
            counts["arrays"] += 1
            return {
                "kind": "array",
                "dtype": item.dtype.str,
                "shape": list(item.shape),
                "sha256": hashlib.sha256(item.tobytes(order="C")).hexdigest(),
            }
        if isinstance(item, np.generic):
            return {"kind": str(item.dtype), "value": normalize(item.item())}
        if isinstance(item, dict):
            if any(type(key) not in (str, int) for key in item):
                raise TypeError("Checkpoint state mapping has unsupported keys")
            return {
                "kind": "mapping",
                "items": [
                    [normalize(key), normalize(item[key])]
                    for key in sorted(item, key=lambda key: (type(key).__name__, str(key)))
                ],
            }
        if isinstance(item, tuple | list):
            return {"kind": type(item).__name__, "items": [normalize(entry) for entry in item]}
        if item is None or type(item) in (str, bool, int, float):
            if type(item) is float and not math.isfinite(item):
                raise ValueError("Checkpoint scalar contains a non-finite value")
            counts["scalars"] += 1
            return {"kind": type(item).__name__, "value": item}
        raise TypeError(f"Unsupported checkpoint state value: {type(item).__name__}")

    tree = normalize(value)
    payload = json.dumps(tree, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return {"algorithm": "sha256-full-local-state-v1", "sha256": hashlib.sha256(payload).hexdigest(), **counts}


def verify_checkpoint_state(expected_signature, actual, component):
    """Require exact local values, layouts, dtypes and scalar state after loading."""
    actual_signature = checkpoint_state_signature(actual)
    if actual_signature != expected_signature:
        raise RuntimeError(f"Checkpoint {component} state differs after loading")
    return actual_signature


def dynamic_resize_optimizer_status_path(local_path: str, rank: int) -> str:
    return os.path.join(local_path, f"{_DYNAMIC_RESIZE_OPTIMIZER_STATUS_PREFIX}_rank_{rank}.json")


def write_dynamic_resize_optimizer_restore_status(
    local_path: str,
    *,
    status: str,
    reason: str,
    rank: int,
    world_size: int,
    expected_optimizer_path: str,
    loaded_model_from_dynamic_full: bool,
) -> dict:
    source_optimizer_files = sorted(
        os.path.basename(path) for path in glob(os.path.join(local_path, "optim_world_size_*_rank_*.pt"))
    )
    manifest = {
        "manifest_version": 1,
        "status": str(status),
        "reason": str(reason),
        "rank": int(rank),
        "world_size": int(world_size),
        "expected_optimizer_path": expected_optimizer_path,
        "loaded_model_from_dynamic_full": bool(loaded_model_from_dynamic_full),
        "source_optimizer_files": source_optimizer_files,
        "source_optimizer_file_count": len(source_optimizer_files),
    }
    with open(dynamic_resize_optimizer_status_path(local_path, rank), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    return manifest


@dataclass
class FSDPConfig:
    """Configuration for FSDP checkpointing.

    Args:
        FSDP_version (int): Version of FSDP being used.
        world_size (int): Number of processes in the distributed training setup.
    """

    FSDP_version: int
    world_size: int


class FSDPCheckpointManager(BaseCheckpointManager):
    """
    Manage FSDP checkpointing in SPMD training.

    - Saves/loads per-rank sharded model & optimizer states
    - Persists full lr_scheduler and RNG state
    - Stores HF tokenizer/processor and model/config for unified restore

    Args:
        model (FSDP): Wrapped model instance.
        optimizer (Optimizer): Training optimizer.
        lr_scheduler (LRScheduler): Learning-rate scheduler.
        processing_class (PreTrainedTokenizer or ProcessorMixin, optional):
            Pre-/post-processing artifact handler.
        checkpoint_contents DictConfig: Configuration for checkpoint contents.
            - 'load': Components to load; must contain 'model'. Defaults to ['model', 'optimizer', 'extra'].
            - 'save': Components to save; must contain 'model'. Defaults to ['model', 'optimizer', 'extra'].
        trust_remote_code: Whether to trust_remote_code when loading the model configuration
    """

    def __init__(
        self,
        model: FSDP,
        optimizer: Optional[torch.optim.Optimizer] = None,
        lr_scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
        processing_class: PreTrainedTokenizer | ProcessorMixin = None,
        checkpoint_config: DictConfig = None,
        trust_remote_code: bool = False,
        process_group=None,
        **kwargs,
    ):
        if processing_class is None and "tokenizer" in kwargs:
            warnings.warn(
                "`tokenizer` is deprecated. use `processing_class` instead.", DeprecationWarning, stacklevel=2
            )
            processing_class = kwargs.pop("tokenizer")

        super().__init__(
            model,
            optimizer,
            lr_scheduler=lr_scheduler,
            processing_class=processing_class,
            checkpoint_config=checkpoint_config,
        )
        self.trust_remote_code = trust_remote_code
        self.process_group = process_group
        self.rank = torch.distributed.get_rank(group=process_group)
        self.world_size = torch.distributed.get_world_size(group=process_group)

    def _get_lora_train_meta(self, unwrap_model):
        peft_config = getattr(unwrap_model, "peft_config", None)
        if not peft_config:
            return None
        if isinstance(peft_config, dict):
            peft_config = peft_config.get("default") or next(iter(peft_config.values()), None)
        if peft_config is None:
            return None

        lora_rank = int(getattr(peft_config, "r", 0) or 0)
        if lora_rank <= 0:
            return None

        lora_alpha = int(getattr(peft_config, "lora_alpha", lora_rank) or 0)
        task_type = getattr(peft_config, "task_type", None) or "CAUSAL_LM"
        if hasattr(task_type, "value"):
            task_type = task_type.value

        return {"r": lora_rank, "lora_alpha": lora_alpha, "task_type": str(task_type)}

    def _save_lora_train_meta(self, local_path: str, unwrap_model):
        lora_train_meta = self._get_lora_train_meta(unwrap_model)
        if lora_train_meta is None:
            return None

        lora_meta_path = os.path.join(local_path, "lora_train_meta.json")
        with open(lora_meta_path, "w", encoding="utf-8") as f:
            json.dump(lora_train_meta, f, ensure_ascii=False, indent=4)
        log_with_rank(
            f"Saved LoRA rank/alpha metadata to {os.path.abspath(lora_meta_path)}",
            rank=self.rank,
            logger=logger,
            log_only_rank_0=True,
        )
        return lora_meta_path

    def _load_extra_state(self, local_path: str, verification=None) -> str | None:
        if not self.should_load_extra:
            return
        remote_extra_state_path = os.path.join(
            local_path, f"extra_state_world_size_{self.world_size}_rank_{self.rank}.pt"
        )
        if not os.path.exists(remote_extra_state_path):
            extra_candidates = sorted(glob(os.path.join(local_path, "extra_state_world_size_*_rank_0.pt")))
            if extra_candidates:
                remote_extra_state_path = extra_candidates[0]
        local_extra_state_path = copy_to_local(remote_extra_state_path)
        extra_state_dict = torch.load(local_extra_state_path, weights_only=False)
        expected_rng = (
            checkpoint_state_signature(extra_state_dict["rng"])
            if verification is not None and "rng" in extra_state_dict
            else None
        )
        expected_scheduler = (
            checkpoint_state_signature(extra_state_dict["lr_scheduler"]) if verification is not None else None
        )
        # recover random state
        if "rng" in extra_state_dict:
            # 'rng' may not exist for backward compatibility
            self.load_rng_state(extra_state_dict["rng"])
            log_with_rank(f"Loaded rng from {remote_extra_state_path}", rank=self.rank, logger=logger)

        lr_scheduler_state_dict = extra_state_dict["lr_scheduler"]
        if lr_scheduler_state_dict is not None and self.lr_scheduler is not None:
            self.lr_scheduler.load_state_dict(lr_scheduler_state_dict)
            log_with_rank(f"Loaded lr_scheduler from {remote_extra_state_path}", rank=self.rank, logger=logger)
        if verification is not None:
            if expected_rng is None or self.lr_scheduler is None or lr_scheduler_state_dict is None:
                raise RuntimeError("Strict checkpoint verification requires scheduler and RNG state")
            verification["lr_scheduler"] = verify_checkpoint_state(
                expected_scheduler, self.lr_scheduler.state_dict(), "lr_scheduler"
            )
            verification["rng"] = verify_checkpoint_state(expected_rng, self.get_rng_state(), "rng")
        return local_extra_state_path

    def load_replicated_state(self, local_path: str) -> None:
        """Restore scheduler and RNG after direct model transfer, retaining a fresh optimizer."""
        self._load_extra_state(local_path)
        torch.distributed.barrier(group=self.process_group)

    def load_checkpoint(self, local_path: str, hdfs_path: str = None, del_local_after_load=False):
        """
        Load an FSDP checkpoint for this rank.

        Downloads and loads:
          - model and optimizer shards
          - extra state dict (scheduler + RNG)

        Args:
            local_path: Directory with per-rank checkpoint files.
            hdfs_path: Unused (for API compatibility).
            del_local_after_load: Remove local files after loading.
        """
        if local_path is None:
            return
        verification = None
        verification_directory = os.environ.get("VERL_CHECKPOINT_VERIFY_DIR")
        if os.environ.get("VERL_CHECKPOINT_VERIFY") == "1":
            if (
                not all((self.should_load_model, self.should_load_optimizer, self.should_load_extra))
                or fsdp_version(self.model) != 2
                or not verification_directory
                or not os.path.isabs(verification_directory)
            ):
                raise ValueError("Strict checkpoint verification requires FSDP2, complete state and an absolute output")
            for component in ("model", "optim", "extra_state"):
                filename = os.path.join(local_path, f"{component}_world_size_{self.world_size}_rank_{self.rank}.pt")
                if not os.path.isfile(filename):
                    raise RuntimeError("Strict checkpoint verification requires matching per-rank shards: " + filename)
            verification = {}

        # check if the checkpoint_load_contents is valid
        if self.should_load_model:
            assert self.model is not None, "model must be provided when checkpoint_contents.load includes ['model']"
        if self.should_load_optimizer:
            assert self.optimizer is not None, (
                "optimizer must be provided when checkpoint_contents.load includes ['optimizer']"
            )

        # every rank download its own checkpoint
        state_dict_cfg = (
            ShardedStateDictConfig(offload_to_cpu=True if is_cuda_available else False)
            if self.should_load_model
            else None
        )
        optim_cfg = (
            ShardedOptimStateDictConfig(offload_to_cpu=True if is_cuda_available else False)
            if self.should_load_optimizer
            else None
        )
        with get_fsdp_state_ctx(self.model, StateDictType.SHARDED_STATE_DICT, state_dict_cfg, optim_cfg):
            loaded_model_from_dynamic_full = False
            if self.should_load_model:
                remote_model_path = os.path.join(local_path, f"model_world_size_{self.world_size}_rank_{self.rank}.pt")
                dynamic_full_model_path = os.path.join(local_path, _DYNAMIC_RESIZE_FULL_MODEL)
                if os.path.exists(remote_model_path):
                    local_model_path = copy_to_local(remote_model_path)
                    model_state_dict = torch.load(local_model_path, weights_only=False)
                    expected_model = checkpoint_state_signature(model_state_dict) if verification is not None else None
                    self.model.load_state_dict(model_state_dict)
                    log_with_rank(f"Loaded model from {remote_model_path}", rank=self.rank, logger=logger)
                elif os.path.exists(dynamic_full_model_path):
                    if verification is not None:
                        raise RuntimeError("Strict checkpoint verification cannot use a full-model fallback")
                    full_state_dict = torch.load(
                        copy_to_local(dynamic_full_model_path), map_location="cpu", weights_only=False
                    )
                    if fsdp_version(self.model) == 2:
                        fsdp2_load_full_state_dict(
                            self.model,
                            full_state_dict,
                            process_group=self.process_group,
                        )
                    elif fsdp_version(self.model) == 1 and self.world_size == 1:
                        self.model.load_state_dict(full_state_dict)
                    else:
                        raise RuntimeError(
                            "Dynamic resize full-model checkpoint fallback currently supports FSDP2, "
                            "or FSDP1 only when target world size is 1."
                        )
                    loaded_model_from_dynamic_full = True
                    log_with_rank(
                        f"Loaded dynamic resize full model from {dynamic_full_model_path}",
                        rank=self.rank,
                        logger=logger,
                    )
                else:
                    local_model_path = copy_to_local(remote_model_path)
                    model_state_dict = torch.load(local_model_path, weights_only=False)
                    expected_model = checkpoint_state_signature(model_state_dict) if verification is not None else None
                    self.model.load_state_dict(model_state_dict)
                    log_with_rank(f"Loaded model from {remote_model_path}", rank=self.rank, logger=logger)
                if verification is not None:
                    verification["model"] = verify_checkpoint_state(expected_model, self.model.state_dict(), "model")

            if self.should_load_optimizer:
                remote_optim_path = os.path.join(local_path, f"optim_world_size_{self.world_size}_rank_{self.rank}.pt")
                if os.path.exists(remote_optim_path):
                    local_optim_path = copy_to_local(remote_optim_path)
                    optimizer_state_dict = torch.load(local_optim_path, weights_only=False)
                    expected_optimizer = (
                        checkpoint_state_signature(optimizer_state_dict) if verification is not None else None
                    )
                    self.optimizer.load_state_dict(optimizer_state_dict)
                    log_with_rank(f"Loaded optimizer from {remote_optim_path}", rank=self.rank, logger=logger)
                elif loaded_model_from_dynamic_full:
                    write_dynamic_resize_optimizer_restore_status(
                        local_path,
                        status="skipped",
                        reason="missing_target_world_size_optimizer_shard_after_full_model_fallback",
                        rank=self.rank,
                        world_size=self.world_size,
                        expected_optimizer_path=remote_optim_path,
                        loaded_model_from_dynamic_full=True,
                    )
                    log_with_rank(
                        f"Skipped optimizer load for dynamic resize world-size change; "
                        f"missing {remote_optim_path}, keeping the freshly initialized optimizer",
                        rank=self.rank,
                        logger=logger,
                    )
                else:
                    local_optim_path = copy_to_local(remote_optim_path)
                    optimizer_state_dict = torch.load(local_optim_path, weights_only=False)
                    expected_optimizer = (
                        checkpoint_state_signature(optimizer_state_dict) if verification is not None else None
                    )
                    self.optimizer.load_state_dict(optimizer_state_dict)
                    log_with_rank(f"Loaded optimizer from {remote_optim_path}", rank=self.rank, logger=logger)
                if verification is not None:
                    verification["optimizer"] = verify_checkpoint_state(
                        expected_optimizer, self.optimizer.state_dict(), "optimizer"
                    )

        local_extra_state_path = (
            self._load_extra_state(local_path, verification=verification)
            if verification is not None
            else self._load_extra_state(local_path)
        )
        if verification is not None:
            from verl.utils.unified_trace import case_binding_from_environment

            os.makedirs(verification_directory, exist_ok=True)
            checkpoint_id = hashlib.sha256(os.path.abspath(local_path).encode()).hexdigest()
            record_path = os.path.join(verification_directory, f"checkpoint-load-{checkpoint_id}-{self.rank}.json")
            record = {
                "checkpoint": os.path.abspath(local_path),
                "rank": self.rank,
                "world_size": self.world_size,
                "status": "verified",
                "components": verification,
                "case_binding": case_binding_from_environment(),
            }
            with open(record_path, "x", encoding="utf-8") as stream:
                json.dump(record, stream, sort_keys=True, allow_nan=False)
                stream.write("\n")

        if self.rank == 0 and del_local_after_load:
            try:
                os.remove(local_model_path) if is_non_local(local_model_path) else None
                os.remove(local_optim_path) if is_non_local(local_optim_path) else None
                if local_extra_state_path is not None and is_non_local(local_extra_state_path):
                    os.remove(local_extra_state_path)
            except Exception as e:
                log_with_rank(
                    f"remove local resume ckpt file after loading failed, exception {e} will be ignored",
                    rank=self.rank,
                    logger=logger,
                )

        # wait for everyone to load checkpoints
        torch.distributed.barrier(group=self.process_group)

    def save_checkpoint(
        self,
        local_path: str,
        hdfs_path: str = None,
        global_step: int = 0,
        max_ckpt_to_keep=None,
        save_full_model_for_dynamic_resize: bool = False,
        transient: bool = False,
    ):
        """
        Save an FSDP checkpoint for this rank.

        Writes:
          - model & optimizer shard files
          - extra state dict (scheduler + RNG)
          - HF tokenizer/processor and model/config on rank 0
          - optional full HF model under 'huggingface/' if requested

        Rotates old checkpoints, keeping at most `max_ckpt_to_keep`.

        Args:
            local_path: Target directory for checkpoint files.
            hdfs_path: Unused (for API compatibility).
            global_step: Current training step (used for bookkeeping).
            max_ckpt_to_keep: Number of recent checkpoints to retain.
            save_full_model_for_dynamic_resize: Also write the rank-0 full model
                used by the dynamic-resize rebuild path.
            transient: Save a scratch checkpoint without retention bookkeeping.
                It never registers as a resumable checkpoint and never deletes a
                previously saved checkpoint.
        """
        if local_path is None:
            return

        if not transient:
            # record the previous global step for normal resumable saves only
            self.previous_global_step = global_step

        if self.rank == 0 and not transient:
            self.ensure_checkpoint_capacity(max_ckpt_to_keep)

        local_path = local_mkdir_safe(local_path)
        torch.distributed.barrier(group=self.process_group)

        # check if the checkpoint_save_contents is valid
        if self.should_save_model:
            assert self.model is not None, "model must be provided when checkpoint_contents.save includes ['model']"
        if self.should_save_optimizer:
            assert self.optimizer is not None, (
                "optimizer must be provided when checkpoint_contents.save includes ['optimizer']"
            )

        # every rank will save its own model and optim shard
        state_dict_cfg = ShardedStateDictConfig(offload_to_cpu=True if is_cuda_available else False)
        optim_cfg = ShardedOptimStateDictConfig(offload_to_cpu=True if is_cuda_available else False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with get_fsdp_state_ctx(self.model, StateDictType.SHARDED_STATE_DICT, state_dict_cfg, optim_cfg):
                model_path = os.path.join(local_path, f"model_world_size_{self.world_size}_rank_{self.rank}.pt")
                optim_path = os.path.join(local_path, f"optim_world_size_{self.world_size}_rank_{self.rank}.pt")
                extra_path = os.path.join(local_path, f"extra_state_world_size_{self.world_size}_rank_{self.rank}.pt")

                if self.should_save_model:
                    model_state_dict = self.model.state_dict()
                    torch.save(model_state_dict, model_path)
                    log_with_rank(f"Saved model to {os.path.abspath(model_path)}", rank=self.rank, logger=logger)

                if self.should_save_optimizer:
                    optimizer_state_dict = self.optimizer.state_dict()
                    torch.save(optimizer_state_dict, optim_path)
                    log_with_rank(f"Saved optim to {os.path.abspath(optim_path)}", rank=self.rank, logger=logger)

                if self.should_save_extra:
                    lr_scheduler_state_dict = self.lr_scheduler.state_dict() if self.lr_scheduler is not None else None
                    extra_state_dict = {
                        "lr_scheduler": lr_scheduler_state_dict,
                        "rng": self.get_rng_state(),
                    }
                    torch.save(extra_state_dict, extra_path)
                    log_with_rank(f"Saved extra_state to {os.path.abspath(extra_path)}", rank=self.rank, logger=logger)

        if self.rank == 0:
            # Save HF tokenizer/processor and model config on rank 0 to huggingface/ directory, no matter whether
            # huggingface model is requested to be saved or not.

            if fsdp_version(self.model) == 1:
                unwrap_model = self.model._fsdp_wrapped_module
            else:
                unwrap_model = self.model

            hf_config_tokenizer_path = os.path.join(local_path, "huggingface")
            local_mkdir_safe(hf_config_tokenizer_path)
            model_config = unwrap_model.config
            generation_config = None
            if unwrap_model.can_generate() and hasattr(model_config, "name_or_path") and model_config.name_or_path:
                try:
                    # Some model's name_or_path is empty if not initialized from pretrained,
                    # in this cases, we don't save generation config.
                    generation_config = GenerationConfig.from_pretrained(model_config.name_or_path)
                    generation_config.save_pretrained(hf_config_tokenizer_path)
                except Exception:
                    # if the generation config isn't available, we don't save it
                    pass

            if hasattr(model_config, "auto_map") and None in model_config.auto_map:
                model_config.auto_map = {k: v for k, v in model_config.auto_map.items() if k is not None}

            model_config.save_pretrained(hf_config_tokenizer_path)
            if self.processing_class is not None:
                self.processing_class.save_pretrained(hf_config_tokenizer_path)
            log_with_rank(
                f"Saved model config and tokenizer class to {os.path.abspath(hf_config_tokenizer_path)}",
                rank=self.rank,
                logger=logger,
                log_only_rank_0=True,
            )

            # If we have a custom model, we copy the file defining it in the folder and set the attributes so it can be
            # loaded from the Hub.
            if hasattr(model_config, "auto_map"):
                custom_object_save(unwrap_model, hf_config_tokenizer_path, config=model_config)

            # Also save runtime FSDP config
            fsdp_config_path = os.path.join(local_path, "fsdp_config.json")
            fsdp_config = FSDPConfig(
                FSDP_version=fsdp_version(self.model),
                world_size=self.world_size,
            )
            with open(fsdp_config_path, "w") as f:
                json.dump(asdict(fsdp_config), f, indent=4)
            self._save_lora_train_meta(local_path, unwrap_model)

        if save_full_model_for_dynamic_resize:
            full_state_dict = get_fsdp_full_state_dict(self.model, offload_to_cpu=True, rank0_only=True)
            if self.rank == 0:
                dynamic_full_model_path = os.path.join(local_path, _DYNAMIC_RESIZE_FULL_MODEL)
                torch.save(full_state_dict, dynamic_full_model_path)
                log_with_rank(
                    f"Saved dynamic resize full model to {os.path.abspath(dynamic_full_model_path)}",
                    rank=self.rank,
                    logger=logger,
                    log_only_rank_0=True,
                )
                del full_state_dict
            torch.distributed.barrier(group=self.process_group)

        # wait for everyone to dump to local
        torch.distributed.barrier(group=self.process_group)

        if self.should_save_hf_model:
            # Only rank 0 will save hf model and,
            # offload to cpu to save LLMs which may be too large to fit in one GPU
            state_dict = get_fsdp_full_state_dict(self.model, offload_to_cpu=True, rank0_only=True)

            if self.rank == 0:
                hf_local_path = os.path.join(local_path, "huggingface")
                os.makedirs(hf_local_path, exist_ok=True)

                if "ForTokenClassification" in model_config.architectures[0]:
                    from transformers import AutoModelForTokenClassification

                    auto_model_cls = AutoModelForTokenClassification
                elif "ForCausalLM" in model_config.architectures[0]:
                    from transformers import AutoModelForCausalLM

                    auto_model_cls = AutoModelForCausalLM
                elif "ForConditionalGeneration" in model_config.architectures[0]:
                    auto_model_cls = get_auto_model_for_vision2seq()
                else:
                    raise NotImplementedError(f"Unknown architecture {model_config['architectures']}")

                with init_empty_weights():
                    save_model = auto_model_cls.from_config(
                        model_config, torch_dtype=torch.bfloat16, trust_remote_code=self.trust_remote_code
                    )

                save_model.to_empty(device="cpu")

                if save_model.can_generate():
                    if generation_config is not None:
                        save_model.generation_config = generation_config
                    else:
                        print(
                            f"Warning: {self.__class__.__name__}.save_checkpoint: Generation config file not found "
                            f"in, using a generation config created from the model config when saving hf_model."
                        )

                drop_tied_target_keys(state_dict, save_model, model_config)

                save_model.save_pretrained(hf_local_path, state_dict=state_dict)
                log_with_rank(
                    f"Saved hf_model to {os.path.abspath(hf_local_path)}",
                    rank=self.rank,
                    logger=logger,
                    log_only_rank_0=True,
                )
                del state_dict
                del save_model

            # wait for rank0 to dump hf_model to local
            torch.distributed.barrier(group=self.process_group)

        if self.rank == 0 and not transient:
            self.register_checkpoint(local_path, max_ckpt_to_keep)
