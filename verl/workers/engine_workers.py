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
import functools
import logging
import os
import shutil
from contextlib import nullcontext
from copy import deepcopy
from functools import partial
from itertools import chain
from typing import Optional

import psutil
import torch
from codetiming import Timer
from omegaconf import DictConfig, open_dict
from tensordict import NonTensorData, TensorDict
from torch.distributed.device_mesh import init_device_mesh

from verl.checkpoint_engine import CheckpointEngineRegistry
from verl.checkpoint_engine.weight_sync import (
    WeightSyncManifest,
    apply_received_weights,
    record_sync_event,
    record_sync_failure,
)
from verl.single_controller.base import Worker
from verl.single_controller.base.decorator import Dispatch, make_nd_compute_dataproto_dispatch_fn, register
from verl.trainer.distillation import distillation_ppo_loss, is_distillation_enabled
from verl.utils import tensordict_utils as tu
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.device import get_device_id, get_device_name, get_torch_device, set_expandable_segments
from verl.utils.distributed import (
    clear_dtensor_dispatch_caches,
    initialize_global_process_group_ray,
    set_numa_affinity,
)
from verl.utils.flops_counter import FlopsCounter
from verl.utils.import_utils import import_external_libs
from verl.utils.memory_utils import aggressive_empty_cache
from verl.utils.metric.utils import Metric
from verl.utils.profiler import DistProfiler, DistProfilerExtension, ProfilerConfig, log_gpu_memory_usage
from verl.utils.py_functional import append_to_dict
from verl.utils.tensordict_utils import maybe_fix_3d_position_ids
from verl.utils.torch_functional import allgather_dict_into_dict
from verl.workers.config import (
    ActorConfig,
    DistillationConfig,
    HFModelConfig,
    MtpConfig,
    RolloutConfig,
    TrainingWorkerConfig,
)
from verl.workers.rollout.base import BaseRollout, get_rollout_class
from verl.workers.utils.losses import ppo_loss

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def _available_host_memory_bytes() -> int | None:
    try:
        return int(psutil.virtual_memory().available)
    except Exception:
        return None


def _available_disk_bytes(path: str | None = None) -> int | None:
    try:
        target = os.path.abspath(path or "/tmp")
        while not os.path.exists(target):
            parent = os.path.dirname(target)
            if parent == target:
                target = "/"
                break
            target = parent
        return int(shutil.disk_usage(target).free)
    except Exception:
        return None


def _available_device_memory_bytes() -> int | None:
    try:
        device_module = get_torch_device()
        if not getattr(device_module, "is_available", lambda: False)():
            return None
        if not hasattr(device_module, "mem_get_info"):
            return None
        free_bytes, _ = device_module.mem_get_info()
        return int(free_bytes)
    except Exception:
        return None


def _with_routing_replay_flag(enabled: bool):
    """Decorator to set 'enable_routing_replay' flag on the data TensorDict."""

    def decorator(func):
        @functools.wraps(func)
        def wrapper(self, data: TensorDict, *args, **kwargs):
            if self.enable_routing_replay:
                tu.assign_non_tensor_data(data, "enable_routing_replay", enabled)
            return func(self, data, *args, **kwargs)

        return wrapper

    return decorator


class TrainingWorker(Worker, DistProfilerExtension):
    """
    TrainingWorker provides a Tinker-like API (https://thinkingmachines.ai/tinker/) as a RayWorkerGroup
    to a single controller. Currently, we only provide more coarse grained APIs,
    and do not provide exact APIs as Tinker does. But this can be added in the future.
    """

    def __init__(self, config: TrainingWorkerConfig):
        Worker.__init__(self)

        from verl.workers.engine import BaseEngine, EngineRegistry

        initialize_global_process_group_ray(timeout_second=None)

        set_numa_affinity()

        self.config = config
        self.model_config = self.config.model_config
        self.engine_config = self.config.engine_config
        self.optimizer_config = self.config.optimizer_config
        self.checkpoint_config = self.config.checkpoint_config
        self.device_name = get_device_name()

        if self.engine_config is None:
            assert self.optimizer_config is None
            if self.config.auto_select_engine_optim_fn is None:
                raise ValueError(
                    "engine_config is not provided and auto_select_engine_optim_fn is not set. "
                    "Cannot determine engine backend."
                )
            # Support automatically select engine backend given model config
            self.engine_config, self.optimizer_config = self.config.auto_select_engine_optim_fn(
                self.model_config, self.device_name
            )

        # we use the one defined in model
        # TODO: this is not elegant and should refactor later
        self.engine_config.use_remove_padding = self.model_config.get("use_remove_padding", False)
        self.engine_config.use_fused_kernels = self.model_config.get("use_fused_kernels", False)

        self.profiler_config = self.config.profiler_config
        if self.profiler_config is not None:
            self.profiler_tool_config = self.profiler_config.tool_config.get(self.profiler_config.tool, {})
        else:
            self.profiler_tool_config = None

        DistProfilerExtension.__init__(
            self, DistProfiler(rank=self.rank, config=self.profiler_config, tool_config=self.profiler_tool_config)
        )

        self.model_config.model_type = self.config.model_type
        self.engine: BaseEngine = EngineRegistry.new(
            model_type=self.config.model_type,
            backend=self.engine_config.strategy,
            model_config=self.model_config,
            engine_config=self.engine_config,
            optimizer_config=self.optimizer_config,
            checkpoint_config=self.checkpoint_config,
        )

        # build dispatch info
        self._register_dispatch_collect_info(
            mesh_name="train",
            dp_rank=self.engine.get_data_parallel_rank(),
            is_collect=self.engine.is_mp_src_rank_with_outputs(),
        )

        if hasattr(self.model_config, "hf_config"):
            self.flops_counter = FlopsCounter(self.model_config.hf_config)
        else:
            self.flops_counter = None

        self.loss_fn = None

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def to(self, device, model=True, optimizer=True, grad=True):
        """Manual control of load/offload"""
        assert device in ["cpu", "device"]

        if device == "device":
            device = get_device_name()

        self.engine.to(device=device, model=model, optimizer=optimizer, grad=grad)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def get_resize_resource_snapshot(self, staging_path: str | None = None) -> dict[str, int | None]:
        """Return local free-memory counters used by dynamic resize budget gates."""
        return {
            "host_free_bytes": _available_host_memory_bytes(),
            "disk_free_bytes": _available_disk_bytes(staging_path),
            "gpu_free_bytes": _available_device_memory_bytes(),
        }

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def stage_optimizer_for_dynamic_resize(self, stage_dir: str, handoff_config: dict) -> dict[str, float | str | int]:
        """Stage this rank's optimizer state for dynamic resize handoff."""
        from verl.experimental.one_step_off_policy.staging_backend import (
            HostStagingConfig,
            save_paged_optimizer_state_dict,
        )

        cfg = HostStagingConfig.from_dict(handoff_config)
        rank = int(torch.distributed.get_rank()) if torch.distributed.is_initialized() else 0
        metrics: dict[str, float | str | int] = {
            "rank": rank,
            "status": "skipped",
            "reason": "",
            "page_count": 0,
            "total_bytes": 0,
        }
        if not cfg.enable:
            metrics["reason"] = "handoff_disabled"
            return metrics
        if not cfg.stage_optimizer:
            metrics["reason"] = "stage_optimizer_disabled"
            return metrics

        optimizer = getattr(self.engine, "optimizer", None)
        if optimizer is None:
            metrics.update({"status": "unavailable", "reason": "optimizer_unavailable"})
            return metrics

        page_bytes = max(int(cfg.chunk_mb), 1) * 1024 * 1024
        prefix = f"optim_state_rank_{rank}"
        manifest = save_paged_optimizer_state_dict(stage_dir, prefix, optimizer.state_dict(), page_bytes)
        metrics.update(
            {
                "status": "staged",
                "reason": "",
                "page_count": int(manifest.get("page_count", 0) or 0),
                "total_bytes": int(manifest.get("total_bytes", 0) or 0),
            }
        )
        return metrics

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def set_loss_fn(self, loss_fn):
        self.loss_fn = loss_fn

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def reset(self):
        """
        Reset the model engine to the initial state. If the engine is not initialized,
        we initialize it. Otherwise, reload ckpt and reset states
        """
        self.engine.initialize()

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def reset_on(self, ranks: list[int]) -> bool:
        """Create the engine subgroup ``ranks`` on every physical worker and build the runtime only on its
        members, so a shared-pool job starts with the training state already on its initial ranks."""
        is_member = self.prepare_process_group(ranks)
        if is_member:
            self.engine.initialize()
        return is_member

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def shutdown_runtime(self):
        """Release the engine runtime while keeping this worker object alive."""
        self.engine.shutdown()

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def prepare_process_group(self, ranks: list[int]):
        """Create an engine subgroup on every physical worker.

        ``new_group`` must be called in the same order by every member of the
        existing global group, including ranks that are not in ``ranks``.
        """
        # The previous runtime may have issued collectives on WORLD. Ensure
        # every physical worker has reached this transition before creating a
        # new communicator in a deterministic order.
        torch.distributed.barrier()
        process_group = torch.distributed.new_group(ranks=ranks)
        is_member = torch.distributed.get_rank() in ranks
        self.engine.set_process_group(process_group if is_member else None)
        if is_member:
            self._replace_dispatch_collect_info(
                "train",
                {"train": self.engine.get_data_parallel_rank()},
                {"train": self.engine.is_mp_src_rank_with_outputs()},
            )
        return is_member

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def destroy_process_group(self):
        """Destroy the engine subgroup after all engine collectives quiesce."""
        torch.distributed.barrier()
        process_group = getattr(self.engine, "process_group", None)
        if process_group is not None:
            torch.distributed.destroy_process_group(process_group)
        self.engine.set_process_group(None)
        # Clear on every rank (member or not): a later cycle may recreate a content-identical mesh and
        # hit cached specs referencing the group destroyed here.
        clear_dtensor_dispatch_caches()
        torch.distributed.barrier()

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def reinitialize_runtime(self):
        """Recreate model/optimizer state on the existing engine shell."""
        self.engine.initialize()

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def check_gpu_direct_resize_supported(self):
        """Raise early (at trainer init) if this engine cannot do shard-to-shard resize."""
        self.engine.check_gpu_direct_resize_supported()

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def resize_runtime(self, old_ranks: list[int], new_ranks: list[int], low_memory: bool = False) -> dict:
        """GPU-direct topology change on every physical worker.

        Builds the runtime for ``new_ranks`` next to the live one (no checkpoint read), moves parameters,
        optimizer state, buffers and scheduler shard-to-shard over NCCL, then retires the old runtime and
        subgroup.  Ranks leaving the training group only send; ranks joining only receive.  Any failure
        raises: there is no checkpoint fallback.
        """
        # Imported here so that workers of recipes that never resize do not load the FSDP2 resize module.
        from verl.utils.fsdp_resize import inject_resize_precheck_failure, raise_if_any_failed

        rank = torch.distributed.get_rank()
        in_old, in_new = rank in old_ranks, rank in new_ranks
        transfer_ranks = sorted(set(old_ranks) | set(new_ranks))
        old_process_group = getattr(self.engine, "process_group", None)

        # Every rank must create the groups in the same order (new_group is collective on WORLD).
        torch.distributed.barrier()
        new_process_group = torch.distributed.new_group(ranks=new_ranks)
        transfer_group = torch.distributed.new_group(ranks=transfer_ranks)

        stats: dict = {"rank": rank, "status": "non_member"}
        device_module = get_torch_device()
        device_module.reset_peak_memory_stats()
        device = torch.device(get_device_name(), get_device_id())
        try:
            if in_old or in_new:
                # Rank-local preconditions are agreed group-wide *before* the target build, whose first
                # collective runs on the new group: a rank that bails out early must not leave the others
                # waiting in that collective (NCCL communicator setup has no watchdog).
                error = None
                if in_new:
                    try:
                        self.engine.check_gpu_direct_resize_supported()
                        inject_resize_precheck_failure(old_ranks, new_ranks, rank)
                    except Exception as exc:  # noqa: BLE001
                        error = f"rank {rank}: {type(exc).__name__}: {exc}"
                raise_if_any_failed(error, transfer_group, device)
                # Build the target on every joining rank (failures here are deterministic across ranks or
                # happen after the new-group barrier), then agree again before the transfer starts.
                error = None
                if in_new:
                    try:
                        self.engine.prepare_resize_target(new_process_group, low_memory=low_memory)
                    except Exception as exc:  # noqa: BLE001
                        error = f"rank {rank}: {type(exc).__name__}: {exc}"
                raise_if_any_failed(error, transfer_group, device)
                stats.update(
                    self.engine.transfer_resize_state(old_ranks, new_ranks, transfer_group, low_memory=low_memory)
                )
                stats["status"] = "member" if in_new else "sender"
        except BaseException as error:
            try:
                self.engine.abort_resize()
            except BaseException as cleanup_error:
                try:
                    if hasattr(error, "add_note"):
                        error.add_note(f"Resize target cleanup also failed: {cleanup_error!r}")
                    logger.error("Resize target cleanup failed while preserving the original error: %r", cleanup_error)
                except BaseException:
                    pass
            raise
        # Peak while old and new runtimes coexist; the main sizing constraint for larger models.
        stats["peak_alloc_bytes"] = int(device_module.max_memory_allocated())
        self.engine.commit_resize()

        if in_old and old_process_group is not None:
            torch.distributed.destroy_process_group(old_process_group)
        if rank in transfer_ranks:
            torch.distributed.destroy_process_group(transfer_group)
        if not in_new:  # members already carry the new group from commit_resize
            self.engine.set_process_group(None)
        # Content-identical meshes recreated later would otherwise hit cached specs of the dead groups.
        clear_dtensor_dispatch_caches()
        if in_new:
            self._replace_dispatch_collect_info(
                "train",
                {"train": self.engine.get_data_parallel_rank()},
                {"train": self.engine.is_mp_src_rank_with_outputs()},
            )
        torch.distributed.barrier()
        return stats

    def _postprocess_output(self, output, *, global_token_num, delta_time, forward_only, images_seqlens):
        """

        Args:
            output: a dictionary containing loss, model_outputs and metrics

        Returns:

        """

        metrics: dict = output.pop("metrics")
        # perform all gather in dp group to ensure that it's correct.
        # Here each metric in metrics can be a list (micro-batch metrics) or a singleton
        # we should always sum the loss of each micro-batch as we scale by global_bsz/global_token
        loss = torch.sum(torch.tensor(output.pop("loss"), device=self.device_name))
        dp_group = self.engine.get_data_parallel_group()
        if dp_group is not None:
            torch.distributed.all_reduce(loss, op=torch.distributed.ReduceOp.AVG, group=dp_group)
        loss = loss.item()

        # For grad_norm, we do not perform all reduce because it is already been done when clipping grad
        grad_norm = metrics.pop("grad_norm", None)
        if isinstance(grad_norm, torch.Tensor):
            grad_norm = grad_norm.detach().item()
        lr = metrics.pop("lr", None)

        # For other metrics, we perform all gather in dp group (only if DP > 1)
        if dp_group is not None:
            final_metrics = allgather_dict_into_dict(data=metrics, group=dp_group)
        else:
            final_metrics = metrics
        final_metrics["loss"] = loss
        if grad_norm is not None:
            final_metrics["grad_norm"] = grad_norm
        if lr is not None:
            final_metrics["lr"] = lr

        # log memory
        final_metrics["perf/max_memory_allocated_gb"] = get_torch_device().max_memory_allocated() / (1024**3)
        final_metrics["perf/max_memory_reserved_gb"] = get_torch_device().max_memory_reserved() / (1024**3)
        final_metrics["perf/cpu_memory_used_gb"] = psutil.virtual_memory().used / (1024**3)

        # TODO: confirm the mtp loss IS same across dp
        for k, v in final_metrics.items():
            if k.startswith("mtp_losses"):
                flatten_v = [sublist[0] for sublist in v]  # sublist should be single element
                final_metrics[k] = sum(flatten_v) / len(flatten_v)
        # compute mfu
        if global_token_num is not None and self.flops_counter is not None:
            estimated_flops, promised_flops = self.flops_counter.estimate_flops(
                global_token_num, delta_time, images_seqlens=images_seqlens
            )
            final_metrics["mfu"] = estimated_flops / promised_flops / torch.distributed.get_world_size()
            if forward_only:
                final_metrics["mfu"] /= 3.0
        # model outputs
        model_output = output.pop("model_output", {})
        # We only return final_metrics
        final_output = tu.get_tensordict(tensor_dict=model_output, non_tensor_dict={"metrics": final_metrics})
        return final_output

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="train"), blocking=False)
    def train_mini_batch(self, data: TensorDict) -> TensorDict:
        """Split a batch into N mini-batches run for multiple epochs

        Args:
            data:

        Returns:

        """
        maybe_fix_3d_position_ids(data)
        batch_size_per_dp = data.shape[0]
        disable_auto_offload = tu.pop(data, key="disable_auto_offload", default=False)
        mini_batch_size = tu.pop(data, key="mini_batch_size", default=None)
        num_mini_batch = tu.pop(data, key="num_mini_batch", default=None)
        epochs = tu.pop(data, key="epochs", default=1)
        seed = tu.pop(data, key="seed", default=42)
        dataloader_kwargs = tu.pop(data, key="dataloader_kwargs", default={})

        assert mini_batch_size is not None or num_mini_batch is not None

        if mini_batch_size is None:
            assert batch_size_per_dp % num_mini_batch == 0, f"Got {batch_size_per_dp=} and {num_mini_batch=}"
            mini_batch_size_per_gpu = batch_size_per_dp // num_mini_batch
        else:
            assert mini_batch_size % self.engine.get_data_parallel_size() == 0, (
                f"Got {mini_batch_size=} and {self.engine.get_data_parallel_size()=}"
            )
            mini_batch_size_per_gpu = mini_batch_size // self.engine.get_data_parallel_size()

        # make iterator
        dataloader = tu.make_iterator(
            data,
            mini_batch_size=mini_batch_size_per_gpu,
            epochs=epochs,
            seed=seed + self.engine.get_data_parallel_rank(),
            dataloader_kwargs=dataloader_kwargs,
        )

        with (
            self.engine.train_mode(disable_auto_offload=disable_auto_offload),
            Timer(name="train_batch", logger=None),
        ):
            # update
            output_lst = []
            total_num_iterations = data.shape[0] // mini_batch_size_per_gpu * epochs

            for batch_idx, mini_batch_td in enumerate(dataloader):
                maybe_fix_3d_position_ids(mini_batch_td)
                # add global token num
                if "input_ids" in mini_batch_td:
                    global_token_num = mini_batch_td["input_ids"].offsets().diff().tolist()  # (total_nnz,)
                    # allgather from dp rank
                    global_token_num_output = [None] * torch.distributed.get_world_size(
                        self.engine.get_data_parallel_group()
                    )
                    torch.distributed.all_gather_object(
                        global_token_num_output, global_token_num, self.engine.get_data_parallel_group()
                    )
                    global_token_num = [x for xs in global_token_num_output for x in xs]
                else:
                    global_token_num = None

                tu.assign_non_tensor(
                    mini_batch_td,
                    global_token_num=NonTensorData(global_token_num),
                    update_lr_scheduler=batch_idx == total_num_iterations - 1,
                    disable_auto_offload=True,
                )
                actor_output = self.train_batch(mini_batch_td)
                output_lst.append(actor_output)

            if self.engine.is_mp_src_rank_with_outputs():
                actor_output = [tu.get(output, "metrics") for output in output_lst]
                metrics = {}
                for output in actor_output:
                    for key, val in output.items():
                        # flattn dp and micro batch
                        if isinstance(val, list):
                            output[key] = (
                                Metric.aggregate_dp(val)
                                if isinstance(val[0], Metric)
                                else list(chain.from_iterable(val))
                            )
                    append_to_dict(metrics, output)

                output = tu.get_tensordict(tensor_dict={}, non_tensor_dict={"metrics": metrics}).cpu()
            else:
                output = None
        return output

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="train"), blocking=False)
    @DistProfiler.annotate(color="red", role="train_batch")
    def train_batch(self, data: TensorDict) -> TensorDict:
        assert self.loss_fn is not None, "loss function can't be None when calling train_batch"
        assert not self.engine_config.forward_only, "Can't run `train_batch` when forward_only is in the engine config."
        # global_token_num should be a list of number of tokens of each seq in this batch
        global_token_num = tu.get(data, key="global_token_num")
        disable_auto_offload = tu.get(data, key="disable_auto_offload", default=False)
        images_seqlens = tu.get(data, key="images_seqlens", default=None)

        # inject engineering parameters if not specified
        default_keys = dict(
            use_remove_padding=self.model_config.get("use_remove_padding", False),
            use_dynamic_bsz=self.engine_config.use_dynamic_bsz,
            max_token_len_per_gpu=self.engine_config.max_token_len_per_gpu,
            micro_batch_size_per_gpu=self.engine_config.micro_batch_size_per_gpu,
            use_fused_kernels=self.engine_config.use_fused_kernels,
        )

        for key, val in default_keys.items():
            if key not in data.keys():
                tu.assign_non_tensor(data, **{key: val})

        with (
            self.engine.train_mode(disable_auto_offload=disable_auto_offload),
            Timer(name="train_batch", logger=None) as timer,
        ):
            output = self.engine.train_batch(data, loss_function=self.loss_fn)
            # containing loss, model_output and metrics
            # for training, we only care about loss and metrics
        delta_time = timer.last

        update_lr_scheduler = tu.get(data, key="update_lr_scheduler", default=False)
        # update lr scheduler
        if update_lr_scheduler:
            lr = self.engine.lr_scheduler_step()
        else:
            lr = None

        if self.engine.is_mp_src_rank_with_outputs():
            # we don't need model_output in training. Maybe we change out mind later
            output.pop("model_output")
            if lr is not None:
                output["metrics"]["lr"] = lr
            final_output = self._postprocess_output(
                output,
                global_token_num=global_token_num,
                delta_time=delta_time,
                forward_only=False,
                images_seqlens=images_seqlens,
            ).cpu()
        else:
            final_output = None

        return final_output

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="train"), blocking=False)
    def infer_batch(self, data: TensorDict) -> TensorDict:
        # add mfu calculator
        global_token_num = tu.get(data, key="global_token_num")
        compute_loss = tu.get(data, key="compute_loss", default=True)
        disable_auto_offload = tu.get(data, key="disable_auto_offload", default=False)
        no_lora_adapter = tu.pop(data, key="no_lora_adapter", default=False)
        images_seqlens = tu.get(data, key="images_seqlens", default=None)

        default_keys = dict(
            use_remove_padding=self.model_config.get("use_remove_padding", False),
            use_dynamic_bsz=self.engine_config.use_dynamic_bsz,
            max_token_len_per_gpu=self.engine_config.infer_max_token_len_per_gpu,
            micro_batch_size_per_gpu=self.engine_config.infer_micro_batch_size_per_gpu,
            use_fused_kernels=self.engine_config.use_fused_kernels,
        )

        for key, val in default_keys.items():
            if key not in data.keys():
                tu.assign_non_tensor(data, **{key: val})

        # for sft training, we need to compute loss in eval
        loss_function = self.loss_fn if compute_loss else None

        with (
            self.engine.eval_mode(disable_auto_offload=disable_auto_offload),
            Timer(name="eval_batch", logger=None) as timer,
        ):
            adapter_ctx = self.engine.disable_adapter() if no_lora_adapter else nullcontext()
            with adapter_ctx:
                output = self.engine.infer_batch(data, loss_function=loss_function)
        delta_time = timer.last

        if self.engine.is_mp_src_rank_with_outputs():
            final_output = self._postprocess_output(
                output,
                global_token_num=global_token_num,
                delta_time=delta_time,
                forward_only=True,
                images_seqlens=images_seqlens,
            ).cpu()
        else:
            final_output = None

        return final_output

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_checkpoint(
        self,
        local_path,
        hdfs_path=None,
        global_step=0,
        max_ckpt_to_keep=None,
        save_full_model_for_dynamic_resize=False,
        transient=False,
    ):
        return self.engine.save_checkpoint(
            local_path,
            hdfs_path,
            global_step,
            max_ckpt_to_keep,
            save_full_model_for_dynamic_resize=save_full_model_for_dynamic_resize,
            **({"transient": True} if transient else {}),
        )

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_checkpoint(self, local_path, hdfs_path=None, del_local_after_load=False):
        return self.engine.load_checkpoint(local_path, hdfs_path, del_local_after_load)


class ActorRolloutRefWorker(Worker, DistProfilerExtension):
    """Hybrid worker that includes actor model, rollout and optional ref model.
    For standalone actor or rollout, use ActorWorker or BaseRollout respectively.

    NOTE: ActorRolloutRefWorker no longer support spmd mode and run native server mode.
    """

    actor_worker_cls = TrainingWorker
    ref_worker_cls = TrainingWorker

    def __init__(
        self, config: DictConfig, role: str, distillation_config: Optional[DistillationConfig] = None, **kwargs
    ):
        Worker.__init__(self)
        self.config = config
        self.distillation_config = distillation_config
        self.distillation_enabled = is_distillation_enabled(distillation_config)
        self.role = role
        self.actor: TrainingWorker | None = None
        self.ref: TrainingWorker | None = None
        self.rollout: BaseRollout = None
        assert self.role in ["actor", "rollout", "ref", "actor_rollout", "actor_rollout_ref"]
        self._is_actor = self.role in ["actor", "actor_rollout", "actor_rollout_ref"]
        self._is_rollout = self.role in ["rollout", "actor_rollout", "actor_rollout_ref"]
        self._is_ref = self.role in ["ref", "actor_rollout_ref"]

        if self._is_actor:
            omega_profiler_config = config.actor.get("profiler", {})
        elif self._is_rollout:
            # NOTE: In colocation mode, rollout config may not take effect (follow the actor config)
            # This is for extendability in AsyncRL cases
            omega_profiler_config = config.rollout.get("profiler", {})
        else:
            omega_profiler_config = config.ref.get("profiler", {})

        profiler_config = omega_conf_to_dataclass(omega_profiler_config, dataclass_type=ProfilerConfig)
        if omega_profiler_config.get("tool", None) in ["npu", "nsys", "torch", "torch_memory", "precision_debugger"]:
            tool_config = omega_conf_to_dataclass(
                omega_profiler_config.get("tool_config", {}).get(omega_profiler_config.get("tool"))
            )
        else:
            tool_config = None

        # Router replay is supported on the megatron engine and on the veomni
        # engine. Both expose `router_replay` on their per-strategy engine
        # config (the field lives on the shared `EngineConfig` base).
        actor_strategy = self.config.actor.strategy
        if actor_strategy == "megatron":
            rr_mode = self.config.actor.megatron.router_replay.mode
        elif actor_strategy == "veomni":
            rr_mode = self.config.actor.veomni.router_replay.mode
        else:
            rr_mode = "disabled"
        self.enable_routing_replay = rr_mode != "disabled"

        DistProfilerExtension.__init__(
            self, DistProfiler(rank=self.rank, config=profiler_config, tool_config=tool_config)
        )

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def set_loss_fn(self, loss_fn):
        self.actor.set_loss_fn(loss_fn=loss_fn)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def to(self, device, model=True, optimizer=True, grad=True):
        """Manual control of load/offload"""
        self.actor.to(device=device, model=model, optimizer=optimizer, grad=grad)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def shutdown_actor_runtime(self):
        """Release actor engine state without destroying this hybrid worker."""
        if self.actor is not None:
            self.actor.shutdown_runtime()
        if self.ref is not None:
            self.ref.shutdown_runtime()

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def reinitialize_actor_runtime(self):
        """Recreate actor engine state on this hybrid worker."""
        if self.actor is not None:
            self.actor.reinitialize_runtime()
            dispatch_collect = self.actor.get_dispatch_collect()
            self._replace_dispatch_collect_info("actor", **dispatch_collect)
        if self.ref is not None:
            self.ref.reinitialize_runtime()
            dispatch_collect = self.ref.get_dispatch_collect()
            self._replace_dispatch_collect_info("ref", **dispatch_collect)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def prepare_actor_process_group(self, ranks: list[int]):
        """Create the actor subgroup on every hybrid worker."""
        is_member = False
        if self.actor is not None:
            is_member = self.actor.prepare_process_group(ranks)
        if self.ref is not None:
            self.ref.prepare_process_group(ranks)
        return is_member

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def destroy_actor_process_group(self):
        """Destroy the actor subgroup after actor runtime shutdown."""
        if self.actor is not None:
            self.actor.destroy_process_group()
        if self.ref is not None:
            self.ref.destroy_process_group()

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def check_gpu_direct_resize_supported(self):
        """Raise early (at trainer init) if this worker's engines cannot do shard-to-shard resize."""
        for worker in (self.actor, self.ref):
            if worker is not None:
                worker.engine.check_gpu_direct_resize_supported()

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def resize_actor_runtime(self, old_ranks: list[int], new_ranks: list[int], low_memory: bool = False) -> dict:
        """GPU-direct resize of the actor (and, if colocated, the reference) runtime."""
        if self.actor is None:
            raise RuntimeError("actor runtime shell is unavailable")
        stats = self.actor.resize_runtime(old_ranks, new_ranks, low_memory=low_memory)
        self._replace_dispatch_collect_info("actor", **self.actor.get_dispatch_collect())
        if self.ref is not None:
            self.ref.resize_runtime(old_ranks, new_ranks, low_memory=low_memory)
            self._replace_dispatch_collect_info("ref", **self.ref.get_dispatch_collect())
        return stats

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_replicated_state_for_resize(self, local_path: str):
        """Restore scheduler and RNG after a weights-only direct model handoff."""
        self.actor.engine.checkpoint_manager.load_replicated_state(local_path)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def reconfigure_checkpoint_engine(self, group_name: str | None = None, rebuild_group: bool = True):
        """Recreate checkpoint-engine state without replacing this Ray worker.

        The checkpoint communication topology is owned by the checkpoint
        engine, rather than by the actor/FSDP engine.  A hybrid worker can
        therefore keep its Ray actor and model worker shells while replacing
        this small runtime object when a resize changes the actor/rollout
        split.  Model parameters and optimizer state are intentionally not
        handled here.
        """
        if not hasattr(self, "checkpoint_engine"):
            raise RuntimeError("checkpoint engine is not initialized on this hybrid worker")

        old_engine = self.checkpoint_engine
        managed_group = getattr(old_engine, "managed_group", False)
        if managed_group:
            # Close before entering the legacy finally/recreate path: a failed
            # release must leave the old engine installed and prevent allocation.
            old_engine.close(reason="reconfigure")
        if not managed_group and hasattr(old_engine, "rebuild_group"):
            # Make finalize release a backend communicator that was created
            # with the previous topology, even when the original config used
            # rebuild_group=False for steady-state training.
            old_engine.rebuild_group = True
        try:
            if not managed_group:
                old_engine.finalize()
        except NotImplementedError:
            # The colocated ``naive`` backend has no communication group to
            # tear down.  Other backends use finalize() to release their old
            # communicator and temporary buffers.
            pass
        finally:
            backend = self.config.rollout.checkpoint_engine.backend
            bucket_size = self.config.rollout.checkpoint_engine.update_weights_bucket_megabytes << 20
            engine_kwargs = dict(self.config.rollout.checkpoint_engine.engine_kwargs.get(backend, {}))
            if group_name is not None and hasattr(old_engine, "group_name"):
                engine_kwargs["group_name"] = group_name
            if hasattr(old_engine, "rebuild_group"):
                engine_kwargs["rebuild_group"] = rebuild_group
            import_external_libs(self.config.rollout.checkpoint_engine.custom_backend_module or None)
            self.checkpoint_engine = CheckpointEngineRegistry.new(
                backend,
                is_master=(torch.distributed.get_rank() == 0),
                bucket_size=bucket_size,
                **engine_kwargs,
            )

    @register(dispatch_mode=Dispatch.ONE_TO_ALL, blocking=False)
    async def release_rollout_runtime(self):
        """Release rollout weights/KV cache while keeping its server handle."""
        if self.rollout is not None:
            await self.rollout.release()

    @register(dispatch_mode=Dispatch.ONE_TO_ALL, blocking=False)
    async def resume_rollout_runtime(self):
        """Resume rollout weights/KV cache after a runtime transition."""
        if self.rollout is not None:
            await self.rollout.resume(tags=["weights", "kv_cache"])

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def reset_rollout_server_handle(self):
        """Forget server handles invalidated by a rollout topology rebuild.

        The rollout adapter remains resident in the hybrid worker, but its
        HTTP/RPC handle belongs to the server actors that are being replaced.
        Adapters lazily resolve the handle again on the next operation.
        """
        if self.rollout is None:
            return
        for attribute in ("server_handle", "server_actor", "_engine"):
            if hasattr(self.rollout, attribute):
                setattr(self.rollout, attribute, None)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self, actor_ranks: list[int] | None = None):
        """Build ref/actor/rollout. With ``actor_ranks`` (shared-pool dynamic resize) the training runtimes
        are built directly on that subgroup instead of on every physical rank."""
        model_config: HFModelConfig = omega_conf_to_dataclass(self.config.model)

        # 1. build reference model
        if "ref" in self.role:
            # TODO: align ref config with actor config
            with open_dict(self.config.ref):
                self.config.ref.ppo_mini_batch_size = self.config.actor.ppo_mini_batch_size
                self.config.ref.ppo_micro_batch_size = self.config.ref.pop("log_prob_micro_batch_size", None)
                self.config.ref.ppo_micro_batch_size_per_gpu = self.config.ref.pop(
                    "log_prob_micro_batch_size_per_gpu", None
                )
                self.config.ref.use_dynamic_bsz = self.config.ref.pop("log_prob_use_dynamic_bsz", False)
                self.config.ref.ppo_max_token_len_per_gpu = self.config.ref.pop("log_prob_max_token_len_per_gpu", None)
            ref_config: ActorConfig = omega_conf_to_dataclass(self.config.ref)

            # The ref model does not need to enable MTP; force it to false.
            ref_config.model_config = deepcopy(model_config)
            ref_config.model_config.mtp = MtpConfig(enable=False)

            # construct TrainingWorkerConfig
            ref_training_config = TrainingWorkerConfig(
                model_type=ref_config.model_config.get("model_type", "language_model"),
                model_config=ref_config.model_config,
                engine_config=ref_config.engine,
                optimizer_config=ref_config.optim,
                checkpoint_config=ref_config.checkpoint,
            )

            # assign engine configs
            ref_training_config.engine_config.use_dynamic_bsz = self.config.ref.use_dynamic_bsz
            ref_training_config.engine_config.infer_max_token_len_per_gpu = self.config.ref.ppo_max_token_len_per_gpu
            ref_training_config.engine_config.infer_micro_batch_size_per_gpu = (
                self.config.ref.ppo_micro_batch_size_per_gpu
            )
            ref_training_config.engine_config.use_remove_padding = model_config.get("use_remove_padding", False)

            self.ref = self.ref_worker_cls(config=ref_training_config)
            if actor_ranks is None:
                self.ref.reset()
            else:
                self.ref.reset_on(actor_ranks)
            self.set_dispatch_collect(mesh_name="ref", **self.ref.get_dispatch_collect())

        # 2. build actor model
        if "actor" in self.role:
            actor_config: ActorConfig = omega_conf_to_dataclass(self.config.actor)
            actor_config.model_config = model_config
            distillation_config: Optional[DistillationConfig] = (
                omega_conf_to_dataclass(self.distillation_config) if self.distillation_enabled else None
            )

            actor_training_config = TrainingWorkerConfig(
                model_type=actor_config.model_config.get("model_type", "language_model"),
                model_config=actor_config.model_config,
                engine_config=actor_config.engine,
                optimizer_config=actor_config.optim,
                checkpoint_config=actor_config.checkpoint,
            )

            assert self.config.actor.use_dynamic_bsz == self.config.rollout.log_prob_use_dynamic_bsz

            # assign engine configs
            actor_training_config.engine_config.use_dynamic_bsz = self.config.actor.use_dynamic_bsz
            actor_training_config.engine_config.infer_max_token_len_per_gpu = (
                self.config.rollout.log_prob_max_token_len_per_gpu
            )
            actor_training_config.engine_config.infer_micro_batch_size_per_gpu = (
                self.config.rollout.log_prob_micro_batch_size_per_gpu
            )
            actor_training_config.engine_config.max_token_len_per_gpu = self.config.actor.ppo_max_token_len_per_gpu
            actor_training_config.engine_config.micro_batch_size_per_gpu = (
                self.config.actor.ppo_micro_batch_size_per_gpu
            )
            actor_training_config.engine_config.use_remove_padding = model_config.get("use_remove_padding", False)

            if self.config.actor.use_dynamic_bsz:
                assert self.config.rollout.log_prob_max_token_len_per_gpu is not None
                assert self.config.actor.ppo_max_token_len_per_gpu is not None
            else:
                assert self.config.rollout.log_prob_micro_batch_size_per_gpu is not None
                assert self.config.actor.ppo_micro_batch_size_per_gpu is not None
            if self.distillation_enabled:
                self.loss_fn = partial(
                    distillation_ppo_loss, config=actor_config, distillation_config=distillation_config
                )
            else:
                self.loss_fn = partial(ppo_loss, config=actor_config)
            self.actor = self.actor_worker_cls(config=actor_training_config)
            if actor_ranks is None:
                self.actor.reset()
            else:
                self.actor.reset_on(actor_ranks)
            self.actor.set_loss_fn(self.loss_fn)
            self.set_dispatch_collect(mesh_name="actor", **self.actor.get_dispatch_collect())

        # 3. build rollout engine
        if "rollout" in self.role:
            rollout_config: RolloutConfig = omega_conf_to_dataclass(self.config.rollout)

            # TODO: move rollout_device_mesh into ServerAdapter
            # 3.1 build rollout device mesh (sglang need only)
            infer_tp = rollout_config.tensor_model_parallel_size * rollout_config.data_parallel_size
            infer_pp = rollout_config.pipeline_model_parallel_size
            infer_world_size = infer_tp * infer_pp
            dp = self.world_size // infer_world_size
            assert self.world_size % infer_world_size == 0, (
                f"rollout world_size: {self.world_size} is not divisible by infer_world_size: {infer_world_size}"
            )
            rollout_device_mesh = init_device_mesh(
                get_device_name(), mesh_shape=(dp, infer_tp, infer_pp), mesh_dim_names=["dp", "infer_tp", "infer_pp"]
            )

            # 3.2 initialize rollout engine
            rollout_cls: type[BaseRollout] = get_rollout_class(rollout_config.name, rollout_config.mode)
            self.rollout = rollout_cls(
                config=rollout_config, model_config=model_config, device_mesh=rollout_device_mesh
            )

            # used for LoRA (base_sync_done is unused in merge-only mode but kept for Phase 2 adapter path)
            self.base_sync_done: bool = "dummy" not in self.config.rollout.load_format
            self.layered_summon = self.config.rollout.get("layered_summon", False)
            self.peft_merge: bool = model_config.lora.get("merge", False)

        # 4. build checkpoint engine
        if "actor" in self.role:
            checkpoint_engine_config = omega_conf_to_dataclass(self.config.rollout.checkpoint_engine)
            backend = checkpoint_engine_config.backend
            bucket_size = checkpoint_engine_config.update_weights_bucket_megabytes << 20
            engine_kwargs = checkpoint_engine_config.engine_kwargs.get(backend, {})
            # If custom_backend_module is set, import it so plugins can register
            # in CheckpointEngineRegistry before the backend is instantiated.
            import_external_libs(checkpoint_engine_config.custom_backend_module or None)
            self.checkpoint_engine = CheckpointEngineRegistry.new(
                backend, is_master=(torch.distributed.get_rank() == 0), bucket_size=bucket_size, **engine_kwargs
            )

        # Free cached GPU memory so colocated vLLM processes can see it via cudaMemGetInfo
        aggressive_empty_cache(force_sync=True)

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="ref"))
    @DistProfiler.annotate(color="olive", role="ref_compute_log_prob")
    @_with_routing_replay_flag(enabled=False)
    def compute_ref_log_prob(self, data: TensorDict) -> TensorDict:
        output = self.ref.infer_batch(data=data)
        return output.cpu() if output is not None else None

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
    @DistProfiler.annotate(color="blue", role="actor_compute_log_prob")
    @_with_routing_replay_flag(enabled=True)
    def compute_log_prob(self, data: TensorDict) -> TensorDict:
        output = self.actor.infer_batch(data)

        return output.cpu() if output is not None else None

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
    @DistProfiler.annotate(color="red", role="actor_update")
    @_with_routing_replay_flag(enabled=True)
    def update_actor(self, data: TensorDict) -> TensorDict:
        output = self.actor.train_mini_batch(data=data)
        return output.cpu() if output is not None else None

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_checkpoint(self, local_path, hdfs_path=None, del_local_after_load=False):
        assert "actor" in self.role, "load_checkpoint only support actor role"
        self.actor.load_checkpoint(local_path, hdfs_path, del_local_after_load)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_checkpoint(
        self,
        local_path,
        hdfs_path=None,
        global_step=0,
        max_ckpt_to_keep=None,
        save_full_model_for_dynamic_resize=False,
        transient=False,
    ):
        assert "actor" in self.role, "save_checkpoint only support actor role"
        self.actor.save_checkpoint(
            local_path,
            hdfs_path,
            global_step,
            max_ckpt_to_keep,
            save_full_model_for_dynamic_resize=save_full_model_for_dynamic_resize,
            **({"transient": True} if transient else {}),
        )

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def stage_optimizer_for_dynamic_resize(self, stage_dir: str, handoff_config: dict):
        assert "actor" in self.role, "stage_optimizer_for_dynamic_resize only support actor role"
        return self.actor.stage_optimizer_for_dynamic_resize(stage_dir, handoff_config)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL, blocking=False)
    async def update_weights(self, global_steps: int = None, mode: str = "auto"):
        """Update weights from trainer to rollout.

        1. For sync training with colocated trainer and rollout, update rollout directly from model engine.
           - before update_weights: rollout should be in sleep mode.
           - after update_weights: rollout should be in wake_up mode.
        2. For async training with disaggregated trainer and rollout, send_weights only by checkpoint engine.

        LoRA handling: when model.lora.merge=True (peft_merge), LoRA is merged into
        base weights before sync. The engine returns full HF-keyed params with
        peft_config=None, so the rollout receives a standard weight update.

        Args:
            global_steps: Current global training step count, passed to rollout for logging/tracking.
            mode: Weight update strategy. Supported values:
                - ``"auto"``: Automatically resolve to the backend configured in
                  ``config.rollout.checkpoint_engine.backend`` (default).
                - ``"naive"``: Direct in-process weight sync between colocated trainer
                  and rollout. Used for synchronous training where both share the same
                  process. Rollout must be in sleep mode before this call.
                - Any other value: Delegates to
                  :meth:`checkpoint_engine.send_weights` for asynchronous weight
                  transfer via checkpoint engine, suitable for disaggregated
                  trainer/rollout deployments.
        """

        if mode == "receive":
            if getattr(self.checkpoint_engine, "sync_context", None) is None:
                weights = self.checkpoint_engine.receive_weights(global_steps=global_steps)
                await self.rollout.update_weights(weights, global_steps=global_steps)
            else:
                await apply_received_weights(self.checkpoint_engine, self.rollout, global_steps)
            return

        # Resolve mode: "auto" falls back to config, explicit values take precedence
        effective_mode = mode if mode != "auto" else self.config.rollout.checkpoint_engine.backend

        # 0. send_weights only for async training with disaggregated trainer and rollout
        if effective_mode != "naive":
            per_tensor_param, _ = self.actor.engine.get_per_tensor_param()
            context = getattr(self.checkpoint_engine, "sync_context", None)
            if context is None or self.checkpoint_engine.rank != 0:
                await self.checkpoint_engine.send_weights(per_tensor_param, global_steps=global_steps)
            else:
                begin_error = None
                try:
                    record_sync_event(context, "weight_send_begin")
                except BaseException as error:
                    begin_error = error
                manifest = (
                    WeightSyncManifest() if begin_error is None and context.get("record_dir") is not None else None
                )
                weight_sync_error = None
                try:
                    weights = manifest.iter_weights(per_tensor_param) if manifest is not None else per_tensor_param
                    await self.checkpoint_engine.send_weights(weights, global_steps=global_steps)
                except BaseException as error:
                    weight_sync_error = error
                first_error = begin_error or (manifest.failure if manifest is not None else None) or weight_sync_error
                if first_error is not None:
                    if weight_sync_error is not None and weight_sync_error is not first_error:
                        add_note = getattr(first_error, "add_note", None)
                        if callable(add_note):
                            add_note(f"Weight send also failed: {weight_sync_error!r}")
                    record_sync_failure(context, "weight_send_failed", first_error)
                    raise first_error

                if manifest is not None:
                    try:
                        manifest.raise_observation_error()
                    except BaseException as error:
                        record_sync_failure(context, "weight_send_failed", error)
                        raise
                    fields = {"sent": manifest.summary()}
                else:
                    fields = {}
                record_sync_event(context, "weight_send_complete", **fields)
            return

        set_expandable_segments(False)
        log_gpu_memory_usage("Before resume weights", logger=logger)

        # 1. resume rollout memory (weights were released during sleep)
        if self.config.rollout.free_cache_engine:
            await self.rollout.resume(tags=["weights"])
        log_gpu_memory_usage("After resume weights", logger=logger)

        # 2. determine if we need a base weight sync (adapter path only)
        per_tensor_param, peft_config = self.actor.engine.get_per_tensor_param(
            layered_summon=self.layered_summon, base_sync_done=True
        )

        do_lora_base_sync = False
        if not self.peft_merge and peft_config is not None:
            self.rollout.sleep_level = 1
            do_lora_base_sync = not self.base_sync_done

        # 3. sync weights: For SGLang, we need base first (when needed), then adapter/merged
        if do_lora_base_sync:
            per_tensor_param_base, peft_config = self.actor.engine.get_per_tensor_param(
                layered_summon=self.layered_summon, base_sync_done=False
            )
            await self.rollout.update_weights(
                per_tensor_param_base, peft_config=peft_config, base_sync_done=False, global_steps=global_steps
            )

        await self.rollout.update_weights(
            per_tensor_param, peft_config=peft_config, base_sync_done=True, global_steps=global_steps
        )

        log_gpu_memory_usage("After update_weights", logger=logger)

        # 3. offload model to cpu
        if self.actor.engine.is_param_offload_enabled:
            self.actor.engine.to("cpu", model=True, optimizer=False, grad=False)
        aggressive_empty_cache(force_sync=True)

        # 4. resume kv_cache
        if self.config.rollout.free_cache_engine:
            await self.rollout.resume(tags=["kv_cache"])
        log_gpu_memory_usage("After resume kv_cache", logger=logger)

        self.base_sync_done = True
        set_expandable_segments(True)

    @register(dispatch_mode=Dispatch.DP_COMPUTE, blocking=False)
    def execute_checkpoint_engine(self, method: str, *args, **kwargs):
        """Execute checkpoint engine method.

        Args:
            method (str): Checkpoint engine method name.
            *args: Variable length argument list.
            **kwargs: Arbitrary keyword arguments.

        """
        return getattr(self.checkpoint_engine, method)(*args, **kwargs)
