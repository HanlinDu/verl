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
import asyncio
import logging
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, AsyncGenerator, Generator

import ray
import torch

from verl.checkpoint_engine.weight_sync import apply_received_weights, record_sync_event
from verl.single_controller.base import Worker
from verl.single_controller.base.decorator import Dispatch, register
from verl.single_controller.ray import RayClassWithInitArgs, RayWorkerGroup
from verl.utils.distributed import initialize_global_process_group_ray
from verl.utils.import_utils import import_external_libs
from verl.utils.ray_utils import auto_await
from verl.utils.unified_trace import current_trace
from verl.workers.config import CheckpointEngineConfig, HFModelConfig, RolloutConfig
from verl.workers.rollout import BaseRollout, RolloutReplica, get_rollout_class
from verl.workers.rollout.utils import ensure_async_iterator


@dataclass
class TensorMeta:
    name: str
    """The name of the weight tensor."""
    shape: torch.Size
    """The shape of the weight tensor."""
    dtype: torch.dtype
    """The dtype of the weight tensor."""
    chunk_offset: int
    """The chunk offset of the weight tensor."""
    chunk_size: int
    """The chunk size of the weight tensor."""
    offset: int
    """The offset of the weight tensor in the bucket."""


class CheckpointEngineRegistry:
    """Checkpoint engine registry."""

    _registry: dict[str, type["CheckpointEngine"]] = {}

    def register(backend: str):
        """Register a checkpoint engine.

        Args:
            backend: The backend of the checkpoint engine.
        """

        def wrapper(cls: type["CheckpointEngine"]):
            CheckpointEngineRegistry._registry[backend] = cls
            return cls

        return wrapper

    @classmethod
    def get(cls, backend: str) -> type["CheckpointEngine"]:
        """Get the checkpoint engine class.

        Args:
            backend: The backend of the checkpoint engine.

        Returns:
            The checkpoint engine class.
        """
        return cls._registry[backend]

    @classmethod
    def new(cls, backend: str, *args, **kwargs) -> "CheckpointEngine":
        """Create a new checkpoint engine instance.

        Args:
            backend: The backend of the checkpoint engine.
            *args: Variable length argument pass to the checkpoint engine constructor.
            **kwargs: Arbitrary keyword arguments pass to the checkpoint engine constructor.

        Returns:
            A new checkpoint engine instance.
        """
        if backend not in cls._registry:
            raise ValueError(f"Checkpoint engine {backend} not registered")
        return cls._registry[backend](*args, **kwargs)


class CheckpointEngine(ABC):
    """CheckpointEngine is an abstraction to transfer weights from actor to rollout.

    In actor process:
    >>> actor = EngineRegistry.new(...) # FSDP, Megatron, VeOmini, TorchTitan, ...
    >>> engine = CheckpointEngine.new(...) # NCCLCheckpointEngine, NIXLCheckpointEngine, ...
    >>> await engine.send_weights(actor.get_per_tensor_param())

    In rollout process:
    >>> engine = CheckpointEngine.new(...)
    >>> server_adapter = ServerAdapter()
    >>> await server_adapter.update_weights(engine.get_weights()) # update weights via cuda ipc
    """

    @abstractmethod
    def prepare(self) -> dict[str, Any]:
        """Prepare checkpoint engine before each step send_weights/receive_weights.

        1. Allocate weight bucket.
        2. [Optional] Register weight bucket for RDMA.
        3. Return metadata to build communication topology: master ip:port, register RDMA description, etc.

        Args:
            worker_group: The worker group that the checkpoint engine will be used.

        Returns:
            A dictionary that contains the metadata of the worker group.
        """
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def build_topology(
        cls, actor_wg_world_size: int, rollout_world_size: int, metadata: list[dict]
    ) -> tuple[dict[str, list[Any]], dict[str, list[Any]]]:
        """Build communication topology between all workers.

        Args:
            actor_wg_world_size: The world size of the actor worker group.
            rollout_world_size: The world size of the rollout replica.
            metadata: A list of metadata `prepare` from all workers.

        Returns:
            A tuple of two dictionaries that contains the communication topology for actor and rollout worker group.
            Each dict value should be a list argument equal to the world size of the worker group to dispatch to
            `init_process_group`.

            ```
            world_size = rollout.world_size + actor_wg.world_size
            kwargs = {
                "rank": list(range(world_size)),
                "world_size": [world_size] * world_size,
                "master_metadata": [metadata[0]] * world_size,
            }
            ```
        """
        raise NotImplementedError

    @abstractmethod
    def init_process_group(self, **kwargs):
        """Init process group for checkpoint engine.

        Args:
            **kwargs: Keyword arguments from `build_topology`.
        """
        raise NotImplementedError

    @abstractmethod
    def finalize(self):
        """Finalize checkpoint engine after each step send_weights/receive_weights.

        1. Free weight bucket.
        1. [Optional] Deregister weight bucket for RDMA.
        2. [Optional] Destroy process group.
        """
        raise NotImplementedError

    @abstractmethod
    async def send_weights(
        self,
        weights: Generator[tuple[str, torch.Tensor], None, None],
        global_steps: int | None = None,
    ):
        """Send the weights of the model.

        Args:
            weights: A generator that yields the name of the weight tensor and the tensor itself.
            global_steps: Optional trainer step/version associated with this weight update.
        """
        raise NotImplementedError

    @abstractmethod
    async def receive_weights(
        self,
        global_steps: int | None = None,
    ) -> Generator[tuple[str, torch.Tensor], None, None]:
        """Receive the weights of the model.

        Args:
            global_steps: Optional trainer step/version associated with this weight update.

        Yields:
            A tuple of the name of the weight tensor and the tensor itself.
        """
        raise NotImplementedError


class CheckpointEngineWithCache(CheckpointEngine):
    """Checkpoint engine with local cache: shm, disk, etc. This allow to synchronize weights without interrupting
    rollout ongoing requests (partial rollout). After requests exhausted, rollout can get weights from local cache.

    Laminar: https://arxiv.org/abs/2510.12633
    """

    @abstractmethod
    async def get_weights(self) -> Generator[tuple[str, torch.Tensor], None, None]:
        """Get the weights of the model from local cache.

        Yields:
            A tuple of the name of the weight tensor and the tensor itself.
        """
        raise NotImplementedError


@CheckpointEngineRegistry.register("naive")
class ColocatedCheckpointEngine(CheckpointEngine):
    """Checkpoint engine for actor and rollout colocated on same GPU.

    In actor process:
    >>> engine = ColocatedCheckpointEngine()
    >>> actor = Actor()
    >>> server_adapter = ServerAdapter()
    >>> engine.send_weights(actor.get_per_tensor_param())
    >>> server_adapter.update_weights(engine.receive_weights())
    """

    def __init__(self, bucket_size: int, is_master: bool = False) -> None:
        self.bucket_size = bucket_size
        self.is_master = is_master

    def prepare(self):
        raise NotImplementedError

    def init_process_group(self, **kwargs):
        raise NotImplementedError

    def finalize(self):
        raise NotImplementedError

    @classmethod
    def build_topology(cls, *args, **kwargs):
        raise NotImplementedError

    def send_weights(
        self,
        weights: Generator[tuple[str, torch.Tensor], None, None],
        global_steps: int | None = None,
    ):
        """Send the weights of the model.

        Args:
            weights: A generator that yields the name of the weight tensor and the tensor itself.
            global_steps: Optional trainer step/version associated with this weight update.
        """
        self.weights = weights

    def receive_weights(
        self,
        global_steps: int | None = None,
    ) -> Generator[tuple[str, torch.Tensor], None, None]:
        """Receive the weights of the model.

        Args:
            global_steps: Optional trainer step/version associated with this weight update.

        Yields:
            A tuple of the name of the weight tensor and the tensor itself.
        """
        yield from self.weights
        self.weights = None


class CheckpointEngineWorker(Worker):
    """CheckpointEngineWorker colocated with inference engine's WorkerProc on same GPU.

    Args:
        rollout_config: The rollout configuration.
        model_config: The model configuration.
        server_adapter: The server adapter to update weights.
    """

    def __init__(
        self,
        rollout_config: RolloutConfig,
        model_config: HFModelConfig,
        server_adapter: BaseRollout = None,
        *args,
        **kwargs,
    ) -> None:
        super().__init__()
        self.rollout_config = rollout_config
        self.model_config = model_config

        self.server_adapter: BaseRollout = server_adapter
        backend = self.rollout_config.checkpoint_engine.backend
        bucket_size = self.rollout_config.checkpoint_engine.update_weights_bucket_megabytes << 20
        engine_kwargs = self.rollout_config.checkpoint_engine.engine_kwargs.get(backend, {})
        # If custom_backend_module is set, import it so plugins can register
        # in CheckpointEngineRegistry before the backend is instantiated.
        import_external_libs(self.rollout_config.checkpoint_engine.custom_backend_module or None)
        self.checkpoint_engine: CheckpointEngine = CheckpointEngineRegistry.new(
            backend, bucket_size=bucket_size, **engine_kwargs
        )
        self.extra_rollout_args = args
        self.extra_rollout_kwargs = kwargs
        if self.server_adapter is None:
            self.server_adapter = get_rollout_class(self.rollout_config.name, self.rollout_config.mode)(
                *self.extra_rollout_args,
                config=self.rollout_config,
                model_config=self.model_config,
                device_mesh=None,
                **self.extra_rollout_kwargs,
            )
        # sglang and trt-llm need device_mesh for internal communication
        initialize_global_process_group_ray(timeout_second=None, backend="cpu:gloo")

    @register(dispatch_mode=Dispatch.ONE_TO_ALL, blocking=False)
    async def update_weights(self, global_steps: int = None, mode: str = "receive"):
        if getattr(self.checkpoint_engine, "sync_context", None) is not None:
            await apply_received_weights(self.checkpoint_engine, self.server_adapter, global_steps)
            return
        weights = self.checkpoint_engine.receive_weights(global_steps=global_steps)
        await self.server_adapter.update_weights(weights, global_steps=global_steps)

    @register(dispatch_mode=Dispatch.DP_COMPUTE, blocking=False)
    def execute_checkpoint_engine(self, method: str, *args, **kwargs):
        return getattr(self.checkpoint_engine, method)(*args, **kwargs)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def get_replica_rank(self) -> int:
        """Get replica rank from the underlying rollout server adapter."""
        return self.server_adapter.replica_rank

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def is_leader_rank(self) -> bool:
        """Get leader rank flag from the underlying rollout server adapter."""
        return self.server_adapter.is_leader_rank


_worker_cls = ray.remote(CheckpointEngineWorker)


class CheckpointEngineManager:
    """Checkpoint engine manager to coordinate weight synchronization between actor and rollout replicas.

    - ME: model engine, FSDP, MCore, VeOmni, export full tensor generator `get_per_tensor_param`
    - CE: checkpoint engine, NCCL, NIXL, etc

    In actor, model engine and checkpoint engine are in same process.
    In rollout, checkpoint engine and rollout worker are in separate process, update weights via cuda ipc.

    ```
    ┌────────┬────────┬─────┬────────┐         ┌───────────────────┬───────────────────┐
    │ ┌────┐ │ ┌────┐ │     │ ┌────┐ │         │     Replica 0     │     Replica 1     │
    │ │ ME0│ │ │ ME1│ │     │ │ MEn│ │         ├────┬────┬────┬────┼────┬────┬────┬────┤
    │ └──┬─┘ │ └────┘ │ ... │ └────┘ │         │ 0  │ 1  │ 2  │ 3  │ 0  │ 1  │ 2  │ 3  │
    │    v   |        |     |        |         └──┬─┴──┬─┴──┬─┴──┬─┴──┬─┴──┬─┴──┬─┴──┬─┘
    | ┌──┴─┐ │ ┌────┐ │     │ ┌────┐ │            ^    ^    ^   cuda ipc   ^    ^    ^
    │ │ CE │ │ │ CE │ │     │ │ CE │ │         ┌──┴─┬──┴─┬──┴─┬──┴─┬──┴─┬──┴─┬──┴─┬──┴─┐
    │ └──┬─┘ │ └────┘ │     │ └────┘ │         │ CE │ CE │ CE │ CE │ CE │ CE │ CE │ CE |
    └────┼───┴────────┴─────┴────────┘         └──┬─┴──┬─┴──┬─┴──┬─┴──┬─┴──┬─┴──┬─┴──┬─┘
         v                                        |    |    |    |    |    |    |    |
         └─────────────(nccl/nixl/..)─────────────┴────┴────┴────┴────┴────┴────┴────┘
    ```

    Args:
        config: The checkpoint engine config.
        actor_wg: The actor worker group (the training side that produces weights).
        replicas: The list of rollout replicas.
        rollout_wg: Optional pre-bound hybrid rollout worker group. This
            preserves fused-worker role dispatch during weight synchronization.
    """

    def __init__(
        self,
        config: CheckpointEngineConfig,
        actor_wg: RayWorkerGroup,
        replicas: list[RolloutReplica],
        rollout_wg: RayWorkerGroup | None = None,
    ) -> None:
        self.config = config
        self.backend = config.backend
        import_external_libs(self.config.custom_backend_module or None)
        self.backend_cls = CheckpointEngineRegistry.get(config.backend)
        self.actor_wg = actor_wg
        self.replicas = replicas
        self.rollout_wg = rollout_wg
        self._managed_group = bool(
            getattr(config, "reuse_group", False) or getattr(config, "record_weight_sync", False)
        )
        self._reuse_group = bool(getattr(config, "reuse_group", False))
        if self._managed_group and (self.backend != "nccl" or config.custom_backend_module):
            raise ValueError("Managed checkpoint groups require the builtin NCCL backend")
        if getattr(config, "record_weight_sync", False) and not getattr(config, "weight_sync_record_dir", None):
            raise ValueError("record_weight_sync requires weight_sync_record_dir")
        self._group_generation = None
        self._group_signature = None
        self._owned_groups = None
        self._bound_groups = None
        self._bound_handles = None
        self._owned_incarnations = None
        self._closed = False
        self._close_error = None
        self._sync_context = None
        self._sync_sequence = 0

    def build_process_group(self, rollout: RayWorkerGroup):
        """Build process group for actor worker group and rollout replicas."""
        if self._managed_group:
            return self._build_managed_process_group(rollout)
        actor_wg = self.actor_wg

        # 1. prepare all workers
        metadata = ray.get(
            actor_wg.execute_checkpoint_engine(["prepare"] * actor_wg.world_size)
            + rollout.execute_checkpoint_engine(["prepare"] * rollout.world_size)
        )

        # 2. build communication topology between all workers
        actor_wg_kwargs, rollout_kwargs = self.backend_cls.build_topology(
            actor_wg.world_size, rollout.world_size, metadata
        )
        for k, v in actor_wg_kwargs.items():
            assert len(v) == actor_wg.world_size, f"actor_wg_kwargs[{k}] must have length of {actor_wg.world_size}"
        for k, v in rollout_kwargs.items():
            assert len(v) == rollout.world_size, f"rollout_kwargs[{k}] must have length of {rollout.world_size}"

        actor_wg_kwargs["method"] = ["init_process_group"] * actor_wg.world_size
        rollout_kwargs["method"] = ["init_process_group"] * rollout.world_size

        # 3. init process group between all workers
        ray.get(
            actor_wg.execute_checkpoint_engine(**actor_wg_kwargs) + rollout.execute_checkpoint_engine(**rollout_kwargs)
        )

    def _build_managed_process_group(self, rollout):
        if self._closed:
            raise RuntimeError("Checkpoint group manager is closed")
        if self._sync_context is None:
            raise RuntimeError("Managed checkpoint group requires an explicit weight sync context")
        actor = self.actor_wg
        if self._owned_groups is None:
            # Snapshot the role views and handles before prepare. Later mutations must not redirect cleanup.
            self._bound_groups = (actor, rollout)
            self._bound_handles = (tuple(actor.workers), tuple(rollout.workers))
            self._owned_groups = tuple(view for group in (actor, rollout) for view in self._single_member_views(group))
        elif self._bound_groups != (actor, rollout) or self._bound_handles != (
            tuple(actor.workers),
            tuple(rollout.workers),
        ):
            raise RuntimeError("Checkpoint membership changed without closing the old manager")
        metadata = ray.get(
            actor.execute_checkpoint_engine(
                method=["prepare"] * actor.world_size,
                managed_group=[True] * actor.world_size,
                role=["actor"] * actor.world_size,
                role_rank=list(range(actor.world_size)),
                sync_context=[self._sync_context] * actor.world_size,
            )
            + rollout.execute_checkpoint_engine(
                method=["prepare"] * rollout.world_size,
                managed_group=[True] * rollout.world_size,
                role=["receiver"] * rollout.world_size,
                role_rank=list(range(rollout.world_size)),
                sync_context=[self._sync_context] * rollout.world_size,
            )
        )
        expected = [("actor", i) for i in range(actor.world_size)] + [
            ("receiver", i) for i in range(rollout.world_size)
        ]
        if len(metadata) != len(expected):
            raise RuntimeError("Incomplete checkpoint group membership evidence")
        members = []
        for item, (role, index) in zip(metadata, expected, strict=True):
            member = item["member"]
            if member["role"] != role or member["role_rank"] != index:
                raise RuntimeError("Checkpoint role order changed")
            if member["is_master"] != (role == "actor" and index == 0):
                raise RuntimeError("Checkpoint sender/receiver role ownership changed")
            if member["transport"] != "ray_nccl_gpu_direct":
                raise RuntimeError("Unsupported checkpoint transport membership")
            for field in ("actor_id", "incarnation", "node_id", "physical_gpu_ids", "engine_id"):
                if not member.get(field):
                    raise RuntimeError(f"Missing checkpoint member identity: {field}")
            members.append(member)
        if self._owned_incarnations is None:
            self._owned_incarnations = [member["incarnation"] for member in members]
        if len({m["node_id"] for m in members}) != 1:
            raise RuntimeError("Managed checkpoint groups only support a single node")
        if len({m["actor_id"] for m in members}) != len(members):
            raise RuntimeError("Duplicate actors in checkpoint group membership")
        physical_slots = [(m["node_id"], tuple(m["physical_gpu_ids"])) for m in members]
        if len(set(physical_slots)) != len(physical_slots):
            raise RuntimeError("Managed checkpoint roles must occupy distinct physical GPUs")
        names = {item["group_name"] for item in metadata}
        if len(names) != 1:
            raise RuntimeError("Checkpoint members disagree on group name")
        # Includes every actor role, not only the rank-zero broadcaster.
        signature = (members, metadata[0]["checkpoint_metadata"], names.pop())
        states = [item["group_state"] for item in metadata]
        if self._group_signature is not None and signature != self._group_signature:
            raise RuntimeError("Checkpoint membership changed without controlled close")
        fresh = all(state["status"] == "empty" for state in states)
        if self._group_generation is None:
            if not fresh:
                raise RuntimeError("Unexpected preexisting checkpoint group")
            action = "create"
        elif fresh and not self._reuse_group:
            action = "create"  # Observation-only preserves legacy per-sync destruction.
        else:
            if not all(
                state["status"] == "healthy" and state["generation"] == self._group_generation for state in states
            ):
                raise RuntimeError("Checkpoint group lost healthy generation/native resources")
            action = "reuse"
        if action == "create":
            self._group_generation = uuid.uuid4().hex
        self._group_signature = signature
        source = next(member for member in members if member["role"] == "actor" and member["role_rank"] == 0)
        context = dict(
            self._sync_context,
            group_generation=self._group_generation,
            group_name=signature[2],
            group_action=action,
            source_identity=source,
        )
        self._sync_context = context
        record_sync_event(context, "group_membership", members=members, group_reused=action == "reuse")
        actor_kwargs, rollout_kwargs = self.backend_cls.build_topology(
            actor.world_size, rollout.world_size, [item["checkpoint_metadata"] for item in metadata]
        )
        for group, kwargs, offset in ((actor, actor_kwargs, 0), (rollout, rollout_kwargs, actor.world_size)):
            kwargs["method"] = ["init_process_group"] * group.world_size
            kwargs["reuse_group"] = [self._reuse_group] * group.world_size
            kwargs["sync_context"] = [
                dict(context, member=members[offset + i], rank=kwargs["rank"][i], world_size=kwargs["world_size"][i])
                for i in range(group.world_size)
            ]
            for key, values in kwargs.items():
                if len(values) != group.world_size:
                    raise RuntimeError(f"Invalid checkpoint topology field {key}")
        ray.get(actor.execute_checkpoint_engine(**actor_kwargs) + rollout.execute_checkpoint_engine(**rollout_kwargs))

    @staticmethod
    def _single_member_views(group):
        """Create handle-backed one-member views without requiring Ray worker names."""
        names = getattr(group, "_worker_names", None)
        restore = not isinstance(names, list) or len(names) != group.world_size
        if restore:
            group._worker_names = [f"checkpoint_member_{index}" for index in range(group.world_size)]
        try:
            return tuple(group.subgroup([index]) for index in range(group.world_size))
        finally:
            if restore:
                group._worker_names = names

    @auto_await
    async def close(self, reason: str = "shutdown"):
        """Attempt every owned worker once within a shared 30-second budget; partial cleanup is a failure."""
        if not self._managed_group:
            return
        if self._closed:
            if self._close_error is not None:
                raise self._close_error
            return
        self._closed = True
        if self._owned_groups is None:
            return
        errors, refs = [], []
        if self._owned_incarnations is None:
            errors.append(RuntimeError("Cleanup cannot be confirmed without prepared member incarnations"))
        deadline = time.monotonic() + 30.0  # Existing host cleanup budget.
        offset = 0
        for group in self._owned_groups:
            try:
                refs.extend(
                    group.execute_checkpoint_engine(
                        method=["close"] * group.world_size,
                        reason=[reason] * group.world_size,
                        expected_incarnation=(
                            self._owned_incarnations[offset : offset + group.world_size]
                            if self._owned_incarnations is not None
                            else [None] * group.world_size
                        ),
                    )
                )
            except Exception as exc:
                errors.append(exc)
            offset += group.world_size
        for ref in refs:
            try:
                ray.get(ref, timeout=max(0.0, deadline - time.monotonic()))
            except Exception as exc:
                errors.append(exc)
        if errors:
            self._close_error = RuntimeError(
                f"Checkpoint group cleanup failed on {len(errors)} operation(s): {errors!r}"
            )
            try:
                record_sync_event(
                    self._sync_context, "group_close_failure", reason=reason, errors=[repr(e) for e in errors]
                )
            except Exception as recording_error:
                if hasattr(self._close_error, "add_note"):
                    self._close_error.add_note(f"Cleanup failure recording also failed: {recording_error!r}")
                else:
                    logging.exception("Checkpoint cleanup failure recording also failed")
            raise self._close_error from errors[0]
        try:
            record_sync_event(self._sync_context, "group_close_success", reason=reason)
        except Exception as exc:
            self._close_error = exc
            raise
        self._owned_groups = None
        self._group_signature = None
        self._group_generation = None
        self._owned_incarnations = None
        self._bound_groups = None
        self._bound_handles = None

    def add_replicas(self, replicas: list[RolloutReplica]):
        """Add rollout replicas to the manager for elastic scale up, will rebuild process group.

        Args:
            replicas: The list of rollout replicas to add.
        """
        if self._managed_group and (self._owned_groups is not None or self._closed):
            raise RuntimeError("Close the old checkpoint manager before changing replicas; create a new manager")
        self.replicas.extend(replicas)

    def remove_replicas(self, replicas: list[RolloutReplica]):
        """Remove rollout replicas from the manager for elastic scale down, will rebuild process group.

        Args:
            replicas: The list of rollout replicas to remove.
        """
        if self._managed_group and (self._owned_groups is not None or self._closed):
            raise RuntimeError("Close the old checkpoint manager before changing replicas; create a new manager")
        replicas_set = set(replicas)
        self.replicas = [r for r in self.replicas if r not in replicas_set]

    @auto_await
    async def sleep_replicas(self):
        """Sleep all rollout replicas: free weight and kv_cache device memory."""
        await asyncio.gather(*[r.sleep() for r in self.replicas])

    @auto_await
    async def wake_up_replicas(self):
        """Resume all rollout replicas: recover kv_cache and weights device memory."""
        await asyncio.gather(*[r.wake_up() for r in self.replicas])

    @auto_await
    async def abort_replicas(self):
        """Abort all in-flight requests on every replica."""
        await asyncio.gather(*[r.abort_all_requests() for r in self.replicas])

    @auto_await
    async def resume_generation_replicas(self):
        """Resume generation on all replicas after abort_all_requests."""
        await asyncio.gather(*[r.resume_generation() for r in self.replicas])

    @auto_await
    async def release_kv_cache_replicas(self):
        """Release kv_cache of all rollout replicas before NCCL weight sync.

        Unlike sleep_replicas(), this only frees the kv_cache and leaves model
        weights untouched, so the NCCL transfer can write directly into the
        existing weight buffers.  Call resume_kv_cache_replicas() after sync.
        """
        await asyncio.gather(*[r.release_kv_cache() for r in self.replicas])

    @auto_await
    async def resume_kv_cache_replicas(self):
        """Restore kv_cache of all rollout replicas after NCCL weight sync.

        Counterpart to release_kv_cache_replicas().
        """
        await asyncio.gather(*[r.resume_kv_cache() for r in self.replicas])

    def _rebuild_group_policy(self) -> bool:
        """Configured ``rebuild_group`` policy for this sync (observation only).

        True means the caller configured first-sync / resize / recovery policy;
        the registered backend default is ``False`` for every shipped backend
        (NCCL/HCCL/Kimi/Mooncake). This is read-only and NOT evidence that a
        collective was actually created or destroyed.
        """
        engine_kwargs = getattr(self.config, "engine_kwargs", None) or {}
        backend_kwargs = engine_kwargs.get(self.backend) or {}
        return bool(backend_kwargs.get("rebuild_group", False))

    @auto_await
    async def update_weights(
        self, global_steps: int | None = None, *, weight_version: int | None = None, trainer_step: int | None = None
    ):
        """Update weights from actor worker group to rollout replicas.

        Args:
            global_steps: The global steps of the actor worker group.
        """
        # Tracing is observational only: when no recorder is attached, no
        # trace state is computed and the sync path is unchanged.
        trace = current_trace()
        if trace is None:
            await self._update_weights_impl(global_steps, weight_version=weight_version, trainer_step=trainer_step)
            return

        sync_id = uuid.uuid4().hex
        step = global_steps
        backend = self.backend
        naive = backend == "naive"
        status = "ok"
        trace.mark(
            "sync_outer_begin",
            sync_id=sync_id,
            step=step,
            backend=backend,
            naive=naive,
            weight_version=weight_version,
            trainer_step=trainer_step,
        )
        try:
            await self._update_weights_impl(
                global_steps,
                trace=trace,
                sync_id=sync_id,
                step=step,
                weight_version=weight_version,
                trainer_step=trainer_step,
            )
        except BaseException:
            status = "error"
            raise
        finally:
            trace.mark("sync_outer_end", sync_id=sync_id, step=step, backend=backend, status=status)

    async def _update_weights_impl(
        self,
        global_steps: int = None,
        *,
        trace=None,
        sync_id: str | None = None,
        step=None,
        weight_version: int | None = None,
        trainer_step: int | None = None,
    ):
        """The actual sync path, with optional trace marks between real operations."""

        def mark(name, **fields):
            if trace is not None:
                trace.mark(name, sync_id=sync_id, step=step, **fields)

        if self._managed_group:
            if isinstance(weight_version, bool) or not isinstance(weight_version, int) or weight_version < 0:
                raise ValueError("Managed checkpoint sync requires explicit nonnegative actual weight_version")
            if self._closed:
                raise RuntimeError("Checkpoint group manager is closed")
            self._sync_sequence += 1
            self._sync_context = {
                "sync_id": sync_id or uuid.uuid4().hex,
                "sync_sequence": self._sync_sequence,
                "weight_version": weight_version,
                "trainer_step": trainer_step,
                "legacy_global_steps": global_steps,
                "record_dir": (
                    self.config.weight_sync_record_dir if getattr(self.config, "record_weight_sync", False) else None
                ),
            }
            try:
                return await self._update_managed_weights(global_steps, trace=trace, sync_id=sync_id, step=step)
            except BaseException as exc:
                try:
                    record_sync_event(self._sync_context, "sync_failure", error=repr(exc))
                except BaseException as recording_error:
                    if hasattr(exc, "add_note"):
                        exc.add_note(f"Checkpoint failure recording also failed: {recording_error!r}")
                    else:
                        logging.exception("Checkpoint failure recording also failed")
                try:
                    await self.close(reason="sync_failure")
                except BaseException as cleanup_error:
                    if hasattr(exc, "add_note"):
                        exc.add_note(f"Checkpoint cleanup also failed: {cleanup_error!r}")
                    else:
                        logging.exception("Checkpoint cleanup also failed")
                raise
        # 0. update weights for sync training with colocated actor and rollout
        if self.backend == "naive":
            ray.get(self.actor_wg.update_weights(global_steps=global_steps, mode=self.backend))
            return

        # 1. abort and save all unfinished requests for partial rollout
        await self.abort_replicas()

        # 2. create a temporay worker group for all replicas
        rollout = self.rollout_wg
        if rollout is None:
            workers = []
            for replica in self.replicas:
                workers.extend(replica.workers)
            rollout = RayWorkerGroup(worker_handles=workers, ray_cls_with_init=RayClassWithInitArgs(cls=_worker_cls))
        actor_wg = self.actor_wg

        policy = self._rebuild_group_policy()

        # 3. release kv_cache before weight sync (weights stay in place)
        mark("kv_cache_release_resume_begin", operation="release", rebuild_group_policy=policy)
        await self.release_kv_cache_replicas()
        mark("kv_cache_release_resume_end", operation="release", rebuild_group_policy=policy)

        # 4. build process group
        mark("prepare_group_begin", rebuild_group_policy=policy)
        self.build_process_group(rollout)
        mark("prepare_group_end", rebuild_group_policy=policy)

        # 5. update weights of all workers
        mark("transfer_begin")
        ray.get(
            actor_wg.update_weights(global_steps=global_steps, mode=self.backend)
            + rollout.update_weights(global_steps=global_steps, mode="receive")
        )
        mark("transfer_end")

        # 6. finalize all workers
        mark("teardown_group_begin", rebuild_group_policy=policy)
        ray.get(
            actor_wg.execute_checkpoint_engine(["finalize"] * actor_wg.world_size)
            + rollout.execute_checkpoint_engine(["finalize"] * rollout.world_size)
        )
        mark("teardown_group_end", rebuild_group_policy=policy)

        # 7. restore kv_cache after weight sync
        mark("kv_cache_release_resume_begin", operation="resume", rebuild_group_policy=policy)
        await self.resume_kv_cache_replicas()
        mark("kv_cache_release_resume_end", operation="resume", rebuild_group_policy=policy)

        # 8. resume all unfinished requests for partial rollout
        await self.resume_generation_replicas()

    async def _update_managed_weights(self, global_steps, *, trace=None, sync_id=None, step=None):
        # Same ordering, calls, and old labels as the disabled path. Failures never resume generation.
        def mark(name, **fields):
            if trace is not None:
                trace.mark(name, sync_id=sync_id, step=step, **fields)

        await self.abort_replicas()
        rollout = self.rollout_wg
        if rollout is None:
            workers = [worker for replica in self.replicas for worker in replica.workers]
            rollout = RayWorkerGroup(worker_handles=workers, ray_cls_with_init=RayClassWithInitArgs(cls=_worker_cls))
            self.rollout_wg = rollout
        policy = self._rebuild_group_policy()
        mark("kv_cache_release_resume_begin", operation="release", rebuild_group_policy=policy)
        await self.release_kv_cache_replicas()
        mark("kv_cache_release_resume_end", operation="release", rebuild_group_policy=policy)
        mark("prepare_group_begin", rebuild_group_policy=policy)
        self.build_process_group(rollout)
        mark("prepare_group_end", rebuild_group_policy=policy)
        mark("transfer_begin")
        ray.get(
            self.actor_wg.update_weights(global_steps=global_steps, mode=self.backend)
            + rollout.update_weights(global_steps=global_steps, mode="receive")
        )
        mark("transfer_end")
        mark("teardown_group_begin", rebuild_group_policy=policy)
        ray.get(
            self.actor_wg.execute_checkpoint_engine(["finalize"] * self.actor_wg.world_size)
            + rollout.execute_checkpoint_engine(["finalize"] * rollout.world_size)
        )
        mark("teardown_group_end", rebuild_group_policy=policy)
        # Success is published only after kv-cache and generation state are restored as well.
        mark("kv_cache_release_resume_begin", operation="resume", rebuild_group_policy=policy)
        await self.resume_kv_cache_replicas()
        mark("kv_cache_release_resume_end", operation="resume", rebuild_group_policy=policy)
        await self.resume_generation_replicas()
        record_sync_event(self._sync_context, "sync_success")


async def split_weight_chunks(
    weights: Generator[tuple[str, torch.Tensor], None, None], bucket_size: int
) -> AsyncGenerator[tuple[TensorMeta, torch.Tensor], None]:
    """Split the weight into chunks.

    Args:
        weights: The weights generator.
        bucket_size: Max bucket size in bytes.

    Yields:
        A tuple of the weight chunk metadata and the buffer.
    """
    async for name, weight in ensure_async_iterator(weights):
        buffer = weight.view(-1).view(torch.uint8)
        chunk_offset = 0
        while chunk_offset < weight.nbytes:
            chunk_size = min(bucket_size, weight.nbytes - chunk_offset)
            tensor_meta = TensorMeta(
                name=name,
                shape=weight.shape,
                dtype=weight.dtype,
                chunk_offset=chunk_offset,
                chunk_size=chunk_size,
                offset=None,
            )
            yield (tensor_meta, buffer[chunk_offset : chunk_offset + chunk_size])
            chunk_offset += chunk_size


async def merge_weight_chunks(
    chunks: Generator[tuple[TensorMeta, torch.Tensor], None, None], bucket_size: int
) -> AsyncGenerator[tuple[str, torch.Tensor], None]:
    """Merge the weight chunks into the original weight.

    Args:
        chunks: The chunks generator.
        bucket_size: Max bucket size in bytes.

    Yields:
        A tuple of the name of the weight tensor and the tensor itself.
    """
    merge_name, merge_weight, merge_buffer, merge_offset = None, None, None, 0
    async for tensor_meta, chunk in chunks:
        assert chunk.dtype == torch.uint8, f"Chunk dtype must be uint8, but got {chunk.dtype}"
        nbytes = tensor_meta.shape.numel() * tensor_meta.dtype.itemsize

        # weight is small enough to fit in one bucket
        if nbytes <= bucket_size:
            assert merge_weight is None, f"Weight must be None, but got {merge_name}"
            name, weight = tensor_meta.name, chunk.view(tensor_meta.dtype).view(tensor_meta.shape)
            yield (name, weight)
            continue

        if merge_weight is None:
            assert tensor_meta.chunk_offset == 0, f"Chunk offset must be 0, but got {tensor_meta}"
            merge_name, merge_weight = (
                tensor_meta.name,
                torch.empty(tensor_meta.shape, dtype=tensor_meta.dtype, device=chunk.device),
            )
            merge_buffer = merge_weight.view(-1).view(torch.uint8)
            merge_offset = 0

        assert tensor_meta.name == merge_name
        assert merge_offset == tensor_meta.chunk_offset
        merge_buffer[tensor_meta.chunk_offset : tensor_meta.chunk_offset + tensor_meta.chunk_size] = chunk
        merge_offset += tensor_meta.chunk_size
        if tensor_meta.chunk_offset + tensor_meta.chunk_size == nbytes:
            yield (merge_name, merge_weight)
            merge_name, merge_weight, merge_buffer, merge_offset = None, None, None, 0
