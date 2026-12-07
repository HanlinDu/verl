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
import os
import threading
import time
import uuid
from dataclasses import dataclass
from typing import AsyncGenerator, Generator
from unittest.mock import patch

with patch("importlib.metadata.distributions", return_value=[]):
    import cupy as cp

import ray
import ray.util.collective as collective
import torch
import zmq
from ray.util.collective import collective as collective_impl
from ray.util.collective.collective_group import nccl_util

from verl.checkpoint_engine.base import (
    CheckpointEngine,
    CheckpointEngineRegistry,
    TensorMeta,
    merge_weight_chunks,
    split_weight_chunks,
)
from verl.checkpoint_engine.weight_sync import record_sync_event
from verl.utils.net_utils import get_free_port, is_valid_ipv6_address

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))
_PROCESS_INCARNATION = None
_NATIVE_CREATION_LOCK = threading.Lock()


@dataclass
class MasterMetadata:
    zmq_ip: str
    zmq_port: int


class BroadcastOperation:
    """Async broadcast operation with NCCL in separate thread.

    Args:
        rank (int): The rank of the current process.
        group_name (str): The name of the NCCL process group.
        bucket (cp.ndarray | torch.Tensor): The tensor to broadcast.
        metadata (dict[str, TensorMeta]): The metadata of the tensor.
        socket (zmq.Socket): The zeromq socket to communicate with master.
        topic (str): The topic to subscribe.
    """

    def __init__(
        self,
        rank: int,
        group_name: str,
        bucket: cp.ndarray | torch.Tensor,
        metadata: dict[str, TensorMeta],
        socket: zmq.Socket,
        topic: str,
    ) -> None:
        self.rank = rank
        self.group_name = group_name
        self.bucket = bucket
        self.metadata = metadata
        self.socket = socket
        self.topic = topic

        loop = asyncio.get_running_loop()
        self._task = loop.run_in_executor(None, self._run)

    def _run(self):
        # broadcast tensor meta via zeromq PUB/SUB
        if self.rank == 0:
            self.socket.send_string(self.topic, flags=zmq.SNDMORE)
            self.socket.send_pyobj(self.metadata)
        else:
            self.socket.recv_string()
            self.metadata = self.socket.recv_pyobj()

        # broadcast tensor via NCCL
        collective.broadcast(self.bucket, src_rank=0, group_name=self.group_name)

    async def wait_for_complete(self) -> dict[str, TensorMeta]:
        """Wait for the broadcast operation to complete.

        Returns:
            dict[str, TensorMeta]: The bucket meta after broadcast.
        """
        await self._task
        return self.metadata


@CheckpointEngineRegistry.register("nccl")
class NCCLCheckpointEngine(CheckpointEngine):
    """NCCL checkpoint engine with collective communication.

    Args:
        bucket_size (int): Bucket size in bytes to transfer multiple weights at one time. Note that we use
            two buffer to send and recv weights at same time, so the device memory overhead is 2 * bucket_size.
        group_name (str): The name of the NCCL process group. Defaults to "default".
        rebuild_group (bool): Whether to rebuild the NCCL process group in each update. Defaults to False.
        is_master (bool): Whether the current process is the master process. Defaults to False.
        rollout_dtype (torch.dtype): The dtype of the weights received from rollout workers. Defaults to torch.bfloat16.
    """

    def __init__(
        self,
        bucket_size: int,
        group_name: str = "default",
        rebuild_group: bool = False,
        is_master: bool = False,
        rollout_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.bucket_size = bucket_size
        self.group_name = group_name
        self.rebuild_group = rebuild_group
        self.rollout_dtype = rollout_dtype
        self.managed_group = False
        self.sync_context = None
        self._group_generation = None
        self._healthy = False
        self._sync_inflight = False
        self._native_group = None
        self._native_comms = None
        self._pending_native_comms = []
        self._native_init_incomplete = False
        self._closed = False
        self._close_error = None
        self._destruction_error = None
        self._zmq_context = None
        self.socket = None

        # start zeromq server for broadcasting bucket tensor metadata
        self.is_master = is_master
        self.topic = "bucket_metadata"
        if self.is_master:
            self._start_zmq_server()

    def prepare(
        self, managed_group: bool = False, role: str = None, role_rank: int = None, sync_context: dict | None = None
    ) -> MasterMetadata | dict:
        if managed_group:
            self.managed_group = True
            if self._closed or self._sync_inflight:
                raise RuntimeError("Checkpoint engine is closed or still synchronizing")
            version = (sync_context or {}).get("weight_version")
            if isinstance(version, bool) or not isinstance(version, int) or version < 0:
                raise ValueError("Managed checkpoint preparation requires explicit actual weight_version")
            global _PROCESS_INCARNATION
            if _PROCESS_INCARNATION is None:
                _PROCESS_INCARNATION = uuid.uuid4().hex
            if not hasattr(self, "_incarnation"):
                self._incarnation = _PROCESS_INCARNATION
                self._engine_id = uuid.uuid4().hex
            runtime = ray.get_runtime_context()
            if not runtime.get_actor_id() or not runtime.get_node_id():
                raise RuntimeError("Managed checkpoint engine requires actual Ray actor/node identity")
            gpu_ids = tuple(str(value) for value in ray.get_gpu_ids())
            if len(gpu_ids) != 1:
                raise RuntimeError("Managed NCCL checkpoint engine requires exactly one assigned physical GPU")
            device = torch.cuda.current_device()
            device_uuid = getattr(torch.cuda.get_device_properties(device), "uuid", None)
            self._member = {
                "actor_id": str(runtime.get_actor_id()),
                "incarnation": self._incarnation,
                "engine_id": self._engine_id,
                "node_id": str(runtime.get_node_id()),
                "physical_gpu_ids": gpu_ids,
                "device_uuid": str(device_uuid) if device_uuid is not None else None,
                "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "role": role,
                "role_rank": role_rank,
                "transport": "ray_nccl_gpu_direct",
                "is_master": self.is_master,
            }
            self.sync_context = dict(
                sync_context or {},
                member=self._member,
                group_name=self.group_name,
                cached_group_generation=self._group_generation,
            )
            record_sync_event(self.sync_context, "buffers_prepare_begin")
        # For master process, use cupy instead of torch to avoid memory register error
        # when `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
        if self.is_master:
            self.send_buf = cp.zeros(self.bucket_size, dtype=cp.uint8)
            self.recv_buf = cp.zeros(self.bucket_size, dtype=cp.uint8)
        else:
            self.send_buf = torch.zeros(self.bucket_size, dtype=torch.uint8, device="cuda")
            self.recv_buf = torch.zeros(self.bucket_size, dtype=torch.uint8, device="cuda")
        if managed_group:
            record_sync_event(self.sync_context, "buffers_prepare_success")

        metadata = MasterMetadata(zmq_ip=self.ip, zmq_port=self.listen_port) if self.is_master else None
        if not managed_group:
            return metadata
        return {
            "checkpoint_metadata": metadata,
            "member": self._member,
            "group_name": self.group_name,
            "group_state": self._group_state(),
        }

    def finalize(self):
        """Destroy the NCCL process group if rebuild_group is True.

        Idempotent: with ``rebuild_group=True`` this runs after every ``update_weights`` (setting
        ``rank`` to None) and again from ``reconfigure_checkpoint_engine`` when a resize retires the engine.
        """
        if self.managed_group:
            failure = None
            try:
                if getattr(self, "rank", -1) >= 0:
                    self._assert_native_unchanged()
                if self.rebuild_group and not self._reuse_group:
                    self._destroy_managed_group(reason="per_sync_finalize")
                self._healthy = self._group_generation is not None
                self._sync_inflight = False
            except BaseException as exc:
                failure = exc
                raise
            finally:
                self.send_buf = None
                self.recv_buf = None
                torch.cuda.empty_cache()
                try:
                    record_sync_event(self.sync_context, "buffers_released")
                except Exception as recording_error:
                    if failure is None:
                        raise
                    if hasattr(failure, "add_note"):
                        failure.add_note(f"Buffer release recording also failed: {recording_error!r}")
                    else:
                        logger.exception("Buffer release recording also failed")
            return
        if self.rebuild_group:
            rank = getattr(self, "rank", None)
            if rank is not None and rank >= 0:
                collective.destroy_collective_group(self.group_name)
            self.rank = None
            self.world_size = None

        self.send_buf = None
        self.recv_buf = None

        torch.cuda.empty_cache()

    @classmethod
    def build_topology(cls, actor_wg_world_size: int, rollout_world_size: int, metadata: list[dict]):
        actor_wg_kwargs = {
            "rank": [0] + [-1] * (actor_wg_world_size - 1),
            "world_size": [rollout_world_size + 1] * actor_wg_world_size,
            "master_metadata": [metadata[0]] * actor_wg_world_size,
        }
        rollout_kwargs = {
            "rank": list(range(1, rollout_world_size + 1)),
            "world_size": [rollout_world_size + 1] * rollout_world_size,
            "master_metadata": [metadata[0]] * rollout_world_size,
        }
        return actor_wg_kwargs, rollout_kwargs

    def _registered_group(self):
        # get_group_handle is intentionally forbidden here: it auto-creates missing groups.
        manager = getattr(collective_impl, "_group_mgr", None)
        registry = getattr(manager, "_name_group_map", None)
        if not isinstance(registry, dict):
            raise RuntimeError("Unsupported Ray NCCL registry binding; cannot verify native ownership")
        return registry.get(self.group_name)

    @staticmethod
    def _native_snapshot(group):
        resources = getattr(group, "_dev_comm_map", None)
        if not isinstance(resources, dict):
            raise RuntimeError("Unsupported or destroyed Ray NCCL native resource map")
        return tuple((key, tuple(comms)) for key, comms in resources.items() if comms)

    def _native_evidence(self):
        return {
            "registered_object_id": id(self._native_group) if self._native_group is not None else None,
            "native_resources": [
                {"key": str(key), "object_ids": [id(comm) for comm in comms]}
                for key, comms in (self._native_comms or ())
            ],
            "pending_native_object_ids": [id(comm) for comm in self._pending_native_comms],
            "ray_version": getattr(ray, "__version__", "unknown"),
            "native_binding": "ray._group_mgr._name_group_map/NCCLGroup._dev_comm_map",
        }

    def _assert_native_unchanged(self):
        group = self._registered_group()
        if group is None or group is not self._native_group:
            raise RuntimeError("Checkpoint native group registration was lost or replaced")
        if group.rank != self.rank or group.world_size != self.world_size:
            raise RuntimeError("Checkpoint native group rank/world size changed")
        current = self._native_snapshot(group)
        previous = self._native_comms
        if not current or previous is None or len(current) != len(previous):
            raise RuntimeError("Checkpoint native communicator resources were lost or replaced")
        for (key, comms), (old_key, old_comms) in zip(current, previous, strict=True):
            if (
                key != old_key
                or len(comms) != len(old_comms)
                or any(comm is not old for comm, old in zip(comms, old_comms, strict=True))
            ):
                raise RuntimeError("Checkpoint native communicator object changed")

    def _group_state(self):
        if self._group_generation is None:
            status = "empty" if self._registered_group() is None else "invalid"
        elif not self._healthy or self._sync_inflight or self._closed:
            status = "invalid"
        elif getattr(self, "rank", -1) < 0:
            status = "healthy" if self._registered_group() is None else "invalid"
        else:
            try:
                self._assert_native_unchanged()
                status = "healthy"
            except RuntimeError:
                status = "invalid"
        return {"status": status, "generation": self._group_generation, **self._native_evidence()}

    def _destroy_managed_group(self, reason):
        rank = getattr(self, "rank", None)
        if self._destruction_error is not None:
            raise self._destruction_error
        if (rank is None or rank < 0) and self._native_group is None and self._registered_group() is None:
            self._group_generation = None
            record_sync_event(self.sync_context, "group_empty", reason=reason, rank=rank)
            self.rank = None
            self.world_size = None
            return
        group = self._registered_group()
        owned = self._native_group
        if owned is None and group is None:
            self._group_generation = None
            record_sync_event(self.sync_context, "group_close_empty", reason=reason)
            return
        if owned is not None and group is None and getattr(owned, "_dev_comm_map", "missing") is None:
            record_sync_event(
                self.sync_context,
                "group_already_released",
                reason=reason,
                **self._native_evidence(),
            )
            self._native_group = None
            self._native_comms = None
            self._pending_native_comms = []
            self._group_generation = None
            self.rank = None
            self.world_size = None
            return
        # An absent registry after Ray's unregister-before-destroy is not cleanup evidence.
        if owned is None or (group is not None and group is not owned):
            raise RuntimeError("Cannot confirm checkpoint native group ownership during destruction")
        evidence = self._native_evidence()
        errors = []

        def record(event, **fields):
            try:
                record_sync_event(self.sync_context, event, reason=reason, **evidence, **fields)
            except Exception as exc:
                errors.append(exc)

        record("native_group_destroy_begin")
        try:
            mapped = {id(comm) for _, comms in self._native_snapshot(owned) for comm in comms}
        except Exception as exc:
            errors.append(exc)
            mapped = set()
        # Include retained original objects if the live map was unexpectedly replaced, plus partial creations.
        retained = [comm for _, comms in (self._native_comms or ()) for comm in comms]
        retained.extend(self._pending_native_comms)
        unmapped = {id(comm): comm for comm in retained if id(comm) not in mapped}
        for comm in unmapped.values():
            record("native_communicator_destroy_begin", native_object_id=id(comm), evidence_scope="native_destroy_call")
            try:
                comm.destroy()
            except Exception as exc:
                errors.append(exc)
                record("native_communicator_destroy_failure", native_object_id=id(comm), error=repr(exc))
            else:
                record("native_communicator_destroy_success", native_object_id=id(comm))
        try:
            if group is None:
                owned.destroy_group()
            else:
                collective.destroy_collective_group(self.group_name)
            if self._registered_group() is not None or getattr(owned, "_dev_comm_map", "missing") is not None:
                raise RuntimeError("Ray NCCL native destruction did not release the resource map")
        except Exception as exc:
            errors.append(exc)
        if self._native_init_incomplete:
            errors.append(RuntimeError("NCCL initialization resources cannot be confirmed released"))
        if errors:
            record(
                "native_group_destroy_failure",
                evidence_scope="ray_group_destroy_and_native_map_release",
                errors=[repr(exc) for exc in errors],
            )
            self._destruction_error = RuntimeError(f"NCCL native cleanup failed: {errors!r}")
            raise self._destruction_error from errors[0]
        record("native_group_destroy_success", evidence_scope="ray_group_destroy_and_native_map_release")
        if errors:
            self._destruction_error = RuntimeError(f"NCCL native cleanup evidence recording failed: {errors!r}")
            raise self._destruction_error from errors[0]
        self._native_group = None
        self._native_comms = None
        self._pending_native_comms = []
        self._group_generation = None
        self.rank = None
        self.world_size = None

    def _close_metadata_socket(self):
        socket, context = self.socket, self._zmq_context
        self.socket = None
        self._zmq_context = None
        try:
            if socket is not None:
                socket.close(linger=0)
        finally:
            if context is not None:
                context.term()

    def close(self, reason: str = "shutdown", expected_incarnation: str | None = None):
        """Release without constructing an engine/group, with sticky cleanup failures."""
        identity_error = None
        if expected_incarnation is not None and getattr(self, "_incarnation", None) != expected_incarnation:
            identity_error = RuntimeError(
                "Checkpoint member incarnation changed; old resources cannot be confirmed released"
            )
        if not self.managed_group and identity_error is None:
            return
        if self._closed:
            if self._close_error is not None:
                raise self._close_error
            return
        self._closed = True
        self._healthy = False
        errors = [identity_error] if identity_error is not None else []
        try:
            self._destroy_managed_group(reason)
        except Exception as exc:
            errors.append(exc)
        try:
            self._close_metadata_socket()
        except Exception as exc:
            errors.append(exc)
        self.send_buf = None
        self.recv_buf = None
        self._sync_inflight = False
        try:
            torch.cuda.empty_cache()
            record_sync_event(self.sync_context, "buffers_released", reason=reason)
        except Exception as exc:
            errors.append(exc)
        if errors:
            self._close_error = RuntimeError(f"Checkpoint engine cleanup failed: {errors!r}")
            raise self._close_error from errors[0]
        try:
            record_sync_event(self.sync_context, "engine_close_success", reason=reason)
        except Exception as exc:
            self._close_error = exc
            raise

    def _start_zmq_server(self):
        self.ip = ray.util.get_node_ip_address().strip("[]")
        self.listen_port, _ = get_free_port(self.ip)

        context = zmq.Context()
        self._zmq_context = context
        self.socket = context.socket(zmq.PUB)
        if is_valid_ipv6_address(self.ip):
            address = f"tcp://[{self.ip}]:{self.listen_port}"
            self.socket.setsockopt(zmq.IPV6, 1)
        else:
            address = f"tcp://{self.ip}:{self.listen_port}"

        self.socket.bind(address)

    def _connect_zmq_client(self, metadata: MasterMetadata):
        assert not self.is_master, "Master process should not connect to other processes."
        if self.managed_group:
            self._close_metadata_socket()
        context = zmq.Context()
        self.socket = context.socket(zmq.SUB)
        self._zmq_context = context
        if is_valid_ipv6_address(metadata.zmq_ip):
            address = f"tcp://[{metadata.zmq_ip}]:{metadata.zmq_port}"
            self.socket.setsockopt(zmq.IPV6, 1)
        else:
            address = f"tcp://{metadata.zmq_ip}:{metadata.zmq_port}"

        self.socket.connect(address)
        self.socket.setsockopt_string(zmq.SUBSCRIBE, self.topic)

    def init_process_group(
        self,
        rank: int,
        world_size: int,
        master_metadata: MasterMetadata,
        reuse_group: bool = False,
        sync_context: dict | None = None,
    ):
        """Initialize the NCCL process group.

        Args:
            rank (int): The rank of the current process.
            world_size (int): The total number of processes.
        """
        if sync_context is not None:
            return self._init_managed_process_group(rank, world_size, master_metadata, reuse_group, sync_context)
        if self.managed_group:
            raise ValueError("Managed checkpoint initialization requires sync_context")
        # For actor workers other than rank 0, their rank should be -1.
        if rank < 0:
            self.rank = rank
            self.world_size = world_size
            return

        if self.rebuild_group or not collective.is_group_initialized(self.group_name):
            collective.init_collective_group(world_size, rank, "nccl", self.group_name)
            self.rank = rank
            self.world_size = world_size
        else:
            assert self.rank == rank, f"rank {rank} is not equal to self.rank {self.rank}"
            assert self.world_size == world_size, (
                f"world_size {world_size} is not equal to self.world_size {self.world_size}"
            )

        if self.rank > 0:
            self._connect_zmq_client(master_metadata)
        collective.barrier(self.group_name)

        logger.info(f"init_process_group rank: {self.rank}, world_size: {self.world_size}")

    def _init_managed_process_group(self, rank, world_size, master_metadata, reuse_group, context):
        self.sync_context = context
        if not self.managed_group or self._closed:
            raise RuntimeError("Managed checkpoint engine was not prepared or was closed")
        member = context["member"]
        expected_rank = (
            (0 if member["role_rank"] == 0 else -1) if member["role"] == "actor" else member["role_rank"] + 1
        )
        if context["group_name"] != self.group_name or member != self._member:
            raise RuntimeError("Checkpoint initialization identity differs from prepared member")
        if rank != expected_rank or context["rank"] != rank or context["world_size"] != world_size:
            raise RuntimeError("Checkpoint initialization rank/topology differs from prepared role")
        self._reuse_group = reuse_group
        action = context["group_action"]
        generation = context["group_generation"]
        if action == "reuse":
            if self._group_state()["status"] != "healthy" or self._group_generation != generation:
                raise RuntimeError("Cannot reuse an unhealthy checkpoint generation")
            if self.rank != rank or self.world_size != world_size:
                raise RuntimeError("Checkpoint rank/world size changed without close")
        elif action == "create":
            if self._group_generation is not None or self._registered_group() is not None:
                raise RuntimeError("Cannot overwrite a live checkpoint generation")
        else:
            raise ValueError(f"Unknown checkpoint group action {action}")
        self._healthy = False
        self._sync_inflight = True
        self._group_generation = generation
        self.rank, self.world_size = rank, world_size
        if rank < 0:
            record_sync_event(context, "actor_role_ready", group_action=action)
            return
        try:
            if action == "create":
                record_sync_event(context, "group_register_begin")
                try:
                    collective.init_collective_group(world_size, rank, "nccl", self.group_name)
                finally:
                    try:
                        self._native_group = self._registered_group()
                    except Exception:
                        # Registration failure stays the primary error; an unsupported binding still fails closed.
                        self._native_group = None
                if self._native_group is None:
                    raise RuntimeError("Ray did not register the checkpoint group")
                self._native_comms = self._native_snapshot(self._native_group)
                record_sync_event(
                    context, "group_register_success", evidence_scope="registration_only", **self._native_evidence()
                )
            else:
                self._assert_native_unchanged()
            if rank > 0:
                self._connect_zmq_client(master_metadata)
            # Ray registers first and lazily constructs native resources inside the existing barrier.
            if action == "create":
                if not _NATIVE_CREATION_LOCK.acquire(blocking=False):
                    raise RuntimeError("Concurrent/reentrant managed NCCL initialization is unsupported")
                owner_thread = threading.get_ident()
                create = nccl_util.create_nccl_communicator

                observation_error = None

                def remember_recording_error(recording_error):
                    nonlocal observation_error
                    if observation_error is None:
                        observation_error = recording_error

                def observed_create(*args, **kwargs):
                    # Another thread's collective must not inherit this group's ownership/context.
                    if threading.get_ident() != owner_thread:
                        return create(*args, **kwargs)
                    try:
                        record_sync_event(
                            context, "native_communicator_create_begin", evidence_scope="native_create_call"
                        )
                    except Exception as recording_error:
                        # Never interrupt ncclGroupStart/groupEnd or Ray's cache insertion.
                        remember_recording_error(recording_error)
                    try:
                        comm = create(*args, **kwargs)
                    except BaseException as exc:
                        try:
                            record_sync_event(
                                context,
                                "native_communicator_create_failure",
                                evidence_scope="native_create_call",
                                error=repr(exc),
                            )
                        except Exception as recording_error:
                            remember_recording_error(recording_error)
                            if hasattr(exc, "add_note"):
                                exc.add_note(f"Native creation failure recording also failed: {recording_error!r}")
                            else:
                                logger.exception("Native creation failure recording also failed")
                        raise
                    self._pending_native_comms.append(comm)
                    try:
                        record_sync_event(
                            context,
                            "native_communicator_create_success",
                            evidence_scope="native_create_call",
                            native_object_id=id(comm),
                        )
                    except Exception as recording_error:
                        remember_recording_error(recording_error)
                    return comm

                try:
                    with patch.object(nccl_util, "create_nccl_communicator", observed_create):
                        self._native_init_incomplete = True
                        collective.barrier(self.group_name)
                finally:
                    # patch restores the original factory even if native creation fails midway.
                    _NATIVE_CREATION_LOCK.release()
                self._native_comms = self._native_snapshot(self._native_group)
                if not self._native_comms:
                    raise RuntimeError("NCCL barrier did not create native communicator resources")
                mapped = {id(comm) for _, comms in self._native_comms for comm in comms}
                if any(id(comm) not in mapped for comm in self._pending_native_comms):
                    raise RuntimeError("Created NCCL communicator is absent from Ray's native resource map")
                self._pending_native_comms = []
                self._native_init_incomplete = False
                if observation_error is not None:
                    raise observation_error
                record_sync_event(
                    context,
                    "native_group_ready",
                    evidence_scope="barrier_after_native_create",
                    **self._native_evidence(),
                )
            else:
                collective.barrier(self.group_name)
                self._assert_native_unchanged()
                record_sync_event(
                    context,
                    "native_group_reuse",
                    evidence_scope="native_reuse_verified",
                    **self._native_evidence(),
                )
        except BaseException as exc:
            try:
                record_sync_event(context, "group_init_failure", error=repr(exc), **self._native_evidence())
            except Exception as recording_error:
                if hasattr(exc, "add_note"):
                    exc.add_note(f"Checkpoint initialization failure recording also failed: {recording_error!r}")
                else:
                    logger.exception("Checkpoint initialization failure recording also failed")
            raise

    @torch.no_grad()
    async def send_weights(
        self,
        weights: Generator[tuple[str, torch.Tensor], None, None],
        global_steps: int | None = None,
    ):
        """Send the weights of the model.

        Args:
            weights: A generator that yields the name of the weight tensor and the tensor itself.
        """
        assert self.rank <= 0, "Trainer workers other than rank 0 should not send weights."

        # For actor rank other than 0, consume weights without sending.
        if self.rank < 0:
            for name, weight in weights:
                pass
            return

        send_buf, recv_buf = self.send_buf, self.recv_buf
        broadcast_op = None

        start_time = time.time()
        bucket_meta: dict[str, TensorMeta] = {}
        offset = 0
        async for tensor_meta, chunk in split_weight_chunks(weights, self.bucket_size):
            # fill the tensor bucket
            if offset + tensor_meta.chunk_size > self.bucket_size:
                torch.cuda.synchronize()

                # wait previous broadcast op finish
                if broadcast_op is not None:
                    await broadcast_op.wait_for_complete()

                broadcast_op = BroadcastOperation(
                    rank=self.rank,
                    group_name=self.group_name,
                    bucket=send_buf,
                    metadata={"bucket_meta": bucket_meta, "is_last": False},
                    socket=self.socket,
                    topic=self.topic,
                )

                # swap send_buf and recv_buf
                send_buf, recv_buf = recv_buf, send_buf
                bucket_meta = {}
                offset = 0

            assert offset + tensor_meta.chunk_size <= self.bucket_size
            assert tensor_meta.name not in bucket_meta

            tensor_meta.offset = offset
            bucket_meta[tensor_meta.name] = tensor_meta
            send_buf[offset : offset + tensor_meta.chunk_size] = cp.asarray(chunk)
            offset += tensor_meta.chunk_size

        # broadcast last bucket
        torch.cuda.synchronize()
        if broadcast_op is not None:
            await broadcast_op.wait_for_complete()

        broadcast_op = BroadcastOperation(
            rank=self.rank,
            group_name=self.group_name,
            bucket=send_buf,
            metadata={"bucket_meta": bucket_meta, "is_last": True},
            socket=self.socket,
            topic=self.topic,
        )
        await broadcast_op.wait_for_complete()
        logger.info(f"Rank {self.rank} send weights done, time cost: {time.time() - start_time:.2f}s")

    @torch.no_grad()
    async def receive_weights(
        self,
        global_steps: int | None = None,
    ) -> AsyncGenerator[tuple[str, torch.Tensor], None]:
        """Receive the weights of the model.

        Yields:
            A tuple of the name of the weight tensor and the tensor itself.
        """
        async for name, weight in merge_weight_chunks(self._receive_weight_chunks(), self.bucket_size):
            yield name, weight

    async def _receive_weight_chunks(self) -> AsyncGenerator[tuple[str, torch.Tensor], None]:
        """Receive the weight chunks of the model.

        Yields:
            A tuple of the name of the weight tensor and the chunk itself.
        """
        assert self.rank > 0, "Rank 0 should not receive weights."
        send_buf, recv_buf = self.send_buf, self.recv_buf
        total_bytes, total_params = 0, 0

        # receive first bucket
        start_time = time.time()
        broadcast_op = BroadcastOperation(
            rank=self.rank,
            group_name=self.group_name,
            bucket=recv_buf,
            metadata=None,
            socket=self.socket,
            topic=self.topic,
        )
        metadata = await broadcast_op.wait_for_complete()
        total_bytes += self.bucket_size
        total_params += len(metadata["bucket_meta"])

        # swap send_buf and recv_buf
        send_buf, recv_buf = recv_buf, send_buf
        while not metadata["is_last"]:
            # 1. receive next bucket
            broadcast_op = BroadcastOperation(
                rank=self.rank,
                group_name=self.group_name,
                bucket=recv_buf,
                metadata=None,
                socket=self.socket,
                topic=self.topic,
            )

            # 2. yield tensor from send_buf
            for name, tensor_meta in metadata["bucket_meta"].items():
                tensor = send_buf[tensor_meta.offset : tensor_meta.offset + tensor_meta.chunk_size]
                yield tensor_meta, tensor

            # 3. wait for next bucket broadcast finish
            metadata = await broadcast_op.wait_for_complete()
            total_bytes += self.bucket_size
            total_params += len(metadata["bucket_meta"])

            # 4. swap send_buf and recv_buf
            torch.cuda.synchronize()  # sync non-blocking copy
            send_buf, recv_buf = recv_buf, send_buf

        # yield tensor from send_buf
        for name, tensor_meta in metadata["bucket_meta"].items():
            tensor = send_buf[tensor_meta.offset : tensor_meta.offset + tensor_meta.chunk_size]
            yield tensor_meta, tensor

        time_cost = time.time() - start_time
        bandwidth = total_bytes / time_cost / (1024 * 1024 * 1024)
        logger.info(
            f"Rank {self.rank} receive weights done, total_params: {total_params}, "
            f"time cost: {time_cost:.2f}s, bandwidth: {bandwidth:.2f} GB/s"
        )
