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
"""
Utility classes for manage and request LLM servers:
- LLMServerManager: manage life-cycle of LLM servers, including launch, tear-down replicas.
- LLMServerClient: proxy client to request LLM servers, used by AgentLoopWorker.
- GlobalRequestLoadBalancer: global load balancer for LLMServerClient.
"""

import asyncio
import logging
import os
from typing import Any, Optional
from uuid import uuid4

import ray
import torch
from cachetools import LRUCache
from omegaconf import DictConfig

from verl.single_controller.ray.base import RayResourcePool, RayWorkerGroup, split_resource_pool
from verl.utils import normalize_token_ids
from verl.utils.ray_utils import auto_await
from verl.utils.rollout_trace import rollout_trace_op
from verl.utils.unified_trace import attach_trace, current_trace
from verl.utils.unified_trace_request import current_request_scope, trace_context
from verl.workers.rollout.replica import RolloutReplica, TokenOutput, get_rollout_replica_class
from verl.workers.rollout.utils import update_prometheus_config

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

DEFAULT_ROUTING_CACHE_SIZE = 10000


@ray.remote
class GlobalRequestLoadBalancer:
    """Global sticky-session + in-flight load balancer shared by all AgentLoopWorkers.

    When a sticky session points to a removed server, the cache entry is
    automatically invalidated and a new server is selected.

    Key features:
    - **Atomic acquire**: ``acquire_server()`` returns ``(server_id, handle)``
    - **Sticky Session**: Uses LRUCache to map request_id → server_id, ensuring
      multi-turn conversations route to the same server.
    - **Least-loaded Selection**: When no sticky session exists, selects the
      server with the fewest in-flight requests.
    - **Deterministic Routing**: When ``full_determinism=True``, tie-breaking
      among equally-loaded servers uses ``hash(request_id)`` so the same
      request always routes to the same server across runs.
    - **Dynamic Server Management**: Supports add/remove servers at runtime
      for hybrid scaling.
    """

    def __init__(
        self,
        servers: dict[str, ray.actor.ActorHandle],
        max_cache_size: int = DEFAULT_ROUTING_CACHE_SIZE,
        full_determinism: bool = False,
        trace_context: dict | None = None,
    ):
        if not servers:
            raise ValueError("servers must be non-empty")

        self._servers: dict[str, ray.actor.ActorHandle] = dict(servers)
        self._inflight_requests: dict[str, int] = {sid: 0 for sid in servers}
        self._request_id_to_server: LRUCache = LRUCache(maxsize=max_cache_size)
        self._full_determinism = full_determinism
        self._trace = attach_trace(trace_context)

    def acquire_server(self, request_id: str, trace_fields: dict | None = None) -> tuple[str, ray.actor.ActorHandle]:
        """Acquire a server for the given request (sticky + least-loaded).

        Allocator-side ``allocator_recv``/``allocator_reply`` are emitted here,
        not approximated by the client.  ``trace_fields`` is JSON serializable
        request lineage supplied by the agent-loop worker.
        """
        trace = self._trace
        scope = trace_fields if trace is not None and trace_fields else None
        if scope is not None:
            trace.mark("allocator_recv", **scope, replica_id=None)
        # Try sticky session first
        if request_id in self._request_id_to_server:
            server_id = self._request_id_to_server[request_id]
            # Check if server is still in the active pool
            if server_id in self._inflight_requests:
                self._inflight_requests[server_id] += 1
                if scope is not None:
                    trace.mark("allocator_reply", **scope, replica_id=server_id)
                return server_id, self._servers[server_id]
            # Server was removed, clear stale cache entry and re-select
            del self._request_id_to_server[request_id]

        # Select new server (least-loaded among available)
        if not self._inflight_requests:
            raise RuntimeError("No available servers in load balancer")

        min_count = min(self._inflight_requests.values())
        candidates = [sid for sid, count in self._inflight_requests.items() if count == min_count]
        if len(candidates) == 1:
            server_id = candidates[0]
        elif self._full_determinism:
            # Deterministic tie-breaking: same request_id → same server across runs
            server_id = candidates[hash(request_id) % len(candidates)]
        else:
            server_id = candidates[0]
        self._request_id_to_server[request_id] = server_id
        self._inflight_requests[server_id] += 1
        if scope is not None:
            trace.mark("allocator_reply", **scope, replica_id=server_id)
        return server_id, self._servers[server_id]

    def flush_trace(self) -> None:
        """Publish allocator-side events at a batch boundary, never per request."""
        if self._trace is not None:
            self._trace.flush()

    def release_server(self, server_id: str) -> None:
        """Release a server after a request completes."""
        if server_id not in self._inflight_requests:
            return
        if self._inflight_requests[server_id] > 0:
            self._inflight_requests[server_id] -= 1

    def add_servers(self, servers: dict[str, ray.actor.ActorHandle]) -> None:
        """Atomically add multiple servers to the load balancer pool.

        This is more efficient than calling :meth:`add_server` in a loop
        because it performs a single bulk update on the internal state.

        Args:
            servers: Dict mapping server_id → actor_handle for all servers
                to register.
        """
        for sid, handle in servers.items():
            self._inflight_requests[sid] = 0
            self._servers[sid] = handle
        logger.info(f"[GlobalLoadBalancer] added {len(servers)} servers")

    def remove_servers(self, server_ids: list[str]) -> None:
        """Atomically remove multiple servers from the load balancer pool.

        More efficient than calling :meth:`remove_server` in a loop.

        Args:
            server_ids: List of server identifiers to remove.
        """
        for sid in server_ids:
            self._inflight_requests.pop(sid, None)
            self._servers.pop(sid, None)
        logger.info(f"[GlobalLoadBalancer] removed {len(server_ids)} servers")

    def get_inflight_count(self, server_id: str) -> int:
        """Get number of in-flight requests for a server."""
        return self._inflight_requests.get(server_id, 0)

    def get_all_servers(self) -> list[str]:
        """Get list of all active server IDs."""
        return list(self._inflight_requests.keys())

    def get_status(self) -> dict:
        """Return current load balancer state for debugging."""
        return {
            "servers": dict(self._inflight_requests),
            "total_inflight": sum(self._inflight_requests.values()),
            "active_servers": len(self._inflight_requests),
            "registered_handles": list(self._servers.keys()),
        }


class LLMServerClient:
    """
    A class to manage multiple OpenAI compatible LLM servers. This class provides
    - Load balance: least in-flight requests load balancing via global coordination
    - Sticky session: send multi-turn chat completions to same server for automatic prefix caching
    """

    def __init__(
        self,
        config: DictConfig,
        load_balancer_handle: ray.actor.ActorHandle = None,
        **kwargs,
    ):
        """Initialize the LLMServerClient.

        Args:
            config (DictConfig): whole config for main entrypoint.
            load_balancer_handle (ray.actor.ActorHandle): shared global load balancer actor
                that also holds the server-handle registry. Optional; subclasses that
                manage server routing externally can pass None.
        """
        self.config = config
        self._load_balancer = load_balancer_handle

    async def _acquire_server(
        self, request_id: str, trace_fields: dict | None = None
    ) -> tuple[str, ray.actor.ActorHandle]:
        # Atomic acquire: returns (server_id, handle) in one Ray RPC.
        if trace_fields is None:
            server_id, handle = await self._load_balancer.acquire_server.remote(request_id=request_id)
        else:
            server_id, handle = await self._load_balancer.acquire_server.remote(
                request_id=request_id, trace_fields=trace_fields
            )
        return server_id, handle

    def _release_server(self, server_id: str) -> None:
        # Fire-and-forget: release is just a counter decrement, no need to await.
        # Awaiting here risks blocking the finally clause if the LB actor is unresponsive.
        self._load_balancer.release_server.remote(server_id=server_id)

    @rollout_trace_op
    async def generate(
        self,
        request_id,
        *,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        image_data: Optional[list[Any]] = None,
        video_data: Optional[list[Any]] = None,
        audio_data: Optional[list[Any]] = None,
        mm_processor_kwargs: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ) -> TokenOutput:
        """Generate tokens from prompt ids.

        Args:
            request_id (str): request id for sticky session.
            prompt_ids (List[int]): List of prompt token ids.
            sampling_params (Dict[str, Any]): Sampling parameters for the chat completion.

        Returns:
            TokenOutput | DiffusionOutput: token or diffusion output
        """
        trace = current_trace()
        scope = current_request_scope() if trace is not None else None
        trace_fields = None
        if scope is not None:
            scope["turn"] = int(scope.get("turn", -1)) + 1
            scope["prompt_tokens"] = len(prompt_ids)
            scope["response_tokens"] = None
            scope["replica_id"] = None
            trace.mark("client_enter", **scope)
            trace.mark("allocator_req", **scope)
            trace_fields = {
                "batch": scope["batch"],
                "worker": scope["worker"],
                "req": scope["req"],
                "sample_index": scope["sample_index"],
                "rollout_n": scope["rollout_n"],
                "priority": scope["priority"],
                "turn": scope["turn"],
                "prompt_tokens": len(prompt_ids),
            }
        server_id, server = await self._acquire_server(request_id, trace_fields=trace_fields)
        if scope is not None:
            scope["replica_id"] = server_id
            trace.mark("dispatch", **scope)
        try:
            multimodal_kwargs = {}
            if audio_data is not None:
                multimodal_kwargs["audio_data"] = audio_data
            if mm_processor_kwargs:
                multimodal_kwargs["mm_processor_kwargs"] = mm_processor_kwargs
            # priority is only supported by vLLM rollout server.
            priority = kwargs.pop("priority", 0)
            priority_kwargs = (
                {"priority": priority} if priority != 0 and self.config.actor_rollout_ref.rollout.name == "vllm" else {}
            )

            output: TokenOutput = await server.generate.remote(
                request_id=uuid4().hex,  # use new request_id for each turn
                prompt_ids=prompt_ids,
                sampling_params=sampling_params,
                image_data=image_data,
                video_data=video_data,
                **multimodal_kwargs,
                **priority_kwargs,
                **kwargs,
            )
            global_steps = output.extra_fields.get("global_steps")
            output.extra_fields.setdefault("min_global_steps", global_steps)
            output.extra_fields.setdefault("max_global_steps", global_steps)
            if scope is not None:
                scope["response_tokens"] = len(output.token_ids)
                trace.mark("client_complete", **scope)
                trace.mark("client_reply", **scope)
            return output
        finally:
            self._release_server(server_id)


class FullyAsyncLLMServerClient(LLMServerClient):
    """FullyLLMServerClient supports resume generation on partial rollout, making rollout interruption
    invisible to the AgentLoop.
    """

    @rollout_trace_op
    async def generate(
        self,
        request_id,
        *,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        image_data: Optional[list[Any]] = None,
        video_data: Optional[list[Any]] = None,
        audio_data: Optional[list[Any]] = None,
        mm_processor_kwargs: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ) -> TokenOutput:
        """Generate tokens from prompt ids.

        Args:
            request_id (str): request id for sticky session.
            prompt_ids (List[int]): List of prompt token ids.
            sampling_params (Dict[str, Any]): Sampling parameters for the chat completion.
            image_data (Optional[List[Any]]): Image data for the chat completion.
            video_data (Optional[List[Any]]): Video data for the chat completion.
            audio_data (Optional[List[Any]]): Audio data for the chat completion.
            mm_processor_kwargs (Optional[Dict[str, Any]]): Multimodal processor kwargs.

        Returns:
            TokenOutput: token output
        """
        prompt_ids = normalize_token_ids(prompt_ids)

        limit_key = None
        if "max_tokens" in sampling_params:
            limit_key = "max_tokens"
        elif "max_new_tokens" in sampling_params:
            limit_key = "max_new_tokens"
        original_max_tokens = sampling_params.get(limit_key) if limit_key else None

        final_output = TokenOutput(
            token_ids=[],
            log_probs=[],
            num_preempted=0,
        )
        min_global_steps, max_global_steps = None, None

        while True:
            # 1. generate tokens
            output = await super().generate(
                request_id=request_id,
                prompt_ids=prompt_ids + final_output.token_ids,
                sampling_params=sampling_params,
                image_data=image_data,
                video_data=video_data,
                audio_data=audio_data,
                mm_processor_kwargs=mm_processor_kwargs,
                **kwargs,
            )

            # 2. merge output into final_output
            final_output.token_ids.extend(output.token_ids)
            if output.log_probs is not None:
                final_output.log_probs.extend(output.log_probs)
            # On partial rollout resume the model version may differ, so keep
            # existing routing and only append routing for newly generated tokens.
            if output.routed_experts is not None and len(output.token_ids) > 0:
                if final_output.routed_experts is None:
                    final_output.routed_experts = output.routed_experts
                else:
                    final_output.routed_experts = torch.cat(
                        [final_output.routed_experts, output.routed_experts[-len(output.token_ids) :]],
                        dim=0,
                    )
            if output.num_preempted is not None:
                final_output.num_preempted += output.num_preempted
            final_output.stop_reason = output.stop_reason

            # update model weights version
            global_steps = output.extra_fields.get("global_steps", None)
            if min_global_steps is None:
                min_global_steps = global_steps
            max_global_steps = global_steps

            # 3. update max_new_tokens
            if original_max_tokens is not None:
                sampling_params[limit_key] = original_max_tokens - len(final_output.token_ids)
                if len(final_output.token_ids) >= original_max_tokens:
                    final_output.stop_reason = "length"
                    break

            # 4. check stop reason
            # If partial rollout not enable, aborted samples will be dropped.
            # For v1 trainer, should_retry is always True. Since self.config.async_training is not exist.
            should_retry = True
            if hasattr(self.config, "async_training") and not self.config.async_training.partial_rollout:
                should_retry = False
            if output.stop_reason not in ("aborted", "abort") or not should_retry:
                break

            await asyncio.sleep(1)

        final_output.extra_fields["global_steps"] = global_steps
        final_output.extra_fields["min_global_steps"] = min_global_steps
        final_output.extra_fields["max_global_steps"] = max_global_steps
        return final_output


class LLMServerManager:
    """LLMServerManager is responsible for:
    - Launch server replicas
    - Launch global load balancer
    - Elastic launch/tear-down new replicas

    Args:
        config (DictConfig): Config for the trainer entrypoint.
        worker_group (RayWorkerGroup): Worker group for the server replicas. If not none, init hybrid server,
            else init standalone server with a new resource pool.
        rollout_resource_pool (RayResourcePool): Resource pool for the server replicas, only needed for TensorRT-LLM.
        start_rank (int): First ``replica_rank`` to assign.  Defaults to 0.
        dormant_below (int): Hybrid pre-launched pool: the replicas with ``replica_rank < dormant_below`` sit
            on GPUs that currently belong to the training side. They are launched together with the others
            and put to sleep at once (weights + KV cache freed, server actors kept) so that a later resize
            only has to wake them. Needs vLLM with sleep mode; otherwise those replicas are not launched.
    """

    def __init__(
        self,
        config: DictConfig,
        worker_group: RayWorkerGroup = None,
        rollout_resource_pool: RayResourcePool = None,
        start_rank: int = 0,
        dormant_below: int = 0,
    ):
        self.config = config
        self.rollout_config = config.actor_rollout_ref.rollout
        self.model_config = config.actor_rollout_ref.model
        self.worker_group = worker_group
        self.rollout_resource_pool = rollout_resource_pool
        self.start_rank = start_rank
        self.dormant_below = dormant_below
        # Hybrid replicas parked asleep (no weights / KV cache on the GPU) with their server actors and
        # communicators alive, keyed by replica_rank: pre-launched below ``dormant_below`` at start-up or
        # retired by ``retire_hybrid_replicas_below(dormant=True)``.
        self._dormant_replicas: dict[int, RolloutReplica] = {}

        assert worker_group is not None or self.rollout_config.nnodes > 0, "nnodes must be > 0 in standalone mode"

        # for recipe to change
        if not hasattr(self, "rollout_replica_class"):
            self.rollout_replica_class = get_rollout_replica_class(
                self.rollout_config.name,
                disaggregation_enabled=self.rollout_config.disaggregation.enabled,
            )

    @classmethod
    @auto_await
    async def create(cls, *args, **kwargs):
        """Create the LLMServerManager."""
        instance = cls(*args, **kwargs)
        await instance._initialize_llm_servers()
        await instance._init_global_load_balancer()
        return instance

    def replica_world_size(self) -> int:
        """Number of workers (GPUs) one replica occupies."""
        rollout_world_size = (
            self.rollout_config.tensor_model_parallel_size
            * self.rollout_config.data_parallel_size
            * self.rollout_config.pipeline_model_parallel_size
        )
        # PD inflates per-replica footprint; miss this and init_hybrid slices
        # past worker_group → empty workers on replica_rank>=1.
        disagg = getattr(self.rollout_config, "disaggregation", None)
        if disagg is not None and getattr(disagg, "enabled", False):
            prefill_tp = self.rollout_config.tensor_model_parallel_size
            # Inline decode_tp default: OmegaConf/Ray serialization drops dataclass methods.
            decode_tp = (
                disagg.decode_tensor_model_parallel_size
                if disagg.decode_tensor_model_parallel_size is not None
                else prefill_tp
            )
            rollout_world_size = (
                (prefill_tp * disagg.prefill_replicas + decode_tp * disagg.decode_replicas)
                * self.rollout_config.data_parallel_size
                * self.rollout_config.pipeline_model_parallel_size
            )
        return rollout_world_size

    async def _initialize_llm_servers(self, start_rank: int = None):
        """Initialize the LLM server replicas.

        Args:
            start_rank: First ``replica_rank`` to assign.  Defaults to ``self.start_rank``
                so standalone replicas can avoid Ray named-actor collisions with hybrid
                replicas (which start at 0) when both coexist (e.g. separate async).
        """
        if start_rank is None:
            start_rank = self.start_rank
        rollout_world_size = self.replica_world_size()
        if self.worker_group:
            world_size = self.worker_group.world_size
        elif self.rollout_resource_pool is not None:
            world_size = self.rollout_resource_pool.world_size
        else:
            world_size = self.rollout_config.n_gpus_per_node * self.rollout_config.nnodes
        num_replicas = world_size // rollout_world_size

        self.rollout_replicas = [
            self.rollout_replica_class(
                replica_rank=start_rank + replica_rank,
                config=self.rollout_config,
                model_config=self.model_config,
                gpus_per_node=self.rollout_config.n_gpus_per_node,
            )
            for replica_rank in range(num_replicas)
        ]
        for local_rank, server in enumerate(self.rollout_replicas):
            # ``replica_rank`` may include a server-name offset after dynamic
            # resize, while worker slicing is always local to this group.
            server.worker_group_rank = local_rank

        # Pre-launched pool (hybrid dynamic resize): the slices below ``dormant_below`` are training GPUs
        # right now. Their replicas are launched concurrently with the active ones -- the only moment those
        # GPUs are empty enough for vLLM to size its memory budget -- and parked asleep immediately.
        dormant_below, self.dormant_below = self.dormant_below, 0
        if dormant_below and not self.supports_dormant_replicas():
            logger.warning(
                "pre-launching dormant rollout replicas needs vllm with enable_sleep_mode; launching only replicas %s",
                [server.replica_rank for server in self.rollout_replicas if server.replica_rank >= dormant_below],
            )
            self.rollout_replicas = [server for server in self.rollout_replicas if server.replica_rank >= dormant_below]
            dormant_below = 0

        if self.worker_group and self.rollout_config.name != "trtllm":
            await asyncio.gather(*[server.init_hybrid(self.worker_group) for server in self.rollout_replicas])
            if dormant_below:
                parked = [server for server in self.rollout_replicas if server.replica_rank < dormant_below]
                await self._sleep_replicas(parked)
                self.rollout_replicas = [server for server in self.rollout_replicas if server not in parked]
                logger.info(
                    "LLMServerManager: pre-launched replicas %s and parked them asleep on the training GPUs",
                    [server.replica_rank for server in parked],
                )
        # TODO: unify trtllm to init_hybrid
        elif self.worker_group and self.rollout_config.name == "trtllm":
            await asyncio.gather(
                *[
                    server.init_hybrid_colocated(self.worker_group, self.rollout_resource_pool)
                    for server in self.rollout_replicas
                ]
            )
        else:
            if self.rollout_resource_pool is not None:
                rollout_resource_pools = split_resource_pool(self.rollout_resource_pool, rollout_world_size)
                await asyncio.gather(
                    *[
                        server.init_standalone(resource_pool=resource_pool)
                        for server, resource_pool in zip(self.rollout_replicas, rollout_resource_pools, strict=True)
                    ]
                )
            else:
                await asyncio.gather(*[server.init_standalone() for server in self.rollout_replicas])

        self.server_handles = [server._server_handle for server in self.rollout_replicas]
        self.server_addresses = [server._server_address for server in self.rollout_replicas]
        print(f"LLMServerManager: {self.server_addresses}")

        # Update Prometheus configuration with server addresses
        if self.rollout_config.prometheus.enable:
            if self.rollout_config.disable_log_stats:
                raise ValueError("PROMETHEUS needs disable_log_stats==False, but it is currently True.")
            update_prometheus_config(self.rollout_config.prometheus, self.server_addresses, self.rollout_config.name)

    async def _init_global_load_balancer(self) -> None:
        self.global_load_balancer = GlobalRequestLoadBalancer.remote(
            servers=dict(zip(self.server_addresses, self.server_handles, strict=True)),
            max_cache_size=DEFAULT_ROUTING_CACHE_SIZE,
            full_determinism=getattr(self.rollout_config, "full_determinism", False),
            trace_context=trace_context(self.config),
        )

    def get_client(self, client_cls=LLMServerClient, **kwargs) -> LLMServerClient:
        """Get the LLMServerClient to request LLM server replicas.

        Args:
            client_cls: The client class to instantiate (default: ``LLMServerClient``).
                Pass ``FullyAsyncLLMServerClient`` for abort-resume support.
            **kwargs: Forwarded to the client constructor.
        """
        return client_cls(
            config=self.config,
            load_balancer_handle=self.global_load_balancer,
            **kwargs,
        )

    def get_addresses(self) -> list[str]:
        """Get the OpenAI chat completion API http addresses of the LLM server replicas."""
        return self.server_addresses

    def get_replicas(self) -> list[RolloutReplica]:
        """Get the LLM server replicas."""
        return self.rollout_replicas

    @auto_await
    async def start_profile(self, **kwargs):
        """Start profiling on all rollout replicas."""
        await asyncio.gather(*[replica.start_profile(**kwargs) for replica in self.rollout_replicas])

    @auto_await
    async def stop_profile(self):
        """Stop profiling on all rollout replicas."""
        await asyncio.gather(*[replica.stop_profile() for replica in self.rollout_replicas])

    def _refresh_server_lists(self) -> None:
        self.rollout_replicas.sort(key=lambda replica: replica.replica_rank)
        self.server_handles = [replica.server_handle for replica in self.rollout_replicas]
        self.server_addresses = [replica.server_address for replica in self.rollout_replicas]

    @auto_await
    async def retire_hybrid_replicas_below(self, physical_rank: int, dormant: bool = False) -> dict[str, list[int]]:
        """Take the hybrid replicas whose first physical worker rank is below ``physical_rank`` out of service.

        In the hybrid layout ``replica_rank`` is the physical-slice id (``physical_rank // replica_world_size``;
        the fused workers' ``ServerAdapter`` derives it the same way to find its server actor), so the
        replicas on GPUs that are about to become training ranks are exactly those below the new actor size.
        Call this *before* the training side allocates on those GPUs. The other replicas keep running.

        With ``dormant`` (vLLM with sleep mode) the replicas are put to sleep instead of killed: weights and
        KV cache are freed but the server actors and their TP communicators stay, so when the slice becomes
        a rollout slice again ``rebuild_hybrid_runtime`` wakes them in seconds instead of relaunching (~1 GB
        of CUDA context per GPU stays allocated meanwhile). Returns ``{"shutdown": ranks, "slept": ranks}``.
        """
        if self.worker_group is None:
            raise RuntimeError("retire_hybrid_replicas_below requires a hybrid worker group")
        world_size = self.replica_world_size()
        retiring = [replica for replica in self.rollout_replicas if replica.replica_rank * world_size < physical_rank]
        if not retiring:
            return {"shutdown": [], "slept": []}
        if dormant and not self.supports_dormant_replicas():
            logger.warning(
                "dormant rollout replicas need vllm with enable_sleep_mode; shutting down replicas %s instead",
                [replica.replica_rank for replica in retiring],
            )
            dormant = False
        if dormant:
            await self._sleep_replicas(retiring)
        else:
            await self._shutdown_replicas(retiring)
        retired_ids = {id(replica) for replica in retiring}
        self.rollout_replicas = [replica for replica in self.rollout_replicas if id(replica) not in retired_ids]
        self._refresh_server_lists()
        ranks = [replica.replica_rank for replica in retiring]
        return {"shutdown": [] if dormant else ranks, "slept": ranks if dormant else []}

    def supports_dormant_replicas(self) -> bool:
        """Whether retired hybrid replicas can be parked asleep instead of killed."""
        return self.rollout_config.name == "vllm" and bool(getattr(self.rollout_config, "enable_sleep_mode", True))

    async def _sleep_replicas(self, replicas: list[RolloutReplica]) -> None:
        """Park ``replicas``: abort their requests, free weights + KV cache, drop them from the load balancer."""
        addresses = [replica.server_address for replica in replicas if replica.server_address]
        for replica in replicas:
            try:
                await replica.abort_all_requests()
            except Exception as exc:
                logger.warning("failed to abort requests before parking replica %s: %s", replica.replica_rank, exc)
        await asyncio.gather(*[replica.sleep(force=True) for replica in replicas])
        load_balancer = getattr(self, "global_load_balancer", None)
        if load_balancer is not None and addresses:
            await load_balancer.remove_servers.remote(addresses)
        for replica in replicas:
            self._dormant_replicas[replica.replica_rank] = replica

    async def _shutdown_replicas(self, replicas: list[RolloutReplica]) -> None:
        """Kill the server actors of ``replicas`` and drop them from the load balancer (workers survive)."""
        addresses = [replica.server_address for replica in replicas if replica.server_address]
        await asyncio.gather(*[replica.shutdown_runtime(kill_workers=False) for replica in replicas])
        load_balancer = getattr(self, "global_load_balancer", None)
        if load_balancer is not None and addresses:
            await load_balancer.remove_servers.remote(addresses)
        for replica in replicas:
            self._dormant_replicas.pop(replica.replica_rank, None)

    @auto_await
    async def rebuild_hybrid_runtime(self, worker_group: RayWorkerGroup, start_rank: int = 0) -> dict[str, Any]:
        """Re-point the hybrid rollout topology at ``worker_group``, keeping replicas that still own the
        same physical workers.

        A replica's TP/DP/PP communicators live inside the replica and do not depend on the
        actor/rollout split, so a replica whose slice is still part of the new group keeps its server
        actors, weights and KV cache. Replicas that fell out of the group are shut down (normally already
        done by ``retire_hybrid_replicas_below`` before the training side reclaimed their GPUs), dormant
        replicas whose slice is back are woken (their weights arrive with the next weight sync), slices with
        no usable replica are launched (with the pre-launched pool this only happens when the backend cannot
        sleep or a parked replica lost its servers), and the load balancer is updated in place. Returns the
        kept/retired/woken/launched ranks.
        """
        if self.worker_group is None:
            raise RuntimeError("rebuild_hybrid_runtime requires a hybrid worker group")
        if self.rollout_config.name == "trtllm":
            return await self._rebuild_hybrid_runtime_from_scratch(worker_group, start_rank)

        world_size = self.replica_world_size()
        plan = plan_hybrid_replica_reuse(
            self.rollout_replicas, worker_group.workers, start_rank, world_size, dormant=self._dormant_replicas
        )
        if plan.retire:
            await self._shutdown_replicas(plan.retire)
        for local_rank, replica in plan.keep:
            replica.worker_group_rank = local_rank

        woken: list[RolloutReplica] = []
        for local_rank, replica in plan.wake:
            replica.worker_group_rank = local_rank
            woken.append(replica)
        launched: list[RolloutReplica] = []
        for local_rank, replica_rank in plan.launch:
            replica = self.rollout_replica_class(
                replica_rank=replica_rank,
                config=self.rollout_config,
                model_config=self.model_config,
                gpus_per_node=self.rollout_config.n_gpus_per_node,
            )
            replica.worker_group_rank = local_rank
            launched.append(replica)
        # Waking re-maps weight + KV memory on GPUs the training side has already released; the weights
        # themselves are garbage until the caller's weight sync, exactly like a freshly launched replica.
        await asyncio.gather(
            *[replica.wake_up() for replica in woken], *[replica.init_hybrid(worker_group) for replica in launched]
        )
        for replica in woken:
            self._dormant_replicas.pop(replica.replica_rank, None)

        self.worker_group = worker_group
        self.start_rank = start_rank
        self.rollout_replicas = [replica for _, replica in plan.keep] + woken + launched
        self._refresh_server_lists()

        load_balancer = getattr(self, "global_load_balancer", None)
        if load_balancer is None:
            await self._init_global_load_balancer()
        elif woken or launched:
            await load_balancer.add_servers.remote(
                {replica.server_address: replica.server_handle for replica in woken + launched}
            )
        if self.rollout_config.prometheus.enable:
            update_prometheus_config(self.rollout_config.prometheus, self.server_addresses, self.rollout_config.name)
        logger.info(
            "rebuild_hybrid_runtime: kept replicas %s, retired %s, woken %s, launched %s, still dormant %s",
            [replica.replica_rank for _, replica in plan.keep],
            [replica.replica_rank for replica in plan.retire],
            [replica.replica_rank for replica in woken],
            [replica.replica_rank for replica in launched],
            sorted(self._dormant_replicas),
        )
        return {
            "kept": [replica.replica_rank for _, replica in plan.keep],
            "retired": [replica.replica_rank for replica in plan.retire],
            "woken": [replica.replica_rank for replica in woken],
            "launched": [replica.replica_rank for replica in launched],
        }

    async def _rebuild_hybrid_runtime_from_scratch(
        self, worker_group: RayWorkerGroup, start_rank: int
    ) -> dict[str, Any]:
        """Replace every server actor and the load balancer (backends whose launch path is not incremental)."""
        retired = [replica.replica_rank for replica in self.rollout_replicas]
        await asyncio.gather(*[replica.shutdown_runtime(kill_workers=False) for replica in self.rollout_replicas])

        load_balancer = getattr(self, "global_load_balancer", None)
        if load_balancer is not None:
            ray.kill(load_balancer, no_restart=True)

        self.worker_group = worker_group
        self.start_rank = start_rank
        self.rollout_replicas = []
        self.server_handles = []
        self.server_addresses = []
        await self._initialize_llm_servers()
        await self._init_global_load_balancer()
        return {"kept": [], "retired": retired, "launched": [replica.replica_rank for replica in self.rollout_replicas]}


class HybridReplicaPlan:
    """Which replicas survive a hybrid topology change (kept), which must go (retire), which dormant ones to
    wake, and which slices to launch from scratch."""

    def __init__(self):
        self.keep: list[tuple[int, RolloutReplica]] = []  # (local index in the new group, replica)
        self.retire: list[RolloutReplica] = []
        self.wake: list[tuple[int, RolloutReplica]] = []  # (local index in the new group, dormant replica)
        self.launch: list[tuple[int, int]] = []  # (local index in the new group, replica_rank)


def _same_actor_handles(left, right) -> bool:
    key = lambda handle: getattr(handle, "_actor_id", None) or id(handle)  # noqa: E731
    return len(left) == len(right) and all(key(a) == key(b) for a, b in zip(left, right, strict=False))


def _owns_slice(replica, slice_workers) -> bool:
    return bool(replica.servers) and _same_actor_handles(replica.workers, slice_workers)


def plan_hybrid_replica_reuse(
    replicas, new_workers, start_rank: int, world_size: int, dormant: dict[int, RolloutReplica] | None = None
) -> HybridReplicaPlan:
    """Match the live ``replicas`` (and parked ``dormant`` ones) against the slices of ``new_workers``.

    Slice ``local`` of the new group gets ``replica_rank = start_rank + local``; a live replica with that
    rank whose workers are exactly that slice (and whose servers are still up) is kept, a dormant one is
    woken. Anything else with a rank in the new range is retired and the slice relaunched; live ranks
    outside the range are retired, dormant ranks outside the range stay parked.
    """
    plan = HybridReplicaPlan()
    live_by_rank = {replica.replica_rank: replica for replica in replicas}
    dormant_by_rank = dict(dormant or {})
    num_replicas = len(new_workers) // world_size
    new_ranks = set()
    for local in range(num_replicas):
        replica_rank = start_rank + local
        new_ranks.add(replica_rank)
        slice_workers = new_workers[local * world_size : (local + 1) * world_size]
        replica = live_by_rank.get(replica_rank)
        if replica is not None and _owns_slice(replica, slice_workers):
            plan.keep.append((local, replica))
            continue
        if replica is not None:
            plan.retire.append(replica)
        sleeping = dormant_by_rank.get(replica_rank)
        if sleeping is not None and _owns_slice(sleeping, slice_workers):
            plan.wake.append((local, sleeping))
            continue
        if sleeping is not None:
            plan.retire.append(sleeping)
        plan.launch.append((local, replica_rank))
    plan.retire.extend(replica for replica in replicas if replica.replica_rank not in new_ranks)
    return plan
