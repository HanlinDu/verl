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

import gc
import os
import socket
import tempfile
import time
from datetime import timedelta
from types import SimpleNamespace

import pytest
import ray
from omegaconf import OmegaConf

from verl.experimental.one_step_off_policy.worker_init_plan import WorkerCommInitPlan, build_worker_comm_init_plan


def _make_config(*, fsdp_size: int = 4, ulysses_sequence_parallel_size: int = 1, nccl_timeout: int = 321):
    return OmegaConf.create(
        {
            "nccl_timeout": nccl_timeout,
            "actor": {
                "fsdp_config": {"fsdp_size": fsdp_size},
                "ulysses_sequence_parallel_size": ulysses_sequence_parallel_size,
            },
        }
    )


def test_build_worker_comm_init_plan_records_metadata_only_inputs():
    config = _make_config(fsdp_size=8, ulysses_sequence_parallel_size=1, nccl_timeout=123)

    plan = build_worker_comm_init_plan(
        config,
        "actor",
        rank=2,
        world_size=8,
        init_method="tcp://127.0.0.1:12345",
        device_type="cuda",
        nccl_backend="nccl",
    )

    assert plan.role == "actor"
    assert plan.rank == 2
    assert plan.world_size == 8
    assert plan.init_method == "tcp://127.0.0.1:12345"
    assert plan.timeout_seconds == 123
    assert plan.backend == "cpu:gloo,cuda:nccl"
    assert plan.fsdp_size == 8
    assert plan.ulysses_sequence_parallel_size == 1
    assert plan.ulysses_mesh_shape is None


def test_build_worker_comm_init_plan_creates_ulysses_mesh_shape_when_enabled():
    config = _make_config(fsdp_size=4, ulysses_sequence_parallel_size=2)

    plan = build_worker_comm_init_plan(
        config,
        "rollout",
        rank=0,
        world_size=8,
        device_type="cuda",
        nccl_backend="nccl",
    )

    assert plan.ulysses_sequence_parallel_size == 2
    assert plan.ulysses_mesh_shape == (4, 2)


def test_worker_comm_init_plan_roundtrip_preserves_mesh_metadata():
    plan = WorkerCommInitPlan(
        role="actor",
        rank=1,
        world_size=4,
        init_method="env://",
        timeout_seconds=600,
        backend="cpu:gloo,cuda:nccl",
        fsdp_size=4,
        ulysses_sequence_parallel_size=2,
        ulysses_mesh_shape=(2, 2),
    )

    restored = WorkerCommInitPlan.from_dict(plan.to_dict())

    assert restored == plan


def test_build_worker_comm_init_plan_rejects_invalid_ulysses_partition():
    config = _make_config(fsdp_size=4, ulysses_sequence_parallel_size=3)

    with pytest.raises(ValueError, match="world_size must be divisible"):
        build_worker_comm_init_plan(
            config,
            "actor",
            rank=0,
            world_size=8,
            device_type="cuda",
            nccl_backend="nccl",
        )


@pytest.fixture
def rendezvous_ray_cluster():
    assert not ray.is_initialized()
    with tempfile.TemporaryDirectory(prefix="drv1-rdz-", dir="/tmp") as directory:
        ray.init(
            address="local",
            num_cpus=2,
            include_dashboard=False,
            object_store_memory=100 * 1024 * 1024,
            _temp_dir=directory,
        )
        try:
            yield
        finally:
            ray.shutdown()


def rendezvous_worker_class():
    from verl.single_controller.base.worker import Worker

    @ray.remote
    class RendezvousWorker(Worker):
        def endpoint(self):
            return self._master_addr, int(self._master_port), os.environ.get("VERL_RAY_EXTERNAL_STORE")

        def initialize_and_sum(self):
            import torch
            import torch.distributed as distributed

            from verl.utils.distributed import initialize_global_process_group_ray

            initialize_global_process_group_ray(timeout_second=20, backend="gloo")
            value = torch.tensor([int(os.environ["RANK"]) + 1])
            distributed.all_reduce(value)
            return value.item()

        def held_endpoint(self):
            owner = getattr(self, "_global_rendezvous_owner", None)
            return None if owner is None else ray.get(owner.endpoint.remote())

        def finish_group(self):
            import torch.distributed as distributed

            distributed.destroy_process_group()

    return RendezvousWorker


def wait_for_listener_release(address, port, timeout=10):
    """Check kernel socket ownership, not merely Ray's asynchronous actor status."""
    family = socket.AF_INET6 if ":" in address else socket.AF_INET
    deadline = time.monotonic() + timeout
    while True:
        with socket.socket(family, socket.SOCK_STREAM) as released:
            released.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                released.bind((address, port))
            except OSError as error:
                if error.errno not in {48, 98}:
                    raise
                if time.monotonic() >= deadline:
                    raise AssertionError("The rendezvous listener remained bound after owner termination") from error
                time.sleep(0.02)
            else:
                return


def test_rendezvous_release_wait_rejects_an_owned_listener():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as owner:
        owner.bind(("127.0.0.1", 0))
        owner.listen()
        address, port = owner.getsockname()
        with pytest.raises(AssertionError, match="remained bound"):
            wait_for_listener_release(address, port, timeout=0.05)
    wait_for_listener_release(address, port, timeout=1)


def test_reserved_rendezvous_survives_delayed_initialization_and_reinitialization(rendezvous_ray_cluster):
    from verl.single_controller.ray.base import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup

    group = RayWorkerGroup(
        resource_pool=RayResourcePool([2], use_gpu=False, max_colocate_count=1),
        ray_cls_with_init=RayClassWithInitArgs(rendezvous_worker_class()),
        device_name="cpu",
        reserve_global_store=True,
    )
    endpoints = group.execute_all_sync("endpoint")
    address, port, mode = endpoints[0]
    assert len({(entry[0], entry[1]) for entry in endpoints}) == 1
    family = socket.AF_INET6 if ":" in address else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as competing_listener:
        with pytest.raises(OSError) as error:
            competing_listener.bind((address, port))
        assert error.value.errno in {48, 98}
    assert mode == "1"
    spawned = group.spawn({"actor"})["actor"]
    view = spawned.subgroup([1])
    assert view.execute_all_sync("endpoint") == [endpoints[1]]

    class BindOnly:
        pass

    group.ray_cls_with_init = SimpleNamespace(cls=SimpleNamespace(raw_cls_dict={"actor": BindOnly}))
    fused = group.spawn_fused({"actor"})["actor"]
    assert ray.get(fused._global_store_owner.endpoint.remote()) == (address, str(port))
    workers = list(group.workers)
    del group, spawned, view, fused
    gc.collect()
    assert ray.get([worker.held_endpoint.remote() for worker in workers]) == [(address, str(port))] * 2
    for attempt in range(2):
        assert ray.get([worker.initialize_and_sum.remote() for worker in workers]) == [3, 3]
        ray.get([worker.finish_group.remote() for worker in workers])
    for worker in workers:
        ray.kill(worker, no_restart=True)
    wait_for_listener_release(address, port)


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("hybrid", [False, True])
def test_reserved_rendezvous_options_are_scoped_to_hybrid_shared_pools(enabled, shared, hybrid):
    from verl.experimental.one_step_off_policy.ray_trainer import OneStepOffRayTrainer

    trainer = object.__new__(OneStepOffRayTrainer)
    trainer.hybrid_engine = hybrid
    trainer.config = OmegaConf.create({"trainer": {"dynamic_resize": {"enable": enabled, "shared_pool": shared}}})
    expected = {"reserve_global_store": True} if enabled and shared and hybrid else {}
    assert trainer._worker_group_options() == expected


def test_reserved_rendezvous_options_preserve_base_options(monkeypatch):
    from verl.experimental.one_step_off_policy.ray_trainer import OneStepOffRayTrainer

    inherited = {"existing_option": "preserved"}
    monkeypatch.setattr(OneStepOffRayTrainer.__mro__[1], "_worker_group_options", lambda self: inherited)
    trainer = object.__new__(OneStepOffRayTrainer)
    trainer.hybrid_engine = True
    trainer.config = OmegaConf.create({"trainer": {"dynamic_resize": {"enable": True, "shared_pool": True}}})
    assert trainer._worker_group_options() == {**inherited, "reserve_global_store": True}
    assert inherited == {"existing_option": "preserved"}


@pytest.mark.parametrize(
    "options",
    [
        {"master_addr": "127.0.0.1"},
        {"master_port": "12345"},
        {"master_port_range": [12345, 12400]},
        {"detached": True},
    ],
)
def test_reserved_rendezvous_rejects_conflicting_endpoint_ownership(options):
    from verl.single_controller.ray.base import RayResourcePool, RayWorkerGroup

    with pytest.raises(ValueError, match="manual endpoints"):
        RayWorkerGroup(resource_pool=RayResourcePool([1], use_gpu=False), reserve_global_store=True, **options)


@pytest.mark.parametrize("flag", ["1", 1, None])
def test_reserved_rendezvous_requires_boolean_option(flag):
    from verl.single_controller.ray.base import RayResourcePool, RayWorkerGroup

    with pytest.raises(ValueError, match="must be a boolean"):
        RayWorkerGroup(resource_pool=RayResourcePool([1], use_gpu=False), reserve_global_store=flag)


def test_reserved_rendezvous_cannot_be_newly_owned_by_detached_view():
    from verl.single_controller.ray.base import RayWorkerGroup

    with pytest.raises(ValueError, match="owning physical worker group"):
        RayWorkerGroup(resource_pool=None, worker_handles=[], reserve_global_store=True)


@pytest.mark.parametrize("timeout_seconds", [None, 19])
def test_reserved_rendezvous_initialization_uses_client_and_fresh_prefix(monkeypatch, timeout_seconds):
    import verl.utils.distributed as utilities

    calls = {}

    def add(key, value):
        calls["generation"] = (key, value)
        return 7

    store = SimpleNamespace(add=add)
    prefix_store = object()

    def create_store(**kwargs):
        calls["store"] = kwargs
        return store

    def create_prefix(prefix, parent):
        calls["prefix"] = (prefix, parent)
        return prefix_store

    monkeypatch.setattr(utilities.torch.distributed, "is_initialized", lambda: False)
    monkeypatch.setattr(utilities, "TCPStore", create_store)
    monkeypatch.setattr(utilities.torch.distributed, "PrefixStore", create_prefix)
    monkeypatch.setattr(utilities.torch.distributed, "init_process_group", lambda **kwargs: calls.update(group=kwargs))
    for name, value in {
        "VERL_RAY_EXTERNAL_STORE": "1",
        "RANK": "2",
        "WORLD_SIZE": "4",
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": "12345",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("DIST_INIT_METHOD", raising=False)
    utilities.initialize_global_process_group_ray(timeout_second=timeout_seconds, backend="gloo")
    assert calls["store"] == {
        "host_name": "127.0.0.1",
        "port": 12345,
        "world_size": None,
        "is_master": False,
        "wait_for_workers": False,
        "timeout": timedelta(seconds=19)
        if timeout_seconds
        else utilities.torch.distributed.constants.default_pg_timeout,
    }
    assert calls["generation"] == ("verl/global_pg/initializations/2", 1)
    assert calls["prefix"] == ("verl/global_pg/7", store)
    assert calls["group"] == {
        "backend": "gloo",
        "rank": 2,
        "world_size": 4,
        "timeout": timedelta(seconds=19) if timeout_seconds else None,
        "store": prefix_store,
    }


@pytest.mark.parametrize("initialized", [False, True])
@pytest.mark.parametrize("mode", [None, "0"])
def test_ordinary_rendezvous_initialization_is_unchanged(monkeypatch, initialized, mode):
    import verl.utils.distributed as utilities

    calls = []
    monkeypatch.setattr(utilities.torch.distributed, "is_initialized", lambda: initialized)
    monkeypatch.setattr(utilities, "TCPStore", lambda **kwargs: pytest.fail("No owned store on the ordinary path"))
    monkeypatch.setattr(utilities.torch.distributed, "init_process_group", lambda **kwargs: calls.append(kwargs))
    if mode is None:
        monkeypatch.delenv("VERL_RAY_EXTERNAL_STORE", raising=False)
    else:
        monkeypatch.setenv("VERL_RAY_EXTERNAL_STORE", mode)
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("DIST_INIT_METHOD", "tcp://127.0.0.1:12345")
    utilities.initialize_global_process_group_ray(timeout_second=11, backend="gloo")
    assert calls == (
        []
        if initialized
        else [
            {
                "backend": "gloo",
                "rank": 1,
                "world_size": 2,
                "timeout": timedelta(seconds=11),
                "init_method": "tcp://127.0.0.1:12345",
            }
        ]
    )


@pytest.mark.parametrize("defect", ["mode", "init-method", "host", "port", "rank", "world-size"])
def test_reserved_rendezvous_invalid_configuration_fails_before_connection(monkeypatch, defect):
    import verl.utils.distributed as utilities

    monkeypatch.setattr(utilities.torch.distributed, "is_initialized", lambda: False)
    monkeypatch.setattr(utilities, "TCPStore", lambda **kwargs: pytest.fail("Invalid configuration must not connect"))
    monkeypatch.setenv("VERL_RAY_EXTERNAL_STORE", "1")
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", "12345")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.delenv("DIST_INIT_METHOD", raising=False)
    if defect == "mode":
        monkeypatch.setenv("VERL_RAY_EXTERNAL_STORE", "True")
    elif defect == "init-method":
        monkeypatch.setenv("DIST_INIT_METHOD", "env://")
    elif defect == "host":
        monkeypatch.delenv("MASTER_ADDR")
    elif defect == "port":
        monkeypatch.setenv("MASTER_PORT", "0")
    elif defect == "rank":
        monkeypatch.setenv("RANK", "2")
    else:
        monkeypatch.setenv("WORLD_SIZE", "0")
    with pytest.raises(ValueError):
        utilities.initialize_global_process_group_ray(backend="gloo")


def test_reserved_rendezvous_constructor_failure_releases_listener(rendezvous_ray_cluster, monkeypatch):
    from verl.single_controller.ray.base import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup

    original = RayWorkerGroup._get_master_addr_port
    captured = {}

    def capture(group, *args, **kwargs):
        original(group, *args, **kwargs)
        captured.update(owner=group._global_store_owner, address=group._master_addr, port=int(group._master_port))

    monkeypatch.setattr(RayWorkerGroup, "_get_master_addr_port", capture)
    with pytest.raises(ValueError, match="protected system env"):
        RayWorkerGroup(
            resource_pool=RayResourcePool([2], use_gpu=False, max_colocate_count=1),
            ray_cls_with_init=RayClassWithInitArgs(rendezvous_worker_class()),
            device_name="cpu",
            reserve_global_store=True,
            worker_env={"VERL_RAY_EXTERNAL_STORE": "0"},
        )
    with pytest.raises(ray.exceptions.RayActorError):
        ray.get(captured["owner"].endpoint.remote(), timeout=10)
    wait_for_listener_release(captured["address"], captured["port"])


@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt, SystemExit])
def test_reserved_rendezvous_cleanup_error_preserves_original(monkeypatch, error_type):
    from verl.single_controller.ray.base import RayResourcePool, RayWorkerGroup

    original = error_type("original worker construction error")
    worker, owner = object(), object()
    killed = []

    def fail_initialization(group, **kwargs):
        group._workers.append(worker)
        group._global_store_owner = owner
        raise original

    def failed_kill(actor, **kwargs):
        killed.append(actor)
        raise RuntimeError("cleanup failed")

    monkeypatch.setattr(RayWorkerGroup, "_init_with_resource_pool", fail_initialization)
    monkeypatch.setattr(ray, "kill", failed_kill)
    with pytest.raises(error_type) as raised:
        RayWorkerGroup(resource_pool=RayResourcePool([1], use_gpu=False), reserve_global_store=True)
    assert raised.value is original
    assert killed == [worker, owner]
    assert any("Reserved group cleanup also failed" in note for note in original.__notes__)


def test_reserved_rendezvous_supports_colocated_constructor_initialization(rendezvous_ray_cluster):
    from verl.single_controller.base.decorator import Dispatch, register
    from verl.single_controller.base.worker import Worker
    from verl.single_controller.ray.base import (
        RayClassWithInitArgs,
        RayResourcePool,
        RayWorkerGroup,
        create_colocated_worker_cls,
    )

    @ray.remote
    class EagerRole(Worker):
        def __init__(self):
            super().__init__()
            from verl.utils.distributed import initialize_global_process_group_ray

            initialize_global_process_group_ray(timeout_second=20, backend="gloo")

        @register(dispatch_mode=Dispatch.ONE_TO_ALL)
        def sum_ranks(self):
            import torch
            import torch.distributed as distributed

            value = torch.tensor([int(os.environ["RANK"]) + 1])
            distributed.all_reduce(value)
            return value.item()

        @register(dispatch_mode=Dispatch.ONE_TO_ALL)
        def initialized(self):
            import torch.distributed as distributed

            return distributed.is_initialized()

    group = RayWorkerGroup(
        resource_pool=RayResourcePool([2], use_gpu=False, max_colocate_count=1),
        ray_cls_with_init=create_colocated_worker_cls(
            {
                "actor": RayClassWithInitArgs(EagerRole),
                "critic": RayClassWithInitArgs(EagerRole),
            }
        ),
        device_name="cpu",
        reserve_global_store=True,
    )
    roles = group.spawn({"actor", "critic"})
    del group
    gc.collect()
    assert roles["critic"].initialized() == [True, True]
    assert roles["actor"].sum_ranks() == [3, 3]
