# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
Note that we don't combine the main with ray_trainer as ray_trainer is used by other main.
"""

import asyncio
import os
import socket

import hydra
import ray

from verl.experimental.one_step_off_policy.ray_trainer import OneStepOffRayTrainer
from verl.experimental.separation.utils import create_resource_pool_manager, create_role_worker_mapping
from verl.trainer.ppo.utils import create_rl_dataset, create_rl_sampler, need_critic, need_reference_policy
from verl.utils.config import validate_config
from verl.utils.device import auto_set_device
from verl.utils.unified_trace import start_driver_trace


@ray.remote(num_cpus=10, max_concurrency=100)  # please make sure main_task is not scheduled on head
class OneStepTaskRunner:
    def run(self, config):
        # Earliest driver-observable point: start the monotonic clock in the
        # Ray task runner that actually drives fit(), not in the Hydra host.
        from pprint import pprint

        from omegaconf import OmegaConf, open_dict

        from verl.utils.fs import copy_to_local
        from verl.utils.unified_trace import flush_trace, redact_config

        # Driver origin: set the clock before any resolution/mutation so the
        # same process re-attaching via attach_trace(context) keeps this
        # recorder (context is compared by exact value).
        trace = start_driver_trace(config)
        if trace is not None:
            with open_dict(config):
                config.trainer.unified_trace.context = dict(trace.context)
        OmegaConf.resolve(config)
        try:
            resolved_config = OmegaConf.to_container(config, resolve=True)
            if trace is not None:
                trace.write_resolved_config(resolved_config)
            print(f"TaskRunner hostname: {socket.gethostname()}, PID: {os.getpid()}")

            pprint(redact_config(resolved_config)[0])

            use_hybrid_worker = bool(config.actor_rollout_ref.hybrid_engine) and bool(
                OmegaConf.select(config, "trainer.dynamic_resize.enable", default=False)
            )
            role_worker_mapping, ray_worker_group_cls = create_role_worker_mapping(
                config, use_hybrid_worker=use_hybrid_worker
            )

            # validate config
            validate_config(
                config=config,
                use_reference_policy=need_reference_policy(config),
                use_critic=need_critic(config),
            )

            # Download the checkpoint from HDFS to the local machine.
            # `use_shm` determines whether to use shared memory, which could lead to faster model loading if turned on
            local_path = copy_to_local(
                config.actor_rollout_ref.model.path, use_shm=config.actor_rollout_ref.model.get("use_shm", False)
            )

            # Instantiate the tokenizer and processor.
            from verl.utils import hf_processor, hf_tokenizer

            trust_remote_code = config.data.get("trust_remote_code", False)
            tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
            # Used for multimodal LLM, could be None
            processor = hf_processor(local_path, trust_remote_code=trust_remote_code, use_fast=True)

            resource_pool_manager = create_resource_pool_manager(
                config,
                role_worker_mapping.keys(),
                use_hybrid_pool=use_hybrid_worker,
            )

            from verl.utils.dataset.rl_dataset import collate_fn

            # Create training and validation datasets.
            train_dataset = create_rl_dataset(
                config.data.train_files,
                config.data,
                tokenizer,
                processor,
                max_samples=config.data.get("train_max_samples", -1),
            )
            val_dataset = create_rl_dataset(
                config.data.val_files,
                config.data,
                tokenizer,
                processor,
                max_samples=config.data.get("val_max_samples", -1),
            )
            train_sampler = create_rl_sampler(config.data, train_dataset)

            # Initialize the PPO trainer.
            trainer = OneStepOffRayTrainer(
                config=config,
                tokenizer=tokenizer,
                processor=processor,
                role_worker_mapping=role_worker_mapping,
                resource_pool_manager=resource_pool_manager,
                ray_worker_group_cls=ray_worker_group_cls,
                train_dataset=train_dataset,
                val_dataset=val_dataset,
                collate_fn=collate_fn,
                train_sampler=train_sampler,
                device_name=config.trainer.device,
            )
            # Initialize the workers of the trainer.
            trainer.init_workers()
            # Start the training process.
            asyncio.run(trainer.fit())
        except BaseException as error:
            flush_trace(trace, error)
            raise
        else:
            flush_trace(trace)


@hydra.main(config_path="config", config_name="one_step_off_ppo_trainer", version_base=None)
def main(config):
    from time import time

    from verl.trainer.main_ppo import run_ppo

    start_time = time()

    # Automatically set `config.trainer.device = npu` when running on Ascend NPU.
    auto_set_device(config)

    # TODO: unify rollout config with actor_rollout_ref
    config.actor_rollout_ref.rollout.nnodes = config.rollout.nnodes
    config.actor_rollout_ref.rollout.n_gpus_per_node = config.rollout.n_gpus_per_node

    run_ppo(config, task_runner_class=OneStepTaskRunner)
    print(f"total time: {time() - start_time:.2f} seconds")


if __name__ == "__main__":
    main()
