# Copyright 2026 Individual Contributor: LeonardW-sl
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

"""Reusable one-batch unified-trace fixture (stdlib only).

``build_one_batch_fixture`` emits a complete driver step with two workers, an
unequal input split, two samples per worker, and more than one turn for one
sample.  Worker events use the current contract: a driver batch total plus a
per-worker input count and a per-worker result count.
"""

from __future__ import annotations

ORIGIN = 1_000_000_000
IDENTITY = {"run_id": "fixture", "boot_id": "boot-fixture", "time_namespace": "time:[fixture]"}


def build_one_batch_fixture(batch=1, expected_requests=5, *, worker_split=(2, 3)):
    """Return ``(clock, events)`` for one complete generation/training step.

    ``worker_split`` gives the number of samples dispatched to each worker and
    must sum to ``expected_requests``.  Sample 0 has two LLM turns; the rest
    have one, so request/turn coverage is not uniform.
    """
    worker_split = tuple(int(count) for count in worker_split)
    if not worker_split or any(count <= 0 for count in worker_split):
        msg = "worker_split must be non-empty and positive"
        raise ValueError(msg)
    expected_requests = int(expected_requests)
    if sum(worker_split) != expected_requests:
        msg = "worker_split must sum to expected_requests"
        raise ValueError(msg)

    events = []
    seq = {}
    shift = {"ns": 0}

    def emit(source, name, ns, **fields):
        seq[source] = seq.get(source, -1) + 1
        events.append(
            {
                **IDENTITY,
                "source": source,
                "seq": seq[source],
                "name": name,
                "ns": ORIGIN + ns + shift["ns"],
                **fields,
            }
        )

    def emit_sync(step, begin, end, sync_id, weight_version=0, target_version=0):
        """Emit one driver sync wrapping a complete non-naive sync_outer group."""
        emit("driver", "sync_begin", begin, step=step, weight_version=weight_version, target_version=target_version)
        emit("driver", "sync_outer_begin", begin, sync_id=sync_id, step=step, backend="nccl", naive=False)
        emit(
            "driver",
            "kv_cache_release_resume_begin",
            begin,
            sync_id=sync_id,
            step=step,
            operation="release",
            rebuild_group_policy=False,
        )
        emit(
            "driver",
            "kv_cache_release_resume_end",
            begin + 1,
            sync_id=sync_id,
            step=step,
            operation="release",
            rebuild_group_policy=False,
        )
        emit("driver", "prepare_group_begin", begin + 1, sync_id=sync_id, step=step, rebuild_group_policy=False)
        emit("driver", "prepare_group_end", begin + 2, sync_id=sync_id, step=step, rebuild_group_policy=False)
        emit("driver", "transfer_begin", begin + 2, sync_id=sync_id, step=step)
        emit("driver", "transfer_end", begin + 4, sync_id=sync_id, step=step)
        emit("driver", "teardown_group_begin", begin + 4, sync_id=sync_id, step=step, rebuild_group_policy=False)
        emit("driver", "teardown_group_end", begin + 5, sync_id=sync_id, step=step, rebuild_group_policy=False)
        emit(
            "driver",
            "kv_cache_release_resume_begin",
            begin + 5,
            sync_id=sync_id,
            step=step,
            operation="resume",
            rebuild_group_policy=False,
        )
        emit(
            "driver",
            "kv_cache_release_resume_end",
            begin + 6,
            sync_id=sync_id,
            step=step,
            operation="resume",
            rebuild_group_policy=False,
        )
        emit("driver", "sync_outer_end", end, sync_id=sync_id, step=step, backend="nccl", status="ok")
        emit("driver", "sync_end", end, step=step, weight_version=target_version, weight_version_before=weight_version)

    def worker_source(worker):
        return f"worker{worker}"

    clock = {"source": "driver", "start_mono_ns": ORIGIN, "start_wall_ns": 0, "origin": "driver", **IDENTITY}
    emit(
        "driver",
        "fit_begin",
        0,
        expected_first_step=1,
        expected_final_step=1,
        startup_restore_expected=False,
        scheduled_proposals=[],
        critic_warmup=0,
        expected_requests=expected_requests,
    )
    # Startup sync before training; generation begins after it.
    emit_sync(0, 1, 9, "startup", 0, 0)
    shift["ns"] = 10
    for worker, count in enumerate(worker_split):
        source = worker_source(worker)
        emit(source, "worker_init_begin", 1, worker=worker, worker_pid=11 + worker, reused=False)
        emit(source, "worker_init_end", 2, worker=worker, worker_pid=11 + worker, reused=False)
    emit(
        "driver",
        "gen_task_submit",
        0,
        batch=batch,
        step=0,
        weight_version=0,
        expected_requests=expected_requests,
        submit_path="initial",
    )
    emit("driver", "gen_batch_begin", 0, batch=batch, step=0, weight_version=0)

    req = 0
    for worker, count in enumerate(worker_split):
        source = worker_source(worker)
        emit(
            "driver",
            "driver_worker_dispatch",
            5,
            batch=batch,
            worker=worker,
            sample_count=count,
            worker_pid=None,
        )
        emit(
            source,
            "worker_batch_begin",
            6,
            batch=batch,
            worker=worker,
            worker_pid=11 + worker,
            batch_sample_count=expected_requests,
            worker_sample_count=count,
            reused=False,
        )
        for _ in range(count):
            turns = 2 if req == 0 else 1
            for turn in range(turns):
                base = 10 + req * 30 + turn * 8
                common = {
                    "batch": batch,
                    "worker": worker,
                    "req": req,
                    "turn": turn,
                    "sample_index": req,
                    "rollout_n": 0,
                    "priority": req,
                    "prompt_tokens": 10 + req,
                }
                emit(source, "client_enter", base, **common)
                emit(source, "allocator_req", base + 1, **common)
                emit(
                    "allocator",
                    "allocator_recv",
                    base + 2,
                    **{k: v for k, v in common.items() if k != "prompt_tokens"},
                    prompt_tokens=10 + req,
                    replica_id=None,
                )
                emit(
                    "allocator",
                    "allocator_reply",
                    base + 3,
                    **{k: v for k, v in common.items() if k != "prompt_tokens"},
                    prompt_tokens=10 + req,
                    replica_id=f"r{worker}",
                )
                emit(source, "dispatch", base + 4, **common, replica_id=f"r{worker}")
                complete = {k: v for k, v in common.items() if k != "prompt_tokens"}
                emit(
                    source,
                    "client_complete",
                    base + 6,
                    **complete,
                    prompt_tokens=10 + req,
                    response_tokens=2 + req,
                    replica_id=f"r{worker}",
                )
                emit(
                    source,
                    "client_reply",
                    base + 6,
                    **complete,
                    prompt_tokens=10 + req,
                    response_tokens=2 + req,
                    replica_id=f"r{worker}",
                )
            req += 1
        emit(
            source,
            "worker_batch_end",
            90,
            batch=batch,
            worker=worker,
            worker_pid=11 + worker,
            batch_sample_count=expected_requests,
            worker_sample_count=count,
            result_count=count,
        )
        emit(
            source,
            "worker_result_ready",
            91,
            batch=batch,
            worker=worker,
            worker_pid=11 + worker,
            batch_sample_count=expected_requests,
            worker_sample_count=count,
            result_count=count,
        )
        emit(
            "driver",
            "driver_worker_result",
            92,
            batch=batch,
            worker=worker,
            sample_count=count,
            ok=True,
            worker_pid=None,
        )
    emit("driver", "driver_gathered", 93, batch=batch, sample_count=expected_requests)
    emit("driver", "batch_concat_end", 94, batch=batch, sample_count=expected_requests)

    emit("driver", "gen_batch_end", 94, batch=batch, step=0, weight_version=0, returned_samples=expected_requests)
    emit("driver", "step_begin", 100, step=1, batch=batch)
    emit("driver", "train_need_batch", 100, step=1, batch=batch)
    emit("driver", "train_batch_ready", 100, step=1, batch=batch, got_samples=expected_requests)
    emit("driver", "actor_update_begin", 110, step=1, batch=batch, version_before=0)
    emit("driver", "actor_update_end", 120, step=1, batch=batch, version_after=1)
    emit_sync(1, 121, 128, "step1", 0, 1)
    emit("driver", "step_complete", 130, step=1, batch=batch)
    emit("driver", "training_complete", 130, step=1)
    return clock, events
