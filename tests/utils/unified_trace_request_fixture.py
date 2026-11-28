"""Reusable one-batch unified-trace fixture (stdlib only).

Import :func:`build_one_batch_fixture` for analyzer/CLI smoke tests.  It returns
``(clock, events)`` with a complete driver step, one worker, two samples and two
LLM turns per sample.
"""

ORIGIN = 1_000_000_000
IDENTITY = {"run_id": "fixture", "boot_id": "boot-fixture", "time_namespace": "time:[fixture]"}


def build_one_batch_fixture(batch=1, expected_requests=2):
    events = []
    seq = {}
    shift = {"ns": 0}

    def emit(source, name, ns, **fields):
        seq[source] = seq.get(source, -1) + 1
        events.append(
            {**IDENTITY, "source": source, "seq": seq[source], "name": name, "ns": ORIGIN + ns + shift["ns"], **fields}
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
    emit("worker0", "worker_init_begin", 1, worker=0, worker_pid=11, reused=False)
    emit("worker0", "worker_init_end", 2, worker=0, worker_pid=11, reused=False)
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
    emit("driver", "driver_worker_dispatch", 5, batch=batch, worker=0, sample_count=expected_requests, worker_pid=None)
    emit(
        "worker0",
        "worker_batch_begin",
        6,
        batch=batch,
        worker=0,
        worker_pid=11,
        sample_count=expected_requests,
        reused=False,
    )

    for req in range(expected_requests):
        for turn in range(2):
            base = 10 + req * 30 + turn * 8
            common = {
                "batch": batch,
                "worker": 0,
                "req": req,
                "turn": turn,
                "sample_index": req,
                "rollout_n": 0,
                "priority": req,
                "prompt_tokens": 10 + req,
            }
            emit("worker0", "client_enter", base, **common)
            emit("worker0", "allocator_req", base + 1, **common)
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
                replica_id="r0",
            )
            emit("worker0", "dispatch", base + 4, **common, replica_id="r0")
            complete = {k: v for k, v in common.items() if k != "prompt_tokens"}
            emit(
                "worker0",
                "client_complete",
                base + 6,
                **complete,
                prompt_tokens=10 + req,
                response_tokens=2 + req,
                replica_id="r0",
            )
            emit(
                "worker0",
                "client_reply",
                base + 6,
                **complete,
                prompt_tokens=10 + req,
                response_tokens=2 + req,
                replica_id="r0",
            )

    emit(
        "worker0",
        "worker_batch_end",
        90,
        batch=batch,
        worker=0,
        worker_pid=11,
        sample_count=expected_requests,
        result_count=expected_requests,
    )
    emit(
        "worker0",
        "worker_result_ready",
        91,
        batch=batch,
        worker=0,
        worker_pid=11,
        sample_count=expected_requests,
        result_count=expected_requests,
    )
    emit(
        "driver",
        "driver_worker_result",
        92,
        batch=batch,
        worker=0,
        sample_count=expected_requests,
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
