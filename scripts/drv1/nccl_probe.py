# Copyright 2026 Individual Contributor: HanlinDu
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
"""NCCL placement/payload probe adapted from #3; run only in the requested GPU containers."""

import argparse
import os
import socket
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from verify import (
    PROFILES,
    SCHEMA,
    cuda_physical_gpu_uuid,
    digest,
    gpu_model_matches,
    identity,
    policy_digest,
    save,
    tool_digest,
)


def main():
    """Require clean matching candidates and physical device identities on every rank."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    model, nodes = PROFILES[args.profile]
    if not torch.cuda.is_available() or torch.cuda.device_count() != 8:
        raise RuntimeError("Expose exactly eight GPUs per container")
    if args.output.exists():
        raise RuntimeError("Use a fresh probe output path on every node")
    torch.cuda.set_device(local_rank)
    before = identity()
    if not before["clean"]:
        raise RuntimeError("Probe requires a clean candidate checkout on every node")
    os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
    dist.init_process_group("nccl", timeout=timedelta(seconds=180))
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        if world != nodes * 8:
            raise RuntimeError("World size does not match the requested profile")
        gpu = torch.cuda.get_device_name(local_rank)
        if not gpu_model_matches(gpu, model):
            raise RuntimeError(f"Wrong GPU model for this profile: {gpu}")
        gpu_uuid = getattr(torch.cuda.get_device_properties(local_rank), "uuid", None)
        if not gpu_uuid:
            raise RuntimeError("A physical GPU UUID is required; device indices are not identity evidence")
        physical_uuid = cuda_physical_gpu_uuid(str(gpu_uuid))
        info = {
            "rank": rank,
            "local_rank": local_rank,
            "host": socket.gethostname(),
            "gpu": gpu,
            "uuid": physical_uuid,
            "cuda_uuid": str(gpu_uuid),
            "capability": list(torch.cuda.get_device_capability(local_rank)),
            **before,
        }
        ranks = [None] * world
        dist.all_gather_object(ranks, info)
        if len({item["host"] for item in ranks}) != nodes or len({item["uuid"] for item in ranks}) != world:
            raise RuntimeError("Distinct physical nodes and GPUs are required")
        if any(item["sha"] != before["sha"] or item["tree"] != before["tree"] for item in ranks):
            raise RuntimeError("Containers are running different code")
        values = torch.full((1024 * 1024,), float(rank + 1), device="cuda")
        dist.all_reduce(values)
        torch.testing.assert_close(values, torch.full_like(values, world * (world + 1) / 2), rtol=0, atol=0)
        values.fill_(7 if rank == 0 else -1)
        dist.broadcast(values, src=0)
        torch.testing.assert_close(values, torch.full_like(values, 7), rtol=0, atol=0)
        gathered = [torch.zeros(1, device="cuda", dtype=torch.int64) for _ in range(world)]
        dist.all_gather(gathered, torch.tensor([rank], device="cuda"))
        if [item.item() for item in gathered] != list(range(world)):
            raise RuntimeError("All-gather payload mismatch")
        outgoing = torch.full((1024,), rank, device="cuda", dtype=torch.int64)
        incoming = torch.empty_like(outgoing)
        requests = dist.batch_isend_irecv(
            [
                dist.P2POp(dist.isend, outgoing, (rank + 1) % world),
                dist.P2POp(dist.irecv, incoming, (rank - 1) % world),
            ]
        )
        for request in requests:
            request.wait()
        torch.testing.assert_close(incoming, torch.full_like(incoming, (rank - 1) % world), rtol=0, atol=0)
        torch.cuda.synchronize()
        if identity() != before:
            raise RuntimeError("Checkout changed during probe")
        dist.barrier()
        if rank == 0:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            save(
                args.output,
                {
                    "schema": SCHEMA,
                    "kind": "nccl-probe",
                    "status": "passed",
                    "profile": args.profile,
                    **before,
                    "ranks": ranks,
                    "verifier_sha256": tool_digest(),
                    "policy_sha256": policy_digest(),
                    "probe_code_sha256": digest(Path(__file__)),
                    "torch": torch.__version__,
                    "cuda": torch.version.cuda,
                    "nccl": list(torch.cuda.nccl.version()),
                    "checks": ["all_reduce", "broadcast", "all_gather", "ring_p2p"],
                },
            )
            print(f"NCCL payload probe completed: {args.output}")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
