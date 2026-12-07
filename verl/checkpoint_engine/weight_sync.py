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

"""Local weight-application evidence, independent of optional transport engines.

Importing this module requires only the standard library. Tensor observation is
opt-in and imports torch lazily. Samples are bounded, deterministic observations,
not a claim that unsampled or differently packed/sharded tensors are equal.
"""

import hashlib
import json
import logging
import math
import os
import socket
import time
import uuid
from pathlib import Path

_PROCESS_IDENTITY = None
_MAX_SAMPLE_TENSORS = 16
_MAX_SAMPLE_ELEMENTS = 64


def record_sync_event(context: dict | None, event: str, **fields) -> None:
    """Append an event to this process's JSONL file; I/O errors are fatal."""
    if context is None or context.get("record_dir") is None:
        return
    global _PROCESS_IDENTITY
    pid = os.getpid()
    if _PROCESS_IDENTITY is None or _PROCESS_IDENTITY["pid"] != pid:
        _PROCESS_IDENTITY = {"pid": pid, "node": socket.gethostname(), "process_incarnation": uuid.uuid4().hex}
    identity = _PROCESS_IDENTITY
    record = {
        **context,
        **fields,
        **identity,
        "event": event,
        "monotonic_ns": time.monotonic_ns(),
        "wall_time_ns": time.time_ns(),
    }
    directory = Path(context["record_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"weight-sync-{identity['node']}-{pid}-{identity['process_incarnation']}.jsonl"
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")


def record_sync_failure(context, event, error, **fields):
    """Record failure without replacing an already-propagating original error."""
    try:
        record_sync_event(context, event, error_type=type(error).__name__, error=str(error), **fields)
    except Exception as record_error:
        add_note = getattr(error, "add_note", None)
        if callable(add_note):
            add_note(f"Weight-sync failure recording also failed: {record_error!r}")
        else:
            logging.getLogger(__name__).exception(
                "Weight-sync failure recording also failed; preserving original %s: %s",
                type(error).__name__,
                error,
            )


def _validate_context(context, global_steps):
    version = context.get("weight_version")
    if isinstance(version, bool) or not isinstance(version, int) or version < 0:
        raise ValueError("weight sync requires an explicit nonnegative weight_version")
    if context.get("legacy_global_steps") != global_steps:
        raise ValueError("weight sync context must preserve legacy global_steps unchanged")


class _ReceivedWeights:
    def __init__(self, weights):
        self.weights = weights
        self.exhausted = False

    async def __aiter__(self):
        if hasattr(self.weights, "__aiter__"):
            async for item in self.weights:
                yield item
        else:
            for item in self.weights:
                yield item
        self.exhausted = True


async def apply_received_weights(engine, adapter, global_steps) -> None:
    """Apply the existing receive iterator, publishing success only on exhaustion."""
    context = getattr(engine, "sync_context", None)
    if context is None:
        weights = engine.receive_weights(global_steps=global_steps)
        await adapter.update_weights(weights, global_steps=global_steps)
        return
    _validate_context(context, global_steps)
    if not getattr(adapter, "supports_weight_sync_observation", False):
        raise TypeError("active weight sync requires an observation-capable rollout adapter")
    begin_error = None
    try:
        record_sync_event(context, "receive_apply_begin")
    except BaseException as error:
        begin_error = error
    try:
        weights = _ReceivedWeights(engine.receive_weights(global_steps=global_steps))
        if begin_error is not None:
            # The sender blocks on a synchronous bucket ACK. Preserve the first
            # recording error, but complete the protocol so every bucket is
            # ACKed without loading or publishing a model version.
            # Drain without observation, then preserve the first error. No
            # receive_apply_complete or independent version is published.
            await adapter.update_weights(
                weights,
                global_steps=global_steps,
                weight_sync_context=context,
                weight_sync_skip_observation=True,
            )
            raise begin_error
        else:
            await adapter.update_weights(weights, global_steps=global_steps, weight_sync_context=context)
            if not weights.exhausted:
                raise RuntimeError("rollout returned before exhausting the received weight iterator")
            record_sync_event(
                context, "receive_apply_complete", application_evidence_event="weight_apply_complete"
            )
    except BaseException as error:
        if begin_error is not None and error is not begin_error:
            add_note = getattr(begin_error, "add_note", None)
            if callable(add_note):
                add_note(f"Weight protocol drain after begin failure also failed: {error!r}")
        record_sync_failure(context, "receive_apply_failed", begin_error if begin_error is not None else error)
        if begin_error is not None and error is not begin_error:
            raise begin_error from error
        raise


def _metadata(name, tensor):
    if not isinstance(name, str) or not name:
        raise ValueError("weight names must be nonempty strings")
    shape = list(tensor.shape)
    count = tensor.numel()
    if math.prod(shape) != count:
        raise ValueError(f"invalid element count for weight {name}")
    return {"name": name, "shape": shape, "dtype": str(tensor.dtype), "numel": count}


def _name_order(name):
    return hashlib.sha256(name.encode("utf-8")).hexdigest(), name


def _tensor_sample(tensor):
    # Advanced indexing gathers at most 64 elements, including noncontiguous
    # tensors, without flattening/copying the complete parameter first.
    import torch

    count = tensor.numel()
    size = min(count, _MAX_SAMPLE_ELEMENTS)
    indices = [i * (count - 1) // (size - 1) for i in range(size)] if size > 1 else [0] * size
    if not indices:
        selected = tensor.detach().new_empty((0,))
    elif tensor.ndim == 0:
        selected = tensor.detach().reshape(1)
    else:
        coordinates = []
        stride = count
        for dimension in tensor.shape:
            stride //= dimension
            coordinates.append(torch.tensor([(index // stride) % dimension for index in indices], device=tensor.device))
        selected = tensor.detach()[tuple(coordinates)]
    raw = bytes(selected.cpu().contiguous().reshape(-1).view(torch.uint8).tolist())
    return {"indices": indices, "digest": hashlib.sha256(raw).hexdigest(), "all_elements": size == count}


class WeightSyncManifest:
    """Observe exactly the tensors consumed by the existing send/load iterator."""

    def __init__(self):
        self.manifest = {}
        self.samples = {}
        self.exhausted = False
        self.failure = None

    def observe(self, name, tensor):
        if name in self.manifest:
            raise ValueError(f"duplicate weight in one sync: {name}")
        self.manifest[name] = _metadata(name, tensor)
        if len(self.samples) < _MAX_SAMPLE_TENSORS:
            # Transfer order is deterministic and shared by sender and loader.
            # Never sample replacement candidates: observation work is bounded.
            self.samples[name] = _tensor_sample(tensor)

    def iter_weights(self, weights):
        for name, tensor in weights:
            # Keep the transport moving even if optional evidence fails: the
            # sender's synchronous bucket ACK wait must still be satisfied.
            if self.failure is None:
                try:
                    self.observe(name, tensor)
                except BaseException as error:
                    self.failure = error
            yield name, tensor
        self.exhausted = True

    def raise_observation_error(self):
        if self.failure is not None:
            raise self.failure
        if not self.exhausted:
            raise RuntimeError("weight producer returned before exhausting the send iterator")

    def summary(self):
        return {
            "parameter_count": len(self.manifest),
            "parameter_numel": sum(item["numel"] for item in self.manifest.values()),
            "manifest": [self.manifest[name] for name in sorted(self.manifest)],
            "samples": [{"name": name, **self.samples[name]} for name in sorted(self.samples)],
            "sample_limits": {"tensors": _MAX_SAMPLE_TENSORS, "elements_per_tensor": _MAX_SAMPLE_ELEMENTS},
            "sample_selection": "first_received_names_evenly_spaced_elements",
        }


class LoadedWeightObserver(WeightSyncManifest):
    """Compare samples against the actual model after its post-load transforms.

    Exact source/model name, shape and dtype matches are comparable. Packed,
    sharded, cast or renamed parameters retain explicit unmatched metadata and
    actual-loaded samples; they are never reported as equality proof.
    """

    def observe_bucket(self, weights):
        for name, tensor in weights:
            self.observe(name, tensor)

    def complete(self, models):
        if not self.manifest:
            raise ValueError("cannot publish a weight version without received parameters")
        evidence = []
        for model_index, model in enumerate(models):
            actual = dict(model.named_parameters())
            actual.update((name, tensor) for name, tensor in model.named_buffers() if name in self.manifest)
            if not actual:
                raise ValueError("cannot observe an inference model without loaded parameters")
            manifest = {name: _metadata(name, tensor) for name, tensor in actual.items()}
            missing = sorted(self.manifest.keys() - actual.keys())
            extra = sorted(actual.keys() - self.manifest.keys())
            shape_mismatches, dtype_mismatches, matched = [], [], set()
            for name in self.manifest.keys() & actual.keys():
                source, target = self.manifest[name], manifest[name]
                if source["shape"] != target["shape"]:
                    shape_mismatches.append(name)
                if source["dtype"] != target["dtype"]:
                    dtype_mismatches.append(name)
                if source["shape"] == target["shape"] and source["dtype"] == target["dtype"]:
                    matched.add(name)
            samples, compared, compared_elements = [], set(), 0
            sample_names = [name for name in self.samples if name in actual]
            remaining = sorted(actual.keys() - set(sample_names), key=_name_order)
            sample_names += remaining[:_MAX_SAMPLE_TENSORS - len(sample_names)]
            for name in sample_names:
                sample = _tensor_sample(actual[name])
                comparable = name in matched and name in self.samples
                if comparable:
                    if sample != self.samples[name]:
                        raise ValueError(f"actual loaded parameter sample differs from received weight: {name}")
                    compared.add(name)
                    compared_elements += len(sample["indices"])
                samples.append({"name": name, **sample, "compared_to_source": comparable})
            full = (
                not missing
                and not extra
                and len(matched) == len(self.manifest)
                and compared == set(self.manifest)
                and all(sample["all_elements"] for sample in samples)
            )
            evidence.append(
                {
                    "model_index": model_index,
                    "parameter_count": len(manifest),
                    "parameter_numel": sum(item["numel"] for item in manifest.values()),
                    "manifest": [manifest[name] for name in sorted(manifest)],
                    "missing_source_names": missing,
                    "model_only_names": extra,
                    "shape_mismatches": sorted(shape_mismatches),
                    "dtype_mismatches": sorted(dtype_mismatches),
                    "exact_metadata_match_count": len(matched),
                    "exact_compare_count": len(compared),
                    "unsampled_parameter_count": len(matched) - len(compared),
                    "compared_element_count": compared_elements,
                    "skipped_layout_count": len(set(missing) | set(shape_mismatches) | set(dtype_mismatches)),
                    "proof_strength": "full-small" if full else "sampled-match" if compared else "not-comparable",
                    "samples": samples,
                }
            )
        if not evidence:
            raise ValueError("cannot publish a weight version without an inference model")
        return {"received": self.summary(), "loaded_models": evidence}
