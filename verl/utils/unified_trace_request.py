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

"""JSON-serializable trace context and per-request scope for the unified trace.

The driver starts a :class:`verl.utils.unified_trace.Recorder` and stores a plain
dict under ``trainer.unified_trace.context``.  Ray workers receive that config,
call :func:`trace_context` and attach their own process-local recorder.  The
request scope is a ``contextvars`` value so each LLM turn can be tagged without
changing any public request or routing identifier.
"""

from contextvars import ContextVar

from omegaconf import OmegaConf

_request_scope = ContextVar("verl_unified_trace_request", default=None)


def batch_identity(meta_info, fallback_size=0, strict=False):
    """Return ``(batch_id, sample_count)`` from the driver batch carrier.

    ``strict`` is used when tracing is enabled.  In that mode a batch without
    ``meta_info["unified_trace"]`` is untagged (e.g. validation) and returns
    ``None`` so it is simply not traced; there is no step-number fallback and
    no join by ``global_steps``.  A malformed carrier raises ``ValueError``.
    """
    meta = meta_info or {}
    info = meta.get("unified_trace")
    if not isinstance(info, dict):
        if strict:
            return None
        return (int(meta.get("global_steps", -1)), int(fallback_size))
    if "batch" not in info or "sample_count" not in info:
        if strict:
            raise ValueError("unified trace requires meta_info['unified_trace'] = {'batch': int, 'sample_count': int}")
        return (int(meta.get("global_steps", -1)), int(fallback_size))
    return int(info["batch"]), int(info["sample_count"])


def trace_context(config):
    """Return the plain dict trace context from ``config``, or ``None``."""
    if config is None:
        return None
    try:
        section = config.trainer.get("unified_trace", {})
    except (AttributeError, TypeError):
        return None
    if not section.get("enable", False):
        return None
    context = section.get("context")
    if not context:
        return None
    if isinstance(context, dict):
        return dict(context)
    return OmegaConf.to_container(context, resolve=True)


def set_request_scope(scope):
    """Install a mutable per-sample trace scope; returns the context token."""
    return _request_scope.set(scope)


def current_request_scope():
    """Return the active per-sample trace scope, or ``None``."""
    return _request_scope.get()


def reset_request_scope(token):
    """Restore the previous request scope."""
    _request_scope.reset(token)
