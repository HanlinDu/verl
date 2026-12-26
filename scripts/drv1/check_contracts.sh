#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"
python="${PYTHON:-.venv/bin/python}"
output="${1:?Usage: bash scripts/drv1/check_contracts.sh /absolute/new/evidence-directory}"
export PYTHONDONTWRITEBYTECODE=1

"$python" - "$output" <<'PY'
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

output = Path(sys.argv[1])
if not output.is_absolute():
    raise SystemExit("Evidence directory must be absolute")
output.mkdir(parents=True, exist_ok=False)

def git(*args):
    return subprocess.check_output(["git", *args]).decode().strip()

paths = subprocess.check_output(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"])
hashes = {}
for entry in paths.split(b"\0"):
    if not entry:
        continue
    name = os.fsdecode(entry)
    source = Path(name)
    if source.is_symlink():
        contents = os.fsencode(os.readlink(source))
    elif source.is_file():
        contents = source.read_bytes()
    else:
        continue
    hashes[name] = hashlib.sha256(contents).hexdigest()
manifest = {
    "scope": "local CPU contract evidence; not a GPU or merge acceptance",
    "base_ref": "origin/v1",
    "base_sha": git("rev-parse", "origin/v1"),
    "head_sha": git("rev-parse", "HEAD"),
    "head_tree": git("rev-parse", "HEAD^{tree}"),
    "worktree_status": git("status", "--short"),
    "source_sha256": hashes,
    "python": sys.version,
    "platform": platform.platform(),
    "packages": sorted(f"{item.metadata['Name']}=={item.version}" for item in importlib.metadata.distributions()),
}
(output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
PY

tests=(
  tests/experimental/one_step_off_policy/test_unified_trace_runtime_on_cpu.py
  tests/experimental/one_step_off_policy/test_startup_fused_on_cpu.py
  tests/checkpoint_engine/test_group_reuse_on_cpu.py
  tests/checkpoint_engine/test_weight_sync_observation_on_cpu.py
  tests/utils/test_unified_trace_on_cpu.py
  tests/utils/test_unified_trace_sync_on_cpu.py
  tests/utils/test_unified_trace_requests_on_cpu.py
  tests/utils/test_unified_trace_llm_client_on_cpu.py
  tests/utils/test_agent_loop_worker_producer_on_cpu.py
)
set +e
"$python" -B -m pytest -q -o "cache_dir=$output/pytest-cache" \
  --junitxml="$output/junit.xml" "${tests[@]}" 2>&1 | tee "$output/pytest.log"
result=${PIPESTATUS[0]}
set -e
printf '%s\n' "$result" > "$output/exit-code.txt"
"$python" - "$output" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

output = Path(sys.argv[1])
digests = {
    item.name: hashlib.sha256(item.read_bytes()).hexdigest()
    for item in output.iterdir()
    if item.is_file()
}
(output / "artifact-sha256.json").write_text(json.dumps(digests, indent=2, sort_keys=True) + "\n")
PY
exit "$result"
