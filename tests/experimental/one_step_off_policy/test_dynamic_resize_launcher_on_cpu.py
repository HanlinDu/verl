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

"""The two versions of ``shell/run_dynamic_resize.sh``: what the launcher runs, without running it.

A stand-in ``python3`` at the front of ``PATH`` records every command the launcher starts, and where and
in which environment it starts it.
"""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
LAUNCHER = REPO_ROOT / "verl/experimental/one_step_off_policy/shell/run_dynamic_resize.sh"

STAND_IN_PYTHON3 = f"""#!{sys.executable}
import json, os, shlex, sys

if sys.argv[1:] == ["-"]:  # the data conversion script on stdin: hand the launcher its two paths back
    if os.environ.get("CONVERT_EXIT"):
        sys.exit(int(os.environ["CONVERT_EXIT"]))
    print("TRAIN_FILE=" + shlex.quote(os.path.join(os.environ["DYN_RESIZE_DATA_DIR"], "train.verl.parquet")))
    print("VAL_FILE=" + shlex.quote(os.path.join(os.environ["DYN_RESIZE_DATA_DIR"], "val.verl.parquet")))
    sys.exit(0)
with open(os.environ["RECORD"], "a") as record:
    record.write(json.dumps({{"argv": sys.argv[1:], "env": dict(os.environ), "cwd": os.getcwd()}}) + "\\n")
if len(sys.argv) > 2 and sys.argv[2] == "freeze-inputs":
    sys.exit(int(os.environ.get("INPUT_CAPTURE_EXIT", "0")))
"""


@pytest.fixture
def launch(tmp_path):
    """Run the launcher with ``env`` on top of a bare environment; its exit code and the commands it started."""
    stand_in = tmp_path / "bin" / "python3"
    stand_in.parent.mkdir()
    stand_in.write_text(STAND_IN_PYTHON3)
    stand_in.chmod(0o755)
    record = tmp_path / "record.jsonl"

    def run(*args, **env):
        record.unlink(missing_ok=True)
        env = {
            "PATH": f"{stand_in.parent}:{os.environ['PATH']}",
            "RECORD": str(record),
            "CKPT_DIR": str(tmp_path / "ckpt"),
            "MODEL_PATH": "/models/some-lm",
            **env,
        }
        result = subprocess.run(["bash", str(LAUNCHER), *args], env=env, capture_output=True, text=True, timeout=120)
        commands = [json.loads(line) for line in record.read_text().splitlines()] if record.exists() else []
        return result.returncode, commands

    run.trace = [
        "trainer.dynamic_resize.trace.enable=true",
        f"trainer.dynamic_resize.trace.path={tmp_path}/ckpt/resize_trace.jsonl",
    ]
    return run


def _is_training(command):
    return command["argv"][:2] == ["-m", "verl.experimental.one_step_off_policy.main_ppo"]


def test_plain_version_only_starts_training(launch):
    code, commands = launch("trainer.total_training_steps=3")

    assert code == 0
    (training,) = commands
    assert _is_training(training)
    assert training["argv"][-1] == "trainer.total_training_steps=3"
    assert not [arg for arg in training["argv"] if "dynamic_resize.trace" in arg]
    assert "VERL_LOGGING_LEVEL" not in training["env"]


def test_acceptance_input_capture_uses_prepared_files_before_training(launch):
    output = "/evidence/with spaces/inputs-before.json"
    code, commands = launch(DRV1_INPUT_MANIFEST=output)
    assert code == 0
    capture, training = commands
    assert capture["argv"][:2] == [str(REPO_ROOT / "scripts/drv1/verify.py"), "freeze-inputs"]
    options = dict(zip(capture["argv"][2::2], capture["argv"][3::2], strict=True))
    assert options["--model"] == "/models/some-lm"
    assert options["--output"] == output
    assert "data.train_files=" + options["--train-file"] in training["argv"]
    assert "data.val_files=" + options["--val-file"] in training["argv"]
    assert options["--train-file"].endswith("/data/train.verl.parquet")
    assert _is_training(training)


def test_input_evidence_failure_stops_before_gpu_training(launch):
    code, commands = launch(DRV1_INPUT_MANIFEST="/evidence/inputs-before.json", INPUT_CAPTURE_EXIT="17")
    assert code == 17
    assert len(commands) == 1
    assert commands[0]["argv"][1] == "freeze-inputs"
    assert not any(_is_training(command) for command in commands)


def test_data_preparation_failure_is_not_swallowed_by_eval(launch):
    code, commands = launch(DRV1_INPUT_MANIFEST="/evidence/inputs-before.json", CONVERT_EXIT="23")
    assert code == 23
    assert commands == []


def test_empty_input_capture_setting_preserves_the_plain_launcher(launch):
    code, commands = launch(DRV1_INPUT_MANIFEST="")
    assert code == 0 and len(commands) == 1
    assert _is_training(commands[0])


def test_verification_version_starts_the_same_training_with_every_resize_log(launch):
    _, (plain,) = launch("trainer.total_training_steps=3")
    code, commands = launch("trainer.total_training_steps=3", VERL_RESIZE_VERIFY="1")

    assert code == 0
    (training,) = commands  # nothing runs before training
    # the training of the plain version, in which the workers verify every switch, every resize line is
    # logged and every step is traced; what the caller appends still comes last
    assert training["argv"] == plain["argv"][:-1] + launch.trace + ["trainer.total_training_steps=3"]
    assert training["env"]["VERL_RESIZE_VERIFY"] == "1"
    assert training["env"]["VERL_LOGGING_LEVEL"] == "DEBUG"


def test_verification_version_does_not_depend_on_the_backend(launch):
    code, commands = launch(VERL_RESIZE_VERIFY="1", HOST_STAGING_BACKEND="disk_fallback")

    assert code == 0
    (training,) = commands
    assert _is_training(training)
    assert training["env"]["VERL_LOGGING_LEVEL"] == "DEBUG"
    assert training["argv"][-2:] == launch.trace


def test_verification_version_keeps_a_logging_level_the_caller_chose(launch):
    code, commands = launch(VERL_RESIZE_VERIFY="1", VERL_LOGGING_LEVEL="INFO")

    assert code == 0
    assert [command["env"]["VERL_LOGGING_LEVEL"] for command in commands] == ["INFO"]


@pytest.mark.parametrize(
    "case",
    [
        "disabled",
        "fixed-layout",
        "resize",
        "startup-fused",
        "worker-reuse",
        "retained-batch",
        "group-reuse",
        "combined",
        "startup-group-reuse",
        "critic-gae",
    ],
)
def test_portable_recipe_composes_against_actual_hydra_configuration(case):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    source = REPO_ROOT / "scripts/drv1/verify.py"
    spec = importlib.util.spec_from_file_location("drv1_recipe_validation", source)
    verify = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verify)
    args = SimpleNamespace(
        case=case,
        model="/models/test",
        train_file="/data/train.parquet",
        val_file="/data/test.parquet",
        run_directory="/evidence/new-run",
        steps=6,
        samples=4,
        batch_size=24,
        mini_batch_size=12,
        response_length=512,
        record_weight_sync=None,
    )
    plan = verify.diagnostic_recipe(args)
    env = plan["environment"]
    overrides = [
        f"trainer.n_gpus_per_node={8 - int(env['N_GPUS_ROLLOUT'])}",
        f"rollout.n_gpus_per_node={env['N_GPUS_ROLLOUT']}",
        f"+trainer.dynamic_resize.hard_switch.enable={env['HARD_SWITCH_ENABLE']}",
        f"actor_rollout_ref.model.path={env['MODEL_PATH']}",
        f"data.train_files={env['TRAIN_FILE']}",
        f"data.val_files={env['VAL_FILE']}",
        f"trainer.total_training_steps={env['TOTAL_TRAINING_STEPS']}",
        *plan["argv"][2:],
    ]
    config_directory = REPO_ROOT / "verl/experimental/one_step_off_policy/config"
    with initialize_config_dir(config_dir=str(config_directory), version_base=None):
        config = compose(config_name="one_step_off_ppo_trainer_dynamic_resize", overrides=overrides)
    for feature, path in verify.FEATURE_PATHS.items():
        assert OmegaConf.select(config, path) is plan["features"][feature]
    assert config.actor_rollout_ref.model.path == args.model
    assert config.trainer.unified_trace.enable is True
    assert config.actor_rollout_ref.rollout.checkpoint_engine.record_weight_sync is (case != "disabled")
    if case in {"startup-fused", "startup-group-reuse", "combined"}:
        assert (config.trainer.n_gpus_per_node, config.rollout.n_gpus_per_node) == (2, 6)
    else:
        assert (config.trainer.n_gpus_per_node, config.rollout.n_gpus_per_node) == (4, 4)
