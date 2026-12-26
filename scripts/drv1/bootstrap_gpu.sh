#!/usr/bin/env bash
set -euo pipefail
script_directory="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${PYTHON:-python3}" - "$script_directory" "$@" <<'PY'
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import signal
import stat
import subprocess
import sys

script_directory = Path(sys.argv.pop(1))
parser = argparse.ArgumentParser(description="Restore the pinned GPU environment offline; never claim GPU acceptance.")
parser.add_argument("--wheelhouse", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--python", default=sys.executable)
parser.add_argument("--uv", default="uv")
parser.add_argument("--cuda-home", type=Path, default=Path("/usr/local/cuda"))
parser.add_argument("--verify-only", action="store_true")
args = parser.parse_args()


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        while contents := stream.read(1024 * 1024):
            checksum.update(contents)
    return checksum.hexdigest()


def unique(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError("Duplicated manifest key: " + name)
        result[name] = value
    return result


def load(path):
    return json.loads(path.read_text(), object_pairs_hook=unique)


def validate(profile, wheelhouse, requirements):
    if (
        type(profile.get("schema")) is not int or profile["schema"] != 1
        or profile.get("profile") != "h20-8-cu130"
        or profile.get("uv_version") != "0.9.5"
        or profile.get("python") != {"implementation": "CPython", "major": 3, "minor": 12}
        or profile.get("platform") != {"system": "Linux", "machine": "x86_64"}
    ):
        raise ValueError("Unsupported GPU installation profile")
    packages = profile.get("packages")
    if (
        not isinstance(packages, list) or not packages
        or type(profile.get("package_count")) is not int
        or profile["package_count"] != len(packages)
    ):
        raise ValueError("Incomplete package manifest")
    names, filenames, lines = set(), set(), []
    for package in packages:
        if not isinstance(package, dict):
            raise ValueError("Malformed package entry")
        name, version = package.get("name"), package.get("version")
        filename, checksum = package.get("filename"), package.get("sha256")
        if (
            not isinstance(name, str) or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name)
            or not isinstance(version, str) or not re.fullmatch(r"[0-9][A-Za-z0-9.+!-]*", version)
            or not isinstance(filename, str) or Path(filename).name != filename
            or not re.fullmatch(r"[A-Za-z0-9_+.-]+\.whl", filename)
            or not isinstance(checksum, str) or not re.fullmatch(r"[a-f0-9]{64}", checksum)
            or not isinstance(package.get("metadata_sha256"), str)
            or not re.fullmatch(r"[a-f0-9]{64}", package["metadata_sha256"])
            or type(package.get("bytes")) is not int or package["bytes"] <= 0
            or name in names or filename in filenames
        ):
            raise ValueError("Invalid or duplicated package identity")
        names.add(name)
        filenames.add(filename)
        path = wheelhouse / filename
        if (
            not path.exists() or path.is_symlink() or not stat.S_ISREG(path.stat().st_mode)
            or path.resolve().parent != wheelhouse
            or path.stat().st_size != package["bytes"] or digest(path) != checksum
        ):
            raise ValueError("Missing or altered wheel: " + filename)
        lines.append((name, name + "==" + version + " --hash=sha256:" + checksum))
    expected = "\n".join(line for _, line in sorted(lines)) + "\n"
    if requirements.read_bytes() != expected.encode():
        raise ValueError("Requirements differ from the artifact manifest")
    return packages


output = args.output.expanduser()
state = {"status": "preflight", "gpu_acceptance": False, "commands": []}
created_output = False
try:
    if output.exists() or output.is_symlink():
        raise ValueError("Output must not already exist; no existing environment is overwritten")
    output = output.resolve()
    manifest_path = script_directory / "gpu-h20-cu130-artifacts.json"
    requirements = script_directory / "requirements-gpu-h20-cu130.txt"
    profile = load(manifest_path)
    wheelhouse = args.wheelhouse.expanduser().resolve(strict=True)
    if not wheelhouse.is_dir():
        raise ValueError("Wheelhouse must be a directory")
    packages = validate(profile, wheelhouse, requirements)
    state.update(
        bootstrap_sha256=digest(script_directory / "bootstrap_gpu.sh"),
        manifest_sha256=digest(manifest_path),
        requirements_sha256=digest(requirements),
        package_count=len(packages),
    )
    if args.verify_only:
        output.mkdir(parents=True)
        created_output = True
        state["status"] = "verified-artifacts-only"
    else:
        if platform.system() != "Linux" or platform.machine() != "x86_64":
            raise ValueError("GPU installation requires Linux x86_64")
        uv = shutil.which(args.uv)
        python = shutil.which(args.python)
        if uv is None or python is None:
            raise ValueError("Existing uv 0.9.5 and CPython 3.12 executables are required")
        cuda_home = args.cuda_home.expanduser().resolve(strict=True)
        if not cuda_home.is_dir():
            raise ValueError("An existing CUDA toolkit directory is required")
        output.mkdir(parents=True)
        created_output = True
        temporary = output / "tmp"
        temporary.mkdir()
        venv = output / "venv"
        environment = {
            "PATH": "/usr/bin:/bin:/usr/local/bin", "HOME": str(output), "TMPDIR": str(temporary),
            "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1", "UV_NO_CONFIG": "1",
            "UV_CACHE_DIR": str(output / "cache"), "UV_LINK_MODE": "copy",
            "UV_CONCURRENT_INSTALLS": "4", "CUDA_VISIBLE_DEVICES": "",
        }

        def run(label, arguments, timeout=1800):
            logfile = output / (label + ".log")
            with logfile.open("x") as stream:
                process = subprocess.Popen(
                    arguments, env=environment, stdout=stream, stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                try:
                    code = process.wait(timeout=timeout)
                except BaseException as original_error:
                    try:
                        try:
                            os.killpg(process.pid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                        try:
                            process.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            try:
                                os.killpg(process.pid, signal.SIGKILL)
                            except ProcessLookupError:
                                pass
                            process.wait(timeout=10)
                    except BaseException as cleanup_error:
                        original_error.add_note("Bootstrap child cleanup also failed: " + repr(cleanup_error))
                    raise
            state["commands"].append({
                "label": label, "argv": arguments, "exit_code": code, "log_sha256": digest(logfile),
            })
            if code:
                raise RuntimeError(label + " failed; inspect the preserved log")

        run("uv-version", [uv, "--version"], 30)
        if (output / "uv-version.log").read_text().split()[:2] != ["uv", "0.9.5"]:
            raise ValueError("The profile requires uv 0.9.5")
        run("python-version", [
            python, "-I", "-c",
            "import json,platform,sys; print(json.dumps([platform.python_implementation(),*sys.version_info[:2]]))",
        ], 30)
        if load(output / "python-version.log") != ["CPython", 3, 12]:
            raise ValueError("The profile requires CPython 3.12")
        run("create-venv", [uv, "--no-config", "venv", "--python", python, str(venv)])
        if "include-system-site-packages = false" not in (venv / "pyvenv.cfg").read_text():
            raise ValueError("The new environment must not inherit system packages")
        run("install", [
            uv, "--no-config", "pip", "sync", "--python", str(venv / "bin/python"),
            "--offline", "--no-index", "--find-links", str(wheelhouse),
            "--require-hashes", "--no-build", "--no-cache", str(requirements),
        ])
        run("dependency-check", [uv, "--no-config", "pip", "check", "--python", str(venv / "bin/python")])
        installed_check = """
import hashlib,importlib.metadata as metadata,json,re,sys
from pathlib import Path
expected={item['name']:item for item in json.loads(Path(sys.argv[1]).read_text())['packages']}
distributions=list(metadata.distributions())
actual={re.sub(r'[-_.]+','-',item.metadata['Name']).lower():item for item in distributions}
assert len(actual)==len(distributions) and set(actual)==set(expected)
for name,record in expected.items():
 distribution=actual[name]
 assert distribution.version==record['version'],name
 entries=[entry for entry in distribution.files if entry.name=='METADATA' and len(entry.parts)==2
          and entry.parts[0].endswith('.dist-info')]
 assert len(entries)==1,name
 path=Path(distribution.locate_file(entries[0])).resolve()
 assert path.is_relative_to(Path(sys.prefix).resolve()),name
 assert hashlib.sha256(path.read_bytes()).hexdigest()==record['metadata_sha256'],name
print(json.dumps({'packages':len(actual),'metadata_bytes_verified':True,'system_site_packages':False}))
"""
        run("installed-metadata", [
            str(venv / "bin/python"), "-I", "-B", "-c", installed_check, str(manifest_path),
        ])
        site = venv / "lib/python3.12/site-packages"
        libraries = [site / "torch/lib", *sorted((site / "nvidia").rglob("lib"))]
        libraries.extend([Path("/usr/local/nvidia/lib"), Path("/usr/local/nvidia/lib64"), cuda_home / "compat"])
        library_path = ":".join(str(path) for path in libraries if path.is_dir())
        wrapper = output / "run-python"
        wrapper.write_text(
            "#!/usr/bin/env bash\nset -euo pipefail\n"
            "unset PYTHONHOME PYTHONPATH\n"
            "export PYTHONNOUSERSITE=1\n"
            "export PYTHONDONTWRITEBYTECODE=1\n"
            "export PATH=" + shlex.quote(str(venv / "bin") + ":" + str(cuda_home / "bin") + ":/usr/bin:/bin") + "\n"
            "export CUDA_HOME=" + shlex.quote(str(cuda_home)) + "\n"
            "export LD_LIBRARY_PATH=" + shlex.quote(library_path) + "\n"
            "exec " + shlex.quote(str(venv / "bin/python")) + ' "$@"\n'
        )
        wrapper.chmod(0o755)
        state.update(status="installed-metadata-verified", wrapper=str(wrapper), venv=str(venv))
    (output / "bootstrap.json").write_text(json.dumps(state, indent=2) + "\n")
    print(json.dumps(state))
except BaseException as error:
    state.update(status="failed", error_type=type(error).__name__, error=str(error))
    if created_output and output.is_dir() and not (output / "bootstrap.json").exists():
        (output / "bootstrap.json").write_text(json.dumps(state, indent=2) + "\n")
    print(json.dumps(state), file=sys.stderr)
    if not isinstance(error, Exception):
        raise
    raise SystemExit(1) from error
PY
