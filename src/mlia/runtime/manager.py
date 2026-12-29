# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Manage isolated backend installations and run selected backend operations.

The manager reuses verified installations, restores them after failed rebuilds,
and prevents removal during execution. Both local calls and worker
processes must return matching results and files inside the job directory.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import zipfile
from contextlib import contextmanager, nullcontext
from email import message_from_bytes
from pathlib import Path
from typing import Any, Iterator, cast
from urllib.parse import unquote, urlsplit
from uuid import uuid4

from packaging.markers import Marker, default_environment
from packaging.requirements import Requirement
from packaging.utils import (
    InvalidWheelFilename,
    canonicalize_name,
    parse_wheel_filename,
)
from uv import find_uv_bin

from mlia.core.errors import ConfigurationError
from mlia.runtime.catalog import LiveInput, RuntimeDefinition, contained, digest
from mlia.utils.logging import (
    log_boundary_action,
    progress_heartbeat,
    redirect_worker_output,
)

logger = logging.getLogger(__name__)


def runtime_label(definition: RuntimeDefinition) -> str:
    """Read a provider's runtime label with an identifier fallback."""
    return str(definition.data.get("label") or f"runtime {definition.name}")


def operation_label(definition: RuntimeDefinition, operation: str) -> str:
    """Read a provider's operation label with an identifier fallback."""
    spec = definition.data["operations"][operation]
    return str(spec.get("label") or operation.replace("/", " ").replace("-", " "))


def runtime_package_version(
    manager: RuntimeManager, definition: RuntimeDefinition, installed: bool
) -> str:
    """Inspect a ready runtime, falling back to its declared package pin."""
    requirement = Requirement(str(definition.data["package"]))
    declared = next(iter(requirement.specifier)).version
    if installed:
        package_name = canonicalize_name(requirement.name)
        versions = runtime_installed_versions(manager, definition)
        if version := versions.get(package_name):
            return version
    return declared


def runtime_dependencies(
    manager: RuntimeManager, definition: RuntimeDefinition, installed: bool
) -> list[dict[str, str | bool]]:
    """Read direct worker requirements and inspect an existing runtime only."""
    package = Requirement(definition.data["package"])
    package_name = canonicalize_name(package.name)
    requirements: list[tuple[str, Requirement]] = []
    for wheel in definition.data.get("wheels", []):
        path = contained(definition.path.parent, wheel["source"])
        name, _, _, _ = parse_wheel_filename(path.name)
        if name != package_name:
            continue
        try:
            if not path.is_file():
                raise ValueError("Wheel file is missing")
            if digest(path) != wheel["sha256"]:
                raise ValueError("SHA-256 mismatch")
            with zipfile.ZipFile(path) as archive:
                metadata_paths = [
                    name
                    for name in archive.namelist()
                    if name.endswith(".dist-info/METADATA")
                ]
                if len(metadata_paths) != 1:
                    raise ValueError("Expected one wheel METADATA file")
                metadata = message_from_bytes(archive.read(metadata_paths[0]))
                requirements = [
                    (value, Requirement(value))
                    for value in metadata.get_all("Requires-Dist", [])
                ]
        except (OSError, zipfile.BadZipFile, KeyError, ValueError) as exc:
            raise ConfigurationError(
                f"Invalid bundled runtime wheel {path}: {exc}"
            ) from exc
        break

    installed_versions = (
        runtime_installed_versions(manager, definition) if installed else {}
    )

    marker_environment: dict[str, str] = {
        key: str(value) for key, value in default_environment().items()
    }
    python_version, python_full_version = _runtime_python_versions(
        manager, definition, installed
    )
    marker_environment.update(
        {
            "platform_machine": str(
                definition.data.get("architecture") or platform.machine()
            ),
            "sys_platform": str(definition.data.get("platform", "linux")),
            "platform_system": "Linux",
        }
    )
    if python_version:
        marker_environment["python_version"] = python_version
    if python_full_version:
        marker_environment["python_full_version"] = python_full_version
    unknown_interpreter_fields = {
        "implementation_name",
        "implementation_version",
        "platform_python_implementation",
    }
    if python_version is None:
        unknown_interpreter_fields.add("python_version")
    if python_full_version is None:
        unknown_interpreter_fields.add("python_full_version")
    selected_extras = package.extras or {""}
    result: list[dict[str, str | bool]] = []
    for original, requirement in requirements:
        if requirement.marker and not any(
            _marker_may_apply(
                requirement.marker,
                {**marker_environment, "extra": extra},
                unknown_interpreter_fields,
            )
            for extra in selected_extras
        ):
            continue
        name = canonicalize_name(requirement.name)
        pins = list(requirement.specifier)
        declared = (
            pins[0].version
            if len(pins) == 1
            and pins[0].operator == "=="
            and "*" not in pins[0].version
            else None
        )
        if declared is None and requirement.url:
            try:
                _, wheel_version, _, _ = parse_wheel_filename(
                    Path(unquote(urlsplit(requirement.url).path)).name
                )
                declared = str(wheel_version)
            except InvalidWheelFilename:
                pass
        actual = installed_versions.get(name)
        entry: dict[str, str | bool] = {
            "name": requirement.name,
            "requirement": original,
            "source": "wheel",
        }
        if installed:
            entry["available"] = actual is not None
        if version := actual or declared:
            entry["version"] = version
        result.append(entry)
    return sorted(result, key=lambda entry: str(entry["name"]))


def _marker_may_apply(
    marker: Marker, environment: dict[str, str], unknown_fields: set[str]
) -> bool:
    """Evaluate known marker clauses while retaining unknown interpreter clauses."""

    def evaluate(parts: list[Any]) -> bool:
        groups: list[list[bool]] = [[]]
        for part in parts:
            if isinstance(part, list):
                groups[-1].append(evaluate(part))
            elif isinstance(part, tuple):
                lhs, op, rhs = part
                if (
                    lhs.serialize() in unknown_fields
                    or rhs.serialize() in unknown_fields
                ):
                    groups[-1].append(True)
                else:
                    clause = Marker(
                        f"{lhs.serialize()} {op.serialize()} {rhs.serialize()}"
                    )
                    groups[-1].append(clause.evaluate(environment=environment))
            elif part == "or":
                groups.append([])
        return any(all(group) for group in groups)

    return evaluate(marker._markers)


def _runtime_inventory(
    manager: RuntimeManager, definition: RuntimeDefinition
) -> dict[str, Any]:
    """Read the package and interpreter inventory saved during installation."""
    from mlia.runtime import in_process

    local = in_process.inventory(definition)
    if local:
        return local
    try:
        record = json.loads((manager.location(definition) / "ready.json").read_text())
        if not isinstance(record, dict):
            return {}
        inventory = record.get("interpreter", {})
        return inventory if isinstance(inventory, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def runtime_installed_versions(
    manager: RuntimeManager, definition: RuntimeDefinition
) -> dict[str, str]:
    """Read installed package versions without running the runtime interpreter."""
    packages = _runtime_inventory(manager, definition).get("packages", {})
    if not isinstance(packages, dict):
        return {}
    return {
        canonicalize_name(name): version
        for name, version in packages.items()
        if isinstance(name, str) and isinstance(version, str)
    }


def _runtime_python_versions(
    manager: RuntimeManager, definition: RuntimeDefinition, installed: bool
) -> tuple[str | None, str | None]:
    """Use a recorded runtime version, or the numeric selector if available."""
    if installed:
        version = _runtime_inventory(manager, definition).get("python", "")
        if isinstance(version, str) and (
            match := re.match(r"(\d+)\.(\d+)\.(\d+)\b", version)
        ):
            return f"{match[1]}.{match[2]}", match[0]
    selector = str(definition.data.get("python", ""))
    if match := re.fullmatch(r"(\d+)\.(\d+)(?:\.(\d+))?", selector):
        return f"{match[1]}.{match[2]}", selector if match[3] else None
    return None, None


def _environment() -> dict[str, str]:
    """Avoid ambient Python/index configuration leaking into a runtime."""
    return {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("PYTHON", "PIP_", "UV_"))
        and key not in {"VIRTUAL_ENV", "CONDA_PREFIX"}
    }


def _run(
    command: list[str],
    log: Path,
    timeout: float | None,
    *,
    env: dict[str, str],
    cwd: Path | None = None,
    progress: str | None = None,
) -> int:
    """Supervise a whole process group, preserving diagnostics on failure."""
    with (
        log.open("ab") as output,
        subprocess.Popen(
            command,
            stdout=output,
            stderr=subprocess.STDOUT,
            env=env,
            cwd=cwd,
            start_new_session=True,
        ) as process,
    ):
        try:
            return _wait_for_process(process, timeout, progress, log)
        finally:
            _stop_process_group(process)


def _wait_for_process(
    process: subprocess.Popen[bytes],
    timeout: float | None,
    progress: str | None,
    log: Path,
) -> int:
    """Wait for completion while displaying active work when it is quiet."""
    if progress is None:
        return process.wait(timeout=timeout)
    logger.info("Runtime process details: %s", log)
    with progress_heartbeat(logger, progress):
        return process.wait(timeout=timeout)


def _stop_process_group(process: subprocess.Popen[bytes]) -> None:
    """Stop descendants even if the worker has already exited."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    # Finish cleanup within the frontend worker shutdown grace period.
    try:
        process.wait(timeout=1)
    except subprocess.TimeoutExpired:
        pass
    # The parent can exit on TERM while descendants ignore it.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def _tail(path: Path) -> str:
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 8000))
        return stream.read().decode("utf-8", errors="replace")


class RuntimeManager:
    """Manage exact installations without modifying the frontend environment."""

    def __init__(self, root: Path | None = None) -> None:
        """Use an explicit runtime directory or the configured user cache."""
        self.root = (
            root
            or Path(
                os.environ.get("MLIA_RUNTIME_HOME", "~/.mlia/runtimes")
            ).expanduser()
        ).resolve()

    def location(self, definition: RuntimeDefinition) -> Path:
        """Return the named installation directory for this runtime and host."""
        definition.verify_identity()
        parts = definition.name.split("/")
        if any(part in {"", ".", ".."} for part in parts):
            raise ConfigurationError("Invalid runtime name for an installation path")
        location = self.root.joinpath(*parts, platform.machine())
        if not location.resolve().is_relative_to(self.root):
            raise ConfigurationError("Runtime location escapes its store")
        if any(
            path.is_symlink()
            for path in (location, *location.parents)
            if path != self.root and path.is_relative_to(self.root)
        ):
            raise ConfigurationError(
                f"Runtime location is a symlink: {location}. "
                "Remove the obsolete runtime alias and retry installation."
            )
        return location

    @staticmethod
    def supports(definition: RuntimeDefinition) -> bool:
        """Return whether this host can provision and execute the runtime."""
        return sys.platform == "linux" and definition.data.get("architecture") in (
            None,
            platform.machine(),
        )

    def ready(self, definition: RuntimeDefinition) -> bool:
        """Recognize only matching, completed installations."""
        if not self.supports(definition):
            return False
        location = self.location(definition)
        try:
            record = json.loads((location / "ready.json").read_text())
            return (
                record["identity"] == definition.identity
                and (location / "venv/bin/python").is_file()
            )
        except (OSError, ValueError, KeyError, TypeError):
            return False

    def install(
        self,
        definition: RuntimeDefinition,
        *,
        accept_eula: bool = False,
        force: bool = False,
    ) -> Path:
        """Provision a verified environment once and publish readiness last."""
        if (
            definition.data.get("architecture", platform.machine())
            != platform.machine()
        ):
            raise ConfigurationError(
                f"Runtime {definition.name} requires architecture "
                f"{definition.data['architecture']}"
            )
        with self._lock(definition):
            destination = self.location(definition)
            if self.ready(definition) and not force:
                return destination
            if definition.data.get("license") and not accept_eula:
                raise ConfigurationError(
                    f"EULA acceptance required for runtime "
                    f"{definition.name}: {definition.data['license']}"
                )
            definition.verify_sources()
            log_boundary_action(
                logger, f"Installing runtime {definition.name} into {destination}"
            )
            with self._replacement(destination):
                destination.mkdir(parents=True)
                env = _environment()
                env["UV_CACHE_DIR"] = str(self.root / ".cache")
                log = destination / "install.log"
                try:
                    self._create_environment(definition, destination, env)
                    self._install_package(definition, destination, env)
                    definition.verify_sources()
                    (destination / "manifest.json").write_text(
                        json.dumps(definition.data, indent=2)
                    )
                    self._validate_installation(definition, destination)
                except subprocess.TimeoutExpired as exc:
                    raise ConfigurationError(
                        f"Runtime installation timed out: {_tail(log)}"
                    ) from exc
                return destination

    def execute(
        self,
        definition: RuntimeDefinition,
        operation: str,
        payload: dict[str, Any],
        output_dir: Path,
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Execute a ready runtime without a deadline unless a timeout is supplied."""
        log_boundary_action(logger, f"Executing runtime {definition.name}: {operation}")
        with self._lock(definition, shared=True):
            if not self.ready(definition):
                raise ConfigurationError(f"Runtime is not installed: {definition.name}")
            return self._execute(
                definition, operation, payload, output_dir, timeout=timeout
            )

    def remove(self, definition: RuntimeDefinition) -> None:
        """Wait for active uses before removing an exact installation."""
        with self._lock(definition):
            location = self.location(definition)
            if not location.exists():
                message = f"Isolated runtime is not installed: {definition.name}"
                if definition.data.get("in_process"):
                    message += (
                        "\nIf you installed this backend with --in-process, "
                        "you are responsible for managing its packages in that "
                        "virtual environment."
                    )
                raise ConfigurationError(message)
            record = location / "ready.json"
            if record.exists():
                try:
                    identity = json.loads(record.read_text())["identity"]
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    raise ConfigurationError(
                        f"Cannot identify runtime at {location}"
                    ) from exc
                if identity != definition.identity:
                    raise ConfigurationError(
                        f"A different runtime is installed at {location}; "
                        "refresh the catalog before removing it"
                    )
            log_boundary_action(
                logger, f"Removing runtime {definition.name} from {location}"
            )
            shutil.rmtree(location)

    @contextmanager
    def _lock(
        self, definition: RuntimeDefinition, *, shared: bool = False
    ) -> Iterator[None]:
        if sys.platform != "linux":
            raise ConfigurationError(
                "Managed backend runtimes currently support Linux only"
            )
        # Keep discovery importable on hosts without Unix file locking.
        import fcntl

        locks = self.root / ".locks"
        locks.mkdir(parents=True, exist_ok=True)
        # Different contents under the same qualified name share a destination.
        lock_id = hashlib.sha256(
            f"{definition.name}:{platform.machine()}".encode()
        ).hexdigest()
        with (locks / f"{lock_id}.lock").open("a") as stream:
            mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
            fcntl.flock(stream, mode)
            try:
                yield
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)

    @contextmanager
    def _replacement(self, destination: Path) -> Iterator[None]:
        """Keep the failure log and restore any prior runtime after cleaning up."""
        backup = destination.with_name(f".{destination.name}-{uuid4().hex}.backup")
        previous = destination.exists()
        if previous:
            destination.rename(backup)
        try:
            yield
        except BaseException as exc:
            self._retain_installation_log(destination, exc)
            if destination.exists():
                shutil.rmtree(destination)
            if previous:
                backup.rename(destination)
            raise
        else:
            if previous:
                shutil.rmtree(backup)

    @staticmethod
    def _retain_installation_log(destination: Path, error: BaseException) -> None:
        """Retain failure diagnostics without letting IO errors block recovery."""
        try:
            log = destination / "install.log"
            if log.is_file():
                with log.open("a", encoding="utf-8") as stream:
                    for validation_log in (destination / ".validation").glob(
                        "*/worker.log"
                    ):
                        stream.write(
                            validation_log.read_text(encoding="utf-8", errors="replace")
                        )
                    stream.write(f"\nInstallation failed: {error}\n")
                failed_log = destination.with_name(f"{destination.name}.failed.log")
                log.replace(failed_log)
                logger.error(
                    "Runtime installation diagnostics retained at %s", failed_log
                )
        except OSError:
            logger.warning("Could not retain runtime installation log", exc_info=True)

    @staticmethod
    def _create_environment(
        definition: RuntimeDefinition, destination: Path, env: dict[str, str]
    ) -> None:
        """Obtain the requested Python and create the runtime's virtual environment."""
        log = destination / "install.log"
        logger.info("Creating runtime Python environment for %s", definition.name)
        code = _run(
            [
                find_uv_bin(),
                "--no-config",
                "venv",
                "--python",
                definition.data["python"],
                str(destination / "venv"),
            ],
            log,
            600,
            env=env,
            progress=f"Installing {runtime_label(definition)}",
        )
        if code:
            raise ConfigurationError(
                f"Runtime environment creation failed: {_tail(log)}"
            )

    @staticmethod
    def _install_package(
        definition: RuntimeDefinition, destination: Path, env: dict[str, str]
    ) -> None:
        """Install the pinned worker and its dependencies using supplied wheels."""
        log = destination / "install.log"
        logger.info(
            "Installing runtime package for %s (downloads can take several minutes)",
            definition.name,
        )
        command = [
            find_uv_bin(),
            "--no-config",
            "pip",
            "install",
            "--python",
            str(destination / "venv/bin/python"),
            "--default-index",
            "https://pypi.org/simple",
        ]
        for index in definition.data.get("indexes", []):
            command.extend(["--index", index])
        command.append(definition.data["package"])
        command.extend(
            str(contained(definition.path.parent, wheel["source"]))
            for wheel in definition.data.get("wheels", [])
        )
        code = _run(
            command,
            log,
            3600,
            env=env,
            progress=f"Installing {runtime_label(definition)}",
        )
        if code:
            raise ConfigurationError(
                f"Runtime dependency installation failed: {_tail(log)}"
            )

    def _validate_installation(
        self, definition: RuntimeDefinition, destination: Path
    ) -> None:
        """Check every operation before marking the installation ready for use."""
        logger.info("Checking runtime %s", definition.name)
        handshake = {}
        for operation in definition.data["operations"]:
            handshake = self._execute(
                definition,
                operation,
                {},
                destination / ".validation",
                timeout=3600,
                handshake=True,
            )
        temporary = destination / "ready.tmp"
        temporary.write_text(
            json.dumps(
                {
                    "identity": definition.identity,
                    "id": definition.name,
                    "interpreter": handshake["payload"],
                }
            )
        )
        temporary.replace(destination / "ready.json")
        logger.info("Runtime %s is ready", definition.name)

    def execute_in_process(
        self,
        definition: RuntimeDefinition,
        operation: str,
        payload: dict[str, Any],
        output_dir: Path,
        *,
        handshake: bool = False,
        live_input: LiveInput | None = None,
    ) -> dict[str, Any]:
        """Call the adapter in this interpreter, preserving response validation."""
        from mlia.runtime import in_process

        # Installation already holds the exclusive lock and announced the handshake.
        with nullcontext() if handshake else in_process.execution(definition):
            if not handshake:
                log_boundary_action(
                    logger,
                    "Executing in-process runtime %s: %s",
                    definition.name,
                    operation,
                )
            return self._execute(
                definition,
                operation,
                payload,
                output_dir,
                handshake=handshake,
                direct=True,
                live_input=live_input,
            )

    def _execute(
        self,
        definition: RuntimeDefinition,
        operation: str,
        payload: dict[str, Any],
        output_dir: Path,
        *,
        timeout: float | None = None,
        handshake: bool = False,
        direct: bool = False,
        live_input: LiveInput | None = None,
    ) -> dict[str, Any]:
        if operation not in definition.data["operations"]:
            raise ConfigurationError(
                f"Runtime {definition.name} does not provide {operation}"
            )
        spec = definition.data["operations"][operation]
        job_id = uuid4().hex
        job = output_dir.resolve() / job_id
        job.mkdir(parents=True)
        runtime_dir = Path(sys.prefix) if direct else self.location(definition)
        request = {
            "protocol": 1,
            "job_id": job_id,
            "runtime_id": definition.identity,
            "operation": operation,
            "result_schema": spec["result_schema"],
            "entrypoint": spec["entrypoint"],
            "runtime_dir": str(runtime_dir),
            "output_dir": str(job),
            "payload": payload,
            "handshake": handshake,
        }
        request_path, result_path, log = (
            job / "request.json",
            job / "result.json",
            job / "worker.log",
        )
        request_path.write_text(json.dumps(request, allow_nan=False))
        if direct:
            from mlia.runtime.worker import invoke_adapter

            local = json.loads(request_path.read_text())
            if live_input is not None:
                local["live_input"] = live_input.value
                local["example_inputs"] = live_input.example_inputs
            with (
                log.open("w", encoding="utf-8", buffering=1) as stream,
                redirect_worker_output(stream),
            ):
                result = invoke_adapter(local)
            try:
                result_path.write_text(json.dumps(result, allow_nan=False))
            except (ValueError, TypeError) as exc:
                raise ConfigurationError(f"Invalid runtime result: {exc}") from exc
            return self._read_result(definition, request, job, 0)
        env = _environment()
        env["PATH"] = str(runtime_dir / "venv/bin") + os.pathsep + env.get("PATH", "")
        env["MLIA_RUNTIME_WORKER"] = "1"
        try:
            code = _run(
                [
                    str(runtime_dir / "venv/bin/python"),
                    "-I",
                    str(Path(__file__).with_name("worker.py")),
                    str(request_path),
                    str(result_path),
                ],
                log,
                timeout,
                env=env,
                cwd=job,
                progress=(
                    f"Validating {runtime_label(definition)}"
                    if handshake
                    else f"Running {operation_label(definition, operation)}"
                ),
            )
        except subprocess.TimeoutExpired as exc:
            raise ConfigurationError(
                f"Runtime {definition.name} timed out; see {log}"
            ) from exc
        return self._read_result(definition, request, job, code)

    @staticmethod
    def _read_result(
        definition: RuntimeDefinition, request: dict[str, Any], job: Path, code: int
    ) -> dict[str, Any]:
        """Validate the response envelope and locate its declared output files."""
        result_path = job / "result.json"
        log = job / "worker.log"
        operation = request["operation"]
        try:
            result = json.loads(result_path.read_text())
            for key in (
                "protocol",
                "job_id",
                "runtime_id",
                "operation",
                "result_schema",
            ):
                if result[key] != request[key]:
                    raise ValueError(f"Mismatched runtime result {key}")
            if code or result.get("status") != "success":
                error = result.get("error", {})
                if not isinstance(error, dict):
                    raise ValueError("Invalid runtime error payload")
                message = error.get("message", _tail(log))
                raise ConfigurationError(
                    f"Runtime {definition.name} operation "
                    f"{operation} failed: {message}. Log: {log}"
                )
            if not isinstance(result["payload"], dict) or not isinstance(
                result["artifacts"], list
            ):
                raise ValueError("Invalid runtime result payload/artifacts")
            for artifact in result["artifacts"]:
                path = Path(artifact["path"])
                path = (job / path).resolve()
                if path in {
                    job / "request.json",
                    result_path,
                    result_path.with_suffix(".tmp"),
                    log,
                }:
                    raise ConfigurationError(
                        f"Worker artifact uses a reserved protocol file: {path}"
                    )
                if not path.is_relative_to(job) or not path.is_file():
                    raise ConfigurationError(
                        f"Worker artifact is missing or outside its job: {path}"
                    )
                artifact["path"] = str(path)
                artifact["sha256"] = digest(path)
            return cast(dict[str, Any], result)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            raise ConfigurationError(
                f"Invalid runtime result from {definition.name}: {exc}. Log: {log}"
            ) from exc
