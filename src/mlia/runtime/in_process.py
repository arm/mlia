# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Explicit installation in the calling virtual environment."""

from __future__ import annotations

import csv
import importlib
import json
import logging
import os
import platform
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from importlib.metadata import distribution, distributions
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version
from uv import find_uv_bin

from mlia.core.errors import ConfigurationError
from mlia.runtime import catalog
from mlia.runtime.catalog import RuntimeDefinition, contained
from mlia.runtime.manager import RuntimeManager, _environment
from mlia.utils.logging import OUTPUT_CAPTURE_LOCK, log_boundary_action

logger = logging.getLogger(__name__)
_lock_state = threading.local()


def check_support(definition: RuntimeDefinition) -> None:
    """Reject unsupported providers and interpreter mismatches before resolution."""
    if not definition.data.get("in_process"):
        raise ConfigurationError(
            f"{definition.name} does not support in-process installation"
        )
    if sys.prefix == sys.base_prefix:
        raise ConfigurationError(
            "In-process installation requires a virtual environment"
        )
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    if not RuntimeManager.supports(definition) or definition.data["python"] not in (
        version,
        platform.python_version(),
        sys.executable,
    ):
        raise ConfigurationError(
            f"{definition.name} requires a compatible host and "
            f"Python {definition.data['python']}"
        )


def location(definition: RuntimeDefinition) -> Path:
    """Use a store private to this environment, independent of MLIA_RUNTIME_HOME."""
    return RuntimeManager(Path(sys.prefix) / "share/mlia/in-process").location(
        definition
    )


@contextmanager
def _environment_lock(*, shared: bool) -> Iterator[None]:
    """Coordinate all providers sharing packages in this virtual environment."""
    import fcntl

    path = Path(sys.prefix) / ".mlia-install.lock"
    # An approval callback can query installation status while holding LOCK_EX.
    # A second open of the same file would lock against our own descriptor.
    if getattr(_lock_state, "owner", None) == (os.getpid(), path):
        if not shared:
            raise ConfigurationError("Cannot install during another runtime operation.")
        yield
        return
    try:
        lock = path.open("r" if shared else "a")
    except OSError as exc:
        raise ConfigurationError(f"Cannot lock the virtual environment: {exc}") from exc
    with lock:
        fcntl.flock(lock, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        _lock_state.owner = (os.getpid(), path)
        try:
            yield
        finally:
            del _lock_state.owner


def _read_receipt(receipt: Path) -> dict[str, Any]:
    """Validate the inventory before using it for readiness or replacement."""
    try:
        if receipt.resolve() != receipt:
            raise ValueError("unsafe receipt path")
        record: dict[str, Any] = json.loads(receipt.read_text())
        packages = record["interpreter"]["packages"]
        if (
            not isinstance(packages, dict)
            or not packages
            or not all(isinstance(v, str) and v for v in packages.values())
        ):
            raise ValueError("invalid package inventory")
        if not isinstance(record.get("package"), str) or not record["package"]:
            raise ValueError("missing runtime package")
        return record
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise ConfigurationError(
            f"In-process installation is stale at {receipt}: {exc}"
        ) from exc


def _inventory(definition: RuntimeDefinition) -> dict[str, Any]:
    """Check a receipt while holding the environment lock."""
    receipt = location(definition) / "ready.json"
    if not receipt.exists():
        return {}
    check_support(definition)
    record = _read_receipt(receipt)
    try:
        if (
            record.get("identity") != definition.identity
            or record["package"] != definition.data["package"]
        ):
            raise ValueError("runtime identity changed")
        installed = _installed()
        for name, version in record["interpreter"]["packages"].items():
            if installed.get(name) != version:
                raise ValueError(
                    f"{name} requires {version}, found {installed.get(name)}"
                )
        return dict(record["interpreter"])
    except ValueError as exc:
        raise ConfigurationError(
            f"In-process installation of {definition.name} is stale: {exc}. "
            "Restore its dependencies or use a fresh environment."
        ) from exc


def inventory(definition: RuntimeDefinition) -> dict[str, Any]:
    """Read local state without creating files during discovery."""
    if not definition.data.get("in_process") or not RuntimeManager.supports(definition):
        return {}
    if (
        not (Path(sys.prefix) / ".mlia-install.lock").exists()
        and not (location(definition) / "ready.json").exists()
    ):
        return {}
    with _environment_lock(shared=True):
        return _inventory(definition)


@contextmanager
def execution(definition: RuntimeDefinition) -> Iterator[None]:
    """Keep the selected packages stable through adapter and result validation."""
    check_support(definition)
    with OUTPUT_CAPTURE_LOCK, _environment_lock(shared=True):
        if not _inventory(definition):
            raise ConfigurationError(
                f"Missing in-process installation: {definition.name}"
            )
        yield


def ready(definition: RuntimeDefinition) -> bool:
    """Prefer a validated receipt for this exact runtime in this environment."""
    return bool(inventory(definition))


def _installed() -> dict[str, str]:
    versions: dict[str, str] = {}
    for dist in distributions():
        versions.setdefault(canonicalize_name(dist.metadata["Name"]), dist.version)
    return versions


def _constraints(installed: dict[str, str]) -> list[str]:
    """Constrain runtime dependencies by active requirements of installed packages."""
    constraints: list[str] = []
    available = {
        canonicalize_name(d.metadata["Name"]): d
        for d in distributions()
        if installed.get(canonicalize_name(d.metadata["Name"])) == d.version
    }
    fixed = set(installed) - available.keys()
    pending = [(name, "") for name in available]
    seen: set[tuple[str, str]] = set()
    while pending:
        name, extra = pending.pop()
        if (name, extra) in seen or name not in available:
            continue
        seen.add((name, extra))
        dist = available[name]
        if (
            name in {"mlia", "pip", "uv"}
            or name.startswith("mlia-")
            or dist.read_text("direct_url.json")
        ):
            fixed.add(name)
        for text in dist.requires or ():
            req = Requirement(text)
            if req.marker and not req.marker.evaluate({"extra": extra}):
                continue
            child = canonicalize_name(req.name)
            pending.extend((child, feature) for feature in req.extras)
            if req.url:
                fixed.add(child)
            elif req.specifier:
                constraints.append(f"{child}{req.specifier}")
    constraints.extend(
        f"{name}=={installed[name]}" for name in sorted(fixed) if name in installed
    )
    return constraints


def _resolve(
    definitions: list[RuntimeDefinition], stage: Path, installed: dict[str, str]
) -> Path:
    """Resolve the entire request together without writing to the live environment."""
    # Supply uv with the same installed candidates, including packages unavailable
    # from a runtime's own index. Never copy a RECORD that points into the host.
    site = (
        stage
        / f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
    )
    for dist in distributions():
        name = canonicalize_name(dist.metadata["Name"], validate=True)
        metadata = dist.read_text("METADATA")
        if metadata is None or installed.get(name) != dist.version:
            continue
        directory = site / f"{name.replace('-', '_')}-{Version(dist.version)}.dist-info"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "METADATA").write_text(metadata)
        (directory / "RECORD").write_text(
            f"{directory.name}/METADATA,,\n{directory.name}/RECORD,,\n"
        )
    constraints = stage / "constraints.txt"
    constraints.write_text("\n".join(_constraints(installed)) + "\n")
    command = [
        find_uv_bin(),
        "--no-config",
        "pip",
        "install",
        "--python",
        sys.executable,
        "--prefix",
        str(stage),
        "--constraints",
        str(constraints),
        "--link-mode",
        "copy",
        "--default-index",
        "https://pypi.org/simple",
    ]
    wheels = []
    for definition in definitions:
        definition.verify_sources()
        for index in definition.data.get("indexes", []):
            command.extend(["--index", index])
        command.append(definition.data["package"])
        for wheel in definition.data.get("wheels", []):
            path = contained(definition.path.parent, wheel["source"])
            wheels.append(f"{path.as_uri()} --hash=sha256:{wheel['sha256']}")
    if wheels:
        # Have uv verify the bytes it reads even if a wheel changes after our check.
        requirements = stage / "wheels.txt"
        requirements.write_text("\n".join(wheels) + "\n", encoding="utf-8")
        command.extend(["--verify-hashes", "--requirement", str(requirements)])
    env = _environment()
    for key in ("UV_CACHE_DIR", "UV_OFFLINE"):
        if key in os.environ:
            env[key] = os.environ[key]
    result = subprocess.run(
        command, env=env, capture_output=True, text=True, check=False
    )
    if result.returncode:
        raise ConfigurationError(
            f"Cannot resolve compatible in-process dependencies: {result.stderr}"
        )

    return site


def _dependencies(site: Path, package: str) -> dict[str, str]:
    """Record only the selected package's dependency tree, including extras."""
    available = {
        canonicalize_name(d.metadata["Name"]): d
        for d in distributions(path=[str(site)])
    }
    versions: dict[str, str] = {}
    pending = [Requirement(package)]
    seen: set[tuple[str, str]] = set()
    while pending:
        req = pending.pop()
        name = canonicalize_name(req.name)
        if name not in available:
            raise ConfigurationError(f"Missing staged dependency {req}")
        dist = available[name]
        if req.specifier and not req.specifier.contains(dist.version, prereleases=True):
            raise ConfigurationError(f"{req} conflicts with {dist.version}")
        versions[name] = dist.version
        for extra in {"", *req.extras}:
            if (name, extra) in seen:
                continue
            seen.add((name, extra))
            for text in dist.requires or []:
                child = Requirement(text)
                if child.marker is None or child.marker.evaluate({"extra": extra}):
                    pending.append(child)
    return versions


def _replaced_files(changes: dict[str, tuple[str, str]]) -> set[Path]:
    """Only move exclusively owned files recorded inside this environment."""
    if not changes:
        return set()
    prefix = Path(sys.prefix).resolve()
    replaced: set[Path] = set()
    retained: set[Path] = set()
    for dist in distributions():
        name = canonicalize_name(dist.metadata["Name"])
        replacing = name in changes
        if replacing and (
            not dist.files
            or not dist.read_text("RECORD")
            or dist.read_text("direct_url.json")
            or dist.version != changes[name][0]
        ):
            raise ConfigurationError(f"Cannot safely replace {name}")
        for entry in dist.files or ():
            path = Path(dist.locate_file(entry))
            if replacing:
                if path.is_symlink() or not path.resolve().is_relative_to(prefix):
                    raise ConfigurationError(f"Unsafe replacement path: {path}")
                if path.is_file():
                    replaced.add(path.resolve())
            else:
                retained.add(path.resolve())
    shared = replaced & retained
    if shared:
        raise ConfigurationError(f"Cannot replace shared file {next(iter(shared))}")
    return replaced


def _loaded_modules(files: set[Path]) -> Iterator[str]:
    """Find imports owned by the files in this installation transaction."""
    for name, module in sys.modules.copy().items():
        source = getattr(module, "__dict__", {}).get("__file__")
        if isinstance(source, (str, Path)) and Path(source).resolve() in files:
            yield name


def _rollback_imports(created: list[Path], previous: dict[str, Any]) -> None:
    """Remove imports from rolled-back files without clearing unrelated imports."""
    for name in _loaded_modules(set(created)):
        module = sys.modules.get(name)
        if name in previous:
            sys.modules[name] = previous[name]
        else:
            sys.modules.pop(name, None)
        parent, _, child = name.rpartition(".")
        namespace = getattr(sys.modules.get(parent), "__dict__", {})
        if child in namespace and namespace[child] is module:
            if name in previous:
                namespace[child] = previous[name]
            else:
                del namespace[child]


def _plan(
    site: Path, installed: dict[str, str], replaced: set[Path]
) -> dict[Path, Path]:
    """Check ownership and conflicts for every staged distribution before publishing."""
    prefix = Path(sys.prefix).resolve()
    files: dict[Path, Path] = {}
    core = distribution("mlia")
    shared = {
        Path(core.locate_file(f)).resolve()
        for f in core.files or ()
        if str(f).startswith("mlia/")
    }
    stage = site.parents[2]
    for dist in distributions(path=[str(site)]):
        name = canonicalize_name(dist.metadata["Name"])
        if installed.get(name) == dist.version:
            continue
        # Worker wheels bundle some of the frontend's shared Python modules.
        # The installed Core owns its helpers. Other shared files must match.
        # Never claim another distribution's paths in the new RECORD.
        record = next(
            Path(dist.locate_file(f))
            for f in dist.files or ()
            if f.name == "RECORD" and f.parent.name.endswith(".dist-info")
        )
        with record.open(newline="") as stream:
            rows = list(csv.reader(stream))
        owned = []
        for row in rows:
            source = site / row[0]
            src = source.resolve()
            if source.is_symlink() or not src.is_relative_to(stage):
                raise ConfigurationError(f"Unsafe staged path: {source}")
            dest = prefix / src.relative_to(stage)
            if dest.resolve() != dest:
                raise ConfigurationError(f"Unsafe installation path: {dest}")
            if dest.exists() and dest not in replaced:
                if name.startswith("mlia-runtime-") and (
                    dest in shared
                    or (dest.is_file() and dest.read_bytes() == src.read_bytes())
                ):
                    continue
                raise ConfigurationError(f"Refusing to overwrite existing file {dest}")
            if dest in files:
                raise ConfigurationError(f"Conflicting staged file {dest}")
            files[dest] = src
            owned.append(row)
        if len(owned) == len(rows):
            continue
        with record.open("w", newline="") as stream:
            csv.writer(stream).writerows(owned)
    return files


ConfirmChanges = Callable[[dict[str, tuple[str, str]]], bool]


def install(
    definitions: list[RuntimeDefinition], confirm: ConfirmChanges | None = None
) -> None:
    """Install verified packages after approval of any version changes."""
    # Take locks in the same order as API capture and adapter execution.
    with OUTPUT_CAPTURE_LOCK, _environment_lock(shared=False):
        missing = [d for d in definitions if not _inventory(d)]
        if not missing:
            return
        log_boundary_action(
            logger,
            "Installing in-process runtimes %s into %s",
            ", ".join(d.name for d in missing),
            sys.prefix,
        )
        try:
            with TemporaryDirectory(
                dir=sys.prefix, prefix=".mlia-install-"
            ) as directory:
                _publish(missing, confirm, Path(directory).resolve())
        except (OSError, ValueError, KeyError, StopIteration) as exc:
            raise ConfigurationError(
                f"Could not install in-process runtime: {exc}"
            ) from exc


def _remove_empty_metadata(paths: set[Path] | list[Path]) -> None:
    """Avoid leaving a discoverable distribution without its metadata."""
    for path in paths:
        if (
            path.name == "METADATA"
            and path.parent.name.endswith(".dist-info")
            and path.parent.exists()
        ):
            for root, _, _ in os.walk(path.parent, topdown=False):
                if not any(Path(root).iterdir()):
                    Path(root).rmdir()
            if path.parent.exists():
                raise ConfigurationError(f"Unowned metadata in {path.parent}")


def _affected_runtimes(
    changes: dict[str, tuple[str, str]], installed: dict[str, str]
) -> list[RuntimeDefinition]:
    """Find the exact providers that must pass validation again after replacement."""
    if not changes:
        return []
    affected = []
    definitions = catalog.load_catalog()
    root = Path(sys.prefix).resolve() / "share/mlia/in-process"
    for receipt in root.rglob("ready.json"):
        record = _read_receipt(receipt)
        packages = record["interpreter"]["packages"]
        if not changes.keys() & packages.keys():
            continue
        runtime_id = record.get("id")
        definition = (
            definitions.get(runtime_id) if isinstance(runtime_id, str) else None
        )
        if (
            definition is None
            or location(definition) / "ready.json" != receipt
            or definition.identity != record.get("identity")
            or definition.data["package"] != record["package"]
            or any(installed.get(k) != v for k, v in packages.items())
        ):
            raise ConfigurationError(f"Stale runtime record: {receipt}")
        check_support(definition)
        affected.append(definition)
    return affected


def _approve(
    changes: dict[str, tuple[str, str]], confirm: ConfirmChanges | None
) -> None:
    if confirm is None:
        summary = ", ".join(f"{k}: {a} -> {b}" for k, (a, b) in changes.items())
        raise ConfigurationError(
            f"Package changes require approval ({summary}). "
            "Run interactively or supply confirm_package_changes."
        )
    if confirm(dict(sorted(changes.items()))) is not True:
        raise ConfigurationError("Package changes declined.")


@contextmanager
def _transaction(stage: Path, replaced: set[Path]) -> Iterator[list[Path]]:
    """Keep the old files until validation and publication both succeed."""
    created: list[Path] = []
    previous = sys.modules.copy()
    backups: dict[Path, Path] = {}
    prefix = Path(sys.prefix).resolve()
    try:
        for path in replaced:
            backup = stage / "backup" / path.relative_to(prefix)
            backup.parent.mkdir(parents=True, exist_ok=True)
            path.rename(backup)
            backups[path] = backup
        _remove_empty_metadata(replaced)
        yield created
    except BaseException:
        for path in reversed(created):
            path.unlink(missing_ok=True)
        for path, backup in backups.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            backup.rename(path)
        _rollback_imports(created, previous)
        _remove_empty_metadata(created)
        importlib.invalidate_caches()
        raise


def _publish(
    definitions: list[RuntimeDefinition], confirm: ConfirmChanges | None, stage: Path
) -> None:
    """Review the staged plan, then publish packages and validated inventories."""
    installed = _installed()
    site = _resolve(definitions, stage, installed)
    changes: dict[str, tuple[str, str]] = {
        name: (installed[name], dist.version)
        for dist in distributions(path=[str(site)])
        if (name := canonicalize_name(dist.metadata["Name"])) in installed
        and installed[name] != dist.version
    }
    replaced = _replaced_files(changes)
    files = _plan(site, installed, replaced)
    affected = _affected_runtimes(changes, installed)
    replaced.update(location(d) / "ready.json" for d in affected)
    definitions = [*definitions, *affected]
    records = {}
    for definition in definitions:
        package = definition.data["package"]
        records[location(definition) / "ready.json"] = json.dumps(
            {
                "identity": definition.identity,
                "id": definition.name,
                "package": package,
                "interpreter": {
                    "packages": _dependencies(site, package),
                    "python": sys.version,
                    "executable": sys.executable,
                },
            }
        )

    if changes:
        _approve(changes, confirm)
    if _installed() != installed:
        raise ConfigurationError("Environment changed during installation.")

    if changes:
        # The approval callback itself may have imported a dependency.
        if loaded := next(_loaded_modules(replaced), None):
            raise ConfigurationError(
                f"Cannot replace a package with an already imported module: {loaded}. "
                "Retry installation in a fresh process before importing it."
            )
    with _transaction(stage, replaced) as created:
        for dest, source in files.items():
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.link(source, dest)
            created.append(dest)
        importlib.invalidate_caches()
        manager = RuntimeManager()
        for definition in definitions:
            for operation in definition.data["operations"]:
                manager.execute_in_process(
                    definition, operation, {}, stage / "validation", handshake=True
                )
        for receipt, contents in records.items():
            receipt.parent.mkdir(parents=True, exist_ok=True)
            temporary = stage / "receipt"
            temporary.write_text(contents)
            os.link(temporary, receipt)
            created.append(receipt)
            temporary.unlink()
