# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Read-only runtime version discovery."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from zipfile import ZipFile

import pytest

from mlia.api import list_runtimes
from mlia.core.errors import ConfigurationError
from mlia.runtime.catalog import RuntimeDefinition, _validate_components
from mlia.runtime.manager import (
    RuntimeManager,
    runtime_dependencies,
    runtime_package_version,
)


def _wheel_source(path: Path) -> dict[str, str]:
    """Describe a test wheel with the hash expected by runtime manifests."""
    return {
        "source": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def _definition(tmp_path: Path, data: dict[str, Any]) -> RuntimeDefinition:
    """Build a typed runtime fixture without provisioning it."""
    return RuntimeDefinition(tmp_path / "definition.runtime.json", data, "test")


def _wheel_definition(
    tmp_path: Path, *requirements: str, python: str = "3.12"
) -> RuntimeDefinition:
    """Create a bundled worker wheel with the requested metadata markers."""
    wheel = tmp_path / "mlia_runtime_tool-1.0-py3-none-any.whl"
    with ZipFile(wheel, "w") as archive:
        archive.writestr(
            "mlia_runtime_tool-1.0.dist-info/METADATA",
            "Metadata-Version: 2.3\nName: mlia-runtime-tool\nVersion: 1.0\n"
            + "".join(f"Requires-Dist: {value}\n" for value in requirements),
        )
    return _definition(
        tmp_path,
        {
            "package": "mlia-runtime-tool==1.0",
            "python": python,
            "wheels": [_wheel_source(wheel)],
        },
    )


def _runtime_inventory(
    tmp_path: Path, packages: dict[str, str], python: str = "3.12.3"
) -> None:
    """Record the interpreter inventory captured during runtime installation."""
    (tmp_path / "ready.json").write_text(
        json.dumps({"interpreter": {"python": python, "packages": packages}})
    )


def test_uninstalled_runtime_uses_declared_version(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An absent runtime reports its pin without inspecting or installing it."""
    definition = _definition(tmp_path, {"package": "mlia-runtime-tool==1.0"})

    def unexpected_location(self: RuntimeManager, item: object) -> Path:
        raise AssertionError("Uninstalled runtime must not be inspected")

    monkeypatch.setattr(RuntimeManager, "location", unexpected_location)

    assert runtime_package_version(RuntimeManager(), definition, False) == "1.0"


def test_installed_runtime_uses_package_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A ready runtime's package version comes from its isolated metadata."""
    _runtime_inventory(tmp_path, {"mlia-runtime-tool": "1.0"})
    definition = _definition(tmp_path, {"package": "mlia-runtime-tool==1.0"})
    monkeypatch.setattr(RuntimeManager, "location", lambda self, item: tmp_path)

    def unexpected_run(*args: object, **kwargs: object) -> None:
        raise AssertionError("Listing must not execute a runtime")

    monkeypatch.setattr("mlia.runtime.manager.subprocess.run", unexpected_run)

    assert runtime_package_version(RuntimeManager(), definition, True) == "1.0"


def test_direct_dependencies_come_from_bundled_wheel(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Discover a pin without importing the tool or installing a runtime."""
    wheel = tmp_path / "mlia_runtime_tool-1.0-py3-none-any.whl"
    with ZipFile(wheel, "w") as archive:
        archive.writestr(
            "mlia_runtime_tool-1.0.dist-info/METADATA",
            "Metadata-Version: 2.3\nName: mlia-runtime-tool\nVersion: 1.0\n"
            "Requires-Dist: example-compiler==1.2.3\n"
            'Requires-Dist: example-package==2.0 ; platform_machine == "other"\n',
        )
    definition = _definition(
        tmp_path,
        {
            "package": "mlia-runtime-tool==1.0",
            "architecture": "x86_64",
            "wheels": [_wheel_source(wheel)],
        },
    )

    assert runtime_dependencies(RuntimeManager(), definition, False) == [
        {
            "name": "example-compiler",
            "requirement": "example-compiler==1.2.3",
            "version": "1.2.3",
            "source": "wheel",
        }
    ]

    _runtime_inventory(tmp_path, {"example_compiler": "1.2.3"})
    monkeypatch.setattr(RuntimeManager, "location", lambda self, item: tmp_path)

    assert runtime_dependencies(RuntimeManager(), definition, True)[0] == {
        "name": "example-compiler",
        "requirement": "example-compiler==1.2.3",
        "available": True,
        "version": "1.2.3",
        "source": "wheel",
    }


def test_dependency_preserves_original_requirement(tmp_path: Path) -> None:
    """Expose range constraints even when no single version can be shown."""
    definition = _wheel_definition(tmp_path, "Foo>=2,<3")

    assert runtime_dependencies(RuntimeManager(), definition, False) == [
        {"name": "Foo", "requirement": "Foo>=2,<3", "source": "wheel"}
    ]


def test_invalid_bundled_wheel_raises_configuration_error(tmp_path: Path) -> None:
    """A damaged wheel yields a user-facing configuration error."""
    definition = _wheel_definition(tmp_path, "example-compiler==1.0")
    wheel = tmp_path / definition.data["wheels"][0]["source"]
    wheel.write_bytes(b"not a wheel")
    definition.data["wheels"][0]["sha256"] = _wheel_source(wheel)["sha256"]

    with pytest.raises(ConfigurationError, match="Invalid bundled runtime wheel"):
        runtime_dependencies(RuntimeManager(), definition, False)


def test_missing_bundled_worker_wheel_raises_configuration_error(
    tmp_path: Path,
) -> None:
    """A declared worker wheel cannot disappear from runtime discovery."""
    definition = _wheel_definition(tmp_path, "example-compiler==1.0")
    (tmp_path / definition.data["wheels"][0]["source"]).unlink()

    with pytest.raises(ConfigurationError, match="Wheel file is missing"):
        runtime_dependencies(RuntimeManager(), definition, False)


def test_modified_bundled_worker_wheel_raises_configuration_error(
    tmp_path: Path,
) -> None:
    """Discover only dependencies from the wheel declared in the manifest."""
    definition = _wheel_definition(tmp_path, "example-compiler==1.0")
    (tmp_path / definition.data["wheels"][0]["source"]).write_bytes(b"modified")

    with pytest.raises(ConfigurationError, match="SHA-256 mismatch"):
        runtime_dependencies(RuntimeManager(), definition, False)


def test_invalid_wheel_requirement_raises_configuration_error(tmp_path: Path) -> None:
    """Malformed dependency metadata does not traceback from the CLI path."""
    definition = _wheel_definition(tmp_path, "not a valid requirement ???")

    with pytest.raises(ConfigurationError, match="Invalid bundled runtime wheel"):
        runtime_dependencies(RuntimeManager(), definition, False)


def test_bundled_wheel_without_requirements(tmp_path: Path) -> None:
    """A valid worker wheel may declare no direct dependencies."""
    definition = _wheel_definition(tmp_path)

    assert runtime_dependencies(RuntimeManager(), definition, False) == []


@pytest.mark.parametrize(
    ("selector", "marker"),
    [
        ("/opt/python3.12", 'python_version == "3.12"'),
        ("3.12", 'python_full_version > "3.12.0"'),
        ("3.12", 'implementation_name == "pypy"'),
        ("3.12", 'implementation_version >= "7.3"'),
        ("3.12", 'platform_python_implementation == "PyPy"'),
    ],
)
def test_unknown_python_marker_version_keeps_declared_dependency(
    tmp_path: Path, selector: str, marker: str
) -> None:
    """Unknown interpreter versions must not hide a possibly valid requirement."""
    definition = _wheel_definition(
        tmp_path, f"example-compiler==1.0 ; {marker}", python=selector
    )

    assert [
        entry["name"]
        for entry in runtime_dependencies(RuntimeManager(), definition, False)
    ] == ["example-compiler"]


@pytest.mark.parametrize(
    ("selected_extra", "marker", "included"),
    [
        ("", 'extra == "gpu" and implementation_name == "cpython"', False),
        ("gpu", 'extra == "gpu" and implementation_name == "cpython"', True),
        ("", 'extra == "gpu" or implementation_name == "cpython"', True),
        ("", 'platform_machine == "never" and implementation_name == "cpython"', False),
        (
            "",
            '(extra == "gpu" or platform_machine == "never") '
            'and implementation_name == "cpython"',
            False,
        ),
    ],
)
def test_unknown_interpreter_marker_respects_known_clauses(
    tmp_path: Path, selected_extra: str, marker: str, included: bool
) -> None:
    """Unknown interpreter details must not override a known false clause."""
    definition = _wheel_definition(tmp_path, f"example-compiler==1.0 ; {marker}")
    if selected_extra:
        definition.data["package"] = f"mlia-runtime-tool[{selected_extra}]==1.0"

    dependencies = runtime_dependencies(RuntimeManager(), definition, False)
    assert bool(dependencies) is included


def test_runtime_dependencies_include_selected_worker_extra(tmp_path: Path) -> None:
    """Report dependencies installed through the worker's selected extra."""
    definition = _wheel_definition(
        tmp_path,
        "base-dependency==1.0",
        'gpu-dependency==2.0 ; extra == "gpu"',
        'cpu-dependency==3.0 ; extra == "cpu"',
    )
    definition.data["package"] = "mlia-runtime-tool[gpu]==1.0"

    assert [
        entry["name"]
        for entry in runtime_dependencies(RuntimeManager(), definition, False)
    ] == ["base-dependency", "gpu-dependency"]


def test_installed_interpreter_version_controls_python_markers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Read the exact version from an existing runtime rather than its selector."""
    definition = _wheel_definition(
        tmp_path,
        'included==1.0 ; python_full_version >= "3.12.7"',
        'excluded==1.0 ; python_full_version < "3.12.7"',
        python="/opt/python3.12",
    )
    _runtime_inventory(tmp_path, {}, python="3.12.7 (main, 2026)")
    monkeypatch.setattr(RuntimeManager, "location", lambda self, item: tmp_path)

    assert [
        entry["name"]
        for entry in runtime_dependencies(RuntimeManager(), definition, True)
    ] == ["included"]


def test_component_names_use_package_normalization() -> None:
    """Equivalent package spellings cannot select one dependency twice."""
    with pytest.raises(ValueError, match="Duplicate runtime component"):
        _validate_components([{"name": "foo-bar"}, {"name": "foo_bar"}])


def test_null_runtime_components_are_invalid(tmp_path: Path) -> None:
    """Reject explicit null while allowing a manifest without components."""
    manifest = tmp_path / "runtime.json"
    data = {
        "schema_version": 2,
        "id": "test/worker/public@1",
        "python": "3.12",
        "platform": "linux",
        "package": "test-worker==1",
        "operations": {"run": {"entrypoint": "worker:run", "result_schema": "test/1"}},
    }
    manifest.write_text(json.dumps(data))
    RuntimeDefinition.load(manifest)

    manifest.write_text(json.dumps({**data, "components": None}))
    with pytest.raises(ConfigurationError, match="Runtime components must be a list"):
        RuntimeDefinition.load(manifest)


def test_direct_url_requirement_uses_runtime_architecture(tmp_path: Path) -> None:
    """Inspect the declared wheel version for the selected host variant."""
    wheel = tmp_path / "mlia_runtime_tool-1.0-py3-none-any.whl"
    with ZipFile(wheel, "w") as archive:
        archive.writestr(
            "mlia_runtime_tool-1.0.dist-info/METADATA",
            "Metadata-Version: 2.3\nName: mlia-runtime-tool\nVersion: 1.0\n"
            "Requires-Dist: example-package @ https://example.com/"
            "example_package-2.12.1-cp312-cp312-manylinux_2_28_x86_64.whl ; "
            'platform_machine == "x86_64"\n'
            "Requires-Dist: example-package @ https://example.com/"
            "example_package-2.12.1-cp312-cp312-manylinux_2_28_aarch64.whl ; "
            'platform_machine == "aarch64"\n',
        )
    definition = _definition(
        tmp_path,
        {
            "package": "mlia-runtime-tool==1.0",
            "architecture": "x86_64",
            "python": "3.12",
            "wheels": [_wheel_source(wheel)],
        },
    )

    dependencies = runtime_dependencies(RuntimeManager(), definition, False)
    assert len(dependencies) == 1
    assert dependencies[0]["name"] == "example-package"
    assert dependencies[0]["version"] == "2.12.1"


def test_provider_components_appear_in_runtime_listing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Optional provider declarations fill gaps outside wheel metadata."""
    definition = SimpleNamespace(
        name="example/runtime@1.0",
        identity="hash",
        path=tmp_path / "definition.runtime.json",
        data={
            "package": "mlia-runtime-tool==1.0",
            "label": "Example runtime",
            "operations": {"example/run": {}},
            "wheels": [],
            "components": [
                {
                    "name": "Example SDK",
                    "version": "2.0",
                    "delivery": "Release 2026.11",
                }
            ],
        },
    )
    monkeypatch.setattr("mlia.api.load_catalog", lambda: {definition.name: definition})
    monkeypatch.setattr(RuntimeManager, "ready", lambda self, item: False)

    runtime = list_runtimes()[0]
    assert runtime["label"] == "Example runtime"
    assert runtime["dependencies"] == [
        {
            "name": "Example SDK",
            "version": "2.0",
            "source": "provider",
            "featured": True,
            "delivery": "Release 2026.11",
        }
    ]


def test_provider_selects_a_wheel_dependency_without_duplicating_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Provider selection promotes a wheel version into the key component list."""
    definition = SimpleNamespace(
        name="example/runtime@1.0",
        identity="hash",
        path=tmp_path / "definition.runtime.json",
        data={
            "package": "mlia-runtime-tool==1.0",
            "operations": {"example/run": {}},
            "components": [{"name": "example-compiler"}],
        },
    )
    monkeypatch.setattr("mlia.api.load_catalog", lambda: {definition.name: definition})
    monkeypatch.setattr(RuntimeManager, "ready", lambda self, item: False)
    monkeypatch.setattr(
        "mlia.api.runtime_dependencies",
        lambda manager, item, installed: [
            {
                "name": "example-compiler",
                "version": "2.0",
                "source": "wheel",
            },
            {
                "name": "rich",
                "version": "13.7.1",
                "source": "wheel",
            },
        ],
    )

    dependencies = list_runtimes()[0]["dependencies"]

    assert len(dependencies) == 2
    assert dependencies[0]["name"] == "example-compiler"
    assert dependencies[0]["version"] == "2.0"
    assert dependencies[0]["featured"] is True
    assert dependencies[1]["name"] == "rich"
    assert "featured" not in dependencies[1]


def test_explicit_component_version_is_not_a_matching_package_version(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An explicit native component keeps its version despite a package match."""
    definition = SimpleNamespace(
        name="example/runtime@1.0",
        identity="hash",
        path=tmp_path / "definition.runtime.json",
        data={
            "package": "mlia-runtime-tool==1.0",
            "operations": {"example/run": {}},
            "components": [{"name": "example-compiler", "version": "2026.11"}],
        },
    )
    _runtime_inventory(
        tmp_path, {"mlia-runtime-tool": "1.0", "example-compiler": "2.0"}
    )
    monkeypatch.setattr("mlia.api.load_catalog", lambda: {definition.name: definition})
    monkeypatch.setattr(RuntimeManager, "ready", lambda self, item: True)
    monkeypatch.setattr(RuntimeManager, "location", lambda self, item: tmp_path)
    monkeypatch.setattr(
        "mlia.api.runtime_dependencies",
        lambda manager, item, installed: [
            {
                "name": "example-compiler",
                "version": "2.0",
                "available": True,
                "source": "wheel",
            }
        ],
    )

    dependencies = list_runtimes()[0]["dependencies"]
    assert len(dependencies) == 2
    assert next(dep for dep in dependencies if dep["source"] == "provider") == {
        "name": "example-compiler",
        "version": "2026.11",
        "source": "provider",
        "featured": True,
    }
    wheel = next(dep for dep in dependencies if dep["source"] == "wheel")
    assert wheel["version"] == "2.0"
    assert "featured" not in wheel


def test_conditional_wheel_alternatives_are_not_arbitrarily_featured(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Keep both possible pins when the interpreter cannot select one."""
    definition = SimpleNamespace(
        name="example/runtime@1.0",
        identity="hash",
        path=tmp_path / "definition.runtime.json",
        data={
            "package": "mlia-runtime-tool==1.0",
            "operations": {"example/run": {}},
            "components": [{"name": "example-compiler"}],
        },
    )
    monkeypatch.setattr("mlia.api.load_catalog", lambda: {definition.name: definition})
    monkeypatch.setattr(RuntimeManager, "ready", lambda self, item: False)
    monkeypatch.setattr(
        "mlia.api.runtime_dependencies",
        lambda manager, item, installed: [
            {"name": "example-compiler", "version": "1.0", "source": "wheel"},
            {"name": "example_compiler", "version": "2.0", "source": "wheel"},
        ],
    )

    dependencies = list_runtimes()[0]["dependencies"]
    assert sorted(
        dependency["version"]
        for dependency in dependencies
        if dependency["source"] == "wheel"
    ) == ["1.0", "2.0"]
    featured = [dependency for dependency in dependencies if dependency.get("featured")]
    assert len(featured) == 1
    assert "version" not in featured[0]


def test_installed_inventory_fills_provider_only_python_component(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Show an installed package even when no worker wheel was bundled."""
    definition = SimpleNamespace(
        name="example/runtime@1.0",
        identity="hash",
        path=tmp_path / "definition.runtime.json",
        data={
            "package": "mlia-runtime-tool==1.0",
            "operations": {"example/run": {}},
            "components": [{"name": "example-compiler"}],
            "wheels": [],
        },
    )
    _runtime_inventory(
        tmp_path, {"mlia-runtime-tool": "1.0", "example_compiler": "2.5"}
    )
    monkeypatch.setattr("mlia.api.load_catalog", lambda: {definition.name: definition})
    monkeypatch.setattr(RuntimeManager, "ready", lambda self, item: True)
    monkeypatch.setattr(RuntimeManager, "location", lambda self, item: tmp_path)

    assert list_runtimes()[0]["dependencies"] == [
        {
            "name": "example-compiler",
            "source": "provider",
            "featured": True,
            "version": "2.5",
            "available": True,
        }
    ]
