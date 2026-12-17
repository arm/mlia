# SPDX-FileCopyrightText: Copyright 2022-2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Target configuration module."""

from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, TypeVar, cast

from mlia.backend.registry import registry as backend_registry
from mlia.core.advisor import InferenceAdvisor
from mlia.core.common import AdviceCategory
from mlia.utils.filesystem import (
    get_mlia_resource_dirs,
    get_mlia_target_optimization_dir,
    get_mlia_target_profiles_dir,
)

if TYPE_CHECKING:
    from mlia.runtime.catalog import ExecutionProfile

if sys.version_info >= (3, 11):
    import tomllib  # pragma: no cover
else:
    import tomli as tomllib  # pragma: no cover


def get_builtin_target_profile_path(target_profile: str) -> Path:
    """
    Construct the path to the built-in target profile file.

    No checks are performed.
    """
    for resources_dir in get_mlia_resource_dirs():
        candidate = resources_dir / "target_profiles" / f"{target_profile}.toml"
        if candidate.is_file():
            return candidate
    return get_mlia_target_profiles_dir() / f"{target_profile}.toml"


def get_builtin_optimization_profile_path(optimization_profile: str) -> Path:
    """
    Construct the path to the built-in target profile file.

    No checks are performed.
    """
    for resources_dir in get_mlia_resource_dirs():
        candidate = (
            resources_dir / "optimization_profiles" / f"{optimization_profile}.toml"
        )
        if candidate.is_file():
            return candidate
    return get_mlia_target_optimization_dir() / f"{optimization_profile}.toml"


@lru_cache
def load_profile(path: str | Path) -> dict[str, Any]:
    """Get settings for the provided target profile."""
    with open(path, "rb") as file:
        profile = tomllib.load(file)

    return cast(dict, profile)


def get_builtin_supported_profile_names() -> list[str]:
    """Return list of default profiles in the target profiles directory."""
    profile_names: set[str] = set()
    for resources_dir in get_mlia_resource_dirs():
        profiles_dir = resources_dir / "target_profiles"
        if not profiles_dir.exists():
            continue
        for item in profiles_dir.iterdir():
            if item.is_file() and item.suffix == ".toml":
                profile_names.add(item.stem)
    return sorted(profile_names)


def is_builtin_target_profile(profile_name: str | Path) -> bool:
    """Check if the given profile name belongs to a built-in profile."""
    return profile_name in get_builtin_supported_profile_names()


def get_builtin_supported_optimization_names() -> list[str]:
    """Return list of default optimization profiles in the profiles directory."""
    profile_names: set[str] = set()
    for resources_dir in get_mlia_resource_dirs():
        profiles_dir = resources_dir / "optimization_profiles"
        if not profiles_dir.exists():
            continue
        for item in profiles_dir.iterdir():
            if item.is_file() and item.suffix == ".toml":
                profile_names.add(item.stem)
    return sorted(profile_names)


def is_builtin_optimization_profile(optimization_name: str | Path) -> bool:
    """Check if the given optimization name belongs to a built-in optimization."""
    return optimization_name in get_builtin_supported_optimization_names()


T = TypeVar("T", bound="TargetProfile")


class TargetProfile(ABC):
    """Base class for target profiles."""

    def __init__(self, target: str, backend_config: dict | None = None) -> None:
        """Init TargetProfile instance with the target name."""
        self.target = target
        # Load backend config(s) to be handled by the backend(s) later.
        self.backend_config = {} if backend_config is None else backend_config

    @classmethod
    def load(
        cls: type[T], path: str | Path, override_backend_options: dict | None = None
    ) -> T:
        """Load and verify a target profile from file and return new instance."""
        profile_data = load_profile(path)

        try:
            new_instance = cls.load_data(profile_data, override_backend_options)
        except KeyError as ex:
            raise KeyError(f"Missing key in file {path}.") from ex

        return new_instance

    @classmethod
    def load_data(
        cls: type[T], profile_data: dict, override_backend_options: dict | None = None
    ) -> T:
        """Load a target profile from a dictionary and backend override options."""
        profile_data = dict(profile_data)
        # Support both old 'target' field and new 'target_type' field
        # Map target_type to target for backward compatibility with existing code
        if "target_type" in profile_data and "target" not in profile_data:
            profile_data = {**profile_data, "target": profile_data["target_type"]}
        # Extract config fields if present in new schema format
        if "config" in profile_data:
            # Merge config fields into top level for backward compatibility
            config_data = profile_data.pop("config")
            profile_data = {**config_data, **profile_data}
        backend_config = {}
        for backend_name, backend_opts in profile_data.get("backend", {}).items():
            backend_config[backend_name] = dict(backend_opts)

        # Apply backend parameter options if provided
        if override_backend_options:
            # Deep merge the options into the backend config
            for backend_name, options in override_backend_options.items():
                if backend_name not in backend_config:
                    backend_config[backend_name] = {}
                backend_config[backend_name].update(options)

        profile_data["backend_config"] = backend_config
        new_instance = cls(**profile_data)
        new_instance.verify()
        return new_instance

    @classmethod
    def load_profile(
        cls: type[T], target_profile: str | Path, backend_options: dict | None = None
    ) -> T:
        """Load a target profile from built-in target profile name or file path."""
        if is_builtin_target_profile(target_profile):
            profile_file = get_builtin_target_profile_path(cast(str, target_profile))
        else:
            profile_file = Path(target_profile)
        return cls.load(profile_file, backend_options)

    def save(self, path: str | Path) -> None:
        """Save this target profile to a file."""
        raise NotImplementedError("Saving target profiles is currently not supported.")

    def default_runtime_backends(self, model: Path) -> list[str] | None:
        """Optionally specialize backend defaults for a serialized input format."""
        return None

    @abstractmethod
    def verify(self) -> None:
        """
        Check that all attributes contain valid values etc.

        Raises a ValueError, if an issue is detected.
        """
        if not self.target:
            raise ValueError(f"Invalid target name: {self.target}")


@dataclass
class TargetInfo:
    """Collect information about supported targets."""

    supported_backends: list[str]
    default_backends: list[str]
    advisor_factory_func: Callable[..., InferenceAdvisor]
    target_profile_cls: type[TargetProfile]
    supports_torch_module: bool = False
    torch_module_backend: str | None = None
    torch_module_quantization_option: str | None = "enable_quantization"

    default_backend_resolver: Callable[[], list[str]] | None = None

    runtime_validator: (
        Callable[
            [ExecutionProfile, str | Path | None, set[AdviceCategory], TargetProfile],
            None,
        ]
        | None
    ) = None

    # (model: object, output_dir: Path, options: dict)
    # ->
    # (model_path: Path, backend_overrides: dict)
    model_exporter: (
        Callable[[object, Path, dict[str, Any]], tuple[Path, dict[str, dict[str, Any]]]]
        | None
    ) = None

    def resolve_default_backends(self) -> list[str]:
        """Resolve environment-dependent defaults only for a consuming operation."""
        if self.default_backend_resolver is not None:
            return self.default_backend_resolver()
        return self.default_backends

    def __str__(self) -> str:
        """List supported backends."""
        return ", ".join(sorted(self.supported_backends))

    def is_supported(
        self, advice: AdviceCategory | None = None, check_system: bool = False
    ) -> bool:
        """Check if any of the supported backends support this kind of advice."""
        return any(
            name in backend_registry.items
            and backend_registry.items[name].is_supported(advice, check_system)
            for name in self.supported_backends
        )

    def filter_supported_backends(
        self, advice: AdviceCategory | None = None, check_system: bool = False
    ) -> list[str]:
        """Get the list of supported backends filtered by the given arguments."""
        return [
            name
            for name in self.supported_backends
            if name in backend_registry.items
            and backend_registry.items[name].is_supported(advice, check_system)
        ]
