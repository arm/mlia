# SPDX-FileCopyrightText: Copyright 2022-2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Module for the API functions."""

from __future__ import annotations

import copy
import io
import logging
import os
import sys
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, Sequence, TypedDict, cast

import click
from packaging.utils import canonicalize_name

from mlia.backend.config import AnalysisMode, BackendType
from mlia.backend.manager import ensure_backends_installed, get_installation_manager
from mlia.backend.options import (
    BackendOptionSpec,
    discover_backend_option_specs,
)
from mlia.backend.registry import registry as backend_registry
from mlia.core.advisor import InferenceAdvisor
from mlia.core.artifacts import validate_companion_model
from mlia.core.check_validation import validate_backend
from mlia.core.common import AdviceCategory
from mlia.core.context import ExecutionContext
from mlia.core.errors import (
    ConfigurationError,
    FunctionalityNotSupportedError,
    InternalError,
    UnsupportedConfigurationError,
)
from mlia.core.logging import close_configured_handlers, setup_logging
from mlia.core.output_persistence import persist_standardized_output
from mlia.core.output_validation import collect_validation_errors
from mlia.core.settings import ApplicationSettings
from mlia.runtime.catalog import LiveInput, catalog_snapshot, load_catalog
from mlia.runtime.manager import (
    RuntimeManager,
    runtime_dependencies,
    runtime_installed_versions,
    runtime_package_version,
)
from mlia.target.config import get_builtin_target_profile_path, load_profile
from mlia.target.registry import (
    get_optimization_profile,
    get_target,
    profile,
    profiles_by_target,
)
from mlia.target.registry import registry as target_registry
from mlia.target.registry import supported_advice as target_supported_advice
from mlia.target.registry import supported_backends as target_supported_backends
from mlia.transformers.registry import TransformRequest, transform_model
from mlia.utils.boundaries.filesystem import ensure_user_output_directory
from mlia.utils.filesystem import temp_directory
from mlia.utils.logging import process_raw_output

_CLICK_TYPE_NAMES = {
    "boolean": "bool",
    "integer": "int",
    "text": "str",
}

logger = logging.getLogger(__name__)


class BackendInfo(TypedDict):
    """Describe backend installation status."""

    name: str
    installed: bool
    could_be_installed: bool


class ValidationMode(Enum):
    """Schema validation mode for run_advisor."""

    STRICT = "strict"
    WARN = "warn"
    OFF = "off"


if TYPE_CHECKING:
    from torch import nn

    from mlia.runtime.catalog import RuntimeDefinition


def _require_torch_module(model: object) -> nn.Module:
    try:
        import torch
    except ImportError as err:
        raise ConfigurationError(
            "The 'torch' package is required when passing nn.Module inputs."
        ) from err

    if not isinstance(model, torch.nn.Module):
        raise ConfigurationError("Model must be a path or torch.nn.Module.")
    return model


def _target_supports_torch_module(target: str) -> bool:
    target_info = target_registry.items.get(target)
    if target_info is None:
        return False
    return target_info.supports_torch_module or target_info.accepts_live_module


def _torch_module_backend_config(target_profile: str) -> tuple[str | None, str]:
    target = get_target(target_profile)
    target_info = target_registry.items.get(target)
    if target_info is None:
        return None, "enable_quantization"
    return (
        target_info.torch_module_backend,
        target_info.torch_module_quantization_option,
    )


def _validate_analysis_inputs(
    model: object | None,
    profiling_data: str | Path | Sequence[str | Path] | None,
) -> list[Path] | None:
    """Validate model/profiling input presence and normalize data paths."""
    if profiling_data is None:
        if model is None:
            raise ConfigurationError("A model or profiling data path is required.")
        return None

    raw_paths = (
        [profiling_data]
        if isinstance(profiling_data, (str, Path))
        else list(profiling_data)
    )
    if not raw_paths:
        raise ConfigurationError("At least one profiling data path is required.")

    profiling_data_paths = [Path(path).expanduser() for path in raw_paths]
    for profiling_data_path in profiling_data_paths:
        if not profiling_data_path.exists():
            raise ConfigurationError(
                f"Profiling data path '{profiling_data_path}' does not exist."
            )
        if not (profiling_data_path.is_file() or profiling_data_path.is_dir()):
            raise ConfigurationError(
                f"Profiling data path '{profiling_data_path}' is not a file "
                "or directory."
            )
    return profiling_data_paths


def _module_backend_options(
    target_profile: str,
    backend_options: dict[str, dict[str, Any]] | None,
    transform_options: dict[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    """Apply live-model quantization policy without mutating caller options."""
    options = copy.deepcopy(backend_options) if backend_options is not None else {}
    if (
        transform_options is not None
        and transform_options.get("enable_quantization") is False
    ):
        backend_name, option_key = _torch_module_backend_config(target_profile)
        if backend_name:
            options.setdefault(backend_name, {})[option_key] = False
    return options


def _resolve_backends(
    target_profile: str,
    backends: list[str] | None,
    execution_profile: str | Path | None,
    model: object,
    profiling_data: list[Path] | None,
) -> list[str]:
    """Resolve explicit choices or format-specific defaults after model export."""
    from mlia.runtime.session import profile_backends

    backends = profile_backends(
        execution_profile,
        backends,
        target_profile=target_profile,
        model=model if profiling_data is None else None,
    )
    try:
        selected = (
            validate_backend(target_profile, backends, profiling_data=True)
            if profiling_data is not None
            else validate_backend(target_profile, backends)
        )
    except ConfigurationError:
        raise
    except ValueError as err:
        raise ConfigurationError(str(err)) from err
    except Exception as err:
        raise UnsupportedConfigurationError(str(err)) from err

    return selected


def _validate_module_input(
    model: object | None,
    example_inputs: tuple[Any, ...] | None,
    enable_quantization: bool,
    target_profile: str,
) -> tuple[nn.Module | LiveInput | None, dict[str, Any] | None]:
    if model is None:
        if enable_quantization:
            raise ConfigurationError(
                "enable_quantization requires a torch.nn.Module input."
            )
        return None, None
    if isinstance(model, (str, Path)):
        if enable_quantization:
            raise ConfigurationError(
                "enable_quantization is only supported for torch.nn.Module inputs."
            )
        return None, None

    module = _require_torch_module(model)
    if example_inputs is None:
        raise ConfigurationError(
            "example_inputs is required for torch.nn.Module inputs."
        )
    if not isinstance(example_inputs, tuple):
        raise ConfigurationError(
            "example_inputs must be a tuple of positional arguments."
        )

    try:
        target = get_target(target_profile)
    except ValueError as err:
        raise ConfigurationError(str(err)) from err
    if not _target_supports_torch_module(target):
        raise UnsupportedConfigurationError(
            "Unsupported target for torch.nn.Module input",
            f"torch.nn.Module inputs are not supported for target '{target}'.",
        )

    if target_registry.items[target].accepts_live_module:
        if enable_quantization:
            raise ConfigurationError("Quantize the model before live analysis.")
        return LiveInput("module", module, example_inputs), None

    return module, {
        "example_inputs": example_inputs,
        "enable_quantization": enable_quantization,
    }


def _resolve_model_for_run(
    model: Path | nn.Module | None,
    module_input: nn.Module | LiveInput | None,
    transform_options: dict[str, Any] | None,
    output_dir: Path | None,
) -> str | LiveInput | None:
    if isinstance(module_input, LiveInput):
        return module_input
    if module_input is None:
        if model is None:
            return None
        if not isinstance(model, (str, Path)):
            raise InternalError("Expected model path when module input is absent.")
        return os.fspath(model)
    if output_dir is None:
        raise InternalError(
            "Output directory is required to export torch.nn.Module inputs."
        )
    req = TransformRequest(
        model=module_input,
        output_dir=output_dir,
        target_format="pt2",
        transform_options=transform_options or {},
    )
    return os.fspath(transform_model(req))


def _normalize_validation_mode(validation: ValidationMode | str) -> ValidationMode:
    if isinstance(validation, ValidationMode):
        return validation
    if isinstance(validation, str):
        try:
            return ValidationMode(validation)
        except ValueError as err:
            raise ConfigurationError(
                "validation must be one of 'strict', 'warn', or 'off'."
            ) from err
    raise ConfigurationError("validation must be a ValidationMode or string.")


def _resolve_output_base_dir(
    write_output_files: bool, output_dir: str | Path | None
) -> Path | None:
    """Resolve the base output directory when output files should be written."""
    if not write_output_files or output_dir is None:
        return None

    output_base = Path(output_dir).expanduser()
    if not output_base.is_absolute():
        output_base = (Path.cwd() / output_base).resolve()
    return output_base


def run_advisor(
    advice_category: str,
    target_profile: str,
    model: Path | nn.Module | None = None,
    *,
    profiling_data: str | Path | Sequence[str | Path] | None = None,
    companion_model: str | Path | None = None,
    backends: list[str] | None = None,
    example_inputs: tuple[Any, ...] | None = None,
    enable_quantization: bool = False,
    write_output_files: bool = False,
    output_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    verbose: bool = False,
    accept_eula: bool = False,
    context: ExecutionContext | None = None,
    backend_options: dict[str, dict[str, Any]] | None = None,
    validation: ValidationMode | str = ValidationMode.WARN,
    execution_profile: str | Path | None = None,
) -> dict[str, object]:
    """Run MLIA analysis and return standardized JSON-compatible output.

    This API supports compatibility and performance categories only. It mirrors
    CLI backend selection behavior, returns standardized output in-memory, and
    raises ConfigurationError for invalid inputs. The returned dict follows
    MLIA's standardized output schema.

    Args:
        advice_category: Compatibility or performance advice category string.
        target_profile: Target profile name or path.
        model: Optional model path or torch.nn.Module input. For torch.nn.Module
            inputs, MLIA exports a temporary .pt2 artifact for analysis. The model
            may be omitted when profiling_data is provided.
        profiling_data: Optional measured profiling data path or ordered sequence of
            paths. It is passed through the target advisor workflow as a list.
        companion_model: Optional additional model provided alongside the primary
            input. Usage and supported formats are defined by the target/backend.
        backends: Optional list of backend names. Defaults to CLI behavior.
        example_inputs: Required for torch.nn.Module inputs.
        enable_quantization: Only valid for modules converted to PT2.
        write_output_files: Whether to write the canonical output and keep generated
            artifacts on disk.
        output_dir: Output directory when write_output_files is true.
        logs_dir: Optional logs directory for file logging. When provided, MLIA
            configures file logging to logs_dir/mlia.log. If omitted, MLIA does
            not configure logging and defers to caller configuration. MLIA uses
            Python logging under the "mlia" namespace (e.g., "mlia", "mlia.api").
        verbose: Enable verbose file logging when logs_dir is provided.
        accept_eula: Whether to accept required EULAs for auto-installed backends.
            Defaults to False. When False and an EULA is required, MLIA raises
            ConfigurationError.
        context: Optional ExecutionContext template to derive advanced
            execution components from. API-controlled fields such as output
            directory, output format, and event handlers are still owned by
            run_advisor().
        backend_options: Optional per-backend configuration overrides.
        execution_profile: Named runtime profile or TOML file. Missing selected
            runtimes are installed into isolated environments before execution.
        validation: Additional JSON Schema validation mode. Core always performs
            required basic and entity-graph validation before delivering output.
            Use ValidationMode.STRICT to raise for additional schema issues,
            ValidationMode.WARN to log and return output, or ValidationMode.OFF
            to skip the additional validation. Default is ValidationMode.WARN.
    Returns:
        Standardized output as a JSON-compatible dict.

    Raises:
        ConfigurationError: Invalid inputs or unsupported advice category.
        UnsupportedConfigurationError: Target/backend combinations unsupported.
        FunctionalityNotSupportedError: Deprecated backend cannot satisfy request.
        InternalError: Unexpected failures or missing standardized output.

    Logging and output behavior:
        - API mode does not print MLIA reports to stdout/stderr.
        - MLIA uses Python logging under the ``mlia`` namespace.
        - API execution captures direct third-party stdio writes and reroutes
          them to the ``mlia.api`` logger where possible.
        - CLI behavior is unchanged by this API path.
    """
    validation_mode = _normalize_validation_mode(validation)
    companion_model_path = validate_companion_model(companion_model)
    profiling_data_path = _validate_analysis_inputs(model, profiling_data)
    settings = ApplicationSettings()
    advice_set = {advice_category}
    advice_category_enum = AdviceCategory.from_string(advice_set)
    if AdviceCategory.OPTIMIZATION in advice_category_enum:
        raise ConfigurationError(
            "Optimization advice is not supported by run_advisor()."
        )
    module_input, transform_options = _validate_module_input(
        model,
        example_inputs,
        enable_quantization,
        target_profile,
    )

    output_base = _resolve_output_base_dir(write_output_files, output_dir)

    _validate_backend_options(backend_options or {})
    backend_options_local = _module_backend_options(
        target_profile, backend_options, transform_options
    )
    inputs = _RunAdvisorInputs(
        advice_set=advice_set,
        advice_category_enum=advice_category_enum,
        model=model,
        companion_model=companion_model_path,
        profiling_data=profiling_data_path,
        module_input=module_input,
        transform_options=transform_options,
        logs_dir=logs_dir,
        verbose=verbose,
        target_profile=target_profile,
        backends=backends,
        backend_options=backend_options_local,
        validation=validation_mode,
        accept_eula=accept_eula,
        settings=settings,
        execution_profile=execution_profile,
    )

    with _configured_api_logging(inputs.logs_dir, inputs.verbose):
        if write_output_files:
            local_context = _create_api_execution_context(
                output_base, context, advice_category_enum
            )
            output = _run_advisor_with_context(local_context, inputs)
            persist_standardized_output(output, local_context.output_dir)
            return output

        try:
            with temp_directory(suffix="mlia-api") as temp_base:
                local_context = _create_api_execution_context(
                    temp_base, context, advice_category_enum
                )
                return _run_advisor_with_context(local_context, inputs)
        except OSError as err:
            raise InternalError(
                f"Unable to create temporary output directory: {err}."
            ) from err


@contextmanager
def _configured_api_logging(
    logs_dir: str | Path | None, verbose: bool
) -> Iterator[None]:
    """Configure and release logging owned by one API invocation."""
    logs_path = _resolve_logs_dir(logs_dir)
    if logs_path is None:
        yield
        return

    setup_logging(logs_path, verbose=verbose, output_format="json", cli_mode=False)
    try:
        yield
    finally:
        close_configured_handlers()


@dataclass(frozen=True)
class _RunAdvisorInputs:
    advice_set: set[str]
    advice_category_enum: set[AdviceCategory]
    model: Path | nn.Module | None
    profiling_data: list[Path] | None
    module_input: nn.Module | LiveInput | None
    transform_options: dict[str, Any] | None
    logs_dir: str | Path | None
    verbose: bool
    target_profile: str
    backends: list[str] | None
    backend_options: dict[str, dict[str, Any]]
    validation: ValidationMode
    accept_eula: bool
    settings: ApplicationSettings
    companion_model: Path | None = None
    execution_profile: str | Path | None = None


def _create_api_execution_context(
    output_base_dir: Path | None,
    existing_context: ExecutionContext | None,
    advice_category: set[AdviceCategory],
) -> ExecutionContext:
    """Create a fresh API execution context for this run."""
    if existing_context is not None:
        return ExecutionContext(
            advice_category=advice_category,
            output_format="json",
            output_dir=output_base_dir,
            action_resolver=existing_context.action_resolver,
        )
    return ExecutionContext(
        advice_category=advice_category,
        output_format="json",
        output_dir=output_base_dir,
    )


@catalog_snapshot()
def _run_advisor_with_context(
    local_context: ExecutionContext,
    inputs: _RunAdvisorInputs,
) -> dict[str, object]:
    model_for_run = _resolve_model_for_run(
        inputs.model,
        inputs.module_input,
        inputs.transform_options,
        local_context.output_dir,
    )

    selected_backends = _resolve_backends(
        inputs.target_profile,
        inputs.backends,
        inputs.execution_profile,
        model_for_run,
        inputs.profiling_data,
    )
    _validate_deprecated_backends(selected_backends, inputs.advice_category_enum)

    with _capture_external_output():
        output = get_advice(
            target_profile=inputs.target_profile,
            model=model_for_run,
            category=inputs.advice_set,
            profiling_data=inputs.profiling_data,
            companion_model=inputs.companion_model,
            context=local_context,
            backends=selected_backends,
            backend_options=inputs.backend_options,
            accept_eula=inputs.accept_eula,
            settings=inputs.settings,
            execution_profile=inputs.execution_profile,
        )
    if output is None:
        _raise_if_deprecated_output_missing(selected_backends, inputs.target_profile)
        raise InternalError(
            "Standardized output is missing for target-profile "
            f"'{inputs.target_profile}' with backends {selected_backends}."
        )
    if inputs.module_input is not None:
        _override_model_name_for_module(output, inputs.module_input)
    _strip_cli_arguments(output)
    if inputs.validation != ValidationMode.OFF:
        errors = collect_validation_errors(output)
        if errors:
            logger.debug(
                "Schema validation failed for target-profile '%s' with backends %s: %s",
                inputs.target_profile,
                selected_backends,
                "; ".join(errors),
                exc_info=True,
            )
            logger.warning(
                "Schema validation failed for target-profile '%s' with backends %s: "
                "%d issue(s).",
                inputs.target_profile,
                selected_backends,
                len(errors),
            )
            error_counts: dict[str, int] = {}
            for error in errors:
                error_counts[error] = error_counts.get(error, 0) + 1
            for message, count in error_counts.items():
                logger.warning("%dx %s", count, message)
            if inputs.validation == ValidationMode.STRICT:
                summary = (
                    "Schema validation failed for target-profile "
                    f"'{inputs.target_profile}' with backends "
                    f"{selected_backends}: {len(errors)} issue(s)."
                )
                raise InternalError(summary) from None
    return output


@contextmanager
def _capture_external_output() -> Iterator[None]:
    """Capture non-logger stdout/stderr output during API execution.

    This is API-only containment to prevent direct console noise from
    third-party runtimes. Captured output is rerouted to the ``mlia.api``
    logger. This helper is only used from ``run_advisor`` and does not alter
    CLI output behavior.
    """

    def consume(line: str) -> None:
        logger.debug(line.rstrip())

    with ExitStack() as stack:
        for stream_name in ("__stdout__", "__stderr__"):
            output = getattr(sys, stream_name, None)
            if output is None:
                continue
            try:
                stack.enter_context(process_raw_output(consume, output))
            except (AttributeError, OSError, ValueError, io.UnsupportedOperation):
                continue
        yield


def _strip_cli_arguments(output: dict[str, object]) -> None:
    context = output.get("context")
    if isinstance(context, dict):
        context.pop("cli_arguments", None)


def _override_model_name_for_module(
    output: dict[str, object], module_input: nn.Module | LiveInput
) -> None:
    model = output.get("model")
    if not isinstance(model, dict):
        return
    module = module_input.value if isinstance(module_input, LiveInput) else module_input
    model["name"] = type(module).__name__ or "torch.nn.Module"


def _resolve_logs_dir(logs_dir: str | Path | None) -> Path | None:
    if logs_dir is None:
        return None

    logs_path = Path(logs_dir).expanduser()
    if not logs_path.is_absolute():
        logs_path = (Path.cwd() / logs_path).resolve()

    if logs_path.exists() and not logs_path.is_dir():
        raise ConfigurationError(f"Logs path '{logs_path}' is not a directory.")

    try:
        ensure_user_output_directory(logs_path)
    except OSError as err:
        raise ConfigurationError(f"Unable to create logs directory: {err}.") from err

    if not os.access(logs_path, os.W_OK):
        raise ConfigurationError(f"Logs directory '{logs_path}' is not writable.")

    return logs_path


def _validate_deprecated_backends(
    backends: list[str], advice_categories: set[AdviceCategory]
) -> None:
    for backend in backends:
        backend_config = backend_registry.items.get(backend)
        if backend_config is None or not backend_config.is_deprecated:
            continue
        supports_any = any(
            backend_config.is_supported(advice, check_system=False)
            for advice in advice_categories
        )
        if supports_any:
            continue
        message = backend_config.deprecated_message or "Backend is deprecated."
        raise FunctionalityNotSupportedError(
            "Deprecated backend",
            f"{message} Backend '{backend}' cannot support the requested advice.",
        )


def _raise_if_deprecated_output_missing(
    backends: list[str], target_profile: str
) -> None:
    deprecated = [
        backend
        for backend in backends
        if backend_registry.items.get(backend)
        and backend_registry.items[backend].is_deprecated
    ]
    if not deprecated:
        return
    if len(deprecated) == 1:
        backend = deprecated[0]
        message = (
            backend_registry.items[backend].deprecated_message
            or "Backend is deprecated."
        )
        raise FunctionalityNotSupportedError(
            "Deprecated backend",
            f"{message} Backend '{backend}' does not emit standardized output for "
            f"target-profile '{target_profile}'.",
        )
    raise FunctionalityNotSupportedError(
        "Deprecated backend",
        "Deprecated backends do not emit standardized output for API execution: "
        f"{', '.join(deprecated)}.",
    )


@catalog_snapshot()
def list_targets() -> list[dict[str, object]]:
    """List targets, profiles, backends and mode-specific capabilities.

    Returns:
        A list of target entries with their profiles, backend hierarchy and
        supported analysis categories for estimation and profiling modes.
    """
    targets: list[dict[str, object]] = []
    profiles = profiles_by_target()

    advice_order = (
        AdviceCategory.COMPATIBILITY,
        AdviceCategory.PERFORMANCE,
        AdviceCategory.OPTIMIZATION,
    )

    for target in target_registry.names():
        supported = set(target_supported_advice(target))
        supported_advice = [
            str(advice.name).lower() for advice in advice_order if advice in supported
        ]
        target_info = target_registry.items[target]
        target_defaults = target_info.resolve_default_backends()
        supported_backend_names = sorted(target_supported_backends(target))
        backends = []
        for backend_name in supported_backend_names:
            config = backend_registry.items[backend_name]
            capabilities = {
                mode.value: [
                    str(advice.name).lower()
                    for advice in advice_order
                    if advice in config.supported_analysis(mode)
                ]
                for mode in AnalysisMode
            }
            backends.append(
                {
                    "name": backend_name,
                    "pretty_name": backend_registry.pretty_name(backend_name),
                    "default": backend_name in target_defaults,
                    "selectable": config.selectable,
                    "capabilities": capabilities,
                }
            )
        targets.append(
            {
                "target": target,
                "pretty_name": target_registry.pretty_name(target),
                "profiles": profiles.get(target, []),
                "backends": backends,
                "supported_backends": supported_backend_names,
                "supported_advice": supported_advice,
            }
        )

    return targets


def list_target_profiles() -> dict[str, list[dict[str, object]]]:
    """List available target profiles grouped by target.

    Returns:
        Mapping from target identifier to a list of profile entries with names
        and descriptions.
    """
    target_profiles: dict[str, list[dict[str, object]]] = {}
    profiles = profiles_by_target()

    for target, profile_names in profiles.items():
        profile_entries: list[dict[str, object]] = []
        for profile_name in profile_names:
            description = ""
            try:
                profile_path = get_builtin_target_profile_path(profile_name)
                profile_data = load_profile(profile_path)
                description = profile_data.get("description", "")
            except Exception:  # nosec B112
                description = ""

            profile_entries.append(
                {
                    "name": profile_name,
                    "description": description,
                }
            )
        target_profiles[target] = profile_entries

    return target_profiles


def install_backends(
    names: list[str],
    path: Path | None = None,
    accept_eula: bool = False,
    noninteractive: bool = False,
    force: bool = False,
    *,
    in_process: bool = False,
    confirm_package_changes: Callable[[dict[str, tuple[str, str]]], bool] | None = None,
) -> None:
    """Install backend packages.

    Args:
        names: Backend names to install.
        path: Optional local backend package.
            When set, exactly one backend name or qualified runtime ID is required.
        accept_eula: Whether to accept contained EULAs.
        noninteractive: Whether to run installer prompts non-interactively.
        force: Whether to reinstall when the backend is already installed.
        in_process: Install compatible dependencies into this virtual environment.
            Install before starting concurrent workloads. Other threads must
            not import or modify affected packages during installation.
        confirm_package_changes: Approve a mapping of package names to (installed,
            proposed) versions. Without a callback, version changes are refused.
            Install before importing packages that need to change.
    """
    from mlia.runtime.session import provision_runtimes

    if in_process and (force or path is not None):
        raise ConfigurationError(
            "In-process installation cannot use --force or --path."
        )
    if path is not None and len(names) != 1:
        raise ConfigurationError("Exactly one backend name is required with --path.")
    consent = accept_eula if accept_eula or noninteractive else None
    if path is not None:
        _install_backend_from_path(
            names[0],
            path,
            accept_eula=consent,
            noninteractive=noninteractive,
            force=force,
        )
        return

    runtimes, legacy = _selected_installation_runtimes(names)
    if in_process:
        from mlia.runtime.session import install_in_process

        if legacy or not runtimes:
            raise ConfigurationError(f"No in-process runtime for {legacy or names}")
        install_in_process(runtimes, consent, confirm_package_changes)
        return
    if runtimes:
        provision_runtimes(
            runtimes,
            accept_eula=consent,
            force=force,
        )
    if legacy:
        get_installation_manager(noninteractive).download_and_install(
            legacy, accept_eula, force
        )


def _install_backend_from_path(
    name: str,
    path: Path,
    *,
    accept_eula: bool | None,
    noninteractive: bool,
    force: bool,
) -> None:
    """Choose the registered backend's installer for an explicit local package."""
    from mlia.backend.registry import ensure_backend_plugins_loaded
    from mlia.runtime.catalog import default_backend_runtime
    from mlia.runtime.local_install import install_local_runtime

    ensure_backend_plugins_loaded()
    config = backend_registry.items.get(name.casefold())
    operation = config.runtime_operation if config is not None else None
    if "@" in name or operation:
        runtime_id = name
        if "@" not in name and operation:
            runtime_id = default_backend_runtime(name.casefold(), operation).name
        install_local_runtime(
            path,
            runtime_id=runtime_id,
            operation=operation,
            accept_eula=accept_eula,
            force=force,
        )
        return
    manager = get_installation_manager(noninteractive)
    manager.install_from(path, name, force, eula_agreement=bool(accept_eula))


def uninstall_backends(names: list[str]) -> None:
    """Uninstall selected runtime-backed and legacy backend packages."""
    runtimes, legacy = _selected_installation_runtimes(names)
    if runtimes:
        from mlia.runtime.manager import RuntimeManager

        runtime_manager = RuntimeManager()
        for definition in runtimes:
            runtime_manager.remove(definition)
    if legacy:
        get_installation_manager(noninteractive=True).uninstall(legacy)


@catalog_snapshot()
def list_backends() -> list[BackendInfo]:
    """List available backends with install status.

    Returns:
        A list of backend entries with install status information.
    """
    manager = get_installation_manager(noninteractive=True)
    from mlia.runtime import in_process

    backends: list[BackendInfo] = []

    for backend, config in backend_registry.items.items():
        if not config.selectable or not config.supported_advice:
            continue

        if config.runtime_operation:
            from mlia.runtime.catalog import default_backend_runtime
            from mlia.runtime.manager import RuntimeManager

            try:
                definition = default_backend_runtime(backend, config.runtime_operation)
            except ConfigurationError:
                installed, could_be_installed = False, False
            else:
                installed = in_process.ready(definition) or RuntimeManager().ready(
                    definition
                )
                could_be_installed = RuntimeManager.supports(definition)
        elif config.type == BackendType.BUILTIN:
            installed = True
            could_be_installed = True
        elif config.installation:
            installed = config.installation.already_installed
            could_be_installed = config.installation.could_be_installed
        else:
            installed = manager.backend_installed(backend)
            could_be_installed = False

        backends.append(
            {
                "name": backend,
                "installed": installed,
                "could_be_installed": could_be_installed,
            }
        )

    return sorted(backends, key=lambda item: item["name"])


def list_backend_options() -> list[dict[str, object]]:
    """List backend options derived from backend CLI metadata.

    Returns:
        A list of backend option entries, grouped by backend.
    """
    backend_options: dict[str, dict[str, dict[str, str]]] = {}

    def type_name(option_type: click.ParamType) -> str:
        return _CLICK_TYPE_NAMES.get(option_type.name, option_type.name)

    backend_option_specs: list[BackendOptionSpec] = discover_backend_option_specs()
    for spec in backend_option_specs:
        backend_name: str = spec["backend"]
        if backend_name not in backend_registry.items:
            continue
        config_key: str = spec["config_key"]
        backend_options.setdefault(backend_name, {})
        backend_options[backend_name].setdefault(
            config_key,
            {
                "config_key": config_key,
                "type": type_name(spec["click_option"].type),
                "description": spec["click_option"].help or "",
            },
        )

    return [
        {"backend": backend, "options": list(options.values())}
        for backend, options in sorted(backend_options.items())
    ]


def _validate_backend_options(backend_options: dict[str, dict[str, Any]]) -> None:
    if not backend_options:
        return

    allowed: dict[str, set[str]] = {}
    for entry in list_backend_options():
        backend_name = cast(str, entry["backend"])
        option_entries = cast(list[dict[str, object]], entry["options"])
        option_keys = {cast(str, opt["config_key"]) for opt in option_entries}
        allowed[backend_name] = option_keys

    for backend_name, options_for_backend in backend_options.items():
        if backend_name not in allowed:
            raise ConfigurationError(
                f"Unknown backend in backend_options: '{backend_name}'."
            )
        for key in options_for_backend.keys():
            if key not in allowed[backend_name]:
                raise ConfigurationError(
                    f"Unknown backend option '{key}' for backend '{backend_name}'."
                )


def target_for_profile(target_profile: str | Path) -> str:
    """Resolve a built-in profile name or custom profile path to its target.

    Uses the installed target plugin's profile loader. Invalid profile names
    raise ``ConfigurationError``; profile loading errors retain their details.
    """
    try:
        return get_target(target_profile)
    except ValueError as err:
        raise ConfigurationError(str(err)) from err


def supported_backends(target_profile: str | Path) -> list[str]:
    """List backends supported by a target profile.

    Args:
        target_profile: Target profile name or path.

    Returns:
        List of backend identifier strings.

    Raises:
        ConfigurationError: If the target profile is invalid.
    """
    return target_supported_backends(target_for_profile(target_profile))


@catalog_snapshot()
def get_advice(
    target_profile: str,
    model: str | Path | nn.Module | LiveInput | None,
    category: set[str],
    optimization_profile: str | None = None,
    optimization_targets: list[dict[str, Any]] | None = None,
    context: ExecutionContext | None = None,
    backends: list[str] | None = None,
    profiling_data: str | Path | Sequence[str | Path] | None = None,
    backend_options: dict[str, dict[str, Any]] | None = None,
    accept_eula: bool | None = False,
    settings: ApplicationSettings | None = None,
    prompt: Callable[[str], str] | None = None,
    companion_model: str | Path | None = None,
    execution_profile: str | Path | None = None,
    example_inputs: tuple | None = None,
    enable_quantization: bool = True,
) -> dict[str, object] | None:
    """Get the advice.

    This function represents an entry point to the library API.

    Based on provided parameters it will collect and analyze the data
    and produce the advice.

    :param target_profile: target profile identifier
    :param model: path to the NN model
    :param category: set of categories of the advice. MLIA supports three categories:
           "compatibility", "performance", "optimization". If not provided
           category "compatibility" is used by default.
    :param optimization_targets: optional model optimization targets that
           could be used for generating advice in "optimization" category.
    :param context: optional parameter which represents execution context,
           could be used for advanced use cases
    :param backends: A list of backends that should be used for the given
           target. Default settings will be used if None.
    :param profiling_data: Optional measured profiling data path or ordered sequence
           of paths. It is passed to the selected target advisor as a list.
    :param companion_model: Optional additional model provided alongside the primary
           input. Usage and supported formats are defined by the target/backend.
    :param backend_options: Optional dictionary of backend-specific options
           discovered from CLI arguments. Backend parameters are defined in each
           backend's BackendConfiguration.cli_options and automatically exposed
           as CLI options.
    :param accept_eula: Controls EULA acceptance for auto-installed backends.
           False (default) fails with ConfigurationError if EULA acceptance is required.
           True accepts EULAs non-interactively. None enables interactive CLI behavior.
    :param example_inputs: Positional export inputs for a live torch.nn.Module.
    :param enable_quantization: Enable quantization during live-model export.
    :param settings: Resolved MLIA application settings. Defaults are used when
           omitted.
    :param prompt: Optional frontend prompt for missing backend EULA acceptance.
           Used only when accept_eula is None.

    Examples:
        NB: Before launching MLIA, the logging functionality should be configured!

        Getting the advice for the provided target profile and the model

        >>> get_advice("ethos-u55-256", "path/to/the/model",
                       {"optimization", "compatibility"})

        Getting the advice for the category "performance".

        >>> get_advice("ethos-u55-256", "path/to/the/model", {"performance"})

    """
    companion_model_path = validate_companion_model(companion_model)
    profiling_data_path = _validate_analysis_inputs(model, profiling_data)
    advice_category = AdviceCategory.from_string(category)

    if context is not None:
        context.advice_category = advice_category

    if context is None:
        context = ExecutionContext(advice_category=advice_category)

    if model is not None and not isinstance(model, (str, Path, LiveInput)):
        module, options = _validate_module_input(
            model, example_inputs, enable_quantization, target_profile
        )
        model = _resolve_model_for_run(model, module, options, context.output_dir)
        backend_options = _module_backend_options(
            target_profile, backend_options, options
        )

    from mlia.runtime.session import validate_target_profile

    validated_backends = _resolve_backends(
        target_profile, backends, execution_profile, model, profiling_data_path
    )

    from mlia.runtime.session import execution_session, select_profile

    execution = select_profile(execution_profile, validated_backends, model)
    if execution is not None:
        validate_target_profile(
            execution,
            profile(target_profile).load_profile(target_profile, backend_options),
            model,
            advice_category,
        )
    if isinstance(model, LiveInput) and execution is None:
        raise ConfigurationError("Live input requires an execution profile.")
    with execution_session(
        execution,
        context.output_dir,
        accept_eula=accept_eula,
        prompt=prompt,
        live_input=model if isinstance(model, LiveInput) else None,
    ):
        # The profile provisions its selected runtimes; hybrid paths may also
        # contain backends that still use their own installer.
        to_install = [
            name
            for name in validated_backends
            if execution is None
            or (config := backend_registry.items.get(name)) is None
            or not config.runtime_operation
        ]
        ensure_backends_installed(to_install, accept_eula=accept_eula, prompt=prompt)

        advisor = get_advisor(
            context,
            target_profile,
            model.value if isinstance(model, LiveInput) else model,
            optimization_targets=optimization_targets,
            optimization_profile=optimization_profile,
            backends=validated_backends,
            profiling_data=profiling_data_path,
            **(
                {"companion_model": companion_model_path}
                if companion_model_path is not None
                else {}
            ),
            backend_options=backend_options,
        )
        return advisor.run(context, settings or ApplicationSettings())


def get_advisor(
    context: ExecutionContext,
    target_profile: str | Path,
    model: object,
    **extra_args: Any,
) -> InferenceAdvisor:
    """Find appropriate advisor for the target."""
    if extra_args.get("optimization_profile"):
        extra_args["optimization_profile"] = get_optimization_profile(
            extra_args["optimization_profile"]
        )
    if extra_args.get("profiling_data") is None:
        extra_args.pop("profiling_data", None)
    target = profile(target_profile).target
    factory_function = target_registry.items[target].advisor_factory_func
    return factory_function(
        context,
        target_profile,
        model,
        **extra_args,
    )


def list_runtimes() -> list[dict[str, Any]]:
    """List supplied runtime identities, operations and installation status."""
    manager = RuntimeManager()
    result = []
    from mlia.runtime import in_process

    for item in load_catalog().values():
        local = in_process.ready(item)
        installed = local or manager.ready(item)
        version = runtime_package_version(manager, item, installed)
        dependencies = runtime_dependencies(manager, item, installed)
        installed_versions = (
            runtime_installed_versions(manager, item) if installed else {}
        )
        wheel_dependencies: dict[str, list[dict[str, Any]]] = {}
        for dependency in dependencies:
            name = canonicalize_name(str(dependency["name"]))
            wheel_dependencies.setdefault(name, []).append(dependency)
        for component in item.data.get("components", []):
            component_name = canonicalize_name(component["name"])
            matches = wheel_dependencies.get(component_name, [])
            if "version" not in component and len(matches) == 1:
                dependency = matches[0]
                dependency["featured"] = True
                if "delivery" in component:
                    dependency["delivery"] = component["delivery"]
                continue
            entry: dict[str, str | bool] = {
                "name": component["name"],
                "source": "provider",
                "featured": True,
            }
            if "version" in component:
                entry["version"] = component["version"]
            elif installed_version := installed_versions.get(component_name):
                entry["version"] = installed_version
                entry["available"] = True
            if "delivery" in component:
                entry["delivery"] = component["delivery"]
            dependencies.append(entry)
        record = {
            "id": item.name,
            "identity": item.identity,
            "installed": installed,
            "operations": sorted(item.data["operations"]),
            "version": version,
            "dependencies": sorted(dependencies, key=lambda entry: str(entry["name"])),
        }
        if local:
            record["mode"] = "in-process"
        if label := item.data.get("label"):
            record["label"] = label
        result.append(record)
    return result


@catalog_snapshot()
def _selected_installation_runtimes(
    names: list[str],
) -> tuple[list[RuntimeDefinition], list[str]]:
    """Resolve qualified runtime IDs and migrated backend aliases consistently."""
    from mlia.backend.registry import ensure_backend_plugins_loaded
    from mlia.runtime.catalog import default_backend_runtime, load_catalog

    ensure_backend_plugins_loaded()
    definitions = []
    legacy = []
    for name in names:
        if "@" in name:
            catalog = load_catalog()
            if name not in catalog:
                raise ConfigurationError(f"Unknown runtime: {name}")
            definitions.append(catalog[name])
        else:
            config = backend_registry.items.get(name.casefold())
            if config is not None and config.runtime_operation:
                definitions.append(
                    default_backend_runtime(name.casefold(), config.runtime_operation)
                )
            else:
                legacy.append(name)
    return list({d.identity: d for d in definitions}.values()), legacy
