# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Tests for core API functions in the split repo."""

from __future__ import annotations

import io
import json
import logging
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, cast
from unittest.mock import MagicMock

import click
import pytest

from mlia.api import (
    ValidationMode,
    _capture_external_output,
    _normalize_validation_mode,
    _raise_if_deprecated_output_missing,
    _require_torch_module,
    _resolve_model_for_run,
    _target_supports_torch_module,
    _torch_module_backend_config,
    _validate_backend_options,
    _validate_deprecated_backends,
    _validate_module_input,
    get_advice,
    get_advisor,
    list_backend_options,
    list_backends,
    list_target_profiles,
    list_targets,
    run_advisor,
    supported_backends,
    target_for_profile,
)
from mlia.backend.config import BackendConfiguration, BackendType
from mlia.backend.registry import registry as backend_registry
from mlia.core.advisor import InferenceAdvisor
from mlia.core.common import AdviceCategory
from mlia.core.context import Context, ExecutionContext
from mlia.core.errors import (
    ConfigurationError,
    FunctionalityNotSupportedError,
    InternalError,
    UnsupportedConfigurationError,
)
from mlia.core.output_validation import SchemaValidationError
from mlia.core.settings import ApplicationSettings
from mlia.core.workflow import WorkflowExecutor
from mlia.target.config import TargetInfo
from mlia.target.registry import registry as target_registry
from mlia.transformers.registry import TransformRequest
from mlia.utils.logging import log_boundary_action

_FAKE_OUTPUT: dict[str, object] = {"schema_version": "1.0.0", "results": []}


def _patch_common_run_advisor_dependencies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "mlia.runtime.session.profile_backends",
        lambda _selection, backends, **_kwargs: backends,
    )
    monkeypatch.setattr("mlia.api.validate_backend", lambda _tp, _b: [])
    monkeypatch.setattr("mlia.api.get_target", lambda target_profile: target_profile)


def test_list_backend_options_uses_discovered_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ensure backend option metadata comes from CLI discovery."""
    monkeypatch.setattr(
        backend_registry,
        "items",
        {
            "vela": BackendConfiguration(
                supported_advice=[AdviceCategory.COMPATIBILITY],
                supported_systems=None,
                backend_type=BackendType.BUILTIN,
                installation=None,
            )
        },
    )
    monkeypatch.setattr(
        "mlia.api.discover_backend_option_specs",
        lambda: [
            {
                "module": "vela",
                "backend": "vela",
                "config_key": "config_file",
                "click_option": click.Option(
                    ["--vela.config", "vela_config_file"],
                    type=int,
                    help="Uses the CLI-discovered help text.",
                ),
            }
        ],
    )

    assert list_backend_options() == [
        {
            "backend": "vela",
            "options": [
                {
                    "config_key": "config_file",
                    "type": "int",
                    "description": "Uses the CLI-discovered help text.",
                }
            ],
        }
    ]


def test_list_backend_options_skips_unregistered_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ensure specs for unavailable backends are ignored."""
    monkeypatch.setattr(
        "mlia.api.discover_backend_option_specs",
        lambda: [
            {
                "module": "missing_backend",
                "backend": "missing-backend",
                "config_key": "path",
                "click_option": click.Option(
                    ["--missing-backend.path", "missing_backend_path"],
                    type=click.Path(path_type=Path),
                    help="Missing backend option.",
                ),
            }
        ],
    )

    assert list_backend_options() == []


def test_validate_backend_options_unknown_backend() -> None:
    """Ensure unknown backend names are rejected."""
    with pytest.raises(ConfigurationError, match="Unknown backend in backend_options"):
        _validate_backend_options({"nonexistent-backend": {"some_key": "value"}})


def test_validate_backend_options_unknown_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ensure unknown backend option keys are rejected."""
    backend_name = "backend-a"
    monkeypatch.setattr(
        "mlia.api.list_backend_options",
        lambda: [{"backend": backend_name, "options": [{"config_key": "known"}]}],
    )
    with pytest.raises(
        ConfigurationError, match="Unknown backend option 'unknown_key'"
    ):
        _validate_backend_options({backend_name: {"unknown_key": "value"}})


def test_validate_deprecated_backends_ignores_unknown_backend() -> None:
    """Ensure unknown backends do not trigger deprecated checks."""
    _validate_deprecated_backends(["unknown-backend"], {AdviceCategory.COMPATIBILITY})


def test_run_advisor_validation_strict_raises(
    monkeypatch: pytest.MonkeyPatch, test_tflite_model: Path
) -> None:
    """Ensure strict validation rejects invalid standardized output."""

    class FakeHandler:  # pylint: disable=too-few-public-methods
        output = {"invalid": "schema"}

    _patch_common_run_advisor_dependencies(monkeypatch)
    monkeypatch.setattr(
        "mlia.api.get_advice", lambda *args, **kwargs: FakeHandler.output
    )
    monkeypatch.setattr(
        "mlia.api.collect_validation_errors", lambda _data: ["invalid schema"]
    )

    with pytest.raises(InternalError, match="Schema validation failed"):
        run_advisor(
            "compatibility",
            "tosa",
            test_tflite_model,
            validation=ValidationMode.STRICT,
        )


def test_run_advisor_validation_warn_logs(
    monkeypatch: pytest.MonkeyPatch,
    test_tflite_model: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Ensure warn validation logs but returns output."""

    class FakeHandler:  # pylint: disable=too-few-public-methods
        output = {"invalid": "schema"}

    _patch_common_run_advisor_dependencies(monkeypatch)
    monkeypatch.setattr(
        "mlia.api.get_advice", lambda *args, **kwargs: FakeHandler.output
    )
    monkeypatch.setattr(
        "mlia.api.collect_validation_errors", lambda _data: ["invalid schema"]
    )
    caplog.set_level("WARNING")

    output = run_advisor(
        "compatibility",
        "tosa",
        test_tflite_model,
        validation=ValidationMode.WARN,
    )
    assert output == FakeHandler.output
    assert any(
        "Schema validation failed" in record.message for record in caplog.records
    )


def test_run_advisor_validation_off_skips(
    monkeypatch: pytest.MonkeyPatch, test_tflite_model: Path
) -> None:
    """Ensure validation can be disabled."""

    class FakeHandler:  # pylint: disable=too-few-public-methods
        output = {"invalid": "schema"}

    _patch_common_run_advisor_dependencies(monkeypatch)
    monkeypatch.setattr(
        "mlia.api.get_advice", lambda *args, **kwargs: FakeHandler.output
    )
    validate_mock = MagicMock(return_value=[])
    monkeypatch.setattr("mlia.api.collect_validation_errors", validate_mock)

    output = run_advisor(
        "compatibility",
        "tosa",
        test_tflite_model,
        validation=ValidationMode.OFF,
    )
    assert output == FakeHandler.output
    validate_mock.assert_not_called()


@pytest.mark.parametrize("validation", [ValidationMode.WARN, ValidationMode.OFF])
def test_run_advisor_rejects_invalid_backend_graph_before_optional_validation(
    validation: ValidationMode,
    monkeypatch: pytest.MonkeyPatch,
    test_tflite_model: Path,
) -> None:
    """Warn/off modes cannot let collapse hide an invalid backend graph."""
    invalid_output: dict[str, object] = {
        "schema_version": "1.0.0",
        "run_id": "550e8400-e29b-41d4-a716-446655440000",
        "timestamp": "2026-07-24T12:00:00Z",
        "tool": {"name": "MLIA", "version": "1.0.0"},
        "target": {
            "profile_name": "test",
            "target_type": "test",
            "components": ["test"],
            "configuration": {},
        },
        "model": {
            "name": "model.tflite",
            "format": "tflite",
            "hash": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        },
        "context": {},
        "backends": [{"name": "test", "version": "1.0.0"}],
        "results": [
            {
                "kind": "performance",
                "status": "ok",
                "producer": "test",
                "entities": [
                    {
                        "id": "collapsed",
                        "kind": "code_stack",
                        "name": "collapsed",
                        "attributes": {"file": "venv/site-packages/torch/module.py"},
                        "child_ids": ["missing"],
                    }
                ],
            }
        ],
    }

    class InvalidExecutor(WorkflowExecutor):
        def run(self) -> dict[str, object]:
            return invalid_output

    class InvalidAdvisor(InferenceAdvisor):
        @classmethod
        def name(cls) -> str:
            return "invalid"

        @classmethod
        def description(cls) -> str:
            return "Invalid advisor"

        @classmethod
        def info(cls) -> None:
            return None

        def configure(self, _context: Context) -> WorkflowExecutor:
            return InvalidExecutor()

    _patch_common_run_advisor_dependencies(monkeypatch)
    monkeypatch.setattr(
        "mlia.api.get_advisor", lambda *_args, **_kwargs: InvalidAdvisor()
    )
    monkeypatch.setattr(
        "mlia.api.ensure_backends_installed", lambda *_args, **_kwargs: None
    )

    with pytest.raises(SchemaValidationError, match="does not resolve"):
        run_advisor(
            "compatibility",
            "tosa",
            test_tflite_model,
            validation=validation,
        )


def test_run_advisor_happy_path_uses_temp_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, test_tflite_model: Path
) -> None:
    """Ensure run_advisor uses temp output dir when write_output_files is false."""
    captured: dict[str, Path] = {}

    @contextmanager
    def fake_temp_dir(suffix: str) -> Iterator[Path]:
        path = tmp_path / f"temp-{suffix}"
        path.mkdir()
        captured["temp_dir"] = path
        yield path

    def fake_get_advice(*_args: object, **kwargs: object) -> dict[str, object]:
        captured["output_dir"] = cast(ExecutionContext, kwargs["context"]).output_dir
        return _FAKE_OUTPUT

    monkeypatch.setattr("mlia.api.temp_directory", fake_temp_dir)
    _patch_common_run_advisor_dependencies(monkeypatch)
    monkeypatch.setattr("mlia.api.get_advice", fake_get_advice)
    monkeypatch.setattr("mlia.api.collect_validation_errors", lambda _data: [])

    output = run_advisor("compatibility", "tosa", test_tflite_model)

    assert output == _FAKE_OUTPUT
    assert captured["output_dir"] == captured["temp_dir"] / "mlia-output"
    assert not (captured["output_dir"] / "mlia-output.json").exists()


def test_run_advisor_passes_default_application_settings(
    monkeypatch: pytest.MonkeyPatch,
    test_tflite_model: Path,
) -> None:
    """The API should use one resolved default settings object for processing."""
    settings = ApplicationSettings()
    settings_factory = MagicMock(return_value=settings)
    captured: dict[str, object] = {}

    def fake_get_advice(*_args: object, **kwargs: object) -> dict[str, object]:
        captured["settings"] = kwargs["settings"]
        return _FAKE_OUTPUT

    _patch_common_run_advisor_dependencies(monkeypatch)
    monkeypatch.setattr("mlia.api.ApplicationSettings", settings_factory)
    monkeypatch.setattr("mlia.api.get_advice", fake_get_advice)
    monkeypatch.setattr("mlia.api.collect_validation_errors", lambda _data: [])

    assert run_advisor("compatibility", "tosa", test_tflite_model) == _FAKE_OUTPUT
    settings_factory.assert_called_once_with()
    assert captured["settings"] is settings


def test_run_advisor_happy_path_resolves_output_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, test_tflite_model: Path
) -> None:
    """Ensure run_advisor resolves relative output_dir when write_output_files."""
    captured: dict[str, Path] = {}

    def fake_get_advice(*_args: object, **kwargs: object) -> dict[str, object]:
        captured["output_dir"] = cast(ExecutionContext, kwargs["context"]).output_dir
        return _FAKE_OUTPUT

    monkeypatch.chdir(tmp_path)
    _patch_common_run_advisor_dependencies(monkeypatch)
    monkeypatch.setattr("mlia.api.get_advice", fake_get_advice)
    monkeypatch.setattr("mlia.api.collect_validation_errors", lambda _data: [])

    output = run_advisor(
        "compatibility",
        "tosa",
        test_tflite_model,
        write_output_files=True,
        output_dir="out",
    )

    assert output == _FAKE_OUTPUT
    assert captured["output_dir"] == (tmp_path / "out").resolve() / "mlia-output"
    assert (
        json.loads(
            (captured["output_dir"] / "mlia-output.json").read_text(encoding="utf-8")
        )
        == _FAKE_OUTPUT
    )


def test_run_advisor_coerces_model_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, test_tflite_model: Path
) -> None:
    """Ensure run_advisor coerces Path model inputs to str."""
    captured: dict[str, object] = {}

    def fake_get_advice(*_args: object, **kwargs: object) -> dict[str, object]:
        captured["model"] = kwargs["model"]
        return _FAKE_OUTPUT

    _patch_common_run_advisor_dependencies(monkeypatch)
    monkeypatch.setattr("mlia.api.get_advice", fake_get_advice)
    monkeypatch.setattr("mlia.api.collect_validation_errors", lambda _data: [])

    run_advisor(
        "compatibility",
        "tosa",
        Path(test_tflite_model),
        write_output_files=True,
        output_dir=tmp_path,
    )

    assert isinstance(captured["model"], str)


def test_run_advisor_accepts_profiling_data_without_model(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The high-level API should forward measured input without a model."""
    captured: dict[str, object] = {}
    validate_backend_mock = MagicMock(return_value=["profiler"])

    def fake_get_advice(*_args: object, **kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return _FAKE_OUTPUT

    monkeypatch.setattr("mlia.api.validate_backend", validate_backend_mock)
    monkeypatch.setattr("mlia.api.get_advice", fake_get_advice)
    monkeypatch.setattr("mlia.api.collect_validation_errors", lambda _data: [])

    output = run_advisor(
        "performance",
        "profile",
        profiling_data=tmp_path,
    )

    assert output == _FAKE_OUTPUT
    validate_backend_mock.assert_called_once_with("profile", None, profiling_data=True)
    assert captured["model"] is None
    assert captured["profiling_data"] == [tmp_path]
    assert captured["backends"] == ["profiler"]


def test_run_advisor_preserves_ordered_profiling_data_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The high-level API should normalize every profiling input to Path."""
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        "mlia.api.validate_backend", MagicMock(return_value=["profiler"])
    )
    monkeypatch.setattr(
        "mlia.api.get_advice",
        lambda *_args, **kwargs: captured.update(kwargs) or _FAKE_OUTPUT,
    )
    monkeypatch.setattr("mlia.api.collect_validation_errors", lambda _data: [])

    run_advisor(
        "performance",
        "profile",
        profiling_data=[str(first), second],
    )

    assert captured["profiling_data"] == [first, second]


@pytest.mark.parametrize(
    ("model_name", "companion_name"),
    [
        pytest.param("model.etrecord", "model.pte", id="etrecord-pte"),
        pytest.param("model.tflite", "companion.vgf", id="format-neutral"),
    ],
)
def test_run_advisor_forwards_companion_model_without_visualizer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    model_name: str,
    companion_name: str,
) -> None:
    """Companion analysis accepts any existing paired artifact."""
    model = tmp_path / model_name
    companion = tmp_path / companion_name
    model.touch()
    companion.touch()
    monkeypatch.chdir(tmp_path)
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        "mlia.runtime.session.profile_backends",
        lambda _selection, backends, **_kwargs: backends,
    )
    monkeypatch.setattr(
        "mlia.api.validate_backend", lambda *_args, **_kwargs: ["profiler"]
    )
    monkeypatch.setattr(
        "mlia.api.get_advice",
        lambda *_args, **kwargs: captured.update(kwargs) or _FAKE_OUTPUT,
    )
    monkeypatch.setattr("mlia.api.collect_validation_errors", lambda _data: [])
    assert (
        run_advisor(
            "performance",
            "profile",
            Path(model_name),
            profiling_data=tmp_path,
            companion_model=companion_name,
        )
        == _FAKE_OUTPUT
    )
    assert captured["companion_model"] == companion.resolve()


@pytest.mark.parametrize("is_directory", [False, True], ids=["missing", "directory"])
def test_run_advisor_rejects_invalid_companion_path(
    tmp_path: Path, is_directory: bool
) -> None:
    """Companion validation requires an existing file."""
    model, companion = tmp_path / "model.tflite", tmp_path / "companion.vgf"
    model.touch()
    if is_directory:
        companion.mkdir()

    with pytest.raises(ConfigurationError, match="[Cc]ompanion.*file"):
        run_advisor(
            "performance",
            "profile",
            model,
            profiling_data=tmp_path,
            companion_model=companion,
        )


def test_run_advisor_uses_existing_context(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, test_tflite_model: Path
) -> None:
    """Ensure run_advisor derives a fresh API context from an existing one."""
    captured: dict[str, ExecutionContext] = {}
    context = ExecutionContext(output_dir=tmp_path / "existing")

    def capture_context(*_args: object, **kwargs: object) -> dict[str, object]:
        captured["context"] = cast(ExecutionContext, kwargs["context"])
        return _FAKE_OUTPUT

    _patch_common_run_advisor_dependencies(monkeypatch)
    monkeypatch.setattr("mlia.api.get_advice", capture_context)
    monkeypatch.setattr("mlia.api.collect_validation_errors", lambda _data: [])

    run_advisor(
        "compatibility",
        "tosa",
        test_tflite_model,
        context=context,
        write_output_files=True,
        output_dir=tmp_path / "api-out",
    )

    assert captured["context"] is not context
    assert captured["context"].advice_category == {AdviceCategory.COMPATIBILITY}
    assert captured["context"].output_dir == (tmp_path / "api-out" / "mlia-output")
    assert captured["context"].action_resolver is context.action_resolver
    assert context.output_dir == tmp_path / "existing" / "mlia-output"


def test_run_advisor_existing_context_does_not_override_temp_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, test_tflite_model: Path
) -> None:
    """Temp-dir semantics should still apply when a context is provided."""
    captured: dict[str, object] = {}
    context = ExecutionContext(output_dir=tmp_path / "existing")

    @contextmanager
    def fake_temp_dir(suffix: str) -> Iterator[Path]:
        path = tmp_path / f"temp-{suffix}"
        path.mkdir()
        captured["temp_dir"] = path
        yield path

    def capture_context(*_args: object, **kwargs: object) -> dict[str, object]:
        captured["context"] = kwargs["context"]
        return _FAKE_OUTPUT

    monkeypatch.setattr("mlia.api.temp_directory", fake_temp_dir)
    _patch_common_run_advisor_dependencies(monkeypatch)
    monkeypatch.setattr("mlia.api.get_advice", capture_context)
    monkeypatch.setattr("mlia.api.collect_validation_errors", lambda _data: [])

    run_advisor("compatibility", "tosa", test_tflite_model, context=context)

    local_context = cast(ExecutionContext, captured["context"])
    assert local_context is not context
    assert local_context.output_dir == cast(Path, captured["temp_dir"]) / "mlia-output"
    assert context.output_dir == tmp_path / "existing" / "mlia-output"


def test_run_advisor_temp_dir_failure(
    monkeypatch: pytest.MonkeyPatch, test_tflite_model: Path
) -> None:
    """Ensure temp directory failures raise InternalError."""

    class FailTempDir:  # pylint: disable=too-few-public-methods
        """Context manager that fails on entry."""

        def __enter__(self) -> Path:
            raise OSError("no temp dir")

        def __exit__(self, *_args: object) -> None:
            return None

    def fail_temp_dir(*_args: object, **_kwargs: object) -> FailTempDir:
        return FailTempDir()

    monkeypatch.setattr("mlia.api.temp_directory", fail_temp_dir)
    _patch_common_run_advisor_dependencies(monkeypatch)
    monkeypatch.setattr("mlia.api.get_advice", lambda *args, **kwargs: _FAKE_OUTPUT)
    monkeypatch.setattr("mlia.api.collect_validation_errors", lambda _data: [])

    with pytest.raises(InternalError, match="temporary output directory"):
        run_advisor("compatibility", "tosa", test_tflite_model)


def test_run_advisor_rejects_missing_output(
    monkeypatch: pytest.MonkeyPatch, test_tflite_model: Path
) -> None:
    """Ensure run_advisor rejects missing standardized output."""

    monkeypatch.setattr(
        "mlia.runtime.session.profile_backends",
        lambda _selection, backends, **_kwargs: backends,
    )
    monkeypatch.setattr("mlia.api.validate_backend", lambda _tp, _b: ["legacy-backend"])
    monkeypatch.setitem(
        backend_registry.items,
        "legacy-backend",
        BackendConfiguration(
            supported_advice=[AdviceCategory.COMPATIBILITY],
            supported_systems=None,
            backend_type=BackendType.BUILTIN,
            installation=None,
            is_deprecated=True,
            deprecated_message="Legacy backend.",
        ),
    )
    monkeypatch.setattr("mlia.api.get_target", lambda target_profile: target_profile)
    monkeypatch.setattr("mlia.api.get_advice", lambda *args, **kwargs: None)

    with pytest.raises(FunctionalityNotSupportedError, match="Deprecated backend"):
        run_advisor("compatibility", "tosa", test_tflite_model)


def test_run_advisor_missing_output_non_deprecated(
    monkeypatch: pytest.MonkeyPatch, test_tflite_model: Path
) -> None:
    """Ensure non-deprecated backends still raise InternalError for missing output."""

    class FakeHandler:  # pylint: disable=too-few-public-methods
        output = None

    _patch_common_run_advisor_dependencies(monkeypatch)
    monkeypatch.setattr("mlia.api.get_advice", lambda *args, **kwargs: None)

    with pytest.raises(InternalError, match="Standardized output is missing"):
        run_advisor("compatibility", "tosa", test_tflite_model)


def test_run_advisor_strips_cli_arguments(
    monkeypatch: pytest.MonkeyPatch, test_tflite_model: Path
) -> None:
    """Ensure run_advisor removes cli_arguments from context."""

    class FakeHandler:  # pylint: disable=too-few-public-methods
        output = {
            "schema_version": "1.0.0",
            "results": [],
            "context": {"cli_arguments": ["run.py", "model.tflite"]},
        }

    _patch_common_run_advisor_dependencies(monkeypatch)
    monkeypatch.setattr(
        "mlia.api.get_advice", lambda *args, **kwargs: FakeHandler.output
    )
    monkeypatch.setattr("mlia.api.collect_validation_errors", lambda _data: [])

    output = run_advisor("compatibility", "tosa", test_tflite_model)

    context = output.get("context")
    assert not (isinstance(context, dict) and "cli_arguments" in context)


def test_run_advisor_rejects_enable_quantization_for_non_module(
    test_tflite_model: Path,
) -> None:
    """Ensure enable_quantization is rejected for non-module inputs."""
    with pytest.raises(ConfigurationError, match="enable_quantization"):
        run_advisor(
            "compatibility",
            "tosa",
            test_tflite_model,
            enable_quantization=True,
        )


def test_run_advisor_rejects_optimization_category(test_tflite_model: Path) -> None:
    """Ensure run_advisor rejects optimization advice."""
    with pytest.raises(ConfigurationError, match="Optimization advice"):
        run_advisor("optimization", "tosa", test_tflite_model)


def test_run_advisor_preserves_configuration_error(
    monkeypatch: pytest.MonkeyPatch, test_tflite_model: Path
) -> None:
    """Ensure backend configuration errors pass through unchanged."""

    def raise_error(*_args: object, **_kwargs: object) -> list[str]:
        raise ConfigurationError("bad argument")

    monkeypatch.setattr(
        "mlia.runtime.session.profile_backends",
        lambda _selection, backends, **_kwargs: backends,
    )
    monkeypatch.setattr("mlia.api.validate_backend", raise_error)

    with pytest.raises(ConfigurationError) as err:
        run_advisor("compatibility", "tosa", test_tflite_model)

    assert str(err.value) == "bad argument"


def test_run_advisor_maps_value_error(
    monkeypatch: pytest.MonkeyPatch, test_tflite_model: Path
) -> None:
    """Ensure ValueError maps to ConfigurationError."""

    def raise_error(*_args: object, **_kwargs: object) -> list[str]:
        raise ValueError("bad value")

    monkeypatch.setattr(
        "mlia.runtime.session.profile_backends",
        lambda _selection, backends, **_kwargs: backends,
    )
    monkeypatch.setattr("mlia.api.validate_backend", raise_error)

    with pytest.raises(ConfigurationError, match="bad value"):
        run_advisor("compatibility", "tosa", test_tflite_model)


def test_run_advisor_maps_generic_error(
    monkeypatch: pytest.MonkeyPatch, test_tflite_model: Path
) -> None:
    """Ensure generic exceptions map to UnsupportedConfigurationError."""

    def raise_error(*_args: object, **_kwargs: object) -> list[str]:
        raise RuntimeError("boom")

    monkeypatch.setattr(
        "mlia.runtime.session.profile_backends",
        lambda _selection, backends, **_kwargs: backends,
    )
    monkeypatch.setattr("mlia.api.validate_backend", raise_error)

    with pytest.raises(UnsupportedConfigurationError, match="boom"):
        run_advisor("compatibility", "tosa", test_tflite_model)


def test_list_target_profiles_fallback_on_load_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Ensure list_target_profiles handles load failures gracefully."""
    monkeypatch.setattr("mlia.api.profiles_by_target", lambda: {"foo": ["bar"]})
    monkeypatch.setattr(
        "mlia.api.get_builtin_target_profile_path",
        lambda _name: tmp_path / "missing.toml",
    )

    def raise_error(_path: Path) -> dict[str, str]:
        raise ValueError("load failure")

    monkeypatch.setattr("mlia.api.load_profile", raise_error)

    profiles = list_target_profiles()
    assert profiles["foo"][0]["name"] == "bar"
    assert profiles["foo"][0]["description"] == ""


def test_list_target_profiles_reads_descriptions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Profile descriptions should come from the loaded profile data."""
    monkeypatch.setattr("mlia.api.profiles_by_target", lambda: {"foo": ["bar"]})
    monkeypatch.setattr(
        "mlia.api.get_builtin_target_profile_path",
        lambda _name: tmp_path / "bar.toml",
    )
    monkeypatch.setattr(
        "mlia.api.load_profile",
        lambda _path: {"description": "Profile description"},
    )

    assert list_target_profiles() == {
        "foo": [{"name": "bar", "description": "Profile description"}]
    }


def test_list_backends_uses_installation_manager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ensure list_backends queries the installation manager when needed."""

    class FakeManager:  # pylint: disable=too-few-public-methods
        def backend_installed(self, _backend: str) -> bool:
            return False

    backend_name = "custom-backend"
    config = BackendConfiguration(
        supported_advice=[AdviceCategory.COMPATIBILITY],
        supported_systems=None,
        backend_type=BackendType.CUSTOM,
        installation=None,
        selectable=True,
    )

    monkeypatch.setitem(backend_registry.items, backend_name, config)
    monkeypatch.setitem(backend_registry.pretty_names, backend_name, "Custom Backend")
    monkeypatch.setattr(
        "mlia.api.get_installation_manager", lambda noninteractive=True: FakeManager()
    )

    entries = list_backends()
    entry = next(item for item in entries if item["name"] == backend_name)
    assert entry["installed"] is False
    assert entry["could_be_installed"] is False


def test_supported_backends_matches_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ensure supported_backends delegates to target registry helpers."""
    monkeypatch.setattr("mlia.api.get_target", lambda _profile: "target-a")
    monkeypatch.setattr(
        "mlia.api.target_supported_backends",
        lambda _target: ["backend-a", "backend-b"],
    )

    assert supported_backends("profile-a") == ["backend-a", "backend-b"]


def test_supported_backends_invalid_target_profile() -> None:
    """Ensure supported_backends rejects invalid target profiles."""
    with pytest.raises(ConfigurationError, match="Profile"):
        supported_backends("not-a-real-target-profile")


def test_target_for_custom_profile(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Resolve a custom file through the installed target's profile loader."""
    path = tmp_path / "custom.toml"
    path.write_text('target_type = "example"\n', encoding="utf-8")
    loader = MagicMock(return_value=types.SimpleNamespace(target="example"))
    monkeypatch.setitem(
        target_registry.items,
        "example",
        TargetInfo(
            [], [], MagicMock(), cast(Any, types.SimpleNamespace(load_data=loader))
        ),
    )

    assert target_for_profile(path) == "example"
    loader.assert_called_once_with({"target_type": "example"})


def test_target_for_profile_rejects_unknown_profile() -> None:
    """Report unknown profiles through the public configuration error type."""
    with pytest.raises(ConfigurationError, match="not-a-real-target-profile"):
        target_for_profile("not-a-real-target-profile")


def test_target_for_profile_rejects_unregistered_custom_target(tmp_path: Path) -> None:
    """Report an unregistered custom target as a configuration error."""
    path = tmp_path / "custom.toml"
    path.write_text('target_type = "unregistered-test-target"\n', encoding="utf-8")

    with pytest.raises(
        ConfigurationError,
        match=(
            rf"Unknown target 'unregistered-test-target' in target profile "
            rf"'{path}'"
        ),
    ):
        target_for_profile(path)


def test_target_for_profile_preserves_loader_key_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Do not misreport malformed registered profiles as unknown targets."""
    path = tmp_path / "malformed.toml"
    path.write_text('target_type = "malformed-test-target"\n', encoding="utf-8")
    loader = MagicMock(side_effect=KeyError("required-field"))
    monkeypatch.setitem(
        target_registry.items,
        "malformed-test-target",
        TargetInfo(
            [], [], MagicMock(), cast(Any, types.SimpleNamespace(load_data=loader))
        ),
    )

    with pytest.raises(KeyError) as error:
        target_for_profile(path)

    assert error.value.args == ("required-field",)


def test_require_torch_module_rejects_missing_torch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ensure torch module inputs fail clearly when torch is unavailable."""
    monkeypatch.setitem(sys.modules, "torch", None)

    with pytest.raises(ConfigurationError, match="torch' package is required"):
        _require_torch_module(object())


def test_require_torch_module_rejects_wrong_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ensure non-Module objects are rejected after torch import succeeds."""
    fake_torch = types.SimpleNamespace(
        nn=types.SimpleNamespace(Module=type("FakeModule", (), {}))
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    with pytest.raises(
        ConfigurationError, match="Model must be a path or torch.nn.Module"
    ):
        _require_torch_module(object())


def test_target_supports_torch_module_missing_target() -> None:
    """Missing targets should report no torch-module support."""
    assert _target_supports_torch_module("missing-target") is False


def test_torch_module_backend_config_missing_target_info(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unknown targets should fall back to default quantization option name."""
    monkeypatch.setattr("mlia.api.get_target", lambda _profile: "missing-target")
    assert _torch_module_backend_config("profile") == (None, "enable_quantization")


def test_validate_module_input_invalid_target_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Target-profile resolution errors should map to ConfigurationError."""
    fake_module_type = type("FakeModule", (), {})
    fake_torch = types.SimpleNamespace(
        nn=types.SimpleNamespace(Module=fake_module_type)
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(
        "mlia.api.get_target", MagicMock(side_effect=ValueError("bad profile"))
    )

    with pytest.raises(ConfigurationError, match="bad profile"):
        _validate_module_input(fake_module_type(), (), False, "bad-profile")


def test_validate_module_input_requires_tuple_example_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Module inputs require tuple example_inputs."""
    fake_module_type = type("FakeModule", (), {})
    fake_torch = types.SimpleNamespace(
        nn=types.SimpleNamespace(Module=fake_module_type)
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    with pytest.raises(ConfigurationError, match="example_inputs must be a tuple"):
        _validate_module_input(fake_module_type(), cast(Any, []), False, "profile")


def test_validate_module_input_requires_example_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Module inputs require example_inputs to be provided."""
    fake_module_type = type("FakeModule", (), {})
    fake_torch = types.SimpleNamespace(
        nn=types.SimpleNamespace(Module=fake_module_type)
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    with pytest.raises(ConfigurationError, match="example_inputs is required"):
        _validate_module_input(fake_module_type(), None, False, "profile")


def test_validate_module_input_rejects_unsupported_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Module inputs should reject targets without declared support."""
    fake_module_type = type("FakeModule", (), {})
    fake_torch = types.SimpleNamespace(
        nn=types.SimpleNamespace(Module=fake_module_type)
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr("mlia.api.get_target", lambda _profile: "unsupported-target")

    with pytest.raises(UnsupportedConfigurationError, match="Unsupported target"):
        _validate_module_input(fake_module_type(), (), False, "profile")


def test_resolve_model_for_run_rejects_non_path_without_module() -> None:
    """Internal path resolution requires a path-like model when no module exists."""
    with pytest.raises(InternalError, match="Expected model path"):
        _resolve_model_for_run(cast(Any, object()), None, None, None, "profile", {})


def test_resolve_model_for_run_requires_output_dir_for_module() -> None:
    """Module export requires an output directory."""
    with pytest.raises(InternalError, match="Output directory is required"):
        _resolve_model_for_run(
            Path("ignored"),
            cast(Any, object()),
            {"example_inputs": (), "enable_quantization": False},
            None,
            "profile",
            {},
        )


def test_resolve_model_for_run_exports_module(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Module inputs should resolve through the PT2 transform request."""
    captured: dict[str, TransformRequest] = {}
    module = cast(Any, object())

    def fake_transform_model(req: TransformRequest) -> Path:
        captured["request"] = req
        output_dir: Path = req.output_dir
        return output_dir / "model.pt2"

    monkeypatch.setattr("mlia.api.transform_model", fake_transform_model)
    monkeypatch.setattr("mlia.api.get_target", lambda _profile: "test-target")
    monkeypatch.setitem(
        target_registry.items,
        "test-target",
        TargetInfo([], [], MagicMock(), MagicMock()),
    )

    assert _resolve_model_for_run(
        module,
        module,
        {
            "example_inputs": (),
            "enable_quantization": False,
        },
        tmp_path,
        "profile",
        {},
    ) == str(tmp_path / "model.pt2")
    assert captured["request"] == TransformRequest(
        model=module,
        output_dir=tmp_path,
        target_format="pt2",
        transform_options={
            "example_inputs": (),
            "enable_quantization": False,
        },
    )


def test_resolve_model_for_run_calls_target_exporter(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Use the target exporter's model path and merge its backend overrides."""
    module = MagicMock()
    options = {"example_inputs": ()}
    exported = tmp_path / "custom.model"
    exporter = MagicMock(return_value=(exported, {"backend": {"quantize": False}}))
    monkeypatch.setattr("mlia.api.get_target", lambda _profile: "test-target")
    monkeypatch.setitem(
        target_registry.items,
        "test-target",
        TargetInfo([], [], MagicMock(), MagicMock(), model_exporter=exporter),
    )
    backend_options = {"backend": {"quantize": True, "verbose": True}}

    result = _resolve_model_for_run(
        module, module, options, tmp_path, "profile", backend_options
    )

    exporter.assert_called_once_with(module, tmp_path, options)
    assert result == str(exported)
    assert backend_options == {"backend": {"quantize": False, "verbose": True}}


def test_normalize_validation_mode_rejects_invalid_values() -> None:
    """Invalid validation inputs should fail fast."""
    with pytest.raises(ConfigurationError, match="validation must be one of"):
        _normalize_validation_mode("bad-mode")
    with pytest.raises(
        ConfigurationError, match="validation must be a ValidationMode or string"
    ):
        _normalize_validation_mode(cast(Any, 123))


def test_run_advisor_sets_module_backend_option_when_quantization_disabled(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Module inputs auto-disable PTQ through backend options when needed."""

    class FakeModule:  # pylint: disable=too-few-public-methods
        pass

    fake_torch = types.SimpleNamespace(nn=types.SimpleNamespace(Module=FakeModule))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr("mlia.api.get_target", lambda _profile: "supported-target")
    monkeypatch.setitem(
        target_registry.items,
        "supported-target",
        TargetInfo(
            supported_backends=["backend-a"],
            default_backends=["backend-a"],
            advisor_factory_func=cast(Any, MagicMock()),
            target_profile_cls=cast(Any, MagicMock()),
            supports_torch_module=True,
            torch_module_backend="backend-a",
            torch_module_quantization_option="enable_quantization",
        ),
    )
    monkeypatch.setattr("mlia.api.validate_backend", lambda _tp, _b: ["backend-a"])
    monkeypatch.setattr(
        "mlia.runtime.session.profile_backends", lambda *_args, **_kwargs: ["backend-a"]
    )
    monkeypatch.setattr(
        "mlia.api._resolve_model_for_run", lambda *_args, **_kwargs: "model.pt2"
    )
    monkeypatch.setattr("mlia.api.collect_validation_errors", lambda _data: [])

    captured: dict[str, object] = {}

    def fake_get_advice(*_args: object, **kwargs: object) -> dict[str, object]:
        captured["backend_options"] = kwargs["backend_options"]
        return _FAKE_OUTPUT

    monkeypatch.setattr("mlia.api.get_advice", fake_get_advice)

    output = run_advisor(
        "compatibility",
        "profile",
        cast(Any, FakeModule()),
        example_inputs=(),
        write_output_files=True,
        output_dir=tmp_path,
    )

    assert output == _FAKE_OUTPUT
    assert captured["backend_options"] == {"backend-a": {"enable_quantization": False}}


@pytest.mark.parametrize("with_runtime", [False, True])
def test_get_advice_updates_context_and_runs_advisor(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    with_runtime: bool,
) -> None:
    """get_advice should resolve the category and run the advisor."""
    advisor = MagicMock()
    context = ExecutionContext(output_dir=tmp_path / "output")
    settings = ApplicationSettings()
    monkeypatch.setattr("mlia.api.get_advisor", lambda *args, **kwargs: advisor)
    monkeypatch.setattr(
        "mlia.api.validate_backend",
        lambda *_args, **_kwargs: ["backend-a"],
    )
    ensure_backends_installed = MagicMock()
    monkeypatch.setattr(
        "mlia.api.ensure_backends_installed",
        ensure_backends_installed,
    )

    execution_profile = None
    validated_configs = []
    if with_runtime:
        from tests.test_runtime_execution import runtime

        definition = runtime(tmp_path, "def run(request): return {}, []\n")
        definition.path.rename(definition.path.with_name("test.runtime.json"))
        monkeypatch.setenv("MLIA_RUNTIME_CATALOG", str(tmp_path))
        monkeypatch.setenv("MLIA_RUNTIME_HOME", str(tmp_path / "installed"))
        monkeypatch.setattr(
            "mlia.api.profile",
            lambda _: types.SimpleNamespace(
                target="test",
                load_profile=lambda name, options: types.SimpleNamespace(
                    target="test", backend_config=options
                ),
            ),
        )
        monkeypatch.setitem(
            target_registry.items,
            "test",
            types.SimpleNamespace(
                runtime_validator=lambda *args: validated_configs.append(args[-1])
            ),
        )
        execution_profile = tmp_path / "conversion.profile.toml"
        execution_profile.write_text(
            'schema_version = 1\nid = "test/hybrid"\n[stages.convert]\n'
            f'operation = "echo"\nruntime = "{definition.name}"\n'
        )

    get_advice(
        "profile",
        "model.tflite",
        {"compatibility"},
        context=context,
        execution_profile=execution_profile,
        backends=["backend-a"],
        backend_options={"backend-a": {"flag": True}},
        settings=settings,
    )

    assert context.advice_category == {AdviceCategory.COMPATIBILITY}
    if with_runtime:
        assert validated_configs[0].backend_config == {"backend-a": {"flag": True}}
    ensure_backends_installed.assert_called_once_with(
        ["backend-a"], accept_eula=False, prompt=None
    )
    advisor.run.assert_called_once()
    assert advisor.run.call_args.args[0] is context
    assert advisor.run.call_args.args[1] is settings


def test_get_advice_creates_context_when_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """get_advice should create an execution context when one is not provided."""
    advisor = MagicMock()
    prompt = MagicMock(return_value="yes")
    captured: dict[str, object] = {}
    default_settings = ApplicationSettings()
    monkeypatch.setattr(
        "mlia.runtime.session.profile_backends",
        lambda _selection, backends, **_kwargs: backends,
    )
    monkeypatch.setattr("mlia.api.ApplicationSettings", lambda: default_settings)
    monkeypatch.setattr(
        "mlia.api.validate_backend",
        lambda *_args, **_kwargs: ["backend-a"],
    )
    ensure_backends_installed = MagicMock()
    monkeypatch.setattr(
        "mlia.api.ensure_backends_installed",
        ensure_backends_installed,
    )

    def fake_get_advisor(
        context: ExecutionContext, *_args: object, **_kwargs: object
    ) -> object:
        captured["context"] = context
        return advisor

    monkeypatch.setattr("mlia.api.get_advisor", fake_get_advisor)

    get_advice(
        "profile", "model.tflite", {"compatibility"}, accept_eula=None, prompt=prompt
    )

    context = cast(ExecutionContext, captured["context"])
    assert context.advice_category == {AdviceCategory.COMPATIBILITY}
    ensure_backends_installed.assert_called_once_with(
        ["backend-a"], accept_eula=None, prompt=prompt
    )
    advisor.run.assert_called_once()
    assert advisor.run.call_args.args[0] is context
    assert advisor.run.call_args.args[1] is default_settings


@pytest.mark.parametrize("with_model", [False, True])
def test_get_advice_routes_profiling_data_to_target_advisor(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    with_model: bool,
) -> None:
    """Measured input should use normal backend selection and advisor execution."""
    advisor = MagicMock()
    get_advisor_mock = MagicMock(return_value=advisor)
    validate_backend_mock = MagicMock(return_value=["profiler"])
    monkeypatch.setattr("mlia.api.get_advisor", get_advisor_mock)
    monkeypatch.setattr("mlia.api.validate_backend", validate_backend_mock)
    monkeypatch.setattr("mlia.api.ensure_backends_installed", MagicMock())

    profiling_data = tmp_path / "profile.json"
    profiling_data.write_text("{}", encoding="utf-8")

    model = tmp_path / "model.vgf" if with_model else None
    if model:
        model.touch()

    get_advice(
        "profile",
        model,
        {"performance"},
        profiling_data=profiling_data,
    )

    validate_backend_mock.assert_called_once_with("profile", None, profiling_data=True)
    get_advisor_mock.assert_called_once()
    assert isinstance(get_advisor_mock.call_args.args[0], ExecutionContext)
    assert get_advisor_mock.call_args.args[1:] == ("profile", model)
    assert get_advisor_mock.call_args.kwargs["backends"] == ["profiler"]
    assert get_advisor_mock.call_args.kwargs["profiling_data"] == [profiling_data]
    advisor.run.assert_called_once()


def test_get_advice_rejects_missing_profiling_data_path(tmp_path: Path) -> None:
    """A profiling data path must identify an existing file or directory."""
    missing = tmp_path / "missing-profile.json"

    with pytest.raises(ConfigurationError, match="does not exist"):
        get_advice("profile", None, {"performance"}, profiling_data=missing)


def test_get_advice_requires_model_or_profiling_data() -> None:
    """An analysis request without either input should fail immediately."""
    with pytest.raises(ConfigurationError, match="model or profiling data"):
        get_advice("profile", None, {"performance"})


def test_get_advisor_resolves_optimization_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """get_advisor should normalize optimization profiles before factory dispatch."""
    context = ExecutionContext()
    factory = MagicMock(return_value="advisor")
    monkeypatch.setattr(
        "mlia.api.get_optimization_profile",
        lambda value: {"name": value, "resolved": True},
    )
    monkeypatch.setattr(
        "mlia.api.profile",
        lambda _target_profile: types.SimpleNamespace(target="target-a"),
    )
    monkeypatch.setitem(
        target_registry.items,
        "target-a",
        TargetInfo(
            supported_backends=[],
            default_backends=[],
            advisor_factory_func=factory,
            target_profile_cls=cast(Any, MagicMock()),
        ),
    )

    assert (
        get_advisor(
            context,
            "profile-a",
            "model.tflite",
            optimization_profile="opt-a",
        )
        == "advisor"
    )
    factory.assert_called_once_with(
        context,
        "profile-a",
        "model.tflite",
        optimization_profile={"name": "opt-a", "resolved": True},
    )


def test_run_advisor_closes_configured_logging_when_logs_dir_provided(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    test_tflite_model: Path,
) -> None:
    """Providing logs_dir should configure and release API file logging."""
    setup_logging = MagicMock()
    close_handlers = MagicMock()
    _patch_common_run_advisor_dependencies(monkeypatch)
    monkeypatch.setattr("mlia.api.get_advice", lambda *args, **kwargs: _FAKE_OUTPUT)
    monkeypatch.setattr("mlia.api.collect_validation_errors", lambda _data: [])
    monkeypatch.setattr("mlia.api.setup_logging", setup_logging)
    monkeypatch.setattr("mlia.api.close_configured_handlers", close_handlers)

    run_advisor(
        "compatibility",
        "tosa",
        test_tflite_model,
        logs_dir=tmp_path / "logs",
    )

    setup_logging.assert_called_once_with(
        tmp_path / "logs",
        verbose=False,
        output_format="json",
        cli_mode=False,
    )
    close_handlers.assert_called_once_with()


def test_run_advisor_closes_configured_logging_after_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    test_tflite_model: Path,
) -> None:
    """API-owned logging should be released when analysis raises."""
    setup_logging = MagicMock()
    close_handlers = MagicMock()
    _patch_common_run_advisor_dependencies(monkeypatch)
    monkeypatch.setattr(
        "mlia.api.get_advice",
        MagicMock(side_effect=RuntimeError("analysis failed")),
    )
    monkeypatch.setattr("mlia.api.setup_logging", setup_logging)
    monkeypatch.setattr("mlia.api.close_configured_handlers", close_handlers)

    with pytest.raises(RuntimeError, match="analysis failed"):
        run_advisor(
            "compatibility",
            "tosa",
            test_tflite_model,
            logs_dir=tmp_path / "logs",
        )

    setup_logging.assert_called_once_with(
        tmp_path / "logs",
        verbose=False,
        output_format="json",
        cli_mode=False,
    )
    close_handlers.assert_called_once_with()


def test_run_advisor_preserves_caller_logging_without_logs_dir(
    monkeypatch: pytest.MonkeyPatch,
    test_tflite_model: Path,
) -> None:
    """API calls without logs_dir should not change caller-owned logging."""
    setup_logging = MagicMock()
    close_handlers = MagicMock()
    _patch_common_run_advisor_dependencies(monkeypatch)
    monkeypatch.setattr("mlia.api.get_advice", lambda *args, **kwargs: _FAKE_OUTPUT)
    monkeypatch.setattr("mlia.api.collect_validation_errors", lambda _data: [])
    monkeypatch.setattr("mlia.api.setup_logging", setup_logging)
    monkeypatch.setattr("mlia.api.close_configured_handlers", close_handlers)

    run_advisor("compatibility", "tosa", test_tflite_model)

    setup_logging.assert_not_called()
    close_handlers.assert_not_called()


def test_run_advisor_releases_log_file_after_return(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    test_tflite_model: Path,
) -> None:
    """The API log file should be removable immediately after a run."""
    _patch_common_run_advisor_dependencies(monkeypatch)
    monkeypatch.setattr("mlia.api.get_advice", lambda *args, **kwargs: _FAKE_OUTPUT)
    monkeypatch.setattr("mlia.api.collect_validation_errors", lambda _data: [])
    logs_dir = tmp_path / "logs"

    run_advisor(
        "compatibility",
        "tosa",
        test_tflite_model,
        logs_dir=logs_dir,
    )

    log_file = logs_dir / "mlia.log"
    log_file.unlink()
    assert not log_file.exists()


def test_run_advisor_logs_boundary_notice_without_stderr(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    test_tflite_model: Path,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """API-owned file logging does not expose boundary notices on stderr."""

    def fake_get_advice(*_args: object, **_kwargs: object) -> dict[str, object]:
        log_boundary_action(logging.getLogger("mlia.api"), "runtime boundary")
        return _FAKE_OUTPUT

    _patch_common_run_advisor_dependencies(monkeypatch)
    monkeypatch.setattr("mlia.api.get_advice", fake_get_advice)
    monkeypatch.setattr("mlia.api.collect_validation_errors", lambda _data: [])
    logs_dir = tmp_path / "logs"

    run_advisor(
        "compatibility",
        "tosa",
        test_tflite_model,
        logs_dir=logs_dir,
    )

    captured = capfd.readouterr()
    assert captured.out == ""
    assert captured.err == ""
    assert "runtime boundary" in (logs_dir / "mlia.log").read_text(encoding="utf-8")


def test_capture_external_output_ignores_unsupported_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Capture helper should ignore streams that cannot be redirected."""
    calls: list[object] = []

    @contextmanager
    def fake_process_raw_output(_consumer: object, output: object) -> Iterator[None]:
        calls.append(output)
        if len(calls) == 1:
            raise io.UnsupportedOperation("unsupported")
        yield

    monkeypatch.setattr("mlia.api.process_raw_output", fake_process_raw_output)

    with _capture_external_output():
        pass

    assert len(calls) == 2


def test_capture_external_output_ignores_none_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Capture helper should skip missing stdio streams safely."""
    calls: list[object] = []

    @contextmanager
    def fake_process_raw_output(_consumer: object, output: object) -> Iterator[None]:
        calls.append(output)
        yield

    monkeypatch.setattr("mlia.api.process_raw_output", fake_process_raw_output)
    monkeypatch.setattr(sys, "__stdout__", None)
    monkeypatch.setattr(sys, "__stderr__", cast(Any, object()))

    with _capture_external_output():
        pass

    assert calls == [sys.__stderr__]


@pytest.mark.parametrize("error", [AttributeError("missing"), ValueError("closed")])
def test_capture_external_output_ignores_non_redirectable_stream_errors(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    """Capture helper should skip streams that cannot expose a file descriptor."""
    calls: list[object] = []

    @contextmanager
    def fake_process_raw_output(_consumer: object, output: object) -> Iterator[None]:
        calls.append(output)
        if len(calls) == 1:
            raise error
        yield

    monkeypatch.setattr("mlia.api.process_raw_output", fake_process_raw_output)

    with _capture_external_output():
        pass

    assert len(calls) == 2


def test_capture_external_output_reroutes_lines_to_logger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Captured lines should be logged through mlia.api."""
    logger = MagicMock()

    @contextmanager
    def fake_process_raw_output(consumer: Any, _output: object) -> Iterator[None]:
        consumer("captured line\n")
        yield

    monkeypatch.setattr("mlia.api.process_raw_output", fake_process_raw_output)
    monkeypatch.setattr("mlia.api.logger", logger)

    with _capture_external_output():
        pass

    logger.debug.assert_called()


def test_override_model_name_for_module_non_dict_model_is_ignored() -> None:
    """Model-name override should skip malformed payloads safely."""
    from mlia.api import _override_model_name_for_module

    output: dict[str, object] = {"model": "not-a-dict"}
    _override_model_name_for_module(output, cast(Any, object()))
    assert output == {"model": "not-a-dict"}


def test_override_model_name_for_module_sets_module_name() -> None:
    """Model-name override should use the module class name."""
    from mlia.api import _override_model_name_for_module

    class DemoModule:  # pylint: disable=too-few-public-methods
        pass

    output: dict[str, object] = {"model": {}}
    _override_model_name_for_module(output, cast(Any, DemoModule()))

    model = cast(dict[str, str], output["model"])
    assert model["name"] == "DemoModule"


def test_validate_deprecated_backends_uses_default_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deprecated backends without a custom message should use the default text."""
    monkeypatch.setitem(
        backend_registry.items,
        "legacy-default",
        BackendConfiguration(
            supported_advice=[],
            supported_systems=None,
            backend_type=BackendType.BUILTIN,
            installation=None,
            is_deprecated=True,
            deprecated_message=None,
        ),
    )

    with pytest.raises(FunctionalityNotSupportedError, match="Backend is deprecated"):
        _validate_deprecated_backends(
            ["legacy-default"], {AdviceCategory.COMPATIBILITY}
        )


def test_raise_if_deprecated_output_missing_multiple_backends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multiple deprecated backends should produce the combined error."""
    monkeypatch.setitem(
        backend_registry.items,
        "legacy-a",
        BackendConfiguration(
            supported_advice=[AdviceCategory.COMPATIBILITY],
            supported_systems=None,
            backend_type=BackendType.BUILTIN,
            installation=None,
            is_deprecated=True,
        ),
    )
    monkeypatch.setitem(
        backend_registry.items,
        "legacy-b",
        BackendConfiguration(
            supported_advice=[AdviceCategory.COMPATIBILITY],
            supported_systems=None,
            backend_type=BackendType.BUILTIN,
            installation=None,
            is_deprecated=True,
        ),
    )

    with pytest.raises(FunctionalityNotSupportedError, match="legacy-a, legacy-b"):
        _raise_if_deprecated_output_missing(["legacy-a", "legacy-b"], "profile")


def test_list_targets_success_with_mocked_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Discovery should build supported_advice entries in configured order."""
    monkeypatch.setattr(
        "mlia.api.profiles_by_target", lambda: {"target-a": ["profile-a"]}
    )
    monkeypatch.setattr(target_registry, "names", lambda: ["target-a"])
    monkeypatch.setattr(target_registry, "pretty_name", lambda _name: "Pretty Target")
    monkeypatch.setattr(
        target_registry,
        "items",
        {
            "target-a": TargetInfo(
                supported_backends=["backend-a", "backend-b"],
                default_backends=["backend-a"],
                advisor_factory_func=MagicMock(),
                target_profile_cls=MagicMock(),
            )
        },
    )
    monkeypatch.setattr(
        backend_registry,
        "items",
        {
            "backend-a": BackendConfiguration(
                supported_advice=[AdviceCategory.COMPATIBILITY],
                supported_systems=None,
                backend_type=BackendType.BUILTIN,
                installation=None,
            ),
            "backend-b": BackendConfiguration(
                supported_advice=[AdviceCategory.OPTIMIZATION],
                supported_systems=None,
                backend_type=BackendType.BUILTIN,
                installation=None,
                supports_estimation=False,
                supports_profiling_data=True,
                selectable=False,
            ),
        },
    )
    monkeypatch.setattr(backend_registry, "pretty_name", lambda name: f"Pretty {name}")
    monkeypatch.setattr(
        "mlia.api.target_supported_advice",
        lambda _target: [AdviceCategory.OPTIMIZATION, AdviceCategory.COMPATIBILITY],
    )
    monkeypatch.setattr(
        "mlia.api.target_supported_backends",
        lambda _target: ["backend-b", "backend-a"],
    )

    assert list_targets() == [
        {
            "target": "target-a",
            "pretty_name": "Pretty Target",
            "profiles": ["profile-a"],
            "backends": [
                {
                    "name": "backend-a",
                    "pretty_name": "Pretty backend-a",
                    "default": True,
                    "selectable": True,
                    "capabilities": {
                        "estimation": ["compatibility"],
                        "profiling": [],
                    },
                },
                {
                    "name": "backend-b",
                    "pretty_name": "Pretty backend-b",
                    "default": False,
                    "selectable": False,
                    "capabilities": {
                        "estimation": [],
                        "profiling": ["optimization"],
                    },
                },
            ],
            "supported_backends": ["backend-a", "backend-b"],
            "supported_advice": ["compatibility", "optimization"],
        }
    ]


def test_list_backends_skips_non_selectable_entries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-selectable or advice-less backends should be omitted."""
    monkeypatch.setattr(
        "mlia.api.get_installation_manager", lambda noninteractive=True: MagicMock()
    )
    monkeypatch.setattr(
        backend_registry,
        "items",
        {
            "hidden": BackendConfiguration(
                supported_advice=[AdviceCategory.COMPATIBILITY],
                supported_systems=None,
                backend_type=BackendType.BUILTIN,
                installation=None,
                selectable=False,
            ),
            "empty": BackendConfiguration(
                supported_advice=[],
                supported_systems=None,
                backend_type=BackendType.BUILTIN,
                installation=None,
            ),
        },
    )

    assert list_backends() == []


def test_list_backends_covers_builtin_and_installation_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Discovery should cover builtin and installation-backed backends."""

    class FakeInstallation:  # pylint: disable=too-few-public-methods
        already_installed = False
        could_be_installed = True

    monkeypatch.setattr(
        "mlia.api.get_installation_manager", lambda noninteractive=True: MagicMock()
    )
    monkeypatch.setattr(
        backend_registry,
        "items",
        {
            "builtin": BackendConfiguration(
                supported_advice=[AdviceCategory.COMPATIBILITY],
                supported_systems=None,
                backend_type=BackendType.BUILTIN,
                installation=None,
            ),
            "installable": BackendConfiguration(
                supported_advice=[AdviceCategory.COMPATIBILITY],
                supported_systems=None,
                backend_type=BackendType.CUSTOM,
                installation=cast(Any, FakeInstallation()),
            ),
        },
    )
    assert list_backends() == [
        {
            "name": "builtin",
            "installed": True,
            "could_be_installed": True,
        },
        {
            "name": "installable",
            "installed": False,
            "could_be_installed": True,
        },
    ]


def test_list_backend_options_type_name_variants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Backend option discovery should map common Python types correctly."""
    monkeypatch.setattr(
        "mlia.api.discover_backend_option_specs",
        lambda: [
            {
                "module": "a",
                "backend": "backend-a",
                "config_key": "path",
                "click_option": click.Option(
                    ["--backend-a.path", "path"],
                    type=click.Path(path_type=Path),
                    help="path help",
                ),
            },
            {
                "module": "a",
                "backend": "backend-a",
                "config_key": "flag",
                "click_option": click.Option(
                    ["--backend-a.flag", "flag"],
                    type=bool,
                    help="flag help",
                ),
            },
            {
                "module": "a",
                "backend": "backend-a",
                "config_key": "ratio",
                "click_option": click.Option(
                    ["--backend-a.ratio", "ratio"],
                    type=float,
                    help="ratio help",
                ),
            },
            {
                "module": "a",
                "backend": "backend-a",
                "config_key": "name",
                "click_option": click.Option(
                    ["--backend-a.name", "name"],
                    type=str,
                    help="name help",
                ),
            },
            {
                "module": "a",
                "backend": "backend-a",
                "config_key": "fallback",
                "click_option": click.Option(
                    ["--backend-a.fallback", "fallback"],
                    type=str,
                    help="fallback help",
                ),
            },
            {
                "module": "a",
                "backend": "backend-a",
                "config_key": "custom",
                "click_option": click.Option(
                    ["--backend-a.custom", "custom"],
                    type=click.Choice(["custom"]),
                    help="custom help",
                ),
            },
        ],
    )
    monkeypatch.setattr(
        backend_registry,
        "items",
        {
            "backend-a": BackendConfiguration(
                supported_advice=[AdviceCategory.COMPATIBILITY],
                supported_systems=None,
                backend_type=BackendType.BUILTIN,
                installation=None,
            )
        },
    )

    options = list_backend_options()
    assert options == [
        {
            "backend": "backend-a",
            "options": [
                {"config_key": "path", "type": "path", "description": "path help"},
                {"config_key": "flag", "type": "bool", "description": "flag help"},
                {"config_key": "ratio", "type": "float", "description": "ratio help"},
                {"config_key": "name", "type": "str", "description": "name help"},
                {
                    "config_key": "fallback",
                    "type": "str",
                    "description": "fallback help",
                },
                {
                    "config_key": "custom",
                    "type": "choice",
                    "description": "custom help",
                },
            ],
        }
    ]


def test_validate_backend_options_accepts_known_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Known backend-option keys should validate successfully."""
    monkeypatch.setattr(
        "mlia.api.list_backend_options",
        lambda: [{"backend": "backend-a", "options": [{"config_key": "known"}]}],
    )

    _validate_backend_options({"backend-a": {"known": "value"}})


def test_get_advice_exports_live_model_before_profile_selection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The lower-level API also exports live input before selecting file handoffs."""
    model = MagicMock()
    exported = str(tmp_path / "model.pt2")
    export = MagicMock(return_value=exported)
    selection = MagicMock(return_value=None)
    advisor = MagicMock()
    monkeypatch.setattr(
        "mlia.api._validate_module_input",
        lambda *_: (model, {"enable_quantization": False}),
    )
    monkeypatch.setattr(
        "mlia.api._torch_module_backend_config", lambda *_: ("backend", "quantize")
    )
    monkeypatch.setattr("mlia.api._resolve_model_for_run", export)
    monkeypatch.setattr("mlia.api.validate_backend", lambda *_: ["backend"])
    monkeypatch.setattr("mlia.api.ensure_backends_installed", MagicMock())
    monkeypatch.setattr("mlia.api.get_advisor", advisor)
    monkeypatch.setattr("mlia.runtime.session.select_profile", selection)
    options = {"backend": {"quantize": True, "other": 42}}
    get_advice(
        "profile",
        model,
        {"performance"},
        backends=["backend"],
        example_inputs=(),
        backend_options=options,
    )
    assert options["backend"]["quantize"] is True
    assert advisor.call_args.kwargs["backend_options"] == {
        "backend": {"quantize": False, "other": 42}
    }
    export.assert_called_once()
    selection.assert_called_once_with(None, ["backend"], exported)
    assert advisor.call_args.args[2] == exported


def test_run_advisor_selects_backends_after_live_export(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """File-format defaults must see the exported model rather than the live object."""
    model = MagicMock()
    exported = str(tmp_path / "model.pt2")
    monkeypatch.setattr("mlia.api._validate_module_input", lambda *_: (model, {}))
    monkeypatch.setattr(
        "mlia.api._resolve_model_for_run", MagicMock(return_value=exported)
    )

    def choose(_profile: object, requested: object, **kwargs: object) -> list[str]:
        assert kwargs["model"] == exported
        assert requested is None
        return ["pt2-backend"]

    monkeypatch.setattr("mlia.runtime.session.profile_backends", choose)
    monkeypatch.setattr("mlia.api.validate_backend", lambda _target, backends: backends)
    advice = MagicMock(return_value=_FAKE_OUTPUT)
    monkeypatch.setattr("mlia.api.get_advice", advice)
    run_advisor("performance", "profile", model, example_inputs=(), validation="off")
    assert advice.call_args.kwargs["backends"] == ["pt2-backend"]
