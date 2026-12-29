# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Small installable provider for exercising the CLI and Python API."""

from pathlib import Path
from typing import Any

from mlia.backend.config import BackendConfiguration, BackendType
from mlia.core import output_schema as schema
from mlia.core.advisor import InferenceAdvisor
from mlia.core.common import AdviceCategory
from mlia.core.context import Context
from mlia.core.performance import MeasuredPerformanceMetrics, PerformanceObservations
from mlia.core.workflow import WorkflowExecutor
from mlia.runtime.catalog import ExecutionProfile
from mlia.runtime.session import invoke
from mlia.target.config import TargetInfo, TargetProfile


class Backend:
    """Expose the echo operation through a backend alias."""

    plugin_interface_version = "0.0.2"

    @staticmethod
    def register(registry: Any) -> None:
        """Register a provider with no frontend installation logic."""
        registry.register(
            "managed-tool",
            BackendConfiguration(
                supported_advice=[AdviceCategory.PERFORMANCE],
                supported_systems=None,
                backend_type=BackendType.CUSTOM,
                installation=None,
                runtime_operation="echo",
            ),
        )


class Profile(TargetProfile):
    """Use the standard target profile fields."""

    def verify(self) -> None:
        """Check the target name."""
        super().verify()


class Advisor(InferenceAdvisor):
    """Report the adapter's observations through the standard output format."""

    def __init__(self, context: Any, profile: str, model: object, **kwargs: Any):
        """Accept the standard advisor factory arguments."""
        self.model = model

    @classmethod
    def name(cls) -> str:
        """Identify this provider."""
        return "echo"

    def configure(self, context: Context) -> WorkflowExecutor:
        """Bind the input to the echo workflow."""
        return Echo(self.model)


class Echo(WorkflowExecutor):
    """Forward the request to the selected adapter."""

    def __init__(self, model: object) -> None:
        """Keep the input selected by the advisor."""
        self.model = model

    def run(self) -> dict[str, Any]:
        """Use a real file for file inputs and pass live inputs only via the session."""
        path = Path(self.model) if isinstance(self.model, str) else None
        result = invoke("echo", {"model": str(path) if path else None})
        metrics = MeasuredPerformanceMetrics(
            [PerformanceObservations()], extensions={"echo": result["payload"]}
        )
        output: dict[str, Any] = metrics.to_standardized_output(
            path or Path(__file__),
            target=schema.Target(
                "echo", "echo", [schema.Component(schema.ComponentType.CPU, "test")], {}
            ),
            backend=schema.Backend("managed-tool", "managed-tool", "1", {}),
        )
        return output


def validate(profile: ExecutionProfile, *_: object) -> None:
    """Require a profile binding for this operation."""
    assert profile.stages["estimate"][0] == "echo"


class Target:
    """Accept both file and live inputs."""

    plugin_interface_version = "0.0.2"

    @staticmethod
    def register(registry: Any) -> None:
        """Register the test advisor as a target plugin."""
        registry.register(
            "echo",
            TargetInfo(
                supported_backends=["managed-tool"],
                default_backends=["managed-tool"],
                advisor_factory_func=Advisor,
                target_profile_cls=Profile,
                accepts_live_module=True,
                runtime_validator=validate,
            ),
        )
