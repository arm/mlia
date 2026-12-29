# SPDX-FileCopyrightText: Copyright 2022-2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Tests for cli.commands module."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

import mlia.api
import mlia.cli.commands as cli_commands


def test_backend_command_action_uninstall(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test `mlia backend uninstall` command helper."""
    uninstall_backends = MagicMock()

    monkeypatch.setattr(mlia.api, "uninstall_backends", uninstall_backends)
    monkeypatch.setattr(cli_commands, "setup_logging", MagicMock())

    cli_commands.backend_uninstall(["backend_name"])

    uninstall_backends.assert_called_once_with(["backend_name"])


@pytest.mark.parametrize("in_process", [False, True])
@pytest.mark.parametrize(
    "accept_eula, noninteractive, force, backend_name, expected_accept_eula",
    [
        pytest.param(False, False, False, "backend_name", False, id="default"),
        pytest.param(True, False, False, "backend_name", True, id="accept-eula"),
        pytest.param(True, True, True, "BACKEND_NAME", True, id="all-flags"),
    ],
)
def test_backend_command_action_install(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    accept_eula: bool,
    noninteractive: bool,
    force: bool,
    backend_name: str,
    expected_accept_eula: bool,
    in_process: bool,
) -> None:
    """Test `mlia backend install` command helper."""
    install_backends = MagicMock()

    monkeypatch.setattr(mlia.api, "install_backends", install_backends)
    monkeypatch.setattr(cli_commands, "setup_logging", MagicMock())

    path = None if in_process else tmp_path
    force = force and not in_process
    cli_commands.backend_install(
        names=[backend_name],
        path=path,
        in_process=in_process,
        accept_eula=accept_eula,
        noninteractive=noninteractive,
        force=force,
    )

    confirm = install_backends.call_args.kwargs["confirm_package_changes"]
    if in_process and not noninteractive:
        prompt = MagicMock(return_value=False)
        monkeypatch.setattr("typer.confirm", prompt)
        assert confirm({"numpy": ("2.5.5", "2.1.3")}) is False
        prompt.assert_called_once_with("Apply these changes?", default=False)
    else:
        assert confirm is None
    install_backends.assert_called_once_with(
        confirm_package_changes=confirm,
        names=[backend_name],
        path=path,
        in_process=in_process,
        accept_eula=expected_accept_eula,
        noninteractive=noninteractive,
        force=force,
    )
