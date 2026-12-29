# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Exercise in-process installation in disposable virtual environments."""

import json
import os
import platform
import select
import subprocess
import venv
from importlib.metadata import distributions
from importlib.util import find_spec
from pathlib import Path
from textwrap import dedent

import pytest
from uv import find_uv_bin

import mlia
from tests.test_runtime_execution import runtime, supplied_wheel, wheel_file

CLI = ("-m", "mlia.cli.main")
INSTALL = (*CLI, "backend", "install", "managed-tool", "--in-process")
WORKER = """import ctypes, fcntl, logging, os, sys
from pathlib import Path

def run(req):
    ctypes.CDLL(None).printf(b"buffered provider stdout")
    sys.__stdout__.write("original provider stdout")
    sys.__stderr__.write("original provider stderr")
    path = req["payload"]["model"]
    if path and Path(path).read_text() == "exit":
        sys.exit("provider exited")
    if path and Path(path).read_text() == "interrupt":
        raise KeyboardInterrupt
    logging.basicConfig()
    logging.warning("provider log entry")
    print("provider stdout")
    print("provider stderr", file=sys.stderr)
    os.write(1, b"native stdout")
    os.write(2, b"native stderr")
    with (Path(sys.prefix) / ".mlia-install.lock").open("r") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            raise RuntimeError("execution did not exclude installation")
    return {"pid": os.getpid(), "identity": id(req.get("live_input")),
            "examples": id(req.get("example_inputs")),
            "text": Path(path).read_text() if path else None}, []
"""


class Environment:
    """Run an actual Python interpreter with its own writable site-packages."""

    def __init__(self, root: Path):
        self.root = root
        prefix = root / "venv"
        venv.create(prefix, symlinks=True, with_pip=False)
        self.python = prefix / "bin/python"
        self.site = next(prefix.glob("lib/python*/site-packages"))
        # Share the Core under test and its dependencies without downloading them.
        paths = [
            Path(mlia.__file__).parents[1],
            *(d.locate_file("") for d in distributions()),
        ]
        (self.site / "test-dependencies.pth").write_text(
            "\n".join(dict.fromkeys(map(str, paths)))
        )
        self.env = dict(
            os.environ,
            VIRTUAL_ENV=str(prefix),
            UV_OFFLINE="1",
            UV_CACHE_DIR=str(root / "uv-cache"),
            MLIA_RUNTIME_HOME=str(root / "managed"),
            MLIA_RUNTIME_CATALOG=str(root / "catalog"),
        )
        self.env.pop("MLIA_EXECUTION_PROFILE", None)
        self.env.pop("PYTHONPATH", None)

    def install(self, *packages: str) -> None:
        """Install test wheels from the local directory without network access."""
        subprocess.run(
            [
                find_uv_bin(),
                "pip",
                "install",
                "--python",
                self.python,
                "--no-index",
                "--find-links",
                self.root,
                "--no-deps",
                *packages,
            ],
            env=self.env,
            check=True,
        )

    def run(
        self, *args: str, error: str | None = None
    ) -> subprocess.CompletedProcess[str]:
        """Run the caller or CLI in the test environment."""
        result = subprocess.run(
            [self.python, *args],
            cwd=self.root,
            env=self.env,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=90,
        )
        output = result.stdout + result.stderr
        if error:
            assert result.returncode and error in output, output
        else:
            assert result.returncode == 0, output
        return result

    def script(self, source: str) -> str:
        """Execute a caller script with assertions in the caller's process."""
        result = self.run("-c", dedent(source))
        return result.stdout + result.stderr


@pytest.fixture
def caller(tmp_path: Path) -> Environment:
    """Install a frontend plugin and publish a default runtime catalog."""
    env = Environment(tmp_path)
    plugin = Path(__file__).parent / "utils/runtime_provider.py"
    wheel_file(
        tmp_path,
        "test_frontend",
        "1",
        {
            "echo_plugin.py": plugin.read_text(),
            "mlia/resources/target_profiles/echo.toml": 'target = "echo"\n',
            "mlia/resources/runtimes/echo.profile.toml": """schema_version = 1
id = "test/echo"
backend = "managed-tool"
default = true
inputs = ["vgf", "live", "module"]
[stages.estimate]
operation = "echo"
runtime = "test/echo/public@1"
""",
            "test_frontend-1.dist-info/entry_points.txt": (
                "[mlia.plugin.backend]\necho = echo_plugin:Backend\n"
                "[mlia.plugin.target]\necho = echo_plugin:Target\n"
            ),
        },
        ("mlia",),
    )
    env.install("test-frontend")
    (tmp_path / "model.vgf").write_text("hello")
    catalog = tmp_path / "catalog"
    catalog.mkdir()
    definition = runtime(catalog, WORKER)
    definition.data.update(
        in_process=True,
        python=platform.python_version(),
        license={"wheel": definition.data["wheels"][0]["source"], "path": "EULA.txt"},
    )
    definition.path.write_text(json.dumps(definition.data))
    definition.path.rename(definition.path.with_name("definition.runtime.json"))
    return env


def test_explicit_install(caller: Environment) -> None:
    """Install via the public API and preserve the exact caller-owned object."""
    caller.script("""
        import os
        import pytest
        import mlia
        from mlia.api import get_advice
        from mlia.runtime.catalog import LiveInput

        with pytest.raises(ValueError, match="Live input cannot be None"):
            LiveInput("live", None)

        model = object()
        def analyze():
            return get_advice("echo", LiveInput("live", model), {"performance"})

        with pytest.raises(mlia.ConfigurationError, match="--in-process"):
            analyze()
        mlia.install_backends(["managed-tool"], in_process=True, accept_eula=True)
        result = analyze()["extensions"]["echo"]
        assert result["pid"] == os.getpid()
        assert result["identity"] == id(model), "Adapter received a different object"
    """)
    request = next((caller.root / "mlia-output").rglob("request.json"))
    assert "live_input" not in json.loads(request.read_text())
    assert not (caller.root / "managed").exists()


def test_changed_wheel(caller: Environment) -> None:
    """Swap a valid wheel while the real CLI waits for licence acceptance."""
    with subprocess.Popen(
        [caller.python, *INSTALL],
        cwd=caller.root,
        env=caller.env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ) as process:
        assert process.stdout is not None
        prompt = b""
        while b"Full test license" not in prompt:
            if not select.select([process.stdout], [], [], 15)[0]:
                process.kill()
                pytest.fail("Timed out waiting for the licence")
            chunk = os.read(process.stdout.fileno(), 4096)
            assert chunk, prompt
            prompt += chunk
        wheel_file(
            caller.root / "catalog/public",
            "test_worker",
            "1",
            {
                "worker.py": "def run(req): return {}, []",
                "EULA.txt": "Full test license",
            },
        )
        output, _ = process.communicate("yes\n", timeout=30)
    assert process.returncode and "hash mismatch" in output, output
    assert not (caller.site / "worker.py").exists()


def test_cli_install(caller: Environment) -> None:
    """Reuse a CLI installation from a separate invocation of the public API."""
    caller.run(*INSTALL, "--noninteractive", error="EULA")
    existing = caller.site / "worker.py"
    existing.write_text("existing")
    caller.run(*INSTALL, "--accept-eula", error="worker.py")
    assert existing.read_text() == "existing"
    existing.unlink()
    installed = caller.run(*INSTALL, "--accept-eula")
    assert "Installing in-process runtimes" in installed.stdout
    report = caller.run(
        *CLI, "check", "model.vgf", "-t", "echo", "--performance", "--json"
    )
    assert "Executing in-process runtime" in report.stderr
    assert json.loads(report.stdout)["extensions"]["echo"]["text"] == "hello"
    output = caller.script("""
        import ctypes
        import logging
        import os
        import sys
        from pathlib import Path
        import pytest
        import mlia

        model = Path("model.vgf")
        def analyze():
            return mlia.run_advisor("performance", "echo", model,
                                   write_output_files=True, output_dir="reports")

        mlia.install_backends(["managed-tool"], in_process=True, noninteractive=True)
        ctypes.CDLL(None).printf(b"buffered caller stdout")
        sys.__stdout__.write("original caller stdout")
        result = analyze()["extensions"]["echo"]
        assert result["pid"] == os.getpid()
        assert result["text"] == "hello"
        logging.warning("caller after analysis")
        model.write_text("exit")
        with pytest.raises(mlia.ConfigurationError, match="provider exited"):
            mlia.run_advisor("performance", "echo", model)
        model.write_text("interrupt")
        with pytest.raises(KeyboardInterrupt):
            mlia.run_advisor("performance", "echo", model)
        logging.warning("caller after interrupt")
    """)
    assert "Logging error" not in output
    assert "buffered caller stdout" in output
    assert "original caller stdout" in output
    assert "WARNING:root:caller after analysis" in output
    assert "WARNING:root:caller after interrupt" in output
    request = next((caller.root / "reports").rglob("request.json"))
    log = request.with_name("worker.log").read_text()
    assert "buffered caller stdout" not in log
    assert "original caller stdout" not in log
    for message in (
        "provider log entry",
        "provider stdout",
        "provider stderr",
        "native stdout",
        "native stderr",
        "buffered provider stdout",
        "original provider stdout",
        "original provider stderr",
    ):
        assert message in log and message not in output
    plan = next((caller.root / "reports").rglob("execution-plan.json"))
    assert json.loads(plan.read_text())["stages"][0]["mode"] == "in-process"
    assert not (caller.root / "managed").exists()
    next(caller.site.parents[2].rglob("ready.json")).write_text("{}")
    caller.run(*INSTALL, "--noninteractive", error="stale")


@pytest.mark.skipif(find_spec("torch") is None, reason="requires optional PyTorch")
def test_live_module(caller: Environment) -> None:
    """Use the public live-model API when the optional framework is installed."""
    caller.script("""
        import os
        import mlia
        import torch

        mlia.install_backends(["managed-tool"], in_process=True, accept_eula=True)
        model = torch.nn.Identity()
        examples = (torch.ones(1),)
        result = mlia.run_advisor("performance", "echo", model,
                                  example_inputs=examples)
        assert result["model"]["name"] == "Identity", result["model"]
        observed = result["extensions"]["echo"]
        assert observed["pid"] == os.getpid()
        assert observed["identity"] == id(model)
        assert observed["examples"] == id(examples)
    """)


@pytest.mark.parametrize(("old", "failing"), [("3", "worker"), ("1", "consumer")])
def test_review_changes(caller: Environment, old: str, failing: str) -> None:
    """Replace a shared dependency only after consent and both validations."""
    root = caller.root
    catalog = root / "catalog"
    validator = """import os
def run(req): return {}, []
def validate_runtime(req):
    import shared
    if os.getenv("FAIL_RUNTIME") == __name__:
        raise RuntimeError("handshake failed")
"""
    wheel_file(
        root, "shared_lib", old, {"shared.py": f"version = {old}", "obsolete.py": ""}
    )
    wheel_file(root, "consumer", "1", {"consumer.py": validator}, ("shared-lib>=1",))
    caller.install("consumer", "shared-lib")
    other = runtime(catalog, "", "other")
    other.data.update(
        package="consumer==1",
        in_process=True,
        wheels=[],
        python=platform.python_version(),
    )
    other.data["operations"]["echo"]["entrypoint"] = "consumer:run"
    other.path.with_name("other.runtime.json").write_text(json.dumps(other.data))
    caller.run(*CLI, "backend", "install", other.name, "--in-process")

    manifest = catalog / "public/definition.runtime.json"
    data = json.loads(manifest.read_text())
    worker = wheel_file(
        manifest.parent,
        "test_worker",
        "1",
        {
            "worker.py": validator,
            "EULA.txt": "Full test license",
        },
        ("shared-lib==2",),
    )
    lib = wheel_file(manifest.parent, "shared_lib", "2", {"shared.py": "version = 2"})
    data["wheels"] = [supplied_wheel(worker), supplied_wheel(lib)]
    manifest.write_text(json.dumps(data))
    if old == "3":
        wheel_file(root, "pinned", "1", {}, ("shared-lib==3",))
        caller.install("pinned")
        caller.run(*INSTALL, "--accept-eula", error="Cannot resolve compatible")
        wheel_file(root, "pinned", "2", {}, ("shared-lib>=1",))
        caller.install("pinned==2")
    caller.run(*INSTALL, "--accept-eula", "--noninteractive", error="shared-lib")
    caller.script("""
        import mlia
        import pytest
        def approve(changes):
            import shared
            return True
        with pytest.raises(mlia.ConfigurationError, match="already imported.*shared"):
            mlia.install_backends(["managed-tool"], in_process=True, accept_eula=True,
                                  confirm_package_changes=approve)
    """)
    caller.env["FAIL_RUNTIME"] = failing
    caller.script("""
        import os
        import sys
        from importlib.metadata import version
        from pathlib import Path
        import mlia
        import pytest

        from mlia.api import list_runtimes

        old = version("shared-lib")
        def install(approve):
            mlia.install_backends(["managed-tool"], in_process=True, accept_eula=True,
                                  confirm_package_changes=approve)
        def decline(changes):
            assert changes == {"shared-lib": (old, "2")}
            return False

        with pytest.raises(mlia.ConfigurationError, match="declined"):
            install(decline)
        with pytest.raises(mlia.ConfigurationError, match="handshake failed"):
            install(lambda _: True)
        assert "worker" not in sys.modules and "shared" not in sys.modules
        assert version("shared-lib") == old
        local = {r["id"] for r in list_runtimes() if r.get("mode") == "in-process"}
        assert "test/echo/other@1" in local and "test/echo/public@1" not in local
        del os.environ["FAIL_RUNTIME"]
        install(lambda _: True)
        import shared
        assert shared.version == 2
        assert version("shared-lib") == "2"
        assert not Path(shared.__file__).with_name("obsolete.py").exists()
    """)
    caller.script("""
        from mlia.api import list_runtimes
        local = {r["id"] for r in list_runtimes() if r.get("mode") == "in-process"}
        assert {"test/echo/public@1", "test/echo/other@1"} <= local
    """)
