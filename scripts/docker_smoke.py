"""Disposable Docker lifecycle shared by local and CI smoke checks."""

import subprocess
import time
import uuid


class SmokeError(RuntimeError):
    """A diagnostic safe to surface without printing subprocess output."""


class DockerSmoke:
    def __init__(self, prefix: str, *, internal: bool = False):
        self.internal = internal
        self.suffix = uuid.uuid4().hex[:10]
        self.network = f"{prefix}-{self.suffix}"
        self.containers: list[str] = []
        self.image_tags: list[str] = []

    @staticmethod
    def docker(*args, timeout=30, input=None, check=True):
        try:
            result = subprocess.run(
                ["docker", *args], input=input, text=True, capture_output=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            raise SmokeError(f"Docker {args[0]} timed out") from None
        except OSError:
            raise SmokeError("Could not launch Docker") from None
        if check and result.returncode:
            raise SmokeError(f"Docker {args[0]} failed (exit {result.returncode})")
        return result

    def container(self, purpose: str) -> str:
        name = f"{self.network}-{purpose}"
        if name not in self.containers:
            self.containers.append(name)
        return name

    def wait_for(self, container, command, timeout):
        deadline = time.monotonic() + timeout
        while (remaining := deadline - time.monotonic()) > 0:
            result = self.docker("exec", container, *command, timeout=min(5, remaining), check=False)
            if result.returncode == 0:
                return
            time.sleep(min(1, max(0, deadline - time.monotonic())))
        raise SmokeError(f"Readiness timed out for {container}")

    def __enter__(self):
        options = ["--internal"] if self.internal else []
        self.docker("network", "create", *options, self.network)
        return self

    def __exit__(self, *exc):
        # Containers may already have exited or been removed by individual phases.
        cleanup = [("rm", "-fv", name) for name in reversed(self.containers)]
        cleanup += [("network", "rm", self.network)]
        cleanup += [("image", "rm", tag) for tag in reversed(self.image_tags)]
        failed = False
        for command in cleanup:
            try:
                result = self.docker(*command, check=False, timeout=8)
                failed |= result.returncode != 0 and "No such" not in result.stderr and "not found" not in result.stderr
            except SmokeError:
                failed = True
        if failed:
            raise SmokeError("Docker smoke cleanup failed")
