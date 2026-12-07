"""Launch isolated local architecture processes using the shared Python environment."""

from collections.abc import Mapping
from contextlib import ExitStack
from os import environ
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns, sleep

from .adapters import git_version
from .contracts import Architecture, Config


def service_environment(spec: Architecture, source: Mapping[str, str]) -> dict[str, str]:
    """Select the declared profile without inheriting an unrelated model override."""
    env = dict(source)
    for variable in ("SMARTPRINT_AI_PROFILE", "SMARTPRINT_AI_PROVIDER", "SMARTPRINT_GEMINI_VARIANT",
                     "SMARTPRINT_GEMINI_MODEL", "SMARTPRINT_GEMINI_EXTRACTION_MODEL",
                     "SMARTPRINT_GEMINI_CLASSIFICATION_MODEL"):
        env.pop(variable, None)
    if spec.profile is None:
        env["SMARTPRINT_AI_PROVIDER"] = "gemini"
    else:
        env["SMARTPRINT_AI_PROFILE"] = spec.profile.model_dump_json()
    return env


def serve(config: Config, names: list[str]) -> None:
    """Serve the requested clean worktrees until interrupted without using purchase history."""
    directory = config.database.parent / "services"
    with ExitStack() as stack:
        processes = []
        for name in names:
            spec = config.architectures[name]
            if spec.base_url.host != "127.0.0.1" or spec.base_url.port is None or spec.base_url.scheme != "http":
                raise ValueError("Managed services require an explicit loopback HTTP port.")
            commit = git_version(spec.worktree, spec.branch)
            state = directory / name
            state.mkdir(parents=True, exist_ok=True)
            log = stack.enter_context((state / "server.log").open("a", encoding="utf-8"))
            env = service_environment(spec, environ)
            env.update(SMARTPRINT_DATABASE_PATH=str(state / "purchases.sqlite3"),
                       SMARTPRINT_BENCHMARK_TRACE_DIR=str(state / "traces"), SMARTPRINT_BENCHMARK_COMMIT=commit,
                       SMARTPRINT_BENCHMARK_SPAWN_NS=str(perf_counter_ns()))
            process = subprocess.Popen([sys.executable, "-m", "uvicorn", "--app-dir", "Backend", "app:app",
                                        "--host", "127.0.0.1", "--port", str(spec.base_url.port)], cwd=spec.worktree,
                                       env=env, stdout=log, stderr=subprocess.STDOUT)
            stack.callback(stop, process)
            processes.append((name, process, Path(log.name)))
            print(f"{name} | {spec.base_url} | {commit[:8]} | logs: {log.name}", flush=True)
        while True:
            for name, process, log in processes:
                if process.poll() is not None:
                    raise ValueError(f"Service {name} stopped with code {process.returncode}; see {log}.")
            sleep(.25)


def stop(process: subprocess.Popen) -> None:
    """Stop only the child processes started by this launcher."""
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
