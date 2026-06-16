"""Shared helpers used by the per-agent ``run.py`` scripts under ``agents/``.

Lives at the ``agents/`` package level so each agent can import from it after
adding the parent directory to ``sys.path``.
"""

import logging
import os
import pathlib
import re
import shutil
import signal
import subprocess
import tempfile
import time
from typing import Iterable, Optional

from rich.console import Console
from rich.logging import RichHandler

_DEFAULT_NOISY_LOGGERS = ("httpx", "httpcore", "urllib3", "aiohttp")

# Subprocess-management grace periods shared by CLI-wrapping agents
# (claude_code, codex_cli).
POST_RESULT_EXIT_GRACE_SECONDS = 15
PROCESS_TERMINATION_GRACE_SECONDS = 5


def setup_logging(
    artifact_dir: pathlib.Path,
    logger_name: str,
    console: Console,
    extra_noisy_loggers: Iterable[str] = (),
) -> logging.Logger:
    """Set up logging to write ``trace.log`` in ``artifact_dir`` and console output via Rich."""
    logging.getLogger().handlers.clear()
    logging.getLogger().setLevel(logging.WARNING)

    for noisy_logger in (*_DEFAULT_NOISY_LOGGERS, *extra_noisy_loggers):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)

    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    logger.propagate = False

    trace_log_path = artifact_dir / "trace.log"
    file_handler = logging.FileHandler(
        trace_log_path, mode="w", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    ))
    logger.addHandler(file_handler)

    console_handler = RichHandler(
        console=console,
        show_time=True,
        show_path=False,
        rich_tracebacks=True,
        markup=True,
    )
    console_handler.setLevel(logging.INFO)
    logger.addHandler(console_handler)

    return logger


def _sanitize_artifact_name_part(value: Optional[str], fallback: str) -> str:
    """Convert metadata into a filesystem-safe artifact directory segment."""
    if not value:
        return fallback

    sanitized = re.sub(r"[^A-Za-z0-9]+", "-", value.strip()).strip("-").lower()
    return sanitized or fallback


def setup_tmp_sandbox(
    claim_argument,
    start_time_str: str,
    base_dir: pathlib.Path,
    agent_tag: str,
    model: Optional[str] = None,
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    """Create an isolated /tmp sandbox for agent execution.

    Returns ``(tmp_dir, agent_view_dir, artifact_dir)``:
      - ``tmp_dir``: the /tmp sandbox root
      - ``agent_view_dir``: copy of agent_view inside tmp
      - ``artifact_dir``: symlink in tmp pointing to the real artifact dir

    ``agent_tag`` is baked into the artifact directory name (e.g. ``"cc"``,
    ``"codex"``, ``"automat"``). ``model`` overrides ``claim_argument.model``
    when an agent resolves models differently (e.g. via a helper).
    """
    if claim_argument.claim_dir:
        src_agent_view = pathlib.Path(claim_argument.claim_dir) / "agent_view"
    else:
        src_agent_view = base_dir / "claims" / claim_argument.claim_id / "agent_view"

    tmp_dir = pathlib.Path(tempfile.mkdtemp(
        prefix=f"automat_{claim_argument.claim_id}_"))

    agent_view_dir = tmp_dir / "agent_view"
    shutil.copytree(src_agent_view, agent_view_dir)

    resolved_model = model if model is not None else getattr(claim_argument, "model", None)
    model_tag = _sanitize_artifact_name_part(resolved_model, "default")
    real_artifact_dir = (
        base_dir
        / "artifacts"
        / f"{claim_argument.claim_id}_{agent_tag}_{model_tag}_{start_time_str}"
    )
    real_artifact_dir.mkdir(parents=True, exist_ok=True)

    sandbox_artifact_link = tmp_dir / "artifacts"
    sandbox_artifact_link.symlink_to(real_artifact_dir)

    return tmp_dir, agent_view_dir, sandbox_artifact_link


def teardown_tmp_sandbox(tmp_dir: pathlib.Path, artifact_dir: pathlib.Path) -> None:
    """Remove the /tmp sandbox after execution, moving stragglers into the artifact dir."""
    if not tmp_dir or not tmp_dir.exists():
        return

    real_artifact = artifact_dir.resolve()
    for item in tmp_dir.iterdir():
        if item.is_symlink() or item.name == "agent_view":
            continue
        dest = real_artifact / item.name
        if not dest.exists():
            shutil.move(str(item), str(dest))

    shutil.rmtree(tmp_dir, ignore_errors=True)


def terminate_process_group(
    process: subprocess.Popen,
    logger: logging.Logger,
    reason: str,
    agent_label: str,
    grace_seconds: int = PROCESS_TERMINATION_GRACE_SECONDS,
) -> int:
    """SIGTERM (then SIGKILL after a grace period) a subprocess and its children.

    ``agent_label`` is interpolated into log messages (e.g. ``"Claude"`` /
    ``"Codex"``).
    """
    if process.poll() is not None:
        return process.returncode

    logger.warning(f"{reason}. Terminating {agent_label} process group.")

    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return process.poll() if process.poll() is not None else 0
    except Exception as exc:
        logger.warning(f"Failed to SIGTERM process group cleanly: {exc}")
        process.terminate()

    deadline = time.monotonic() + grace_seconds
    while time.monotonic() < deadline:
        exit_code = process.poll()
        if exit_code is not None:
            return exit_code
        time.sleep(0.2)

    logger.warning(
        f"{agent_label} process group did not exit after SIGTERM; sending SIGKILL."
    )
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except Exception as exc:
        logger.warning(f"Failed to SIGKILL process group cleanly: {exc}")
        process.kill()

    return process.wait()
