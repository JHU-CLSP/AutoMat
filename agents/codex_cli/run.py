import json
import logging
import os
import pathlib
import selectors
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from rich.console import Console
from rich.panel import Panel

# Ensure the parent ``agents/`` directory is importable so ``from common
# import ...`` resolves. The harness runner already adds it to sys.path;
# this is a defensive fallback for any other import path.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from common import (  # noqa: E402
    setup_logging,
    setup_tmp_sandbox,
    teardown_tmp_sandbox,
    terminate_process_group,
)
from utils.prompts import CONDA_ENV_PROMPT, REPRODUCE_CLAIM_PROMPT, SYSTEM_PROMPT  # noqa: E402

# Rich console for pretty output
console = Console()


@dataclass
class ClaimArgument:
    """
    Arguments for reproducing a claim.
    """
    # The base directory of the claims
    base_dir: str
    # The ID of the claim
    claim_id: str
    # Claim text
    claim: str
    # Conda environment name (Optional)
    conda_env: Optional[str] = None
    # Explicit claim directory path (avoids reconstructing from claim_id)
    claim_dir: Optional[str] = None
    # Launch-resolved model name passed through to Codex CLI
    model: Optional[str] = None
    # Maximum agentic turns (not directly supported by codex CLI, reserved)
    max_turns: Optional[int] = None
    # Subprocess timeout in minutes
    timeout_minutes: int = 4310


def _log_stream_event(logger: logging.Logger, event: dict) -> None:
    """Log a JSONL event from Codex CLI to trace.log with human-readable summaries."""
    event_type = event.get("type", "unknown")
    logger.debug(f"STREAM_EVENT: {json.dumps(event, indent=2, default=str)}")

    if event_type == "message":
        role = event.get("role", "")
        content = str(event.get("content", ""))[:300]
        logger.info(f"[bold blue][{role.upper()}][/bold blue] {content}")
    elif event_type == "function_call":
        name = event.get("name", "")
        args = str(event.get("arguments", ""))[:200]
        logger.info(f"[bold yellow][TOOL_USE][/bold yellow] {name}: {args}")
    elif event_type == "function_call_output":
        output = str(event.get("output", ""))[:200]
        logger.info(f"[bold green][TOOL_RESULT][/bold green] {output}")
    else:
        # Generic fallback for unknown event types
        summary = str(event)[:300]
        logger.info(f"[bold cyan][{event_type.upper()}][/bold cyan] {summary}")


async def reproduce_claim(claim_argument: ClaimArgument):
    """
    Reproduce a claim using the OpenAI Codex CLI.

    Invokes ``codex exec`` in non-interactive mode with full sandbox bypass
    and JSONL output, capturing the full conversation trace for evaluation.
    """
    # Check that the codex CLI is available
    if not shutil.which("codex"):
        raise RuntimeError(
            "OpenAI Codex CLI ('codex') not found in PATH. "
            "Install it with: npm install -g @openai/codex"
        )

    start_time = datetime.now()
    start_time_str = start_time.strftime("%Y%m%d_%H%M%S")

    base_dir = pathlib.Path(claim_argument.base_dir)

    # Set up isolated /tmp sandbox
    tmp_dir, agent_view_dir, sandbox_artifact_link = setup_tmp_sandbox(
        claim_argument, start_time_str, base_dir, agent_tag="codex",
    )
    # Real artifact dir (resolved through symlink)
    artifact_dir = sandbox_artifact_link.resolve()

    # Set up logging (writes to real artifact dir)
    logger = setup_logging(artifact_dir, "codex_cli_agent", console)
    logger.info("[bold cyan]Starting claim reproduction (Codex CLI)[/bold cyan]")
    logger.info(f"Claim ID: [yellow]{claim_argument.claim_id}[/yellow]")
    logger.info(f"Sandbox: [blue]{tmp_dir}[/blue]")
    logger.info(f"Artifact directory: [blue]{artifact_dir}[/blue]")
    logger.info(f"Agent view directory: [blue]{agent_view_dir}[/blue]")
    logger.debug(f"Claim text: {claim_argument.claim}")

    try:
        # Build combined prompt (system prompt + task prompt) since Codex CLI
        # does not support a separate system prompt file.
        task_prompt = REPRODUCE_CLAIM_PROMPT.format(
            claim=claim_argument.claim,
            agent_view_dir=agent_view_dir.as_posix(),
            artifact_dir=sandbox_artifact_link.as_posix(),
        )
        if claim_argument.conda_env:
            task_prompt += CONDA_ENV_PROMPT.format(
                conda_env=claim_argument.conda_env
            )

        full_prompt = SYSTEM_PROMPT + "\n\n---\n\n" + task_prompt

        # Save prompts for traceability
        system_prompt_file = artifact_dir / "_system_prompt.txt"
        system_prompt_file.write_text(SYSTEM_PROMPT, encoding="utf-8")
        task_prompt_file = artifact_dir / "_task_prompt.txt"
        task_prompt_file.write_text(task_prompt, encoding="utf-8")

        logger.debug(f"Full prompt: {full_prompt}")

        # Build codex CLI command
        cmd = [
            "codex", "exec",
            "--dangerously-bypass-approvals-and-sandbox",
            "--json",
            "--skip-git-repo-check",
            "--add-dir", str(agent_view_dir),
        ]
        if claim_argument.model:
            cmd.extend(["--model", claim_argument.model])

        cmd.append(full_prompt)

        logger.info(f"[bold]Codex CLI command:[/bold] {' '.join(cmd[:6])}...")

        # Prepare environment
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0")

        # Run the codex CLI as a subprocess (cwd = sandbox root)
        stream_log_path = artifact_dir / "codex_cli_stream.jsonl"
        exit_code = None

        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(tmp_dir),
            env=env,
            text=True,
            start_new_session=True,
        )

        timeout_seconds = claim_argument.timeout_minutes * 60
        timeout_deadline = time.monotonic() + timeout_seconds

        with open(stream_log_path, "w", encoding="utf-8") as stream_log:
            selector = selectors.DefaultSelector()
            selector.register(process.stdout, selectors.EVENT_READ)
            try:
                while True:
                    if time.monotonic() >= timeout_deadline:
                        logger.error(
                            "Codex CLI agent timed out after "
                            f"{claim_argument.timeout_minutes} minutes"
                        )
                        terminate_process_group(
                            process,
                            logger,
                            (
                                "Codex CLI agent timed out after "
                                f"{claim_argument.timeout_minutes} minutes"
                            ),
                            agent_label="Codex",
                        )
                        exit_code = -1
                        break

                    events = selector.select(timeout=1.0)
                    if not events:
                        if process.poll() is not None:
                            break
                        continue

                    for key, _ in events:
                        line = key.fileobj.readline()
                        if line == "":
                            if process.poll() is not None:
                                break
                            continue

                        line = line.strip()
                        if not line:
                            continue

                        # Write raw line to stream log
                        stream_log.write(line + "\n")
                        stream_log.flush()

                        try:
                            event = json.loads(line)
                            _log_stream_event(logger, event)
                        except json.JSONDecodeError:
                            logger.warning(f"Non-JSON output: {line[:200]}")
                    else:
                        continue
                    break
            finally:
                selector.unregister(process.stdout)
                selector.close()

        if exit_code is None:
            exit_code = process.wait()

        # Capture stderr
        stderr_output = process.stderr.read() if process.stderr else ""
        if stderr_output:
            logger.warning(f"Codex CLI stderr: {stderr_output[:1000]}")
            # Save stderr for debugging
            stderr_path = artifact_dir / "codex_cli_stderr.txt"
            stderr_path.write_text(stderr_output, encoding="utf-8")

        # Save result metadata
        result_data = {
            "exit_code": exit_code,
            "model": claim_argument.model,
            "claim_id": claim_argument.claim_id,
            "start_time": start_time_str,
            "end_time": datetime.now().strftime("%Y%m%d_%H%M%S"),
        }
        result_path = artifact_dir / "codex_cli_result.json"
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(result_data, f, indent=2, default=str)
        logger.info(f"Result saved to: [blue]{result_path}[/blue]")

        end_time = datetime.now()
        duration = end_time - start_time
        logger.info("[bold cyan]Run completed[/bold cyan]")
        logger.info(
            f"Start: {start_time_str} | "
            f"End: {end_time.strftime('%Y%m%d_%H%M%S')} | "
            f"Duration: {duration} | "
            f"Exit code: {exit_code}"
        )
        console.print(Panel(
            f"[bold]Trace log saved to:[/bold] [blue]{artifact_dir / 'trace.log'}[/blue]\n"
            f"[bold]Stream log saved to:[/bold] [blue]{artifact_dir / 'codex_cli_stream.jsonl'}[/blue]",
            title="Codex CLI Agent Complete",
            border_style="green"
        ))

    finally:
        teardown_tmp_sandbox(tmp_dir, sandbox_artifact_link)
