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
    POST_RESULT_EXIT_GRACE_SECONDS,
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
    # Launch-resolved model name passed through to Claude Code
    model: Optional[str] = None
    # Whether Claude Code is running against the Kimi Anthropic-compatible backend
    use_kimi: bool = False
    # Maximum agentic turns
    max_turns: Optional[int] = None
    # Subprocess timeout in minutes
    timeout_minutes: int = 4310


def _log_stream_event(logger: logging.Logger, event: dict) -> None:
    """Log a stream-json event to trace.log with human-readable summaries."""
    event_type = event.get("type", "unknown")
    logger.debug(f"STREAM_EVENT: {json.dumps(event, indent=2, default=str)}")

    if event_type == "assistant":
        message = event.get("message", {})
        for block in message.get("content", []):
            block_type = block.get("type", "")
            if block_type == "text":
                text = block.get("text", "")
                logger.info(f"[bold blue][ASSISTANT][/bold blue] {text[:300]}")
            elif block_type == "tool_use":
                name = block.get("name", "")
                inp = str(block.get("input", ""))[:200]
                logger.info(f"[bold yellow][TOOL_USE][/bold yellow] {name}: {inp}")
    elif event_type == "tool_result":
        content = str(event.get("content", ""))[:200]
        logger.info(f"[bold green][TOOL_RESULT][/bold green] {content}")
    elif event_type == "result":
        cost = event.get("total_cost_usd", "?")
        turns = event.get("num_turns", "?")
        logger.info(
            f"[bold cyan][RESULT][/bold cyan] "
            f"cost=${cost}, turns={turns}, "
            f"stop_reason={event.get('stop_reason', '?')}"
        )


async def reproduce_claim(claim_argument: ClaimArgument):
    """
    Reproduce a claim using the Claude Code CLI.

    Invokes ``claude -p`` in non-interactive mode with stream-json output,
    capturing the full conversation trace for evaluation.
    """
    # Check that the claude CLI is available
    if not shutil.which("claude"):
        raise RuntimeError(
            "Claude Code CLI ('claude') not found in PATH. "
            "Install it from https://docs.anthropic.com/en/docs/claude-code"
        )

    start_time = datetime.now()
    start_time_str = start_time.strftime("%Y%m%d_%H%M%S")

    base_dir = pathlib.Path(claim_argument.base_dir)

    # Set up isolated /tmp sandbox
    agent_tag = "kimi" if claim_argument.use_kimi else "cc"
    tmp_dir, agent_view_dir, sandbox_artifact_link = setup_tmp_sandbox(
        claim_argument, start_time_str, base_dir, agent_tag=agent_tag,
    )
    # Real artifact dir (resolved through symlink)
    artifact_dir = sandbox_artifact_link.resolve()

    # Set up logging (writes to real artifact dir)
    logger = setup_logging(artifact_dir, "claude_code_agent", console)
    logger.info("[bold cyan]Starting claim reproduction (Claude Code CLI)[/bold cyan]")
    logger.info(f"Claim ID: [yellow]{claim_argument.claim_id}[/yellow]")
    logger.info(f"Sandbox: [blue]{tmp_dir}[/blue]")
    logger.info(f"Artifact directory: [blue]{artifact_dir}[/blue]")
    logger.info(f"Agent view directory: [blue]{agent_view_dir}[/blue]")
    logger.debug(f"Claim text: {claim_argument.claim}")

    try:
        # Write system prompt to file for --append-system-prompt-file
        system_prompt_file = artifact_dir / "_system_prompt.txt"
        system_prompt_file.write_text(SYSTEM_PROMPT, encoding="utf-8")

        # Build task prompt (agent sees sandbox paths)
        task_prompt = REPRODUCE_CLAIM_PROMPT.format(
            claim=claim_argument.claim,
            agent_view_dir=agent_view_dir.as_posix(),
            artifact_dir=sandbox_artifact_link.as_posix(),
        )
        if claim_argument.conda_env:
            task_prompt += CONDA_ENV_PROMPT.format(
                conda_env=claim_argument.conda_env
            )

        logger.debug(f"Task prompt: {task_prompt}")

        # Build claude CLI command
        cmd = [
            "claude",
            "-p", task_prompt,
            "--output-format", "stream-json",
            "--verbose",
            "--append-system-prompt-file", str(system_prompt_file),
            "--dangerously-skip-permissions",
            "--no-session-persistence",
            "--add-dir", str(agent_view_dir),
        ]
        if claim_argument.model:
            cmd.extend(["--model", claim_argument.model])
        if claim_argument.max_turns:
            cmd.extend(["--max-turns", str(claim_argument.max_turns)])

        logger.info(f"[bold]Claude CLI command:[/bold] {' '.join(cmd[:6])}...")

        # Prepare environment
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0")

        # Run the claude CLI as a subprocess (cwd = sandbox root)
        stream_log_path = artifact_dir / "claude_code_stream.jsonl"
        result_data = None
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
        result_seen_at = None

        with open(stream_log_path, "w", encoding="utf-8") as stream_log:
            selector = selectors.DefaultSelector()
            selector.register(process.stdout, selectors.EVENT_READ)
            try:
                while True:
                    if time.monotonic() >= timeout_deadline:
                        logger.error(
                            "Claude Code agent timed out after "
                            f"{claim_argument.timeout_minutes} minutes"
                        )
                        terminate_process_group(
                            process,
                            logger,
                            (
                                "Claude Code agent timed out after "
                                f"{claim_argument.timeout_minutes} minutes"
                            ),
                            agent_label="Claude",
                        )
                        exit_code = -1
                        break

                    if result_seen_at is not None:
                        elapsed = time.monotonic() - result_seen_at
                        if elapsed >= POST_RESULT_EXIT_GRACE_SECONDS:
                            exit_code = terminate_process_group(
                                process,
                                logger,
                                (
                                    "Claude CLI remained alive after writing "
                                    "its final result"
                                ),
                                agent_label="Claude",
                            )
                            break

                    events = selector.select(timeout=1.0)
                    if not events:
                        if process.poll() is not None:
                            break
                        continue

                    for key, _ in events:
                        line = key.fileobj.readline()
                        if line == "":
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

                            if event.get("type") == "result":
                                result_data = event
                                if result_seen_at is None:
                                    result_seen_at = time.monotonic()
                                    logger.info(
                                        "Received final Claude result; waiting briefly "
                                        "for the CLI to exit cleanly."
                                    )
                        except json.JSONDecodeError:
                            logger.warning(f"Non-JSON output: {line[:200]}")
            finally:
                selector.unregister(process.stdout)
                selector.close()

        if exit_code is None:
            exit_code = process.wait()

        # Capture stderr
        stderr_output = process.stderr.read() if process.stderr else ""
        if stderr_output:
            logger.warning(f"Claude CLI stderr: {stderr_output[:1000]}")

        # Save result data
        if result_data:
            result_path = artifact_dir / "claude_code_result.json"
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
            f"[bold]Stream log saved to:[/bold] [blue]{artifact_dir / 'claude_code_stream.jsonl'}[/blue]",
            title="Claude Code Agent Complete",
            border_style="green"
        ))

    finally:
        teardown_tmp_sandbox(tmp_dir, sandbox_artifact_link)
