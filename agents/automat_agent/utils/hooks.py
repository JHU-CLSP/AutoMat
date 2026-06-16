import asyncio
import json
import logging
import re
from typing import Any

from claude_agent_sdk import (ClaudeAgentOptions, ClaudeSDKClient, HookContext,
                              HookMatcher, PermissionResultAllow,
                              PermissionResultDeny, ToolPermissionContext)

logger = logging.getLogger("automat.hooks")

# Patterns that indicate a long-running simulation command
SIMULATION_PATTERNS = [
    r"\bpw\.x\b", r"\bvasp\b", r"\bmpirun\b", r"\bmpiexec\b",
    r"\blammps\b", r"\blmp_", r"\bgromacs\b", r"\bgmx\b",
    r"\bnamd\b", r"\bcp2k\b", r"\babinit\b", r"\bsiesta\b",
    r"\borca\b", r"\bgaussian\b", r"\bnwchem\b", r"\bqe\b",
    r"\bph\.x\b", r"\bpp\.x\b", r"\bbands\.x\b", r"\bdos\.x\b",
    r"\bmatdyn\.x\b", r"\bq2r\.x\b", r"\bphonopy\b",
    r"\bpython\s+.*(?:run|sim|calc|train|main)\b",
]
_SIMULATION_RE = re.compile("|".join(SIMULATION_PATTERNS), re.IGNORECASE)


async def pre_tool_logger(
    input_data: dict[str, Any],
    tool_use_id: str | None,
    context: HookContext
) -> dict[str, Any]:
    """Log all tool usage before execution."""

    tool_name = input_data.get('tool_name', 'unknown')
    tool_input = input_data.get('tool_input', 'unknown')
    logger.info(
        f"[bold magenta]🔧 About to use:[/bold magenta] [cyan]{tool_name}[/cyan]")
    tool_input_str = json.dumps(tool_input, indent=2, default=str)
    for line in tool_input_str.splitlines():
        logger.info(f"[dim]    │ {line}[/dim]")

    return {}


async def post_tool_logger(
    input_data: dict[str, Any],
    tool_use_id: str | None,
    context: HookContext
) -> dict[str, Any]:
    """Log results after tool execution."""

    tool_name = input_data.get('tool_name', 'unknown')
    tool_response = input_data.get('tool_response', 'unknown')

    if tool_name == "Bash":
        # Display stdout and stderr with dimmed styling
        stdout = tool_response.get('stdout', '')
        stderr = tool_response.get('stderr', '')
        if stdout:
            logger.info("[bold green]📤 stdout:[/bold green]")
            for line in stdout.splitlines():
                logger.info(f"[dim]    │ {line}[/dim]")
        if stderr:
            logger.info("[bold yellow]⚠️ stderr:[/bold yellow]")
            for line in stderr.splitlines():
                logger.info(f"[dim]    │ {line}[/dim]")

    # Display other tool responses (excluding stdout and stderr)
    tool_response_wo_stdout_stderr = {
        k: v for k, v in tool_response.items() if k not in ['stdout', 'stderr']
    }
    if tool_response_wo_stdout_stderr:
        logger.info(f"[bold green]✅ {tool_name} completed:[/bold green]")
        response_str = json.dumps(
            tool_response_wo_stdout_stderr, indent=2, default=str)
        for line in response_str.splitlines():
            logger.info(f"[dim]    │ {line}[/dim]")

    return {}


# ---------------------------------------------------------------------------
# Guardrail hooks for multi-phase orchestration
# ---------------------------------------------------------------------------

async def block_kill_bash(
    input_data: dict[str, Any],
    tool_use_id: str | None,
    context: HookContext
) -> dict[str, Any]:
    """PreToolUse hook: block KillBash / KillShell in all phases."""
    tool_name = input_data.get("tool_name", "")
    if tool_name in ("KillBash", "KillShell"):
        logger.warning(f"Blocked {tool_name}: simulations managed by orchestrator")
        return {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": (
                    "Simulations are managed by the orchestrator. "
                    "Do not kill running processes."
                ),
            }
        }
    return {}


async def block_simulations_in_plan(
    input_data: dict[str, Any],
    tool_use_id: str | None,
    context: HookContext
) -> dict[str, Any]:
    """PreToolUse hook: during PLAN phase, block Bash commands that look like simulations."""
    tool_name = input_data.get("tool_name", "")
    if tool_name != "Bash":
        return {}

    tool_input = input_data.get("tool_input", {})
    command = tool_input.get("command", "") if isinstance(tool_input, dict) else ""

    if _SIMULATION_RE.search(command):
        logger.warning(f"Blocked simulation command in PLAN phase: {command[:120]}")
        return {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": (
                    "Do not execute simulation commands during the planning phase. "
                    "Add this command to your simulation_steps instead."
                ),
            }
        }
    return {}


async def bash_timeout_warning(
    input_data: dict[str, Any],
    tool_use_id: str | None,
    context: HookContext
) -> dict[str, Any]:
    """PostToolUse hook: warn after a Bash command times out."""
    tool_name = input_data.get("tool_name", "")
    if tool_name != "Bash":
        return {}

    tool_response = input_data.get("tool_response", {})
    # Check for timeout indicators in the response
    timed_out = tool_response.get("timed_out", False)
    stderr = tool_response.get("stderr", "")
    if timed_out or "timed out" in stderr.lower():
        logger.warning("Bash command timed out — injecting context for agent")
        return {
            "hookSpecificOutput": {
                "hookEventName": "PostToolUse",
                "additionalContext": (
                    "This command timed out. Long-running commands should be "
                    "included in your simulation plan so the orchestrator can "
                    "execute them with proper timeout handling."
                ),
            }
        }
    return {}


# ---------------------------------------------------------------------------
# can_use_tool callback — second layer of defense against KillBash
# ---------------------------------------------------------------------------

async def deny_kill_bash(
    tool_name: str,
    tool_input: dict[str, Any],
    context: ToolPermissionContext,
) -> PermissionResultAllow | PermissionResultDeny:
    """Deny KillBash/KillShell via the can_use_tool callback."""
    if tool_name in ("KillBash", "KillShell"):
        return PermissionResultDeny(
            message="Simulations are managed by the orchestrator. Do not kill processes."
        )
    return PermissionResultAllow()
