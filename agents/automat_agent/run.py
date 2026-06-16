import asyncio
import json
import logging
import os
import pathlib
import signal
import re
import shutil
import sys
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Literal, Optional, Type

from pydantic import BaseModel, ValidationError
import yaml

from claude_agent_sdk import (AssistantMessage, ClaudeAgentOptions,
                              ClaudeSDKClient, HookMatcher,
                              TextBlock, ToolResultBlock, ToolUseBlock,
                              create_sdk_mcp_server)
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
)
from utils.hooks import (  # noqa: E402
    block_kill_bash, block_simulations_in_plan, bash_timeout_warning,
    deny_kill_bash,
)
from utils.models import (  # noqa: E402
    AnalysisResult, FailureDiagnosis, SetupResult, SimulationCommand,
    SimulationPlan, SimulationStepResult,
)
from utils.prompts import (  # noqa: E402
    CONDA_ENV_PROMPT,
    PLAN_SYSTEM_PROMPT, PLAN_TASK_PROMPT,
    SETUP_SYSTEM_PROMPT, SETUP_TASK_PROMPT,
    DIAGNOSE_SYSTEM_PROMPT, DIAGNOSE_TASK_PROMPT,
    ANALYZE_SYSTEM_PROMPT, ANALYZE_TASK_PROMPT,
)
from utils.tools import parse_pdf  # noqa: E402

# Rich console for pretty output
console = Console()

# Maximum retry attempts for a failed simulation step
MAX_RETRIES = 3
AGENT_MODES = ("orchestrated", "hybrid")
PLAN_MARKDOWN_FILE = "plan.md"
SETUP_MARKDOWN_FILE = "setup_report.md"
ANALYSIS_MARKDOWN_FILE = "analysis_report.md"


@dataclass
class PhaseRetryDiagnostics:
    """Captured context for structured-output retry failures."""
    phase_name: str
    attempts: int
    terminal_subtype: Optional[str]
    session_id: Optional[str]
    schema_errors: list[str]
    last_text_preview: str
    requery_limit: int

    def to_dict(self) -> dict:
        return {
            "phase_name": self.phase_name,
            "attempts": self.attempts,
            "terminal_subtype": self.terminal_subtype,
            "session_id": self.session_id,
            "schema_errors": self.schema_errors,
            "last_text_preview": self.last_text_preview,
            "requery_limit": self.requery_limit,
        }


class PhaseStructuredOutputError(RuntimeError):
    """Raised when a phase cannot produce schema-valid structured output."""

    def __init__(self, diagnostics: PhaseRetryDiagnostics):
        self.diagnostics = diagnostics
        msg = (
            f"{diagnostics.phase_name} failed to produce structured output after "
            f"{diagnostics.attempts} attempt(s); terminal_subtype={diagnostics.terminal_subtype}"
        )
        super().__init__(msg)


class MarkdownArtifactValidationError(RuntimeError):
    """Raised when a phase markdown artifact is missing required parseable fields."""

    def __init__(self, message: str, missing_fields: Optional[list[str]] = None):
        super().__init__(message)
        self.missing_fields = missing_fields or []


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
    # Resolved launch model
    model: Optional[str] = None


def resolve_agent_model(claim_argument: ClaimArgument) -> str:
    """Resolve the Claude-family model for the AutoMat agent."""
    return claim_argument.model or "claude-sonnet-4-6"


class ReproductionResult(BaseModel):
    """
    Result of the reproduction.
    """
    claim_id: str
    claim: str
    success: bool
    results: list[str]
    reasons: list[str]
    steps_taken: list[str]


# ---------------------------------------------------------------------------
# Logging helpers
# ---------------------------------------------------------------------------

def log_message_to_trace(logger: logging.Logger, message) -> None:
    """
    Log the full message object to trace.log for debugging purposes.
    """
    try:
        # Try to serialize the message as JSON-like structure
        if hasattr(message, '__dict__'):
            msg_dict = {
                "type": type(message).__name__,
                "attributes": {}
            }
            for key, value in vars(message).items():
                try:
                    # Handle content blocks
                    if key == "content" and isinstance(value, list):
                        msg_dict["attributes"][key] = [
                            {"type": type(block).__name__, **vars(block)}
                            if hasattr(block, '__dict__') else str(block)
                            for block in value
                        ]
                    else:
                        msg_dict["attributes"][key] = str(value)
                except Exception:
                    msg_dict["attributes"][key] = repr(value)
            logger.debug(
                f"MESSAGE: {json.dumps(msg_dict, indent=2, default=str)}")
        else:
            logger.debug(f"MESSAGE: {message}")
    except Exception as e:
        logger.debug(
            f"MESSAGE (raw): {repr(message)} | Error serializing: {e}")


# ---------------------------------------------------------------------------
# Formatting helpers — convert models to readable text for phase prompts
# ---------------------------------------------------------------------------

def format_plan_for_prompt(plan: SimulationPlan) -> str:
    """Format a SimulationPlan as readable text for inclusion in a prompt."""
    lines = [
        f"Claim ID: {plan.claim_id}",
        f"Understanding: {plan.claim_understanding}",
        f"Approach: {plan.approach}",
        f"Requires GPU: {plan.requires_gpu}",
        f"Estimated total runtime: {plan.estimated_total_runtime_minutes} min",
        "",
        "Setup commands:",
    ]
    for cmd in plan.setup_commands:
        lines.append(f"  - {cmd}")
    lines.append("")
    lines.append("Simulation steps:")
    for step in plan.simulation_steps:
        lines.append(f"  [{step.step_id}] {step.description}")
        lines.append(f"    command: {step.command}")
        lines.append(f"    working_directory: {step.working_directory}")
        lines.append(f"    expected_runtime: {step.expected_runtime_minutes} min")
        lines.append(f"    timeout: {step.timeout_minutes} min")
        if step.depends_on:
            lines.append(f"    depends_on: {', '.join(step.depends_on)}")
        if step.success_indicators:
            lines.append(f"    success_indicators: {', '.join(step.success_indicators)}")
        if step.env_vars:
            lines.append(f"    env_vars: {step.env_vars}")
        lines.append("")
    return "\n".join(lines)


def format_step_results_for_prompt(
    step_results: dict[str, SimulationStepResult],
) -> str:
    """Format execution results as readable text."""
    if not step_results:
        return "(no previous results)"
    lines = []
    for step_id, result in step_results.items():
        lines.append(f"[{step_id}] outcome={result.outcome}, "
                      f"exit_code={result.exit_code}, "
                      f"runtime={result.runtime_seconds:.1f}s")
        if result.output_files:
            lines.append(f"  output_files: {', '.join(result.output_files)}")
    return "\n".join(lines)


def format_execution_summary(
    plan: SimulationPlan,
    step_results: dict[str, SimulationStepResult],
) -> str:
    """Format the full execution summary for the ANALYZE phase."""
    lines = [
        "=== Execution Summary ===",
        f"Plan: {plan.approach}",
        f"Steps planned: {len(plan.simulation_steps)}",
        f"Steps executed: {len(step_results)}",
        "",
    ]
    for step in plan.simulation_steps:
        result = step_results.get(step.step_id)
        if result:
            lines.append(f"[{step.step_id}] {step.description}")
            lines.append(f"  outcome: {result.outcome}")
            lines.append(f"  exit_code: {result.exit_code}")
            lines.append(f"  runtime: {result.runtime_seconds:.1f}s")
            if result.output_files:
                lines.append(f"  output_files: {', '.join(result.output_files)}")
            if result.stdout_tail:
                tail = result.stdout_tail[-500:]  # Keep it reasonable
                lines.append(f"  stdout_tail (last 500 chars): {tail}")
            if result.stderr_tail and result.outcome != "success":
                tail = result.stderr_tail[-300:]
                lines.append(f"  stderr_tail (last 300 chars): {tail}")
        else:
            lines.append(f"[{step.step_id}] {step.description} — SKIPPED")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Topological sort for simulation steps
# ---------------------------------------------------------------------------

def topological_sort(steps: list[SimulationCommand]) -> list[SimulationCommand]:
    """Order simulation steps respecting depends_on relationships."""
    step_map = {s.step_id: s for s in steps}
    in_degree: dict[str, int] = {s.step_id: 0 for s in steps}
    dependents: dict[str, list[str]] = {s.step_id: [] for s in steps}

    for step in steps:
        for dep in step.depends_on:
            if dep in step_map:
                in_degree[step.step_id] += 1
                dependents[dep].append(step.step_id)

    queue = deque(sid for sid, deg in in_degree.items() if deg == 0)
    ordered: list[SimulationCommand] = []

    while queue:
        sid = queue.popleft()
        ordered.append(step_map[sid])
        for dependent in dependents[sid]:
            in_degree[dependent] -= 1
            if in_degree[dependent] == 0:
                queue.append(dependent)

    # If there are remaining steps (cycle), append them as-is
    remaining_ids = {s.step_id for s in steps} - {s.step_id for s in ordered}
    for sid in remaining_ids:
        ordered.append(step_map[sid])

    return ordered


# ---------------------------------------------------------------------------
# Save helper
# ---------------------------------------------------------------------------

def save_json(obj, path: pathlib.Path) -> None:
    """Save a Pydantic model or dict to JSON."""
    if isinstance(obj, BaseModel):
        data = obj.model_dump(mode="json")
    elif isinstance(obj, dict):
        # dict of models
        data = {
            k: (v.model_dump(mode="json") if isinstance(v, BaseModel) else v)
            for k, v in obj.items()
        }
    else:
        data = obj
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)


def _phase_markdown_path(artifact_dir: pathlib.Path, filename: str) -> pathlib.Path:
    return artifact_dir / filename


def _save_markdown_round_snapshot(
    artifact_dir: pathlib.Path,
    filename: str,
    round_idx: int,
) -> None:
    src = artifact_dir / filename
    if not src.exists():
        return
    stem = pathlib.Path(filename).stem
    suffix = pathlib.Path(filename).suffix
    dst = artifact_dir / f"{stem}_round{round_idx}{suffix}"
    shutil.copy2(src, dst)


def _extract_section(markdown: str, heading: str) -> str:
    pattern = re.compile(rf"^##\s+{re.escape(heading)}\s*$", re.IGNORECASE | re.MULTILINE)
    match = pattern.search(markdown)
    if not match:
        return ""
    section_start = match.end()
    next_heading = re.search(r"^##\s+", markdown[section_start:], re.MULTILINE)
    if next_heading:
        return markdown[section_start: section_start + next_heading.start()].strip()
    return markdown[section_start:].strip()


def _extract_first_fenced_block(section_text: str, language: Optional[str] = None) -> str:
    if not section_text:
        return ""
    if language:
        pattern = re.compile(
            rf"```{re.escape(language)}\s*\n(.*?)```",
            re.IGNORECASE | re.DOTALL,
        )
        match = pattern.search(section_text)
        if match:
            return match.group(1).strip()
    generic_match = re.search(r"```[^\n]*\n(.*?)```", section_text, re.DOTALL)
    if generic_match:
        return generic_match.group(1).strip()
    return ""


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        raise ValueError("missing boolean value")
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes", "y", "on"}:
        return True
    if normalized in {"false", "0", "no", "n", "off"}:
        return False
    raise ValueError(f"invalid boolean value: {value}")


def _parse_int(value: Any, field_name: str) -> int:
    if isinstance(value, int):
        return value
    if value is None or str(value).strip() == "":
        raise ValueError(f"missing integer value for {field_name}")
    try:
        return int(str(value).strip())
    except Exception as exc:
        raise ValueError(f"invalid integer for {field_name}: {value}") from exc


def _parse_text_list(section_text: str) -> list[str]:
    if not section_text:
        return []
    block = _extract_first_fenced_block(section_text)
    if block:
        return [line.strip() for line in block.splitlines() if line.strip()]
    items: list[str] = []
    for line in section_text.splitlines():
        match = re.match(r"^\s*[-*]\s+(.*\S)\s*$", line)
        if match:
            items.append(match.group(1).strip())
    return items


def _load_markdown(path: pathlib.Path) -> str:
    if not path.exists():
        raise MarkdownArtifactValidationError(f"missing artifact file: {path}", ["artifact_file"])
    data = path.read_text(encoding="utf-8").strip()
    if not data:
        raise MarkdownArtifactValidationError(f"empty artifact file: {path}", ["artifact_file"])
    return data


def _parse_plan_markdown(path: pathlib.Path, fallback_claim_id: str) -> SimulationPlan:
    markdown = _load_markdown(path)
    missing_fields: list[str] = []

    metadata_section = _extract_section(markdown, "Metadata")
    metadata_block = _extract_first_fenced_block(metadata_section, "yaml")
    metadata: dict[str, Any] = {}
    if metadata_block:
        parsed = yaml.safe_load(metadata_block)
        if isinstance(parsed, dict):
            metadata = parsed
    else:
        for line in metadata_section.splitlines():
            match = re.match(r"^\s*[-*]?\s*([A-Za-z0-9_]+)\s*:\s*(.+?)\s*$", line)
            if match:
                metadata[match.group(1).strip()] = match.group(2).strip()

    steps_section = _extract_section(markdown, "Simulation Steps")
    steps_block = _extract_first_fenced_block(steps_section, "json")
    if not steps_block:
        steps_block = _extract_first_fenced_block(steps_section)
    simulation_steps: list[dict[str, Any]] = []
    if steps_block:
        try:
            parsed_steps = json.loads(steps_block)
            if isinstance(parsed_steps, list):
                simulation_steps = parsed_steps
        except json.JSONDecodeError as exc:
            raise MarkdownArtifactValidationError(
                "Simulation Steps block must be valid JSON list.",
                ["simulation_steps"],
            ) from exc

    if not simulation_steps:
        missing_fields.append("simulation_steps")

    for idx, step in enumerate(simulation_steps):
        if not isinstance(step, dict):
            missing_fields.append(f"simulation_steps[{idx}]")
            continue
        for key in ("step_id", "command", "working_directory"):
            value = step.get(key)
            if value is None or str(value).strip() == "":
                missing_fields.append(f"simulation_steps[{idx}].{key}")

    if missing_fields:
        raise MarkdownArtifactValidationError(
            "Plan markdown missing required fields.",
            sorted(set(missing_fields)),
        )

    setup_commands = _parse_text_list(_extract_section(markdown, "Setup Commands"))
    notes_section = _extract_section(markdown, "Notes")
    notes = notes_section.strip()

    raw_plan = {
        "claim_id": str(metadata.get("claim_id") or fallback_claim_id),
        "claim_understanding": str(metadata.get("claim_understanding", "")),
        "approach": str(metadata.get("approach", "")),
        "simulation_steps": simulation_steps,
        "setup_commands": setup_commands,
        "requires_gpu": _parse_bool(metadata.get("requires_gpu", False)),
        "estimated_total_runtime_minutes": _parse_int(
            metadata.get("estimated_total_runtime_minutes", 60),
            "estimated_total_runtime_minutes",
        ),
        "notes": notes,
    }
    try:
        return SimulationPlan.model_validate(raw_plan)
    except ValidationError as exc:
        raise MarkdownArtifactValidationError(
            "Parsed plan markdown failed validation.",
            ["plan_model_validation"],
        ) from exc


def _parse_setup_markdown(path: pathlib.Path) -> SetupResult:
    markdown = _load_markdown(path)
    missing_fields: list[str] = []

    summary_section = _extract_section(markdown, "Setup Summary")
    summary_block = _extract_first_fenced_block(summary_section, "yaml")
    summary: dict[str, Any] = {}
    if summary_block:
        parsed = yaml.safe_load(summary_block)
        if isinstance(parsed, dict):
            summary = parsed
    else:
        for line in summary_section.splitlines():
            match = re.match(r"^\s*[-*]?\s*([A-Za-z0-9_]+)\s*:\s*(.+?)\s*$", line)
            if match:
                summary[match.group(1).strip()] = match.group(2).strip()

    if "setup_successful" not in summary:
        missing_fields.append("setup_successful")
    if not str(summary.get("environment_description", "")).strip():
        missing_fields.append("environment_description")
    if missing_fields:
        raise MarkdownArtifactValidationError(
            "Setup markdown missing required fields.",
            sorted(set(missing_fields)),
        )

    raw_setup = {
        "setup_successful": _parse_bool(summary.get("setup_successful")),
        "environment_description": str(summary.get("environment_description", "")),
        "files_created": _parse_text_list(_extract_section(markdown, "Files Created")),
        "packages_installed": _parse_text_list(_extract_section(markdown, "Packages Installed")),
        "notes": _extract_section(markdown, "Notes").strip(),
    }
    try:
        return SetupResult.model_validate(raw_setup)
    except ValidationError as exc:
        raise MarkdownArtifactValidationError(
            "Parsed setup markdown failed validation.",
            ["setup_model_validation"],
        ) from exc


def _parse_analysis_markdown(
    path: pathlib.Path,
    fallback_claim_id: str,
    fallback_claim: str,
) -> AnalysisResult:
    markdown = _load_markdown(path)
    missing_fields: list[str] = []

    verdict_section = _extract_section(markdown, "Verdict")
    verdict_block = _extract_first_fenced_block(verdict_section, "yaml")
    verdict: dict[str, Any] = {}
    if verdict_block:
        parsed = yaml.safe_load(verdict_block)
        if isinstance(parsed, dict):
            verdict = parsed
    else:
        for line in verdict_section.splitlines():
            match = re.match(r"^\s*[-*]?\s*([A-Za-z0-9_]+)\s*:\s*(.+?)\s*$", line)
            if match:
                verdict[match.group(1).strip()] = match.group(2).strip()

    if "success" not in verdict:
        missing_fields.append("success")
    comparison = _extract_section(markdown, "Comparison With Claim").strip()
    if not comparison:
        missing_fields.append("comparison_with_claim")
    if missing_fields:
        raise MarkdownArtifactValidationError(
            "Analysis markdown missing required fields.",
            sorted(set(missing_fields)),
        )

    raw_analysis = {
        "claim_id": str(verdict.get("claim_id") or fallback_claim_id),
        "claim": str(verdict.get("claim") or fallback_claim),
        "success": _parse_bool(verdict.get("success")),
        "results": _parse_text_list(_extract_section(markdown, "Results")),
        "reasons": _parse_text_list(_extract_section(markdown, "Reasons")),
        "steps_taken": _parse_text_list(_extract_section(markdown, "Steps Taken")),
        "comparison_with_claim": comparison,
    }
    try:
        return AnalysisResult.model_validate(raw_analysis)
    except ValidationError as exc:
        raise MarkdownArtifactValidationError(
            "Parsed analysis markdown failed validation.",
            ["analysis_model_validation"],
        ) from exc


# ---------------------------------------------------------------------------
# Generic phase runner — creates a fresh ClaudeSDKClient session
# ---------------------------------------------------------------------------

@dataclass
class PhaseRunStatus:
    terminal_subtype: Optional[str]
    session_id: Optional[str]
    last_text_preview: str


async def _run_phase_text(
    *,
    claim_argument: ClaimArgument,
    phase_name: str,
    system_prompt: str,
    task_prompt: str,
    allowed_tools: list[str],
    disallowed_tools: list[str],
    artifact_dir: pathlib.Path,
    logger: logging.Logger,
    max_turns: int = 60,
    pre_hooks: list | None = None,
    post_hooks: list | None = None,
    include_mcp: bool = False,
    conda_env: Optional[str] = None,
) -> PhaseRunStatus:
    """
    Run a single agent phase that writes outputs into artifact files.
    """
    logger.info(f"[bold cyan]{'='*60}[/bold cyan]")
    logger.info(f"[bold cyan]PHASE: {phase_name}[/bold cyan]")
    logger.info(f"[bold cyan]{'='*60}[/bold cyan]")

    hooks_config: dict = {}
    pre_matchers = [HookMatcher(hooks=[block_kill_bash])]
    if pre_hooks:
        pre_matchers.extend(pre_hooks)
    hooks_config["PreToolUse"] = pre_matchers

    post_matchers = [HookMatcher(hooks=[bash_timeout_warning])]
    if post_hooks:
        post_matchers.extend(post_hooks)
    hooks_config["PostToolUse"] = post_matchers

    mcp_servers = {}
    if include_mcp:
        mcp_servers["utils"] = create_sdk_mcp_server(
            name="utilities", version="1.0.0", tools=[parse_pdf]
        )

    options = ClaudeAgentOptions(
        model=resolve_agent_model(claim_argument),
        system_prompt=system_prompt,
        mcp_servers=mcp_servers,
        allowed_tools=allowed_tools,
        disallowed_tools=disallowed_tools,
        cwd=artifact_dir,
        hooks=hooks_config,
        can_use_tool=deny_kill_bash,
        max_turns=max_turns,
    )

    prompt = task_prompt
    if conda_env:
        prompt += CONDA_ENV_PROMPT.format(conda_env=conda_env)

    terminal_subtype: Optional[str] = None
    terminal_session_id: Optional[str] = None
    last_text_preview = ""

    async with ClaudeSDKClient(options=options) as client:
        await client.query(prompt=prompt)
        logger.info(f"[bold green]Query sent to agent ({phase_name})[/bold green]")

        async for message in client.receive_messages():
            log_message_to_trace(logger, message)

            if isinstance(message, AssistantMessage):
                for block in message.content:
                    if isinstance(block, ToolUseBlock):
                        tool_input_str = json.dumps(block.input, default=str)[:200]
                        logger.info(
                            f"[bold magenta]🔨 [{phase_name}] Using tool:[/bold magenta] "
                            f"[cyan]{block.name}[/cyan]",
                        )
                        logger.debug(f"Tool input: {tool_input_str}...")
                    elif isinstance(block, ToolResultBlock):
                        logger.info(
                            f"[bold green]✅ [{phase_name}] Tool completed[/bold green]",
                        )
                    elif isinstance(block, TextBlock):
                        text_preview = block.text[:150].replace('\n', ' ')
                        logger.info(
                            f"[bold blue]💭 [{phase_name}]:[/bold blue] {text_preview}...",
                        )
                        logger.debug(f"Full agent text: {block.text}")
                        last_text_preview = text_preview

            subtype = getattr(message, "subtype", None)
            if subtype:
                terminal_subtype = subtype
                terminal_session_id = getattr(message, "session_id", terminal_session_id)
                if subtype == "success" or subtype.startswith("error"):
                    status = "success" if subtype == "success" else subtype
                    logger.info(f"[bold]🎯 [{phase_name}] completed: {status}[/bold]")
                    break

    logger.info(f"[bold cyan]END PHASE: {phase_name}[/bold cyan]")
    return PhaseRunStatus(
        terminal_subtype=terminal_subtype,
        session_id=terminal_session_id,
        last_text_preview=last_text_preview,
    )


async def _run_phase_markdown_with_validation(
    *,
    claim_argument: ClaimArgument,
    phase_name: str,
    system_prompt: str,
    task_prompt: str,
    artifact_path: pathlib.Path,
    parse_fn: Callable[[pathlib.Path], BaseModel],
    allowed_tools: list[str],
    disallowed_tools: list[str],
    artifact_dir: pathlib.Path,
    logger: logging.Logger,
    max_turns: int = 60,
    pre_hooks: list | None = None,
    post_hooks: list | None = None,
    include_mcp: bool = False,
    conda_env: Optional[str] = None,
    validation_retries: int = 1,
) -> BaseModel:
    """
    Run a phase that writes markdown artifacts, then parse/validate once with one repair round.
    """
    if validation_retries < 0:
        raise ValueError("validation_retries must be >= 0")

    attempts = validation_retries + 1
    parse_errors: list[str] = []
    missing_fields: list[str] = []
    last_run_status: Optional[PhaseRunStatus] = None
    current_prompt = task_prompt

    for attempt in range(1, attempts + 1):
        last_run_status = await _run_phase_text(
            claim_argument=claim_argument,
            phase_name=phase_name,
            system_prompt=system_prompt,
            task_prompt=current_prompt,
            allowed_tools=allowed_tools,
            disallowed_tools=disallowed_tools,
            artifact_dir=artifact_dir,
            logger=logger,
            max_turns=max_turns,
            pre_hooks=pre_hooks,
            post_hooks=post_hooks,
            include_mcp=include_mcp,
            conda_env=conda_env,
        )

        try:
            parsed_model = parse_fn(artifact_path)
            parsed_cache_path = artifact_dir / f"{artifact_path.stem}.parsed.json"
            save_json(parsed_model, parsed_cache_path)
            return parsed_model
        except Exception as raw_exc:
            exc = raw_exc if isinstance(raw_exc, MarkdownArtifactValidationError) else (
                MarkdownArtifactValidationError(f"Parser error: {raw_exc}")
            )
            parse_errors.append(str(exc))
            missing_fields.extend(exc.missing_fields)

            if attempt >= attempts:
                phase_slug = re.sub(r"[^a-z0-9]+", "_", phase_name.lower()).strip("_")
                diag_path = artifact_dir / f"phase_error_{phase_slug}_artifact.json"
                diag_path.write_text(
                    json.dumps({
                        "phase_name": phase_name,
                        "artifact_path": artifact_path.as_posix(),
                        "validation_retries": validation_retries,
                        "attempts": attempt,
                        "errors": parse_errors[-5:],
                        "missing_fields": sorted(set(missing_fields)),
                        "terminal_subtype": (
                            last_run_status.terminal_subtype if last_run_status else None
                        ),
                        "session_id": (
                            last_run_status.session_id if last_run_status else None
                        ),
                        "last_text_preview": (
                            last_run_status.last_text_preview if last_run_status else ""
                        ),
                    }, indent=2, default=str),
                    encoding="utf-8",
                )
                raise RuntimeError(
                    f"{phase_name} markdown artifact validation failed after {attempt} attempt(s). "
                    f"Diagnostics saved to {diag_path}",
                ) from exc

            repair_lines = [
                "",
                "VALIDATION FEEDBACK:",
                f"- Output markdown path: {artifact_path.as_posix()}",
                "- Your previous file was missing required information.",
                "- Edit the existing markdown file in place (do NOT create a new path).",
                "- Keep the same section structure and fix only missing/invalid fields.",
            ]
            if missing_fields:
                repair_lines.append(
                    "- Missing fields: " + ", ".join(sorted(set(missing_fields))),
                )
            repair_lines.append("- Parser error: " + str(exc))
            current_prompt = task_prompt + "\n" + "\n".join(repair_lines)


async def _run_phase(
    *,
    claim_argument: ClaimArgument,
    phase_name: str,
    system_prompt: str,
    task_prompt: str,
    output_schema: dict,
    allowed_tools: list[str],
    disallowed_tools: list[str],
    artifact_dir: pathlib.Path,
    logger: logging.Logger,
    max_turns: int = 60,
    pre_hooks: list | None = None,
    post_hooks: list | None = None,
    include_mcp: bool = False,
    conda_env: Optional[str] = None,
    structured_output_requeries: int = 2,
    requery_on_subtypes: tuple[str, ...] = ("error_max_structured_output_retries",),
) -> dict:
    """
    Run a single agent phase and return the structured output dict.

    Each call creates a fresh ClaudeSDKClient with phase-specific config.
    """
    logger.info(f"[bold cyan]{'='*60}[/bold cyan]")
    logger.info(f"[bold cyan]PHASE: {phase_name}[/bold cyan]")
    logger.info(f"[bold cyan]{'='*60}[/bold cyan]")

    hooks_config: dict = {}
    pre_matchers = [HookMatcher(hooks=[block_kill_bash])]
    if pre_hooks:
        pre_matchers.extend(pre_hooks)
    hooks_config["PreToolUse"] = pre_matchers

    post_matchers = [HookMatcher(hooks=[bash_timeout_warning])]
    if post_hooks:
        post_matchers.extend(post_hooks)
    hooks_config["PostToolUse"] = post_matchers

    mcp_servers = {}
    if include_mcp:
        mcp_servers["utils"] = create_sdk_mcp_server(
            name="utilities", version="1.0.0", tools=[parse_pdf]
        )

    options = ClaudeAgentOptions(
        model=resolve_agent_model(claim_argument),
        system_prompt=system_prompt,
        mcp_servers=mcp_servers,
        allowed_tools=allowed_tools,
        disallowed_tools=disallowed_tools,
        cwd=artifact_dir,
        hooks=hooks_config,
        can_use_tool=deny_kill_bash,
        max_turns=max_turns,
        output_format={"type": "json_schema", "schema": output_schema},
    )

    if structured_output_requeries < 0:
        raise ValueError("structured_output_requeries must be >= 0")

    max_attempts = structured_output_requeries + 1
    base_prompt = task_prompt
    if conda_env:
        base_prompt += CONDA_ENV_PROMPT.format(conda_env=conda_env)

    phase_errors: list[str] = []
    last_text_preview = ""
    terminal_subtype: Optional[str] = None
    terminal_session_id: Optional[str] = None

    attempts_used = 0
    for attempt in range(1, max_attempts + 1):
        attempts_used = attempt
        structured_output = None
        attempt_errors: list[str] = []
        attempt_terminal_subtype: Optional[str] = None
        attempt_session_id: Optional[str] = None
        attempt_prompt = base_prompt

        if attempt > 1:
            schema_reminder = _build_schema_reminder(output_schema)
            retry_guidance = (
                "\n\nIMPORTANT: Your previous response did not satisfy the required output schema.\n"
                "Return ONLY structured output that exactly matches the schema at ROOT level.\n"
                "Do not omit required keys. Do not add wrappers.\n\n"
                f"{schema_reminder}\n"
            )
            if phase_errors:
                retry_guidance += (
                    "Previous validation errors:\n- "
                    + "\n- ".join(phase_errors[-3:])
                    + "\n"
                )
            attempt_prompt += retry_guidance
            logger.warning(
                f"[{phase_name}] Structured-output retry attempt "
                f"{attempt}/{max_attempts}",
            )

        async with ClaudeSDKClient(options=options) as client:
            await client.query(prompt=attempt_prompt)
            logger.info(
                f"[bold green]Query sent to agent ({phase_name}, attempt {attempt}/{max_attempts})[/bold green]",
            )

            async for message in client.receive_messages():
                log_message_to_trace(logger, message)

                if isinstance(message, AssistantMessage):
                    for block in message.content:
                        if isinstance(block, ToolUseBlock):
                            tool_input_str = json.dumps(block.input, default=str)[:200]
                            logger.info(
                                f"[bold magenta]🔨 [{phase_name}] Using tool:[/bold magenta] "
                                f"[cyan]{block.name}[/cyan]",
                            )
                            logger.debug(f"Tool input: {tool_input_str}...")
                        elif isinstance(block, ToolResultBlock):
                            logger.info(
                                f"[bold green]✅ [{phase_name}] Tool completed[/bold green]",
                            )
                        elif isinstance(block, TextBlock):
                            text_preview = block.text[:150].replace('\n', ' ')
                            logger.info(
                                f"[bold blue]💭 [{phase_name}]:[/bold blue] {text_preview}...",
                            )
                            logger.debug(f"Full agent text: {block.text}")
                            last_text_preview = text_preview

                # Capture schema mismatch errors echoed as tool results
                msg_content = getattr(message, "content", None)
                if isinstance(msg_content, list):
                    for block in msg_content:
                        if isinstance(block, ToolResultBlock) and getattr(block, "is_error", False):
                            err = str(getattr(block, "content", "")).strip()
                            if (
                                "Output does not match required schema" in err
                                or "required property" in err
                                or "schema" in err.lower()
                            ):
                                attempt_errors.append(err[:1000])

                if hasattr(message, 'structured_output') and message.structured_output:
                    structured_output = message.structured_output
                    logger.info(f"[{phase_name}] Structured output received")

                subtype = getattr(message, "subtype", None)
                if subtype:
                    attempt_terminal_subtype = subtype
                    attempt_session_id = getattr(message, "session_id", attempt_session_id)
                    if subtype == "success" or subtype.startswith("error"):
                        status = "success" if subtype == "success" else subtype
                        logger.info(f"[bold]🎯 [{phase_name}] completed: {status}[/bold]")
                        break

        terminal_subtype = attempt_terminal_subtype
        terminal_session_id = attempt_session_id or terminal_session_id

        if structured_output:
            logger.info(f"[bold cyan]END PHASE: {phase_name}[/bold cyan]")
            return structured_output

        if attempt_errors:
            phase_errors.extend(attempt_errors)

        is_retryable_subtype = attempt_terminal_subtype in requery_on_subtypes
        should_retry = (
            attempt < max_attempts
            and (
                is_retryable_subtype
                or bool(attempt_errors)
                or attempt_terminal_subtype == "success"
            )
        )
        if should_retry:
            continue
        break

    diagnostics = PhaseRetryDiagnostics(
        phase_name=phase_name,
        attempts=attempts_used,
        terminal_subtype=terminal_subtype,
        session_id=terminal_session_id,
        schema_errors=phase_errors[-5:],
        last_text_preview=last_text_preview,
        requery_limit=structured_output_requeries,
    )
    phase_slug = re.sub(r"[^a-z0-9]+", "_", phase_name.lower()).strip("_")
    diag_path = artifact_dir / f"phase_error_{phase_slug}.json"
    diag_path.write_text(
        json.dumps(diagnostics.to_dict(), indent=2, default=str),
        encoding="utf-8",
    )
    logger.error(
        f"[{phase_name}] Failed to produce structured output after {attempts_used} attempts. "
        f"Diagnostics saved to {diag_path}",
    )
    logger.info(f"[bold cyan]END PHASE: {phase_name}[/bold cyan]")
    raise PhaseStructuredOutputError(diagnostics)


def _format_validation_error_summary(error: ValidationError, max_items: int = 8) -> str:
    """Convert Pydantic validation errors into compact, actionable bullets."""
    lines: list[str] = []
    for item in error.errors()[:max_items]:
        loc = ".".join(str(part) for part in item.get("loc", [])) or "<root>"
        msg = item.get("msg", "validation error")
        err_type = item.get("type", "unknown")
        lines.append(f"{loc}: {msg} ({err_type})")
    remaining = len(error.errors()) - min(len(error.errors()), max_items)
    if remaining > 0:
        lines.append(f"... and {remaining} more error(s)")
    return "\n".join(lines)


def _schema_required_keys(output_schema: dict) -> list[str]:
    required = output_schema.get("required", [])
    if isinstance(required, list):
        return [str(k) for k in required]
    return []


def _schema_type_hint(prop_spec: dict) -> str:
    if not isinstance(prop_spec, dict):
        return "value"
    if "type" in prop_spec:
        t = prop_spec["type"]
        if isinstance(t, list):
            return "|".join(str(x) for x in t)
        return str(t)
    if "enum" in prop_spec and isinstance(prop_spec["enum"], list):
        return "enum(" + ", ".join(str(x) for x in prop_spec["enum"][:4]) + ")"
    if "anyOf" in prop_spec and isinstance(prop_spec["anyOf"], list):
        parts = []
        for option in prop_spec["anyOf"][:4]:
            if isinstance(option, dict) and "type" in option:
                parts.append(str(option["type"]))
        if parts:
            return "|".join(parts)
    return "value"


def _build_schema_reminder(output_schema: dict, max_fields: int = 12) -> str:
    required_keys = _schema_required_keys(output_schema)
    properties = output_schema.get("properties", {})
    if not isinstance(properties, dict):
        properties = {}

    fields = required_keys or list(properties.keys())
    fields = [str(f) for f in fields[:max_fields]]

    if not fields:
        return (
            "Schema reminder:\n"
            "- Return one JSON object at ROOT that matches the required schema.\n"
            "- Do NOT wrap with `parameters`.\n"
        )

    lines = [
        "Schema reminder:",
        "- Return ONE JSON object at ROOT (no wrapper).",
        "- Do NOT wrap output under `parameters`.",
        "- Required root shape:",
        "{",
    ]
    for key in fields:
        hint = _schema_type_hint(properties.get(key, {}))
        lines.append(f'  "{key}": <{hint}>,')
    lines.append("}")
    return "\n".join(lines)


def _normalize_structured_output_shape(
    output: dict,
    output_schema: dict,
) -> tuple[dict, bool, list[str]]:
    """
    Normalize common wrapper shape {"parameters": {...}} to root schema shape.

    Returns (normalized_output, wrapper_applied, original_top_level_keys).
    """
    if not isinstance(output, dict):
        return output, False, []

    top_level_keys = [str(k) for k in output.keys()]
    inner = output.get("parameters")
    if not isinstance(inner, dict):
        return output, False, top_level_keys

    required = set(_schema_required_keys(output_schema))
    root_keys = set(output.keys())
    inner_keys = set(inner.keys())

    if required:
        if required.issubset(inner_keys) and not required.issubset(root_keys):
            return inner, True, top_level_keys
    else:
        props = output_schema.get("properties", {})
        prop_keys = set(props.keys()) if isinstance(props, dict) else set()
        if prop_keys and len(prop_keys.intersection(inner_keys)) > len(prop_keys.intersection(root_keys)):
            return inner, True, top_level_keys

    return output, False, top_level_keys


async def _run_phase_with_validation(
    *,
    claim_argument: ClaimArgument,
    phase_name: str,
    system_prompt: str,
    task_prompt: str,
    output_schema: dict,
    model_cls: Type[BaseModel],
    allowed_tools: list[str],
    disallowed_tools: list[str],
    artifact_dir: pathlib.Path,
    logger: logging.Logger,
    max_turns: int = 60,
    pre_hooks: list | None = None,
    post_hooks: list | None = None,
    include_mcp: bool = False,
    conda_env: Optional[str] = None,
    structured_output_requeries: int = 2,
    requery_on_subtypes: tuple[str, ...] = ("error_max_structured_output_retries",),
    validation_retries: int = 2,
):
    """Run a phase, validate output, and request targeted schema repair on validation errors."""
    if validation_retries < 0:
        raise ValueError("validation_retries must be >= 0")

    max_validation_attempts = validation_retries + 1
    validation_errors: list[str] = []
    current_prompt = task_prompt
    schema_reminder = _build_schema_reminder(output_schema)
    last_top_level_keys: list[str] = []
    last_detected_wrapper_shape = False

    for attempt in range(1, max_validation_attempts + 1):
        output = await _run_phase(
            claim_argument=claim_argument,
            phase_name=phase_name,
            system_prompt=system_prompt,
            task_prompt=current_prompt,
            output_schema=output_schema,
            allowed_tools=allowed_tools,
            disallowed_tools=disallowed_tools,
            artifact_dir=artifact_dir,
            logger=logger,
            max_turns=max_turns,
            pre_hooks=pre_hooks,
            post_hooks=post_hooks,
            include_mcp=include_mcp,
            conda_env=conda_env,
            structured_output_requeries=structured_output_requeries,
            requery_on_subtypes=requery_on_subtypes,
        )
        normalized_output, wrapper_applied, top_level_keys = _normalize_structured_output_shape(
            output,
            output_schema,
        )
        last_top_level_keys = top_level_keys
        last_detected_wrapper_shape = wrapper_applied
        if wrapper_applied:
            logger.warning(
                f"[{phase_name}] Detected wrapped structured output under `parameters`; "
                "normalizing before validation.",
            )
        try:
            return model_cls.model_validate(normalized_output)
        except ValidationError as exc:
            summary = _format_validation_error_summary(exc)
            validation_errors.append(summary)
            detected_wrapper_shape = (
                isinstance(output, dict)
                and isinstance(output.get("parameters"), dict)
            )
            last_detected_wrapper_shape = last_detected_wrapper_shape or detected_wrapper_shape

            if attempt >= max_validation_attempts:
                phase_slug = re.sub(r"[^a-z0-9]+", "_", phase_name.lower()).strip("_")
                diag_path = artifact_dir / f"phase_error_{phase_slug}_validation.json"
                diag_path.write_text(
                    json.dumps({
                        "phase_name": phase_name,
                        "attempts": attempt,
                        "validation_retries": validation_retries,
                        "errors": validation_errors[-5:],
                        "detected_wrapper_shape": last_detected_wrapper_shape,
                        "top_level_keys": last_top_level_keys,
                        "expected_required_keys": _schema_required_keys(output_schema),
                    }, indent=2, default=str),
                    encoding="utf-8",
                )
                raise RuntimeError(
                    f"{phase_name} output failed Pydantic validation after {attempt} attempt(s). "
                    f"Diagnostics saved to {diag_path}",
                ) from exc

            logger.warning(
                f"[{phase_name}] Validation failed for structured output "
                f"(attempt {attempt}/{max_validation_attempts}); requesting repaired object.",
            )
            wrapper_note = ""
            if detected_wrapper_shape:
                wrapper_note = (
                    "\nWrapper issue detected: your output used a `parameters` wrapper.\n"
                    "Do NOT wrap fields under `parameters`; place required fields at ROOT.\n"
                )
            current_prompt = (
                task_prompt
                + "\n\nVALIDATION FEEDBACK:\n"
                + "Your previous structured output failed validation.\n"
                + "Return ONLY a corrected object that matches the required schema exactly.\n"
                + "Do not add commentary, markdown, or extra keys.\n"
                + wrapper_note
                + "\n"
                + schema_reminder
                + "\n"
                + "Validation errors:\n"
                + summary
            )


# ---------------------------------------------------------------------------
# Phase 1: PLAN
# ---------------------------------------------------------------------------

async def run_plan_phase(
    claim_argument: ClaimArgument,
    artifact_dir: pathlib.Path,
    agent_view_dir: pathlib.Path,
    logger: logging.Logger,
    phase_name: str = "PLAN",
    recovery_context: str = "",
) -> SimulationPlan:
    """Agent reads claim/paper/files and writes/returns a SimulationPlan from markdown."""
    plan_markdown_path = _phase_markdown_path(artifact_dir, PLAN_MARKDOWN_FILE)
    task_prompt = PLAN_TASK_PROMPT.format(
        claim=claim_argument.claim,
        agent_view_dir=agent_view_dir.as_posix(),
        artifact_dir=artifact_dir.as_posix(),
        plan_markdown_path=plan_markdown_path.as_posix(),
    )
    if recovery_context:
        task_prompt += (
            "\n\nRECOVERY CONTEXT:\n"
            "A prior execution round had failures. Adjust the plan to fix them.\n"
            f"{recovery_context}"
        )

    plan = await _run_phase_markdown_with_validation(
        claim_argument=claim_argument,
        phase_name=phase_name,
        system_prompt=PLAN_SYSTEM_PROMPT,
        task_prompt=task_prompt,
        artifact_path=plan_markdown_path,
        parse_fn=lambda path: _parse_plan_markdown(path, claim_argument.claim_id),
        allowed_tools=[
            "Task", "Bash", "Read", "Write", "Edit", "Glob", "Grep",
            "WebFetch", "WebSearch", "mcp__utils__ParsePDF",
        ],
        disallowed_tools=["KillBash"],
        artifact_dir=artifact_dir,
        logger=logger,
        max_turns=50,
        pre_hooks=[HookMatcher(hooks=[block_simulations_in_plan])],
        include_mcp=True,
        conda_env=claim_argument.conda_env,
        validation_retries=1,
    )

    # Ensure claim_id is set
    assert isinstance(plan, SimulationPlan)
    if not plan.claim_id:
        plan.claim_id = claim_argument.claim_id
    return plan


# ---------------------------------------------------------------------------
# Phase 2: SETUP
# ---------------------------------------------------------------------------

async def run_setup_phase(
    claim_argument: ClaimArgument,
    artifact_dir: pathlib.Path,
    agent_view_dir: pathlib.Path,
    plan: SimulationPlan,
    logger: logging.Logger,
    phase_name: str = "SETUP",
) -> SetupResult:
    """Agent installs packages, prepares environment."""
    _ = plan  # Parsed plan drives EXECUTE; setup phase reads canonical plan.md path.
    plan_markdown_path = _phase_markdown_path(artifact_dir, PLAN_MARKDOWN_FILE)
    setup_markdown_path = _phase_markdown_path(artifact_dir, SETUP_MARKDOWN_FILE)
    task_prompt = SETUP_TASK_PROMPT.format(
        plan_markdown_path=plan_markdown_path.as_posix(),
        setup_markdown_path=setup_markdown_path.as_posix(),
        agent_view_dir=agent_view_dir.as_posix(),
        artifact_dir=artifact_dir.as_posix(),
    )

    result = await _run_phase_markdown_with_validation(
        claim_argument=claim_argument,
        phase_name=phase_name,
        system_prompt=SETUP_SYSTEM_PROMPT,
        task_prompt=task_prompt,
        artifact_path=setup_markdown_path,
        parse_fn=_parse_setup_markdown,
        allowed_tools=[
            "Task", "Bash", "Read", "Write", "Edit", "Glob", "Grep",
        ],
        disallowed_tools=["KillBash", "WebFetch", "WebSearch"],
        artifact_dir=artifact_dir,
        logger=logger,
        max_turns=80,
        conda_env=claim_argument.conda_env,
        validation_retries=1,
    )
    assert isinstance(result, SetupResult)
    return result


# ---------------------------------------------------------------------------
# Phase 3: EXECUTE (Python subprocess, no agent)
# ---------------------------------------------------------------------------

async def execute_simulation_command(
    command: str,
    working_directory: str,
    timeout_minutes: int,
    env_vars: dict[str, str],
    conda_env: Optional[str],
    artifact_dir: pathlib.Path,
    step_id: str,
    logger: logging.Logger,
) -> SimulationStepResult:
    """
    Execute a single simulation command as a subprocess.

    No agent is involved — this is pure Python orchestration.
    """
    logger.info(f"[bold yellow]EXECUTE [{step_id}]:[/bold yellow] {command}")
    logger.info(f"  working_directory: {working_directory}")
    logger.info(f"  timeout: {timeout_minutes} min")

    # Build the full command, wrapping in conda if needed
    if conda_env:
        full_command = f"conda run --no-capture-output -n {conda_env} bash -c {_shell_quote(command)}"
    else:
        full_command = command

    # For python/python3 execution, force an unset CUDA_VISIBLE_DEVICES to avoid stale masking.
    if _command_includes_python(command):
        full_command = f"env -u CUDA_VISIBLE_DEVICES {full_command}"
        logger.info(f"[{step_id}] Applied env -u CUDA_VISIBLE_DEVICES for python command")

    # Merge environment
    env = os.environ.copy()
    env.update(env_vars)

    start = asyncio.get_event_loop().time()
    outcome = "success"
    exit_code = -1
    stdout_data = b""
    stderr_data = b""

    try:
        proc = await asyncio.create_subprocess_shell(
            full_command,
            cwd=working_directory,
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )

        try:
            stdout_data, stderr_data = await asyncio.wait_for(
                proc.communicate(),
                timeout=timeout_minutes * 60,
            )
            exit_code = proc.returncode or 0
            outcome = "success" if exit_code == 0 else "failure"
        except asyncio.TimeoutError:
            logger.warning(f"[{step_id}] Command timed out after {timeout_minutes} min")
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except (ProcessLookupError, OSError):
                proc.kill()
            try:
                stdout_data, stderr_data = await asyncio.wait_for(
                    proc.communicate(), timeout=10
                )
            except Exception:
                pass
            exit_code = -1
            outcome = "timeout"

    except Exception as e:
        logger.error(f"[{step_id}] Failed to start command: {e}")
        outcome = "failure"
        stderr_data = str(e).encode()

    elapsed = asyncio.get_event_loop().time() - start

    # Decode and truncate output
    stdout_str = stdout_data.decode("utf-8", errors="replace")
    stderr_str = stderr_data.decode("utf-8", errors="replace")
    stdout_tail = "\n".join(stdout_str.splitlines()[-200:])
    stderr_tail = "\n".join(stderr_str.splitlines()[-100:])

    # Save full logs
    stdout_log = artifact_dir / f"{step_id}_stdout.log"
    stderr_log = artifact_dir / f"{step_id}_stderr.log"
    stdout_log.write_text(stdout_str, encoding="utf-8")
    stderr_log.write_text(stderr_str, encoding="utf-8")

    # Collect output files in working directory
    wd = pathlib.Path(working_directory)
    output_files = []
    if wd.exists():
        try:
            output_files = [
                str(f.relative_to(wd))
                for f in wd.iterdir()
                if f.is_file()
            ]
        except Exception:
            pass

    logger.info(f"[{step_id}] outcome={outcome}, exit_code={exit_code}, "
                f"runtime={elapsed:.1f}s")

    return SimulationStepResult(
        step_id=step_id,
        command=command,
        outcome=outcome,
        exit_code=exit_code,
        stdout_tail=stdout_tail,
        stderr_tail=stderr_tail,
        runtime_seconds=elapsed,
        output_files=output_files,
    )


def _shell_quote(s: str) -> str:
    """Quote a string for safe shell use."""
    return "'" + s.replace("'", "'\"'\"'") + "'"


def _command_includes_python(command: str) -> bool:
    """Return True when shell command text includes python or python3 token."""
    return re.search(r"(^|[;&|()\s])python3?([;&|()\s]|$)", command) is not None


# ---------------------------------------------------------------------------
# DIAGNOSE phase
# ---------------------------------------------------------------------------

async def run_diagnose_phase(
    claim_argument: ClaimArgument,
    step: SimulationCommand,
    result: SimulationStepResult,
    attempt: int,
    step_results: dict[str, SimulationStepResult],
    artifact_dir: pathlib.Path,
    logger: logging.Logger,
    conda_env: Optional[str] = None,
) -> FailureDiagnosis:
    """Agent examines failure, fixes files, recommends action."""
    task_prompt = DIAGNOSE_TASK_PROMPT.format(
        step_id=step.step_id,
        command=step.command,
        working_directory=step.working_directory,
        description=step.description,
        exit_code=result.exit_code,
        attempt=attempt,
        max_attempts=MAX_RETRIES,
        stdout_tail=result.stdout_tail,
        stderr_tail=result.stderr_tail,
        previous_results=format_step_results_for_prompt(step_results),
        artifact_dir=artifact_dir.as_posix(),
    )

    return await _run_phase_with_validation(
        claim_argument=claim_argument,
        phase_name=f"DIAGNOSE ({step.step_id}, attempt {attempt})",
        system_prompt=DIAGNOSE_SYSTEM_PROMPT,
        task_prompt=task_prompt,
        output_schema=FailureDiagnosis.model_json_schema(),
        model_cls=FailureDiagnosis,
        allowed_tools=[
            "Task", "Bash", "Read", "Write", "Edit", "Glob", "Grep",
        ],
        disallowed_tools=["KillBash", "WebFetch", "WebSearch"],
        artifact_dir=artifact_dir,
        logger=logger,
        max_turns=40,
        conda_env=conda_env,
    )


# ---------------------------------------------------------------------------
# Phase 4: ANALYZE
# ---------------------------------------------------------------------------

async def run_analyze_phase(
    claim_argument: ClaimArgument,
    artifact_dir: pathlib.Path,
    plan: SimulationPlan,
    step_results: dict[str, SimulationStepResult],
    logger: logging.Logger,
    phase_name: str = "ANALYZE",
) -> AnalysisResult:
    """Agent examines outputs and produces final analysis."""
    analysis_markdown_path = _phase_markdown_path(artifact_dir, ANALYSIS_MARKDOWN_FILE)
    task_prompt = ANALYZE_TASK_PROMPT.format(
        claim=claim_argument.claim,
        execution_summary=format_execution_summary(plan, step_results),
        artifact_dir=artifact_dir.as_posix(),
        analysis_markdown_path=analysis_markdown_path.as_posix(),
    )

    result = await _run_phase_markdown_with_validation(
        claim_argument=claim_argument,
        phase_name=phase_name,
        system_prompt=ANALYZE_SYSTEM_PROMPT,
        task_prompt=task_prompt,
        artifact_path=analysis_markdown_path,
        parse_fn=lambda path: _parse_analysis_markdown(
            path,
            claim_argument.claim_id,
            claim_argument.claim,
        ),
        allowed_tools=[
            "Task", "Bash", "Read", "Write", "Glob", "Grep",
            "mcp__utils__ParsePDF",
        ],
        disallowed_tools=["KillBash"],
        artifact_dir=artifact_dir,
        logger=logger,
        max_turns=60,
        include_mcp=True,
        conda_env=claim_argument.conda_env,
        validation_retries=1,
    )

    assert isinstance(result, AnalysisResult)
    if not result.claim_id:
        result.claim_id = claim_argument.claim_id
    if not result.claim:
        result.claim = claim_argument.claim
    return result


# ---------------------------------------------------------------------------
# Map AnalysisResult -> ReproductionResult
# ---------------------------------------------------------------------------

def map_to_reproduction_result(analysis: AnalysisResult) -> ReproductionResult:
    return ReproductionResult(
        claim_id=analysis.claim_id,
        claim=analysis.claim,
        success=analysis.success,
        results=analysis.results,
        reasons=analysis.reasons,
        steps_taken=analysis.steps_taken,
    )


# ---------------------------------------------------------------------------
# Object-oriented orchestration components
# ---------------------------------------------------------------------------

ORCHESTRATOR_V2_ENV = "AUTOMAT_ORCHESTRATOR_V2"


def _collect_failed_step_ids(
    step_results: dict[str, SimulationStepResult],
) -> list[str]:
    """Return step IDs that did not succeed."""
    return sorted([
        step_id for step_id, result in step_results.items()
        if result.outcome != "success"
    ])


def _save_round_output(
    artifact_dir: pathlib.Path,
    base_name: str,
    data: BaseModel | dict,
    round_idx: int,
) -> None:
    """Save both the canonical file and a per-round snapshot."""
    save_json(data, artifact_dir / f"{base_name}.json")
    save_json(data, artifact_dir / f"{base_name}_round{round_idx}.json")


async def execute_plan_steps(
    *,
    plan: SimulationPlan,
    claim_argument: ClaimArgument,
    artifact_dir: pathlib.Path,
    logger: logging.Logger,
    round_idx: int = 1,
) -> dict[str, SimulationStepResult]:
    """Execute all simulation steps in dependency order."""
    step_results: dict[str, SimulationStepResult] = {}
    ordered_steps = topological_sort(plan.simulation_steps)

    for step in ordered_steps:
        # Check dependencies
        deps_met = all(
            step_results.get(dep) and step_results[dep].outcome == "success"
            for dep in step.depends_on
            if dep in {s.step_id for s in plan.simulation_steps}
        )
        if not deps_met:
            logger.warning(f"[{step.step_id}] Skipping — dependencies not met")
            step_results[step.step_id] = SimulationStepResult(
                step_id=step.step_id,
                command=step.command,
                outcome="failure",
                exit_code=-1,
                stdout_tail="",
                stderr_tail="Skipped: dependencies not met",
                runtime_seconds=0,
            )
            continue

        current_command = step.command
        current_working_dir = step.working_directory

        for attempt in range(1, MAX_RETRIES + 1):
            result = await execute_simulation_command(
                command=current_command,
                working_directory=current_working_dir,
                timeout_minutes=step.timeout_minutes,
                env_vars=step.env_vars,
                conda_env=claim_argument.conda_env,
                artifact_dir=artifact_dir,
                step_id=step.step_id,
                logger=logger,
            )
            step_results[step.step_id] = result

            if result.outcome == "success":
                break

            if attempt < MAX_RETRIES:
                logger.info(f"[{step.step_id}] Failed (attempt {attempt}/{MAX_RETRIES}), "
                            "running DIAGNOSE phase...")
                diagnosis = await run_diagnose_phase(
                    claim_argument=claim_argument,
                    step=step,
                    result=result,
                    attempt=attempt,
                    step_results=step_results,
                    artifact_dir=artifact_dir,
                    logger=logger,
                    conda_env=claim_argument.conda_env,
                )
                save_json(
                    diagnosis,
                    artifact_dir / (
                        f"diagnosis_round{round_idx}_{step.step_id}_attempt{attempt}.json"
                    ),
                )

                if diagnosis.action == "abort":
                    logger.warning(f"[{step.step_id}] Diagnosis: abort")
                    break
                elif diagnosis.action == "skip":
                    logger.warning(f"[{step.step_id}] Diagnosis: skip")
                    break
                elif diagnosis.action == "retry_modified":
                    if diagnosis.modified_command:
                        current_command = diagnosis.modified_command
                        logger.info(f"[{step.step_id}] Modified command: {current_command}")
                    if diagnosis.modified_working_directory:
                        current_working_dir = diagnosis.modified_working_directory
                        logger.info(f"[{step.step_id}] Modified working dir: {current_working_dir}")
                # retry_same: just loop again with same command

    return step_results


class PhaseRunner:
    """Object wrapper for PLAN/SETUP/DIAGNOSE/ANALYZE phases."""

    def __init__(
        self,
        claim_argument: ClaimArgument,
        artifact_dir: pathlib.Path,
        agent_view_dir: pathlib.Path,
        logger: logging.Logger,
    ):
        self.claim_argument = claim_argument
        self.artifact_dir = artifact_dir
        self.agent_view_dir = agent_view_dir
        self.logger = logger

    async def run_plan(
        self,
        *,
        phase_name: str = "PLAN",
        recovery_context: str = "",
    ) -> SimulationPlan:
        return await run_plan_phase(
            claim_argument=self.claim_argument,
            artifact_dir=self.artifact_dir,
            agent_view_dir=self.agent_view_dir,
            logger=self.logger,
            phase_name=phase_name,
            recovery_context=recovery_context,
        )

    async def run_setup(
        self,
        plan: SimulationPlan,
        *,
        phase_name: str = "SETUP",
    ) -> SetupResult:
        return await run_setup_phase(
            claim_argument=self.claim_argument,
            artifact_dir=self.artifact_dir,
            agent_view_dir=self.agent_view_dir,
            plan=plan,
            logger=self.logger,
            phase_name=phase_name,
        )

    async def run_diagnose(
        self,
        *,
        step: SimulationCommand,
        result: SimulationStepResult,
        attempt: int,
        step_results: dict[str, SimulationStepResult],
    ) -> FailureDiagnosis:
        return await run_diagnose_phase(
            claim_argument=self.claim_argument,
            step=step,
            result=result,
            attempt=attempt,
            step_results=step_results,
            artifact_dir=self.artifact_dir,
            logger=self.logger,
            conda_env=self.claim_argument.conda_env,
        )

    async def run_analyze(
        self,
        *,
        plan: SimulationPlan,
        step_results: dict[str, SimulationStepResult],
        phase_name: str = "ANALYZE",
    ) -> AnalysisResult:
        return await run_analyze_phase(
            claim_argument=self.claim_argument,
            artifact_dir=self.artifact_dir,
            plan=plan,
            step_results=step_results,
            logger=self.logger,
            phase_name=phase_name,
        )


class ExecutionEngine:
    """Object wrapper for command execution and per-step retry/diagnose."""

    def __init__(
        self,
        claim_argument: ClaimArgument,
        artifact_dir: pathlib.Path,
        logger: logging.Logger,
        phase_runner: PhaseRunner,
    ):
        self.claim_argument = claim_argument
        self.artifact_dir = artifact_dir
        self.logger = logger
        self.phase_runner = phase_runner

    async def execute_plan(
        self,
        *,
        plan: SimulationPlan,
        round_idx: int,
    ) -> dict[str, SimulationStepResult]:
        step_results: dict[str, SimulationStepResult] = {}
        ordered_steps = topological_sort(plan.simulation_steps)

        for step in ordered_steps:
            deps_met = all(
                step_results.get(dep) and step_results[dep].outcome == "success"
                for dep in step.depends_on
                if dep in {s.step_id for s in plan.simulation_steps}
            )
            if not deps_met:
                self.logger.warning(f"[{step.step_id}] Skipping — dependencies not met")
                step_results[step.step_id] = SimulationStepResult(
                    step_id=step.step_id,
                    command=step.command,
                    outcome="failure",
                    exit_code=-1,
                    stdout_tail="",
                    stderr_tail="Skipped: dependencies not met",
                    runtime_seconds=0,
                )
                continue

            current_command = step.command
            current_working_dir = step.working_directory

            for attempt in range(1, MAX_RETRIES + 1):
                result = await execute_simulation_command(
                    command=current_command,
                    working_directory=current_working_dir,
                    timeout_minutes=step.timeout_minutes,
                    env_vars=step.env_vars,
                    conda_env=self.claim_argument.conda_env,
                    artifact_dir=self.artifact_dir,
                    step_id=step.step_id,
                    logger=self.logger,
                )
                step_results[step.step_id] = result

                if result.outcome == "success":
                    break

                if attempt < MAX_RETRIES:
                    self.logger.info(
                        f"[{step.step_id}] Failed (attempt {attempt}/{MAX_RETRIES}), "
                        "running DIAGNOSE phase...",
                    )
                    diagnosis = await self.phase_runner.run_diagnose(
                        step=step,
                        result=result,
                        attempt=attempt,
                        step_results=step_results,
                    )
                    save_json(
                        diagnosis,
                        self.artifact_dir / (
                            f"diagnosis_round{round_idx}_{step.step_id}_attempt{attempt}.json"
                        ),
                    )

                    if diagnosis.action == "abort":
                        self.logger.warning(f"[{step.step_id}] Diagnosis: abort")
                        break
                    elif diagnosis.action == "skip":
                        self.logger.warning(f"[{step.step_id}] Diagnosis: skip")
                        break
                    elif diagnosis.action == "retry_modified":
                        if diagnosis.modified_command:
                            current_command = diagnosis.modified_command
                            self.logger.info(
                                f"[{step.step_id}] Modified command: {current_command}",
                            )
                        if diagnosis.modified_working_directory:
                            current_working_dir = diagnosis.modified_working_directory
                            self.logger.info(
                                f"[{step.step_id}] Modified working dir: {current_working_dir}",
                            )
                    # retry_same: keep current command

        return step_results


class OrchestratedWorkflow:
    """State-driven object wrapper for orchestrated reproduction runs."""

    def __init__(
        self,
        claim_argument: ClaimArgument,
        max_recovery_rounds: int = 0,
    ):
        self.claim_argument = claim_argument
        self.max_recovery_rounds = max(0, int(max_recovery_rounds))

    async def run(self) -> ReproductionResult:
        start_time = datetime.now()
        start_time_str = start_time.strftime("%Y%m%d_%H%M%S")
        total_rounds = self.max_recovery_rounds + 1

        base_dir = pathlib.Path(self.claim_argument.base_dir)
        tmp_dir, agent_view_dir, artifact_dir = setup_tmp_sandbox(
            self.claim_argument, start_time_str, base_dir,
            agent_tag="automat",
            model=resolve_agent_model(self.claim_argument),
        )

        logger = setup_logging(artifact_dir, "automat", console, ("docling", "docling_core"))
        logger.info("[bold cyan]Starting orchestrated claim reproduction[/bold cyan]")
        logger.info(f"Claim ID: [yellow]{self.claim_argument.claim_id}[/yellow]")
        logger.info(f"Sandbox: [blue]{tmp_dir}[/blue]")
        logger.info(
            f"Artifact directory: [blue]{artifact_dir}[/blue] -> {artifact_dir.resolve()}",
        )
        logger.debug(f"Claim text: {self.claim_argument.claim}")

        phase_runner = PhaseRunner(
            claim_argument=self.claim_argument,
            artifact_dir=artifact_dir,
            agent_view_dir=agent_view_dir,
            logger=logger,
        )
        execution_engine = ExecutionEngine(
            claim_argument=self.claim_argument,
            artifact_dir=artifact_dir,
            logger=logger,
            phase_runner=phase_runner,
        )

        try:
            recovery_context = ""
            plan: SimulationPlan | None = None
            step_results: dict[str, SimulationStepResult] = {}
            completed_round = 1

            for round_idx in range(1, total_rounds + 1):
                completed_round = round_idx
                suffix = (
                    f" (round {round_idx}/{total_rounds})"
                    if total_rounds > 1 else ""
                )

                plan = await phase_runner.run_plan(
                    phase_name=f"PLAN{suffix}",
                    recovery_context=recovery_context,
                )
                _save_round_output(artifact_dir, "plan", plan, round_idx)
                _save_markdown_round_snapshot(artifact_dir, PLAN_MARKDOWN_FILE, round_idx)
                logger.info(
                    f"[round {round_idx}] Plan saved with {len(plan.simulation_steps)} simulation steps",
                )

                setup = await phase_runner.run_setup(
                    plan=plan,
                    phase_name=f"SETUP{suffix}",
                )
                _save_round_output(artifact_dir, "setup_result", setup, round_idx)
                _save_markdown_round_snapshot(artifact_dir, SETUP_MARKDOWN_FILE, round_idx)
                logger.info(
                    f"[round {round_idx}] Setup "
                    f"{'successful' if setup.setup_successful else 'FAILED'}: {setup.notes}",
                )

                step_results = await execution_engine.execute_plan(
                    plan=plan,
                    round_idx=round_idx,
                )
                _save_round_output(artifact_dir, "execution_results", step_results, round_idx)

                failed_step_ids = _collect_failed_step_ids(step_results)
                if not failed_step_ids:
                    logger.info(
                        f"[round {round_idx}] All simulation steps succeeded; "
                        "continuing to ANALYZE",
                    )
                    break

                if round_idx < total_rounds:
                    recovery_context = (
                        f"Execution round {round_idx} had failed steps: "
                        f"{', '.join(failed_step_ids)}\n"
                        "Use this execution summary to refine your next plan:\n"
                        f"{format_step_results_for_prompt(step_results)}"
                    )
                    logger.warning(
                        f"[round {round_idx}] Failed steps remain "
                        f"({len(failed_step_ids)}). Starting recovery round {round_idx + 1}.",
                    )
                else:
                    logger.warning(
                        f"Reached max recovery rounds ({self.max_recovery_rounds}). "
                        "Proceeding to ANALYZE with unresolved failures.",
                    )

            if plan is None:
                raise RuntimeError("PLAN phase did not produce a valid plan")

            recovery_summary = {
                "max_recovery_rounds": self.max_recovery_rounds,
                "total_rounds_executed": completed_round,
                "final_failed_steps": _collect_failed_step_ids(step_results),
            }
            save_json(recovery_summary, artifact_dir / "recovery_summary.json")

            analysis = await phase_runner.run_analyze(
                plan=plan,
                step_results=step_results,
                phase_name="ANALYZE",
            )
            save_json(analysis, artifact_dir / "analysis_result.json")
            _save_markdown_round_snapshot(artifact_dir, ANALYSIS_MARKDOWN_FILE, completed_round)

            reproduction_result = map_to_reproduction_result(analysis)
            if completed_round > 1:
                reproduction_result.steps_taken.append(
                    f"Used {completed_round - 1} recovery round(s) before final analysis",
                )
            save_json(reproduction_result, artifact_dir / "results.json")

            end_time = datetime.now()
            duration = end_time - start_time
            logger.info("[bold cyan]Orchestrated run completed[/bold cyan]")
            logger.info(
                f"Start: {start_time_str} | End: {end_time.strftime('%Y%m%d_%H%M%S')} | "
                f"Duration: {duration}",
            )
            logger.info(f"Result: success={reproduction_result.success}")
            console.print(Panel(
                f"[bold]Trace log saved to:[/bold] [blue]{artifact_dir.resolve() / 'trace.log'}[/blue]\n"
                f"[bold]Result:[/bold] {'SUCCESS' if reproduction_result.success else 'FAILURE'}",
                title="Orchestrated Reproduction Complete",
                border_style="green" if reproduction_result.success else "red",
            ))

            return reproduction_result
        finally:
            teardown_tmp_sandbox(tmp_dir, artifact_dir)


class RunController:
    """Mode dispatcher for claim execution."""

    def __init__(
        self,
        claim_argument: ClaimArgument,
        agent_mode: Literal["orchestrated", "hybrid"],
        max_recovery_rounds: int,
    ):
        self.claim_argument = claim_argument
        self.agent_mode = agent_mode
        self.max_recovery_rounds = max_recovery_rounds

    async def run(self):
        if self.agent_mode == "hybrid" and self.max_recovery_rounds == 0:
            self.max_recovery_rounds = 1
        return await reproduce_claim_orchestrated(
            self.claim_argument,
            max_recovery_rounds=self.max_recovery_rounds,
        )


# ---------------------------------------------------------------------------
# Main orchestrated entry point
# ---------------------------------------------------------------------------

async def _reproduce_claim_orchestrated_legacy_impl(
    claim_argument: ClaimArgument,
    max_recovery_rounds: int = 0,
):
    """
    Multi-phase orchestrated reproduction:
      Phase 1: PLAN    — agent reads claim/paper/files, writes plan markdown
      Phase 2: SETUP   — agent installs packages, writes setup markdown
      Phase 3: EXECUTE — Python subprocess runs simulations (no agent)
      Phase 4: ANALYZE — agent examines outputs, writes analysis markdown

    On failure: DIAGNOSE phase — agent examines error, fixes files → retry.
    If any steps still fail, optional recovery rounds can re-run PLAN/SETUP/EXECUTE.
    """
    start_time = datetime.now()
    start_time_str = start_time.strftime("%Y%m%d_%H%M%S")
    max_recovery_rounds = max(0, int(max_recovery_rounds))
    total_rounds = max_recovery_rounds + 1

    base_dir = pathlib.Path(claim_argument.base_dir)
    tmp_dir, agent_view_dir, artifact_dir = setup_tmp_sandbox(
        claim_argument, start_time_str, base_dir,
        agent_tag="automat",
        model=resolve_agent_model(claim_argument),
    )

    logger = setup_logging(artifact_dir, "automat", console, ("docling", "docling_core"))
    logger.info("[bold cyan]Starting orchestrated claim reproduction[/bold cyan]")
    logger.info(f"Claim ID: [yellow]{claim_argument.claim_id}[/yellow]")
    logger.info(f"Sandbox: [blue]{tmp_dir}[/blue]")
    logger.info(f"Artifact directory: [blue]{artifact_dir}[/blue] -> {artifact_dir.resolve()}")
    logger.debug(f"Claim text: {claim_argument.claim}")

    try:
        recovery_context = ""
        plan: SimulationPlan | None = None
        step_results: dict[str, SimulationStepResult] = {}
        completed_round = 1

        for round_idx in range(1, total_rounds + 1):
            completed_round = round_idx
            suffix = (
                f" (round {round_idx}/{total_rounds})"
                if total_rounds > 1 else ""
            )

            # ── Phase 1: PLAN ──────────────────────────────────────────
            plan = await run_plan_phase(
                claim_argument,
                artifact_dir,
                agent_view_dir,
                logger,
                phase_name=f"PLAN{suffix}",
                recovery_context=recovery_context,
            )
            _save_round_output(artifact_dir, "plan", plan, round_idx)
            _save_markdown_round_snapshot(artifact_dir, PLAN_MARKDOWN_FILE, round_idx)
            logger.info(
                f"[round {round_idx}] Plan saved with {len(plan.simulation_steps)} simulation steps",
            )

            # ── Phase 2: SETUP ─────────────────────────────────────────
            setup = await run_setup_phase(
                claim_argument,
                artifact_dir,
                agent_view_dir,
                plan,
                logger,
                phase_name=f"SETUP{suffix}",
            )
            _save_round_output(artifact_dir, "setup_result", setup, round_idx)
            _save_markdown_round_snapshot(artifact_dir, SETUP_MARKDOWN_FILE, round_idx)
            logger.info(
                f"[round {round_idx}] Setup "
                f"{'successful' if setup.setup_successful else 'FAILED'}: {setup.notes}",
            )

            # ── Phase 3: EXECUTE ───────────────────────────────────────
            step_results = await execute_plan_steps(
                plan=plan,
                claim_argument=claim_argument,
                artifact_dir=artifact_dir,
                logger=logger,
                round_idx=round_idx,
            )
            _save_round_output(artifact_dir, "execution_results", step_results, round_idx)

            failed_step_ids = _collect_failed_step_ids(step_results)
            if not failed_step_ids:
                logger.info(
                    f"[round {round_idx}] All simulation steps succeeded; "
                    "continuing to ANALYZE",
                )
                break

            if round_idx < total_rounds:
                recovery_context = (
                    f"Execution round {round_idx} had failed steps: "
                    f"{', '.join(failed_step_ids)}\n"
                    "Use this execution summary to refine your next plan:\n"
                    f"{format_step_results_for_prompt(step_results)}"
                )
                logger.warning(
                    f"[round {round_idx}] Failed steps remain "
                    f"({len(failed_step_ids)}). Starting recovery round {round_idx + 1}.",
                )
            else:
                logger.warning(
                    f"Reached max recovery rounds ({max_recovery_rounds}). "
                    "Proceeding to ANALYZE with unresolved failures.",
                )

        if plan is None:
            raise RuntimeError("PLAN phase did not produce a valid plan")

        recovery_summary = {
            "max_recovery_rounds": max_recovery_rounds,
            "total_rounds_executed": completed_round,
            "final_failed_steps": _collect_failed_step_ids(step_results),
        }
        save_json(recovery_summary, artifact_dir / "recovery_summary.json")

        # ── Phase 4: ANALYZE ───────────────────────────────────────────────
        analysis = await run_analyze_phase(
            claim_argument,
            artifact_dir,
            plan,
            step_results,
            logger,
            phase_name="ANALYZE",
        )
        save_json(analysis, artifact_dir / "analysis_result.json")
        _save_markdown_round_snapshot(artifact_dir, ANALYSIS_MARKDOWN_FILE, completed_round)

        # Map to ReproductionResult and save
        reproduction_result = map_to_reproduction_result(analysis)
        if completed_round > 1:
            reproduction_result.steps_taken.append(
                f"Used {completed_round - 1} recovery round(s) before final analysis",
            )
        save_json(reproduction_result, artifact_dir / "results.json")

        end_time = datetime.now()
        duration = end_time - start_time
        logger.info("[bold cyan]Orchestrated run completed[/bold cyan]")
        logger.info(
            f"Start: {start_time_str} | End: {end_time.strftime('%Y%m%d_%H%M%S')} | "
            f"Duration: {duration}")
        logger.info(f"Result: success={reproduction_result.success}")
        console.print(Panel(
            f"[bold]Trace log saved to:[/bold] [blue]{artifact_dir.resolve() / 'trace.log'}[/blue]\n"
            f"[bold]Result:[/bold] {'SUCCESS' if reproduction_result.success else 'FAILURE'}",
            title="Orchestrated Reproduction Complete",
            border_style="green" if reproduction_result.success else "red",
        ))

        return reproduction_result
    finally:
        teardown_tmp_sandbox(tmp_dir, artifact_dir)


def _is_truthy_env(value: Optional[str]) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


async def reproduce_claim_orchestrated(
    claim_argument: ClaimArgument,
    max_recovery_rounds: int = 0,
):
    """
    Orchestrated entry point with phase-A migration toggle.

    V2 workflow is enabled by default. Set AUTOMAT_ORCHESTRATOR_V2=0 to force
    the legacy orchestrated implementation.
    """
    if _is_truthy_env(os.environ.get(ORCHESTRATOR_V2_ENV, "1")):
        workflow = OrchestratedWorkflow(
            claim_argument=claim_argument,
            max_recovery_rounds=max_recovery_rounds,
        )
        return await workflow.run()

    return await _reproduce_claim_orchestrated_legacy_impl(
        claim_argument=claim_argument,
        max_recovery_rounds=max_recovery_rounds,
    )


# ---------------------------------------------------------------------------
# Public entry point — calls orchestrated version by default
# ---------------------------------------------------------------------------

async def reproduce_claim(
    claim_argument: ClaimArgument,
    agent_mode: Literal["orchestrated", "hybrid"] = "orchestrated",
    max_recovery_rounds: int = 0,
):
    """
    Main entry point for claim reproduction.

    Modes:
      - orchestrated: fixed PLAN/SETUP/EXECUTE/ANALYZE phases
      - hybrid: orchestrated + at least one global recovery round
    """
    if agent_mode not in AGENT_MODES:
        raise ValueError(
            f"Unknown agent_mode: {agent_mode}. Choose one of: {', '.join(AGENT_MODES)}",
        )

    if max_recovery_rounds < 0:
        raise ValueError("max_recovery_rounds must be >= 0")

    controller = RunController(
        claim_argument=claim_argument,
        agent_mode=agent_mode,
        max_recovery_rounds=max_recovery_rounds,
    )
    return await controller.run()
