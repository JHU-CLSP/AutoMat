"""
Pydantic models for multi-phase orchestration of claim reproduction.

Phase 1 (PLAN)     -> SimulationPlan
Phase 2 (SETUP)    -> SetupResult
Phase 3 (EXECUTE)  -> SimulationStepResult (per step, built by Python orchestrator)
DIAGNOSE           -> FailureDiagnosis
Phase 4 (ANALYZE)  -> AnalysisResult
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field


class SimulationCommand(BaseModel):
    """A single simulation step to be executed by the orchestrator."""
    step_id: str                          # e.g. "bulk_relax"
    command: str                          # Full shell command
    working_directory: str                # Absolute path
    expected_runtime_minutes: int = 60
    timeout_minutes: int = 120
    depends_on: list[str] = Field(default_factory=list)            # step_ids that must complete first
    description: str = ""
    success_indicators: list[str] = Field(default_factory=list)    # e.g. ["OUTCAR", "JOB DONE!"]
    env_vars: dict[str, str] = Field(default_factory=dict)


class SimulationPlan(BaseModel):
    """Phase 1 output: the agent's plan for reproducing a claim."""
    claim_id: str
    claim_understanding: str = ""
    approach: str = ""
    simulation_steps: list[SimulationCommand]
    setup_commands: list[str] = Field(default_factory=list)        # Short setup commands (pip install, etc.)
    requires_gpu: bool = False
    estimated_total_runtime_minutes: int = 60
    notes: str = ""


class SetupResult(BaseModel):
    """Phase 2 output: result of environment/file setup."""
    setup_successful: bool
    environment_description: str
    files_created: list[str] = Field(default_factory=list)
    packages_installed: list[str] = Field(default_factory=list)
    notes: str = ""


class SimulationStepResult(BaseModel):
    """Phase 3 per-step result, built by the Python orchestrator."""
    step_id: str
    command: str
    outcome: Literal["success", "failure", "timeout"]
    exit_code: int
    stdout_tail: str                      # Last 200 lines
    stderr_tail: str                      # Last 100 lines
    runtime_seconds: float
    output_files: list[str] = Field(default_factory=list)


class FailureDiagnosis(BaseModel):
    """DIAGNOSE phase output: agent's analysis of a failed step."""
    step_id: str
    diagnosis: str
    action: Literal["retry_same", "retry_modified", "skip", "abort"]
    modified_command: Optional[str] = None
    modified_working_directory: Optional[str] = None


class AnalysisResult(BaseModel):
    """Phase 4 output: final analysis mapping to ReproductionResult."""
    claim_id: str
    claim: str
    success: bool
    results: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    steps_taken: list[str] = Field(default_factory=list)
    comparison_with_claim: str
