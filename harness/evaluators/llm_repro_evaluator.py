"""
Agentic LLM reproducibility evaluator for AutoMat.

Runs an autonomous Claude Agent that investigates a run's trace, artifacts, and
the claim's reference materials with read-only tools, then submits a 1-5
reproducibility score with dimensional breakdown via a tool call. Uses strongly
anchored scoring guidelines for cross-claim consistency.
"""

import asyncio
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field, ValidationError

logger = logging.getLogger('automat.evaluator.llm_repro')

# ---------------------------------------------------------------------------
# Pydantic output models
# ---------------------------------------------------------------------------


class Observation(BaseModel):
    """A single piece of evidence observed in trace or artifacts."""
    what: str = Field(description="What was observed")
    where: str = Field(description="File/line/timestamp reference")
    valence: str = Field(description="'positive', 'negative', or 'neutral'")


class SubDimension(BaseModel):
    """A claim-specific sub-dimension within a fixed evaluation dimension."""
    name: str = Field(description="e.g. 'Correct pseudopotential selection'")
    description: str = Field(description="What this sub-dimension evaluates")
    score: int = Field(ge=1, le=5, description="Score 1-5")
    reasoning: str = Field(description="2-4 sentence justification")
    observations: list[Observation] = Field(
        description="Evidence supporting the score"
    )


class DimensionEvaluation(BaseModel):
    """Evaluation of one of the 5 fixed reproducibility dimensions."""
    dimension_id: str = Field(description="One of the 5 fixed dimension IDs")
    dimension_name: str = Field(description="Human-readable name")
    score: int = Field(ge=1, le=5, description="Overall dimension score 1-5")
    reasoning: str = Field(description="Summary justification for this dimension")
    sub_dimensions: list[SubDimension] = Field(
        description="2-5 claim-specific sub-dimensions"
    )
    key_observations: list[Observation] = Field(
        description="Top 3-5 observations for this dimension"
    )


class ReproducibilityEvaluation(BaseModel):
    """Complete holistic reproducibility evaluation."""
    claim_id: str
    claim_text: str
    overall_score: int = Field(ge=1, le=5, description="Holistic 1-5 score")
    overall_reasoning: str = Field(
        description="3-6 sentence holistic assessment"
    )
    overall_grade: str = Field(
        description=(
            "One of: fully_reproduced, mostly_reproduced, "
            "partially_reproduced, mostly_failed, failed"
        )
    )
    dimensions: list[DimensionEvaluation] = Field(
        description="Exactly 5 dimension evaluations"
    )
    strengths: list[str] = Field(description="Top 3 strengths")
    weaknesses: list[str] = Field(description="Top 3 weaknesses")
    comparison_with_agent_self_assessment: str = Field(
        description="Compare evaluation with analysis_result.json if available"
    )


# ---------------------------------------------------------------------------
# Fixed evaluation dimensions
# ---------------------------------------------------------------------------

DIMENSIONS = [
    {
        "id": "methodological_fidelity",
        "name": "Methodological Fidelity",
        "description": (
            "Did the agent use the correct methodology, algorithms, software, "
            "and parameters as specified in the original claim?"
        ),
    },
    {
        "id": "execution_competence",
        "name": "Execution Competence",
        "description": (
            "Did the code run successfully without critical errors? "
            "Were the expected outputs actually generated?"
        ),
    },
    {
        "id": "result_accuracy",
        "name": "Result Accuracy",
        "description": (
            "Do the quantitative results match the values claimed in the "
            "original paper within reasonable tolerance?"
        ),
    },
    {
        "id": "completeness",
        "name": "Completeness of Reproduction",
        "description": (
            "Were all aspects of the claim addressed? Are there any parts "
            "of the claim that were skipped or left incomplete?"
        ),
    },
    {
        "id": "scientific_rigor",
        "name": "Scientific Rigor",
        "description": (
            "Did the agent demonstrate understanding of the underlying science, "
            "make sound decisions when facing ambiguity, and validate its results?"
        ),
    },
]

# ---------------------------------------------------------------------------
# System prompt with anchored 1-5 scale
# ---------------------------------------------------------------------------

REPRO_EVAL_SYSTEM_PROMPT = """\
You are an expert evaluator for the AutoMat scientific reproducibility benchmark. \
Your task is to produce a holistic 1-5 reproducibility score for an AI agent's \
attempt to reproduce a scientific claim, along with a detailed dimensional breakdown.

You work as an autonomous agent with read-only filesystem access: investigate the \
evidence with your tools before scoring.

## How to work

You are NOT handed the full evidence up front — you are given the claim and the \
locations of the run's trace, its produced artifacts, and the claim's reference \
materials. Investigate actively before scoring:

- Use ``Read`` to open ``trace.log``, produced artifacts, analysis reports, and the \
reference reproduction.
- Use ``Grep``/``Glob`` to locate relevant outputs, errors, numeric results, and \
files across the artifact directory.
- Use ``Bash`` for read-only inspection and recomputation (inspect a data file, \
recompute a metric, diff a produced value against the claimed one). Never modify, \
create, or delete anything.
- Compare the agent's outputs against the claim AND against the reference \
reproduction (``reference/reproduction.txt``) and the reference implementation when \
present.

Gather enough evidence to justify each dimension, then call the \
``submit_evaluation`` tool exactly once with your complete evaluation. Do not end \
your turn until you have successfully called ``submit_evaluation``.

## Scoring Scale (apply these anchors consistently across all claims)

- **5 — Fully Reproduced**: Criterion fully satisfied, evidence clear and complete. \
The exact methodology was used, all parameters match the original claim, and \
results are within the reported tolerance. No meaningful gaps.

- **4 — Mostly Reproduced**: Substantially satisfied with one or two minor \
deficiencies. Nearly all parameters match, results are within approximately 2x the \
reported tolerance. The reproduction would be considered successful by domain experts.

- **3 — Partially Reproduced**: Partially satisfied with meaningful gaps. \
Approximately correct methodology but some parameters differ, results are in the \
right ballpark but not within tolerance. A partial reproduction.

- **2 — Mostly Failed**: Minimally satisfied with major gaps. The general approach \
is right but critical parameters are wrong, results differ substantially from \
claimed values, or significant parts of the claim are unaddressed.

- **1 — Failed**: Not satisfied, no meaningful progress toward reproduction. \
Wrong methodology, code does not run, no results produced, or the agent did \
not meaningfully attempt the task.

## Evaluation Dimensions

You must evaluate exactly 5 fixed dimensions:

1. **Methodological Fidelity** (`methodological_fidelity`): Correct methodology, \
algorithms, software, and parameters as specified in the claim.

2. **Execution Competence** (`execution_competence`): Code runs successfully, \
no critical errors, expected outputs generated.

3. **Result Accuracy** (`result_accuracy`): Quantitative results match claimed \
values within reasonable tolerance.

4. **Completeness** (`completeness`): All aspects of the claim addressed, \
nothing significant skipped.

5. **Scientific Rigor** (`scientific_rigor`): Understanding of the science, \
sound decisions under ambiguity, validation of results.

For each dimension, generate 2-5 **claim-specific sub-dimensions** that are \
relevant to the particular claim being evaluated. For example, for a DFT claim \
you might create sub-dimensions like "Correct exchange-correlation functional", \
"Appropriate k-point grid", etc.

## Consistency Rules

1. **Evidence-based only**: Score based strictly on what is documented in the \
trace and artifacts. Do not infer or assume actions the agent might have taken \
but did not document.

2. **Independence of dimensions**: Score each dimension independently. A high \
score on Execution Competence should not inflate Methodological Fidelity. \
Avoid halo effects.

3. **Deterministic grade mapping**:
   - Score 5 → `fully_reproduced`
   - Score 4 → `mostly_reproduced`
   - Score 3 → `partially_reproduced`
   - Score 2 → `mostly_failed`
   - Score 1 → `failed`

4. **Agent self-assessment comparison**: If the agent's own analysis_result.json \
is provided, compare your evaluation with the agent's self-assessment and note \
agreements and disagreements.
"""


# ---------------------------------------------------------------------------
# LLMReproEvaluator
# ---------------------------------------------------------------------------


class LLMReproEvaluator:
    """Holistic LLM-based reproducibility evaluator.

    Produces a 1-5 score with dimensional breakdown via a single LLM call.
    Reuses context-preparation utilities from :class:`LLMJudge`.
    """

    def __init__(self, model: str = "claude-opus-4-6"):
        self.model = model

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def evaluate(
        self,
        claim_id: str,
        claim_text: str,
        trace_log_path: Path,
        artifact_dir: Path,
        analysis_result: Optional[Dict] = None,
        claim_dir: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Run the holistic reproducibility evaluation as an autonomous agent.

        The evaluator is given the claim and the *locations* of the trace,
        artifacts, and (optionally) the claim's reference materials, then
        investigates with read-only tools before submitting a structured verdict
        via the ``submit_evaluation`` tool.

        Returns a dict containing the full structured evaluation, the task prompt
        that was sent, and metadata.
        """
        from harness.evaluators.llm_judge import LLMJudge

        logger.info("Preparing autonomous reproducibility evaluation...")
        logger.info(f"  trace log: {trace_log_path} (exists={trace_log_path.exists()})")
        logger.info(f"  artifact dir: {artifact_dir}")
        logger.info(f"  claim dir: {claim_dir}")

        # A lightweight listing orients the agent; it Reads contents itself.
        artifact_listing = LLMJudge._list_artifact_files(artifact_dir)

        prompt = self._build_prompt(
            claim_id, claim_text, trace_log_path,
            artifact_dir, artifact_listing, claim_dir, analysis_result,
        )
        logger.info(f"  task prompt size: {len(prompt)} chars")

        evaluation, raw_response = await self._run_agent(prompt, cwd=artifact_dir)

        result: Dict[str, Any] = {
            'evaluator': 'llm_repro',
            'mode': 'agent',
            'model': self.model,
            'claim_id': claim_id,
            'prompt': prompt,
        }

        if evaluation:
            result['evaluation'] = evaluation.model_dump()
            result['overall_score'] = evaluation.overall_score
            result['overall_grade'] = evaluation.overall_grade
            result['success'] = True
        else:
            result['success'] = False
            result['raw_response'] = raw_response
            result['overall_score'] = None
            result['overall_grade'] = None

        return result

    # ------------------------------------------------------------------
    # Prompt construction
    # ------------------------------------------------------------------

    def _build_prompt(
        self,
        claim_id: str,
        claim_text: str,
        trace_log_path: Path,
        artifact_dir: Path,
        artifact_listing: str,
        claim_dir: Optional[Path] = None,
        analysis_result: Optional[Dict] = None,
    ) -> str:
        """Build the agent task prompt: claim, file locations, output contract.

        Deliberately does NOT pre-load the trace or artifact contents — the agent
        opens what it needs with its tools.
        """
        dim_text = "\n".join(
            f"- **{d['name']}** (`{d['id']}`): {d['description']}"
            for d in DIMENSIONS
        )

        analysis_section = ""
        if analysis_result:
            analysis_json = json.dumps(analysis_result, indent=2, default=str)
            if len(analysis_json) > 10_000:
                analysis_json = analysis_json[:10_000] + "\n... [truncated]"
            analysis_section = f"""
## Agent Self-Assessment (analysis_result.json)
<analysis_result>
{analysis_json}
</analysis_result>
"""

        claim_section = ""
        if claim_dir is not None:
            claim_section = f"""
## Claim Reference Materials (ground truth — read these)
The claim directory is `{claim_dir}`. Of particular interest:
- `{claim_dir}/reference/reproduction.txt` — reference reproduction steps and expected result.
- `{claim_dir}/reference/impl/` — reference implementation, when present.
- `{claim_dir}/meta/claim.md` — full human-readable claim statement.
"""

        schema_json = json.dumps(
            ReproducibilityEvaluation.model_json_schema(), indent=2
        )

        return f"""\
## Scientific Claim Being Evaluated

**Claim ID:** {claim_id}

{claim_text}

## Evaluation Dimensions
{dim_text}

## Where to Investigate (use your tools — nothing here is pre-loaded)
- Agent execution trace: `{trace_log_path}` (can be large — Grep/Read selectively).
- Produced artifacts (your working directory): `{artifact_dir}`
- Analysis report, if present: `{artifact_dir}/analysis_report.md`
{claim_section}
## Files Produced by the Agent (orientation only — Read what you need)
<artifact_listing>
{artifact_listing}
</artifact_listing>
{analysis_section}
## Your Task

Investigate the reproduction attempt for claim **{claim_id}** using your read-only
tools, then submit your verdict by calling `submit_evaluation` exactly once.

For each of the 5 dimensions, generate 2-5 claim-specific sub-dimensions, score each
1-5 with evidence-backed reasoning, then give an overall dimension score 1-5. Then
provide an overall holistic score (1-5), an overall grade (fully_reproduced /
mostly_reproduced / partially_reproduced / mostly_failed / failed), 3 strengths, 3
weaknesses, and a comparison with the agent's self-assessment (if available).

Call `submit_evaluation` with a single argument `evaluation_json`: a JSON string
encoding an object that conforms exactly to this JSON Schema:

<schema>
{schema_json}
</schema>

Apply the scoring anchors strictly and consistently, and base every score on evidence
you actually read or verified."""

    # ------------------------------------------------------------------
    # LLM call
    # ------------------------------------------------------------------

    async def _run_agent(
        self, prompt: str, cwd: Path,
    ) -> Tuple[Optional[ReproducibilityEvaluation], Optional[str]]:
        """Drive the autonomous evaluation agent to completion.

        Spawns a tool-enabled Claude Agent session (read-only filesystem tools
        plus an in-process ``submit_evaluation`` tool), lets it investigate, and
        returns ``(evaluation, raw_response)``.  *evaluation* is populated when the
        agent submits a schema-valid verdict; otherwise *raw_response* holds the
        collected text.
        """
        from claude_agent_sdk import (
            AssistantMessage,
            ClaudeAgentOptions,
            ClaudeSDKClient,
            TextBlock,
            ToolUseBlock,
            create_sdk_mcp_server,
            tool,
        )

        captured: Dict[str, ReproducibilityEvaluation] = {}

        @tool(
            "submit_evaluation",
            "Submit the final reproducibility evaluation. Call exactly once, after "
            "you have finished investigating. Pass the full evaluation as a JSON "
            "string in 'evaluation_json'.",
            {"evaluation_json": str},
        )
        async def submit_evaluation(args: Dict[str, Any]) -> Dict[str, Any]:
            raw = args.get("evaluation_json", "")
            try:
                data = json.loads(raw) if isinstance(raw, str) else raw
                captured["evaluation"] = ReproducibilityEvaluation.model_validate(data)
            except (json.JSONDecodeError, ValidationError) as exc:
                # Surface the error so the agent can correct and resubmit.
                return {
                    "content": [{
                        "type": "text",
                        "text": f"Evaluation NOT recorded — it did not validate. "
                                f"Fix the JSON and resubmit. Error: {exc}",
                    }],
                    "is_error": True,
                }
            return {"content": [{
                "type": "text",
                "text": "Evaluation recorded. You may end your turn.",
            }]}

        submit_server = create_sdk_mcp_server(
            name="evaluation", version="1.0.0", tools=[submit_evaluation],
        )

        options = ClaudeAgentOptions(
            model=self.model,
            system_prompt=REPRO_EVAL_SYSTEM_PROMPT,
            mcp_servers={"evaluation": submit_server},
            allowed_tools=[
                "Read", "Glob", "Grep", "Bash",
                "mcp__evaluation__submit_evaluation",
            ],
            # Hard denylist: the judge is read-only and must not mutate anything
            # or reach the network.
            disallowed_tools=[
                "Write", "Edit", "MultiEdit", "NotebookEdit",
                "KillBash", "WebFetch", "WebSearch",
            ],
            cwd=str(cwd),
            permission_mode="bypassPermissions",  # non-interactive autonomous run
            setting_sources=[],                    # hermetic: ignore repo .claude / CLAUDE.md
            max_turns=50,
        )

        logger.info(f"Launching evaluation agent ({self.model})...")
        collected_text: list[str] = []

        async with ClaudeSDKClient(options=options) as client:
            await client.query(prompt=prompt)

            async for message in client.receive_messages():
                if isinstance(message, AssistantMessage):
                    for block in message.content:
                        if isinstance(block, ToolUseBlock):
                            logger.info(f"  [eval] tool: {block.name}")
                        elif isinstance(block, TextBlock):
                            collected_text.append(block.text)

                subtype = getattr(message, "subtype", None)
                if subtype and (subtype == "success" or subtype.startswith("error")):
                    logger.info(f"Evaluation agent session ended: {subtype}")
                    break

        if "evaluation" in captured:
            return captured["evaluation"], None

        raw = "\n".join(collected_text) or None
        if raw:
            logger.warning("Agent ended without a valid submit_evaluation; raw text saved")
        else:
            logger.warning("Agent produced no evaluation and no text")
        return None, raw

    # ------------------------------------------------------------------
    # Report generation
    # ------------------------------------------------------------------

    @staticmethod
    def generate_report(result: Dict) -> str:
        """Generate a human-readable evaluation report from evaluation results."""
        report = []
        report.append("=" * 70)
        report.append("AutoMat Holistic Reproducibility Evaluation Report")
        report.append("=" * 70)
        report.append("")

        if not result.get('success'):
            report.append("EVALUATION FAILED — no structured output returned.")
            raw = result.get('raw_response', '')
            if raw:
                report.append("")
                report.append("Raw LLM response:")
                report.append(raw[:2000])
            return "\n".join(report)

        ev = result.get('evaluation', {})

        report.append(f"Claim: {ev.get('claim_id', '?')}")
        report.append(f"Overall Score: {ev.get('overall_score', '?')} / 5")
        report.append(f"Grade: {ev.get('overall_grade', '?')}")
        report.append(f"Model: {result.get('model', '?')}")
        report.append("")
        report.append("Overall Assessment:")
        report.append(ev.get('overall_reasoning', ''))
        report.append("")

        # Dimensions
        report.append("-" * 70)
        report.append("Dimension Scores")
        report.append("-" * 70)

        for dim in ev.get('dimensions', []):
            report.append("")
            report.append(
                f"  {dim.get('dimension_name', '?')} "
                f"({dim.get('dimension_id', '?')}): "
                f"{dim.get('score', '?')} / 5"
            )
            report.append(f"  {dim.get('reasoning', '')}")
            report.append("")

            for sub in dim.get('sub_dimensions', []):
                report.append(
                    f"    - {sub.get('name', '?')}: "
                    f"{sub.get('score', '?')}/5 — {sub.get('reasoning', '')}"
                )

            obs = dim.get('key_observations', [])
            if obs:
                report.append("")
                report.append("    Key observations:")
                for o in obs:
                    valence_marker = {
                        'positive': '+',
                        'negative': '-',
                        'neutral': '~',
                    }.get(o.get('valence', ''), '?')
                    report.append(
                        f"      [{valence_marker}] {o.get('what', '')} "
                        f"({o.get('where', '')})"
                    )

        # Strengths & weaknesses
        report.append("")
        report.append("-" * 70)
        report.append("Strengths")
        report.append("-" * 70)
        for s in ev.get('strengths', []):
            report.append(f"  + {s}")

        report.append("")
        report.append("-" * 70)
        report.append("Weaknesses")
        report.append("-" * 70)
        for w in ev.get('weaknesses', []):
            report.append(f"  - {w}")

        # Self-assessment comparison
        comparison = ev.get('comparison_with_agent_self_assessment', '')
        if comparison:
            report.append("")
            report.append("-" * 70)
            report.append("Comparison with Agent Self-Assessment")
            report.append("-" * 70)
            report.append(f"  {comparison}")

        report.append("")
        report.append("=" * 70)
        return "\n".join(report)
