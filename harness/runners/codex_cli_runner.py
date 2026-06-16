"""
Codex CLI Agent Runner - Wrapper for the OpenAI Codex CLI-based agent
Integrates the Codex CLI agent with the harness pipeline
"""

import asyncio
import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass

# Add agents directory to path for imports
AGENTS_DIR = Path(__file__).parent.parent.parent / "agents" / "codex_cli"
if str(AGENTS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(AGENTS_DIR.parent))

logger = logging.getLogger('automat.runner.codex_cli')


class CodexCliRunner:
    """
    Runner that wraps the Codex CLI agent for use with the harness pipeline.

    The Codex CLI agent invokes the ``codex`` CLI in non-interactive quiet
    mode (``codex --quiet``) with full-auto approval.  All agentic tool use
    is handled natively by the Codex CLI.
    """

    def __init__(self, tools_config: Dict = None, conda_env: Optional[str] = None):
        """
        Initialize the Codex CLI agent runner.

        Args:
            tools_config: Configuration dict with work_dir, claim_dir, etc.
            conda_env: Optional conda environment to use for execution
        """
        self.tools_config = tools_config or {}
        self.conda_env = conda_env
        self.event_log = []

    def run(self, brief: Dict) -> Dict:
        """
        Run the Codex CLI agent to reproduce the claim.

        Args:
            brief: Agent brief containing claim_id, description, etc.

        Returns:
            Dict with status, metrics, and other results
        """
        logger.info(f"Starting Codex CLI agent for claim: {brief.get('claim_id')}")

        try:
            # Import the codex_cli agent module
            sys.path.insert(0, str(AGENTS_DIR))
            from run import reproduce_claim, ClaimArgument as AgentClaimArgument

            # Determine base directory (project root)
            base_dir = self.tools_config.get('base_dir')
            if not base_dir:
                claim_dir = Path(self.tools_config.get('claim_dir', ''))
                if claim_dir.exists():
                    base_dir = str(claim_dir.parent.parent)
                else:
                    base_dir = str(Path(__file__).parent.parent.parent)

            # Create claim argument for the agent
            claim_arg = AgentClaimArgument(
                base_dir=base_dir,
                claim_id=brief.get('claim_id', 'unknown'),
                claim=brief.get('description', brief.get('task', '')),
                conda_env=self.conda_env,
                claim_dir=self.tools_config.get('claim_dir'),
                model=self.tools_config.get('model'),
            )

            logger.info(f"Running Codex CLI agent with:")
            logger.info(f"  base_dir: {claim_arg.base_dir}")
            logger.info(f"  claim_id: {claim_arg.claim_id}")
            logger.info(f"  conda_env: {claim_arg.conda_env}")
            logger.info(f"  model: {claim_arg.model}")

            # Set provider-specific environment variables
            api_key = self.tools_config.get('api_key')
            base_url = self.tools_config.get('base_url')

            logger.info(f"  base_url: {base_url}")

            # Codex CLI uses OpenAI credentials
            if api_key:
                os.environ['OPENAI_API_KEY'] = api_key
            if base_url:
                os.environ['OPENAI_BASE_URL'] = base_url

            # Run the async reproduce_claim function
            asyncio.run(reproduce_claim(claim_arg))

            # Check for results in artifact directory
            artifact_dir = Path(base_dir) / "artifacts"
            results = self._collect_results(artifact_dir, claim_arg.claim_id)

            return results

        except Exception as e:
            logger.error(f"Error running Codex CLI agent: {e}")
            import traceback
            return {
                'status': 'error',
                'error': str(e),
                'traceback': traceback.format_exc(),
                'event_log': self.event_log
            }

    def _collect_results(self, artifact_dir: Path, claim_id: str) -> Dict:
        """
        Collect results from the artifact directory after agent execution.

        Args:
            artifact_dir: Path to artifacts directory
            claim_id: Claim ID to search for

        Returns:
            Dict with collected results
        """
        results = {
            'status': 'unknown',
            'metrics': {},
            'artifacts': {},
            'event_log': self.event_log
        }

        # Find the most recent artifact directory for this claim
        if artifact_dir.exists():
            matching_dirs = sorted(
                [d for d in artifact_dir.iterdir()
                 if d.is_dir() and d.name.startswith(claim_id)],
                key=lambda x: x.name,
                reverse=True
            )

            if matching_dirs:
                latest_artifact = matching_dirs[0]
                logger.info(f"Found artifact directory: {latest_artifact}")
                results['artifacts']['artifact_dir'] = str(latest_artifact)

                # Check for trace.log
                trace_log = latest_artifact / "trace.log"
                if trace_log.exists():
                    results['artifacts']['trace_log'] = str(trace_log)

                # Check for results.json if present
                results_json = latest_artifact / "results.json"
                if results_json.exists():
                    try:
                        with open(results_json) as f:
                            results['metrics'] = json.load(f)
                        results['status'] = 'success'
                    except Exception as e:
                        logger.warning(f"Failed to parse results.json: {e}")

                # List all files in artifact directory
                results['artifacts']['files'] = [
                    str(f.relative_to(latest_artifact))
                    for f in latest_artifact.rglob('*')
                    if f.is_file()
                ]

                # If we found artifacts, consider it at least partial success
                if results['status'] == 'unknown' and results['artifacts']['files']:
                    results['status'] = 'completed'

        return results


def run_codex_cli_agent(brief: Dict,
                        tools_config: Dict = None,
                        conda_env: Optional[str] = None) -> Dict:
    """
    Convenience function to run the Codex CLI agent.

    Args:
        brief: Agent brief with claim info
        tools_config: Configuration dict
        conda_env: Optional conda environment

    Returns:
        Results dict
    """
    runner = CodexCliRunner(tools_config=tools_config, conda_env=conda_env)
    return runner.run(brief)
