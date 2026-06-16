#!/usr/bin/env python3
"""
AutoMat: Reproducibility Benchmark Harness
Main launcher script for running reproducibility claims with LLM agents
"""

import argparse
import json
import os
import sys
import tempfile
import shutil
import datetime
from pathlib import Path
from typing import Dict, Any, Optional
import logging
import traceback
from contextlib import contextmanager

# Load environment variables from .env file
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv not installed, use system env vars

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('automat')

DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-4-6"
DEFAULT_OPENAI_MODEL = "gpt-5.4-2026-03-05"
KIMI_DEFAULT_BASE_URL = "https://api.kimi.com/coding/"
EVALUATOR_MODEL = "claude-opus-4-6"
OFFICIAL_ANTHROPIC_BASE_URL = "https://api.anthropic.com"


def _resolve_claim_id(claim_path: Path) -> str:
    """Read claim_id from meta/provenance.json, falling back to directory name."""
    provenance = claim_path / "meta" / "provenance.json"
    if provenance.exists():
        try:
            with open(provenance, 'r') as f:
                data = json.load(f)
            claim_id = data.get('claim_id')
            if claim_id:
                return claim_id
        except (json.JSONDecodeError, IOError) as exc:
            logger.warning(f"Could not read claim_id from {provenance}: {exc}")
    return claim_path.name


@contextmanager
def _use_official_evaluator_env():
    """Temporarily force evaluators onto Anthropic's official endpoint."""
    previous_api_key = os.environ.get("ANTHROPIC_API_KEY")
    previous_base_url = os.environ.get("ANTHROPIC_BASE_URL")
    previous_kimi_api_key = os.environ.get("KIMI_API_KEY")
    previous_kimi_base_url = os.environ.get("KIMI_BASE_URL")

    # Clear any Kimi-injected credentials so the evaluator falls back to
    # Claude Code's existing Anthropic login/session.
    os.environ.pop("ANTHROPIC_API_KEY", None)
    os.environ["ANTHROPIC_BASE_URL"] = OFFICIAL_ANTHROPIC_BASE_URL
    os.environ.pop("KIMI_API_KEY", None)
    os.environ.pop("KIMI_BASE_URL", None)

    try:
        yield
    finally:
        if previous_api_key is None:
            os.environ.pop("ANTHROPIC_API_KEY", None)
        else:
            os.environ["ANTHROPIC_API_KEY"] = previous_api_key

        if previous_base_url is None:
            os.environ.pop("ANTHROPIC_BASE_URL", None)
        else:
            os.environ["ANTHROPIC_BASE_URL"] = previous_base_url

        if previous_kimi_api_key is None:
            os.environ.pop("KIMI_API_KEY", None)
        else:
            os.environ["KIMI_API_KEY"] = previous_kimi_api_key

        if previous_kimi_base_url is None:
            os.environ.pop("KIMI_BASE_URL", None)
        else:
            os.environ["KIMI_BASE_URL"] = previous_kimi_base_url


def _resolve_launch_config(args: argparse.Namespace) -> Dict[str, Any]:
    """Resolve a shared launch configuration for current and future agents."""
    provider_env_map = {
        'anthropic': {
            'api_key_env': 'ANTHROPIC_API_KEY',
            'base_url_env': 'ANTHROPIC_BASE_URL',
            'default_base_url': 'https://api.anthropic.com',
        },
        'openai': {
            'api_key_env': 'OPENAI_API_KEY',
            'base_url_env': 'OPENAI_BASE_URL',
            'default_base_url': 'https://api.openai.com/v1',
        },
        'gemini': {
            'api_key_env': 'GOOGLE_API_KEY',
            'base_url_env': 'GOOGLE_BASE_URL',
            'default_base_url': 'https://generativelanguage.googleapis.com',
        },
    }

    is_claude_code_agent = args.agent.split(':', 1)[0] == 'cc'
    if args.kimi and not is_claude_code_agent:
        raise ValueError("--kimi is only supported with --agent cc or cc:<conda_env>")
    if args.kimi and args.provider != 'anthropic':
        raise ValueError("--kimi cannot be combined with --provider values other than anthropic")

    if args.kimi:
        provider_config = {
            'api_key_env': 'KIMI_API_KEY',
            'base_url_env': 'KIMI_BASE_URL',
            'default_base_url': KIMI_DEFAULT_BASE_URL,
        }
        provider = 'anthropic'
    else:
        provider_config = provider_env_map.get(args.provider, provider_env_map['anthropic'])
        provider = args.provider

    api_key = args.api_key or os.environ.get(provider_config['api_key_env'])
    base_url = args.base_url or os.environ.get(
        provider_config['base_url_env'],
        provider_config['default_base_url'],
    )

    is_codex_agent = args.agent.split(':', 1)[0] == 'codex'
    if args.opus:
        model = "claude-opus-4-6"
    elif is_codex_agent:
        model = DEFAULT_OPENAI_MODEL
    else:
        model = DEFAULT_ANTHROPIC_MODEL

    return {
        'provider': provider,
        'api_key': api_key,
        'base_url': base_url,
        'model': model,
        'disable_tool_search': args.kimi and is_claude_code_agent,
        'api_key_env': provider_config['api_key_env'],
    }


class AutoMatHarness:
    """Main harness for running reproducibility claims with LLM agents."""

    def __init__(self, claim_path: str, agent: str, config: Optional[Dict] = None):
        self.claim_path = Path(claim_path).absolute()
        self.agent = agent
        self.config = config or {}
        self.work_dir = None
        self.event_log = []
        self.results = {}

        self.claim_id = _resolve_claim_id(self.claim_path)

    def _save_json(self, data: Dict, path: Path):
        """Save JSON file"""
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)

    def _log_event(self, event_type: str, data: Dict):
        """Log an event to the event log"""
        event = {
            't': datetime.datetime.utcnow().isoformat(),
            'type': event_type,
            **data
        }
        self.event_log.append(event)
        logger.debug(f"Event: {event}")

    def setup_environment(self):
        """Set up the execution environment"""
        logger.info(f"Setting up environment for claim: {self.claim_id}")

        # Create temporary work directory
        self.work_dir = Path(tempfile.mkdtemp(prefix=f"automat_{self.claim_id}_"))
        logger.info(f"Work directory: {self.work_dir}")

        self._log_event('setup', {
            'claim_id': self.claim_id,
            'work_dir': str(self.work_dir),
            'agent': self.agent
        })

    def run_agent(self):
        """Run the agent to reproduce the claim"""
        logger.info(f"Running agent: {self.agent}")

        # Prepare agent brief
        brief = self._prepare_agent_brief()

        # Execute based on agent type
        if self.agent == 'automat' or self.agent.startswith('automat:'):
            results = self._run_automat_agent(brief)
        elif self.agent == 'cc' or self.agent.startswith('cc:'):
            results = self._run_claude_code(brief)
        elif self.agent == 'codex' or self.agent.startswith('codex:'):
            results = self._run_codex_cli(brief)
        else:
            raise ValueError(f"Unknown agent type: {self.agent}. Use 'automat', 'cc', or 'codex'")

        self.results = results
        self._log_event('agent_completed', {
            'agent': self.agent,
            'status': results.get('status', 'unknown')
        })

    def _prepare_agent_brief(self) -> Dict:
        """Prepare the brief for the agent"""
        claim_txt_path = self.claim_path / "agent_view" / "claim.txt"
        with open(claim_txt_path, 'r') as f:
            claim_description = f.read()

        return {
            'claim_id': self.claim_id,
            'description': claim_description,
            'working_directory': '/work',
            'claim_directory': '/ro_claim',
        }

    def _run_automat_agent(self, brief: Dict) -> Dict:
        """Run the AutoMat agent (Claude Agent SDK based)"""
        from harness.runners.automat_agent_runner import AutoMatAgentRunner

        # Parse conda environment from agent string if specified
        # e.g., "automat:myenv" -> conda_env="myenv"
        conda_env = None
        if ':' in self.agent:
            conda_env = self.agent.split(':', 1)[1]

        runner = AutoMatAgentRunner(
            tools_config={
                'work_dir': str(self.work_dir),
                'claim_dir': str(self.claim_path),
                'base_dir': str(self.claim_path.parent.parent),
                'provider': self.config.get('provider', 'anthropic'),
                'api_key': self.config.get('api_key'),
                'base_url': self.config.get('base_url'),
                'model': self.config.get('model'),
                'disable_tool_search': self.config.get('disable_tool_search', False),
                'agent_mode': self.config.get('agent_mode', 'orchestrated'),
                'max_recovery_rounds': self.config.get('max_recovery_rounds', 0),
            },
            conda_env=conda_env
        )

        return runner.run(brief)

    def _run_claude_code(self, brief: Dict) -> Dict:
        """Run the Claude Code CLI agent"""
        from harness.runners.claude_code_runner import ClaudeCodeRunner

        # Parse conda environment from agent string if specified
        # e.g., "cc:myenv" -> conda_env="myenv"
        conda_env = None
        if ':' in self.agent:
            conda_env = self.agent.split(':', 1)[1]

        runner = ClaudeCodeRunner(
            tools_config={
                'work_dir': str(self.work_dir),
                'claim_dir': str(self.claim_path),
                'base_dir': str(self.claim_path.parent.parent),
                'provider': self.config.get('provider', 'anthropic'),
                'api_key': self.config.get('api_key'),
                'base_url': self.config.get('base_url'),
                'model': self.config.get('model'),
                'disable_tool_search': self.config.get('disable_tool_search', False),
            },
            conda_env=conda_env
        )

        return runner.run(brief)

    def _run_codex_cli(self, brief: Dict) -> Dict:
        """Run the OpenAI Codex CLI agent"""
        from harness.runners.codex_cli_runner import CodexCliRunner

        # Parse conda environment from agent string if specified
        # e.g., "codex:myenv" -> conda_env="myenv"
        conda_env = None
        if ':' in self.agent:
            conda_env = self.agent.split(':', 1)[1]

        runner = CodexCliRunner(
            tools_config={
                'work_dir': str(self.work_dir),
                'claim_dir': str(self.claim_path),
                'base_dir': str(self.claim_path.parent.parent),
                'provider': self.config.get('provider', 'openai'),
                'api_key': self.config.get('api_key'),
                'base_url': self.config.get('base_url'),
                'model': self.config.get('model'),
            },
            conda_env=conda_env
        )

        return runner.run(brief)

    def _resolve_artifact_dir(self) -> Optional[Path]:
        """Determine the artifact directory from agent results or discovery."""
        artifact_dir = None
        artifact_dir_str = self.results.get('artifacts', {}).get('artifact_dir')
        if artifact_dir_str:
            artifact_dir = Path(artifact_dir_str)

        # Fallback: discover artifact directory by scanning artifacts/
        if not artifact_dir:
            artifacts_root = self.claim_path.parent.parent / "artifacts"
            if artifacts_root.exists():
                matching = sorted(
                    [d for d in artifacts_root.iterdir()
                     if d.is_dir() and d.name.startswith(self.claim_id)],
                    key=lambda x: x.name,
                    reverse=True,
                )
                if matching:
                    artifact_dir = matching[0]
                    logger.info(f"Discovered artifact directory: {artifact_dir}")

        return artifact_dir

    def evaluate(self):
        """Run the holistic LLM reproducibility evaluation."""
        logger.info("Evaluating results...")

        artifact_dir = self._resolve_artifact_dir()
        scores = self._evaluate_repro(artifact_dir)
        self.results['scores'] = scores

        self._log_event('evaluation_completed', {})
        return scores

    def _evaluate_repro(self, artifact_dir: Optional[Path]) -> Dict:
        """Run the holistic LLM reproducibility evaluation."""
        import asyncio
        from harness.evaluators.llm_repro_evaluator import LLMReproEvaluator

        if not artifact_dir or not artifact_dir.exists():
            logger.error("No artifact directory available for repro evaluation")
            return {'success': False, 'error': 'No artifact directory'}

        claim_txt_path = self.claim_path / "agent_view" / "claim.txt"
        claim_text = claim_txt_path.read_text(encoding='utf-8') if claim_txt_path.exists() else ''

        # Load analysis_result.json if it exists
        analysis_result = None
        analysis_path = artifact_dir / "analysis_result.json"
        if analysis_path.exists():
            try:
                with open(analysis_path, 'r') as f:
                    analysis_result = json.load(f)
            except (json.JSONDecodeError, IOError) as e:
                logger.warning(f"Could not load analysis_result.json: {e}")

        trace_log_path = artifact_dir / "trace.log"

        evaluator = LLMReproEvaluator(model=EVALUATOR_MODEL)
        with _use_official_evaluator_env():
            result = asyncio.run(evaluator.evaluate(
                claim_id=self.claim_id,
                claim_text=claim_text,
                trace_log_path=trace_log_path,
                artifact_dir=artifact_dir,
                analysis_result=analysis_result,
                claim_dir=self.claim_path,
            ))

        # Save prompt for debugging
        prompt = result.pop('prompt', '')
        if prompt:
            prompt_path = artifact_dir / "repro_eval_prompt.txt"
            prompt_path.write_text(prompt, encoding='utf-8')
            logger.info(f"Repro eval prompt saved to: {prompt_path}")

        # Save results
        results_path = artifact_dir / "repro_evaluation_results.json"
        with open(results_path, 'w') as f:
            json.dump(result, f, indent=2, default=str)
        logger.info(f"Repro evaluation results saved to: {results_path}")

        return result

    def cleanup(self):
        """Clean up resources"""
        logger.info("Cleaning up...")

        # Archive work directory if needed
        if self.config.get('archive', False):
            archive_path = Path(f"automat_runs/{self.claim_id}_{datetime.datetime.now():%Y%m%d_%H%M%S}")
            archive_path.mkdir(parents=True, exist_ok=True)
            shutil.copytree(self.work_dir, archive_path / "work")

            # Save event log
            self._save_json(self.event_log, archive_path / "events.jsonl")

            # Save results
            self._save_json(self.results, archive_path / "results.json")

            logger.info(f"Archived run to: {archive_path}")

        # Remove temporary work directory
        if self.work_dir and self.work_dir.exists():
            shutil.rmtree(self.work_dir)

    def run(self) -> Dict:
        """Main execution flow"""
        try:
            self.setup_environment()
            self.run_agent()
            self.evaluate()
            return self.results
        except Exception as e:
            logger.error(f"Error during execution: {e}")
            self._log_event('error', {
                'error': str(e),
                'traceback': traceback.format_exc()
            })
            self.results['status'] = 'error'
            self.results['error'] = str(e)
            return self.results
        finally:
            self.cleanup()


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description='AutoMat: Reproducibility Benchmark Harness'
    )

    parser.add_argument(
        '--claim-path',
        required=True,
        help='Path to the claim directory'
    )

    parser.add_argument(
        '--agent',
        default='automat',
        help='Agent to use: automat, automat:<conda_env>, cc, cc:<conda_env>, codex, codex:<conda_env>'
    )

    parser.add_argument(
        '--agent-mode',
        default='orchestrated',
        choices=['orchestrated', 'hybrid'],
        help=(
            'Execution mode for --agent automat: orchestrated (default) '
            'or hybrid (orchestrated + recovery rounds)'
        )
    )

    parser.add_argument(
        '--max-recovery-rounds',
        type=int,
        default=0,
        help=(
            'Global recovery rounds after failed EXECUTE phases in orchestrated/hybrid mode '
            '(default: 0; hybrid with 0 implies 1)'
        )
    )

    parser.add_argument(
        '--archive',
        action='store_true',
        help='Archive the run results'
    )

    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )

    parser.add_argument(
        '--output',
        help='Output file for results (JSON)'
    )

    # LLM Provider configuration
    parser.add_argument(
        '--provider',
        default=os.environ.get('LLM_PROVIDER', 'anthropic'),
        choices=['anthropic', 'openai', 'gemini'],
        help='LLM provider to use (default: $LLM_PROVIDER or anthropic)'
    )

    parser.add_argument(
        '--kimi',
        action='store_true',
        help='Use Kimi as an Anthropic-compatible backend for Claude Code'
    )

    model_group = parser.add_mutually_exclusive_group()
    model_group.add_argument(
        '--opus',
        action='store_true',
        help='Use the claude-opus-4-6 model'
    )
    model_group.add_argument(
        '--sonnet',
        action='store_true',
        help='Use the claude-sonnet-4-6 model'
    )

    parser.add_argument(
        '--api-key',
        help='API key for the LLM provider (overrides provider-specific env var)'
    )

    parser.add_argument(
        '--base-url',
        help='Base URL for the LLM provider (overrides provider-specific env var)'
    )

    # Evaluation mode
    parser.add_argument(
        '--evaluate',
        action='store_true',
        help='Re-run evaluation on an existing artifact directory (requires --artifact-dir)'
    )

    parser.add_argument(
        '--artifact-dir',
        help='Path to an existing artifact directory for re-evaluation'
    )

    args = parser.parse_args()

    if args.max_recovery_rounds < 0:
        logger.error("--max-recovery-rounds must be >= 0")
        sys.exit(1)

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # ------------------------------------------------------------------
    # Manual evaluation mode
    # ------------------------------------------------------------------
    if args.evaluate:
        if not args.artifact_dir:
            logger.error("--artifact-dir is required when using --evaluate")
            sys.exit(1)

        artifact_dir = Path(args.artifact_dir).absolute()
        claim_path = Path(args.claim_path).absolute()

        if not artifact_dir.exists():
            logger.error(f"Artifact directory not found: {artifact_dir}")
            sys.exit(1)

        logger.info(f"Running evaluation on: {artifact_dir}")

        import asyncio as _asyncio
        from harness.evaluators.llm_repro_evaluator import LLMReproEvaluator

        claim_txt_path = claim_path / "agent_view" / "claim.txt"
        claim_text = claim_txt_path.read_text(encoding='utf-8') if claim_txt_path.exists() else ''

        claim_id = _resolve_claim_id(claim_path)

        # Load analysis_result.json if it exists
        analysis_result = None
        analysis_path = artifact_dir / "analysis_result.json"
        if analysis_path.exists():
            try:
                with open(analysis_path, 'r') as f:
                    analysis_result = json.load(f)
            except (json.JSONDecodeError, IOError) as e:
                logger.warning(f"Could not load analysis_result.json: {e}")

        trace_log_path = artifact_dir / "trace.log"

        repro_evaluator = LLMReproEvaluator(model=EVALUATOR_MODEL)
        with _use_official_evaluator_env():
            repro_result = _asyncio.run(repro_evaluator.evaluate(
                claim_id=claim_id,
                claim_text=claim_text,
                trace_log_path=trace_log_path,
                artifact_dir=artifact_dir,
                analysis_result=analysis_result,
                claim_dir=claim_path,
            ))

        # Save prompt for debugging
        prompt = repro_result.pop('prompt', '')
        if prompt:
            prompt_path = artifact_dir / "repro_eval_prompt.txt"
            prompt_path.write_text(prompt, encoding='utf-8')
            logger.info(f"Repro eval prompt saved to: {prompt_path}")

        # Print report
        repro_report = LLMReproEvaluator.generate_report(repro_result)
        print(repro_report)

        # Save results
        repro_results_path = artifact_dir / "repro_evaluation_results.json"
        with open(repro_results_path, 'w') as f:
            json.dump(repro_result, f, indent=2, default=str)
        logger.info(f"Repro evaluation results saved to: {repro_results_path}")

        if args.output:
            with open(args.output, 'w') as f:
                json.dump(repro_result, f, indent=2, default=str)

        sys.exit(0 if repro_result.get('success', False) else 1)

    try:
        launch_config = _resolve_launch_config(args)
    except ValueError as exc:
        logger.error(str(exc))
        sys.exit(1)

    if not launch_config['api_key']:
        logger.warning(
            f"No API key found for provider '{launch_config['provider']}'. "
            f"Set {launch_config['api_key_env']} or use --api-key"
        )

    effective_recovery_rounds = args.max_recovery_rounds
    if args.agent_mode == 'hybrid' and effective_recovery_rounds == 0:
        effective_recovery_rounds = 1

    # Run harness
    harness = AutoMatHarness(
        claim_path=args.claim_path,
        agent=args.agent,
        config={
            'archive': args.archive,
            'provider': launch_config['provider'],
            'api_key': launch_config['api_key'],
            'base_url': launch_config['base_url'],
            'model': launch_config['model'],
            'disable_tool_search': launch_config['disable_tool_search'],
            'agent_mode': args.agent_mode,
            'max_recovery_rounds': effective_recovery_rounds,
        }
    )

    results = harness.run()

    # Output results
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
    else:
        print(json.dumps(results, indent=2))

    # Exit with appropriate code
    sys.exit(0 if results.get('status') == 'success' else 1)


if __name__ == '__main__':
    main()
