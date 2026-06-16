"""
Shared context helper for AutoMat LLM evaluators.

Provides a static utility for listing an agent's artifact directory into an
evaluator-ready string. (The agentic reproducibility evaluator reads file
contents and the trace itself via its tools, so no trace/artifact text
preparation is done here.)
"""

from pathlib import Path


class LLMJudge:
    """Static helpers for preparing agent artifact context for evaluators."""

    @staticmethod
    def _list_artifact_files(artifact_dir: Path) -> str:
        """List all files in the artifact directory with sizes."""
        if not artifact_dir.exists():
            return "[No artifact directory found]"

        entries = []
        for f in sorted(artifact_dir.rglob('*')):
            if f.is_file():
                rel = f.relative_to(artifact_dir)
                size = f.stat().st_size
                entries.append(f"{rel} ({size} bytes)")

        return '\n'.join(entries) if entries else "[Empty artifact directory]"
