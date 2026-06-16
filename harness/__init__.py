"""
AutoMat Harness Package
"""

__version__ = "0.1.0"

from .evaluators.llm_judge import LLMJudge

__all__ = [
    "LLMJudge",
]