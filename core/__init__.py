"""
AI Testing Study - Core Modules

This package contains the core implementation for AI testing,
including MCP protocol testing, agent behavior evaluation,
and LLM hallucination detection.
"""

__version__ = "1.0.0"
__author__ = "Huangcheng"
__email__ = "huangcheng@example.com"

from .mcp_client import MCPClient, MCPConnectionConfig, MCPTestRunner
from .agent_tester import AgentTester, AgentTestConfig, AgentTestResult
from .evaluator import LLMEvaluator, EvaluationConfig, EvaluationResult, HallucinationType

__all__ = [
    "MCPClient",
    "MCPConnectionConfig",
    "MCPTestRunner",
    "AgentTester",
    "AgentTestConfig",
    "AgentTestResult",
    "LLMEvaluator",
    "EvaluationConfig",
    "EvaluationResult",
    "HallucinationType",
]