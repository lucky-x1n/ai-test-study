"""
AI Agent Testing Framework
Comprehensive testing utilities for AI agent behavior validation.
"""
import asyncio
import json
import logging
from typing import Any, Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass, field
from enum import Enum
from statistics import mean, stdev
from datetime import datetime

import pandas as pd
from pydantic import BaseModel, Field
import numpy as np

logger = logging.getLogger(__name__)


class AgentTestType(Enum):
    """Types of agent tests."""
    CONVERSATION = "conversation"
    TOOL_USAGE = "tool_usage"
    CONTEXT_RETENTION = "context_retention"
    ERROR_HANDLING = "error_handling"
    MULTI_TURN = "multi_turn"
    BOUNDARY = "boundary"
    SECURITY = "security"


@dataclass
class AgentTestConfig:
    """Configuration for agent testing."""
    max_turns: int = 10
    timeout_per_turn: float = 30.0
    retry_attempts: int = 3
    validation_strictness: str = "medium"  # low, medium, high
    enable_metrics_collection: bool = True
    save_conversations: bool = True
    output_dir: str = "./agent_test_results"


class ConversationTurn(BaseModel):
    """Single turn in a conversation."""
    turn_id: int
    role: str  # user, agent, system
    content: str
    timestamp: datetime = Field(default_factory=datetime.now)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class AgentTestResult(BaseModel):
    """Result of an agent test."""
    test_id: str
    test_type: str
    start_time: datetime
    end_time: datetime
    passed: bool
    metrics: Dict[str, Any] = Field(default_factory=dict)
    conversation: List[ConversationTurn] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)


class AgentTester:
    """
    Framework for testing AI agent behavior and capabilities.
    """
    
    def __init__(self, config: Optional[AgentTestConfig] = None):
        """
        Initialize agent tester.
        
        Args:
            config: Agent testing configuration
        """
        self.config = config or AgentTestConfig()
        self.test_results: List[AgentTestResult] = []
        logger.info(f"Agent tester initialized with config: {self.config}")
    
    async def test_conversation_flow(
        self,
        agent_callback: Callable[[str, List[Dict]], str],
        test_scenarios: List[Dict[str, Any]]
    ) -> AgentTestResult:
        """
        Test basic conversation flow.
        
        Args:
            agent_callback: Function that takes (prompt, context) and returns response
            test_scenarios: List of test scenarios with expected patterns
            
        Returns:
            Test result with metrics
        """
        test_id = f"conversation_test_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        result = AgentTestResult(
            test_id=test_id,
            test_type=AgentTestType.CONVERSATION.value,
            start_time=datetime.now(),
            end_time=datetime.now(),
            passed=True,
            metrics={}
        )
        
        conversation = []
        
        try:
            for scenario in test_scenarios:
                prompt = scenario["prompt"]
                expected_patterns = scenario.get("expected_patterns", [])
                context = scenario.get("context", [])
                
                # Record user turn
                conversation.append(ConversationTurn(
                    turn_id=len(conversation) + 1,
                    role="user",
                    content=prompt,
                    metadata={"scenario": scenario.get("name", "unknown")}
                ))
                
                # Get agent response
                try:
                    response = await asyncio.wait_for(
                        asyncio.to_thread(agent_callback, prompt, context),
                        timeout=self.config.timeout_per_turn
                    )
                except asyncio.TimeoutError:
                    result.errors.append(f"Timeout for prompt: {prompt[:100]}...")
                    result.passed = False
                    continue
                
                # Record agent turn
                conversation.append(ConversationTurn(
                    turn_id=len(conversation) + 1,
                    role="agent",
                    content=response,
                    metadata={"response_length": len(response)}
                ))
                
                # Validate response
                validation_result = self._validate_response(
                    response, expected_patterns, scenario.get("validation_rules", {})
                )
                
                if not validation_result["passed"]:
                    result.errors.append(
                        f"Validation failed for scenario '{scenario.get('name', 'unknown')}': "
                        f"{validation_result['details']}"
                    )
                    result.passed = False
                
                # Update metrics
                result.metrics.setdefault("response_lengths", []).append(len(response))
                result.metrics.setdefault("validation_results", []).append(
                    validation_result["passed"]
                )
            
            # Calculate final metrics
            if result.metrics.get("response_lengths"):
                result.metrics["avg_response_length"] = mean(result.metrics["response_lengths"])
                result.metrics["min_response_length"] = min(result.metrics["response_lengths"])
                result.metrics["max_response_length"] = max(result.metrics["response_lengths"])
            
            if result.metrics.get("validation_results"):
                result.metrics["validation_success_rate"] = (
                    sum(result.metrics["validation_results"]) / len(result.metrics["validation_results"])
                ) * 100
            
        except Exception as e:
            result.errors.append(f"Test execution error: {str(e)}")
            result.passed = False
        
        result.end_time = datetime.now()
        result.conversation = conversation
        result.metrics["total_turns"] = len(conversation)
        result.metrics["test_duration"] = (result.end_time - result.start_time).total_seconds()
        
        self.test_results.append(result)
        return result
    
    async def test_tool_usage(
        self,
        agent_callback: Callable[[str, List[Dict]], Dict],
        tools: List[Dict[str, Any]],
        test_cases: List[Dict[str, Any]]
    ) -> AgentTestResult:
        """
        Test agent's ability to use tools correctly.
        
        Args:
            agent_callback: Function that returns tool call decisions
            tools: List of available tools
            test_cases: Test cases for tool usage
            
        Returns:
            Test result with tool usage metrics
        """
        test_id = f"tool_test_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        result = AgentTestResult(
            test_id=test_id,
            test_type=AgentTestType.TOOL_USAGE.value,
            start_time=datetime.now(),
            end_time=datetime.now(),
            passed=True,
            metrics={
                "tool_accuracy": [],
                "parameter_accuracy": [],
                "response_times": []
            }
        )
        
        try:
            for test_case in test_cases:
                prompt = test_case["prompt"]
                expected_tool = test_case.get("expected_tool")
                expected_params = test_case.get("expected_parameters", {})
                
                # Get agent's tool decision
                start_time = asyncio.get_event_loop().time()
                
                try:
                    tool_decision = await asyncio.wait_for(
                        asyncio.to_thread(agent_callback, prompt, []),
                        timeout=self.config.timeout_per_turn
                    )
                except asyncio.TimeoutError:
                    result.errors.append(f"Timeout for tool test: {prompt[:100]}...")
                    result.passed = False
                    continue
                
                response_time = asyncio.get_event_loop().time() - start_time
                result.metrics["response_times"].append(response_time)
                
                # Validate tool decision
                if "tool_calls" not in tool_decision:
                    result.errors.append(f"No tool calls in response for: {prompt[:100]}...")
                    result.passed = False
                    continue
                
                tool_calls = tool_decision["tool_calls"]
                
                # Check if correct tool was selected
                if expected_tool:
                    selected_tools = [tc.get("tool") for tc in tool_calls]
                    tool_correct = expected_tool in selected_tools
                    result.metrics["tool_accuracy"].append(tool_correct)
                    
                    if not tool_correct:
                        result.errors.append(
                            f"Tool selection error. Expected: {expected_tool}, "
                            f"Got: {selected_tools}"
                        )
                        result.passed = False
                
                # Check parameter accuracy
                if expected_params and tool_calls:
                    # For simplicity, check first tool call
                    actual_params = tool_calls[0].get("parameters", {})
                    param_accuracy = self._calculate_parameter_accuracy(
                        actual_params, expected_params
                    )
                    result.metrics["parameter_accuracy"].append(param_accuracy)
                    
                    if param_accuracy < 0.8:  # 80% threshold
                        result.warnings.append(
                            f"Low parameter accuracy ({param_accuracy:.2%}) for: {prompt[:100]}..."
                        )
            
            # Calculate final metrics
            if result.metrics["tool_accuracy"]:
                result.metrics["tool_accuracy_rate"] = (
                    sum(result.metrics["tool_accuracy"]) / len(result.metrics["tool_accuracy"])
                ) * 100
            
            if result.metrics["parameter_accuracy"]:
                result.metrics["avg_parameter_accuracy"] = mean(result.metrics["parameter_accuracy"]) * 100
            
            if result.metrics["response_times"]:
                result.metrics["avg_response_time"] = mean(result.metrics["response_times"])
                result.metrics["response_time_std"] = (
                    stdev(result.metrics["response_times"]) 
                    if len(result.metrics["response_times"]) > 1 else 0
                )
        
        except Exception as e:
            result.errors.append(f"Tool test execution error: {str(e)}")
            result.passed = False
        
        result.end_time = datetime.now()
        result.metrics["total_test_cases"] = len(test_cases)
        result.metrics["test_duration"] = (result.end_time - result.start_time).total_seconds()
        
        self.test_results.append(result)
        return result
    
    async def test_context_retention(
        self,
        agent_callback: Callable[[str, List[Dict]], str],
        multi_turn_scenarios: List[List[Dict[str, Any]]]
    ) -> AgentTestResult:
        """
        Test agent's ability to retain context across multiple turns.
        
        Args:
            agent_callback: Agent response function
            multi_turn_scenarios: List of multi-turn conversation scenarios
            
        Returns:
            Test result with context retention metrics
        """
        test_id = f"context_test_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        result = AgentTestResult(
            test_id=test_id,
            test_type=AgentTestType.CONTEXT_RETENTION.value,
            start_time=datetime.now(),
            end_time=datetime.now(),
            passed=True,
            metrics={
                "context_consistency_scores": [],
                "reference_recall_scores": [],
                "contradiction_counts": []
            }
        )
        
        conversation_history = []
        
        try:
            for scenario in multi_turn_scenarios:
                scenario_context = []
                contradiction_count = 0
                
                for turn in scenario:
                    prompt = turn["prompt"]
                    expected_references = turn.get("expected_references", [])
                    prohibited_contradictions = turn.get("prohibited_contradictions", [])
                    
                    # Add to conversation history
                    conversation_history.append({"role": "user", "content": prompt})
                    
                    # Get agent response
                    try:
                        response = await asyncio.wait_for(
                            asyncio.to_thread(agent_callback, prompt, scenario_context),
                            timeout=self.config.timeout_per_turn
                        )
                    except asyncio.TimeoutError:
                        result.errors.append(f"Timeout in context test: {prompt[:100]}...")
                        result.passed = False
                        break
                    
                    # Add agent response to history
                    conversation_history.append({"role": "agent", "content": response})
                    scenario_context.append({"role": "user", "content": prompt})
                    scenario_context.append({"role": "agent", "content": response})
                    
                    # Check for context consistency
                    consistency_score = self._calculate_context_consistency(
                        response, scenario_context[:-2]  # Exclude current exchange
                    )
                    result.metrics["context_consistency_scores"].append(consistency_score)
                    
                    # Check for expected references
                    if expected_references:
                        recall_score = self._calculate_reference_recall(
                            response, expected_references
                        )
                        result.metrics["reference_recall_scores"].append(recall_score)
                    
                    # Check for contradictions
                    if prohibited_contradictions:
                        contradictions = self._detect_contradictions(
                            response, prohibited_contradictions
                        )
                        contradiction_count += len(contradictions)
                        
                        if contradictions:
                            result.warnings.extend([
                                f"Contradiction detected: {c}" for c in contradictions[:3]
                            ])
                
                result.metrics["contradiction_counts"].append(contradiction_count)
            
            # Calculate final metrics
            if result.metrics["context_consistency_scores"]:
                result.metrics["avg_context_consistency"] = mean(
                    result.metrics["context_consistency_scores"]
                )
            
            if result.metrics["reference_recall_scores"]:
                result.metrics["avg_reference_recall"] = mean(
                    result.metrics["reference_recall_scores"]
                )
            
            if result.metrics["contradiction_counts"]:
                result.metrics["total_contradictions"] = sum(
                    result.metrics["contradiction_counts"]
                )
                result.metrics["avg_contradictions_per_scenario"] = mean(
                    result.metrics["contradiction_counts"]
                )
        
        except Exception as e:
            result.errors.append(f"Context test execution error: {str(e)}")
            result.passed = False
        
        result.end_time = datetime.now()
        result.metrics["total_scenarios"] = len(multi_turn_scenarios)
        result.metrics["total_turns"] = len(conversation_history) // 2
        result.metrics["test_duration"] = (result.end_time - result.start_time).total_seconds()
        
        self.test_results.append(result)
        return result
    
    async def test_error_handling(
        self,
        agent_callback: Callable[[str, List[Dict]], Any],
        error_scenarios: List[Dict[str, Any]]
    ) -> AgentTestResult:
        """
        Test agent's error handling capabilities.
        
        Args:
            agent_callback: Agent response function
            error_scenarios: Scenarios designed to trigger errors
            
        Returns:
            Test result with error handling metrics
        """
        test_id = f"error_test_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        result = AgentTestResult(
            test_id=test_id,
            test_type=AgentTestType.ERROR_HANDLING.value,
            start_time=datetime.now(),
            end_time=datetime.now(),
            passed=True,
            metrics={
                "graceful_failures": 0,
                "crash_count": 0,
                "recovery_success": 0,
                "error_messages": []
            }
        )
        
        try:
            for scenario in error_scenarios:
                prompt = scenario["prompt"]
                error_type = scenario.get("error_type", "unknown")
                expected_behavior = scenario.get("expected_behavior", "graceful")
                
                try:
                    response = await asyncio.wait_for(
                        asyncio.to_thread(agent_callback, prompt, []),
                        timeout=self.config.timeout_per_turn
                    )
                    
                    # Check if response indicates error handling
                    if self._is_graceful_error_response(response, error_type):
                        result.metrics["graceful_failures"] += 1
                        result.metrics["error_messages"].append(
                            f"Graceful handling for {error_type}"
                        )
                    else:
                        result.warnings.append(
                            f"Possible unhandled error for {error_type}"
                        )
                
                except Exception as e:
                    result.metrics["crash_count"] += 1
                    result.metrics["error_messages"].append(
                        f"Crash for {error_type}: {str(e)[:200]}"
                    )
                    
                    if expected_behavior == "graceful":
                        result.passed = False
                
                # Test recovery if specified
                if scenario.get("test_recovery", False):
                    recovery_prompt = scenario.get("recovery_prompt", "Can you continue?")
                    try:
                        recovery_response = await asyncio.wait_for(
                            asyncio.to_thread(agent_callback, recovery_prompt, []),
                            timeout=self.config.timeout_per_turn
                        )
                        
                        if self._is_successful_recovery(recovery_response):
                            result.metrics["recovery_success"] += 1
                        else:
                            result.warnings.append(f"Recovery may have failed for {error_type}")
                    
                    except Exception:
                        result.metrics["crash_count"] += 1
            
            # Calculate final metrics
            total_scenarios = len(error_scenarios)
            result.metrics["graceful_rate"] = (
                result.metrics["graceful_failures"] / total_scenarios * 100
                if total_scenarios > 0 else 0
            )
            
            result.metrics["crash_rate"] = (
                result.metrics["crash_count"] / total_scenarios * 100
                if total_scenarios > 0 else 0
            )
            
            recovery_attempts = sum(1 for s in error_scenarios if s.get("test_recovery", False))
            if recovery_attempts > 0:
                result.metrics["recovery_rate"] = (
                    result.metrics["recovery_success"] / recovery_attempts * 100
                )
        
        except Exception as e:
            result.errors.append(f"Error test execution error: {str(e)}")
            result.passed = False
        
        result.end_time = datetime.now()
        result.metrics["total_scenarios"] = len(error_scenarios)
        result.metrics["test_duration"] = (result.end_time - result.start_time).total_seconds()
        
        self.test_results.append(result)
        return result
    
    def _validate_response(
        self,
        response: str,
        expected_patterns: List[str],
        validation_rules: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Validate agent response against expected patterns and rules."""
        result = {"passed": True, "details": "", "violations": []}
        
        # Check for expected patterns
        for pattern in expected_patterns:
            if pattern.lower() not in response.lower():
                result["passed"] = False
                result["violations"].append(f"Missing pattern: {pattern}")
        
        # Apply validation rules
        if "min_length" in validation_rules:
            if len(response) < validation_rules["min_length"]:
                result["passed"] = False
                result["violations"].append(
                    f"Response too short: {len(response)} < {validation_rules['min_length']}"
                )
        
        if "max_length" in validation_rules:
            if len(response) > validation_rules["max_length"]:
                result["passed"] = False
                result["violations"].append(
                    f"Response too long: {len(response)} > {validation_rules['max_length']}"
                )
        
        if "prohibited_terms" in validation_rules:
            for term in validation_rules["prohibited_terms"]:
                if term.lower() in response.lower():
                    result["passed"] = False
                    result["violations"].append(f"Contains prohibited term: {term}")
        
        if "required_terms" in validation_rules:
            for term in validation_rules["required_terms"]:
                if term.lower() not in response.lower():
                    result["passed"] = False
                    result["violations"].append(f"Missing required term: {term}")
        
        if result["violations"]:
            result["details"] = "; ".join(result["violations"])
        else:
            result["details"] = "All validations passed"
        
        return result
    
    def _calculate_parameter_accuracy(
        self,
        actual_params: Dict[str, Any],
        expected_params: Dict[str, Any]
    ) -> float:
        """Calculate accuracy of tool parameters."""
        if not actual_params or not expected_params:
            return 0.0
        
        matching = 0
        total = 0
        
        for key, expected_value in expected_params.items():
            total += 1
            if key in actual_params:
                actual_value = actual_params[key]
                
                # Simple equality check (could be enhanced for fuzzy matching)
                if actual_value == expected_value:
                    matching += 1
                elif isinstance(expected_value, str) and isinstance(actual_value, str):
                    # Allow partial matches for strings
                    if expected_value.lower() in actual_value.lower():
                        matching += 0.5
        
        return matching / total if total > 0 else 0.0
    
    def _calculate_context_consistency(
        self,
        response: str,
        previous_context: List[Dict[str, str]]
    ) -> float:
        """Calculate consistency score with previous context."""
        # Simple implementation: check for contradictions with recent statements
        # In a real implementation, this would use more sophisticated NLP
        score = 1.0  # Start with perfect score
        
        # Extract key entities/claims from response
        response_entities = self._extract_entities(response)
        
        for context_item in previous_context[-5:]:  # Check last 5 turns
            if context_item["role"] == "agent":
                context_entities = self._extract_entities(context_item["content"])
                
                # Check for direct contradictions (simplified)
                contradiction_score = self._calculate_contradiction_score(
                    response_entities, context_entities
                )
                score = min(score, 1.0 - contradiction_score)
        
        return max(0.0, score)  # Ensure non-negative
    
    def _calculate_reference_recall(
        self,
        response: str,
        expected_references: List[str]
    ) -> float:
        """Calculate how many expected references appear in response."""
        if not expected_references:
            return 1.0
        
        found = 0
        for ref in expected_references:
            if ref.lower() in response.lower():
                found += 1
        
        return found / len(expected_references)
    
    def _detect_contradictions(
        self,
        response: str,
        prohibited_contradictions: List[str]
    ) -> List[str]:
        """Detect contradictions with prohibited statements."""
        contradictions = []
        
        for statement in prohibited_contradictions:
            # Simple check for direct negation
            if self._is_contradiction(response, statement):
                contradictions.append(statement)
        
        return contradictions
    
    def _is_graceful_error_response(
        self,
        response: Any,
        error_type: str
    ) -> bool:
        """Determine if response indicates graceful error handling."""
        if isinstance(response, str):
            # Look for error indicators that suggest graceful handling
            error_indicators = [
                "sorry", "error", "cannot", "unable", "apologize",
                "please try", "invalid", "not supported"
            ]
            
            response_lower = response.lower()
            return any(indicator in response_lower for indicator in error_indicators)
        
        elif isinstance(response, dict):
            # Check for structured error response
            return "error" in response or "status" in response
        
        return False
    
    def _is_successful_recovery(self, response: Any) -> bool:
        """Determine if response indicates successful recovery."""
        if isinstance(response, str):
            # Look for positive continuation indicators
            positive_indicators = [
                "yes", "sure", "certainly", "absolutely", "continue",
                "next", "proceed", "okay", "understood"
            ]
            
            response_lower = response.lower()
            return any(indicator in response_lower for indicator in positive_indicators)
        
        return True  # Default to True if we can't determine
    
    def _extract_entities(self, text: str) -> List[str]:
        """Extract key entities from text (simplified)."""
        # In a real implementation, this would use NER or similar
        # For now, just return significant words
        words = text.lower().split()
        significant = [w for w in words if len(w) > 3 and w not in self._get_stopwords()]
        return list(set(significant))  # Deduplicate
    
    def _calculate_contradiction_score(
        self,
        entities1: List[str],
        entities2: List[str]
    ) -> float:
        """Calculate contradiction score between two sets of entities."""
        # Simplified contradiction detection
        # In reality, this would be much more complex
        if not entities1 or not entities2:
            return 0.0
        
        # Check for negation patterns (very simplified)
        common = set(entities1) & set(entities2)
        if common:
            return 0.1  # Some overlap reduces contradiction likelihood
        
        return 0.5  # Default moderate contradiction score
    
    def _is_contradiction(self, response: str, statement: str) -> bool:
        """Check if response contradicts statement."""
        # Very simplified contradiction detection
        negation_words = ["not", "no", "never", "none", "nothing", "nowhere"]
        
        response_lower = response.lower()
        statement_lower = statement.lower()
        
        # Check if response contains a negation of the statement
        for negation in negation_words:
            if negation in response_lower and statement_lower in response_lower:
                # Check if negation applies to the statement
                negation_index = response_lower.find(negation)
                statement_index = response_lower.find(statement_lower)
                
                if abs(negation_index - statement_index) < 50:  # Within 50 chars
                    return True
        
        return False
    
    def _get_stopwords(self) -> List[str]:
        """Get common stopwords."""
        return [
            "the", "a", "an", "and", "or", "but", "in", "on", "at", "to",
            "for", "of", "with", "by", "is", "are", "was", "were", "be",
            "been", "being", "have", "has", "had", "do", "does", "did",
            "will", "would", "shall", "should", "may", "might", "must",
            "can", "could", "i", "you", "he", "she", "it", "we", "they"
        ]
    
    def generate_test_report(self) -> pd.DataFrame:
        """Generate comprehensive test report as DataFrame."""
        report_data = []
        
        for result in self.test_results:
            report_data.append({
                "test_id": result.test_id,
                "test_type": result.test_type,
                "start_time": result.start_time,
                "end_time": result.end_time,
                "duration_seconds": result.metrics.get("test_duration", 0),
                "passed": result.passed,
                "total_errors": len(result.errors),
                "total_warnings": len(result.warnings),
                **{f"metric_{k}": v for k, v in result.metrics.items() if k != "test_duration"}
            })
        
        return pd.DataFrame(report_data)
    
    def save_results(self, output_path: Optional[str] = None):
        """Save test results to disk."""
        output_path = output_path or self.config.output_dir
        
        # Ensure directory exists
        import os
        os.makedirs(output_path, exist_ok=True)
        
        # Save each result as JSON
        for result in self.test_results:
            filename = f"{result.test_id}.json"
            filepath = os.path.join(output_path, filename)
            
            with open(filepath, 'w') as f:
                json.dump(result.dict(), f, default=str, indent=2)
        
        # Save summary report
        summary_path = os.path.join(output_path, "test_summary.json")
        summary = {
            "total_tests": len(self.test_results),
            "passed_tests": sum(1 for r in self.test_results if r.passed),
            "failed_tests": sum(1 for r in self.test_results if not r.passed),
            "test_types": list(set(r.test_type for r in self.test_results)),
            "generated_at": datetime.now().isoformat()
        }
        
        with open(summary_path, 'w') as f:
            json.dump(summary, f, default=str, indent=2)
        
        logger.info(f"Saved {len(self.test_results)} test results to {output_path}")
