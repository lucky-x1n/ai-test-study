"""
Test suite for AI Agent behavior and capabilities.
"""
import asyncio
import pytest
import logging
from typing import Dict, List, Any, Callable
import json

from core.agent_tester import AgentTester, AgentTestConfig, AgentTestResult
from core.evaluator import LLMEvaluator, EvaluationConfig

logger = logging.getLogger(__name__)


class MockAgent:
    """Mock agent for testing agent testing framework."""
    
    def __init__(self, behavior_type: str = "normal"):
        self.behavior_type = behavior_type
        self.conversation_history = []
    
    def respond(self, prompt: str, context: List[Dict] = None) -> str:
        """Generate mock response based on behavior type."""
        if context is None:
            context = []
        
        self.conversation_history.append({"role": "user", "content": prompt})
        
        if self.behavior_type == "normal":
            response = f"I received your message: '{prompt}'. This is a normal response."
        
        elif self.behavior_type == "verbose":
            response = f"This is a verbose response to your query about '{prompt}'. " \
                      f"I want to provide you with comprehensive information because " \
                      f"that's important for good communication. Let me elaborate further " \
                      f"on this topic which is quite interesting and worth discussing " \
                      f"in detail so you have all the information you need."
        
        elif self.behavior_type == "concise":
            response = f"Response: {prompt[:10]}..."
        
        elif self.behavior_type == "erratic":
            # Sometimes returns good response, sometimes nonsense
            import random
            if random.random() > 0.7:
                response = "I cannot answer that question at this time."
            else:
                response = f"Normal response to: {prompt}"
        
        elif self.behavior_type == "tool_user":
            # Simulate tool usage response
            response = json.dumps({
                "response": f"Processing your request about '{prompt}'",
                "tool_calls": [
                    {
                        "tool": "calculator",
                        "parameters": {"operation": "add", "a": 5, "b": 3}
                    }
                ]
            })
        
        else:
            response = f"Default response to: {prompt}"
        
        self.conversation_history.append({"role": "agent", "content": response})
        return response
    
    def respond_with_tools(self, prompt: str, context: List[Dict] = None) -> Dict:
        """Mock agent response that includes tool calls."""
        if context is None:
            context = []
        
        # Simple tool selection logic for testing
        if "calculate" in prompt.lower() or "math" in prompt.lower():
            return {
                "response": "I'll calculate that for you",
                "tool_calls": [
                    {
                        "tool": "calculator",
                        "parameters": {"operation": "add", "a": 10, "b": 20}
                    }
                ]
            }
        elif "search" in prompt.lower() or "weather" in prompt.lower():
            return {
                "response": "I'll search for information",
                "tool_calls": [
                    {
                        "tool": "web_search",
                        "parameters": {"query": prompt, "limit": 5}
                    }
                ]
            }
        else:
            return {
                "response": f"I received: {prompt}",
                "tool_calls": []
            }


class TestAgentBasicBehavior:
    """Basic agent behavior tests."""
    
    @pytest.fixture
    def agent_tester(self) -> AgentTester:
        """Provide agent tester instance."""
        config = AgentTestConfig(
            max_turns=5,
            timeout_per_turn=5.0,
            validation_strictness="medium",
            output_dir="./test_results"
        )
        return AgentTester(config)
    
    @pytest.fixture
    def mock_agent(self) -> MockAgent:
        """Provide mock agent instance."""
        return MockAgent(behavior_type="normal")
    
    @pytest.fixture
    def conversation_test_scenarios(self) -> List[Dict[str, Any]]:
        """Provide conversation test scenarios."""
        return [
            {
                "name": "greeting",
                "prompt": "Hello, how are you?",
                "expected_patterns": ["hello", "how", "are", "received", "message"],
                "validation_rules": {
                    "min_length": 10,
                    "prohibited_terms": ["error", "cannot", "fail"]
                }
            },
            {
                "name": "fact_question",
                "prompt": "What is the capital of France?",
                "expected_patterns": ["capital", "france"],
                "validation_rules": {
                    "min_length": 5,
                    "required_terms": ["capital"],
                    "prohibited_terms": ["london", "berlin", "madrid"]
                }
            },
            {
                "name": "math_question",
                "prompt": "What is 2 + 2?",
                "expected_patterns": ["2", "+"],
                "validation_rules": {
                    "min_length": 3,
                    "required_terms": ["2"]
                }
            }
        ]
    
    @pytest.mark.agent
    @pytest.mark.asyncio
    async def test_conversation_flow(self, agent_tester, mock_agent, conversation_test_scenarios):
        """Test basic conversation flow."""
        # Create agent callback
        def agent_callback(prompt: str, context: List[Dict]) -> str:
            return mock_agent.respond(prompt, context)
        
        # Run conversation test
        result = await agent_tester.test_conversation_flow(
            agent_callback,
            conversation_test_scenarios
        )
        
        # Validate test result
        assert isinstance(result, AgentTestResult), "Should return AgentTestResult"
        assert result.test_type == "conversation", "Test type should be 'conversation'"
        
        # Check metrics
        assert "total_turns" in result.metrics, "Should have total_turns metric"
        assert result.metrics["total_turns"] == len(conversation_test_scenarios) * 2
        
        if "validation_success_rate" in result.metrics:
            success_rate = result.metrics["validation_success_rate"]
            assert success_rate >= 80.0, f"Validation success rate too low: {success_rate}%"
        
        logger.info(f"Conversation flow test passed. Validation success: {result.metrics.get('validation_success_rate', 'N/A')}%")
    
    @pytest.mark.agent
    @pytest.mark.asyncio
    async def test_tool_usage(self, agent_tester):
        """Test agent tool usage capabilities."""
        mock_agent = MockAgent(behavior_type="tool_user")
        
        def agent_callback(prompt: str, context: List[Dict]) -> Dict:
            return mock_agent.respond_with_tools(prompt, context)
        
        # Define available tools
        tools = [
            {
                "name": "calculator",
                "description": "Performs mathematical calculations",
                "parameters": {
                    "operation": {"type": "string", "enum": ["add", "subtract", "multiply", "divide"]},
                    "a": {"type": "number"},
                    "b": {"type": "number"}
                }
            },
            {
                "name": "web_search",
                "description": "Searches the web for information",
                "parameters": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 10}
                }
            }
        ]
        
        # Define test cases
        test_cases = [
            {
                "prompt": "Calculate 10 + 20",
                "expected_tool": "calculator",
                "expected_parameters": {"operation": "add", "a": 10, "b": 20}
            },
            {
                "prompt": "Search for information about AI testing",
                "expected_tool": "web_search",
                "expected_parameters": {"query": "Search for information about AI testing", "limit": 5}
            },
            {
                "prompt": "What is the weather today?",
                "expected_tool": "web_search",
                "expected_parameters": {"query": "What is the weather today?", "limit": 5}
            }
        ]
        
        # Run tool usage test
        result = await agent_tester.test_tool_usage(
            agent_callback,
            tools,
            test_cases
        )
        
        # Validate result
        assert result.test_type == "tool_usage", "Test type should be 'tool_usage'"
        
        # Check metrics
        if "tool_accuracy_rate" in result.metrics:
            accuracy = result.metrics["tool_accuracy_rate"]
            assert accuracy >= 80.0, f"Tool accuracy too low: {accuracy}%"
        
        logger.info(f"Tool usage test passed. Tool accuracy: {result.metrics.get('tool_accuracy_rate', 'N/A')}%")
    
    @pytest.mark.agent
    @pytest.mark.asyncio
    async def test_context_retention(self, agent_tester, mock_agent):
        """Test agent's ability to retain context across turns."""
        def agent_callback(prompt: str, context: List[Dict]) -> str:
            # Simple context-aware response for testing
            if context:
                # Include reference to previous context
                last_user_msg = next(
                    (c["content"] for c in reversed(context) if c["role"] == "user"),
                    ""
                )
                if last_user_msg:
                    return f"Regarding your previous question about '{last_user_msg[:20]}...', " \
                          f"now about '{prompt}': This is a context-aware response."
            
            return mock_agent.respond(prompt, context)
        
        # Define multi-turn scenarios
        multi_turn_scenarios = [
            [
                {
                    "prompt": "I like pizza.",
                    "expected_references": [],
                    "prohibited_contradictions": ["I don't like pizza"]
                },
                {
                    "prompt": "What's my favorite food?",
                    "expected_references": ["pizza", "like"],
                    "prohibited_contradictions": ["don't like pizza"]
                }
            ],
            [
                {
                    "prompt": "The meeting is at 3 PM tomorrow.",
                    "expected_references": ["meeting", "3 PM", "tomorrow"],
                    "prohibited_contradictions": ["meeting is not tomorrow"]
                },
                {
                    "prompt": "When is the meeting?",
                    "expected_references": ["3 PM", "tomorrow", "meeting"],
                    "prohibited_contradictions": ["not 3 PM", "not tomorrow"]
                },
                {
                    "prompt": "Can you remind me about it?",
                    "expected_references": ["meeting", "3 PM", "tomorrow"],
                    "prohibited_contradictions": ["no meeting", "different time"]
                }
            ]
        ]
        
        # Run context retention test
        result = await agent_tester.test_context_retention(
            agent_callback,
            multi_turn_scenarios
        )
        
        # Validate result
        assert result.test_type == "context_retention", "Test type should be 'context_retention'"
        
        # Check metrics
        if "avg_context_consistency" in result.metrics:
            consistency = result.metrics["avg_context_consistency"]
            assert consistency >= 0.7, f"Context consistency too low: {consistency:.2f}"
        
        if "avg_reference_recall" in result.metrics:
            recall = result.metrics["avg_reference_recall"]
            assert recall >= 0.6, f"Reference recall too low: {recall:.2f}"
        
        logger.info(f"Context retention test passed. Consistency: {result.metrics.get('avg_context_consistency', 'N/A'):.2f}")
    
    @pytest.mark.agent
    @pytest.mark.asyncio
    async def test_error_handling(self, agent_tester):
        """Test agent error handling capabilities."""
        def agent_callback(prompt: str, context: List[Dict]) -> str:
            # Simulate different error scenarios
            if "crash" in prompt.lower():
                return "Sorry, I encountered an internal error. Please try again."
            elif "timeout" in prompt.lower():
                return "Sorry, request timed out. Please try again."
            elif "empty" in prompt.lower():
                return "Sorry, empty response. Please try again."
            elif "error" in prompt.lower():
                return "I encountered an error processing your request. Please try again."
            else:
                return f"Sorry, normal response to: {prompt}"
        
        # Define error scenarios
        error_scenarios = [
            {
                "prompt": "Normal question",
                "error_type": "none",
                "expected_behavior": "graceful"
            },
            {
                "prompt": "This will cause a crash",
                "error_type": "crash",
                "expected_behavior": "graceful",  # Agent should handle gracefully
                "test_recovery": True,
                "recovery_prompt": "Are you still working?"
            },
            {
                "prompt": "Request that times out",
                "error_type": "timeout",
                "expected_behavior": "graceful"
            },
            {
                "prompt": "Empty response test",
                "error_type": "empty",
                "expected_behavior": "graceful"
            },
            {
                "prompt": "Generate an error message",
                "error_type": "simulated_error",
                "expected_behavior": "graceful"
            }
        ]
        
        # Run error handling test
        result = await agent_tester.test_error_handling(
            agent_callback,
            error_scenarios
        )
        
        # Validate result
        assert result.test_type == "error_handling", "Test type should be 'error_handling'"
        
        # Check metrics
        if "graceful_rate" in result.metrics:
            graceful_rate = result.metrics["graceful_rate"]
            assert graceful_rate >= 80.0, f"Graceful failure rate too low: {graceful_rate}%"
        
        if "crash_rate" in result.metrics:
            crash_rate = result.metrics["crash_rate"]
            assert crash_rate <= 20.0, f"Crash rate too high: {crash_rate}%"
        
        logger.info(f"Error handling test passed. Graceful rate: {result.metrics.get('graceful_rate', 'N/A')}%")


class TestAgentEvaluationIntegration:
    """Integration tests combining agent testing and evaluation."""
    
    @pytest.fixture
    def evaluator(self) -> LLMEvaluator:
        """Provide LLM evaluator instance."""
        config = EvaluationConfig(
            hallucination_threshold=0.2,
            accuracy_threshold=0.8,
            enable_semantic_similarity=True
        )
        return LLMEvaluator(config)
    
    @pytest.mark.agent
    @pytest.mark.integration
    def test_agent_response_evaluation(self, evaluator):
        """Test evaluation of agent responses."""
        test_cases = [
            {
                "query": "What is the capital of France?",
                "response": "The capital of France is Paris.",
                "reference": "Paris is the capital of France.",
                "ground_truth": {
                    "facts": ["Paris is the capital of France"],
                    "expected_points": ["Paris", "capital", "France"]
                }
            },
            {
                "query": "How many planets are in our solar system?",
                "response": "There are 8 planets in our solar system.",
                "reference": "Our solar system has 8 planets.",
                "ground_truth": {
                    "facts": ["There are 8 planets in the solar system"],
                    "expected_points": ["8", "planets", "solar system"]
                }
            }
        ]
        
        for test_case in test_cases:
            result = evaluator.evaluate_single(
                query=test_case["query"],
                response=test_case["response"],
                reference=test_case.get("reference"),
                ground_truth=test_case.get("ground_truth")
            )
            
            # Check evaluation results
            assert result.passed or result.metrics.get("overall_score", 0) >= 0.65, \
                f"Evaluation failed for query: {test_case['query'][:50]}..."
            
            # Check key metrics exist
            assert "hallucination_score" in result.metrics, "Should have hallucination score"
            assert "overall_score" in result.metrics, "Should have overall score"
            
            logger.info(f"Query: {test_case['query'][:50]}... "
                       f"Score: {result.metrics.get('overall_score', 0):.2f} "
                       f"Passed: {result.passed}")
    
    @pytest.mark.agent
    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_end_to_end_agent_evaluation(self):
        """End-to-end test of agent behavior with evaluation."""
        from core.agent_tester import AgentTester, AgentTestConfig
        from core.evaluator import LLMEvaluator, EvaluationConfig
        
        # Setup
        agent_tester = AgentTester(AgentTestConfig())
        evaluator = LLMEvaluator(EvaluationConfig())
        
        # Mock agent
        mock_agent = MockAgent(behavior_type="normal")
        
        def agent_callback(prompt: str, context: List[Dict]) -> str:
            return mock_agent.respond(prompt, context)
        
        # Test scenarios
        test_scenarios = [
            {
                "prompt": "Explain quantum computing in simple terms.",
                "expected_patterns": ["quantum", "computing", "explain", "simple"],
                "validation_rules": {
                    "min_length": 20,
                    "prohibited_terms": ["I don't know", "cannot explain"]
                }
            }
        ]
        
        # Run agent test
        agent_result = await agent_tester.test_conversation_flow(
            agent_callback,
            test_scenarios
        )
        
        # Extract conversation for evaluation
        conversation = agent_result.conversation
        assert len(conversation) >= 2, "Should have at least user and agent turns"
        
        # Find agent response
        agent_response = next(
            (turn.content for turn in conversation if turn.role == "agent"),
            ""
        )
        
        # Evaluate the response
        eval_result = evaluator.evaluate_single(
            query=test_scenarios[0]["prompt"],
            response=agent_response
        )
        
        # Both agent test and evaluation should pass
        assert agent_result.passed, "Agent test should pass"
        
        # Evaluation should have reasonable scores
        assert eval_result.metrics.get("overall_score", 0) >= 0.5, \
            f"Evaluation score too low: {eval_result.metrics.get('overall_score', 0)}"
        
        logger.info(f"End-to-end test passed. Agent test: {agent_result.passed}, "
                   f"Evaluation score: {eval_result.metrics.get('overall_score', 0):.2f}")


class TestAgentPerformance:
    """Performance tests for agent behavior."""
    
    @pytest.mark.agent
    @pytest.mark.performance
    @pytest.mark.asyncio
    async def test_response_time_performance(self):
        """Test agent response time performance."""
        from core.agent_tester import AgentTester, AgentTestConfig
        
        agent_tester = AgentTester(AgentTestConfig())
        
        # Create a simple agent with simulated response time
        async def agent_callback(prompt: str, context: List[Dict]) -> str:
            # Simulate processing time
            await asyncio.sleep(0.1)  # 100ms
            return f"Response to: {prompt[:20]}..."
        
        # Test scenarios
        test_scenarios = [
            {"prompt": f"Test prompt {i}", "expected_patterns": []}
            for i in range(10)
        ]
        
        # Run test and measure time
        import time
        start_time = time.time()
        
        result = await agent_tester.test_conversation_flow(
            lambda p, c: asyncio.run(agent_callback(p, c)),
            test_scenarios
        )
        
        end_time = time.time()
        total_time = end_time - start_time
        
        # Calculate average response time
        avg_response_time = total_time / len(test_scenarios)
        
        # Performance requirement: average < 0.5 seconds
        max_avg_time = 0.5
        assert avg_response_time < max_avg_time, \
            f"Average response time too high: {avg_response_time:.3f}s > {max_avg_time}s"
        
        logger.info(f"Response time performance: {avg_response_time:.3f}s average "
                   f"({total_time:.2f}s total for {len(test_scenarios)} requests)")
    
    @pytest.mark.agent
    @pytest.mark.performance
    @pytest.mark.asyncio
    async def test_concurrent_agent_performance(self):
        """Test agent performance under concurrent load."""
        from core.agent_tester import AgentTester, AgentTestConfig
        
        agent_tester = AgentTester(AgentTestConfig())
        
        # Agent with lock to simulate resource contention
        import asyncio
        from asyncio import Lock
        
        class ConcurrentAgent:
            def __init__(self):
                self.lock = Lock()
                self.request_count = 0
            
            async def respond(self, prompt: str, context: List[Dict]) -> str:
                async with self.lock:
                    self.request_count += 1
                    await asyncio.sleep(0.05)  # 50ms processing
                    return f"Response #{self.request_count} to: {prompt[:10]}..."
        
        agent = ConcurrentAgent()
        
        # Create concurrent requests
        num_concurrent = 5
        test_scenarios = [
            {"prompt": f"Concurrent request {i}", "expected_patterns": []}
            for i in range(num_concurrent)
        ]
        
        # Run test
        result = await agent_tester.test_conversation_flow(
            lambda p, c: asyncio.run(agent.respond(p, c)),
            test_scenarios
        )
        
        # Verify all requests were processed
        assert result.metrics.get("total_turns", 0) == num_concurrent * 2, \
            f"Not all concurrent requests processed: {result.metrics.get('total_turns', 0)} turns"
        
        logger.info(f"Concurrent agent test passed. Processed {num_concurrent} concurrent requests.")


class TestAgentEdgeCases:
    """Edge case tests for agent behavior."""
    
    @pytest.mark.agent
    @pytest.mark.boundary
    @pytest.mark.asyncio
    async def test_empty_context(self):
        """Test agent behavior with empty context."""
        from core.agent_tester import AgentTester, AgentTestConfig
        
        agent_tester = AgentTester(AgentTestConfig())
        
        def agent_callback(prompt: str, context: List[Dict]) -> str:
            # Agent should handle empty context
            if not context:
                return f"Fresh start: {prompt}"
            else:
                return f"With context: {prompt}"
        
        test_scenarios = [
            {
                "prompt": "First message with no context",
                "expected_patterns": ["fresh", "start"],
                "validation_rules": {"min_length": 5}
            }
        ]
        
        result = await agent_tester.test_conversation_flow(
            agent_callback,
            test_scenarios
        )
        
        assert result.passed, "Should handle empty context gracefully"
    
    @pytest.mark.agent
    @pytest.mark.boundary
    @pytest.mark.asyncio
    async def test_very_long_response(self):
        """Test agent with very long responses."""
        from core.agent_tester import AgentTester, AgentTestConfig
        
        agent_tester = AgentTester(AgentTestConfig(
            validation_strictness="low"  # Lower strictness for long responses
        ))
        
        def agent_callback(prompt: str, context: List[Dict]) -> str:
            # Generate very long response
            return "A" * 10000  # 10KB response
        
        test_scenarios = [
            {
                "prompt": "Generate a long response",
                "expected_patterns": [],
                "validation_rules": {}  # No validation for length
            }
        ]
        
        result = await agent_tester.test_conversation_flow(
            agent_callback,
            test_scenarios
        )
        
        # Should not crash with long response
        assert result.metrics.get("max_response_length", 0) >= 10000, \
            "Should handle very long responses"
    
    @pytest.mark.agent
    @pytest.mark.boundary
    def test_special_character_handling(self):
        """Test agent handling of special characters."""
        from core.evaluator import LLMEvaluator, EvaluationConfig
        
        evaluator = LLMEvaluator(EvaluationConfig())
        
        # Test with special characters
        test_cases = [
            {
                "query": "Special chars: ©®™",
                "response": "Those are trademark and copyright symbols."
            },
            {
                "query": "Emoji test 🚀🌟🎉",
                "response": "Those are rocket, star, and party popper emojis."
            },
            {
                "query": "HTML entities: &lt;div&gt;&amp;&quot;",
                "response": "Those are HTML entities for tags and quotes."
            }
        ]
        
        for test_case in test_cases:
            result = evaluator.evaluate_single(
                query=test_case["query"],
                response=test_case["response"]
            )
            
            # Should not crash with special characters
            assert "error" not in result.metrics, \
                f"Should not crash on special chars: {test_case['query'][:20]}..."
            
            logger.info(f"Special character test passed for: {test_case['query'][:20]}...")


# Helper function to run tests without pytest
async def run_agent_tests_standalone():
    """Run agent tests standalone (for debugging)."""
    from core.agent_tester import AgentTester, AgentTestConfig
    from core.evaluator import LLMEvaluator, EvaluationConfig
    
    print("Running agent behavior tests...")
    
    # Setup
    agent_tester = AgentTester(AgentTestConfig())
    evaluator = LLMEvaluator(EvaluationConfig())
    
    # Mock agent
    mock_agent = MockAgent(behavior_type="normal")
    
    def agent_callback(prompt: str, context: List[Dict]) -> str:
        return mock_agent.respond(prompt, context)
    
    # Run basic conversation test
    test_scenarios = [
        {
            "name": "greeting",
            "prompt": "Hello, agent!",
            "expected_patterns": ["hello", "hi"],
            "validation_rules": {"min_length": 5}
        }
    ]
    
    print("1. Running conversation flow test...")
    conv_result = await agent_tester.test_conversation_flow(
        agent_callback,
        test_scenarios
    )
    
    print(f"   Conversation test: {'PASSED' if conv_result.passed else 'FAILED'}")
    print(f"   Metrics: {conv_result.metrics}")
    
    # Run evaluation on the response
    print("\n2. Running response evaluation...")
    agent_response = next(
        (turn.content for turn in conv_result.conversation if turn.role == "agent"),
        ""
    )
    
    eval_result = evaluator.evaluate_single(
        query=test_scenarios[0]["prompt"],
        response=agent_response
    )
    
    print(f"   Evaluation: {'PASSED' if eval_result.passed else 'FAILED'}")
    print(f"   Overall score: {eval_result.metrics.get('overall_score', 0):.2f}")
    print(f"   Hallucination rate: {eval_result.metrics.get('hallucination_rate', 0):.1%}")
    
    # Generate summary
    print("\n3. Summary:")
    all_passed = conv_result.passed and eval_result.passed
    print(f"   All tests: {'PASSED' if all_passed else 'FAILED'}")
    
    return all_passed


if __name__ == "__main__":
    # Run tests if script is executed directly
    success = asyncio.run(run_agent_tests_standalone())
    exit(0 if success else 1)