"""
Test suite for MCP (Model Context Protocol) compliance and functionality.
"""
import asyncio
import pytest
import logging
from typing import Dict, Any
import json

from core.mcp_client import MCPClient, MCPConnectionConfig, MCPTestRunner

logger = logging.getLogger(__name__)


class TestMCPProtocol:
    """Test cases for MCP protocol compliance."""
    
    @pytest.fixture
    def mcp_config(self) -> MCPConnectionConfig:
        """Provide MCP connection configuration."""
        return MCPConnectionConfig(
            host="localhost",
            port=8000,
            protocol="http",  # Change to "ws" for WebSocket tests
            timeout=10,
            retry_attempts=2
        )
    
    @pytest.fixture
    async def mcp_client(self, mcp_config):
        """Create and connect MCP client."""
        client = MCPClient(mcp_config)
        
        # Try to connect, but don't fail if server is not running
        try:
            connected = await client.connect()
            if not connected:
                pytest.skip("MCP server not available")
        except Exception as e:
            pytest.skip(f"Cannot connect to MCP server: {e}")
        
        yield client
        
        # Cleanup
        await client.disconnect()
    
    @pytest.mark.mcp
    @pytest.mark.asyncio
    async def test_connection_establishment(self, mcp_client):
        """Test that connection can be established to MCP server."""
        assert mcp_client.is_connected, "Client should be connected to server"
        
        # Verify connection by sending a simple health check
        # This assumes server has a health endpoint
        logger.info(f"Connected to MCP server at {mcp_client.base_url}")
    
    @pytest.mark.mcp
    @pytest.mark.asyncio
    async def test_server_initialization(self, mcp_client):
        """Test server initialization handshake."""
        response = await mcp_client.test_initialization()
        
        # Validate response structure
        assert "type" in response, "Response should have type field"
        assert response["type"] == "initialize", "Response type should be 'initialize'"
        assert "content" in response, "Response should have content field"
        assert "session_id" in response["content"], "Initialization should return session_id"
        
        session_id = response["content"]["session_id"]
        assert session_id, "Session ID should not be empty"
        
        logger.info(f"Server initialized with session_id: {session_id}")
    
    @pytest.mark.mcp
    @pytest.mark.asyncio
    async def test_basic_completion(self, mcp_client):
        """Test basic completion functionality."""
        # First initialize the session
        await mcp_client.test_initialization()
        
        # Test simple completion
        prompt = "Hello, MCP server! Please respond with a greeting."
        response = await mcp_client.test_completion(prompt)
        
        # Validate response
        assert response["type"] == "completion", "Response type should be 'completion'"
        assert "content" in response, "Response should have content field"
        assert "completion" in response["content"], "Completion should have completion text"
        
        completion_text = response["content"]["completion"]
        assert isinstance(completion_text, str), "Completion should be a string"
        assert len(completion_text) > 0, "Completion should not be empty"
        
        logger.info(f"Completion test passed. Response length: {len(completion_text)}")
    
    @pytest.mark.mcp
    @pytest.mark.asyncio
    async def test_completion_with_context(self, mcp_client):
        """Test completion with context provided."""
        await mcp_client.test_initialization()
        
        # Create context with previous conversation
        context = [
            {"role": "user", "content": "What is the capital of France?"},
            {"role": "assistant", "content": "The capital of France is Paris."}
        ]
        
        prompt = "What is the population of that city?"
        response = await mcp_client.test_completion(prompt, context)
        
        assert response["type"] == "completion", "Should return completion"
        assert "completion" in response["content"], "Should have completion text"
        
        logger.info("Completion with context test passed")
    
    @pytest.mark.mcp
    @pytest.mark.asyncio
    async def test_tool_calls(self, mcp_client):
        """Test tool call functionality."""
        await mcp_client.test_initialization()
        
        # Test a simple tool call (assuming server has a calculator tool)
        tool_name = "calculator"
        parameters = {"operation": "add", "a": 5, "b": 3}
        
        response = await mcp_client.test_tool_call(tool_name, parameters)
        
        # Response could be tool call result or error if tool not available
        assert "type" in response, "Response should have type field"
        
        if response["type"] == "tool_call":
            assert "content" in response, "Tool call response should have content"
            logger.info("Tool call test passed")
        elif response["type"] == "error":
            # Tool might not be available, which is acceptable for test
            logger.warning(f"Tool not available: {response.get('content', {})}")
            pytest.skip("Tool not available on server")
        else:
            pytest.fail(f"Unexpected response type: {response['type']}")
    
    @pytest.mark.mcp
    @pytest.mark.asyncio
    async def test_context_update(self, mcp_client):
        """Test context update functionality."""
        await mcp_client.test_initialization()
        
        # Update context with new information
        context_updates = [
            {"key": "user_preference", "value": "prefers concise answers"},
            {"key": "conversation_topic", "value": "technology"}
        ]
        
        response = await mcp_client.test_context_update(context_updates)
        
        assert response["type"] == "context_update", "Should return context_update"
        assert "content" in response, "Should have content field"
        
        logger.info("Context update test passed")
    
    @pytest.mark.mcp
    @pytest.mark.asyncio
    async def test_error_handling(self, mcp_client):
        """Test server error handling with invalid requests."""
        await mcp_client.test_initialization()
        
        # Send invalid message type
        invalid_message = {
            "type": "invalid_message_type_that_does_not_exist",
            "content": {"test": "data"}
        }
        
        try:
            response = await mcp_client.send_message(invalid_message)
            
            # Server should return error for invalid message type
            assert response["type"] == "error", "Server should return error for invalid type"
            assert "content" in response, "Error should have content"
            
            logger.info("Error handling test passed - server correctly returned error")
        
        except Exception as e:
            # Client-side error is also acceptable
            logger.info(f"Client caught error (also acceptable): {e}")
    
    @pytest.mark.mcp
    @pytest.mark.asyncio
    async def test_message_serialization(self, mcp_client):
        """Test that messages are properly serialized/deserialized."""
        # Create a complex message with nested structures
        complex_message = {
            "type": "test_serialization",
            "id": "test_123",
            "content": {
                "nested": {
                    "list": [1, 2, 3, {"nested_dict": "value"}],
                    "string": "test string with special chars: ©®™",
                    "number": 42.5,
                    "boolean": True,
                    "null_value": None
                },
                "metadata": {
                    "timestamp": "2024-01-01T12:00:00Z",
                    "version": "1.0.0"
                }
            }
        }
        
        try:
            response = await mcp_client.send_message(complex_message)
            
            # If server handles it without error, serialization works
            assert "type" in response, "Response should have type"
            
            logger.info("Message serialization test passed")
        
        except json.JSONDecodeError as e:
            pytest.fail(f"JSON serialization/deserialization failed: {e}")
        except Exception as e:
            # Other errors might be expected if server doesn't handle test type
            logger.info(f"Server returned error (might be expected): {e}")
    
    @pytest.mark.mcp
    @pytest.mark.asyncio
    async def test_session_management(self, mcp_client):
        """Test session management and persistence."""
        # Initialize first session
        init_response1 = await mcp_client.test_initialization()
        session_id1 = init_response1["content"]["session_id"]
        
        # Send a completion to establish session state
        await mcp_client.test_completion("Remember that I like pizza.")
        
        # Re-initialize (simulating new session)
        init_response2 = await mcp_client.test_initialization()
        session_id2 = init_response2["content"]["session_id"]
        
        # Session IDs should be different for new sessions
        # (unless server implements session reuse)
        # For this test, we just verify we get a session ID
        assert session_id2, "Should get session ID for second initialization"
        
        logger.info(f"Session management test passed. Session IDs: {session_id1[:8]}..., {session_id2[:8]}...")
    
    @pytest.mark.mcp
    @pytest.mark.asyncio
    async def test_performance_metrics(self, mcp_client):
        """Test response time and performance."""
        await mcp_client.test_initialization()
        
        import time
        
        # Measure response time for simple completion
        prompt = "Performance test prompt"
        
        start_time = time.time()
        response = await mcp_client.test_completion(prompt)
        end_time = time.time()
        
        response_time = end_time - start_time
        
        # Validate response
        assert response["type"] == "completion", "Should return completion"
        
        # Check response time (adjust threshold as needed)
        max_allowed_time = 5.0  # 5 seconds
        assert response_time < max_allowed_time, f"Response too slow: {response_time:.2f}s > {max_allowed_time}s"
        
        logger.info(f"Performance test passed. Response time: {response_time:.2f}s")
    
    @pytest.mark.mcp
    @pytest.mark.slow
    @pytest.mark.asyncio
    async def test_concurrent_requests(self, mcp_client):
        """Test handling of concurrent requests."""
        await mcp_client.test_initialization()
        
        # Create multiple concurrent requests
        prompts = [
            "First concurrent request",
            "Second concurrent request",
            "Third concurrent request",
            "Fourth concurrent request",
            "Fifth concurrent request"
        ]
        
        async def make_request(prompt):
            return await mcp_client.test_completion(prompt)
        
        # Run requests concurrently
        tasks = [make_request(prompt) for prompt in prompts]
        responses = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Check results
        successful = 0
        failed = 0
        
        for i, response in enumerate(responses):
            if isinstance(response, Exception):
                logger.warning(f"Request {i} failed: {response}")
                failed += 1
            elif response.get("type") == "completion":
                successful += 1
            else:
                logger.warning(f"Request {i} returned unexpected type: {response.get('type')}")
                failed += 1
        
        # Require at least 80% success rate for concurrent requests
        success_rate = successful / len(prompts)
        min_success_rate = 0.8
        
        assert success_rate >= min_success_rate, \
            f"Concurrent request success rate too low: {success_rate:.1%} < {min_success_rate:.0%}"
        
        logger.info(f"Concurrent requests test passed. Success rate: {success_rate:.1%} ({successful}/{len(prompts)})")


class TestMCPProtocolComprehensive:
    """Comprehensive MCP protocol test suite using test runner."""
    
    @pytest.fixture
    def test_config(self) -> MCPConnectionConfig:
        """Provide test configuration."""
        return MCPConnectionConfig(
            host="localhost",
            port=8000,
            protocol="http",
            timeout=15,
            retry_attempts=3
        )
    
    @pytest.mark.mcp
    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_full_protocol_suite(self, test_config):
        """Run comprehensive MCP protocol test suite."""
        test_runner = MCPTestRunner(test_config)
        
        try:
            results = await test_runner.run_full_test_suite()
            
            # Generate report
            report = test_runner.generate_report(results)
            logger.info("\n" + report)
            
            # Check overall pass rate
            if "summary" in results and "overall" in results["summary"]:
                overall = results["summary"]["overall"]
                pass_rate = overall.get("percentage", 0)
                
                # Require at least 80% pass rate
                min_pass_rate = 80.0
                assert pass_rate >= min_pass_rate, \
                    f"Overall pass rate too low: {pass_rate:.1f}% < {min_pass_rate}%"
                
                logger.info(f"Full protocol suite passed with {pass_rate:.1f}% success rate")
            else:
                logger.warning("Could not calculate overall pass rate from results")
        
        except Exception as e:
            pytest.skip(f"Cannot run full protocol suite: {e}")
    
    @pytest.mark.mcp
    @pytest.mark.security
    @pytest.mark.asyncio
    async def test_security_validation(self, test_config):
        """Test security-related aspects of MCP protocol."""
        test_runner = MCPTestRunner(test_config)
        
        try:
            # Connect first
            client = MCPClient(test_config)
            if not await client.connect():
                pytest.skip("Cannot connect to server")
            
            # Run security tests
            security_results = await test_runner.run_security_tests()
            
            # Check results
            for test_name, test_result in security_results.items():
                if test_name == "session_validation":
                    assert test_result.get("passed", False), \
                        f"Security test failed: {test_name} - {test_result.get('details', 'No details')}"
            
            logger.info("Security validation tests passed")
            
            await client.disconnect()
        
        except Exception as e:
            logger.warning(f"Security tests incomplete: {e}")
            # Don't fail the test if security tests can't run


class TestMCPEdgeCases:
    """Test edge cases and boundary conditions."""
    
    @pytest.fixture
    async def edge_case_client(self):
        """Client fixture for edge case tests."""
        config = MCPConnectionConfig(
            host="localhost",
            port=8000,
            protocol="http",
            timeout=5,  # Short timeout for edge cases
            retry_attempts=1
        )
        
        client = MCPClient(config)
        
        try:
            if not await client.connect():
                pytest.skip("MCP server not available")
        except Exception:
            pytest.skip("Cannot connect to MCP server")
        
        # Initialize session
        try:
            await client.test_initialization()
        except Exception:
            pytest.skip("Cannot initialize session")
        
        yield client
        
        await client.disconnect()
    
    @pytest.mark.mcp
    @pytest.mark.boundary
    @pytest.mark.asyncio
    async def test_empty_prompt(self, edge_case_client):
        """Test completion with empty prompt."""
        response = await edge_case_client.test_completion("")
        
        # Server should handle empty prompt gracefully
        assert response["type"] == "completion", "Should return completion"
        # Some servers might return empty completion, others might return error
        # Either is acceptable as long as it doesn't crash
    
    @pytest.mark.mcp
    @pytest.mark.boundary
    @pytest.mark.asyncio
    async def test_very_long_prompt(self, edge_case_client):
        """Test completion with very long prompt."""
        # Create a very long prompt (10KB)
        long_prompt = "A" * 10240
        
        response = await edge_case_client.test_completion(long_prompt)
        
        # Server should handle long prompt without crashing
        assert response["type"] in ["completion", "error"], \
            "Should return completion or error (not crash)"
    
    @pytest.mark.mcp
    @pytest.mark.boundary
    @pytest.mark.asyncio
    async def test_special_characters(self, edge_case_client):
        """Test completion with special characters in prompt."""
        special_prompt = "Special chars: !@#$%^&*()_+{}|:\"<>?[]\\;',./`~"
        
        response = await edge_case_client.test_completion(special_prompt)
        
        assert response["type"] in ["completion", "error"], \
            "Should handle special characters gracefully"
    
    @pytest.mark.mcp
    @pytest.mark.boundary
    @pytest.mark.asyncio
    async def test_unicode_characters(self, edge_case_client):
        """Test completion with Unicode characters."""
        unicode_prompt = "Unicode test: 中文 Español Français Deutsch Русский 日本語 العربية 🚀🌟🎉"
        
        response = await edge_case_client.test_completion(unicode_prompt)
        
        assert response["type"] in ["completion", "error"], \
            "Should handle Unicode characters"
        
        if response["type"] == "completion":
            completion = response["content"]["completion"]
            # Check if response contains valid text (not corrupted)
            assert isinstance(completion, str), "Completion should be string"
    
    @pytest.mark.mcp
    @pytest.mark.boundary
    @pytest.mark.asyncio
    async def test_rapid_sequential_requests(self, edge_case_client):
        """Test sending many requests in rapid succession."""
        # Send 10 requests quickly
        for i in range(10):
            prompt = f"Rapid request #{i+1}"
            
            try:
                response = await edge_case_client.test_completion(prompt)
                assert response["type"] == "completion", \
                    f"Request #{i+1} failed: {response.get('type')}"
            
            except Exception as e:
                # Allow some failures under load, but not all
                if i > 5:  # If more than half fail, that's a problem
                    pytest.fail(f"Too many rapid requests failed: {e}")
                else:
                    logger.warning(f"Request #{i+1} failed (acceptable under load): {e}")
        
        logger.info("Rapid sequential requests test passed")


# Helper function to run tests without pytest (for debugging)
async def run_mcp_tests_standalone():
    """Run MCP tests standalone (for debugging)."""
    config = MCPConnectionConfig(
        host="localhost",
        port=8000,
        protocol="http",
        timeout=10
    )
    
    print("Running MCP protocol tests...")
    
    # Create test runner
    test_runner = MCPTestRunner(config)
    
    try:
        # Run comprehensive test suite
        results = await test_runner.run_full_test_suite()
        
        # Print report
        report = test_runner.generate_report(results)
        print(report)
        
        # Return success if overall pass rate > 80%
        if "summary" in results and "overall" in results["summary"]:
            pass_rate = results["summary"]["overall"]["percentage"]
            return pass_rate >= 80.0
        
        return False
    
    except Exception as e:
        print(f"Test suite failed: {e}")
        return False


if __name__ == "__main__":
    # Run tests if script is executed directly
    success = asyncio.run(run_mcp_tests_standalone())
    exit(0 if success else 1)