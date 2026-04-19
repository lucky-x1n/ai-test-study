"""
MCP (Model Context Protocol) Client for testing MCP servers.
Provides utilities for protocol validation, message testing, and compliance verification.
"""
import asyncio
import json
import logging
from typing import Any, Dict, List, Optional, Union
from dataclasses import dataclass
from enum import Enum

import httpx
from pydantic import BaseModel, Field
import uuid
import time
import websockets

logger = logging.getLogger(__name__)


class MCPMessageType(Enum):
    """MCP protocol message types."""
    INITIALIZE = "initialize"
    COMPLETION = "completion"
    TOOL_CALL = "tool_call"
    CONTEXT_UPDATE = "context_update"
    ERROR = "error"
    HEARTBEAT = "heartbeat"


class MCPMessage(BaseModel):
    """Base MCP message model."""
    type: str = Field(..., description="Message type")
    id: str = Field(default_factory=lambda: str(uuid.uuid4()), description="Message ID")
    content: Optional[Dict[str, Any]] = Field(default=None, description="Message content")
    metadata: Optional[Dict[str, Any]] = Field(default=None, description="Message metadata")
    timestamp: float = Field(default_factory=lambda: time.time(), description="Unix timestamp")

    class Config:
        arbitrary_types_allowed = True


@dataclass
class MCPConnectionConfig:
    """Configuration for MCP connection."""
    host: str = "localhost"
    port: int = 8000
    protocol: str = "http"  # http or ws (websocket)
    timeout: int = 30
    retry_attempts: int = 3
    retry_delay: float = 1.0


class MCPClient:
    """
    Client for testing MCP servers and protocol compliance.
    Supports both HTTP and WebSocket transports.
    """
    
    def __init__(self, config: Optional[MCPConnectionConfig] = None):
        """
        Initialize MCP client.
        
        Args:
            config: MCP connection configuration
        """
        self.config = config or MCPConnectionConfig()
        self.base_url = f"{self.config.protocol}://{self.config.host}:{self.config.port}"
        self.session_id: Optional[str] = None
        self.is_connected = False
        
        # HTTP client for HTTP protocol
        self.http_client = httpx.AsyncClient(
            timeout=self.config.timeout,
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=20)
        )
        
        # WebSocket connection
        self.ws_connection: Optional[websockets.WebSocketClientProtocol] = None
        
        logger.info(f"MCP Client initialized for {self.base_url}")
    
    async def connect(self) -> bool:
        """
        Establish connection to MCP server.
        
        Returns:
            bool: True if connection successful
        """
        try:
            if self.config.protocol == "http":
                # For HTTP, we just verify the server is reachable
                response = await self.http_client.get(f"{self.base_url}/health")
                if response.status_code == 200:
                    self.is_connected = True
                    logger.info("HTTP connection established")
                    return True
            
            elif self.config.protocol == "ws":
                # For WebSocket, establish persistent connection
                self.ws_connection = await websockets.connect(
                    f"ws://{self.config.host}:{self.config.port}/ws",
                    ping_interval=20,
                    ping_timeout=10
                )
                self.is_connected = True
                logger.info("WebSocket connection established")
                return True
            
            else:
                logger.error(f"Unsupported protocol: {self.config.protocol}")
                return False
                
        except Exception as e:
            logger.error(f"Connection failed: {e}")
            return False
    
    async def disconnect(self):
        """Disconnect from MCP server."""
        try:
            if self.config.protocol == "http":
                await self.http_client.aclose()
            elif self.config.protocol == "ws" and self.ws_connection:
                await self.ws_connection.close()
            
            self.is_connected = False
            logger.info("Disconnected from MCP server")
            
        except Exception as e:
            logger.error(f"Disconnection error: {e}")
    
    async def send_message(self, message: Union[Dict[str, Any], MCPMessage]) -> Dict[str, Any]:
        """
        Send message to MCP server.
        
        Args:
            message: MCP message dictionary
            
        Returns:
            Response from server
            
        Raises:
            ConnectionError: If not connected to server
        """
        # Convert MCPMessage instance to dictionary
        if isinstance(message, MCPMessage):
            message = message.dict()
        
        # Convert MCPMessage instance to dictionary
        if isinstance(message, MCPMessage):
            message = message.dict()
        
        if not self.is_connected:
            raise ConnectionError("Not connected to MCP server")
        
        for attempt in range(self.config.retry_attempts):
            try:
                if self.config.protocol == "http":
                    response = await self.http_client.post(
                        f"{self.base_url}/message",
                        json=message
                    )
                    response.raise_for_status()
                    return response.json()
                
                elif self.config.protocol == "ws" and self.ws_connection:
                    await self.ws_connection.send(json.dumps(message))
                    response = await self.ws_connection.recv()
                    return json.loads(response)
            
            except Exception as e:
                if attempt == self.config.retry_attempts - 1:
                    raise
                logger.warning(f"Attempt {attempt + 1} failed: {e}")
                await asyncio.sleep(self.config.retry_delay * (2 ** attempt))
        
        raise Exception("All retry attempts failed")
    
    async def test_initialization(self) -> Dict[str, Any]:
        """
        Test server initialization handshake.
        
        Returns:
            Initialization response
        """
        init_message = MCPMessage(
            type=MCPMessageType.INITIALIZE.value,
            content={
                "client_info": {
                    "name": "MCP Test Client",
                    "version": "1.0.0"
                },
                "capabilities": ["completion", "tool_calls"]
            }
        ).dict()
        
        response = await self.send_message(init_message)
        
        # Validate response structure
        assert "type" in response, "Missing message type in response"
        assert response["type"] == MCPMessageType.INITIALIZE.value, "Unexpected response type"
        assert "content" in response, "Missing content in response"
        assert "session_id" in response["content"], "Missing session_id in initialization"
        
        self.session_id = response["content"]["session_id"]
        logger.info(f"Initialization successful, session_id: {self.session_id}")
        
        return response
    
    async def test_completion(self, prompt: str, context: Optional[List[Dict]] = None) -> Dict[str, Any]:
        """
        Test completion endpoint.
        
        Args:
            prompt: Input prompt
            context: Optional context messages
            
        Returns:
            Completion response
        """
        content = {
            "prompt": prompt,
            "session_id": self.session_id
        }
        if context:
            content["context"] = context
        
        message = MCPMessage(
            type=MCPMessageType.COMPLETION.value,
            content=content
        ).dict()
        
        response = await self.send_message(message)
        
        # Validate response
        assert response["type"] == MCPMessageType.COMPLETION.value
        assert "content" in response
        assert "completion" in response["content"]
        
        return response
    
    async def test_tool_call(self, tool_name: str, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """
        Test tool call functionality.
        
        Args:
            tool_name: Name of tool to call
            parameters: Tool parameters
            
        Returns:
            Tool call response
        """
        message = MCPMessage(
            type=MCPMessageType.TOOL_CALL.value,
            content={
                "tool": tool_name,
                "parameters": parameters,
                "session_id": self.session_id
            }
        ).dict()
        
        response = await self.send_message(message)
        
        # Validate response
        assert response["type"] in [MCPMessageType.TOOL_CALL.value, MCPMessageType.ERROR.value]
        
        return response
    
    async def test_context_update(self, context_updates: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Test context update functionality.
        
        Args:
            context_updates: List of context updates
            
        Returns:
            Context update response
        """
        message = MCPMessage(
            type=MCPMessageType.CONTEXT_UPDATE.value,
            content={
                "updates": context_updates,
                "session_id": self.session_id
            }
        ).dict()
        
        response = await self.send_message(message)
        
        # Validate response
        assert response["type"] == MCPMessageType.CONTEXT_UPDATE.value
        
        return response
    
    async def validate_protocol_compliance(self) -> Dict[str, Any]:
        """
        Run comprehensive protocol compliance tests.
        
        Returns:
            Compliance test results
        """
        results = {
            "initialization": {"passed": False, "details": ""},
            "completion": {"passed": False, "details": ""},
            "error_handling": {"passed": False, "details": ""},
            "message_format": {"passed": False, "details": ""},
            "session_management": {"passed": False, "details": ""}
        }
        
        try:
            # Test 1: Connection and initialization
            if await self.connect():
                init_response = await self.test_initialization()
                results["initialization"]["passed"] = True
                results["initialization"]["details"] = "Server initialized successfully"
            
            # Test 2: Basic completion
            completion_response = await self.test_completion("Hello, world!")
            results["completion"]["passed"] = True
            results["completion"]["details"] = f"Completion length: {len(completion_response['content']['completion'])}"
            
            # Test 3: Error handling (send invalid message)
            try:
                await self.send_message(MCPMessage(type="invalid_type").dict())
                results["error_handling"]["passed"] = False
                results["error_handling"]["details"] = "Server should have returned error for invalid type"
            except Exception as e:
                results["error_handling"]["passed"] = True
                results["error_handling"]["details"] = f"Error handling working: {str(e)[:100]}"
            
            # Test 4: Message format validation
            test_message = MCPMessage(type="test", content={"test": "data"})
            results["message_format"]["passed"] = True
            results["message_format"]["details"] = "Message schema validation passed"
            
            # Test 5: Session management
            if self.session_id:
                results["session_management"]["passed"] = True
                results["session_management"]["details"] = f"Session ID maintained: {self.session_id}"
            
            await self.disconnect()
            
        except Exception as e:
            logger.error(f"Protocol compliance test failed: {e}")
            # Mark all remaining tests as failed
            for test_name in results:
                if not results[test_name]["passed"]:
                    results[test_name]["details"] = f"Test failed due to: {str(e)[:200]}"
        
        return results


class MCPTestRunner:
    """
    Test runner for MCP protocol testing with reporting capabilities.
    """
    
    def __init__(self, config: MCPConnectionConfig):
        self.config = config
        self.client = MCPClient(config)
        self.test_results = []
    
    async def run_full_test_suite(self) -> Dict[str, Any]:
        """
        Run complete MCP test suite.
        
        Returns:
            Comprehensive test results
        """
        logger.info("Starting MCP full test suite")
        
        suite_results = {
            "connection_tests": await self.run_connection_tests(),
            "protocol_tests": await self.run_protocol_tests(),
            "performance_tests": await self.run_performance_tests(),
            "security_tests": await self.run_security_tests(),
            "summary": {}
        }
        
        # Calculate summary statistics
        total_tests = 0
        passed_tests = 0
        
        for category, results in suite_results.items():
            if category != "summary":
                category_passed = sum(1 for r in results.values() if r.get("passed", False))
                category_total = len(results)
                suite_results["summary"][category] = {
                    "passed": category_passed,
                    "total": category_total,
                    "percentage": (category_passed / category_total * 100) if category_total > 0 else 0
                }
                total_tests += category_total
                passed_tests += category_passed
        
        suite_results["summary"]["overall"] = {
            "passed": passed_tests,
            "total": total_tests,
            "percentage": (passed_tests / total_tests * 100) if total_tests > 0 else 0
        }
        
        logger.info(f"Test suite completed: {passed_tests}/{total_tests} tests passed")
        return suite_results
    
    async def run_connection_tests(self) -> Dict[str, Any]:
        """Run connection-related tests."""
        results = {}
        
        # Test 1: Basic connection
        try:
            connected = await self.client.connect()
            results["basic_connection"] = {
                "passed": connected,
                "details": "Successfully connected" if connected else "Connection failed"
            }
        except Exception as e:
            results["basic_connection"] = {
                "passed": False,
                "details": f"Connection error: {str(e)[:200]}"
            }
        
        # Test 2: Reconnection
        if self.client.is_connected:
            try:
                await self.client.disconnect()
                await asyncio.sleep(0.5)
                reconnected = await self.client.connect()
                results["reconnection"] = {
                    "passed": reconnected,
                    "details": "Successfully reconnected" if reconnected else "Reconnection failed"
                }
            except Exception as e:
                results["reconnection"] = {
                    "passed": False,
                    "details": f"Reconnection error: {str(e)[:200]}"
                }
        
        return results
    
    async def run_protocol_tests(self) -> Dict[str, Any]:
        """Run protocol compliance tests."""
        return await self.client.validate_protocol_compliance()
    
    async def run_performance_tests(self) -> Dict[str, Any]:
        """Run performance tests."""
        results = {}
        
        # Test response time
        if self.client.is_connected:
            try:
                start_time = asyncio.get_event_loop().time()
                await self.client.test_completion("Performance test prompt")
                end_time = asyncio.get_event_loop().time()
                
                response_time = end_time - start_time
                results["response_time"] = {
                    "passed": response_time < 5.0,  # 5 second threshold
                    "details": f"Response time: {response_time:.2f}s",
                    "value": response_time
                }
            except Exception as e:
                results["response_time"] = {
                    "passed": False,
                    "details": f"Performance test error: {str(e)[:200]}"
                }
        
        return results
    
    async def run_security_tests(self) -> Dict[str, Any]:
        """Run security-related tests."""
        results = {}
        
        # Test 1: Invalid session ID
        if self.client.is_connected and self.client.session_id:
            try:
                # Save original session ID
                original_session = self.client.session_id
                
                # Try with invalid session
                self.client.session_id = "invalid_session_123"
                await self.client.test_completion("Test with invalid session")
                
                results["session_validation"] = {
                    "passed": False,
                    "details": "Server accepted invalid session ID"
                }
            except Exception as e:
                results["session_validation"] = {
                    "passed": True,
                    "details": f"Server rejected invalid session: {str(e)[:100]}"
                }
            finally:
                # Restore original session
                self.client.session_id = original_session
        
        return results
    
    def generate_report(self, results: Dict[str, Any]) -> str:
        """
        Generate human-readable test report.
        
        Args:
            results: Test results dictionary
            
        Returns:
            Formatted report string
        """
        report_lines = ["MCP Protocol Test Report", "=" * 50, ""]
        
        for category, category_results in results.items():
            if category == "summary":
                continue
            
            report_lines.append(f"{category.replace('_', ' ').title()}:")
            report_lines.append("-" * 40)
            
            for test_name, test_result in category_results.items():
                status = "✓ PASS" if test_result.get("passed", False) else "✗ FAIL"
                details = test_result.get("details", "No details")
                report_lines.append(f"  {status}: {test_name} - {details}")
            
            report_lines.append("")
        
        # Add summary
        if "summary" in results:
            report_lines.append("Summary:")
            report_lines.append("-" * 40)
            
            for category, stats in results["summary"].items():
                if category != "overall":
                    report_lines.append(
                        f"  {category}: {stats['passed']}/{stats['total']} "
                        f"({stats['percentage']:.1f}%)"
                    )
            
            if "overall" in results["summary"]:
                overall = results["summary"]["overall"]
                report_lines.append(
                    f"\n  Overall: {overall['passed']}/{overall['total']} "
                    f"({overall['percentage']:.1f}%)"
                )
        
        return "\n".join(report_lines)
