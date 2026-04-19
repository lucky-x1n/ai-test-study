#!/usr/bin/env python3
"""
Simple MCP (Model Context Protocol) server example.
This demonstrates a basic MCP server implementation for testing purposes.
"""
import asyncio
import json
import logging
from typing import Dict, Any, List, Optional
from datetime import datetime
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
import uvicorn

logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="MCP Example Server",
    description="Simple MCP server for testing and demonstration",
    version="1.0.0"
)

# In-memory storage for sessions
sessions: Dict[str, Dict[str, Any]] = {}


class MCPServer:
    """Simple MCP server implementation."""
    
    @staticmethod
    def generate_session_id() -> str:
        """Generate unique session ID."""
        return str(uuid.uuid4())
    
    @staticmethod
    def validate_message(message: Dict[str, Any]) -> bool:
        """Validate MCP message structure."""
        required_fields = ["type", "id"]
        for field in required_fields:
            if field not in message:
                return False
        
        valid_types = ["initialize", "completion", "tool_call", "context_update", "heartbeat"]
        if message["type"] not in valid_types:
            return False
        
        return True
    
    @staticmethod
    def handle_initialization(session_id: str, message: Dict[str, Any]) -> Dict[str, Any]:
        """Handle initialization message."""
        sessions[session_id] = {
            "created_at": datetime.now().isoformat(),
            "last_activity": datetime.now().isoformat(),
            "context": [],
            "metadata": message.get("metadata") or {}
        }
        
        return {
            "type": "initialize",
            "id": message["id"],
            "content": {
                "session_id": session_id,
                "status": "initialized",
                "capabilities": ["completion", "context_management"]
            },
            "timestamp": datetime.now().isoformat()
        }
    
    @staticmethod
    def handle_completion(session_id: str, message: Dict[str, Any]) -> Dict[str, Any]:
        """Handle completion request."""
        if session_id not in sessions:
            return {
                "type": "error",
                "id": message["id"],
                "content": {
                    "code": "SESSION_NOT_FOUND",
                    "message": "Session not found or expired"
                },
                "timestamp": datetime.now().isoformat()
            }
        
        # Update session activity
        sessions[session_id]["last_activity"] = datetime.now().isoformat()
        
        # Extract prompt and context
        content = message.get("content", {})
        prompt = content.get("prompt", "")
        context = content.get("context", [])
        
        # Simple echo response (in real implementation, would call LLM)
        response = f"I received your message: '{prompt}'. "
        if context:
            response += f"I see you provided {len(context)} context items. "
        
        # Add timestamp
        response += f"This response was generated at {datetime.now().strftime('%H:%M:%S')}."
        
        # Update context
        sessions[session_id]["context"].append({
            "role": "user",
            "content": prompt,
            "timestamp": datetime.now().isoformat()
        })
        
        sessions[session_id]["context"].append({
            "role": "assistant",
            "content": response,
            "timestamp": datetime.now().isoformat()
        })
        
        # Limit context size
        max_context_size = 20
        sessions[session_id]["context"] = sessions[session_id]["context"][-max_context_size:]
        
        return {
            "type": "completion",
            "id": message["id"],
            "content": {
                "completion": response,
                "context_length": len(sessions[session_id]["context"])
            },
            "timestamp": datetime.now().isoformat()
        }
    
    @staticmethod
    def handle_tool_call(session_id: str, message: Dict[str, Any]) -> Dict[str, Any]:
        """Handle tool call request."""
        if session_id not in sessions:
            return {
                "type": "error",
                "id": message["id"],
                "content": {
                    "code": "SESSION_NOT_FOUND",
                    "message": "Session not found or expired"
                },
                "timestamp": datetime.now().isoformat()
            }
        
        content = message.get("content", {})
        tool_name = content.get("tool")
        parameters = content.get("parameters", {})
        
        # Simple tool implementations
        if tool_name == "calculator":
            operation = parameters.get("operation", "add")
            a = float(parameters.get("a", 0))
            b = float(parameters.get("b", 0))
            
            if operation == "add":
                result = a + b
            elif operation == "subtract":
                result = a - b
            elif operation == "multiply":
                result = a * b
            elif operation == "divide":
                result = a / b if b != 0 else float('inf')
            else:
                return {
                    "type": "error",
                    "id": message["id"],
                    "content": {
                        "code": "INVALID_OPERATION",
                        "message": f"Invalid operation: {operation}"
                    },
                    "timestamp": datetime.now().isoformat()
                }
            
            return {
                "type": "tool_call",
                "id": message["id"],
                "content": {
                    "tool": tool_name,
                    "result": result,
                    "parameters": parameters
                },
                "timestamp": datetime.now().isoformat()
            }
        
        elif tool_name == "echo":
            text = parameters.get("text", "")
            return {
                "type": "tool_call",
                "id": message["id"],
                "content": {
                    "tool": tool_name,
                    "result": f"Echo: {text}",
                    "parameters": parameters
                },
                "timestamp": datetime.now().isoformat()
            }
        
        else:
            return {
                "type": "error",
                "id": message["id"],
                "content": {
                    "code": "TOOL_NOT_FOUND",
                    "message": f"Tool not available: {tool_name}"
                },
                "timestamp": datetime.now().isoformat()
            }
    
    @staticmethod
    def handle_context_update(session_id: str, message: Dict[str, Any]) -> Dict[str, Any]:
        """Handle context update request."""
        if session_id not in sessions:
            return {
                "type": "error",
                "id": message["id"],
                "content": {
                    "code": "SESSION_NOT_FOUND",
                    "message": "Session not found or expired"
                },
                "timestamp": datetime.now().isoformat()
            }
        
        content = message.get("content", {})
        updates = content.get("updates", [])
        
        for update in updates:
            key = update.get("key")
            value = update.get("value")
            if key:
                sessions[session_id]["metadata"][key] = value
        
        return {
            "type": "context_update",
            "id": message["id"],
            "content": {
                "status": "updated",
                "updates_applied": len(updates)
            },
            "timestamp": datetime.now().isoformat()
        }
    
    @staticmethod
    def handle_heartbeat(session_id: str, message: Dict[str, Any]) -> Dict[str, Any]:
        """Handle heartbeat message."""
        if session_id not in sessions:
            return {
                "type": "error",
                "id": message["id"],
                "content": {
                    "code": "SESSION_NOT_FOUND",
                    "message": "Session not found or expired"
                },
                "timestamp": datetime.now().isoformat()
            }
        
        sessions[session_id]["last_activity"] = datetime.now().isoformat()
        
        return {
            "type": "heartbeat",
            "id": message["id"],
            "content": {
                "status": "alive",
                "session_age": (
                    datetime.now() - datetime.fromisoformat(
                        sessions[session_id]["created_at"]
                    )
                ).total_seconds()
            },
            "timestamp": datetime.now().isoformat()
        }


# FastAPI endpoints
@app.get("/")
async def root():
    """Root endpoint - server information."""
    return {
        "name": "MCP Example Server",
        "version": "1.0.0",
        "protocol": "MCP",
        "endpoints": {
            "/": "Server information",
            "/health": "Health check",
            "/message": "MCP message endpoint"
        }
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "sessions_active": len(sessions)
    }


@app.post("/message")
async def handle_message(message: Dict[str, Any]):
    """
    Handle MCP messages.
    
    Expected message format:
    {
        "type": "initialize|completion|tool_call|context_update|heartbeat",
        "id": "unique_message_id",
        "content": {...},
        "metadata": {...}  # optional
    }
    """
    # Validate message
    if not MCPServer.validate_message(message):
        raise HTTPException(
            status_code=400,
            detail="Invalid message format. Required fields: type, id"
        )
    
    message_type = message["type"]
    message_id = message["id"]
    
    # Extract session ID (for non-initialize messages)
    session_id = None
    if message_type != "initialize":
        session_id = message.get("content", {}).get("session_id")
        if not session_id:
            return JSONResponse(
                status_code=400,
                content={
                    "type": "error",
                    "id": message_id,
                    "content": {
                        "code": "SESSION_ID_REQUIRED",
                        "message": "Session ID required for non-initialize messages"
                    },
                    "timestamp": datetime.now().isoformat()
                }
            )
    
    # Handle different message types
    try:
        if message_type == "initialize":
            session_id = MCPServer.generate_session_id()
            response = MCPServer.handle_initialization(session_id, message)
            # Add session_id to response metadata for client reference
            response["metadata"] = {"session_id": session_id}
            
        elif message_type == "completion":
            response = MCPServer.handle_completion(session_id, message)
            
        elif message_type == "tool_call":
            response = MCPServer.handle_tool_call(session_id, message)
            
        elif message_type == "context_update":
            response = MCPServer.handle_context_update(session_id, message)
            
        elif message_type == "heartbeat":
            response = MCPServer.handle_heartbeat(session_id, message)
            
        else:
            response = {
                "type": "error",
                "id": message_id,
                "content": {
                    "code": "UNKNOWN_MESSAGE_TYPE",
                    "message": f"Unknown message type: {message_type}"
                },
                "timestamp": datetime.now().isoformat()
            }
        
        return response
    
    except Exception as e:
        logger.error(f"Error handling message: {e}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={
                "type": "error",
                "id": message_id,
                "content": {
                    "code": "INTERNAL_ERROR",
                    "message": str(e)
                },
                "timestamp": datetime.now().isoformat()
            }
        )


# Session cleanup task
async def cleanup_sessions():
    """Periodically clean up old sessions."""
    while True:
        await asyncio.sleep(60)  # Check every minute
        
        now = datetime.now()
        expired_sessions = []
        
        for session_id, session_data in sessions.items():
            last_activity = datetime.fromisoformat(session_data["last_activity"])
            session_age = (now - last_activity).total_seconds()
            
            # Remove sessions inactive for more than 1 hour
            if session_age > 3600:
                expired_sessions.append(session_id)
        
        for session_id in expired_sessions:
            del sessions[session_id]
            logger.info(f"Cleaned up expired session: {session_id}")


@app.on_event("startup")
async def startup_event():
    """Startup tasks."""
    # Start session cleanup task
    asyncio.create_task(cleanup_sessions())
    logger.info("MCP server started with session cleanup task")


@app.on_event("shutdown")
async def shutdown_event():
    """Shutdown tasks."""
    logger.info(f"Shutting down MCP server. Active sessions: {len(sessions)}")


def run_server(host: str = "127.0.0.1", port: int = 8000):
    """Run the MCP server."""
    logger.info(f"Starting MCP server on http://{host}:{port}")
    
    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_level="info",
        reload=False  # Set to True for development
    )
    
    server = uvicorn.Server(config)
    
    try:
        server.run()
    except KeyboardInterrupt:
        logger.info("Server stopped by user")


if __name__ == "__main__":
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Run server
    run_server()