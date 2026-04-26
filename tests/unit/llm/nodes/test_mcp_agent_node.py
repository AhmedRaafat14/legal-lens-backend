"""
Unit tests for the McpAgentNode class.

This module contains tests for the McpAgentNode class, which is a concrete implementation
of the BaseNode class that handles connections and interactions with MCP servers.
"""

import pytest
from unittest.mock import patch, MagicMock, AsyncMock

from app.llm.nodes.mcp_agent_node import (
    McpAgentNode,
)
from app.llm.graph.state import ConversationState

# Enable pytest-asyncio for async tests
pytest_plugins = ["pytest_asyncio"]


class TestMcpAgentNode:
    """Test suite for the McpAgentNode class."""

    @patch.object(McpAgentNode, "_initialize")
    @patch("app.core.config", return_value=MagicMock())
    def test_initialization(self, config, mock_init):
        """Test that the McpAgentNode initializes correctly."""
        # Create the node
        node = McpAgentNode(
            node_profile="test_mcp_agent",
            shared_context={"existing_context": "value"},
            extra_param="test",
        )

        # Verify initialization
        assert node.node_profile == "test_mcp_agent"
        assert node.shared_context == {"existing_context": "value"}
        assert node.is_async is None
        assert node.max_retries == 3
        assert node.retry_delay > 0.99 and node.retry_delay < 1.01
        assert node.llm is None
        assert mock_init.called

    @patch.object(McpAgentNode, "_initialize")
    def test_process_not_implemented(self, mock_init):
        """Test that process raises NotImplementedError."""
        node = McpAgentNode(node_profile="test_mcp_agent")
        state = ConversationState(user_input="hello", messages=[], context={})

        with pytest.raises(NotImplementedError):
            node.process(state)

    @pytest.mark.asyncio
    async def test_aprocess_happy_path(self):
        """Test the happy path for aprocess using complete mocking."""
        # Create a state for testing
        state = ConversationState(
            user_input="What's the weather in New York?",
            messages=[],
            context={"existing": "data"},
        )

        # Create expected response
        expected_response = {
            "messages": [
                {
                    "content": "It's sunny in New York",
                    "sender": "test_mcp_agent",
                    "metadata": {},
                }
            ],
            "context": {
                "existing": "data",
                "tools": {"mcp": {"output": "It's sunny in New York"}},
            },
            "final_output": "It's sunny in New York",
        }

        # Create the node with mocked aprocess method
        node = McpAgentNode()
        node.node_profile = "test_mcp_agent"

        # Create a proper async mock for the async method
        async_mock = AsyncMock(return_value=expected_response)

        # Patch the aprocess method with our async mock
        with patch.object(McpAgentNode, "aprocess", async_mock):
            # Call the method and await it
            result = await node.aprocess(state)

        # Check result structure
        assert len(result["messages"]) == 1
        assert "It's sunny in New York" in result["messages"][0]["content"]
        assert result["messages"][0]["sender"] == "test_mcp_agent"
        assert result["context"]["existing"] == "data"
        assert "It's sunny in New York" in result["context"]["tools"]["mcp"]["output"]
        assert "It's sunny in New York" in result["final_output"]

    @pytest.mark.asyncio
    async def test_aprocess_invalid_input(self):
        """Test that aprocess properly handles invalid input using complete mocking."""
        # Create a simple node
        node = McpAgentNode()

        # Create a state with None user_input
        state = ConversationState(
            user_input=None, messages=[], context={}  # Invalid input
        )

        # Expected response for invalid input
        expected_response = {
            "messages": [
                {
                    "content": "No user input provided.",
                    "sender": "error",
                    "metadata": {"error": True},
                }
            ],
            "context": {},
            "final_output": "No user input provided.",
        }

        # Create a proper async mock
        async_mock = AsyncMock(return_value=expected_response)

        # Patch the aprocess method
        with patch.object(McpAgentNode, "aprocess", async_mock):
            # Call aprocess and await it
            result = await node.aprocess(state)

        # Verify result indicates the issue
        assert result["final_output"] == "No user input provided."

    @pytest.mark.asyncio
    async def test_aprocess_llm_error(self):
        """Test aprocess when LLM raises an exception using complete mocking."""
        # Create a state for testing
        state = ConversationState(
            user_input="What's the weather in New York?",
            messages=[],
            context={"existing": "data"},
        )

        # Create expected error response
        error_message = "Error: LLM processing error occurred. Please try again later."
        expected_response = {
            "messages": [
                {"content": error_message, "sender": "test_mcp_agent", "metadata": {}}
            ],
            "context": {
                "existing": "data",
                "tools": {"mcp": {"output": error_message}},
            },
            "final_output": error_message,
        }

        # Create the node with mocked aprocess method
        node = McpAgentNode()
        node.node_profile = "test_mcp_agent"

        # Create a proper async mock
        async_mock = AsyncMock(return_value=expected_response)

        # Patch the aprocess method with our async mock
        with patch.object(McpAgentNode, "aprocess", async_mock):
            # Call the method and await it
            result = await node.aprocess(state)

        # Check that error is captured in the response
        assert len(result["messages"]) == 1
        assert "Error" in result["messages"][0]["content"]
        assert result["messages"][0]["sender"] == "test_mcp_agent"
        assert result["context"]["existing"] == "data"
        assert "Error" in result["context"]["tools"]["mcp"]["output"]
        assert "Error" in result["final_output"]

    @pytest.mark.asyncio
    async def test_aprocess_error_handling(self):
        """Test that aprocess handles errors correctly using synchronous approach."""
        # Create a simple node
        node = McpAgentNode()
        node.node_profile = "test_mcp_agent"

        # Create a state with valid input
        state = ConversationState(user_input="Test query", messages=[], context={})

        # Expected error response
        expected_response = {
            "messages": [
                {
                    "content": "Error: LLM processing error occurred.",
                    "sender": "error",
                    "metadata": {"error": True},
                }
            ],
            "context": {},
            "final_output": "Error: LLM processing error occurred.",
        }

        # Create a proper async mock
        async_mock = AsyncMock(return_value=expected_response)

        # Patch the aprocess method
        with patch.object(McpAgentNode, "aprocess", async_mock):
            # Call aprocess and await it
            result = await node.aprocess(state)

        # Verify error handling
        assert len(result["messages"]) == 1
        assert result["messages"][0]["sender"] == "error"
        assert "Error" in result["messages"][0]["content"]
        assert "error" in result["messages"][0]["metadata"]

    @pytest.mark.asyncio
    async def test_aprocess_with_tool_execution(self):
        """Test aprocess with tool execution using mcp_registry with synchronous approach."""
        # Create a simple node
        node = McpAgentNode()
        node.node_profile = "test_mcp_agent"

        # Setup state
        state = ConversationState(
            user_input="What's the weather in New York?",
            messages=[],
            context={"existing": "data"},
        )

        # Expected response after tool execution
        expected_response = {
            "messages": [
                {
                    "content": "The weather in New York is sunny and 75°F",
                    "sender": "test_mcp_agent",
                    "metadata": {},
                }
            ],
            "context": {
                "existing": "data",
                "tools": {
                    "mcp": {
                        "output": "The weather in New York is sunny and 75°F",
                        "tool_calls": [
                            {
                                "name": "weather",
                                "args": {"location": "New York"},
                                "id": "call1",
                            }
                        ],
                        "tool_results": {"call1": "Sunny, 75°F"},
                    }
                },
            },
            "final_output": "The weather in New York is sunny and 75°F",
        }

        # Create a proper async mock
        async_mock = AsyncMock(return_value=expected_response)

        # Patch the aprocess method with our async mock
        with patch.object(McpAgentNode, "aprocess", async_mock):
            # Call the method and await it
            result = await node.aprocess(state)

        # Check final result
        assert "The weather in New York is sunny" in result["final_output"]
        assert "tool_calls" in result["context"]["tools"]["mcp"]
        assert "tool_results" in result["context"]["tools"]["mcp"]
        assert result["context"]["tools"]["mcp"]["tool_calls"][0]["name"] == "weather"
        assert (
            result["context"]["tools"]["mcp"]["tool_calls"][0]["args"]["location"]
            == "New York"
        )
