"""
Unit tests for the AgentNode class.

This module contains tests for the AgentNode class, which is a concrete implementation
of the BaseNode class that represents an agent node in a LangGraph workflow.
"""

import pytest
from unittest.mock import patch, MagicMock
from app.llm.nodes.agent_node import AgentNode
from app.llm.graph.state import ConversationState, Message


# Enable pytest-asyncio for async tests
pytest_plugins = ["pytest_asyncio"]


class TestAgentNode:
    """Test suite for the AgentNode class."""

    @patch.object(AgentNode, "_initialize")
    def test_get_langgraph_node_returns_callable(self, mock_init):
        """Test that get_langgraph_node returns a callable function."""
        node = AgentNode("test_agent")
        fn = node.get_langgraph_node()
        assert callable(fn)

    @patch.object(AgentNode, "_initialize")
    def test_process_happy_path(self, mock_init):
        """Test that process returns the expected output."""
        mock_runner = MagicMock()
        mock_runner.run.return_value = ("Response", {"tool_a": {"result": 123}})
        node = AgentNode("test_agent")
        node.agent_runner = mock_runner

        state = ConversationState(
            user_input="Hi",
            messages=[Message(content="Hello", sender="user", role="user")],
            context={"tools": {}},
        )

        result = node.process(state)
        assert result["final_output"] == "Response"
        assert result["messages"][-1].content == "Response"
        assert "tool_a" in result["context"]["tools"]

    @patch.object(AgentNode, "_initialize")
    def test_process_error_handling(self, mock_init):
        """Test that process handles errors correctly."""
        node = AgentNode("test_agent")
        node.agent_runner = MagicMock()
        node.agent_runner.run.side_effect = Exception("fail")

        state = ConversationState(
            user_input="Hi",
            messages=[Message(content="Hello", sender="user", role="user")],
            context={},
        )

        result = node.process(state)
        assert result["messages"][-1]["sender"] == "error"
        assert "fail" in result["messages"][-1]["content"]

    @pytest.mark.asyncio
    @patch.object(AgentNode, "_initialize")
    async def test_aprocess_happy_path(self, mock_init):
        """Test that aprocess returns the expected output."""
        mock_runner = MagicMock()

        async def fake_arun(*args, **kwargs):
            return "Async Response", {"tool_b": {"result": 456}}

        mock_runner.arun = fake_arun
        node = AgentNode("test_agent")
        node.agent_runner = mock_runner
        node.is_async = True

        state = ConversationState(
            user_input="Hey",
            messages=[Message(content="Yo", sender="user", role="user")],
            context={},
        )

        result = await node.aprocess(state)
        assert result["final_output"] == "Async Response"
        assert "tool_b" in result["context"]["tools"]

    @pytest.mark.asyncio
    @patch.object(AgentNode, "_initialize")
    async def test_aprocess_error_handling(self, mock_init):
        """Test that aprocess handles errors correctly."""
        node = AgentNode("test_agent")
        node.is_async = True

        async def fail_arun(*args, **kwargs):
            raise ValueError("async failure")

        node.agent_runner = MagicMock()
        node.agent_runner.arun = fail_arun

        state = ConversationState(
            user_input="Hello",
            messages=[Message(content="Hi", sender="user", role="user")],
            context={},
        )

        result = await node.aprocess(state)
        assert result["messages"][-1]["sender"] == "error"
        assert "async failure" in result["messages"][-1]["content"]

    @patch.object(AgentNode, "_initialize")
    def test_process_merges_context_correctly(self, mock_init):
        mock_runner = MagicMock()
        mock_runner.run.return_value = ("Done", {"tool1": {"val": 1}})
        node = AgentNode("test_agent")
        node.agent_runner = mock_runner

        state = ConversationState(
            user_input="Hello",
            messages=[],
            context={"tools": {"existing_tool": {"val": 0}}},
        )

        result = node.process(state)
        assert result["context"]["tools"]["existing_tool"]["val"] == 0
        assert result["context"]["tools"]["tool1"]["val"] == 1
