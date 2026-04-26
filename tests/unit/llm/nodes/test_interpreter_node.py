"""
Unit tests for the InterpreterNode class.

This module contains tests for the InterpreterNode class, which is a concrete implementation
of the BaseNode class that converts natural language into structured inputs.
"""

from langchain_core.messages import AIMessage
import pytest
from unittest.mock import patch, MagicMock
from app.llm.nodes.interpreter_node import InterpreterNode
from app.llm.graph.state import ConversationState
from app.llm.bedrock_client import BedrockClient
from app.agents.base_profile_loader import BaseProfileLoader
from app.llm.graph.state import Message


class TestInterpreterNode:
    """Test suite for the InterpreterNode class."""

    @patch.object(InterpreterNode, "_initialize")
    def test_initialization(self, mock_init):
        """Test that the InterpreterNode initializes correctly."""
        # Create the node
        node = InterpreterNode(
            "test_interpreter", {"existing_context": "value"}, extra_param="test"
        )

        # Verify initialization
        assert node.node_name == "test_interpreter"
        assert node.shared_context == {"existing_context": "value"}
        assert "test_interpreter" in node.profile_path
        assert mock_init.called

    @patch.object(BaseProfileLoader, "__init__", return_value=None)
    @patch.object(BaseProfileLoader, "load")
    @patch.object(BaseProfileLoader, "get_prompt_config")
    @patch.object(BaseProfileLoader, "get_model_config")
    @patch.object(BaseProfileLoader, "get_is_async")
    @patch.object(BedrockClient, "__init__", return_value=None)
    @patch.object(BedrockClient, "get_model")
    def test_initialize(
        self,
        mock_get_model,
        mock_bedrock_init,
        mock_get_is_async,
        mock_get_model_config,
        mock_get_prompt_config,
        mock_load,
        mock_loader_init,
    ):
        """Test that _initialize loads the profile and sets up the LLM correctly."""
        # Setup mocks
        mock_get_prompt_config.return_value = {
            "system": "You are a helpful assistant",
            "human": "User: {input}",
        }
        mock_get_model_config.return_value = {
            "model_id": "anthropic.claude-v2",
            "temperature": 0.7,
        }
        mock_get_is_async.return_value = False
        mock_llm = MagicMock()
        mock_get_model.return_value = mock_llm

        # Create the node without mocking _initialize
        node = InterpreterNode("test_interpreter", {})

        # Verify the initialization happened correctly
        mock_loader_init.assert_called_once()
        mock_load.assert_called_once()
        mock_get_prompt_config.assert_called_once()
        mock_get_model_config.assert_called_once()
        mock_get_is_async.assert_called_once()
        mock_bedrock_init.assert_called_once_with(
            model_id="anthropic.claude-v2", temperature=0.7
        )
        mock_get_model.assert_called_once()

        assert node.prompt_template == {
            "system": "You are a helpful assistant",
            "human": "User: {input}",
        }
        assert node.model_config == {
            "model_id": "anthropic.claude-v2",
            "temperature": 0.7,
        }
        assert not node.is_async
        assert node.llm == mock_llm

    @patch.object(InterpreterNode, "_initialize")
    def test_build_messages(self, mock_init):
        """Test that _build_messages creates the correct message format."""
        # Setup
        node = InterpreterNode("test_interpreter", {})
        node.prompt_template = {
            "system": "You are a helpful assistant",
            "human": "User: {input}",
        }

        # Call the method
        messages = node._build_messages("Hello world")

        # Verify
        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[0]["content"] == "You are a helpful assistant"
        assert messages[1]["role"] == "user"
        assert messages[1]["content"] == "User: Hello world"

    @patch.object(InterpreterNode, "_initialize")
    def test_try_parse_json_with_valid_json(self, mock_init):
        """Test that _try_parse_json extracts JSON from a valid response."""
        node = InterpreterNode("test_interpreter", {})

        # Test with a string containing JSON
        test_response = 'Some text ```json\n{"key": "value", "number": 123}\n```'
        result = node._try_parse_json(test_response)

        assert result == {"key": "value", "number": 123}

    @patch.object(InterpreterNode, "_initialize")
    def test_try_parse_json_with_ai_message(self, mock_init):
        """Test that _try_parse_json extracts JSON from an AIMessage."""
        node = InterpreterNode("test_interpreter", {})

        # Create a mock AIMessage
        ai_message = AIMessage(content='{"key": "value"}')

        result = node._try_parse_json(ai_message)

        assert result == {"key": "value"}

    @patch.object(InterpreterNode, "_initialize")
    def test_try_parse_json_with_invalid_json(self, mock_init):
        """Test that _try_parse_json handles invalid JSON gracefully."""
        node = InterpreterNode("test_interpreter", {})

        # Test with invalid JSON
        test_response = "Some text ```json\nThis is not valid JSON\n```"
        result = node._try_parse_json(test_response)

        assert "raw" in result
        assert result["raw"] == test_response

    @patch.object(InterpreterNode, "_initialize")
    def test_try_parse_json_without_json_block(self, mock_init):
        """Test that _try_parse_json handles responses without JSON blocks."""
        node = InterpreterNode("test_interpreter", {})

        # Test with no JSON block
        test_response = "Just some regular text without any JSON."
        result = node._try_parse_json(test_response)

        assert "raw" in result
        assert result["raw"] == test_response

    @patch.object(InterpreterNode, "_initialize")
    def test_process_success_path(self, mock_init):
        """Test the synchronous processing happy path."""
        node = InterpreterNode("test_interpreter", {})

        # Setup mocks
        node._build_messages = MagicMock(
            return_value=[
                Message(
                    role="system", sender="test_interpreter", content="System prompt"
                ),
                Message(role="user", sender="user", content="User input"),
            ]
        )

        node.llm = MagicMock()
        node.llm.invoke.return_value = '```json\n{"extracted": "data"}\n```'

        # Create state
        state = ConversationState(user_input="Hello", messages=[], context={})

        # Call the method
        result = node.process(state)

        # Verify
        node.llm.invoke.assert_called_once()
        node._build_messages.assert_called_once_with("Hello")
        assert len(result["messages"]) == 1
        assert result["messages"][0].sender == "test_interpreter"
        assert "test_interpreter" in result["context"]["tools"]
        assert (
            result["context"]["tools"]["test_interpreter"]["output"]["extracted"]
            == "data"
        )
        assert result["context"]["tools"]["test_interpreter"]["input"] == "Hello"

    @patch.object(InterpreterNode, "_initialize")
    def test_process_error_handling(self, mock_init):
        """Test that process handles errors correctly."""
        node = InterpreterNode("test_interpreter", {})

        # Setup mocks to raise an exception
        node._build_messages = MagicMock(side_effect=Exception("Processing failed"))

        # Create state
        state = ConversationState(user_input="Hello", messages=[], context={})

        # Call the method
        result = node.process(state)

        # Verify error was captured
        assert len(result["messages"]) == 1
        assert result["messages"][0]["sender"] == "error"
        assert "Processing failed" in result["messages"][0]["content"]

    @pytest.mark.asyncio
    @patch.object(InterpreterNode, "_initialize")
    async def test_aprocess_success_path(self, mock_init):
        """Test the asynchronous processing happy path."""
        node = InterpreterNode("test_interpreter", {})
        node.is_async = True

        # Setup mocks
        node._build_messages = MagicMock(
            return_value=[
                Message(
                    role="system", sender="test_interpreter", content="System prompt"
                ),
                Message(role="user", sender="user", content="User input"),
            ]
        )

        node.llm = MagicMock()

        async def mock_ainvoke(*args, **kwargs):
            return '```json\n{"async_extracted": "data"}\n```'

        node.llm.ainvoke = mock_ainvoke

        # Create state
        state = ConversationState(user_input="Hello", messages=[], context={})

        # Call the method
        result = await node.aprocess(state)

        # Verify
        node._build_messages.assert_called_once_with("Hello")
        assert len(result["messages"]) == 1
        assert result["messages"][0].sender == "test_interpreter"
        assert "test_interpreter" in result["context"]["tools"]
        assert (
            result["context"]["tools"]["test_interpreter"]["async_extracted"] == "data"
        )

    @pytest.mark.asyncio
    @patch.object(InterpreterNode, "_initialize")
    async def test_aprocess_error_handling(self, mock_init):
        """Test that aprocess handles errors correctly."""
        node = InterpreterNode("test_interpreter", {})
        node.is_async = True

        # Setup mocks to raise an exception
        node._build_messages = MagicMock(
            side_effect=Exception("Async processing failed")
        )

        # Create state
        state = ConversationState(user_input="Hello", messages=[], context={})

        # Call the method
        result = await node.aprocess(state)

        # Verify error was captured
        assert len(result["messages"]) == 1
        assert result["messages"][0]["sender"] == "error"
        assert "Async processing failed" in result["messages"][0]["content"]
