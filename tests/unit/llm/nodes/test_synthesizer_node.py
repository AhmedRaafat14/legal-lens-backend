"""
Unit tests for the SynthesizerNode class.

This module contains tests for the SynthesizerNode class, which is a concrete implementation
of the BaseNode class that combines tool outputs to generate a final user response.
"""

import pytest
from unittest.mock import patch, MagicMock
from langchain_core.messages import AIMessage
from app.llm.nodes.synthesizer_node import SynthesizerNode
from app.llm.graph.state import ConversationState
from app.llm.bedrock_client import BedrockClient
from app.agents.base_profile_loader import BaseProfileLoader
from app.llm.graph.state import Message


class TestSynthesizerNode:
    """Test suite for the SynthesizerNode class."""

    @patch.object(SynthesizerNode, "_initialize")
    def test_initialization(self, mock_init):
        """Test that the SynthesizerNode initializes correctly."""
        # Create the node
        node = SynthesizerNode(
            "test_synthesizer", {"existing_context": "value"}, extra_param="test"
        )

        # Verify initialization
        assert node.node_name == "test_synthesizer"
        assert node.shared_context == {"existing_context": "value"}
        assert "test_synthesizer" in node.profile_path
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
            "human": "Context: {tools_output}\nUser question: {input}",
        }
        mock_get_model_config.return_value = {
            "model_id": "anthropic.claude-v2",
            "temperature": 0.7,
        }
        mock_get_is_async.return_value = False
        mock_llm = MagicMock()
        mock_get_model.return_value = mock_llm

        # Create the node without mocking _initialize
        node = SynthesizerNode("test_synthesizer", {})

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
            "human": "Context: {tools_output}\nUser question: {input}",
        }
        assert node.model_config == {
            "model_id": "anthropic.claude-v2",
            "temperature": 0.7,
        }
        assert not node.is_async
        assert node.llm == mock_llm

    @patch.object(SynthesizerNode, "_initialize")
    @patch("yaml.safe_dump")
    def test_build_messages(self, mock_yaml_dump, mock_init):
        """Test that _build_messages creates the correct message format with tool outputs."""
        # Setup
        node = SynthesizerNode("test_synthesizer", {})
        node.prompt_template = {
            "system": "You are a helpful synthesizer",
            "human": "Context: {tools_output}\nGenerate a response",
        }

        # Mock yaml.safe_dump
        mock_yaml_dump.return_value = "formatted_tools_output"

        # Create context with tool outputs
        context = {
            "tools": {"tool1": {"output": "result1"}, "tool2": {"output": "result2"}}
        }

        # Call the method
        messages = node._build_messages(context)

        # Verify
        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[0]["content"] == "You are a helpful synthesizer"
        assert messages[1]["role"] == "user"
        assert "formatted_tools_output" in messages[1]["content"]
        mock_yaml_dump.assert_called_once()

    @patch.object(SynthesizerNode, "_initialize")
    def test_process_success_path(self, mock_init):
        """Test the synchronous processing happy path."""
        node = SynthesizerNode("test_synthesizer", {})

        # Setup mocks
        node._build_messages = MagicMock(
            return_value=[
                Message(
                    role="system", sender="test_synthesizer", content="System prompt"
                ),
                Message(role="user", sender="user", content="User input"),
            ]
        )

        node.llm = MagicMock()
        node.llm.invoke.return_value = AIMessage(content="Synthesized response")

        # Create state
        state = ConversationState(user_input="Hello", messages=[], context={})

        # Call the method
        result = node.process(state)

        # Verify
        node.llm.invoke.assert_called_once()
        node._build_messages.assert_called_once_with(state.context)
        assert len(result["messages"]) == 1
        assert result["messages"][0].sender == "test_synthesizer"
        assert result["messages"][0].content == "Synthesized response"
        assert result["final_output"] == "Synthesized response"

    @patch.object(SynthesizerNode, "_initialize")
    def test_process_with_string_response(self, mock_init):
        """Test processing with a string response instead of AIMessage."""
        node = SynthesizerNode("test_synthesizer", {})

        # Setup mocks
        node._build_messages = MagicMock(
            return_value=[
                Message(
                    role="system", sender="test_synthesizer", content="System prompt"
                ),
                Message(role="user", sender="user", content="User input"),
            ]
        )

        node.llm = MagicMock()
        node.llm.invoke.return_value = "Plain string response"  # Not an AIMessage

        # Create state
        state = ConversationState(user_input="Hello", messages=[], context={})

        # Call the method
        result = node.process(state)

        # Verify conversion to string works
        assert result["messages"][0].content == "Plain string response"
        assert result["final_output"] == "Plain string response"

    @patch.object(SynthesizerNode, "_initialize")
    def test_process_error_handling(self, mock_init):
        """Test that process handles errors correctly."""
        node = SynthesizerNode("test_synthesizer", {})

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
    @patch.object(SynthesizerNode, "_initialize")
    async def test_aprocess_success_path(self, mock_init):
        """Test the asynchronous processing happy path."""
        node = SynthesizerNode("test_synthesizer", {})
        node.is_async = True

        # Setup mocks
        node._build_messages = MagicMock(
            return_value=[
                Message(
                    role="system", sender="test_synthesizer", content="System prompt"
                ),
                Message(role="user", sender="user", content="User input"),
            ]
        )

        node.llm = MagicMock()

        async def mock_ainvoke(*args, **kwargs):
            return AIMessage(content="Async synthesized response")

        node.llm.ainvoke = mock_ainvoke

        # Create state
        state = ConversationState(user_input="Hello", messages=[], context={})

        # Call the method
        result = await node.aprocess(state)

        # Verify
        node._build_messages.assert_called_once_with(state.context)
        assert len(result["messages"]) == 1
        assert result["messages"][0].sender == "test_synthesizer"
        assert result["messages"][0].content == "Async synthesized response"
        assert result["final_output"] == "Async synthesized response"

    @pytest.mark.asyncio
    @patch.object(SynthesizerNode, "_initialize")
    async def test_aprocess_error_handling(self, mock_init):
        """Test that aprocess handles errors correctly."""
        node = SynthesizerNode("test_synthesizer", {})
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
