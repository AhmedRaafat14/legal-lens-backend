"""
Unit tests for the AgentFactory class.

This module contains tests for the AgentFactory class, which is responsible
for creating and configuring LangChain agents.
"""

import pytest
from unittest.mock import patch, MagicMock
from app.llm.nodes.agent_node import AgentFactory


class TestAgentFactory:
    """Test suite for the AgentFactory class."""

    @patch("app.llm.nodes.agent_node.AgentExecutor")
    @patch("app.llm.nodes.agent_node.create_tool_calling_agent")
    @patch("app.llm.nodes.agent_node.ChatPromptTemplate.from_messages")
    @patch("app.llm.nodes.agent_node.BedrockClient")
    def test_build_returns_executor(
        self,
        mock_bedrock_client_cls,
        mock_prompt_from_messages,
        mock_create_agent,
        mock_agent_executor_cls,
    ):
        """Test that AgentFactory.build returns a configured AgentExecutor instance."""

        mock_llm = MagicMock()
        mock_agent = MagicMock()
        mock_executor = MagicMock()
        mock_prompt_template = MagicMock()

        mock_bedrock_client = MagicMock()
        mock_bedrock_client.get_model.return_value = mock_llm
        mock_bedrock_client_cls.return_value = mock_bedrock_client

        mock_prompt_from_messages.return_value = mock_prompt_template
        mock_create_agent.return_value = mock_agent
        mock_agent_executor_cls.return_value = mock_executor

        model_config = {
            "model_id": "test-model",
            "region": "us-east-1",
            "temperature": 0.0,
        }
        tools = [MagicMock()]
        prompts = {
            "system": "You are a helpful assistant.",
            "human": "What is the weather today?",
        }

        factory = AgentFactory(model_config, tools, prompts)

        result = factory.build()

        assert result == mock_executor
        assert factory.llm == mock_llm
        assert factory.agent_executor == mock_executor

    @patch("app.llm.nodes.agent_node.AgentExecutor")
    @patch("app.llm.nodes.agent_node.create_tool_calling_agent")
    @patch("app.llm.nodes.agent_node.ChatPromptTemplate.from_messages")
    @patch("app.llm.nodes.agent_node.BedrockClient")
    def test_build_with_missing_prompts_defaults_to_empty(
        self,
        mock_bedrock_client_cls,
        mock_prompt_from_messages,
        mock_create_agent,
        mock_agent_executor_cls,
    ):
        """Test that missing prompts fall back to empty strings."""
        mock_bedrock_client = MagicMock()
        mock_bedrock_client.get_model.return_value = MagicMock()
        mock_bedrock_client_cls.return_value = mock_bedrock_client

        mock_prompt_from_messages.return_value = MagicMock()
        mock_create_agent.return_value = MagicMock()
        mock_agent_executor_cls.return_value = MagicMock()

        model_config = {"model_id": "x", "region": "y"}
        tools = []
        prompts = {}

        factory = AgentFactory(model_config, tools, prompts)
        executor = factory.build()

        # Ensure executor is created even with missing prompts
        assert executor is not None
        mock_prompt_from_messages.assert_called_once()

    @patch("app.llm.nodes.agent_node.AgentExecutor")
    @patch("app.llm.nodes.agent_node.create_tool_calling_agent")
    @patch("app.llm.nodes.agent_node.ChatPromptTemplate.from_messages")
    @patch("app.llm.nodes.agent_node.BedrockClient")
    def test_build_raises_when_bedrock_fails(
        self,
        mock_bedrock_client_cls,
        mock_prompt_from_messages,
        mock_create_agent,
        mock_agent_executor_cls,
    ):
        """Test that BedrockClient failure propagates an exception."""
        mock_bedrock_client_cls.side_effect = Exception("bedrock init failed")

        model_config = {"model_id": "x", "region": "y"}
        tools = []
        prompts = {"system": "s", "human": "h"}

        factory = AgentFactory(model_config, tools, prompts)

        with pytest.raises(Exception, match="bedrock init failed"):
            factory.build()
