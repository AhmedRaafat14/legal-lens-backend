"""
Test suite for the QueryProcessor service layer.

This module provides a set of unit tests for the QueryProcessor service layer,
including:
- Test that QueryProcessor.process returns ChatResponse with expected reply and metadata.
- Test that QueryProcessor.process handles errors gracefully.
"""

import pytest
from unittest.mock import patch, MagicMock
from app.services.query_processor import QueryProcessor
from app.py_models.chat import ChatRequest
from app.llm.graph.state import ConversationState

pytest_plugins = ["pytest_asyncio"]


class TestQueryProcessor:
    """
    Test suite for the QueryProcessor service layer.
    """

    @pytest.mark.asyncio
    @patch("app.services.query_processor.GraphLoader")
    async def test_process_returns_successful_response(self, mock_graph_loader_cls):
        """
        Test that QueryProcessor.process returns ChatResponse with expected reply and metadata.
        """
        graph_mock_loader = MagicMock()

        # Set up the run method to return our expected response
        # This is the key part - we're directly mocking what GraphLoader.run returns
        graph_mock_loader.run.return_value = ConversationState(
            final_output="It's sunny"
        )

        # Set up other required attributes for metadata generation
        graph_mock_loader.node_registry = {"weather_agent": MagicMock()}
        graph_mock_loader.graph_config_path = "multi_agent_graph.yaml"
        graph_mock_loader.graph_name = "weather_assistant_graph"
        graph_mock_loader.is_async = False

        # Configure the mock class to return our mock instance
        mock_graph_loader_cls.return_value = graph_mock_loader

        # Create processor and request
        processor = QueryProcessor(default_graph="weather_assistant_graph")
        request = ChatRequest(
            message="How's the weather?", graph_name="weather_assistant_graph"
        )

        # Process the request
        response = await processor.process(request)

        # Assertions
        assert response.reply == "It's sunny"
        assert response.metadata["graph_name"] == "weather_assistant_graph"
        assert "weather_agent" in response.metadata["nodes"]
        assert response.metadata["graph_config"] == "multi_agent_graph.yaml"
        assert isinstance(response.metadata["processing_time"], float)

    @pytest.mark.asyncio
    @patch("app.services.query_processor.GraphLoader")
    async def test_process_handles_errors_gracefully(self, mock_graph_loader_cls):
        """
        Test that QueryProcessor.process returns fallback ChatResponse when an exception occurs.
        """
        graph_mock_loader = MagicMock()
        graph_mock_loader.run.side_effect = RuntimeError("Mock error")
        graph_mock_loader.node_registry = {}
        graph_mock_loader.graph_config_path = "multi_agent_graph.yaml"
        mock_graph_loader_cls.return_value = graph_mock_loader

        processor = QueryProcessor(default_graph="weather_assistant_graph")
        request = ChatRequest(message="Hello?")
        response = await processor.process(request)

        assert "I'm sorry" in response.reply
        assert "error" in response.metadata
        assert isinstance(response.metadata["processing_time"], float)
