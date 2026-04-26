"""
Conftest file for pytest.

This file contains fixtures that are used by multiple test files. It is used to
automatically mock:
- The bedrock client
- The profile data
"""

import pytest
from unittest.mock import MagicMock, patch


@pytest.fixture(autouse=True)
def mock_bedrock_client():
    """Automatically mock BedrockClient in all tests."""
    with patch("app.llm.nodes.agent_node.BedrockClient") as mock_cls:
        mock_instance = MagicMock()
        mock_instance.get_model.return_value = MagicMock()
        mock_cls.return_value = mock_instance
        yield mock_cls


@pytest.fixture(autouse=True)
def mock_profile_data():
    """Return mock profile data for testing."""
    return {
        "name": "test_agent",
        "description": "A test agent",
        "model": {
            "model_id": "test-model",
            "region": "us-mock-1",
            "temperature": 0.0,
            "max_tokens": 1000,
        },
        "is_async": False,
        "prompts": {
            "system": "You are a test agent.",
            "human": "Process this: {input}",
        },
        "tools": [
            {
                "name": "test_tool",
                "module": "app.tools.test_tool",
                "class": "TestTool",
            }
        ],
    }
