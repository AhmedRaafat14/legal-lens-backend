"""
Test suite for the chat Pydantic models.

This module provides a set of unit tests for the chat Pydantic models,
including:
- Test that ChatRequest correctly parses valid input data.
- Test that ChatRequest defaults to the weather_assistant_graph.
- Test that ChatRequest raises a ValidationError when message is missing.
- Test that ChatResponse correctly initializes with reply and metadata.
"""

import pytest
from pydantic import ValidationError
from app.py_models.chat import ChatRequest, ChatResponse


class TestChat:
    def test_chat_request_parses_valid_input(self):
        """
        Test that ChatRequest correctly parses valid input data.
        """
        data = {
            "message": "My name is Ahmad!",
            "graph_name": "my_graph",
            "context": {"user_id": "123"},
            "chat_history": [{"role": "user", "content": "Hi"}],
        }
        req = ChatRequest(**data)
        assert req.message == "My name is Ahmad!"
        assert req.graph_name == "my_graph"
        assert req.context == {"user_id": "123"}
        assert req.chat_history == [{"role": "user", "content": "Hi"}]

    def test_chat_request_defaults_graph_name(self):
        """
        Test that ChatRequest defaults to the weather_assistant_graph.
        """
        req = ChatRequest(message="Weather?")
        assert req.graph_name == "weather_assistant_graph"

    def test_chat_request_missing_message_raises(self):
        """
        Test that ChatRequest raises a ValidationError when message is missing.
        """
        with pytest.raises(ValidationError) as exc:
            ChatRequest()
        assert "message" in str(exc.value)

    def test_chat_response_basic(self):
        """
        Test that ChatResponse correctly initializes with reply and metadata.
        """
        res = ChatResponse(reply="It works!", metadata={"foo": "bar"})
        assert res.reply == "It works!"
        assert res.metadata == {"foo": "bar"}
