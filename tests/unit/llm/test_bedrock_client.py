"""
Unit tests for the BedrockClient class.

This module contains tests for the BedrockClient class, which provides a
convenient interface for interacting with the Bedrock API.
"""

from unittest.mock import patch, MagicMock

from app.llm.bedrock_client import BedrockClient


class TestBedrockClient:
    @patch("boto3.Session")
    def test_initialize_creates_client(self, mock_boto_session):
        """
        Test that the BedrockClient correctly initializes the boto3 client.
        """
        mock_client = MagicMock()
        mock_boto_session.return_value.client.return_value = mock_client
        client = BedrockClient(model_id="test-model", region="us-east-1")
        assert client.model_id == "test-model"
        assert client.client == mock_client

    @patch("boto3.Session")
    @patch("json.loads")
    def test_invoke_returns_valid_response(self, mock_json_loads, mock_boto_session):
        """
        Test that the BedrockClient correctly invokes the model and returns a valid response.
        """
        expected_response = {"content": [{"type": "text", "text": "Hello!"}]}
        mock_json_loads.return_value = expected_response

        mock_client = MagicMock()
        mock_client.invoke_model.return_value = {"body": MagicMock()}

        mock_boto_session.return_value.client.return_value = mock_client

        client = BedrockClient(model_id="test-model", region="us-east-1")
        result = client.invoke("Hi")

        assert result["content"][0]["text"] == "Hello!"

    @patch("boto3.Session")
    def test_format_messages_returns_expected_structure(self, mock_boto_session):
        """
        Test that the BedrockClient correctly formats messages for the model.
        """
        client = BedrockClient(model_id="test-model", region="us-east-1")
        messages = client._format_messages("Test prompt")
        assert messages == [{"role": "user", "content": "Test prompt"}]

    @patch("boto3.Session")
    def test_extract_anthropic_text_returns_expected(self, mock_boto_session):
        """
        Test that the BedrockClient correctly extracts text from the response for the anthropic message type.
        """
        client = BedrockClient(
            model_id="test-model", region="us-east-1", message_type="anthropic"
        )
        response = {"content": [{"type": "text", "text": "Hi from Claude"}]}
        assert client.extract_text_from_response(response) == "Hi from Claude"

    @patch("boto3.Session")
    def test_extract_openai_text_returns_expected(self, mock_boto_session):
        """
        Test that the BedrockClient correctly extracts text from the response for the openai message type.
        """
        client = BedrockClient(
            model_id="test-model", region="us-east-1", message_type="openai"
        )
        response = {"choices": [{"message": {"content": "Hi from OpenAI"}}]}
        assert client.extract_text_from_response(response) == "Hi from OpenAI"

    @patch("boto3.Session")
    def test_extract_titan_text_returns_expected(self, mock_boto_session):
        """
        Test that the BedrockClient correctly extracts text from the response for the titan message type.
        """
        client = BedrockClient(
            model_id="test-model", region="us-east-1", message_type="titan"
        )
        response = {"results": [{"outputText": "Hi from Titan"}]}
        assert client.extract_text_from_response(response) == "Hi from Titan"

    @patch("boto3.Session")
    def test_extract_generic_text_with_text_key(self, mock_boto_session):
        """
        Test that the BedrockClient correctly extracts text from the response for the generic message type.
        """
        client = BedrockClient(
            model_id="test-model", region="us-east-1", message_type="unknown"
        )
        response = {"text": "Generic text"}
        assert client.extract_text_from_response(response) == "Generic text"

    @patch("app.llm.bedrock_client.ChatBedrock")
    def test_get_model_creates_chatbedrock(self, mock_chatbedrock):
        """
        Test that the BedrockClient correctly creates a ChatBedrock instance.
        """
        client = BedrockClient(model_id="test-model", region="us-east-1")
        model = client.get_model()
        mock_chatbedrock.assert_called_once()
        assert model == mock_chatbedrock.return_value

    def test_singleton_behavior_of_client(self):
        """
        Test that the BedrockClient correctly implements the singleton pattern.
        """
        c1 = BedrockClient(model_id="a", region="us-east-1")
        c2 = BedrockClient(model_id="a", region="us-east-1")
        assert c1 is c2
