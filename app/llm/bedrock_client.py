"""
Encapsulates AWS Bedrock interaction using boto3 and LangChain.

This module provides a client for interacting with AWS Bedrock's AI models,
offering both direct API access and LangChain integration. It handles authentication,
request formatting, and response parsing for AI models.

Responsibilities:
- Initialize boto3 Session using AWS_PROFILE from environment variables
- Authenticate and configure the selected Bedrock model
- Provide direct invoke() method for raw API access to Bedrock
- Offer LangChain integration with get_model() method
- Handle error cases like rate limits, auth errors, and malformed responses
- Extract text from AI model response formats

The module uses the application config for AWS profile, region, and model ID settings,
and provides robust error handling for various failure scenarios.
"""

import functools
import json
from typing import Any, ClassVar, Dict, List, Optional, Self

import boto3
from botocore.exceptions import BotoCoreError, ClientError
from langchain_aws import ChatBedrock

from app.core.config import config
from app.core.logger import get_logger

logger = get_logger(__name__)


class BedrockClient:
    """
    Client for interacting with AWS Bedrock models.

    This class encapsulates the interaction with AWS Bedrock using boto3 and
    optionally provides LangChain integration.
    """

    _client_cache: ClassVar[Dict[str, "BedrockClient"]] = {}

    @staticmethod
    @functools.lru_cache(maxsize=None)
    def _get_boto3_session(profile: Optional[str], region: str) -> boto3.Session:
        """
        Returns a boto3 session using the specified profile and region.

        If a profile is specified, it will be used to create a boto3 session.
        Otherwise, the default credentials chain will be used.

        This method is cached using lru_cache to avoid creating multiple identical
        boto3 sessions, which optimizes resource usage when making multiple calls to AWS Bedrock.

        Args:
            profile (Optional[str]): The AWS profile to use.
            region (str): The region to use.

        Returns:
            boto3.Session: The boto3 session.
        """
        if profile:
            return boto3.Session(profile_name=profile, region_name=region)
        else:
            logger.warning("AWS_PROFILE not set, using default credentials chain.")
            return boto3.Session(region_name=region)

    def __new__(cls, *args, **kwargs) -> Self:
        """
        Create a new instance of the BedrockClient, or return a cached instance if one already exists.

        The cache key is based on the model_id, region, and aws_profile. This ensures that the same instance
        is returned if the same configuration is used multiple times.
        """
        # create a unique cache model_id:region:aws_profile
        model_id = kwargs.get("model_id") or config.BEDROCK_MODEL_ID
        region = kwargs.get("region") or config.BEDROCK_REGION
        aws_profile = config.AWS_PROFILE
        cache_key = f"{model_id}:{region}:{aws_profile}"

        if cache_key in cls._client_cache:
            return cls._client_cache[cache_key]

        instance = super().__new__(cls)
        instance._client_cache[cache_key] = instance
        return instance

    def __init__(
        self,
        model_id: Optional[str] = None,
        region: Optional[str] = None,
        model_version: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
        message_type: Optional[str] = None,
        model_kwargs: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize the BedrockClient with the specified model configuration.

        Args:
            model_id: The Bedrock model ID to use. If not provided, uses the one from config.
            region: The AWS region to use. If not provided, uses the one from config.
            model_version: The model version to use. If not provided, uses the one from config.
            temperature: The temperature to use for generation. If not provided, uses the one from config.
            max_tokens: The maximum number of tokens to generate. If not provided, uses the one from config.
            top_p: The top_p value to use for generation. If not provided, uses the one from config.
            model_kwargs: Additional model parameters to pass to the model. These will override any defaults.
        """
        # Set model parameters from arguments or config defaults
        self.model_id = model_id or config.BEDROCK_MODEL_ID
        self.region = region or config.BEDROCK_REGION
        self.model_version = model_version or config.BEDROCK_MODEL_VERSION
        self.temperature = (
            temperature if temperature is not None else config.BEDROCK_TEMPERATURE
        )
        self.max_tokens = max_tokens or config.BEDROCK_MAX_TOKENS
        self.top_p = top_p if top_p is not None else config.BEDROCK_TOP_P
        self.message_type = message_type or config.BEDROCK_MESSAGE_TYPE

        # Additional model parameters
        self.model_kwargs = model_kwargs or {}

        self.client = None
        self.langchain_model = None

        # Initialize the client
        self._initialize()

    def _initialize(self) -> None:
        """
        Initialize the boto3 client for Bedrock.

        This method creates a boto3 session using the AWS_PROFILE from config
        and initializes the Bedrock client.

        Raises:
            BotoCoreError: If there is an error initializing the boto3 client.
            ClientError: If there is an error with the AWS credentials or configuration.
        """
        try:
            logger.info(
                f"Initializing Bedrock client with model: {self.model_id} in region: {self.region}"
            )

            # Create a boto3 session with the specified profile or reterive cached session
            session = self._get_boto3_session(config.AWS_PROFILE, self.region)

            # Create the Bedrock Runtime client
            self.client = session.client(service_name="bedrock-runtime")

            logger.info("Bedrock client initialized successfully")

        except (BotoCoreError, ClientError) as e:
            logger.error(f"Error initializing Bedrock client: {str(e)}")
            raise

    def invoke(
        self, prompt: str, messages: Optional[List[Dict[str, Any]]] = None, **kwargs
    ) -> Dict[str, Any]:
        """
        Invoke the AI model with the specified prompt or messages.

        Args:
            prompt: The prompt to send to the model (used only if messages is None).
            messages: A list of message objects with role and content keys.
            **kwargs: Additional parameters to override the default model configuration.

        Returns:
            The model's response as a dictionary.

        Raises:
            BotoCoreError: If there is an error with the boto3 client.
            ClientError: If there is an error with the AWS credentials or configuration.
            ValueError: If the model returns a malformed response.
        """
        try:
            logger.info(f"Invoking model: {self.model_id}")

            # Use provided messages or create a default message from the prompt
            if messages is None:
                messages = self._format_messages(prompt)

            # Start with the default request body
            request_body = {
                "anthropic_version": self.model_version,
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "top_p": self.top_p,
                "messages": messages,
            }

            # Update with any additional model kwargs from initialization
            if self.model_kwargs:
                request_body.update(self.model_kwargs)

            # Override with any kwargs provided to this specific invoke call
            if kwargs:
                request_body.update(kwargs)

            # Invoke the model
            response = self.client.invoke_model(
                modelId=self.model_id, body=json.dumps(request_body)
            )

            # Parse the response
            response_body = json.loads(response.get("body").read())

            logger.info("Bedrock model invoked successfully")
            return response_body

        except (BotoCoreError, ClientError) as e:
            logger.error(f"Error invoking Bedrock model: {str(e)}")
            raise
        except (json.JSONDecodeError, KeyError, AttributeError) as e:
            logger.error(f"Error parsing Bedrock response: {str(e)}")
            raise ValueError(f"Malformed response from Bedrock: {str(e)}")

    def get_model(self) -> ChatBedrock:
        """
        Get a LangChain ChatBedrock instance for the configured model.

        Returns:
            A LangChain ChatBedrock instance.
        """
        if self.langchain_model is None:
            logger.info(
                f"Creating LangChain ChatBedrock for model: {self.model_id} & AWS Profile {config.AWS_PROFILE}"
            )

            # Build model kwargs from instance attributes
            model_kwargs = {
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "top_p": self.top_p,
                "anthropic_version": self.model_version,
            }

            # Update with any additional model kwargs
            if self.model_kwargs:
                model_kwargs.update(self.model_kwargs)

            self.langchain_model = ChatBedrock(
                model_id=self.model_id,
                model_kwargs=model_kwargs,
                region_name=self.region,
                credentials_profile_name=config.AWS_PROFILE,
            )

        return self.langchain_model

    def _format_messages(self, prompt: str) -> List[Dict[str, Any]]:
        """
        Format a prompt into the appropriate message structure based on the model type.

        Args:
            prompt: The raw text prompt to format.

        Returns:
            A list of message objects formatted according to the model's requirements.
        """
        # Currently all supported models use the same format: [{"role": "user", "content": prompt}]
        # This method is structured to allow for different formats in the future

        # Log if we encounter an unknown message type
        if self.message_type not in ["anthropic", "openai", "titan"]:
            logger.warning(
                f"Unknown message type: {self.message_type}, using default format"
            )

        # For now, return the standard format for all models
        # In the future, this can be extended to support different formats
        return [{"role": "user", "content": prompt}]

    def extract_text_from_response(self, response: Dict[str, Any]) -> str:
        """
        Extract the generated text from a model response based on the model type.

        Args:
            response: The response from the model.

        Returns:
            The generated text as a string.

        Raises:
            ValueError: If the response format is not recognized.
        """
        try:
            # Use the appropriate extractor based on model type
            extractor = {
                "anthropic": self._extract_anthropic_text,
                "openai": self._extract_openai_text,
                "titan": self._extract_titan_text,
            }.get(self.message_type, self._extract_generic_text)
            return extractor(response)
        except (KeyError, IndexError, AttributeError) as e:
            logger.error(f"Error extracting text from model response: {str(e)}")
            raise ValueError(f"Could not extract text from model response: {str(e)}")

    def _extract_anthropic_text(self, response: Dict[str, Any]) -> str:
        """
        Extract text from an Anthropic Claude model response.

        Args:
            response: The response from the Claude model.

        Returns:
            The extracted text as a string.
        """
        # Check for standard Claude response format
        if "content" in response and isinstance(response["content"], list):
            # Try to find a text type item
            for content_item in response["content"]:
                if content_item.get("type") == "text":
                    return content_item.get("text", "")

            # If we didn't find a text type, try the first item
            if response["content"]:
                return response["content"][0].get("text", "")

        # Fallback for older Claude response format
        if "completion" in response:
            return response["completion"]

        # If we couldn't extract text using known formats, return the string representation
        return str(response)

    def _extract_openai_text(self, response: Dict[str, Any]) -> str:
        """
        Extract text from an OpenAI model response.

        Args:
            response: The response from the OpenAI model.

        Returns:
            The extracted text as a string.
        """
        if "choices" in response and response["choices"]:
            choice = response["choices"][0]
            if "message" in choice and "content" in choice["message"]:
                return choice["message"]["content"]

        # If we couldn't extract text using known formats, return the string representation
        return str(response)

    def _extract_titan_text(self, response: Dict[str, Any]) -> str:
        """
        Extract text from an Amazon Titan model response.

        Args:
            response: The response from the Titan model.

        Returns:
            The extracted text as a string.
        """
        if "results" in response and response["results"]:
            return response["results"][0].get("outputText", "")

        # If we couldn't extract text using known formats, return the string representation
        return str(response)

    def _extract_generic_text(self, response: Dict[str, Any]) -> str:
        """
        Generic text extraction for unknown model types.

        Args:
            response: The response from the model.

        Returns:
            The extracted text as a string.
        """
        # Try some common response formats
        if isinstance(response, dict):
            # Check for text or content fields
            for key in ["text", "content", "message", "output", "generated_text"]:
                if key in response:
                    content = response[key]
                    if isinstance(content, str):
                        return content

        # If all else fails, convert the response to a string
        logger.warning(f"Unexpected response format: {response}")
        return str(response)
