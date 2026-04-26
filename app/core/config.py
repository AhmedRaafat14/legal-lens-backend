"""
Loads and validates environment variables using Pydantic Settings.

This module defines the configuration system for the Legal Lens application,
providing a centralized way to manage environment variables and application settings.

Responsibilities:
- Define all global application settings using Pydantic BaseSettings
- Load .env file and expose structured config values
- Validate configuration values with type checking and custom validators
- Provide environment-specific settings (dev, staging, prod)

Key configuration areas include:
- API settings (host, port, app name)
- Environment selection (dev, staging, prod)
- AWS integration (profile, Bedrock model)
- Logging configuration
- Tool definitions path

The module creates a singleton config instance that can be imported and used
throughout the application, ensuring consistent access to configuration values.
"""

from enum import Enum
from typing import Optional

from pydantic import ConfigDict, field_validator
from pydantic_settings import BaseSettings


class Environment(str, Enum):
    """
    Application environment, used for AWS profile and logging.

    The environment variable `ENVIRONMENT` is used to determine the
    application environment. Supported values are:

    - `dev`: Development environment, used for local development.
    - `staging`: Staging environment, used for testing and validation.
    - `prod`: Production environment, used for live deployments.

    The environment is used to determine the AWS profile to use, as
    well as the log level. In the `dev` environment, the log level is set
    to `DEBUG`, while in `staging` and `prod` it is set to `INFO`.
    """

    DEV = "dev"
    STAGING = "staging"
    PROD = "prod"


class AppConfig(BaseSettings):
    """
    Configuration for the application, loaded from environment variables.

    Attributes:
    - APP_NAME (str): Name of the application.
    - API_HOST (str): Host address for the API.
    - API_PORT (int): Port number for the API (must be between 1 and 65535).
    - LOG_LEVEL (str): Logging level for the application.
    - ENVIRONMENT (Environment): The current application environment (dev, staging, prod).
    - AWS_PROFILE (Optional[str]): AWS profile to use, if applicable.
    - BEDROCK_MODEL_ID (str): Identifier for the Bedrock model used.
    - TOOL_DEFINITIONS_PATH (str): Path to the tool definitions.
    - ENABLE_TRACE_LOGS (bool): Flag to enable or disable trace logging.
    - DISABLE_LOGGING (bool): Flag to disable logging.
    - GOOGLE_MAPS_API_KEY (Optional[str]): API key for Google Maps.

    Validators:
    - validate_port: Ensures API_PORT is within the valid range.
    - parse_bool: Parses ENABLE_TRACE_LOGS from environment as a boolean.

    Config:
    - Loads configurations from a .env file with UTF-8 encoding.
    - Case-sensitive environment variable names.
    """

    # Application settings
    APP_NAME: str = "legal-lens"
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    LOG_LEVEL: str = "INFO"

    # Environment settings
    ENVIRONMENT: Environment = Environment.DEV

    # AWS settings
    AWS_PROFILE: Optional[str] = None
    BEDROCK_MODEL_ID: str = "anthropic.claude-3-sonnet-20240229-v1:0"
    BEDROCK_MODEL_VERSION: str = "bedrock-2023-05-31"
    BEDROCK_TEMPERATURE: float = 0.0
    BEDROCK_MAX_TOKENS: int = 4096
    BEDROCK_TOP_P: float = 0.9
    BEDROCK_REGION: str = "eu-west-2"

    # Default message structure
    BEDROCK_MESSAGE_TYPE: str = "anthropic"  # Options: anthropic, openai, etc.

    ENABLE_TRACE_LOGS: bool = False
    DISABLE_LOGGING: bool = False

    # MCP Server settings
    MCP_MAX_RETRIES: int = 3
    MCP_RETRY_DELAY: float = 1.0
    MCP_CONNECTION_TIMEOUT: float = 10.0

    @field_validator("API_PORT")
    def validate_port(cls, v):
        """
        Validate the API port is within the valid range.

        Args:
        - v (int): The port number to validate.

        Raises:
        - ValueError: If the port number is not within the valid range.

        Returns:
        - int: The validated port number.
        """
        if not 1 <= v <= 65535:
            raise ValueError(f"Port must be between 1 and 65535, got {v}")
        return v

    @field_validator("ENABLE_TRACE_LOGS", mode="before")
    def parse_bool(cls, v):
        """
        Parse environment variable ENABLE_TRACE_LOGS as a boolean value.

        Args:
        - v (str | bool): The value of the environment variable.

        Returns:
        - bool: The parsed boolean value.

        Notes:
        - If the value is already a boolean, return it as is.
        - If the value is a string, return True if it is one of "true", "1", "t", "yes", or "y", otherwise return False.
        - If the value is neither a string nor a boolean, return False.
        """
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            return v.lower() in ("true", "1", "t", "yes", "y")
        return False

    @field_validator("DISABLE_LOGGING", mode="before")
    def parse_disable_logging(cls, v):
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            return v.lower() in ("true", "1", "t", "yes", "y")
        return False

    """
    Configuration for the `AppConfig` class.
    
    Notes:
    - The environment file is loaded from the current working directory.
    - The environment file is assumed to be encoded in UTF-8.
    - The environment variables are case sensitive by default.
    """
    model_config = ConfigDict(
        env_file=".env", env_file_encoding="utf-8", case_sensitive=True
    )


def load_config(overrides: Optional[dict] = None) -> AppConfig:
    """
    Load the configuration from environment variables and optional overrides.

    This function provides a flexible way to load configuration with different
    sources of overrides, making it suitable for CLI applications, testing,
    and programmatic configuration.

    Args:
        overrides (Optional[dict]): Optional dictionary of overrides for the configuration.

    Returns:
        AppConfig: The loaded configuration.
    """
    return AppConfig(**(overrides or {}))


# Create a singleton instance to be imported across the app
config = load_config()
