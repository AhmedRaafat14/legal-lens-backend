import yaml
from typing import Dict, Any
from app.core.logger import get_logger
from app.core.config import config

logger = get_logger(__name__)


class BaseProfileLoader:
    """
    Loads an agent profile from a YAML file.

    This class is responsible for loading agent profiles from YAML files
    and providing access to the loaded data. It includes methods for
    loading the profile, retrieving the model configuration, and storing
    the model ID for reference.

    Attributes:
        profile_path: The path to the YAML file containing the agent profile.
        profile_data: The loaded profile data as a dictionary containing prompts and tools.
        model_id: The model ID stored from the loaded profile data.
    """

    def __init__(self, profile_path: str) -> None:
        """
        Initialize the BaseProfileLoader with the specified profile path.

        Args:
            profile_path: The path to the YAML file containing the profile.
        """
        self.profile_path = profile_path
        self.profile_data: Dict[str, Any] = {}

    def load(self) -> Dict[str, Any]:
        """
        Load a profile from a YAML file.

        Returns:
            The loaded profile data as a dictionary.

        Raises:
            FileNotFoundError: If the profile file is not found.
            yaml.YAMLError: If the profile file is not valid YAML.
        """
        # Use self.profile_path which already includes the .yaml extension
        logger.info(f"Loading node profile from {self.profile_path}")

        try:
            with open(self.profile_path, "r") as f:
                self.profile_data = yaml.safe_load(f)
                return self.profile_data
        except FileNotFoundError:
            logger.error(f"Agent profile file not found: {self.profile_path}")
            raise
        except yaml.YAMLError as e:
            logger.error(f"Error parsing profile YAML: {str(e)}")
            raise
        except Exception as e:
            logger.error(f"Error loading prompt: {str(e)}")
            raise

    def get_model_config(self) -> Dict[str, Any]:
        """
        Retrieve the model configuration from the profile.

        This method extracts model-specific configuration details from the
        loaded profile. It assumes the profile uses the correct
        parameter names directly (model_id, model_version, etc.).

        Returns:
            A dictionary containing the model configuration.
        """
        # Build default model config from environment variables
        model_config = {
            "model_id": config.BEDROCK_MODEL_ID,
            "model_version": config.BEDROCK_MODEL_VERSION,
            "temperature": config.BEDROCK_TEMPERATURE,
            "max_tokens": config.BEDROCK_MAX_TOKENS,
            "top_p": config.BEDROCK_TOP_P,
            "message_type": config.BEDROCK_MESSAGE_TYPE,
            "region": config.BEDROCK_REGION,
        }

        # Check if model configuration exists in profile
        if "model" in self.profile_data:
            model_data = self.profile_data["model"]

            # Handle different formats of model configuration
            if isinstance(model_data, dict):
                # Simple format: model: {model_id: "...", temperature: 0.0, ...}
                model_config.update(model_data)
            elif isinstance(model_data, list) and len(model_data) > 0:
                # List format: model: [{model_id: "...", temperature: 0.0, ...}]
                model_config.update(model_data[0])
        else:
            logger.warning(
                f"No model configuration defined in profile: {self.profile_path}. Using default configuration from environment variables."
            )

        # Store model_id for reference
        self.model_id = model_config.get("model_id", config.BEDROCK_MODEL_ID)

        return model_config

    def get_prompt_config(self) -> Dict[str, str]:
        """
        Returns the prompt configuration loaded from the profile YAML.

        Returns:
            A dictionary containing the prompt configuration, with the following keys:
                * "system": the system prompt
                * "human": the human prompt template

        If no prompt configuration is defined in the profile, an empty dictionary is returned.
        """
        return self.profile_data.get("prompts", {})

    def get_mcp_config(self) -> Dict[str, str]:
        """
        Returns the MCP configuration loaded from the profile YAML.

        Returns:
            A dictionary containing the MCP configuration, with the following keys:
                * "max_retries": the maximum number of retries
                * "retry_delay": the delay between retries in seconds

        If no MCP configuration is defined in the profile, an empty dictionary is returned.
        """
        return self.profile_data.get("mcp", {})

    def get_is_async(self) -> bool:
        """
        Returns whether the agent should be executed asynchronously.

        This method checks the profile for the "is_async" flag and returns
        the value of it. If the flag is not present, it returns False.

        Returns:
            A boolean indicating whether the agent should be executed asynchronously.
        """
        return self.profile_data.get("is_async", False)

    def get_description(self) -> str:
        """
        Returns the description of the agent loaded from the profile YAML.

        Returns:
            A string containing the description of the agent.
        """
        return self.profile_data.get("description", "")

    def get_tags(self) -> list:
        """
        Returns the tags associated with the agent loaded from the profile YAML.

        Returns:
            A list of strings containing the tags associated with the agent.
        """
        return self.profile_data.get("tags", [])
