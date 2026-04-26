"""
SynthesizerNode: A LangChain-compatible node that runs a code generation agent.

This class wraps a LangChain agent with a code generation prompt and a BedrockClient.
The agent is configured to generate responses in natural language based on the input message, and the
BedrockClient is used to execute the generated code.

The SynthesizerNode's process() method is called with a ConversationState object
containing the input message. The node uses the agent to generate responses based on
the message, and adds the results to the ConversationState object.

The SynthesizerNode is designed to be used as part of a LangGraph workflow, and
can be used to generate responses in natural language in response to user input.
"""

import os
import yaml
from pathlib import Path
from typing import List, Dict, Any

from app.llm.graph.state import ConversationState
from app.llm.bedrock_client import BedrockClient
from app.llm.nodes.base_node import BaseNode
from app.agents.base_profile_loader import BaseProfileLoader
from app.core.logger import get_logger
from app.llm.graph.state import Message

logger = get_logger(__name__)
BASE_DIR = Path(__file__).resolve().parents[2]


class SynthesizerNode(BaseNode):
    """
    SynthesizerNode: Combines tool outputs from the context and generates a final user-facing message.

    Attributes:
        node_name (str): The node name and also the name of the YAML profile file.
        shared_context (dict): Shared graph state context.
        prompt_template (dict): Prompts loaded from profile.
        model_config (dict): LLM config.
        llm: The Bedrock model client.
    """

    def __init__(self, node_name: str, shared_context: dict, **kwargs):
        self.node_name = node_name
        self.shared_context = shared_context or {}
        self.profile_path = os.path.join(
            BASE_DIR, "agents/profiles", f"{node_name}.yaml"
        )

        self.prompt_template = {}
        self.model_config = {}
        self.llm = None
        self.is_async = None
        self.profile_loader = None

        self._initialize()

    def _initialize(self):
        """
        Initialize the SynthesizerNode by loading its configuration from a YAML profile.

        This method reads the profile file to set up the prompt templates and model configuration.
        It ensures all necessary model attributes are populated with defaults if not provided in the profile.
        The Bedrock LLM client is initialized using these configurations.

        Raises:
            Exception: If there is an error reading the profile or initializing the LLM client.
        """
        try:
            self.profile_loader = BaseProfileLoader(self.profile_path)
            self.profile_loader.load()

            self.prompt_template = self.profile_loader.get_prompt_config()
            self.model_config = self.profile_loader.get_model_config()
            self.is_async = self.profile_loader.get_is_async()

            self.llm = BedrockClient(**self.model_config).get_model()

        except Exception as e:
            logger.error(
                f"Failed to initialize SynthesizerNode '{self.node_name}': {e}"
            )
            raise

    def _build_messages(self, context: Dict[str, Any]) -> List[Dict[str, str]]:
        """
        Build a list of messages for the Bedrock LLM client, using the system and human prompts.

        The system prompt is taken from the profile YAML, and the human prompt is replaced with
        the user input. The messages are then returned as a list of dictionaries with the format
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": human_prompt}].

        Args:
            user_input (str): The user's input message.

        Returns:
            List[Dict[str, str]]: The list of messages for the Bedrock LLM client.
        """
        system_prompt = self.prompt_template.get("system", "")
        human_template = self.prompt_template.get("human", "")

        tools_output = context.get("tools", {})
        formatted_tool_output = yaml.safe_dump(tools_output, sort_keys=False)

        human_input = human_template.replace("{tools_output}", formatted_tool_output)

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": human_input},
        ]

    def process(self, state: ConversationState) -> Dict[str, Any]:
        """
        Process the LangGraph state synchronously.

        This method is called by LangGraph when executing the SynthesizerNode as a node in the graph.
        It takes the current ConversationState as input, extracts any relevant context data, runs the LLM
        with the user input, captures the tool outputs, builds a new message and context, and returns an
        updated state dict.

        Args:
            state: The current ConversationState

        Returns:
            A partial state update as a dict with the following keys:
                - messages: List of messages including the new message
                - context: Updated context including tool outputs
        """
        try:
            history = [msg.to_dict() for msg in state.messages]
            messages = self._build_messages(state.context)
            messages.extend(history)
            logger.debug(f"[SynthesizerNode] Sending messages to Bedrock: {messages}")
            logger.info("[SynthesizerNode] Invoking Bedrock")
            response = self.llm.invoke(messages)
            response_text = (
                response.content if hasattr(response, "content") else str(response)
            )

            logger.info(f"[SynthesizerNode] Final output: {response_text}")
            new_message = Message(
                content=response_text,
                sender=self.node_name,
                role="assistant",
                metadata={},
            )
            return {
                "final_output": response_text,
                "messages": state.messages + [new_message],
            }
        except Exception as e:
            logger.error(f"SynthesizerNode error: {e}")
            error_message = {
                "content": f"Error in {self.node_name}: {str(e)}",
                "sender": "error",
                "metadata": {"error": str(e)},
            }
            return {"messages": state.messages + [error_message]}

    async def aprocess(self, state: ConversationState) -> Dict[str, Any]:
        """
        Process the LangGraph state asynchronously.

        This method is called by LangGraph when executing the SynthesizerNode as a node in the graph.
        It takes the current ConversationState as input, extracts any relevant context data, runs the LLM
        with the user input, captures the tool outputs, builds a new message and context, and returns an
        updated state dict.

        Args:
            state: The current ConversationState

        Returns:
            A partial state update as a dict with the following keys:
                - messages: List of messages including the new message
                - context: Updated context including tool outputs
        """
        try:
            history = [msg.to_dict() for msg in state.messages]
            messages = self._build_messages(state.context)
            messages.extend(history)
            logger.debug(
                f"[SynthesizerNode] Sending messages to Bedrock (async): {messages}"
            )
            logger.info("[SynthesizerNode] Invoking LLM")
            response = await self.llm.ainvoke(messages)

            response_text = (
                response.content if hasattr(response, "content") else str(response)
            )

            logger.info(f"[SynthesizerNode] Final output: {response_text}")
            new_message = Message(
                content=response_text,
                sender=self.node_name,
                role="assistant",
                metadata={},
            )
            return {
                "final_output": response_text,
                "messages": state.messages + [new_message],
            }
        except Exception as e:
            logger.error(f"SynthesizerNode async error: {e}")
            error_message = {
                "content": f"Error in {self.node_name}: {str(e)}",
                "sender": "error",
                "metadata": {"error": str(e)},
            }
            return {"messages": state.messages + [error_message]}
