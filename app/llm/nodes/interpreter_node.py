"""
InterpreterNode: Converts natural language into structured inputs for downstream tools.

This node uses a lightweight LLM prompt to extract variables (e.g., location, date)
and stores them in `ConversationState.context`.

Used as the entry node in a deterministic tool chain graph.

Expected YAML profile under: app/agents/profiles/<node_name>.yaml
"""

import os
from pathlib import Path
from typing import Dict, Any, List
import json
from langchain.schema.messages import AIMessage
from app.core.logger import get_logger
from app.llm.nodes.base_node import BaseNode
from app.llm.graph.state import ConversationState
from app.llm.bedrock_client import BedrockClient
from app.agents.base_profile_loader import BaseProfileLoader
from app.llm.graph.state import Message

logger = get_logger(__name__)
BASE_DIR = Path(__file__).resolve().parents[2]


class InterpreterNode(BaseNode):
    """
    InterpreterNode uses a lightweight LLM prompt to extract structured input
    from user messages and update the ConversationState context.

    Attributes:
        node_name (str): Name of the interpreter node, also used for YAML profile loading.
        shared_context (dict): Passed state context.
        prompt_template (str): The system + human prompt.
        model_config (dict): LLM config (e.g., model_id, temperature).
        llm (Any): Initialized Bedrock model client.
    """

    def __init__(self, node_name: str, shared_context: dict, **kwargs):
        self.node_name = node_name
        self.shared_context = shared_context or {}
        self.profile_path = os.path.join(
            BASE_DIR, "agents/profiles", f"{node_name}.yaml"
        )

        self.prompt_template = None
        self.model_config = None
        self.llm = None
        self.is_async = False
        self.profile_loader = None

        self._initialize()

    def _initialize(self):
        """
        Initialize the InterpreterNode by loading its configuration from a YAML profile.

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
            logger.info(
                f"InterpreterNode {self.node_name} initialized with model {self.model_config['model_id']}"
            )
        except Exception as e:
            logger.error(
                f"Failed to initialize InterpreterNode '{self.node_name}': {e}"
            )
            raise

    def _build_messages(self, user_input: str) -> List[Dict[str, str]]:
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
        human_prompt = self.prompt_template.get("human", "{input}").replace(
            "{input}", user_input
        )

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": human_prompt},
        ]

    def _try_parse_json(self, output: Any) -> Dict[str, Any]:
        """
        Try to parse a JSON string from the output of the Bedrock LLM client.

        The function first checks if the output is an AIMessage object, and if so,
        extracts the content from it. If the output is a string, it is used as the content.
        Otherwise, the output is converted to a string.

        The function then attempts to extract the first valid JSON block from the content,
        even if it is surrounded by other text. If the JSON block is found, it is parsed
        and returned as a dictionary. If the JSON block is not found, the function returns
        a dictionary with a "raw" key containing the original content.

        Args:
            output (Any): The output of the Bedrock LLM client, which can be an AIMessage,
                a string, or any other object.

        Returns:
            Dict[str, Any]: A dictionary containing the parsed JSON data, or a dictionary
                with a "raw" key containing the original content if the JSON block is not found.
        """
        if isinstance(output, AIMessage):
            content = output.content
        elif isinstance(output, str):
            content = output
        else:
            content = str(output)

        # Extract the first valid JSON block even if text surrounds it
        try:
            start = content.index("{")
            end = content.rindex("}") + 1
            content = content[start:end]
            return json.loads(content)
        except Exception:
            logger.warning(
                f"[InterpreterNode] Failed to parse response as JSON: {content}"
            )
            return {"raw": content}

    def process(self, state: ConversationState) -> Dict[str, Any]:
        """
        Process the LangGraph state synchronously.

        This method is called by LangGraph when executing the InterpreterNode as a node in the graph.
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
            user_input = state.user_input
            messages = self._build_messages(user_input)
            messages.extend(history)

            logger.debug(f"[InterpreterNode] Sending messages to Bedrock: {messages}")
            logger.info("[InterpreterNode] Invoking Bedrock")
            response = self.llm.invoke(messages)

            structured_data = self._try_parse_json(response)

            logger.debug(f"[InterpreterNode] Structured result: {structured_data}")
            new_message = Message(
                content=f"[{self.node_name}] extracted variables",
                sender=self.node_name,
                role="assistant",
                metadata={"tool_outputs": structured_data},
            )

            updated_state = {
                "messages": state.messages + [new_message],
                "context": {
                    **state.context,
                    "tools": {
                        **state.context.get("tools", {}),
                        self.node_name: {
                            "output": structured_data,
                            "input": user_input,
                        },
                    },
                },
            }

            logger.debug(
                f"[InterpreterNode] Returning updated state: {updated_state} from {self.node_name}"
            )
            logger.info(
                f"[InterpreterNode] Returning updated state from {self.node_name}"
            )

            return updated_state

        except Exception as e:
            logger.error(
                f"[InterpreterNode] Error in InterpreterNode '{self.node_name}': {str(e)}"
            )
            error_message = {
                "content": f"Error in {self.node_name}: {str(e)}",
                "sender": "error",
                "metadata": {"error": str(e)},
            }
            return {"messages": state.messages + [error_message]}

    async def aprocess(self, state: ConversationState) -> Dict[str, Any]:
        """
        Process the LangGraph state asynchronously.

        This method is called by LangGraph when executing the InterpreterNode as an async node in the graph.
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
            user_input = state.user_input
            messages = self._build_messages(user_input)
            messages.extend(history)

            logger.debug(
                f"[InterpreterNode] Sending messages to Bedrock (async): {messages}"
            )
            logger.info("[InterpreterNode] Invoking Bedrock (async)")
            response = await self.llm.ainvoke(messages)

            structured_data = self._try_parse_json(response)

            logger.debug(f"[InterpreterNode] Structured result: {structured_data}")

            new_message = Message(
                content=f"[{self.node_name}] extracted variables",
                sender=self.node_name,
                role="assistant",
                metadata={"tool_outputs": structured_data},
            )

            updated_state = {
                "messages": state.messages + [new_message],  # extend messages
                "context": {
                    **state.context,
                    "tools": {
                        **state.context.get("tools", {}),
                        self.node_name: structured_data,
                    },
                },
            }

            logger.debug(
                f"[InterpreterNode] Returning updated state from {self.node_name}"
            )
            logger.info(
                f"[InterpreterNode] Returning updated state from {self.node_name}"
            )

            return updated_state

        except Exception as e:
            logger.error(f"Error in async InterpreterNode '{self.node_name}': {str(e)}")
            error_message = {
                "content": f"Error in {self.node_name}: {str(e)}",
                "sender": "error",
                "metadata": {"error": str(e)},
            }
            return {"messages": state.messages + [error_message]}
