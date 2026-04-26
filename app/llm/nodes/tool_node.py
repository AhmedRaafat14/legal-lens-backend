"""
ToolNode module: LangGraph-compatible node for running single tools.

This module contains the ToolNode class, which is a LangGraph-compatible node for
running a single LangChain tool. It provides a simple interface for loading and
configuring tools, and supports both synchronous and asynchronous execution modes.

The ToolNode class is a subclass of BaseNode, and implements the process() and
aprocess() methods to run the tool in either synchronous or asynchronous mode.

The ToolNode is designed to be used as a node in a LangGraph StateGraph, and can be
connected to other nodes to create complex workflows.
"""

from typing import Dict, Any, List, Optional
from app.llm.graph.state import ConversationState
from app.llm.nodes.base_node import BaseNode
from app.tools.base_tool import BaseTool
from app.core.logger import get_logger
from app.llm.graph.state import Message
import json
import inspect

logger = get_logger(__name__)


class ToolNode(BaseNode):
    """
    ToolNode: A node in the LangGraph workflow that runs a single tool.

    Each ToolNode represents a single LangChain tool that can be run in a LangGraph
    workflow. The tool is loaded by name from the app/tools directory, and its
    inputs are determined by the parameters of the tool's constructor.

    ToolNode is a subclass of BaseNode, and implements the process() and aprocess()
    methods to run the tool in either synchronous or asynchronous mode.

    Attributes:
        node_name (str): The name of the node, used for logging and debugging.
        shared_context (dict): A dictionary of key-value pairs representing the
            shared state among nodes in the graph.
        tool (BaseTool): The tool to run in this node.
        is_async (bool): Indicates whether the tool should be run in asynchronous
            mode.
        input_schema (Dict[str, Any]): A dictionary of the input parameters for the
            tool, with their types as values.
    """

    def __init__(self, node_name: str, shared_context: dict, **kwargs):
        self.node_name = node_name
        self.shared_context = shared_context or {}
        self.tool_name = kwargs["tool_name"]
        self.depends_on = kwargs.get("depends_on", [])
        self.tool = None
        self.is_async = None
        self.input_schema = None
        self._initialize()

    def _initialize(self):
        """
        Initialize the ToolNode by loading the specified tool and getting its
        parameter names.

        This method is called once during the initialization of the ToolNode, and
        it is responsible for loading the tool specified by the tool_name attribute,
        setting the is_async attribute based on the tool's requirements, and getting
        the parameter names of the tool using the _get_tool_param_names() method.

        The parameter names are used to log information about the node, including
        the inputs it expects.

        Side Effects:
            - Logs information about the node, including the inputs it expects.
        """
        self.tool = self._load_tool_by_name(self.tool_name)
        self.is_async = self.tool.is_async_only
        self.input_schema = self._get_tool_param_names()
        logger.info(f"ToolNode '{self.node_name}' expects inputs: {self.input_schema}")

    def _load_tool_by_name(self, tool_name: str) -> BaseTool:
        """
        Load a tool by its name, assuming it is located in the app/tools directory.

        Args:
            tool_name: The name of the tool to load.

        Returns:
            An instance of the tool, or None if the tool could not be loaded.
        """
        try:
            module_path = f"app.tools.{tool_name}"
            class_name = "".join(word.capitalize() for word in tool_name.split("_"))
            module = __import__(module_path, fromlist=[class_name])
            tool_class = getattr(module, class_name)
            tool = tool_class()
            logger.info(f"Loaded tool '{tool_name}' as {class_name}")
            return tool
        except Exception as e:
            logger.error(f"Failed to load tool '{tool_name}': {e}")
            raise

    def _resolve_inputs(self, state: ConversationState) -> Dict[str, Any]:
        """
        Resolve the inputs for the tool based on the dependencies in the graph.
        This method looks up the output of each dependency node and uses it as an input
        for the tool. It also checks the previous tool inputs for any additional
        parameters that may be needed.

        Args:
            state: The current ConversationState

        Returns:
            A dictionary containing the resolved inputs for the tool
        """
        resolved_inputs = {}
        param_names = self.input_schema

        # First pass: direct parameter matching from each dependency
        for dep in self.depends_on:
            logger.info(f"[ToolNode] Resolving input from '{dep}'")
            output = state.get_tool_output(dep)
            logger.debug(f"[ToolNode] Input from '{dep}': {output}")
            if not isinstance(output, dict):
                logger.warning(
                    f"Tool '{self.tool_name}' expected output from '{dep}' to be a dict"
                )
                continue

            # Only take keys that match our parameters
            output_dict = output.get("output", {})
            if isinstance(output_dict, dict):
                for key, value in output_dict.items():
                    if key in param_names:
                        resolved_inputs[key] = value

        logger.debug(
            f"[ToolNode] Matched inputs for '{self.tool_name}': {resolved_inputs}"
        )
        return resolved_inputs

    def _get_tool_param_names(self) -> List[str]:
        """
        Get the names of the parameters expected by the tool.

        Returns:
            A list of parameter names expected by the tool
        """
        # Prefer sync method for checking signature
        method = getattr(self.tool, "_run", None)
        if not method or not callable(method):
            return []

        sig = inspect.signature(method)
        return [
            param.name
            for param in sig.parameters.values()
            if param.name not in {"self", "run_manager"}
            and param.kind in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY)
        ]

    def _convert_tool_str_out_to_dict(self, output: str) -> Dict[str, Any]:
        """
        Convert a string output from a tool to a dictionary.

        Args:
            output: The string output from the tool

        Returns:
            A dictionary containing the tool output, or an empty dictionary if the output is not valid JSON
        """
        try:
            parsed = json.loads(output)
            if isinstance(parsed, dict):
                return parsed
            else:
                logger.warning(
                    f"[ToolNode] Tool output was valid JSON but not a dict: {parsed}"
                )
                return {}
        except json.JSONDecodeError:
            logger.warning(f"[ToolNode] Tool output is not valid JSON: {output}")
            return {}

    def _create_updated_state(
        self,
        state: ConversationState,
        output: Any,
        inputs: Any,
        message_content: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Build an updated ConversationState with the tool output and a new message.

        Args:
            state: The current ConversationState
            output: The output from the tool
            message_content: Optional message content to include in the new message

        Returns:
            A partial state update as a dict with the following keys:
                - messages: List of messages including the new message
                - context: Updated context including tool outputs
        """
        message = Message(
            content=message_content or f"[{self.node_name}] completed",
            sender=self.node_name,
            role="assistant",
            metadata={"tool_outputs": output},
        )

        return {
            "messages": state.messages + [message],
            "context": {
                **state.context,
                "tools": {
                    **state.context.get("tools", {}),
                    self.node_name: {"input": inputs, "output": output},
                },
            },
        }

    def process(self, state: ConversationState) -> Dict[str, Any]:
        """
        Process the LangGraph state synchronously.

        This method is called by LangGraph when executing the ToolNode as a node in the graph.
        It takes the current ConversationState as input, extracts any relevant context data, runs the tool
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
            inputs = self._resolve_inputs(state)
            output = self.tool._run_with_handling(**inputs)

            # Attempt to parse JSON if output is string
            if isinstance(output, str):
                dict_output = self._convert_tool_str_out_to_dict(output)
                output = output if dict_output == {} else dict_output

            logger.info(f"ToolNode '{self.tool_name}' ran successfully")
            updated_state = self._create_updated_state(state, output, inputs)
            logger.debug(f"[ToolNode] Returning state {updated_state}")

            return updated_state
        except Exception as e:
            logger.error(f"Error in ToolNode '{self.tool_name}': {str(e)}")
            error_output = {"error": str(e), "success": False}
            return self._create_updated_state(
                state, error_output, inputs, f"Error in {self.node_name}: {str(e)}"
            )

    async def aprocess(self, state: ConversationState) -> Dict[str, Any]:
        """
        Process the LangGraph state asynchronously.

        This method is called by LangGraph when executing the ToolNode as a node in the graph.
        It takes the current ConversationState as input, extracts any relevant context data, runs the tool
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
            inputs = self._resolve_inputs(state)
            output = await self.tool._arun_with_handling(**inputs)
            # Attempt to parse JSON if output is string
            if isinstance(output, str):
                dict_output = self._convert_tool_str_out_to_dict(output)
                output = output if dict_output == {} else dict_output

            logger.info(f"ToolNode '{self.tool_name}' ran successfully")
            updated_state = self._create_updated_state(state, output, inputs)
            logger.debug(f"[ToolNode] Returning state {updated_state}")

            return updated_state
        except Exception as e:
            logger.error(f"Error in async ToolNode '{self.tool_name}': {str(e)}")
            error_output = {"error": str(e), "success": False}
            return self._create_updated_state(
                state, error_output, inputs, f"Error in {self.node_name}: {str(e)}"
            )
