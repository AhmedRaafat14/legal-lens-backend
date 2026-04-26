"""
McpAgentNode: A LangGraph-compatible node for interacting with MCP servers.

This module contains the McpAgentNode class, which is a concrete implementation of the BaseNode class
that handles connections and interactions with MCP servers.

The McpAgentNode class uses the MCP client library to connect to MCP servers and execute tools.
It maintains server connections and handles tool execution in response to user input.

It follows the LangGraph architecture pattern used throughout the project:
- Loads its configuration from a YAML profile
- Uses the BaseProfileLoader for model, prompt, and configuration management
- Integrates with LangGraph workflow as a node
- Processes ConversationState and updates it with results

The node takes the following inputs:
- User input containing commands or queries for MCP servers

The node returns the following output:
- Response from MCP server tool execution
- Updated conversation state with chat history

The node is designed to be used as part of a LangGraph workflow, and can be used to interact with
MCP servers in response to user input.
"""

import os
from typing import Dict, Any, Optional
from pathlib import Path

from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder

from app.llm.nodes.base_node import BaseNode
from app.llm.graph.state import ConversationState, Message
from app.llm.bedrock_client import BedrockClient
from app.utils.mcp_registry import mcp_registry
from app.core.logger import get_logger
from app.agents.base_profile_loader import BaseProfileLoader

logger = get_logger(__name__)
BASE_DIR = Path(__file__).resolve().parents[2]


class McpAgentNode(BaseNode):
    """
    A node that connects to multiple MCP servers and executes tools.

    This node is responsible for:
    1. Connecting to multiple MCP servers
    2. Executing tools on the appropriate server
    3. Handling errors and retries
    4. Managing the session lifecycle

    Attributes:
        sessions: Dictionary of active MCP sessions by server name
        exit_stack: AsyncExitStack for managing async resources
        tools_by_server: Dictionary mapping server names to their available tools
        all_tools: Combined list of all available tools across servers
        tool_to_server_map: Dictionary mapping tool names to their server names
        max_retries: Maximum number of connection retries
        retry_delay: Delay between retries in seconds
        _initialized_servers: Flag to track if servers have been initialized
    """

    def __init__(
        self,
        node_profile: Optional[str] = "",
        shared_context: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        super().__init__()
        self.node_profile = node_profile
        self.shared_context = shared_context or {}
        self.is_async = None

        self.max_retries = 3
        self.retry_delay = 1.0
        self.llm = None
        self.depends_on = kwargs.get("depends_on", [])

        self._initialize()

    def _initialize(self):
        """
        Initialize the agent by loading its profile and setting up the LLM.
        """
        # Load profile if node_profile is provided
        if not self.node_profile:
            logger.warning(
                "[MCPAgentNode] No node profile provided, using default settings"
            )
            return

        profile_path = os.path.join(
            BASE_DIR, "agents/profiles", f"{self.node_profile}.yaml"
        )
        logger.info("[MCPAgentNode] Loading MCP agent profile from %s", profile_path)

        # Use the BaseProfileLoader to load the profile
        profile_loader = BaseProfileLoader(profile_path)
        profile_loader.load()

        # Set is_async flag from profile
        self.is_async = profile_loader.get_is_async()

        # Get model configuration from profile
        self.model_config = profile_loader.get_model_config()

        # Get prompt configuration from profile
        prompt_config = profile_loader.get_prompt_config()

        # Create the prompt template
        self.prompt = ChatPromptTemplate.from_messages(
            [
                ("system", prompt_config.get("system", "")),
                MessagesPlaceholder(variable_name="chat_history"),
                ("human", prompt_config.get("human", "{input}")),
            ]
        )

        # Initialize the LLM client
        logger.debug(
            "[MCPAgentNode] Initializing LLM with model config: %s", self.model_config
        )
        logger.info("[MCPAgentNode] Initializing LLM")
        client = BedrockClient(**self.model_config)
        self.llm = client.get_model()

    def _process_interpreter_output(self, state: ConversationState) -> str:
        """
        Process the interpreter output into structured input for the LLM client.
        Args:
            state: The current state containing messages and user input
        Returns:
            The processed user input as a string
        """
        interpreter_output = None
        if self.depends_on:
            interpreter_output = state.get_tool_output(self.depends_on[0])
        logger.debug(
            "[MCPAgentNode] Interpreter output: %s from %s",
            interpreter_output,
            self.depends_on,
        )
        # If interpreter_output is a dictionary, convert it to a structured input string
        # for the LLM client. Otherwise, use the user_input as is.
        if isinstance(interpreter_output, dict):
            fields = []
            for key, value in interpreter_output.items():
                if value is not None:
                    fields.append(f"{key}: {value}")
            structured_input = "\n".join(fields)
            logger.debug("[MCPAgentNode] Structured input: %s", structured_input)
            user_input = structured_input
        else:
            user_input = state.user_input

        return user_input

    async def aprocess(self, state: ConversationState) -> Dict[str, Any]:
        logger.info(
            "[MCPAgentNode] Processing conversation state for user input: %s",
            state.user_input,
        )
        user_input = self._process_interpreter_output(state)
        if not user_input:
            return {
                "messages": state.messages,
                "final_output": "No user input provided.",
            }

        logger.debug("[MCPAgentNode] Received user input: %s", user_input)

        # Convert Messages to the format expected by the LLM client
        llm_messages = []
        for msg in state.messages:
            llm_messages.append({"role": msg.role, "content": msg.content})

        # Add the current user input
        llm_messages.append({"role": "user", "content": user_input})

        formatted_tools = [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.inputSchema,
            }
            for tool in mcp_registry.get_all_tools()
        ]

        logger.debug("[MCPAgentNode] Formatted tools: %s", formatted_tools)

        self.llm = self.llm.bind_tools(tools=formatted_tools)

        logger.info("[MCPAgentNode] Invoking LLM")

        try:
            logger.debug("[MCPAgentNode] Invoking LLM with messages: %s", llm_messages)
            result = self.llm.invoke(llm_messages)
            outputs = [result.content] if result.content else []

            logger.debug("[MCPAgentNode] LLM result: %s", result)

            # Track tool executions for metadata
            tool_executions = []

            while result.tool_calls:
                logger.debug("[MCPAgentNode] LLM tool calls: %s", result.tool_calls)

                # Add assistant message with tool calls to LLM context
                llm_messages.append(
                    {
                        "role": "assistant",
                        "content": result.content,
                        "tool_calls": result.tool_calls,
                    }
                )

                logger.info(
                    "[MCPAgentNode] Extract tool calls results from the returned result."
                )

                for call in result.tool_calls:
                    logger.debug("[MCPAgentNode] Specific LLM tool call: %s", call)
                    tool_name = call["name"]
                    args = call["args"]
                    server = mcp_registry.get_tool_server(tool_name)
                    session = mcp_registry.get_session(server)
                    tool_key = tool_name.replace(f"{server}_", "")
                    res = await session.call_tool(tool_key, args)

                    # Track tool execution for metadata
                    for tool_result in res.content:
                        logger.debug("[MCPAgentNode] Tool result: %s", tool_result)
                        tool_executions.append(
                            {
                                "tool_name": tool_name,
                                "args": args,
                                "result": tool_result.text,
                                "tool_call_id": call["id"],
                            }
                        )

                        # Add tool result to LLM context
                        llm_messages.append(
                            {
                                "role": "tool",
                                "name": tool_name,
                                "content": tool_result.text,
                                "tool_call_id": call["id"],
                            }
                        )

                result = self.llm.invoke(llm_messages)
                if result.content:
                    logger.debug("[MCPAgentNode] LLM final content: %s", result.content)
                    outputs.append(result.content)

            full_output = "\n\n".join(outputs)
            formatted = full_output

            logger.debug("[MCPAgentNode] Final output: %s", formatted)

            # Create a Message instance instead of a dictionary
            msg = Message(
                content=formatted,
                sender=self.node_profile.replace(".yaml", ""),
                role="assistant",
                metadata={"tool_executions": tool_executions},
            )

            logger.info("[MCPAgentNode] Final message: %s", msg)
            return {
                "messages": state.messages + [msg],
                "context": {**state.context, "tools": {"mcp": {"output": formatted}}},
                "final_output": formatted,
            }
        except Exception as e:
            logger.error(f"MCPAgentNode error: {str(e)}", exc_info=True)
            # Create an error Message instance
            error_msg = Message(
                content=str(e),
                sender="error",
                role="system",
                metadata={"error": str(e)},
            )

            return {
                "messages": state.messages + [error_msg],
                "final_output": str(e),
            }

    def process(self, state: ConversationState) -> Dict[str, Any]:
        """
        Process the conversation state synchronously by wrapping the async process.

        Args:
            state: The current conversation state

        Returns:
            Dict containing the updated state
        """
        raise NotImplementedError("This node only supports async execution.")
