"""
Responsible for loading agent profiles and executing specialized agents within LangGraph.

This module provides the core functionality for creating and running LangGraph-compatible
agent nodes. It focuses exclusively on LangGraph integration while leveraging LangChain
components for tool definitions and agent execution.

Responsibilities:
- Load agent profiles from YAML files in the app/agents/profiles directory
- Dynamically instantiate LangChain-compatible tools based on profile configuration
- Create and configure agents with appropriate prompts and tools
- Process ConversationState objects in a LangGraph workflow
- Extract and manage tool outputs within the shared context
- Optimize data passing between agents in multi-agent systems

The module uses a flexible approach to tool loading, supporting both simple tool names
and full tool definitions with module paths and class names. This allows for creating
different specialized agents with their own prompts and tool sets.

LangGraph Integration:
- Agents operate as nodes in a LangGraph StateGraph
- Tool outputs are stored in ConversationState.context under the 'tools' namespace
- Critical data (like geocode coordinates) is extracted and added directly to agent inputs
- Each agent processes the state and updates it with its results
- The process_langgraph_state method serves as the primary interface for graph nodes
- The get_langgraph_node method returns a callable node function for the StateGraph

Data Passing Optimization:
- Extracts important data from the shared context (e.g., geocode coordinates)
- Makes this data directly available to agents as input variables
- Simplifies agent access to shared information
- Reduces the need for complex dictionary navigation in agent prompts
"""

import os
import json
from pathlib import Path
import importlib.util
from typing import Dict, List, Any, Callable, Optional

from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder,
    SystemMessagePromptTemplate,
)
from langchain.tools import BaseTool
from langchain.schema import AgentAction

from app.llm.bedrock_client import BedrockClient
from app.llm.graph.state import ConversationState
from app.llm.graph.state import Message

from app.core.logger import get_logger

from app.llm.nodes.base_node import BaseNode
from app.agents.base_profile_loader import BaseProfileLoader

from concurrent.futures import ThreadPoolExecutor

executor = ThreadPoolExecutor(max_workers=10)

logger = get_logger(__name__)
BASE_DIR = Path(__file__).resolve().parents[2]

##########################
# ToolLoader
##########################


class ToolLoader:
    """
    Loads and manages tool instances from configuration profiles.

    This class is responsible for importing, instantiating, and managing tools defined
    in a given profile. It handles dependencies and ensures that tools are loaded in
    the correct order. Tools can be dynamically imported and instantiated based on
    their configuration in a profile.

    Attributes:
        profile: A dictionary representing the tool configuration profile.
        profile_name: The name of the profile being loaded.
        tools: A list to store instances of loaded tools.
        loaded_tools: A dictionary to keep track of tools that have been loaded by their names.
    """

    def __init__(self, profile: Dict[str, Any], profile_name: str) -> None:
        self.profile = profile
        self.profile_name = profile_name
        self.tools: List[BaseTool] = []
        self.loaded_tools: Dict[str, BaseTool] = {}

    def _import_tool_class(self, module_path: str, class_name: str) -> BaseTool:
        """
        Dynamically import a tool class and instantiate it.

        Args:
            module_path: The import path to the module containing the tool class.
            class_name: The name of the tool class to instantiate.

        Returns:
            An instantiated tool object.

        Raises:
            ImportError: If the module or class cannot be imported.
            ValueError: If the class is not a valid tool class.
        """
        try:
            # Import the module
            module = importlib.import_module(module_path)

            # Get the class
            if hasattr(module, class_name):
                tool_class = getattr(module, class_name)
                # Instantiate the tool
                tool = tool_class()
                if not isinstance(tool, BaseTool):
                    logger.error(f"Loaded class {class_name} is not a BaseTool")
                    raise TypeError(f"{class_name} must inherit from BaseTool")
                logger.info(f"Successfully loaded tool: {tool.name}")
                return tool
            else:
                logger.error(f"No tool class named {class_name} found in {module_path}")
                raise ValueError(
                    f"No tool class named {class_name} found in {module_path}"
                )
        except ImportError as e:
            logger.error(f"Error importing module {module_path}: {str(e)}")
            raise ImportError(f"Could not import tool module: {module_path}")
        except Exception as e:
            logger.error(f"Error instantiating tool class {class_name}: {str(e)}")
            raise ValueError(f"Invalid tool class: {class_name} in {module_path}")

    def _load_tool_from_dict(self, config: Dict[str, Any]) -> Optional[BaseTool]:
        """
        Load a tool from a dictionary configuration.

        Args:
            config: The tool configuration dictionary.

        Returns:
            The loaded tool, or None if the tool could not be loaded.
        """
        try:
            if "name" not in config:
                logger.warning(f"Tool configuration missing 'name': {config}")
                return None

            module_path = config.get("module", config["name"])
            class_name = config.get(
                "class",
                "".join(word.capitalize() for word in config["name"].split("_"))
                + "Tool",
            )

            # Import the module and instantiate the tool
            return self._import_tool_class(module_path, class_name)
        except Exception as e:
            logger.error(f"Error loading tool from dict {config}: {str(e)}")
            raise ValueError(f"Invalid tool configuration: {config}")

    def _load_tool_with_dependencies(
        self,
        name: str,
        config: List[Dict[str, Any]],
        ordered: List[BaseTool],
        seen: set[str],
    ) -> Optional[BaseTool]:
        """
        Load a tool and its dependencies recursively.

        Args:
            tool_name: The name of the tool to load.
            tools_config: List of tool configurations from the profile.
            loaded_tools: Dictionary of tools that have already been loaded, keyed by name.
            ordered_tools: List to store tools in dependency order.
            loading_set: A set of tool names that are currently being loaded to detect circular dependencies.

        Returns:
            The loaded tool, or None if the tool could not be loaded.

        Raises:
            ValueError: If there is a circular dependency or if the tool configuration is invalid.
        """
        if name in seen:
            raise ValueError(f"Circular dependency detected: {name}")

        if name in self.loaded_tools:
            return self.loaded_tools[name]

        tool_config = next((t for t in config if t.get("name") == name), None)
        if not tool_config:
            raise ValueError(f"Tool '{name}' config missing.")

        seen.add(name)

        for dep in tool_config.get("depends_on", []):
            self._load_tool_with_dependencies(dep, config, ordered, seen)

        tool = self._load_tool_from_dict(tool_config)
        if tool:
            self.loaded_tools[name] = tool
            ordered.append(tool)

        seen.remove(name)
        return tool

    def load_tools(self) -> List[BaseTool]:
        """
        Load tools specified in the agent profile and instantiate LangChain tools.

        Handles tool dependencies specified with 'depends_on' in the tool configuration.
        Tools with dependencies will be loaded after their dependencies to ensure
        all required tools are available when needed.

        Also detects if any tools are async-only and updates the is_async flag accordingly.

        Returns:
            A list of instantiated LangChain tools.

        Raises:
            FileNotFoundError: If the tools file is not found.
            ValueError: If a tool definition is invalid or if there's a circular dependency.
        """
        # Extract the tools configuration from the profile
        tools_config = self.profile.get("tools", [])

        # If no tools are specified, return an empty list
        if not tools_config:
            logger.info("No tools specified in the agent profile")
            return []

        logger.info(f"Loading {len(tools_config)} tools for {self.profile_name}")

        ordered_tools: List[BaseTool] = []

        try:
            # Load each tool with its dependencies
            for tool_config in tools_config:
                # Skip already loaded tools
                tool_name = tool_config.get("name")
                if not tool_name:
                    logger.warning("Skipping tool with no name")
                    continue

                if tool_name in self.loaded_tools:
                    logger.info(f"Tool '{tool_name}' already loaded")
                    continue

                # Load the tool and add it to the ordered list
                self._load_tool_with_dependencies(
                    tool_name, tools_config, ordered_tools, set()
                )

            # Check if any tools are async-only and update is_async flag
            for tool in ordered_tools:
                if hasattr(tool, "is_async_only") and tool.is_async_only:
                    logger.info(
                        f"Agent {self.profile_name} has async-only tools, enabling async mode"
                    )
                    self.is_async = True
                    break

            # Return the list of tools in dependency order
            self.tools = ordered_tools
            logger.info(f"Successfully loaded {len(self.tools)} tools")
            return self.tools

        except Exception as e:
            logger.error(f"Error loading tools: {e}")
            raise ValueError(f"Failed to load tools: {e}")


##########################
# AgentFactory
##########################


class AgentFactory:
    """
    Factory class for creating LangChain agents.

    Attributes:
        model_config: A dictionary containing the configuration for the LLM.
        tools: A list of tools to be used by the agent.
        prompts: A dictionary containing the system and human prompts for the agent.
        llm: The initialized LLM instance.
        agent_executor: The initialized agent executor instance.
    """

    def __init__(self, model_config: dict, tools: List[BaseTool], prompts: dict):
        self.model_config = model_config
        self.tools = tools
        self.prompts = prompts
        self.llm = None
        self.agent_executor = None

    def build(self):
        logger.info("Initializing LLM from BedrockClient")
        bedrock_client = BedrockClient(**self.model_config)
        self.llm = bedrock_client.get_model()

        logger.info("Creating ChatPromptTemplate from system and human prompts")
        prompt = ChatPromptTemplate.from_messages(
            [
                SystemMessagePromptTemplate.from_template(
                    self.prompts.get("system", "")
                ),
                MessagesPlaceholder(variable_name="chat_history"),
                ("human", self.prompts.get("human", "")),
                MessagesPlaceholder(variable_name="agent_scratchpad"),
            ]
        )

        logger.info("Creating tool-calling agent and agent executor")
        agent = create_tool_calling_agent(self.llm, self.tools, prompt)
        self.agent_executor = AgentExecutor(
            agent=agent,
            tools=self.tools,
            verbose=True,
            return_intermediate_steps=True,
            max_iterations=10,
            handle_parsing_errors=True,
        )

        return self.agent_executor


##########################
# AgentRunner
##########################


class AgentRunner:
    """
    Internal class to run LangChain agents and extract tool outputs.

    The AgentRunner is responsible for running a LangChain agent and extracting tool outputs from the agent's
    intermediate steps. It provides both synchronous and asynchronous methods for running the agent.

    Args:
        agent_executor: The AgentExecutor instance to use for running the agent.
        shared_context: An optional dictionary containing the shared context for the agent.

    Attributes:
        agent_executor: The AgentExecutor instance to use for running the agent.
        shared_context: The shared context for the agent.
    """

    def __init__(
        self,
        agent_executor: AgentExecutor,
        shared_context: Optional[Dict[str, Any]] = None,
    ):
        self.agent_executor = agent_executor
        self.shared_context = shared_context or {}

    def _extract_tool_outputs(
        self, intermediate_steps: List[tuple[AgentAction, str]]
    ) -> dict:
        """
        Extract tool outputs from intermediate steps.

        Args:
            intermediate_steps: The intermediate steps from agent execution

        Returns:
            Dictionary of tool outputs
        """
        logger.debug(
            f"Extracting tool outputs from intermediate steps: {intermediate_steps}"
        )

        logger.info("Extracting tool outputs from intermediate steps")

        tool_outputs = {}

        for step in intermediate_steps:
            # Each step is a tuple of (action, observation)
            action, observation = step

            # Extract the tool name and args
            tool_name = action.tool
            tool_args = action.tool_input

            logger.debug(f"Processing step with tool: {tool_name}, args: {tool_args}")

            # Try to parse the observation as JSON if it looks like JSON
            parsed_observation = self._parse_json_observation(observation)

            # Store the tool output in the dictionary
            tool_outputs[tool_name] = {"input": tool_args, "output": parsed_observation}

            logger.debug(
                f"Added tool output for {tool_name}: {tool_outputs[tool_name]}"
            )

        logger.debug(f"Final extracted tool outputs: {tool_outputs}")
        logger.info("Extracted tool outputs from intermediate steps")
        return tool_outputs

    def _extract_text_output(self, output: Any) -> str:
        """
        Extract text output from the agent response.

        Args:
            output: The output from the agent response

        Returns:
            The extracted text as a string
        """
        if isinstance(output, list):
            return "".join(
                [
                    block.get("text", "")
                    for block in output
                    if block.get("type") == "text"
                ]
            )
        return output

    def _parse_json_observation(self, observation: Any) -> Any:
        """
        Attempt to parse a string observation as JSON if it appears to be JSON formatted.

        Args:
            observation: The observation to parse

        Returns:
            Parsed JSON object or the original observation if parsing fails
        """
        if not isinstance(observation, str):
            return observation

        if not (
            observation.strip().startswith("{") and observation.strip().endswith("}")
        ):
            return observation

        try:
            return json.loads(observation)
        except json.JSONDecodeError:
            # If JSON parsing fails, keep the original observation
            logger.debug(f"Failed to parse tool output as JSON: {observation[:100]}...")
            return observation

    def run(
        self, message: str, chat_history: Optional[List] = None
    ) -> tuple[str, Dict[str, Any]]:
        """
        Internal method to run the agent and extract tool outputs.
        This is used by the LangGraph node function.

        Args:
            message: The user message to process.
            chat_history: Optional chat history for context.

        Returns:
            A tuple containing (agent_response, tool_outputs_dict).

        Raises:
            Exception: If there is an error running the agent.
        """
        logger.info(f"Running agent internally with message: {message}")

        try:
            # Prepare the chat history and run the agent
            history = chat_history or []

            # Check if we have access to the shared context
            tools_context = {}
            if (
                hasattr(self, "shared_context")
                and self.shared_context
                and "tools" in self.shared_context
            ):
                tools_context = self.shared_context.get("tools", {})
                logger.debug(f"Including tools context in agent input: {tools_context}")

            # Include the tools context in the input
            agent_input = {
                "input": message,
                "chat_history": history,
                "tools_context": tools_context,
            }

            response = self.agent_executor.invoke(
                agent_input,
                config={"return_intermediate_steps": True},
            )

            # Extract the text output
            output = self._extract_text_output(response.get("output", ""))

            # Extract tool outputs from intermediate steps
            tool_outputs = self._extract_tool_outputs(
                response.get("intermediate_steps", [])
            )

            logger.debug(f"Agent response: {output}")
            logger.debug(f"Tool outputs: {tool_outputs}")

            logger.info("Agent execution completed successfully.")

            return output, tool_outputs

        except Exception as e:
            logger.error(f"Error running agent internally: {str(e)}")
            raise

    async def arun(
        self, message: str, chat_history: Optional[List] = None
    ) -> tuple[str, Dict[str, Any]]:
        """
        Internal method to run the agent asynchronously and extract tool outputs.

        Args:
            message: The user message to process
            chat_history: Optional chat history for context

        Returns:
            A tuple containing (agent_response, tool_outputs_dict)

        Raises:
            Exception: If there is an error running the agent
        """
        logger.info(f"Running agent internally with message: {message}")

        try:
            # Prepare the chat history and run the agent
            history = chat_history or []

            # Check if we have access to the shared context
            tools_context = {}
            if (
                hasattr(self, "shared_context")
                and self.shared_context
                and "tools" in self.shared_context
            ):
                tools_context = self.shared_context.get("tools", {})
                logger.debug(f"Including tools context in agent input: {tools_context}")

            # Include the tools context in the input
            agent_input = {
                "input": message,
                "chat_history": history,
                "tools_context": tools_context,
            }

            response = await self.agent_executor.ainvoke(
                agent_input,
                config={"return_intermediate_steps": True},
            )

            # Extract the text output
            output = self._extract_text_output(response.get("output", ""))

            # Extract tool outputs from intermediate steps
            tool_outputs = self._extract_tool_outputs(
                response.get("intermediate_steps", [])
            )

            logger.debug(f"Agent response: {output}")
            logger.debug(f"Tool outputs: {tool_outputs}")

            logger.info("Agent execution completed successfully.")

            return output, tool_outputs

        except Exception as e:
            logger.error(f"Error running agent internally: {str(e)}")
            raise


##########################
# AgentNode
##########################


class AgentNode(BaseNode):
    """
    The AgentNode is a LangGraph node that runs a LangChain agent
    with the specified node profile and optional shared context.

    The AgentNode takes a ConversationState as input, extracts any relevant context data,
    runs the agent with the user input, captures tool outputs, builds new messages and context,
    and returns an updated state dict.

    The AgentNode supports both synchronous and asynchronous execution,
    depending on the presence of async-only tools in the agent profile.

    Attributes:
        node_profile: The name of the node profile used to initialize the node.
        shared_context: The shared context used to initialize the node.
        profile_loader: The BaseProfileLoader instance used to load the node profile.
        profile_data: The loaded profile data.
        tools_loader: The ToolLoader instance used to load tools from the profile.
        tools: The loaded tools.
        is_async: Whether the node is asynchronous or not.
        agent_factory: The AgentFactory instance used to build the agent.
        agent_executor: The built agent executor.
        agent_runner: The AgentRunner instance used to run the agent.
    """

    def __init__(
        self,
        node_profile: Optional[str] = "weather_agent",
        shared_context: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        """
        In the LangGraph architecture, each node is a node in the graph and receives
        context from previous nodes via the ConversationState. The shared_context parameter
        allows initializing the node with context data.
        """
        self.node_profile = node_profile
        self.shared_context = shared_context or {}

        self.profile_loader = None
        self.profile_data = None
        self.tools_loader = None
        self.tools = []
        self.is_async = False
        self.agent_factory = None
        self.agent_executor = None
        self.agent_runner = None

        self._initialize()

    def _initialize(self):
        """
        Initialize the agent node by loading its configuration, tools, and execution components.

        This method sets up the necessary paths and loaders for the agent profile,
        retrieves the model configuration, loads the tools specified in the profile,
        and initializes the agent factory and executor. It also prepares the agent runner
        for executing the agent with the given shared context.

        Raises:
            Exception: If there is an error in loading configurations or initializing components.
        """
        self.profiles_path = os.path.join(BASE_DIR, "agents/profiles")

        self.profile_path = os.path.join(
            self.profiles_path, f"{self.node_profile}.yaml"
        )

        self.profile_loader = BaseProfileLoader(self.profile_path)
        self.profile_loader.load()

        model_config = self.profile_loader.get_model_config()

        self.tools_loader = ToolLoader(
            self.profile_loader.profile_data, self.node_profile
        )
        self.tools = self.tools_loader.load_tools()
        self.is_async = self.profile_loader.get_is_async()

        prompts = self.profile_loader.get_prompt_config()
        self.agent_factory = AgentFactory(model_config, self.tools, prompts)
        self.agent_executor = self.agent_factory.build()

        self.agent_runner = AgentRunner(self.agent_executor, self.shared_context)

    def process(self, state: ConversationState) -> Dict[str, Any]:
        """
        Process the LangGraph state synchronously and return an updated state dict.

        This method is called by LangGraph when executing the agent as a node in the graph.
        It takes the current ConversationState as input, extracts any relevant context data,
        runs the agent with the user input, captures tool outputs, builds new messages and context,
        and returns an updated state dict.

        Args:
            state: The current ConversationState

        Returns:
            A partial state update as a dict with the following keys:
                - messages: List of messages including the new message
                - context: Updated context including tool outputs
                - final_output: The final output of the agent (if this is the last node)
        """
        logger.info(
            f"Processing LangGraph state synchronously with agent {self.node_profile}"
        )

        try:
            # Extract user input from state
            user_input = state.user_input

            # Extract any relevant context from the state
            self.shared_context = state.context
            self.agent_runner.shared_context = self.shared_context
            history = [msg.to_dict() for msg in state.messages]

            # Run the agent and capture tool outputs
            output, tool_outputs = self.agent_runner.run(user_input, history)

            # Build new message
            new_message = Message(
                content=output,
                sender=self.node_profile.replace(".yaml", ""),
                role="assistant",
                metadata={"tool_outputs": tool_outputs},
            )

            # Build partial state update
            updated_state = {
                "messages": state.messages + [new_message],  # extend messages
                "context": {
                    **state.context,
                    "tools": {**state.context.get("tools", {}), **tool_outputs},
                },
                "final_output": output,  # If this is the last node, it will be used
            }

            logger.info(f"Returning updated state from {self.node_profile}")

            return updated_state

        except Exception as e:
            logger.error(f"Error processing LangGraph state synchronously: {str(e)}")
            error_message = {
                "content": f"Error in {self.node_profile}: {str(e)}",
                "sender": "error",
                "metadata": {"error": str(e)},
            }
            return {"messages": state.messages + [error_message]}

    async def aprocess(self, state: ConversationState) -> Dict[str, Any]:
        """
        Process the LangGraph state asynchronously and return an updated state dict.

        This method is called by LangGraph when executing the agent as an async node in the graph.
        It takes the current ConversationState as input, extracts any relevant context data,
        runs the agent asynchronously with the user input, captures tool outputs, builds new messages
        and context, and returns an updated state dict.

        Args:
            state: The current ConversationState

        Returns:
            A partial state update as a dict with the following keys:
                - messages: List of messages including the new message
                - context: Updated context including tool outputs
                - final_output: The final output of the agent (if this is the last node)
        """
        logger.info(
            f"Processing LangGraph state asynchronously with agent {self.node_profile}"
        )

        try:
            # Extract user input and context from state
            user_input = state.user_input
            self.shared_context = state.context
            self.agent_runner.shared_context = self.shared_context
            history = [msg.to_dict() for msg in state.messages]

            # Run the agent and capture tool outputs asynchronously
            output, tool_outputs = await self.agent_runner.arun(user_input, history)

            # Build new message
            msg = Message(
                content=output,
                sender=self.node_profile.replace(".yaml", ""),
                role="assistant",
                metadata={"tool_outputs": tool_outputs},
            )

            # Build partial state update
            updated_state = {
                "messages": state.messages + [msg],
                "context": {
                    **state.context,
                    "tools": {**state.context.get("tools", {}), **tool_outputs},
                },
                "final_output": output,
            }

            logger.info(f"Returning async updated state from {self.node_profile}")
            return updated_state

        except Exception as e:
            logger.error(f"Error processing LangGraph state asynchronously: {str(e)}")
            error_message = {
                "content": f"Error in {self.node_profile}: {str(e)}",
                "sender": "error",
                "metadata": {"error": str(e)},
            }
            return {"messages": state.messages + [error_message]}

    def get_langgraph_node(self) -> Callable[[ConversationState], Any]:
        """
        Return a callable node function compatible with LangGraph.

        This method returns either a synchronous or asynchronous function
        based on the node's is_async attribute, which comes from either:
        1. Explicit setting in the agent profile (is_async: true)
        2. Detection of async-only tools during _load_tools()

        Returns:
            A function that takes a ConversationState and returns an updated dict,
            either synchronously or asynchronously.
        """
        # Use the BaseNode implementation which handles the async/sync dispatch
        return super().get_langgraph_node()
