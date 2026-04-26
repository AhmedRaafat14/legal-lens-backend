"""
GraphLoader: Load and build LangGraph workflows dynamically from configuration.

This module handles the construction of LangGraph-based workflows for multi-agent
execution scenarios. It supports:

- Reading a centralized graph config (YAML) that defines nodes and edges (routing logic)
- Dynamically instantiating nodes using `BaseNode` registry
- Loading routing condition functions via reflection from a `conditions.py` module
- Supporting fallback/default routing logic when conditions are not provided
- Compiling a LangGraph StateGraph ready for execution

Responsibilities:
- Parse centralized agent_profiles/multi_agent_graph.yaml to construct the graph
- Create LangGraph-compatible nodes based on profile references
- Add routing edges using condition functions when specified
- Provide compatibility with both simple sequential flows and advanced branching logic
- Enable future extension with async tools, parallel flows, or broadcast messaging

The module works closely with ConversationState to maintain shared context between
nodes, allowing for seamless data passing in the multi-agent workflow.
"""

import os
from langgraph.utils.runnable import is_async_callable
import yaml
import inspect
from typing import Dict, Any, Callable, Optional, List

from langgraph.graph import StateGraph
from langgraph.constants import END

from app.llm.nodes.base_node import BaseNode
from app.llm.graph.state import ConversationState
from app.llm.graph import conditions
from app.llm.graph.conditions import always
from app.core.logger import get_logger

logger = get_logger(__name__)


class GraphLoader:
    """
    A GraphLoader is responsible for loading a graph configuration from a YAML file,
    instantiating nodes using `BaseNode`, and compiling a LangGraph StateGraph
    ready for execution.

    Attributes:
        graph_name (str): The name of the specific graph to load from the configuration.
        graph_config_file (str): The name of the file containing all graph configurations.
        graph_config_path (str): The path to the graph configuration file.
        graph_config (Dict[str, Any]): The loaded graph configuration.
        nodes (Dict[str, BaseNode]): A dictionary of loaded nodes.
        graph (Optional[StateGraph]): The compiled LangGraph StateGraph.
    """

    def __init__(
        self,
        graph_name: str = "contract_analysis_graph",
        graph_config_file: str = "multi_agent_graph.yaml",
    ):
        """
        Initialize a GraphLoader with a specific graph from the configuration.

        Args:
            graph_name: The name of the specific graph to load from the configuration.
            graph_config_file: The name of the file containing all graph configurations.
        """
        self.graph_name = graph_name
        self.graph_config_file = graph_config_file
        self.graph_config_path = os.path.join(
            os.getenv("AGENTS_PROFILES_DIR", "app/agents"), graph_config_file
        )
        self.graph_config = self._load_graph_config()
        self.node_registry: Dict[str, BaseNode] = {}
        self.graph = None
        self.is_async = False

    ########################
    # === Config Loading ===
    ########################

    def _load_graph_config(self) -> Dict[str, Any]:
        """
        Load the graph configuration from the YAML file.

        Returns:
            The loaded graph configuration as a dictionary.

        Raises:
            Exception: If there is an error loading the configuration.
        """
        try:
            logger.debug(f"Loading graph configuration from {self.graph_config_path}")

            # Check if the file exists
            if not os.path.exists(self.graph_config_path):
                logger.error(
                    f"Graph configuration file not found: {self.graph_config_path}"
                )
                raise FileNotFoundError(
                    f"Graph configuration file not found: {self.graph_config_path}"
                )

            with open(self.graph_config_path, "r") as f:
                all_configs = yaml.safe_load(f)

                # Check if the file has the expected structure
                if "graphs" not in all_configs:
                    logger.error(
                        f"No 'graphs' section found in {self.graph_config_path}"
                    )
                    raise ValueError(
                        f"No 'graphs' section found in {self.graph_config_path}"
                    )

                # Check if the requested graph exists
                if self.graph_name not in all_configs["graphs"]:
                    available_graphs = list(all_configs["graphs"].keys())
                    logger.error(
                        f"Graph '{self.graph_name}' not found in configuration. Available graphs: {available_graphs}"
                    )
                    raise ValueError(
                        f"Graph '{self.graph_name}' not found in configuration. Available: {available_graphs}"
                    )

                # Extract the specific graph configuration
                config = all_configs["graphs"][self.graph_name]
                logger.info(f"Loaded graph configuration for '{self.graph_name}'")
                logger.debug(f"Loaded graph configuration: {config}")
                return config
        except Exception as e:
            logger.error(f"Error loading graph configuration: {str(e)}")
            raise

    def _load_condition(
        self, condition_name: str
    ) -> Callable[[ConversationState], bool]:
        """
        Load a routing condition function by name.

        Args:
            condition_name: The name of the condition function to load.

        Returns:
            The loaded condition function.

        Raises:
            ValueError: If the condition function cannot be found or is invalid.
        """
        try:
            # Check if the condition exists in the conditions module
            if hasattr(conditions, condition_name):
                condition_func = getattr(conditions, condition_name)
                # Check if the condition is a callable function with one parameter
                if (
                    callable(condition_func)
                    and len(inspect.signature(condition_func).parameters) == 1
                ):
                    logger.info(f"Loaded condition function '{condition_name}'")
                    return condition_func

            logger.error(f"Condition function '{condition_name}' not found or invalid")
            raise ValueError(
                f"Condition function '{condition_name}' not found or invalid"
            )
        except Exception as e:
            logger.error(
                f"Error loading condition '{condition_name}': {str(e)}, Using fallback 'always'"
            )
            return always

    def _create_node(
        self, node_profile: str, node_type: str, init_args: dict
    ) -> Callable:
        """
        Create a LangGraph-compatible node function for a node.

        The created node function will:
        1. Extract input from the conversation state
        2. Run the node with the input (synchronously or asynchronously)
        3. Return a state update

        This method also detects if any node is async and updates the graph's is_async flag accordingly.

        Args:
            node_profile: The name of the node profile to use.
            node_type: The type of the node.

        Returns:
            A LangGraph-compatible node function that takes a ConversationState and returns a dict.
        """
        try:
            # Get the node class from the registry
            logger.debug(f"Registry: {BaseNode.registry.values()}")
            logger.info(
                f"Creating node for profile '{node_profile}' with type '{node_type}'"
            )
            node_class = BaseNode.registry.get(node_type.lower())
            if not node_class:
                raise ValueError(f"Node type '{node_type}' not found")

            # Create node instance
            node_instance = node_class(node_profile, {}, **init_args)
            self.node_registry[node_profile] = node_instance

            # Get the node function (this will be either sync or async depending on the node's is_async flag)
            node_func = node_instance.get_langgraph_node()

            # Check if this node is async and update graph flag
            if node_instance.is_async or is_async_callable(node_func):
                logger.info(
                    f"Node {node_profile} is async, setting graph to async mode"
                )
                self.is_async = True

            return node_func

        except Exception as e:
            logger.error(
                f"Error creating graph node for profile '{node_profile}': {str(e)}"
            )
            raise ValueError(
                f"Failed to create graph node for profile '{node_profile}'"
            )

    def _add_nodes(self, graph_builder: StateGraph, nodes: list) -> None:
        """
        Add nodes to the graph builder.

        Args:
            graph_builder: The StateGraph builder instance
            nodes: List of node names to add
        """
        logger.debug(f"Adding nodes to graph: {nodes}")
        for node in nodes:
            node_name = node.get("name")
            if not node_name:
                logger.error(f"Node has no name attribute: {node}")
                raise ValueError(f"Node has no name attribute: {node}")
            node_type = node.get("type", "agent")
            node_extra_args = node.get("init_args", {})
            fn = self._create_node(node_name, node_type, node_extra_args)
            graph_builder.add_node(node_name, fn)

            if is_async_callable(fn):
                logger.info(f"Node {node_name} is async.")
                self.is_async = True

    ########################
    # ===     Edges     ===
    ########################

    def _add_edges(self, graph_builder: StateGraph, edges: list) -> None:
        """
        Add edges to the graph builder.

        Args:
            graph_builder: The StateGraph builder instance
            edges: List of edge configuration dictionaries
        """
        logger.info("Adding edges to graph")
        for edge in edges:
            source = edge.get("source")
            target = edge.get("target")
            fallback_node = edge.get("fallback", END)
            condition_name = edge.get("condition")

            if not source:
                logger.warning(f"Edge missing source: {edge}")
                continue

            # If target is missing, assume it's an edge to END
            if not target:
                logger.debug(f"Edge missing target, assuming END: {edge}")
                target = END

            if condition_name:
                condition_func = self._load_condition(condition_name)
                graph_builder.add_conditional_edges(
                    source,
                    lambda state, condition=condition_func: condition(state),
                    {
                        True: target,
                        False: fallback_node,
                    },
                )
            else:
                # No condition specified, use unconditional edge
                graph_builder.add_edge(source, target)

    def _add_sequential_edges(self, graph_builder: StateGraph, nodes: list) -> None:
        """
        Add sequential edges between nodes.

        Args:
            graph_builder: The StateGraph builder instance
            nodes: List of node names to connect sequentially
        """
        logger.info("No edges specified, creating sequential flow")
        for i in range(len(nodes) - 1):
            graph_builder.add_edge(nodes[i], nodes[i + 1])
        # Add edge from last node to END
        graph_builder.add_edge(nodes[-1], END)

    ##########################
    # ===    Build Graph   ===
    ##########################

    def build_graph(self) -> StateGraph:
        """
        Build and compile the LangGraph StateGraph based on the loaded configuration.

        Returns:
            A compiled LangGraph StateGraph ready for execution.

        Raises:
            ValueError: If the graph cannot be built due to missing or invalid configuration.
        """
        try:
            # Create a new StateGraph with ConversationState
            graph_builder = StateGraph(ConversationState)

            # Add nodes from the configuration
            nodes = self.graph_config.get("nodes", {})
            if not nodes:
                raise ValueError("No nodes specified in graph configuration")

            # Add nodes to the graph
            self._add_nodes(graph_builder, nodes)

            # Add edges from the configuration
            edges = self.graph_config.get("edges", [])
            if not edges:
                # If no edges are specified, create a linear flow
                self._add_sequential_edges(graph_builder, nodes)
            else:
                # Add configured edges
                self._add_edges(graph_builder, edges)

            # Set the entry point to the first node
            graph_builder.set_entry_point(list(nodes)[0].get("name"))

            # Compile the graph
            self.graph = graph_builder.compile()

            return self.graph
        except Exception as e:
            logger.error(f"Error building graph: {str(e)}")
            raise

    ##########################
    # ===    Run Graph     ===
    ##########################

    def run(
        self, user_input: str, chat_history: Optional[List[Dict[str, str]]] = None
    ) -> ConversationState:
        """
        Run the compiled graph with the provided user input and optional chat history.

        Args:
            user_input: The user input to process.
            chat_history: Optional chat history to provide conversation context.
                          Expected format: [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi there"}]

        Returns:
            The final output from the graph execution.

        Raises:
            ValueError: If the graph has not been built yet.
        """
        if not self.graph:
            raise ValueError("Graph has not been built yet. Call build_graph() first.")

        try:
            # Create initial state with user input
            initial_state = ConversationState(user_input=user_input)

            # Populate messages from chat history if provided
            if chat_history:
                logger.info(
                    f"Incorporating chat history with {len(chat_history)} messages"
                )
                for message in chat_history:
                    sender = message.get("role", "")
                    content = message.get("content", "")
                    # Convert standard chat roles to appropriate sender values
                    role = "user" if sender == "user" else "assistant"
                    initial_state.add_message(content=content, sender=sender, role=role)

            # Run the graph
            result_dict = self.graph.invoke(initial_state)

            logger.debug(f"Result used for final state: {result_dict}")

            # Apply partial update to ConversationState
            final_state = initial_state.copy().from_partial(result_dict)

            return final_state
        except Exception as e:
            logger.error(f"Error running graph: {str(e)}")
            raise

    async def arun(
        self, user_input: str, chat_history: Optional[List[Dict[str, str]]] = None
    ) -> ConversationState:
        """
        Asynchronously run the compiled LangGraph graph.

        Args:
            user_input: The user input to process.
            chat_history: Optional chat history to provide conversation context.
                          Expected format: [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi there"}]

        Returns:
            The final output from the graph execution.
        """
        if not self.graph:
            raise ValueError("Graph has not been built yet. Call build_graph() first.")

        try:
            # Create initial state with user input
            initial_state = ConversationState(user_input=user_input)

            # Populate messages from chat history if provided
            if chat_history:
                logger.info(
                    f"Incorporating chat history with {len(chat_history)} messages"
                )
                for message in chat_history:
                    sender = message.get("role", "")
                    content = message.get("content", "")
                    # Convert standard chat roles to appropriate sender values
                    role = "user" if sender == "user" else "assistant"
                    initial_state.add_message(content=content, sender=sender, role=role)

            result_dict = await self.graph.ainvoke(initial_state)

            logger.debug(f"Result used for final state: {result_dict}")

            final_state = initial_state.copy().from_partial(result_dict)
            return final_state
        except Exception as e:
            logger.error(f"Error running async graph: {str(e)}")
            raise
