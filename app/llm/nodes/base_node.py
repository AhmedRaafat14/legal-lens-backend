"""
BaseNode: Abstract base class for all nodes that can be added to a LangGraph workflow.

This module defines an abstract base class representing any executable node
that can be added to a LangGraph StateGraph. It standardizes the behavior
by requiring dual interface methods for both synchronous and asynchronous execution.

The BaseNode interface follows the dual interface pattern used by LangChain and LangGraph:
- process(): Synchronous processing of a ConversationState
- aprocess(): Asynchronous processing of a ConversationState
- get_langgraph_node(): Returns the appropriate callable for LangGraph integration

This structure allows LangGraph workflows to flexibly incorporate
different types of nodes while maintaining a consistent interface,
and supports both synchronous and asynchronous execution paths.

Examples of potential node types:
- Agent Node: Executes a full LLM-driven agent with tools (e.g., AgentNode).
- Human Approval Node: Pauses execution awaiting manual human input/approval.
- Tool Node: Executes a single tool or set of tools without full agent orchestration.
- Evaluation Node: Runs evaluation logic or health checks during a workflow.
- Branching/Router Node: Evaluates conditions and dynamically selects a path.

By enforcing a common interface, BaseNode ensures modularity, extensibility,
and consistency across multi-agent, multi-node LangGraph workflows.
"""

import re
import asyncio
from abc import ABC, abstractmethod
from langchain.schema.messages import AIMessage
from typing import Callable, Dict, Any, Type, Union, Awaitable, Optional

from app.llm.graph.state import ConversationState
from app.core.logger import get_logger
from app.llm.bedrock_client import BedrockClient

logger = get_logger(__name__)


class BaseNode(ABC):
    """
    Abstract base class for all nodes that can be added to a LangGraph.

    All nodes must implement both process() and aprocess() methods for
    synchronous and asynchronous execution, respectively. The get_langgraph_node()
    method returns the appropriate callable for LangGraph integration.

    Attributes:
        registry: Class registry mapping node_type strings to BaseNode subclasses
        is_async: Whether this node requires asynchronous execution
    """

    registry: Dict[str, Type["BaseNode"]] = {}
    is_async: bool = False

    def __init_subclass__(cls, **kwargs):
        """
        Automatically register subclasses by their snake_case name.

        This method is called when a class is subclassed. It registers
        the subclass in the BaseNode registry using a snake_case
        version of the class name, omitting the 'Node' suffix.
        For example, 'AgentNode' becomes 'agent' and 'HumanApprovalNode' becomes 'human_approval'.

        Args:
            **kwargs: Arbitrary keyword arguments passed to the subclass.
        """
        super().__init_subclass__(**kwargs)
        name = cls.__name__.replace("Node", "")
        # Break class name into words separated by underscores
        name = re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()
        BaseNode.registry[name] = cls

    @abstractmethod
    def process(self, state: ConversationState) -> Dict[str, Any]:
        """
        Process the conversation state synchronously.

        Args:
            state: The current conversation state

        Returns:
            A dictionary containing updates to the conversation state
        """
        pass

    @abstractmethod
    async def aprocess(self, state: ConversationState) -> Dict[str, Any]:
        """
        Process the conversation state asynchronously.

        Args:
            state: The current conversation state

        Returns:
            A dictionary containing updates to the conversation state
        """
        pass

    def get_langgraph_node(
        self,
    ) -> Callable[
        [ConversationState], Union[Dict[str, Any], Awaitable[Dict[str, Any]]]
    ]:
        """
        Return a callable node function compatible with LangGraph.

        This method returns either a synchronous or asynchronous function
        based on the node's is_async attribute.

        Returns:
            A function that takes a ConversationState and returns an updated dict,
            either synchronously or asynchronously.
        """
        if self.is_async:
            return self._get_async_node_function()
        return self._get_sync_node_function()

    def _get_sync_node_function(self) -> Callable[[ConversationState], Dict[str, Any]]:
        """
        Return a synchronous node function for LangGraph.

        Returns:
            A function that processes state synchronously
        """

        def node_func(state: ConversationState) -> Dict[str, Any]:
            logger.debug(f"Running {self.__class__.__name__} synchronously")
            updated_state = self.process(state)
            return updated_state

        return node_func

    def _get_async_node_function(
        self,
    ) -> Callable[[ConversationState], Awaitable[Dict[str, Any]]]:
        """
        Return an asynchronous node function for LangGraph.

        Returns:
            A function that processes state asynchronously
        """

        async def node_func(state: ConversationState) -> Dict[str, Any]:
            logger.debug(f"Running {self.__class__.__name__} asynchronously")
            updated_state = await self.aprocess(state)
            return updated_state

        return node_func
