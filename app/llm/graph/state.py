"""
ConversationState: Unified state schema for LangGraph execution.

Defines the shared state model used across all agents within a LangGraph workflow.
This schema ensures consistent structure for message passing, context tracking,
and result accumulation during multi-agent communication.

Core Fields:
- messages: List of messages exchanged between agents (structured as sender/recipient).
- user_input: The original user query.
- final_output: The final response intended for the user (optional).
- context: Arbitrary shared data (e.g., coordinates, extracted parameters, tool results).

Design Considerations:
- Extensible to support multiple parallel tools/agents by namespacing `context`.
- Can store intermediate tool results for future agents to consume.
- Enables retry tracking or debugging metadata if needed in future.
- Compatible with LangGraph's stateful execution model.

Typical Usage Patterns:
- Agents read from `state.context` and write new fields back to it.
- `final_output` is used by coordinator or root agent to collect results.
- `messages` can be used to track agent communication traces (optional).

Edge Cases to Handle:
- Unexpected missing fields -> handled by default_factory
- Circular references in context keys -> agent-level responsibility to manage
- We need to make sure when using it to update it with new data not overriding it.

Sample Flow:
1. User Input is received and stored in state.user_input
2. First agent (e.g., geocode_agent) processes the input
3. Agent stores results in state.context.tools.geocode_tool
4. Next agent (e.g., weather_agent) reads from state.context.tools.geocode_tool
5. Weather agent calls its tool with the coordinates
6. Weather agent stores results in state.context.tools.weather_tool
7. Final output is set in state.final_output
8. Response is returned to the user
"""

from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass, field, replace
from app.core.logger import get_logger

logger = get_logger(__name__)


@dataclass
class Message:
    """
    Represents a message exchanged between agents in a LangGraph workflow.

    Attributes:
        content (str): The content of the message.
        sender (str): The agent that sent the message.
        recipient (Optional[str]): The intended recipient agent.
        metadata (Dict[str, Any]): Additional metadata about the message.
    """

    content: str
    sender: str
    role: str
    recipient: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"sender": self.sender, "role": self.role, "content": self.content}


@dataclass
class ConversationState:
    """
    Represents the shared state of a LangGraph conversation, including the original user query,
    conversation history, and shared context.

    Attributes:
        user_input (str): The original user query.
        messages (List[Message]): A list of messages exchanged between agents.
        final_output (Optional[str]): The final response to be returned to the user.
        context (Dict[str, Any]): A dictionary of shared data, with each key representing a namespace.

    Functions:
        add_message(content: str, sender: str, role: str, recipient: Optional[str] = None,
                   metadata: Optional[Dict[str, Any]] = None) -> None
        update_context(namespace: str, data: Dict[str, Any], merge: bool = True) -> None
        get_context(namespace: str, key: Optional[str] = None,
                   default: Any = None) -> Union[Dict[str, Any], Any]
        set_final_output(output: str) -> None
    """

    user_input: str = ""
    messages: List[Message] = field(default_factory=list)
    final_output: Optional[str] = None
    context: Dict[str, Any] = field(default_factory=dict)

    def _deep_merge_dicts(self, original: dict, new: dict) -> dict:
        """
        Recursively merge two dictionaries.

        Args:
            original: Original dictionary
            new: New dictionary to merge into `original`

        Returns:
            A new dictionary with merged content
        """
        result = dict(original)
        for k, v in new.items():
            if isinstance(result.get(k), dict) and isinstance(v, dict):
                result[k] = self._deep_merge_dicts(result[k], v)
            else:
                result[k] = v
        return result

    def add_message(
        self,
        content: str,
        sender: str,
        role: str,
        recipient: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Add a new message to the conversation history.

        Args:
            content: The content of the message
            sender: The agent that sent the message
            role: The role of the sender (user or assistant)
            recipient: The intended recipient agent (optional)
            metadata: Additional metadata about the message (optional)
        """
        metadata = metadata or {}
        logger.debug(f"Adding message: {content} from {sender} ({role}) to {recipient}")
        self.messages.append(
            Message(
                content=content,
                sender=sender,
                role=role,
                recipient=recipient,
                metadata=metadata,
            )
        )

    def update_context(
        self, namespace: str, data: Dict[str, Any], merge: bool = True
    ) -> None:
        """
        Update the context with new data under a specific namespace.

        Args:
            namespace: The context namespace to update (e.g., 'tools', 'agent_name')
            data: The data to add to the context
            merge: If True, merge with existing data; if False, replace existing data
        """
        logger.debug(f"State Context: {self.context}")
        # If merging is requested and the namespace exists
        if merge and namespace in self.context:
            self.context[namespace] = self._deep_merge_dicts(
                self.context[namespace], data
            )
        else:
            # Otherwise, just set the data directly
            self.context[namespace] = data

    def get_context(
        self, namespace: str, key: Optional[str] = None, default: Any = None
    ) -> Union[Dict[str, Any], Any]:
        """
        Retrieve data from the context.

        Args:
            namespace: The context namespace to retrieve from
            key: Optional specific key within the namespace
            default: Default value to return if the key doesn't exist

        Returns:
            The requested data or the default value if not found
        """
        if namespace not in self.context:
            return default if key else {}

        if key is not None:
            return self.context[namespace].get(key, default)

        return self.context[namespace]

    def set_final_output(self, output: str) -> None:
        """
        Set the final output to be returned to the user.

        Args:
            output: The final response text
        """
        self.final_output = output

    def copy(self) -> "ConversationState":
        """
        Create a shallow copy of the ConversationState.

        Returns:
            A new ConversationState with the same data.
        """
        return replace(self)

    def get_tool_output(self, tool_name: str) -> Dict[str, Any]:
        """
        Retrieve the output of a specific tool from the context.

        Args:
            tool_name: The name of the tool to retrieve the output for

        Returns:
            The output of the specified tool, or an empty dictionary if the tool is not found
        """
        return self.get_context("tools", tool_name, default={})

    @classmethod
    def from_partial(cls, data: Dict[str, Any]) -> "ConversationState":
        """
        Create a new ConversationState by applying a partial update dictionary.
        Useful for LangGraph partial node returns.

        Args:
            data: A dict representing partial updates (e.g., {"final_output": "text"}).

        Returns:
            A new ConversationState with fields updated accordingly.
        """
        # Defensive copy for safety
        default_state = cls()
        for field_name, value in data.items():
            if hasattr(default_state, field_name):
                setattr(default_state, field_name, value)
            else:
                logger.warning(f"Unknown field {field_name} in partial state update.")
        return default_state
