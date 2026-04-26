"""
Session state management for the Streamlit UI.

This module provides functions to initialize and manage session state for the Streamlit UI.
It ensures that the following session state variables are initialized:
    - `messages`: A dictionary mapping agent names to message histories.
    - `current_agent`: The currently selected agent name. Defaults to "weather_assistant_graph".
    - `agent_names`: A list of available agent names. Defaults to ["weather_assistant_graph"].

The module provides functions for:
- Initializing session state variables
- Adding messages to chat history
- Retrieving messages for specific agent names
- Clearing chat history
- Setting the current active agent name

This session state management enables the application to maintain separate chat histories
for different agent names, allowing users to switch between specialized agents
while preserving conversation context.
"""

import streamlit as st
from typing import Dict, List, Any, Optional


def initialize_session_state():
    """
    Initialize session state variables if they don't exist.

    This function ensures that the following session state variables are initialized:
        - `messages`: A dictionary mapping agent names to message histories.
        - `current_agent`: The currently selected agent name. Defaults to "weather_assistant_graph".
        - `agent_names`: A list of available agent names. Defaults to ["weather_assistant_graph"].

    If the `messages` variable is initialized, it ensures that the current agent has a message history.
    """
    # Initialize messages for each agent
    if "messages" not in st.session_state:
        st.session_state.messages = {}

    # Initialize current agent
    if "current_agent" not in st.session_state:
        st.session_state.current_agent = "weather_assistant_graph"

    # Initialize available agents
    if "agents_names" not in st.session_state:
        st.session_state.agents_names = ["weather_assistant_graph"]

    # Ensure the current agent has a message history
    if st.session_state.current_agent not in st.session_state.messages:
        st.session_state.messages[st.session_state.current_agent] = []


def add_message(
    role: str,
    content: str,
    agent_name: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
):
    """
    Add a message to the chat history for the specified agent name.

    Args:
        role: The role of the message sender (user or assistant)
        content: The content of the message
        agent_name: The agent name to add the message to (defaults to current agent)
        metadata: Optional metadata to store with the message (for assistant messages)
    """
    agent_name = agent_name or st.session_state.current_agent

    # Ensure the agent name has a message history
    if agent_name not in st.session_state.messages:
        st.session_state.messages[agent_name] = []

    # Create message object
    message = {"role": role, "content": content}

    # Add metadata if provided
    if metadata:
        message["metadata"] = metadata

    # Add the message to the chat history
    st.session_state.messages[agent_name].append(message)


def get_messages(agent_name: Optional[str] = None) -> List[Dict[str, str]]:
    """
    Get the chat history for the specified agent name.

    Args:
        agent_name: The agent name to get messages for (defaults to current agent)

    Returns:
        The chat history for the specified agent name
    """
    agent_name = agent_name or st.session_state.current_agent

    # Ensure the agent name has a message history
    if agent_name not in st.session_state.messages:
        st.session_state.messages[agent_name] = []

    return st.session_state.messages[agent_name]


def clear_chat_history(agent_name: Optional[str] = None):
    """
    Clear the chat history for the specified agent name.

    Args:
        agent_name: The agent name to clear history for (defaults to current agent)
    """
    agent_name = agent_name or st.session_state.current_agent

    # Clear the chat history for the specified agent name
    st.session_state.messages[agent_name] = []
