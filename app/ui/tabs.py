"""
Tab management for the Streamlit UI.

This module provides functionality for creating and managing tabs in the Streamlit UI
for different agent profiles. It allows users to switch between different specialized
agents while maintaining separate chat histories for each.

Responsibilities:
- Create and manage tabs for different agent profiles
- Handle tab selection and switching
- Update session state when tabs are changed
- Format agent profile names for display
- Load available agent profiles

The tab system integrates with the session state management to ensure that
the current agent is properly updated when switching tabs, and that each
agent maintains its own conversation history.
"""

import streamlit as st
import yaml
from pathlib import Path
from typing import List


def format_agent_name(agent_name: str) -> str:
    """
    Format an agent name for display in the UI.

    Args:
        agent_name: The raw agent name

    Returns:
        Formatted agent name with proper capitalization
    """
    # Capitalize the agent name and replace underscores with spaces
    return agent_name.replace("_", " ").title().replace(" Graph", "")


def create_agent_tabs(agents_names: List[str]) -> st.container:
    """
    Create agent selector using a dropdown menu and return a container for content.

    Args:
        agents_names: List of agent names to create selectors for

    Returns:
        A container for the selected agent's content
    """
    if not agents_names:
        st.warning("No agents available.")
        return st.container()

    # Format agent names for display
    display_names = [format_agent_name(name) for name in agents_names]
    name_to_index = {name: i for i, name in enumerate(display_names)}

    # Initialize session state for agent selection if not present
    if "selected_tab_index" not in st.session_state:
        # Default to the index of the current agent, or 0 if not found
        try:
            default_index = agents_names.index(st.session_state.current_agent)
        except ValueError:
            default_index = 0
            st.session_state.current_agent = agents_names[0]

        st.session_state.selected_tab_index = default_index

    # Create a dropdown that acts as the agent selector
    selected_display_name = st.selectbox(
        "Select Agent",
        options=display_names,
        index=st.session_state.selected_tab_index,
        key="agent_selector",
    )

    # Get the index of the selected agent
    selected_index = name_to_index[selected_display_name]

    # If the selected agent has changed
    if selected_index != st.session_state.selected_tab_index:
        # Update the session state
        st.session_state.selected_tab_index = selected_index
        st.session_state.current_agent = agents_names[selected_index]
        print(f"✅ Agent changed to: {agents_names[selected_index]}")
        st.rerun()

    # Create a container for the selected agent's content
    content_container = st.container()

    # Return the content container
    return content_container


def load_agents() -> List[str]:
    """
    Load available graph names from multi_agent_graph.yaml.

    Returns:
        List of available graph names
    """
    try:
        # Determine the path to the multi_agent_graph.yaml file
        app_dir = Path(__file__).parent.parent
        graph_file = app_dir / "agents" / "multi_agent_graph.yaml"

        # Load the graph configuration
        with open(graph_file, "r") as f:
            graph_config = yaml.safe_load(f)

        # Extract graph names
        graph_names = list(graph_config.get("graphs", {}).keys())

        # Print graph names for debugging
        print("Available graph names:", graph_names)

        # Update session state with available graph names
        st.session_state.agents_names = graph_names

        # Print current agent for debugging
        print("Current agent:", st.session_state.current_agent)

        # If current agent is not in the list, set it to the first one
        if st.session_state.current_agent not in graph_names and graph_names:
            st.session_state.current_agent = graph_names[0]
            print("Updated current agent to:", st.session_state.current_agent)

        return graph_names
    except Exception as e:
        st.error(f"Error loading multi-agent graphs: {str(e)}")
        # Fall back to default
        return ["weather_assistant_graph"]
