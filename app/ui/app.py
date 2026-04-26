"""
Edix Advisor Streamlit UI Application

This module implements the Streamlit-based user interface for the Edix Advisor application.
It provides a chat interface that connects to the FastAPI backend service to process
user queries using LLM agents with specialized tools.

Key components:
- Main application setup and configuration
- Chat interface with message history management
- Agent profile selection via tabs
- Communication with the FastAPI backend
- Custom styling and keyboard shortcuts

The UI supports multiple agent profiles loaded from configuration files, allowing
users to interact with different specialized agents. Each agent has access to
specific tools like location services and weather information.

Usage:
    Run this file directly to start the Streamlit application:
    ```
    streamlit run app/ui/app.py
    ```
"""

import streamlit as st
import requests
import os
import json
from typing import Dict, Any

from session_state import (
    initialize_session_state,
    add_message,
    get_messages,
    clear_chat_history,
)
from tabs import create_agent_tabs, load_agents

# Configuration
API_URL = "http://localhost:8000/api/v1/chat"
APP_TITLE = "Edix Advisor"


def load_css() -> None:
    """Load custom CSS from assets/style.css."""
    css_path = os.path.join(os.path.dirname(__file__), "assets", "style.css")
    with open(css_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


def load_js() -> None:
    """Load custom JavaScript from assets/keyboard.js."""
    js_path = os.path.join(os.path.dirname(__file__), "assets", "keyboard.js")
    with open(js_path) as f:
        st.markdown(f"<script>{f.read()}</script>", unsafe_allow_html=True)


def send_message(message: str, agent_name: str) -> Dict[str, Any]:
    """
    Send a message to the FastAPI backend.

    Args:
        message: The message to send
        agent_name: The agent name to use

    Returns:
        The response from the API
    """
    try:
        # Double-check that we're using the correct agent from session state
        current_agent = st.session_state.current_agent

        # If the passed agent_name doesn't match the current agent in session state,
        # use the one from session state as it's more up-to-date
        if agent_name != current_agent:
            print(
                f"WARNING: agent_name mismatch! Passed: {agent_name}, Current in session: {current_agent}"
            )
            print(f"Using current agent from session state: {current_agent}")
            agent_name = current_agent
        else:
            print(f"Agent name matches session state: {agent_name}")

        # Get chat history for the API request
        messages = get_messages(agent_name)

        # Format chat history for the API (remove metadata)
        chat_history = []
        for msg in messages:
            # Only include role and content in the API request
            chat_history.append({"role": msg["role"], "content": msg["content"]})

        # Prepare the request payload
        # The graph_name needs to be in the metadata field, not at the top level
        payload = {
            "message": message,
            "graph_name": agent_name,
            "chat_history": chat_history,
        }

        print(f"Sending API request with metadata.graph_name: {agent_name}")

        # Send the request to the API
        response = requests.post(API_URL, json=payload)
        response.raise_for_status()

        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Error communicating with the backend: {str(e)}")
        return {
            "reply": "Sorry, I'm having trouble connecting to the backend service. Please try again later."
        }


def display_chat_messages():
    """
    Display chat messages from the session state in a Streamlit container.

    This function retrieves messages from the session state and displays
    them in a container, with different styling for user and assistant roles.
    If the message is from the assistant and contains metadata, it also
    provides an expandable section to view the metadata.
    """
    messages = get_messages()

    # Create a container for messages
    chat_container = st.container()

    # Display messages in the container
    with chat_container:
        for message in messages:
            with st.chat_message(message["role"]):
                if message["role"] == "user":
                    st.markdown(message["content"])
                else:
                    formatted_json = json.dumps(message["content"], indent=4)
                    st.code(formatted_json, language=None)

                # Display metadata if available (for assistant messages)
                if message["role"] == "assistant" and "metadata" in message:
                    with st.expander("Response Metadata"):
                        st.json(message["metadata"])


def handle_user_input():
    """
    Handle user input from the chat input box.

    This function is called when the user submits a message in the chat input box.
    It adds the user message to the chat history, sends it to the API, and adds the
    assistant response to the chat history with metadata.
    """
    # Create a container for the chat input to ensure it's displayed
    input_container = st.container()

    # Place the chat input at the top
    with input_container:
        # Add a small space to ensure the input is visible
        st.write("")

        # Create the chat input
        prompt = st.chat_input("What would you like to know?")

        # Process the input if provided
        if prompt:
            # Add user message to chat history
            add_message("user", prompt)

            # Get the current agent name
            agent_name = st.session_state.current_agent
            print(f"[handle_user_input] Using agent_name: {agent_name}")
            print(f"[handle_user_input] Session state: {st.session_state}")

            # Send the message to the API
            with st.spinner("Thinking..."):
                response = send_message(prompt, agent_name)

            # Add assistant response to chat history with metadata
            metadata = response.get("metadata", None)
            add_message("assistant", response["reply"], metadata=metadata)

            # Rerun the app to update the display
            st.rerun()


def main():
    """
    Main application entry point.

    This function is the main entry point for the Streamlit application. It sets up
    the page configuration, loads custom CSS and JavaScript, initializes session state,
    and displays the app header and sidebar.
    """
    # Set page config
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Load custom CSS and JavaScript
    load_css()
    load_js()

    # Initialize session state
    initialize_session_state()

    # Display app header
    st.title(APP_TITLE)

    # Sidebar
    with st.sidebar:
        st.title("Settings")

        # Clear chat button
        if st.button("Clear Chat"):
            clear_chat_history()
            st.rerun()

    # Create tabs for agent profiles
    agents_names = load_agents()
    active_tab = create_agent_tabs(agents_names)

    # Display chat messages in the active tab
    with active_tab:
        display_chat_messages()

        # Chat input is global
        handle_user_input()


if __name__ == "__main__":
    main()
