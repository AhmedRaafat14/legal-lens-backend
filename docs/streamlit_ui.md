# Streamlit UI

The Legal Lens includes a Streamlit-based user interface that provides a modern, interactive chat experience for communicating with the LLM agent.

## Features

- **Multi-Agent Support**: Tabs interface for switching between different agents.
  - It assumes each graph you define in the `multi_agent_graph.yaml` is a different agent for a different tab.
- **Chat Interface**: Clean, responsive chat UI with proper message styling.
- **Session Management**: Persistent chat history for each agent profile.
- **Metadata Display**: Expandable sections showing processing details for each response.

## Architecture

The UI is built with a modular approach, separating concerns into different components:

### Components

1. **Main App (`app.py`)**:
   - Entry point for the Streamlit application
   - Handles the overall layout and orchestration
   - Manages communication with the FastAPI backend

2. **Session State Management (`session_state.py`)**:
   - Manages persistent state across Streamlit reruns.
   - Handles chat history for different agent.
   - Provides functions for adding/retrieving messages.

3. **Tab Management (`tabs.py`)**:
   - Creates and manages tabs for different agents.
   - Handles tab switching and state updates.
   - Formats agents names for display.

## Adding New Agent

The UI is designed to automatically detect and display new agent profiles without requiring code changes. When you add a new graph:

1. Create a new graph in the `multi_agent_graph.yaml` file.
2. The UI will automatically detect the new graph and add it as a new tab.
3. The tab name will be formatted for display (e.g., "weather_expert_graph" becomes "Weather Expert").

No UI code changes are required to support new agents. The system will:

- Automatically load all available agents.
- Create properly formatted tabs for each agent.
- Maintain separate chat histories for each agent.
- Handle switching between agents seamlessly.

## Technical Details

### Backend Communication

The UI communicates with the FastAPI backend using the `/api/v1/chat` endpoint. The communication flow is:

1. User enters a message in the chat input
2. UI sends a POST request to the backend with:
   - The user's message
   - The current agent name, which reflects the graph name to use.
   - The chat history for context
3. Backend processes the request and returns a response
4. UI displays the response and updates the chat history

### Session State

The UI maintains session state using Streamlit's `st.session_state` feature. The state includes:

- `messages`: Dictionary mapping agent names to their chat histories.
- `current_agent`: The currently selected agent name
- `agent_names`: List of available agent names

This allows the UI to maintain separate chat histories for each agent and persist them across page reloads.
