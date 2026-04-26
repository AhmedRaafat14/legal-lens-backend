"""
Routing Conditions for LangGraph edge control.

This module defines condition functions used to determine when a message or flow
should be routed from one agent node to another in a LangGraph workflow.

Key Design Points:
- Each condition must be a function accepting a `ConversationState` object and returning a `bool`.
- The condition functions are referenced by name in the graph config (`condition: "needs_location_info"`).
- Conditions can be simple (always true), context-aware, or dynamically imported from other modules.

Templates:
- `always`: Always return `True` (default sequential behavior).
- `needs_location_info`: Check if location coordinates are missing.
- `missing_tool_result`: Check if a specific tool's result is absent from the state.

Usage Scenarios:
- At early phases, we have simple linear flows using the `always` condition.
- As logic becomes more complex, we can add conditional routing without changing graph logic.

Future-Proofing:
- Can extend to support parameterized conditions (e.g. `{"name": "needs_key", "parameters": {"key": "location"}}`)
- Supports dynamic condition loading via reflection (see GraphLoader `_load_condition()`)

Edge Cases to Watch For:
- Typos in condition names in YAML → should raise clearly traceable errors
- Conflicts with reserved keywords or internal LangGraph routing → avoid generic names
"""

from app.llm.graph.state import ConversationState


def always(state: ConversationState) -> bool:
    """
    This is an Example function of how a condition function should look like.

    Default condition that always returns True.

    This is the simplest routing condition for sequential flows where
    we always want to proceed to the next node in the graph.

    Args:
        state: The current conversation state

    Returns:
        True in all cases
    """
    return True
