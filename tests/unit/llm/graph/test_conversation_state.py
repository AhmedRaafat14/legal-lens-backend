"""
Unit tests for the ConversationState class.

This module contains tests for the ConversationState class, which represents
a conversation between multiple agents.
"""

import pytest
from app.llm.graph.state import ConversationState, Message


class TestConversationState:
    """Test suite for the ConversationState class."""

    @pytest.fixture
    def empty_state(self):
        """Return an empty ConversationState."""
        return ConversationState()

    @pytest.fixture
    def populated_state(self):
        """Return a populated ConversationState with preloaded context and messages"""
        state = ConversationState(user_input="what is the weather?")
        state.context = {"tools": {"weather": {"temp": 24}}, "meta": {"retry": 1}}
        state.messages = [Message(content="Hi", sender="user", role="user")]
        return state

    def test_add_message(self, empty_state):
        """
        Test that add_message adds a message to the conversation history.

        This test verifies that the add_message method correctly adds a message to the conversation history.
        """
        empty_state.add_message(
            "Hi there",
            sender="agent1",
            role="assistant",
            recipient="agent2",
            metadata={"foo": "bar"},
        )

        assert len(empty_state.messages) == 1
        msg = empty_state.messages[0]
        assert isinstance(msg, Message)
        assert msg.content == "Hi there"
        assert msg.sender == "agent1"
        assert msg.role == "assistant"
        assert msg.recipient == "agent2"
        assert msg.metadata == {"foo": "bar"}

    def test_update_context_merge_true(self):
        """
        Test that update_context with merge=True merges old and new data.

        This test verifies that the update_context method correctly merges old and new data when merge=True.
        """
        state = ConversationState(context={"tools": {"existing": 1}})
        state.update_context("tools", {"new": 2}, merge=True)
        assert state.context == {"tools": {"existing": 1, "new": 2}}

    def test_update_context_merge_false(self):
        """
        Test that update_context with merge=False overwrites the context with new data.

        This test verifies that the update_context method correctly overwrites the context with new data when merge=False.
        """
        state = ConversationState(context={"tools": {"existing": 1}})
        state.update_context("tools", {"new": 2}, merge=False)
        assert state.context == {"tools": {"new": 2}}

    def test_update_nested_context(self, populated_state):
        """
        Test that update_context updates a nested context value.

        This test verifies that the update_context method correctly updates a nested context value.
        """
        populated_state.update_context(
            "tools", {"weather": {"humidity": 50}}, merge=True
        )
        tools_context = populated_state.get_context("tools")
        assert "humidity" in tools_context["weather"]
        assert tools_context["weather"]["temp"] == 24

    def test_get_context_full_namespace(self, populated_state):
        """
        Test that get_context with a full namespace returns the correct data.

        This test verifies that the get_context method correctly returns the data for a full namespace.
        """
        assert populated_state.get_context("tools") == {"weather": {"temp": 24}}

    def test_get_context_key(self, populated_state):
        """
        Test that get_context with a key returns the correct data.

        This test verifies that the get_context method correctly returns the data for a specific key.
        """
        assert populated_state.get_context("tools", key="weather") == {"temp": 24}

    def test_context_shallow_circular_reference(self, empty_state):
        """
        Test that update_context with a shallow circular reference doesn't raise an error.

        This test verifies that the update_context method correctly handles a shallow circular reference.
        """
        circular = {}
        circular["self"] = circular
        empty_state.update_context("circular", circular)
        assert "self" in empty_state.context["circular"]

    def test_get_context_key_missing_returns_default(self, populated_state):
        """
        Test that get_context with a key that doesn't exist returns the default value.

        This test verifies that the get_context method correctly returns the default value when the key doesn't exist.
        """
        assert (
            populated_state.get_context("tools", key="non_existing", default="fallback")
            == "fallback"
        )

    def test_get_context_namespace_missing(self, populated_state):
        """
        Test that get_context with a namespace that doesn't exist returns an empty dictionary.

        This test verifies that the get_context method correctly returns an empty dictionary when the namespace doesn't exist.
        """
        assert populated_state.get_context("non_existing") == {}

    def test_set_final_output(self, empty_state):
        """
        Test that set_final_output sets the final output correctly.

        This test verifies that the set_final_output method correctly sets the final output.
        """
        empty_state.set_final_output("I have finished")
        assert empty_state.final_output == "I have finished"

    def test_copy_state(self, populated_state):
        """
        Test that copy_state creates a copy of the state.

        This test verifies that the copy_state method correctly creates a copy of the state.
        """
        state_copy = populated_state.copy()
        assert state_copy == populated_state
        assert state_copy is not populated_state  # it is a different instance

    def test_from_partial_known_fields(self, empty_state):
        """
        Test that from_partial creates a state from a partial update dictionary.

        This test verifies that the from_partial method correctly creates a state from a partial update dictionary.
        """
        partial = {
            "user_input": "How is it today?",
            "final_output": "I have finished",
            "context": {"tools": {"existing": 1}},
        }
        state = empty_state.from_partial(partial)
        assert state.user_input == "How is it today?"
        assert state.final_output == "I have finished"
        assert state.get_context("tools", "existing") == 1

    def test_from_partial_ignores_unknown_fields(self, empty_state):
        """
        Test that from_partial ignores unknown fields.

        This test verifies that the from_partial method correctly ignores unknown fields.
        """
        state = empty_state.from_partial({"unknown": "value"})
        assert not hasattr(state, "unknown")
