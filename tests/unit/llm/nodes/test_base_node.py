"""
Unit tests for the BaseNode class.

This module contains tests for the BaseNode class, which is the abstract base class
for all nodes that can be added to a LangGraph workflow.
"""

import pytest

from app.llm.nodes.base_node import BaseNode
from app.llm.graph.state import ConversationState


class TestBaseNode:
    """Test suite for the BaseNode class."""

    def test_registry(self):
        """Test that node subclasses are correctly registered in the registry."""

        # Create a test subclass
        class TestNode(BaseNode):
            def process(self, state):
                return {"messages": state.messages}

            async def aprocess(self, state):
                return {"messages": state.messages}

            def get_langgraph_node(self):
                return lambda state: {"messages": state.messages}

        # Check that it was added to the registry with the correct name
        assert "test" in BaseNode.registry
        assert BaseNode.registry["test"] == TestNode

    def test_registry_naming_convention(self):
        """Test that the naming convention for registry entries is correct."""

        # Create test subclasses with different naming patterns
        class SimpleNode(BaseNode):
            def process(self, state):
                return {"messages": state.messages}

            async def aprocess(self, state):
                return {"messages": state.messages}

            def get_langgraph_node(self):
                return lambda state: {"messages": state.messages}

        class ComplexAgentNode(BaseNode):
            def process(self, state):
                return {"messages": state.messages}

            async def aprocess(self, state):
                return {"messages": state.messages}

            def get_langgraph_node(self):
                return lambda state: {"messages": state.messages}

        # Check that the naming convention is applied correctly
        assert "simple" in BaseNode.registry
        assert "complex_agent" in BaseNode.registry
        assert BaseNode.registry["simple"] == SimpleNode
        assert BaseNode.registry["complex_agent"] == ComplexAgentNode

    def test_abstract_method_implementation(self):
        """Test that subclasses must implement the abstract method."""
        # Attempting to instantiate BaseNode directly should raise TypeError
        with pytest.raises(TypeError):
            BaseNode()

        # Create a concrete subclass
        class ConcreteNode(BaseNode):
            def process(self, state):
                return {"messages": state.messages}

            async def aprocess(self, state):
                return {"messages": state.messages}

            def get_langgraph_node(self):
                return lambda state: {"messages": state.messages}

        # Should be able to instantiate the concrete subclass
        node = ConcreteNode()
        assert callable(node.get_langgraph_node())

    def test_langgraph_node_function(self):
        """Test that the langgraph node function works correctly."""

        # Create a concrete subclass with a simple implementation
        class TestNode(BaseNode):
            def process(self, state):
                return {
                    "messages": state.messages
                    + [{"content": "Test", "sender": "test"}],
                    "final_output": "Test output",
                }

            async def aprocess(self, state):
                return {
                    "messages": state.messages
                    + [{"content": "Test", "sender": "test"}],
                    "final_output": "Test output",
                }

            def get_langgraph_node(self):
                def node_func(state):
                    return {
                        "messages": state.messages
                        + [{"content": "Test", "sender": "test"}],
                        "final_output": "Test output",
                    }

                return node_func

        # Create a node and get its langgraph function
        node = TestNode()
        node_func = node.get_langgraph_node()

        # Create a test state
        state = ConversationState(
            user_input="Test input",
            messages=[{"content": "Hello", "sender": "user"}],
            context={},
        )

        # Call the node function
        result = node_func(state)

        # Check the result
        assert len(result["messages"]) == 2
        assert result["messages"][1]["content"] == "Test"
        assert result["messages"][1]["sender"] == "test"
        assert result["final_output"] == "Test output"
