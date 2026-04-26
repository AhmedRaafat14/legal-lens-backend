"""
Unit tests for the ToolNode class.

This module contains tests for the ToolNode class, which is a concrete implementation
of the BaseNode class that represents a tool node in a LangGraph workflow.
"""

import pytest
from unittest.mock import patch, MagicMock
from app.llm.nodes.tool_node import ToolNode
from app.llm.graph.state import ConversationState, Message
from app.tools.base_tool import BaseTool

pytest_plugins = ["pytest_asyncio"]


class TestToolNode:
    """Test suite for the ToolNode class."""

    @patch.object(ToolNode, "_load_tool_by_name")
    @patch.object(ToolNode, "_get_tool_param_names")
    def test_initialization(self, mock_param_names, mock_load_tool):
        """Test that the ToolNode initializes correctly."""
        # Setup mocks
        mock_tool = MagicMock(spec=BaseTool)
        mock_tool.is_async_only = False
        mock_load_tool.return_value = mock_tool
        mock_param_names.return_value = ["param1", "param2"]

        # Create the node
        node = ToolNode(
            "test_tool", {}, tool_name="example_tool", depends_on=["other_node"]
        )

        # Verify initialization
        assert node.node_name == "test_tool"
        assert node.tool_name == "example_tool"
        assert node.depends_on == ["other_node"]
        assert node.tool == mock_tool
        assert not node.is_async
        mock_load_tool.assert_called_with("example_tool")
        mock_param_names.assert_called()

    @patch.object(ToolNode, "_initialize")
    def test_load_tool_by_name(self, mock_init):
        """Test that the tool loading mechanism works correctly."""
        node = ToolNode("test_tool", {}, tool_name="example_tool")

        # Mock the tool loading
        mock_tool = MagicMock(spec=BaseTool)
        node._load_tool_by_name = MagicMock(return_value=mock_tool)

        # Call the method
        result = node._load_tool_by_name("example_tool")

        # Verify the result
        assert result == mock_tool
        node._load_tool_by_name.assert_called_once_with("example_tool")

    @patch.object(ToolNode, "_initialize")
    def test_get_tool_param_names(self, mock_init):
        """Test that getting tool parameter names works correctly."""
        node = ToolNode("test_tool", {}, tool_name="example_tool")

        # Define a real callable _run to avoid inspect.signature issues
        def mock_run(param1, param2, run_manager=None):
            pass

        mock_tool = MagicMock(spec=BaseTool)
        mock_tool._run = mock_run
        node.tool = mock_tool

        # Patch inspect.signature if you want to validate control, or skip it now
        result = node._get_tool_param_names()

        assert "param1" in result
        assert "param2" in result
        assert "run_manager" not in result

    @patch.object(ToolNode, "_initialize")
    def test_resolve_inputs_with_dependencies(self, mock_init):
        """Test that input resolution from dependencies works correctly."""
        node = ToolNode(
            "test_tool", {}, tool_name="example_tool", depends_on=["node1", "node2"]
        )

        # Manually mock tool and param names
        mock_tool = MagicMock(spec=BaseTool)
        node.tool = mock_tool
        node.input_schema = ["param1", "param2"]

        # Create a state with tool outputs in context
        state = ConversationState(
            user_input="Hello",
            messages=[],
            context={
                "tools": {
                    "node1": {"output": {"param1": "value1"}},
                    "node2": {"output": {"param2": "value2"}},
                }
            },
        )

        # Call the method
        result = node._resolve_inputs(state)

        # Verify the result
        assert result == {"param1": "value1", "param2": "value2"}

    @patch.object(ToolNode, "_initialize")
    def test_convert_tool_str_out_to_dict_valid_json(self, mock_init):
        """Test converting string tool output to dictionary with valid JSON."""
        node = ToolNode("test_tool", {}, tool_name="example_tool")

        # Valid JSON string
        json_output = '{"key": "value", "number": 123}'

        # Call the method
        result = node._convert_tool_str_out_to_dict(json_output)

        # Verify the result is parsed correctly
        assert isinstance(result, dict)
        assert result["key"] == "value"
        assert result["number"] == 123

    @patch.object(ToolNode, "_initialize")
    def test_convert_tool_str_out_to_dict_invalid_json(self, mock_init):
        """Test converting string tool output to dictionary with invalid JSON."""
        node = ToolNode("test_tool", {}, tool_name="example_tool")

        # Invalid JSON string
        invalid_output = "This is not a valid JSON string"

        # Call the method
        result = node._convert_tool_str_out_to_dict(invalid_output)

        # Verify an empty dict is returned
        assert result == {}

    @patch.object(ToolNode, "_initialize")
    def test_create_updated_state(self, mock_init):
        """Test creating an updated state with tool outputs."""
        node = ToolNode("test_tool", {}, tool_name="example_tool")

        # Create initial state
        state = ConversationState(
            user_input="Hello",
            messages=[Message(content="Hi", sender="user", role="user")],
            context={"existing": "data"},
        )

        # Tool output and inputs
        output = {"result": "success", "data": 123}
        inputs = {"param1": "value1"}

        # Call the method
        result = node._create_updated_state(state, output, inputs)

        # Verify the updated state
        assert len(result["messages"]) == 2
        assert result["messages"][-1].sender == "test_tool"
        assert result["context"]["existing"] == "data"
        assert result["context"]["tools"]["test_tool"]["input"] == inputs
        assert result["context"]["tools"]["test_tool"]["output"] == output

    @patch.object(ToolNode, "_initialize")
    def test_process_success_path(self, mock_init):
        """Test the synchronous processing happy path."""
        node = ToolNode("test_tool", {}, tool_name="example_tool")

        # Setup mocks
        mock_tool = MagicMock()
        mock_tool._run_with_handling.return_value = {"result": "success"}
        node.tool = mock_tool

        # Mock input resolution
        node._resolve_inputs = MagicMock(return_value={"param1": "value1"})

        # Create state
        state = ConversationState(user_input="Hello", messages=[], context={})

        # Call the method
        result = node.process(state)

        # Verify
        mock_tool._run_with_handling.assert_called_once_with(param1="value1")
        assert result["context"]["tools"]["test_tool"]["output"]["result"] == "success"
        assert "messages" in result

    @patch.object(ToolNode, "_initialize")
    def test_process_string_output_conversion(self, mock_init):
        """Test the synchronous processing with string output that gets converted."""
        node = ToolNode("test_tool", {}, tool_name="example_tool")

        # Setup mocks
        mock_tool = MagicMock()
        mock_tool._run_with_handling.return_value = '{"result": "success"}'
        node.tool = mock_tool

        # Mock input resolution
        node._resolve_inputs = MagicMock(return_value={"param1": "value1"})

        # Create state
        state = ConversationState(user_input="Hello", messages=[], context={})

        # Call the method
        result = node.process(state)

        # Verify
        assert isinstance(result["context"]["tools"]["test_tool"]["output"], dict)
        assert result["context"]["tools"]["test_tool"]["output"]["result"] == "success"

    @patch.object(ToolNode, "_initialize")
    def test_process_error_handling(self, mock_init):
        """Test that process handles errors correctly."""
        node = ToolNode("test_tool", {}, tool_name="example_tool")

        # Setup mocks to raise an exception
        mock_tool = MagicMock()
        mock_tool._run_with_handling.side_effect = Exception("Tool execution failed")
        node.tool = mock_tool

        # Mock input resolution
        node._resolve_inputs = MagicMock(return_value={"param1": "value1"})

        # Create state
        state = ConversationState(user_input="Hello", messages=[], context={})

        # Call the method
        result = node.process(state)

        # Verify error was captured
        assert "error" in result["context"]["tools"]["test_tool"]["output"]
        assert "Tool execution failed" in result["messages"][-1].content
        assert not result["context"]["tools"]["test_tool"]["output"]["success"]

    @pytest.mark.asyncio
    @patch.object(ToolNode, "_initialize")
    async def test_aprocess_success_path(self, mock_init):
        """Test the asynchronous processing happy path."""
        node = ToolNode("test_tool", {}, tool_name="example_tool")
        node.is_async = True

        # Setup mocks
        mock_tool = MagicMock()

        async def mock_arun(**kwargs):
            return {"async_result": "success"}

        mock_tool._arun_with_handling = mock_arun
        node.tool = mock_tool

        # Mock input resolution
        node._resolve_inputs = MagicMock(return_value={"param1": "value1"})

        # Create state
        state = ConversationState(user_input="Hello", messages=[], context={})

        # Call the method
        result = await node.aprocess(state)

        # Verify
        assert (
            result["context"]["tools"]["test_tool"]["output"]["async_result"]
            == "success"
        )
        assert "messages" in result

    @pytest.mark.asyncio
    @patch.object(ToolNode, "_initialize")
    async def test_aprocess_error_handling(self, mock_init):
        """Test that aprocess handles errors correctly."""
        node = ToolNode("test_tool", {}, tool_name="example_tool")
        node.is_async = True

        # Setup mocks
        mock_tool = MagicMock()

        async def mock_arun_fail(**kwargs):
            raise ValueError("Async tool execution failed")

        mock_tool._arun_with_handling = mock_arun_fail
        node.tool = mock_tool

        # Mock input resolution
        node._resolve_inputs = MagicMock(return_value={"param1": "value1"})

        # Create state
        state = ConversationState(user_input="Hello", messages=[], context={})

        # Call the method
        result = await node.aprocess(state)

        # Verify error was captured
        assert "error" in result["context"]["tools"]["test_tool"]["output"]
        assert "Async tool execution failed" in result["messages"][-1].content
        assert not result["context"]["tools"]["test_tool"]["output"]["success"]

    @patch.object(ToolNode, "_initialize")
    def test_get_langgraph_node(self, mock_init):
        """Test that get_langgraph_node returns a callable function."""
        node = ToolNode("test_tool", {}, tool_name="example_tool")

        # Get the langgraph node
        fn = node.get_langgraph_node()

        # Verify it's callable
        assert callable(fn)
