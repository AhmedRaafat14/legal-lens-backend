"""
Unit tests for the ToolLoader class.

This module contains tests for the ToolLoader class, which is responsible
for importing, instantiating, and managing tools defined in agent profiles.
"""

import pytest
from unittest.mock import patch, MagicMock
from app.llm.nodes.agent_node import ToolLoader
from langchain.tools import BaseTool


class TestToolLoader:
    """Test suite for the ToolLoader class."""

    def test_init(self):
        """Test that initialization sets up the object correctly."""
        profile = {"tools": [{"name": "tool1"}, {"name": "tool2"}]}
        profile_name = "test_profile"

        loader = ToolLoader(profile, profile_name)

        assert loader.profile == profile
        assert loader.profile_name == profile_name
        assert loader.tools == []

    @patch.object(ToolLoader, "_import_tool_class")
    def test_load_tool_from_dict_simple_tool(self, mock_import):
        """Test loading a simple tool by name only."""
        # Setup a mock for the imported tool
        mock_tool = MagicMock(spec=BaseTool)
        mock_import.return_value = mock_tool

        loader = ToolLoader({"tools": []}, "test_profile")
        config = {"name": "test_tool"}

        result = loader._load_tool_from_dict(config)

        mock_import.assert_called_once_with("test_tool", "TestToolTool")
        assert result == mock_tool

    @patch.object(ToolLoader, "_import_tool_class")
    def test_load_tool_from_dict_with_module_and_class(self, mock_import):
        """Test loading a tool with explicit module path and class name."""
        mock_tool = MagicMock(spec=BaseTool)
        mock_import.return_value = mock_tool

        loader = ToolLoader({"tools": []}, "test_profile")
        config = {
            "name": "custom_tool",
            "module": "custom.path.tool_module",
            "class": "CustomToolClass",
        }

        result = loader._load_tool_from_dict(config)

        mock_import.assert_called_once_with(
            "custom.path.tool_module", "CustomToolClass"
        )
        assert result == mock_tool

    @patch.object(ToolLoader, "_import_tool_class")
    def test_load_tool_from_dict_with_error(self, mock_import):
        """Test handling an error when loading a tool."""
        mock_import.side_effect = ImportError("Module not found")

        loader = ToolLoader({"tools": []}, "test_profile")
        config = {"name": "error_tool"}

        with pytest.raises(ValueError, match="Invalid tool configuration"):
            loader._load_tool_from_dict(config)

    @patch.object(ToolLoader, "_load_tool_from_dict")
    def test_load_tools_with_no_dependencies(self, mock_load_tool):
        """Test loading tools with no dependencies."""
        tool1 = MagicMock(spec=BaseTool)
        tool1.name = "tool1"
        tool2 = MagicMock(spec=BaseTool)
        tool2.name = "tool2"

        mock_load_tool.side_effect = [tool1, tool2]

        profile = {"tools": [{"name": "tool1"}, {"name": "tool2"}]}

        loader = ToolLoader(profile, "test_profile")
        tools = loader.load_tools()

        assert len(tools) == 2
        assert tools[0] == tool1
        assert tools[1] == tool2

    @patch.object(ToolLoader, "_load_tool_from_dict")
    def test_load_tools_with_dependencies(self, mock_load_tool):
        """Test loading tools with dependencies in the correct order."""
        tool1 = MagicMock(spec=BaseTool)
        tool1.name = "tool1"
        tool2 = MagicMock(spec=BaseTool)
        tool2.name = "tool2"
        tool3 = MagicMock(spec=BaseTool)
        tool3.name = "tool3"

        mock_load_tool.side_effect = [tool1, tool2, tool3]

        profile = {
            "tools": [
                {"name": "tool1"},
                {"name": "tool2", "depends_on": ["tool1"]},
                {"name": "tool3", "depends_on": ["tool2"]},
            ]
        }

        loader = ToolLoader(profile, "test_profile")
        tools = loader.load_tools()

        # Tools should be in dependency order
        assert len(tools) == 3
        assert tools[0] == tool1
        assert tools[1] == tool2
        assert tools[2] == tool3

    @patch.object(ToolLoader, "_load_tool_from_dict")
    def test_load_tools_with_circular_dependencies(self, mock_load_tool):
        """Test that circular dependencies are detected and raise ValueError."""
        profile = {
            "tools": [
                {"name": "tool1", "depends_on": ["tool3"]},
                {"name": "tool2", "depends_on": ["tool1"]},
                {"name": "tool3", "depends_on": ["tool2"]},
            ]
        }

        loader = ToolLoader(profile, "test_profile")

        with pytest.raises(ValueError, match="Circular dependency detected"):
            loader.load_tools()

    @patch("importlib.import_module")
    def test_import_tool_class_success(self, mock_import_module):
        """Test successfully importing a tool class."""
        # Create mock module and tool
        mock_module = MagicMock()
        mock_import_module.return_value = mock_module

        mock_tool_class = MagicMock()
        mock_tool_instance = MagicMock(spec=BaseTool)
        # Add the required 'name' attribute that BaseTool needs
        mock_tool_instance.name = "test_tool"
        mock_tool_class.return_value = mock_tool_instance

        # Set up the mock module to have our tool class
        mock_module.TestTool = mock_tool_class

        loader = ToolLoader({"tools": []}, "test_profile")
        result = loader._import_tool_class("app.tools.test_tool", "TestTool")

        mock_import_module.assert_called_once_with("app.tools.test_tool")
        assert result == mock_tool_instance

    @patch(
        "importlib.import_module",
        side_effect=ImportError("No module named 'app.tools.missing_tool'"),
    )
    def test_import_tool_class_module_not_found(self, mock_import_module):
        """Test handling a module that cannot be found."""
        loader = ToolLoader({"tools": []}, "test_profile")

        with pytest.raises(ImportError, match="Could not import tool module"):
            loader._import_tool_class("app.tools.missing_tool", "TestTool")

    @patch("importlib.import_module")
    @patch("app.llm.nodes.agent_node.logger")
    def test_import_tool_class_missing_class_from_module(
        self, mock_logger, mock_import_module
    ):
        """Test handling a module that exists but doesn't have the requested tool class."""
        # Create a mock module with specific attributes but NOT the requested class
        mock_module = MagicMock(spec=["ExistingClass"])

        # Ensure the mock module doesn't have the MissingClass attribute
        # spec=['ExistingClass'] ensures only that attribute exists
        assert not hasattr(mock_module, "MissingClass")

        mock_import_module.return_value = mock_module

        loader = ToolLoader({"tools": []}, "test_profile")

        # The initial ValueError gets caught and re-raised with a different message in the implementation
        with pytest.raises(
            ValueError, match="Invalid tool class: MissingClass in app.tools.test_tool"
        ):
            loader._import_tool_class("app.tools.test_tool", "MissingClass")

        # Verify that the specific error path was taken by checking that the appropriate error was logged
        mock_logger.error.assert_any_call(
            "No tool class named MissingClass found in app.tools.test_tool"
        )

    @patch("importlib.import_module")
    @patch("app.llm.nodes.agent_node.logger")
    def test_import_tool_class_not_a_tool(self, mock_logger, mock_import_module):
        """Test handling a class that is not a BaseTool subclass."""
        # Create a mock tool instance that doesn't inherit from BaseTool
        mock_tool_instance = MagicMock()
        mock_tool_instance.name = "InvalidTool"

        # Create a mock tool class that returns our instance
        mock_tool_class = MagicMock(return_value=mock_tool_instance)

        # Create a module with our NotTool class
        mock_module = MagicMock()
        mock_module.NotTool = mock_tool_class
        mock_import_module.return_value = mock_module

        # Replace isinstance to simulate the tool not being a BaseTool instance
        with patch("app.llm.nodes.agent_node.isinstance", return_value=False):
            loader = ToolLoader({"tools": []}, "test_profile")

            # The TypeError is caught and re-raised as ValueError in the implementation
            with pytest.raises(
                ValueError, match="Invalid tool class: NotTool in app.tools.test_tool"
            ):
                loader._import_tool_class("app.tools.test_tool", "NotTool")

            # Verify that the specific error path was taken by checking that the appropriate error was logged
            mock_logger.error.assert_any_call("Loaded class NotTool is not a BaseTool")
