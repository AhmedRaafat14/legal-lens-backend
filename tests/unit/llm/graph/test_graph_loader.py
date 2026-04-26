"""
Unit tests for the GraphLoader class.

This module contains tests for the GraphLoader class, which loads and compiles
LangGraph workflows from configuration files.
"""

import pytest
from unittest.mock import MagicMock, patch, mock_open
from app.llm.graph.graph_loader import GraphLoader
from langgraph.constants import END


class TestGraphLoader:
    """Test suite for the GraphLoader class."""

    @patch("builtins.open", new_callable=mock_open)
    @patch("os.path.exists", return_value=True)
    @patch("app.llm.graph.graph_loader.yaml.safe_load")
    def test_load_graph_config_success(
        self, mock_yaml_load, mock_open_file, mock_exists
    ):
        """
        Test that _load_graph_config successfully loads valid configuration.
        """
        mock_yaml_load.return_value = {
            "graphs": {
                "test_graph": {
                    "nodes": [{"name": "node1", "type": "agent"}],
                    "edges": [],
                }
            }
        }
        loader = GraphLoader(graph_name="test_graph", graph_config_file="dummy.yaml")
        assert loader.graph_config["nodes"][0]["name"] == "node1"

    @patch("builtins.open", new_callable=mock_open)
    @patch("os.path.exists", return_value=True)
    @patch("app.llm.graph.graph_loader.yaml.safe_load")
    def test_missing_graph_raises_error(
        self, mock_yaml_load, mock_open_file, mock_exists
    ):
        """
        Test that loading a non-existent graph raises ValueError.
        """
        mock_yaml_load.return_value = {"graphs": {"another_graph": {}}}
        with pytest.raises(ValueError):
            GraphLoader(graph_name="missing_graph", graph_config_file="dummy.yaml")

    @patch("builtins.open", new_callable=mock_open)
    @patch("os.path.exists", return_value=True)
    @patch("app.llm.graph.graph_loader.yaml.safe_load")
    def test_invalid_yaml_structure_raises(
        self, mock_yaml_load, mock_open_file, mock_exists
    ):
        """
        Test that invalid config without 'graphs' raises ValueError.
        """
        mock_yaml_load.return_value = {}
        with pytest.raises(ValueError):
            GraphLoader(graph_name="test_graph", graph_config_file="dummy.yaml")

    @patch(
        "app.llm.graph.graph_loader.GraphLoader._load_graph_config",
        return_value={"nodes": []},
    )
    @patch("app.llm.nodes.base_node.BaseNode.registry", new_callable=dict)
    def test_create_node_invalid_type(self, mock_registry, mock_load_graph_config):
        """
        Test that _create_node raises ValueError when node type is missing.
        """
        loader = GraphLoader(graph_name="test_graph")
        with pytest.raises(
            ValueError,
            match="Failed to create graph node for profile 'new_node_profile'",
        ):
            loader._create_node("new_node_profile", "nonexistent", "")

    @patch("app.llm.graph.graph_loader.conditions")
    def test_load_condition_success(self, mock_conditions_module):
        """
        Test that _load_condition loads a valid condition from conditions.py.
        """

        def dummy_condition(state):
            return True

        mock_conditions_module.dummy = dummy_condition
        loader = GraphLoader()
        assert loader._load_condition("dummy") is dummy_condition

    def test_load_condition_invalid_fallbacks_to_always(self):
        """
        Test that _load_condition falls back to 'always' if invalid name is given.
        """
        loader = GraphLoader()
        fallback = loader._load_condition("unknown_condition")
        assert fallback.__name__ == "always"

    @patch("app.llm.graph.graph_loader.GraphLoader._create_node")
    def test_add_nodes_success(self, mock_create_node):
        """
        Test that _add_nodes correctly adds nodes to the graph builder.
        """
        loader = GraphLoader()
        mock_builder = MagicMock()
        mock_create_node.return_value = lambda x: x
        nodes = [{"name": "a", "type": "agent"}]
        loader._add_nodes(mock_builder, nodes)
        mock_builder.add_node.assert_called_once_with(
            "a", mock_create_node.return_value
        )

    def test_add_nodes_missing_name_raises(self):
        """
        Test that _add_nodes raises ValueError when node name is missing.
        """
        loader = GraphLoader()
        mock_builder = MagicMock()
        with pytest.raises(ValueError):
            loader._add_nodes(mock_builder, [{"type": "agent"}])

    @patch("app.llm.graph.graph_loader.GraphLoader._load_condition")
    def test_add_edges_conditional(self, mock_load_condition):
        """
        Test that _add_edges correctly adds conditional edges using routing functions.
        """
        loader = GraphLoader()
        mock_condition = MagicMock(return_value=True)
        mock_load_condition.return_value = mock_condition
        mock_builder = MagicMock()
        edges = [{"source": "a", "target": "b", "fallback": "c", "condition": "foo"}]

        loader._add_edges(mock_builder, edges)
        mock_builder.add_conditional_edges.assert_called_once()

    def test_add_edges_unconditional(self):
        """
        Test that _add_edges adds simple edge when no condition is provided.
        """
        loader = GraphLoader()
        mock_builder = MagicMock()
        edges = [{"source": "a", "target": "b"}]

        loader._add_edges(mock_builder, edges)
        mock_builder.add_edge.assert_called_once_with("a", "b")

    def test_add_edges_missing_target_defaults_to_end(self):
        """
        Test that missing target in edge results in an edge to END.
        """
        loader = GraphLoader()
        mock_builder = MagicMock()
        edges = [{"source": "a"}]

        loader._add_edges(mock_builder, edges)
        mock_builder.add_edge.assert_called_once_with("a", END)

    def test_add_sequential_edges(self):
        """
        Test that _add_sequential_edges connects nodes in order and ends with END.
        """
        loader = GraphLoader()
        mock_builder = MagicMock()
        loader._add_sequential_edges(mock_builder, ["a", "b", "c"])
        mock_builder.add_edge.assert_any_call("a", "b")
        mock_builder.add_edge.assert_any_call("b", "c")
        mock_builder.add_edge.assert_any_call("c", END)

    @patch("app.llm.graph.graph_loader.StateGraph")
    @patch("app.llm.graph.graph_loader.GraphLoader._add_nodes")
    @patch("app.llm.graph.graph_loader.GraphLoader._add_edges")
    def test_build_graph_with_edges(
        self, mock_add_edges, mock_add_nodes, mock_stategraph
    ):
        """
        Test that build_graph calls _add_nodes, _add_edges, and compiles the graph.
        """
        loader = GraphLoader()
        loader.graph_config = {
            "nodes": [{"name": "n1", "type": "agent"}],
            "edges": [{"source": "n1", "target": END}],
        }
        mock_graph_builder = MagicMock()
        mock_stategraph.return_value = mock_graph_builder
        mock_graph_builder.compile.return_value = MagicMock()

        result = loader.build_graph()
        mock_add_nodes.assert_called_once()
        mock_add_edges.assert_called_once()
        assert result == loader.graph

    @patch("app.llm.graph.graph_loader.GraphLoader.build_graph")
    def test_run_success(self, mock_build):
        """
        Test that run returns the expected final output.
        """
        loader = GraphLoader()
        mock_graph = MagicMock()
        mock_graph.invoke.return_value = {"final_output": "Done"}
        loader.graph = mock_graph
        assert loader.run("hello").final_output == "Done"

    def test_run_without_build_raises(self):
        """
        Test that running without building the graph raises ValueError.
        """
        loader = GraphLoader()
        with pytest.raises(ValueError, match="Graph has not been built yet"):
            loader.run("anything")
