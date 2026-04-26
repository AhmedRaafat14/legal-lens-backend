"""
Unit tests for the BaseProfileLoader class.

This module contains tests for the BaseProfileLoader class, which is responsible
for loading agent profiles from YAML files and retrieving model configuration.
"""

import pytest
from unittest.mock import mock_open, patch
import yaml

from app.agents.base_profile_loader import BaseProfileLoader
from app.core.config import config


class TestBaseProfileLoader:
    """
    Test suite for BaseProfileLoader class.
    Covers loading profile YAML and retrieving model configuration.
    """

    @patch("builtins.open", new_callable=mock_open)
    @patch("app.agents.base_profile_loader.yaml.safe_load")
    def test_load_success(self, mock_yaml_load, mock_file, mock_profile_data):
        """Test that loading a profile YAML file returns the expected profile data."""
        mock_yaml_load.return_value = mock_profile_data
        loader = BaseProfileLoader("mock/path/to/agent.yaml")
        profile = loader.load()
        assert profile == mock_profile_data
        assert loader.profile_data == mock_profile_data

    @patch("builtins.open", side_effect=FileNotFoundError)
    def test_load_file_not_found(self, mock_file):
        """Test that loading a non-existent profile file raises FileNotFoundError."""
        loader = BaseProfileLoader("mock/path/to/agent.yaml")
        with pytest.raises(FileNotFoundError):
            loader.load()

    @patch("builtins.open", new_callable=mock_open)
    @patch(
        "app.agents.base_profile_loader.yaml.safe_load",
        side_effect=yaml.YAMLError("bad yaml"),
    )
    def test_load_yaml_error(self, mock_yaml_load, mock_file, mock_profile_data):
        """Test that loading a profile YAML file raises YAML error."""
        loader = BaseProfileLoader("mock/path/to/agent.yaml")
        with pytest.raises(yaml.YAMLError):
            loader.load()

    @patch("builtins.open", new_callable=mock_open)
    @patch(
        "app.agents.base_profile_loader.yaml.safe_load",
        side_effect=Exception("unexpected error"),
    )
    def test_load_unexpected_error(self, mock_yaml, mock_file, mock_profile_data):
        """Test that loading a profile YAML file raises unexpected error."""
        loader = BaseProfileLoader("mock/path/to/agent.yaml")
        with pytest.raises(Exception, match="unexpected error"):
            loader.load()

    def test_get_model_config_dict_format(self, mock_profile_data):
        """Test that getting model config returns expected data."""
        loader = BaseProfileLoader("mock/path/to/agent.yaml")
        loader.profile_data = mock_profile_data
        config_data = loader.get_model_config()

        assert config_data["model_id"] == "test-model"
        assert config_data["region"] == "us-mock-1"
        assert config_data["temperature"] == pytest.approx(0.0)
        assert loader.model_id == "test-model"

    def test_get_model_config_list_format(self, mock_profile_data):
        """Test that getting model config returns expected data."""
        profile = mock_profile_data.copy()
        profile["model"] = [{"model_id": "list-model", "temperature": 0.1}]
        loader = BaseProfileLoader("mock/path/to/agent.yaml")
        loader.profile_data = profile
        config_data = loader.get_model_config()
        assert config_data["model_id"] == "list-model"
        assert config_data["temperature"] == pytest.approx(0.1)
        assert loader.model_id == "list-model"

    def test_get_model_config_defaults(self):
        """Test that getting model config returns expected data."""
        loader = BaseProfileLoader("mock/path/to/agent.yaml")
        loader.profile_data = {}
        config_data = loader.get_model_config()
        assert config_data["model_id"] == config.BEDROCK_MODEL_ID
        assert loader.model_id == config.BEDROCK_MODEL_ID
