"""
Unit tests for the config module.

This module contains tests for the config module, which provides a comprehensive
configuration system for our application.
"""

import pytest
from app.core.config import AppConfig, Environment, load_config


class TestAppConfig:
    def test_default_values(self):
        """Test that default values are set correctly."""
        config = AppConfig()
        assert config.APP_NAME == "legal-lens"
        assert config.API_HOST == "0.0.0.0"
        assert config.API_PORT == 8000
        assert config.LOG_LEVEL == "INFO"
        assert config.ENVIRONMENT == Environment.DEV

    def test_port_validation_valid(self):
        """Test that valid port numbers are accepted."""
        config = AppConfig(API_PORT=8080)
        assert config.API_PORT == 8080

    def test_port_validation_invalid(self):
        """Test that invalid port numbers raise a ValueError."""
        with pytest.raises(ValueError):
            AppConfig(API_PORT=70000)

    def test_parse_bool_true_values(self):
        """Test that various 'true' strings are parsed as True."""
        for true_value in ["true", "True", "1", "yes", "y", "t"]:
            config = AppConfig(ENABLE_TRACE_LOGS=true_value)
            assert config.ENABLE_TRACE_LOGS is True

    def test_parse_bool_false_values(self):
        """Test that various 'false' strings are parsed as False."""
        for false_value in ["false", "False", "0", "no", "n", "f"]:
            config = AppConfig(ENABLE_TRACE_LOGS=false_value)
            assert config.ENABLE_TRACE_LOGS is False

    def test_load_config_with_overrides(self):
        """Test that load_config correctly applies overrides."""
        config = load_config({"APP_NAME": "test-app", "API_PORT": 9000})
        assert config.APP_NAME == "test-app"
        assert config.API_PORT == 9000

    @pytest.mark.parametrize(
        "env_value,expected",
        [
            ("dev", Environment.DEV),
            ("staging", Environment.STAGING),
            ("prod", Environment.PROD),
        ],
    )
    def test_environment_enum(self, env_value, expected):
        """Test that environment values are correctly mapped to enum values."""
        config = AppConfig(ENVIRONMENT=env_value)
        assert config.ENVIRONMENT == expected

    @pytest.mark.parametrize(
        "value,expected",
        [
            ("true", True),
            ("True", True),
            ("1", True),
            ("yes", True),
            ("false", False),
            ("0", False),
            ("no", False),
            (None, False),
        ],
    )
    def test_disable_logging_parsing(self, value, expected):
        config = AppConfig(DISABLE_LOGGING=value)
        assert config.DISABLE_LOGGING is expected
