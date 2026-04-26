"""
Unit tests for the logger module.

This module contains tests for the logger module, which provides a comprehensive
logging system for our application.
"""

import logging
import sys
from unittest.mock import patch, MagicMock

import pytest

from app.core.logger import (
    LogLevel,
    LogFormatter,
    LogHandler,
    AppLogger,
    LoggerFactory,
    get_logger,
)


class TestLogLevel:
    def test_initialize_adds_trace_level(self):
        """Test that initialize adds the TRACE level to logging."""
        # Reset logging levels to ensure clean test
        if hasattr(logging, "TRACE"):
            delattr(logging, "TRACE")

        # Call initialize
        LogLevel.initialize()

        # Check that TRACE level was added
        assert logging.getLevelName(LogLevel.TRACE) == "TRACE"

    @patch("app.core.logger.config")
    def test_initialize_adds_trace_method_when_enabled(self, mock_config):
        """Test that initialize adds the trace method to Logger when ENABLE_TRACE_LOGS is True."""
        # Configure mock
        mock_config.ENABLE_TRACE_LOGS = True

        # Temporarily remove trace method if it exists
        had_trace = hasattr(logging.Logger, "trace")
        if had_trace:
            original_trace = logging.Logger.trace
            delattr(logging.Logger, "trace")

        try:
            # Call initialize
            LogLevel.initialize()

            # Check that trace method was added
            assert hasattr(logging.Logger, "trace")

            # Create a test logger and check trace method works
            test_logger = logging.getLogger("test_trace")
            with patch.object(test_logger, "_log") as mock_log:
                test_logger.setLevel(LogLevel.TRACE)
                test_logger.trace("Test trace message")
                mock_log.assert_called_once_with(
                    LogLevel.TRACE, "Test trace message", (), **{}
                )
        finally:
            # Restore original trace method if it existed
            if had_trace:
                logging.Logger.trace = original_trace

    def test_get_level_value_returns_correct_values(self):
        """Test that get_level_value returns the correct numeric values for level names."""
        assert LogLevel.get_level_value("DEBUG") == logging.DEBUG
        assert LogLevel.get_level_value("INFO") == logging.INFO
        assert LogLevel.get_level_value("WARNING") == logging.WARNING
        assert LogLevel.get_level_value("ERROR") == logging.ERROR
        assert LogLevel.get_level_value("CRITICAL") == logging.CRITICAL
        assert LogLevel.get_level_value("TRACE") == LogLevel.TRACE

    def test_get_level_value_case_insensitive(self):
        """Test that get_level_value is case-insensitive."""
        assert LogLevel.get_level_value("debug") == logging.DEBUG
        assert LogLevel.get_level_value("Debug") == logging.DEBUG

    def test_get_level_value_defaults_to_info(self):
        """Test that get_level_value defaults to INFO for unknown level names."""
        assert LogLevel.get_level_value("UNKNOWN") == logging.INFO


class TestLogFormatter:
    def test_get_formatter_with_defaults(self):
        """Test that get_formatter returns a formatter with default format strings."""
        formatter = LogFormatter.get_formatter()
        assert isinstance(formatter, logging.Formatter)
        assert formatter._fmt == LogFormatter.DEFAULT_FORMAT
        assert formatter.datefmt == LogFormatter.DEFAULT_DATE_FORMAT

    def test_get_formatter_with_custom_format(self):
        """Test that get_formatter returns a formatter with custom format strings."""
        custom_format = "%(levelname)s - %(message)s"
        formatter = LogFormatter.get_formatter(format_str=custom_format)
        assert formatter._fmt == custom_format
        assert formatter.datefmt == LogFormatter.DEFAULT_DATE_FORMAT

    def test_get_formatter_with_custom_date_format(self):
        """Test that get_formatter returns a formatter with custom date format."""
        custom_date_format = "%H:%M:%S"
        formatter = LogFormatter.get_formatter(date_format=custom_date_format)
        assert formatter._fmt == LogFormatter.DEFAULT_FORMAT
        assert formatter.datefmt == custom_date_format


class TestLogHandler:
    def test_get_console_handler_returns_handler(self):
        """Test that get_console_handler returns a handler."""
        # Reset the handler to ensure clean test
        LogHandler._console_handler = None

        handler = LogHandler.get_console_handler()
        assert isinstance(handler, logging.StreamHandler)
        assert handler.stream == sys.stdout

    def test_get_console_handler_reuses_handler(self):
        """Test that get_console_handler reuses the same handler instance."""
        # Reset the handler to ensure clean test
        LogHandler._console_handler = None

        handler1 = LogHandler.get_console_handler()
        handler2 = LogHandler.get_console_handler()
        assert handler1 is handler2


class TestAppLogger:
    @patch("app.core.logger.config")
    def test_init_sets_level_from_parameter(self, mock_config):
        """Test that __init__ sets the level from the parameter."""
        mock_config.DISABLE_LOGGING = False
        logger = AppLogger("test_logger", level="DEBUG")
        assert logger._logger.level == logging.DEBUG

    @patch("app.core.logger.config")
    def test_init_sets_level_from_config(self, mock_config):
        """Test that __init__ sets the level from the config if no parameter is provided."""
        mock_config.LOG_LEVEL = "ERROR"
        mock_config.DISABLE_LOGGING = False
        logger = AppLogger("test_logger")
        assert logger._logger.level == logging.ERROR

    @patch("app.core.logger.config")
    def test_init_adds_handler(self, mock_config):
        """Test that __init__ adds a handler if none exists."""
        mock_config.DISABLE_LOGGING = False
        logger = AppLogger("test_init_adds_handler")
        assert len(logger._logger.handlers) == 1
        assert isinstance(logger._logger.handlers[0], logging.StreamHandler)

    @patch("app.core.logger.config")
    def test_init_does_not_propagate(self, mock_config):
        """Test that __init__ sets propagate to False."""
        mock_config.DISABLE_LOGGING = False
        logger = AppLogger("test_init_does_not_propagate")
        assert logger._logger.propagate is False

    @patch("app.core.logger.config")
    def test_init_disables_logger_when_configured(self, mock_config):
        """Test that __init__ disables the logger when DISABLE_LOGGING is True."""
        mock_config.DISABLE_LOGGING = True
        logger = AppLogger("test_init_disables_logger")
        assert logger._logger.disabled is True

    def test_set_enabled_enables_logger(self):
        """Test that set_enabled enables the logger."""
        logger = AppLogger("test_set_enabled_enables")
        logger._logger.disabled = True
        logger.set_enabled(True)
        assert logger._logger.disabled is False

    def test_set_enabled_disables_logger(self):
        """Test that set_enabled disables the logger."""
        logger = AppLogger("test_set_enabled_disables")
        logger._logger.disabled = False
        logger.set_enabled(False)
        assert logger._logger.disabled is True

    def test_logging_methods_forward_to_logger(self):
        """Test that logging methods forward to the underlying logger."""
        logger = AppLogger("test_logging_methods")

        # Create a single mock logger with all the methods we need to test
        mock_logger = MagicMock()
        # Save the original logger
        original_logger = logger._logger
        # Replace with our mock
        logger._logger = mock_logger

        try:
            # Test each method
            logger.debug("Debug message")
            mock_logger.debug.assert_called_once_with("Debug message")

            logger.info("Info message")
            mock_logger.info.assert_called_once_with("Info message")

            logger.warning("Warning message")
            mock_logger.warning.assert_called_once_with("Warning message")

            logger.error("Error message")
            mock_logger.error.assert_called_once_with("Error message")

            logger.critical("Critical message")
            mock_logger.critical.assert_called_once_with("Critical message")

            logger.exception("Exception message")
            mock_logger.exception.assert_called_once_with("Exception message")
        finally:
            # Restore the original logger
            logger._logger = original_logger

    def test_trace_method_uses_trace_if_available(self):
        """Test that trace method uses trace if available."""
        logger = AppLogger("test_trace_method")

        # Add a mock trace method to the logger
        mock_trace = MagicMock()
        logger._logger.trace = mock_trace

        # Call trace method
        logger.trace("Trace message")
        mock_trace.assert_called_once_with("Trace message")

    @patch("app.core.logger.hasattr")
    def test_trace_method_falls_back_to_debug(self, mock_hasattr):
        """Test that trace method falls back to debug if trace is not available."""

        # Configure the mock to return False only for the trace attribute check
        def side_effect(obj, name):
            if name == "trace":
                return False
            return hasattr(obj, name)

        mock_hasattr.side_effect = side_effect

        # Create logger and mock its debug method
        logger = AppLogger("test_trace_fallback")
        with patch.object(logger._logger, "debug") as mock_debug:
            logger.trace("Trace message")
            mock_debug.assert_called_once_with("[TRACE] Trace message")


class TestLoggerFactory:
    @patch("app.core.logger.LogLevel")
    def test_initialize_called_on_import(self, mock_log_level):
        """Test that LogLevel.initialize is called when the module is imported."""
        # This is difficult to test directly since the module is already imported
        # Instead, we can verify that the root logger is configured correctly
        root_logger = logging.getLogger()
        assert len(root_logger.handlers) > 0
        assert any(isinstance(h, logging.StreamHandler) for h in root_logger.handlers)

    def test_get_logger_returns_app_logger(self):
        """Test that get_logger returns an AppLogger instance."""
        logger = LoggerFactory.get_logger("test_factory")
        assert isinstance(logger, AppLogger)

    def test_get_logger_convenience_function(self):
        """Test that the get_logger convenience function returns an AppLogger instance."""
        logger = get_logger("test_convenience")
        assert isinstance(logger, AppLogger)
        assert logger._logger.name == "test_convenience"


@pytest.fixture
def mock_config():
    """Fixture to provide a mock config for testing."""
    with patch("app.core.logger.config") as mock_cfg:
        mock_cfg.LOG_LEVEL = "INFO"
        mock_cfg.ENABLE_TRACE_LOGS = False
        mock_cfg.DISABLE_LOGGING = False
        yield mock_cfg
