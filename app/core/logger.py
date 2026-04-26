"""
Centralized logger setup for the entire project.

This module provides a comprehensive logging system for the Legal Lens application,
with support for multiple log levels, custom formatters, and handlers. It implements
a structured, object-oriented approach to logging that can be used consistently
across the application.

Responsibilities:
- Initialize a logger instance with level from LOG_LEVEL env var
- Support custom levels like TRACE if enabled via ENABLE_TRACE_LOGS
- Provide consistent logging format and behavior across the application
- Offer a factory pattern for creating logger instances

The module includes several classes:
- LogLevel: Manages log levels and their string representations
- LogFormatter: Handles formatting of log messages
- LogHandler: Creates and configures log handlers
- AppLogger: Wraps the standard logging module with additional functionality
- LoggerFactory: Creates and configures logger instances

The logging system is designed to be flexible and extensible, with support for
different environments and configurations through the application config.
"""

import logging
import sys
from typing import Dict, Optional, ClassVar

from app.core.config import config


class LogLevel:
    """
    Class to manage log levels and their string representations.

    Defines custom TRACE level (more detailed than DEBUG) and maps string log levels to their numeric values.
    Initializes custom log levels and adds trace method to Logger class if trace logs are enabled.
    """

    # Define custom TRACE level (more detailed than DEBUG)
    TRACE: ClassVar[int] = 5

    # Standard log levels
    CRITICAL: ClassVar[int] = logging.CRITICAL
    ERROR: ClassVar[int] = logging.ERROR
    WARNING: ClassVar[int] = logging.WARNING
    INFO: ClassVar[int] = logging.INFO
    DEBUG: ClassVar[int] = logging.DEBUG

    # Map string log levels to their numeric values
    LEVEL_MAP: ClassVar[Dict[str, int]] = {
        "CRITICAL": CRITICAL,
        "ERROR": ERROR,
        "WARNING": WARNING,
        "INFO": INFO,
        "DEBUG": DEBUG,
        "TRACE": TRACE,
    }

    @classmethod
    def initialize(cls) -> None:
        """
        Initialize the logging system by registering the TRACE level and
        adding a trace method to the Logger class if trace logs are enabled.

        This method is responsible for setting up a custom TRACE log level,
        which is more detailed than DEBUG. If the ENABLE_TRACE_LOGS
        configuration is set to True, a trace method is added to the Logger
        class to allow logging at the TRACE level.
        """
        logging.addLevelName(cls.TRACE, "TRACE")

        if config.ENABLE_TRACE_LOGS:

            def trace_method(self, message, *args, **kwargs):
                """Custom trace method for loggers when ENABLE_TRACE_LOGS is True."""
                if self.isEnabledFor(LogLevel.TRACE):
                    self._log(LogLevel.TRACE, message, args, **kwargs)

            logging.Logger.trace = trace_method

    @classmethod
    def get_level_value(cls, level_name: str) -> int:
        """
        Retrieve the numeric value associated with a log level name.

        Args:
            level_name: The name of the log level (e.g., 'DEBUG', 'INFO').

        Returns:
            The numeric value of the log level. Defaults to INFO level if the name is not found.
        """
        return cls.LEVEL_MAP.get(level_name.upper(), cls.INFO)


class LogFormatter:
    """
    Class to manage log formatters.

    This class provides a mechanism to create a log formatter with a specified
    format string and date format string.
    """

    DEFAULT_FORMAT: ClassVar[str] = (
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    DEFAULT_DATE_FORMAT: ClassVar[str] = "%Y-%m-%d %H:%M:%S"

    @classmethod
    def get_formatter(
        cls, format_str: Optional[str] = None, date_format: Optional[str] = None
    ) -> logging.Formatter:
        """
        Create a formatter with the specified format strings.

        Args:
            format_str: The format string to use for log messages.
            date_format: The format string to use for the date in log messages.

        Returns:
            A logging.Formatter with the specified format strings.
        """
        return logging.Formatter(
            format_str or cls.DEFAULT_FORMAT,
            datefmt=date_format or cls.DEFAULT_DATE_FORMAT,
        )


class LogHandler:
    """
    Class to manage log handlers.

    This class provides a mechanism to create a console handler for logging to stdout.
    """

    _console_handler: ClassVar[Optional[logging.Handler]] = None

    @classmethod
    def get_console_handler(cls) -> logging.Handler:
        """
        Retrieve the console handler with formatting configured.

        This method creates a console handler with the default log format and
        date format if the handler doesn't already exist. The handler is reused
        if it has been created before.

        Returns:
            The configured console handler.
        """
        if cls._console_handler is None:
            # Create console handler with formatting
            cls._console_handler = logging.StreamHandler(sys.stdout)
            cls._console_handler.setFormatter(LogFormatter.get_formatter())

        return cls._console_handler


class AppLogger:
    """
    AppLogger is a wrapper around the standard logging module.

    It provides a convenient way to create a logger with a specified name and level.
    The logger is configured with a console handler and a format string.
    The logger also doesn't propagate to the root logger to avoid duplicate logs.

    Args:
        name (str): The name of the logger.
        level (Optional[str]): The level of the logger. If not specified, it defaults to the value of the LOG_LEVEL environment variable.
    """

    def __init__(self, name: str, level: Optional[str] = None):
        """
        Initialize the logger with a specified name and level.

        Args:
            name (str): The name of the logger.
            level (Optional[str]): The level of the logger. If not specified, it defaults to the value of the LOG_LEVEL environment variable.
        """
        self._logger = logging.getLogger(name)

        # Set level from parameter or config
        if level:
            self._logger.setLevel(LogLevel.get_level_value(level))
        else:
            self._logger.setLevel(LogLevel.get_level_value(config.LOG_LEVEL))

        # Ensure the logger doesn't propagate to the root logger to avoid duplicate logs
        self._logger.propagate = False

        # Add handler if not already present
        if not config.DISABLE_LOGGING:
            if not self._logger.handlers:
                self._logger.addHandler(LogHandler.get_console_handler())
        else:
            self._logger.disabled = True

    def set_enabled(self, enabled: bool):
        """
        Enable or disable the logger based on the value of the enabled parameter.

        Args:
            enabled (bool): If True, the logger is enabled. If False, the logger is disabled.
        """
        self._logger.disabled = not enabled

    # Forward standard logging methods to the underlying logger
    def debug(self, msg, *args, **kwargs):
        """
        Log a message with the DEBUG level.

        Args:
            msg (str): The message to log.
            *args: Additional arguments to pass to the logging method.
            **kwargs: Additional keyword arguments to pass to the logging method.
        """
        self._logger.debug(msg, *args, **kwargs)

    def info(self, msg, *args, **kwargs):
        """
        Log a message with the INFO level.

        Args:
            msg (str): The message to log.
            *args: Additional arguments to pass to the logging method.
            **kwargs: Additional keyword arguments to pass to the logging method.
        """
        self._logger.info(msg, *args, **kwargs)

    def warning(self, msg, *args, **kwargs):
        """
        Log a message with the WARNING level.

        Args:
            msg (str): The message to log.
            *args: Additional arguments to pass to the logging method.
            **kwargs: Additional keyword arguments to pass to the logging method.
        """
        self._logger.warning(msg, *args, **kwargs)

    def error(self, msg, *args, **kwargs):
        """
        Log a message with the ERROR level.

        Args:
            msg (str): The message to log.
            *args: Additional arguments to pass to the logging method.
            **kwargs: Additional keyword arguments to pass to the logging method.
        """
        self._logger.error(msg, *args, **kwargs)

    def critical(self, msg, *args, **kwargs):
        """
        Log a message with the CRITICAL level.

        Args:
            msg (str): The message to log.
            *args: Additional arguments to pass to the logging method.
            **kwargs: Additional keyword arguments to pass to the logging method.
        """
        self._logger.critical(msg, *args, **kwargs)

    def exception(self, msg, *args, **kwargs):
        """
        Log an exception with the ERROR level.

        Args:
            msg (str): The message to log.
            *args: Additional arguments to pass to the logging method.
            **kwargs: Additional keyword arguments to pass to the logging method.
        """
        self._logger.exception(msg, *args, **kwargs)

    # Forward trace method if available
    def trace(self, msg, *args, **kwargs):
        """
        Log a message with the TRACE level.

        Args:
            msg (str): The message to log.
            *args: Additional arguments to pass to the logging method.
            **kwargs: Additional keyword arguments to pass to the logging method.
        """
        if hasattr(self._logger, "trace"):
            self._logger.trace(msg, *args, **kwargs)
        else:
            self._logger.debug(f"[TRACE] {msg}", *args, **kwargs)


class LoggerFactory:
    """
    A factory class for creating and configuring loggers.

    Initializes the logging levels when the module is loaded, and configures the root logger
    with the default log level from the configuration.

    Provides a method to create a logger instance with the specified name and level.
    """

    # Initialize log levels when the module is loaded
    LogLevel.initialize()

    # Configure the root logger
    _root_logger = logging.getLogger()
    _root_logger.setLevel(LogLevel.get_level_value(config.LOG_LEVEL))
    _root_logger.addHandler(LogHandler.get_console_handler())

    @classmethod
    def get_logger(cls, name: str, level: Optional[str] = None) -> AppLogger:
        """
        Get a logger instance with the specified name and level.

        Args:
            name: The name of the logger, typically __name__ of the calling module
            level: Optional override for the log level, defaults to config.LOG_LEVEL

        Returns:
            A configured logger instance
        """
        return AppLogger(name, level)


# Convenience function to maintain backward compatibility
def get_logger(name: str, level: Optional[str] = None) -> AppLogger:
    """
    Get a logger instance with the specified name and level.

    Args:
        name: The name of the logger, typically __name__ of the calling module
        level: Optional override for the log level, defaults to config.LOG_LEVEL

    Returns:
        A configured logger instance
    """
    return LoggerFactory.get_logger(name, level)
