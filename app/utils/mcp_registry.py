"""
MCPRegistry: A central singleton for managing long-lived MCP server sessions and tool discovery.

This registry handles:
- Starting MCP subprocesses using stdio_client
- Connecting to those servers with robust retry logic
- Listing tools and resolving tool-to-server mapping
- Reusing open MCP ClientSessions
- Health checking and automatic reconnection
- Proper async resource management

It exposes methods to get sessions and tool info by name, and takes over full lifecycle ownership.
It implements comprehensive error handling and logging to ensure robust operation.
"""

import json
import os
import asyncio
import copy
from typing import Dict, List, Optional, Any, Tuple
from contextlib import AsyncExitStack

from mcp import ClientSession, StdioServerParameters, stdio_client, Tool
from app.core.logger import get_logger
from app.core.config import config

logger = get_logger(__name__)


class ConnectionError(Exception):
    """Raised when there is an error connecting to an MCP server."""

    pass


class ToolExecutionError(Exception):
    """Raised when there is an error executing an MCP tool."""

    pass


class MCPRegistry:
    def __init__(self):
        # Session and tool tracking
        self.sessions: Dict[str, ClientSession] = {}
        self.tool_to_server: Dict[str, str] = {}
        self.tools_by_server: Dict[str, List[Tool]] = {}
        self.all_tools: List[Tool] = []

        # Resource management
        self.exit_stack: Optional[AsyncExitStack] = None
        self.initialized = False

        # Use centralized config for configuration values
        self.retry_attempts = config.MCP_MAX_RETRIES
        self.retry_wait_seconds = config.MCP_RETRY_DELAY
        self.connection_timeout = config.MCP_CONNECTION_TIMEOUT

    def _default_config_path(self) -> str:
        """
        Get the default path to the MCP configuration file.

        Returns:
            str: Absolute path to the default MCP configuration file
        """
        current_dir = os.path.dirname(os.path.abspath(__file__))
        return os.path.join(os.path.dirname(current_dir), "config", "mcp_config.json")

    def _process_env_variables(self, env_config: Dict[str, str]) -> Dict[str, str]:
        """
        Process environment variable placeholders in the configuration.

        This method handles the replacement of environment variable placeholders
        with their actual values from the centralized config module.

        Args:
            env_config: Dictionary containing environment variable configurations
                       which may include placeholders like ${VARIABLE_NAME}

        Returns:
            Dict with environment variables where placeholders are replaced with actual values
        """
        processed_env = {}

        for key, value in env_config.items():
            if (
                isinstance(value, str)
                and value.startswith("${")
                and value.endswith("}")
                and len(value) > 3
            ):
                # Extract the environment variable name from ${VAR_NAME}
                env_var_name = value[2:-1]

                # Use the centralized config to get the value
                if hasattr(config, env_var_name):
                    env_value = getattr(config, env_var_name)
                    if env_value is not None:
                        processed_env[key] = env_value
                        logger.debug(
                            f"Replaced environment variable placeholder: {key}"
                        )
                    else:
                        logger.warning(
                            f"Environment variable {env_var_name} is None, skipping"
                        )
                else:
                    logger.warning(
                        f"Environment variable {env_var_name} not found in config"
                    )
            else:
                # Keep the original value if it's not a placeholder
                processed_env[key] = value

        return processed_env

    def _process_placeholders(self, value: str) -> str:
        """
        Replace placeholders like ${VAR_NAME} with values from config.
        """
        if (
            isinstance(value, str)
            and value.startswith("${")
            and value.endswith("}")
            and len(value) > 3
        ):
            var_name = value[2:-1]
            if hasattr(config, var_name):
                return getattr(config, var_name)
            else:
                logger.warning(f"Config variable {var_name} not found")
                return value
        return value

    async def _connect_to_server_explicit(
        self,
        server_name: str,
        server_config: Dict[str, Any],
        exit_stack: AsyncExitStack,
    ) -> Tuple[ClientSession, List[Tool]]:
        """
        Connect to a specific MCP server with detailed error handling.

        Args:
            server_name: Name of the server to connect to
            server_config: Configuration of the server
            exit_stack: AsyncExitStack instance for resource management

        Returns:
            Tuple of (session, tools) on success

        Raises:
            ConnectionError: On connection failure
        """
        logger.info(f"Explicitly connecting to server: {server_name}")
        logger.debug(
            f"Server config: command={server_config['command']}, args={server_config.get('args', [])}"
        )

        # Step 1: Create server parameters with processed environment variables
        try:
            # Process environment variables to replace placeholders
            env_config = server_config.get("env", {})
            processed_env = self._process_env_variables(env_config)
            raw_args = server_config.get("args", [])
            processed_args = [self._process_placeholders(arg) for arg in raw_args]

            server_params = StdioServerParameters(
                command=server_config["command"],
                args=processed_args,
                env=processed_env,
            )
            logger.debug(f"Created StdioServerParameters for {server_name}")
        except Exception as e:
            logger.error(
                f"Failed to create StdioServerParameters for {server_name}: {str(e)}",
                exc_info=True,
            )
            raise ConnectionError(
                f"Failed to create server parameters for {server_name}: {str(e)}"
            )

        # Step 2: Create stdio client
        try:
            logger.info(f"Creating stdio_client for {server_name}")
            stdio_client_instance = stdio_client(server_params)
            try:
                stdio_transport = await asyncio.wait_for(
                    exit_stack.enter_async_context(stdio_client_instance),
                    timeout=self.connection_timeout,
                )
            except asyncio.TimeoutError:
                logger.error(
                    f"Failed to create stdio_client for {server_name}: Connection timed out",
                    exc_info=True,
                )
                raise ConnectionError(
                    f"Failed to create stdio client for {server_name}: Connection timed out"
                )
            logger.debug(f"Created stdio_client for {server_name}")
        except Exception as e:
            logger.error(
                f"Failed to create stdio_client for {server_name}: {str(e)}",
                exc_info=True,
            )
            raise ConnectionError(
                f"Failed to create stdio client for {server_name}: {str(e)}"
            )

        # Step 3: Unpack stdio transport
        try:
            stdio, client = stdio_transport
            logger.debug(f"Unpacked stdio_transport for {server_name}")
        except Exception as e:
            logger.error(
                f"Failed to unpack stdio_transport for {server_name}: {str(e)}",
                exc_info=True,
            )
            raise ConnectionError(
                f"Failed to unpack stdio transport for {server_name}: {str(e)}"
            )

        # Step 4: Create client session
        try:
            session_context = ClientSession(stdio, client)
            session = await exit_stack.enter_async_context(session_context)
            logger.debug(f"Created ClientSession for {server_name}")
        except Exception as e:
            logger.error(
                f"Failed to create ClientSession for {server_name}: {str(e)}",
                exc_info=True,
            )
            raise ConnectionError(
                f"Failed to create client session for {server_name}: {str(e)}"
            )

        # Step 5: Initialize session
        try:
            # Apply timeout to session initialization
            await asyncio.wait_for(
                session.initialize(), timeout=self.connection_timeout
            )
            logger.debug(f"Initialized session for {server_name}")
        except asyncio.TimeoutError:
            logger.error(
                f"Failed to initialize session for {server_name}: Connection timed out",
                exc_info=True,
            )
            raise ConnectionError(
                f"Failed to initialize session for {server_name}: Connection timed out"
            )

        # Step 6: List tools
        try:
            response = await session.list_tools()
            tools = response.tools
            logger.debug(f"Found {len(tools)} tools for {server_name}")
        except Exception as e:
            logger.error(
                f"Failed to list tools for {server_name}: {str(e)}", exc_info=True
            )
            raise ConnectionError(f"Failed to list tools for {server_name}: {str(e)}")

        return session, tools

    async def _attempt_server_connection(
        self, server_name: str, server_config: dict, exit_stack: AsyncExitStack
    ) -> bool:
        """
        Attempt to connect to a single server.

        Args:
            server_name: Name of the server to connect to
            server_config: Configuration for the server
            exit_stack: AsyncExitStack for resource management

        Returns:
            True if connection was successful, False otherwise
        """
        # Skip servers we've already connected to successfully
        if server_name in self.sessions:
            logger.debug(f"Skipping server {server_name} as it's already connected")
            return True

        try:
            # Use the explicit connection method for better error handling
            session, tools = await self._connect_to_server_explicit(
                server_name, server_config, exit_stack
            )

            # Store session and tools
            self.sessions[server_name] = session
            self.tools_by_server[server_name] = tools

            # Add tools to the combined list and update the tool-to-server mapping
            for tool in tools:
                # Handle tool name collisions by prefixing with server name if needed
                if any(t.name == tool.name for t in self.all_tools):
                    # Create a unique name for the tool using the server name
                    unique_name = f"{server_name}_{tool.name}"
                    logger.debug(
                        f"Renamed tool {tool.name} to {unique_name} due to collision"
                    )
                    tool.name = unique_name
                self.tool_to_server[tool.name] = server_name
                self.all_tools.append(tool)

            logger.info(f"✅ Connected to server {server_name} with {len(tools)} tools")
            logger.debug(
                f"Registered tools from {server_name}: {[t.name for t in tools]}"
            )
            return True
        except Exception as e:
            logger.error(
                f"❌ Error connecting to server {server_name}: {str(e)}", exc_info=True
            )
            return False

    async def _try_all_server_connections(
        self, mcp_servers: dict, exit_stack: AsyncExitStack, attempt: int
    ) -> int:
        """
        Try to connect to all configured servers in a single attempt.

        Args:
            mcp_servers: Dictionary of server configurations
            exit_stack: AsyncExitStack for resource management
            attempt: Current attempt number (for logging)

        Returns:
            Number of successful connections
        """
        logger.debug(f"Connection attempt {attempt+1}/{self.retry_attempts}")
        successful_count = 0

        for server_name, server_config in mcp_servers.items():
            success = await self._attempt_server_connection(
                server_name, server_config, exit_stack
            )
            if success:
                successful_count += 1

        return successful_count

    async def _reset_connection_state(self):
        """
        Reset the connection state of the registry.

        This method should be called when the registry needs to be reset to its initial state,
        such as when the user switches to a different agent profile.

        It clears session information, including the sessions dictionary, the tool-to-server
        mapping, the tools-by-server mapping, and the list of all tools.

        It also resets the initialized flag to False.
        """
        self.sessions = {}
        self.tool_to_server = {}
        self.tools_by_server = {}
        self.all_tools = []
        self.initialized = False

    async def _perform_connection_attempt(self, mcp_servers, attempt):
        """
        Perform a single connection attempt to all servers.

        Args:
            mcp_servers: Dictionary of server configurations
            attempt: Current attempt number

        Returns:
            Tuple of (successful_count, should_continue, error)
            - successful_count: Number of successful connections
            - should_continue: Whether to continue retrying
            - error: Any exception that occurred
        """
        try:
            # Try to connect to all servers
            successful_count = await self._try_all_server_connections(
                mcp_servers, self.exit_stack, attempt
            )

            # If we've made at least one successful connection
            if successful_count > 0:
                logger.info(
                    f"Successfully connected to {successful_count}/{len(mcp_servers)} servers"
                )
                return successful_count, False, None

            # No successful connections in this attempt
            logger.warning(f"No successful connections made in attempt {attempt+1}")

            # Check if we should continue retrying
            should_continue = attempt < self.retry_attempts - 1
            return 0, should_continue, None

        except Exception as e:
            logger.error(
                f"Error in connection attempt {attempt+1}: {str(e)}", exc_info=True
            )
            should_continue = attempt < self.retry_attempts - 1
            return 0, should_continue, e

    async def connect_all(self, config_path: Optional[str] = None):
        """
        Connect to all MCP servers with retry logic.

        Args:
            config_path: Optional path to the MCP configuration file
                        If not provided, uses the default path

        Raises:
            ConnectionError: If unable to connect to any server after all retries
        """
        if self.initialized:
            logger.info("MCPRegistry already initialized. Skipping reconnect.")
            return

        # Reset connection state if we're reconnecting
        await self._reset_connection_state()

        # Create a fresh AsyncExitStack for server connections
        self.exit_stack = AsyncExitStack()

        # Load configuration
        config_path = config_path or self._default_config_path()
        logger.info(f"Connecting MCPRegistry using config: {config_path}")

        with open(config_path) as f:
            config = json.load(f)

        # Make a deep copy to avoid modifying the original
        mcp_servers = copy.deepcopy(config.get("mcpServers", {}))

        if not mcp_servers:
            logger.error("No MCP servers configured in the config file")
            raise ConnectionError("No MCP servers configured")

        logger.info(f"Loaded MCP server configurations: {list(mcp_servers.keys())}")

        # Try connection with retries
        successful_connections = 0

        for attempt in range(self.retry_attempts):
            success_count, should_continue, _ = await self._perform_connection_attempt(
                mcp_servers, attempt
            )
            successful_connections += success_count

            if successful_connections > 0:
                self.initialized = True
                return

            if not should_continue:
                break

            logger.info(f"Retrying after {self.retry_wait_seconds} seconds...")
            await asyncio.sleep(self.retry_wait_seconds)

        # If we get here, we failed to connect to any servers
        logger.error("Failed to connect to any MCP server after all attempts")
        raise ConnectionError("Failed to connect to any MCP server")

    def get_session(self, server: str) -> ClientSession:
        """
        Get a session for a specific server.

        Args:
            server: Name of the server

        Returns:
            The ClientSession for the specified server

        Raises:
            ValueError: If no active session exists for the server
        """
        if server not in self.sessions:
            raise ValueError(f"No active session for server: {server}")
        return self.sessions[server]

    def get_tool_server(self, tool_name: str) -> str:
        """
        Get the server name for a specific tool.

        Args:
            tool_name: Name of the tool

        Returns:
            The name of the server hosting the tool

        Raises:
            ValueError: If the tool is not found
        """
        if tool_name not in self.tool_to_server:
            raise ValueError(f"Unknown tool: {tool_name}")
        return self.tool_to_server[tool_name]

    def get_all_tools(self) -> List[Tool]:
        """Get all available tools across all connected servers."""
        return self.all_tools

    def get_server_tools(self, server_name: str) -> List[Tool]:
        """
        Get all tools for a specific server.

        Args:
            server_name: Name of the server

        Returns:
            List of tools available on the server

        Raises:
            ValueError: If the server is not found
        """
        if server_name not in self.tools_by_server:
            raise ValueError(f"Unknown server: {server_name}")
        return self.tools_by_server[server_name]

    async def shutdown_all(self):
        """
        Shut down all MCP sessions and clients.

        This method is typically called when the application is shutting down.
        It cleans up all active sessions and clients, and resets the connection
        state of the registry.

        If the registry has not been initialized, this method does nothing.
        """
        logger.info("🧹 Shutting down all MCP sessions and clients...")

        if not self.initialized:
            logger.debug("Registry not initialized, nothing to shut down")
            return

        # Clean up exit stack if it exists
        if self.exit_stack:
            try:
                await asyncio.wait_for(
                    self.exit_stack.aclose(), timeout=self.connection_timeout
                )
                logger.debug("✅ Successfully closed AsyncExitStack")
            except asyncio.TimeoutError:
                logger.warning("⚠️ AsyncExitStack cleanup timed out")
            except Exception as e:
                logger.warning(f"⚠️ Error during exit stack cleanup: {str(e)}")
            self.exit_stack = None

        # Reset connection state
        await self._reset_connection_state()
        logger.info("✅ All MCP server resources cleaned up successfully")

    async def _execute_tool_with_retry(
        self,
        session: ClientSession,
        tool_name: str,
        actual_tool_name: str,
        server_name: str,
        args: Dict[str, Any],
    ) -> Any:
        """
        Execute a tool with retry logic.

        Args:
            session: The ClientSession to use
            tool_name: Original tool name (for logging)
            actual_tool_name: Actual tool name to call
            server_name: Server name (for logging)
            args: Arguments to pass to the tool

        Returns:
            Tool execution result

        Raises:
            ToolExecutionError: If all retries fail
        """
        last_error = None

        for attempt in range(self.retry_attempts):
            try:
                if attempt > 0:
                    logger.debug(
                        f"Retry attempt {attempt}/{self.retry_attempts-1} for tool {tool_name}"
                    )

                # Apply connection timeout to tool execution
                result = await asyncio.wait_for(
                    session.call_tool(actual_tool_name, args),
                    timeout=self.connection_timeout,
                )
                if attempt > 0:
                    logger.info(
                        f"Tool {tool_name} succeeded after {attempt+1} attempts"
                    )
                return result

            except Exception as e:
                last_error = e
                logger.warning(
                    f"Tool execution failed (attempt {attempt+1}/{self.retry_attempts}): {str(e)}"
                )

                # Don't sleep on the last attempt
                if attempt < self.retry_attempts - 1:
                    await asyncio.sleep(self.retry_wait_seconds)

        # If we get here, all retries failed
        error_msg = f"Error executing tool {tool_name} on server {server_name} after {self.retry_attempts} attempts: {str(last_error)}"
        logger.error(error_msg, exc_info=True)
        raise ToolExecutionError(error_msg) from last_error

    async def execute_tool(self, tool_name: str, args: Dict[str, Any]) -> Any:
        """
        Execute a tool on the appropriate server with retry logic.

        Args:
            tool_name: Name of the tool to execute
            args: Arguments to pass to the tool

        Returns:
            The result of the tool execution

        Raises:
            ValueError: If the tool or server is not found
            ToolExecutionError: If the tool execution fails after all retries
        """
        # Find the appropriate server for this tool
        if tool_name not in self.tool_to_server:
            raise ValueError(f"Unknown tool: {tool_name}")

        server_name = self.tool_to_server[tool_name]

        if server_name not in self.sessions:
            raise ValueError(f"No active session for server: {server_name}")

        # Get the actual tool name (strip server prefix if it was added)
        actual_tool_name = tool_name
        if tool_name.startswith(f"{server_name}_"):
            actual_tool_name = tool_name[len(server_name) + 1 :]

        logger.debug(f"Executing tool {tool_name} on server {server_name}")
        logger.debug(f"Tool arguments: {args}")

        session = self.sessions[server_name]
        return await self._execute_tool_with_retry(
            session, tool_name, actual_tool_name, server_name, args
        )

    #################
    # Health checks:
    #################
    # Note: These health check functions are not currently used in the main application flow,
    # which relies on FastAPI's lifespan for initialization and cleanup. They are preserved
    # here for future needs such as monitoring endpoints, periodic health checks during
    # long-running operations, or implementing reconnection mechanisms.

    async def check_server_health(self, server_name: str) -> bool:
        """
        Check if a specific server is healthy.

        Args:
            server_name: Name of the server to check

        Returns:
            True if the server is healthy, False otherwise
        """
        if server_name not in self.sessions:
            logger.warning(f"No active session for server: {server_name}")
            return False

        try:
            # Try a simple tool list to check connection with timeout
            session = self.sessions[server_name]
            await asyncio.wait_for(
                session.list_tools(), timeout=self.connection_timeout
            )
            logger.debug(f"Server {server_name} is healthy")
            return True
        except Exception as e:
            logger.error(f"Server {server_name} is not healthy: {str(e)}")
            return False

    async def check_all_servers_health(self) -> bool:
        """
        Check if all server connections are healthy.

        Returns:
            True if all servers are healthy, False otherwise
        """
        if not self.sessions:
            logger.warning("No active server sessions found")
            return False

        logger.debug(f"Checking health of {len(self.sessions)} server connections")
        healthy_servers = []
        unhealthy_servers = []

        for server_name in self.sessions:
            is_healthy = await self.check_server_health(server_name)
            if is_healthy:
                healthy_servers.append(server_name)
            else:
                unhealthy_servers.append(server_name)

        if unhealthy_servers:
            logger.warning(
                f"Found {len(unhealthy_servers)} unhealthy servers: {unhealthy_servers}"
            )
            return False

        logger.info(f"All {len(healthy_servers)} servers are healthy")
        logger.debug(f"Healthy servers: {healthy_servers}")
        return True


# Singleton instance
mcp_registry = MCPRegistry()
