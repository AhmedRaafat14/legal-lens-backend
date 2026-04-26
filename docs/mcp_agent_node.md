# MCP Agent Node Documentation

## Overview

The MCP (Model Context Protocol) Agent Node is a LangGraph-compatible component that enables the Legal Lens to interact with external MCP servers. These servers provide specialized tools and capabilities that extend the functionality of the system.

This architecture is built on two main components:

1. **MCPRegistry**: A central singleton that manages server connections and tool discovery
2. **McpAgentNode**: A LangGraph node that interfaces with the registry to execute tools

Together, these components allow the system to:

1. Connect to multiple MCP servers simultaneously
2. Discover and manage available tools from each server
3. Execute tools on the appropriate server based on user input
4. Handle errors and connection retries with robust recovery mechanisms
5. Integrate seamlessly with the LangGraph workflow architecture

## Architecture

The MCP system follows a layered architecture with clear separation of concerns:

### MCPRegistry

- Singleton pattern for centralized connection management
- Handles server connections with robust retry logic
- Maintains a registry of all available tools across servers
- Provides tool execution with automatic server routing
- Manages lifecycle of server connections

### McpAgentNode

- Follows the project's LangGraph architecture
- Loads its configuration from a YAML profile
- Uses the BaseProfileLoader for model, prompt, and configuration management
- Processes ConversationState and updates it with results
- Interfaces with MCPRegistry for tool execution

## How It Works

### Application Startup

1. During application initialization (in FastAPI's lifespan):
   - `MCPRegistry` connects to all configured MCP servers
   - It collects and indexes available tools from each server
   - Handles any tool name collisions by prefixing with server names
   - Prepares the execution environment for subsequent requests

### Request Processing

1. When a user query is received, the `McpAgentNode`:
   - Retrieves all available tools from the registry
   - Presents these tools to the LLM model
   - Processes the user input with the model
   - Routes any tool calls to the appropriate server via the registry
   - Returns the results back to the conversation flow

### Robust Execution

1. The `MCPRegistry` provides several resilience features:
   - Automatic server selection based on tool names
   - Configurable retry logic for tool execution
   - Detailed error messages for debugging
   - Proper resource management with `AsyncExitStack`

## Adding New MCP Servers

Adding new MCP servers to the system is straightforward and requires only configuration changes, not code modifications.

### Step 1: Update the MCP Configuration File

Edit the `app/config/mcp_config.json` file to add your new server. The configuration follows this structure:

```json
{
  "mcpServers": {
    "server-name": {
      "command": "command-to-start-server",
      "args": ["array", "of", "command", "arguments"],
      "env": {
        "ENV_VARIABLE1": "value1",
        "ENV_VARIABLE2": "value2"
      }
    }
  }
}
```

### Step 2: Server Configuration Parameters

For each MCP server, you need to specify:

1. **server-name**: A unique identifier for the server (used as the key in the JSON)
2. **command**: The command to start the server (typically "npx" for Node.js packages)
3. **args**: Array of command-line arguments:
   - `-y`: Automatically answer yes to prompts (recommended)
   - Package name (e.g., `@modelcontextprotocol/server-name`)
4. **env**: Environment variables required by the server:
   - API keys
   - Configuration settings
   - Other environment-specific values

### Example: Adding a Weather API Server

Here's an example of adding a weather API server:

```json
{
  "mcpServers": {
    "existing-server": { ... },
    
    "weather-api": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-weather-api"],
      "env": {
        "WEATHER_API_KEY": "your-api-key-here"
      }
    }
  }
}
```

Some external [MCP Servers](https://mcpservers.org/) you can play with on your machine.

### Using Environment Variables

The MCPRegistry system supports using environment variables in your MCP server configurations, allowing you to keep sensitive values like API keys out of your code repository.

#### Placeholder Syntax

To use an environment variable in your configuration, use the `${VARIABLE_NAME}` syntax:

```json
{
  "mcpServers": {
    "my-server": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-name"],
      "env": {
        "API_KEY": "${MY_API_KEY}"
      }
    }
  }
}
```

#### How Environment Variables Work

1. The MCPRegistry looks for placeholders in the format `${VARIABLE_NAME}` in your configuration
2. It then retrieves the corresponding value from the application's centralized configuration system
3. The environment variable must be defined in the `AppConfig` class and available in your `.env` file
4. If the variable is found, its value replaces the placeholder; otherwise, a warning is logged

This approach follows the project's architecture pattern of using centralized configuration management rather than direct environment variable access. It leverages Pydantic's validation capabilities and ensures consistent configuration throughout the application.

#### Available MCP Configuration Values

The following MCP-specific configuration values are available:

| Environment Variable | Description | Default |
|---------------------|-------------|--------|
| `GOOGLE_MAPS_API_KEY` | API key for Google Maps server | None |
| `MCP_MAX_RETRIES` | Maximum number of connection/execution retry attempts | 3 |
| `MCP_RETRY_DELAY` | Delay in seconds between retry attempts | 1.0 |
| `MCP_CONNECTION_TIMEOUT` | Timeout in seconds for MCP server operations | 10.0 |

## Troubleshooting

Common issues when adding new MCP servers:

1. **Connection Errors**: Verify the package name is correct and publicly available.
2. **Missing API Keys**: Ensure all required environment variables are provided.
3. **Tool Execution Errors**: Check that the API keys are valid and have the necessary permissions.

## Best Practices

1. Use descriptive names for your servers that indicate their functionality.
2. Store sensitive API keys in environment variables rather than hardcoding them.
3. Test new servers thoroughly before deploying to production.
4. Monitor server connections and tool execution in logs for any issues.

## Related Components

The MCP system works in conjunction with:

- `mcp_registry.py`: Central singleton for managing MCP connections and tool execution
  - Handles server connections with robust retry logic
  - Provides tool execution with automatic server routing
  - Manages environment variable replacement
- `app/core/config.py`: Centralized configuration with Pydantic validation
  - Defines environment variables used by MCP servers
  - Provides type validation and default values
- `FastAPI`: Manages the lifecycle of the MCP registry

## Conclusion

The MCP Agent Node provides a flexible and extensible way to incorporate external tools and services into the Legal Lens system. By simply updating the configuration file, you can add new capabilities without modifying any code.
