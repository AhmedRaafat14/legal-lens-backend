# Project Design & Architecture

This document outlines the design philosophy, architecture, and component interactions of the Legal Lens system. The architecture is designed to balance simplicity, extensibility, and developer productivity - mainly focusing on building LLM-powered tools and APIs.

## Design Goals

The architecture follows these key design principles:

* **Modularity**: Each component (API, LLM, UI, Tools) has its own clear responsibility
* **OOP Paradigm**: Encourages clean separation of concerns and improves testability
* **Extensibility**: Easily add new tools, agent profiles, and endpoints
* **Decoupling**: UI components are decoupled from the backend for flexibility
* **Configurability**: Agent behaviors and tool availability are defined in configuration files
* **Asynchronicity**: Support for both synchronous and asynchronous execution paths
* **Orchestration**: LangGraph-based workflow management for multi-agent systems

## Folder Overview

Project folders are broken down into:

* `app/api/`: Versionied FastAPI endpoints.
* `app/core/`: Shared components, such as config, logging, auth, and env loading.
* `app/tools/`: Tools wrapper that interacts with external APIs.
* `app/services/`: Holds business logic, parameter extraction, or orchestration if needed.
* `app/llm/`: Interacts with Amazon Bedrock, tool chaining, & prompt management.
* `app/py_models/`: Pydantic models for structured input/output across layers.
* `app/ui/`: StreamLit UI with static assets (CSS, JS).
* `app/agents/profiles/`: Defines agent profile which contains: system & human prompts, and also tools available to that agent.
* `tests/`: Holds the components tests.
* `docs/`: Holds the project documentation.
* `.env`: Environment variables.
* `Makefile`: Holds development tasks such as linting, run tests, formating...etc.

## Project Structure

Here is a breakdown of the project folder structure with a brief overview of each component:

```text
legal-lens-backend/
├── app/
│   ├── api/                        # FastAPI route definitions
│   │   └── v1/
│   │       ├── endpoints/          # Our endpoints thet the clients interact with
│   ├── core/                       # Our application core settings such as config, logging, auth, and env loading
│   ├── agents/
│   │   ├── profiles/               # Agents profiles with prompts configs and tools
│   ├── tools/                      # Tools that our AI agents use to perform actions
│   ├── services/
│   │   └── query_processor.py      # Orchestrates chat logic and tool execution
│   ├── llm/
│   │   ├── graph/                  # LangGraph configurations
│   ├── py_models/                  # Our Pydantic models for request/response validation
│   ├── ui/                         # Our Streamlit UI
│   └── main.py                     # FastAPI app entrypoint
├── tests/                          # Test files
├── docs/                           # Project documentation
├── .env                            # Environment variables
├── Makefile                        # Run, format, lint, test, etc.
├── requirements.txt                # Simple dependency management
├── README.md
```

## Community Inspirations

As seems as this structure is oppoinated, it was actually inspired by some of the Python community project structures, and tried to follow the best practices, and here are some of the inspirations we took from some community standards:

* **[FastAPI Full-Stack Template](https://github.com/tiangolo/full-stack-fastapi-postgresql)**: API versioning, seperation of core/services.
* **[Hypermodern Python](https://cjolowicz.github.io/posts/hypermodern-python-01-setup/)**: Logging setup, focus on quality & tooling.
* **[Clean Architecture Concepts](https://github.com/Robert-96/fastapi-clean-architecture)**: Seperation of concerns.

### Tooling Choices

* **FastAPI** for performant API development.
* **Streamlit** for lightweight UI layer.
* **Amazon Bedrock** for LLM models user and interactions.
* **requirements.txt** for dependency management, simple as it is. No need for complex ones like Poetry.
* **Makefile** to unify development experience and automate tasks.

## System Architecture

The Legal Lens system follows a modular architecture with clear separation of concerns. The system is designed around these key components:

1. **API Layer**: FastAPI endpoints that handle HTTP requests and responses
2. **Service Layer**: Business logic that orchestrates the flow between API and LLM
3. **LLM Layer**: Interaction with AWS Bedrock and tool execution
   * **Graph Management**: LangGraph-based orchestration for multi-agent workflows
   * **Node Management**: BaseNode implementation with dual sync/async interfaces
   * **Agent Execution**: Execution of LLM agents with tools in both sync and async modes
4. **Tools Layer**: Implementations of specific capabilities with support for both synchronous and asynchronous execution
5. **Models Layer**: Pydantic models for request/response validation
6. **Configuration Layer**: Environment variables, agent profiles, and graph configurations

### Component Interactions

The system components interact in the following ways:

1. **API → Service**: The API layer receives requests and delegates to the service layer
2. **Service → LLM**: The service layer manages chat history and calls the LLM layer
   * Detects whether to use sync or async processing based on graph configuration and tools
3. **LLM → Graph**: For multi-agent workflows, queries are processed through a LangGraph workflow
   * Automatically routes between agent nodes based on defined conditions
   * Maintains shared conversation state across all nodes
4. **LLM → Tools**: Agent nodes determine which tools to use and call them
   * Tools can be executed synchronously or asynchronously based on their implementation
5. **Tools → External APIs**: Tools interact with external services and return structured data
   * Async tools use non-blocking calls for improved performance
6. **LLM → Service**: After processing through the graph, final output is returned to the service layer
7. **Service → API**: The service layer returns structured responses to the API layer

### Request Flow

When a user sends a message, it follows this flow through the system:

```mermaid
sequenceDiagram
  participant UI as Streamlit UI
  participant API as FastAPI Endpoint
  participant Service as QueryProcessor
  participant Graph as LangGraph
  participant Agent1 as First AgentNode
  participant Agent2 as Second AgentNode
  participant Tool as Tool (e.g., WeatherTool)
  participant External as External API

  UI->>API: POST /chat with user message
  API->>Service: Process ChatRequest
  Service->>Graph: Execute graph with message and history
  
  %% First Agent Processing
  Graph->>Agent1: Process ConversationState
  Agent1->>Agent1: Analyze message to determine tool
  Agent1->>Tool: Execute tool with extracted parameters
  Tool->>External: Call external API (sync or async)
  External-->>Tool: Return data
  Tool-->>Agent1: Return structured result
  Agent1-->>Graph: Return updated ConversationState
  
  %% Conditional Routing to Second Agent
  Graph->>Agent2: Route to next agent with updated context
  Agent2->>Agent2: Process with context from previous agent
  Agent2-->>Graph: Return final ConversationState
  
  Graph-->>Service: Return final output from graph execution
  Service-->>API: Return ChatResponse
  API-->>UI: JSON response with final answer
```

## Asynchronous Execution Architecture

The system supports both synchronous and asynchronous execution modes throughout the stack, enabling improved performance and responsiveness, especially for I/O-bound operations.

### Dual Interface Pattern

All key components implement a dual interface pattern supporting both synchronous and asynchronous execution:

1. **BaseNode**: Abstract base class with both `process()` and `aprocess()` methods
   * Automatically selects the appropriate method based on the `is_async` flag
   * Provides methods to create appropriate callable functions for LangGraph integration

2. **BaseTool**: Base tool class with both `_run()` and `_arun()` methods
   * Tools can implement either one or both interfaces
   * System auto-detects async-only tools and configures nodes accordingly

3. **GraphLoader**: Automatically detects if any nodes require async execution
   * Sets graph execution mode based on configuration and tools
   * Propagates async status to QueryProcessor for appropriate execution

### Execution Mode Selection

The execution mode is determined through several mechanisms:

1. **Explicit Configuration**: Agent profiles can explicitly set `is_async: True`
2. **Tool Detection**: System automatically sets async mode if any tools are async-only
3. **Propagation**: If any node in a graph requires async execution, the entire graph runs in async mode

### Data Passing Optimizations

The system includes optimizations for passing data between agents:

1. **Direct Variable Access**: Critical data like geocode coordinates are extracted from the tools context and added directly to agent inputs
2. **Simplified Prompts**: Agent prompts use direct input variables instead of requiring complex context navigation
3. **Consistent State Structure**: The ConversationState provides a standardized way to share data between nodes

### Benefits

* **Performance**: Significant performance improvements for I/O-bound operations
* **Scalability**: Better handling of concurrent requests and external API calls
* **Flexibility**: Easy switching between sync and async modes without code changes
* **Developer Experience**: Unified interface for both execution modes
