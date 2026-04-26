# Creating Graph Configurations

This guide explains how to create and configure multi-agent graphs for the Legal Lens system. Graph configurations define how multiple agents work together to process user requests in a coordinated workflow.

## Graph Configuration Structure

Graph configurations are defined in YAML files located in the `app/agents/` directory. The primary configuration file is `multi_agent_graph.yaml`, which contains definitions for all available graphs in the system.

Each graph configuration consists of three main sections:

1. **Description**: A brief explanation of what the graph does, could be useful for developer or later on in generating docs.
   - We could enrich also with `tags` for documentation purpose.
2. **Nodes**: A list of agent profiles that participate in the graph.
3. **Edges**: Connections between nodes that define the flow of information.
   - If you leave this empty `edges: []` the builder will assume it is a sequential graph, and create a graph of the nodes connected to each other in the order you wrote them in the YAML file.

Here's the basic structure of a graph configuration:

```yaml
graphs:
  graph_name:
    description: "A brief description of what this graph does"
    nodes:
      - name: agent_profile_1
      - name: agent_profile_2
    edges:
      - source: agent_profile_1
        target: agent_profile_2
        condition: always
      - source: agent_profile_2
        target: "__end__"
        condition: some_custom_conditional_function
```

## Graph Components

### Description

The description provides a brief explanation of what the graph does and its purpose. This helps document the graph's functionality for other developers.

### Nodes

Nodes represent the agent profiles that participate in the graph. Each node is an agent profile defined in the `app/agents/profiles/` directory. The agent profiles are referenced by their filename without the `.yaml` extension.

For more information on creating agent profiles, see [Creating Agent Profiles](creating_agent_profiles.md).

> **Important**: If you don't specify any nodes, the builder will raise an error.

### Edges

> **Important**: If you don't specify any edges, the builder will assume a sequential flow and create a linear graph of the nodes.

Edges define the connections between nodes and the flow of information through the graph. Each edge has three components:

1. **source**: The node where the edge starts.
2. **target**: The node where the edge ends.
3. **condition**: A condition function that determines whether the edge should be followed.

The `target` can be either another node or the special value `"__end__"` to indicate the end of the graph.

If it is the last node, you could leave the `target` out and the builder will automatically add it as the last node.

The `condition` refers to a function defined in the `app/llm/graph/conditions.py` module. Currently, the system supports the following conditions:

- `always`: Always follow this edge (default for sequential flows)

You can also leave the `condition` out, and the builder will assume the condition is always true.

In the future, more complex conditions can be added to implement branching logic.

## State Management

The graph uses a shared `ConversationState` object to pass information between nodes. This state contains:

1. **messages**: A list of messages exchanged between agents.
2. **user_input**: The original user input.
3. **final_output**: The final response to return to the user.
4. **context**: A dictionary for storing shared data between agents.

Agents can read from and write to this shared state, allowing them to build on each other's work. For example, the geocode agent can add location coordinates to the context, which the weather agent can then use to fetch weather information.

Sample Mermaid on the flow, with an example of our current graph:

```mermaid
graph TD
  A[User Input] --> B[Set user_input in state]
  B --> C[geocode_agent]
  C --> D[Save coords to state.tools.geocode_tool]
  D --> E[weather_agent]
  E --> F[Read coords from state.tools.geocode_tool]
  F --> G[Call weather_tool with coords]
  G --> H[Save weather to state.tools.weather_tool]
  H --> I[Set final_output in state]
  I --> J[Return response to user]
```

## Creating a New Graph

To create a new graph configuration, follow these steps:

1. Ensure all required agent profiles are created in the `app/agents/profiles/` directory.
2. Add a new entry to the `graphs` section in `app/agents/multi_agent_graph.yaml`.
3. Define the nodes (agent profiles) that will participate in the graph.
4. Define the edges that connect the nodes.
5. Test the graph by sending requests with the graph name.

### Example: Creating a Single-Agent Graph

Even for a single agent, you need to create a graph configuration. Here's an example of a simple single-agent graph:

```yaml
graphs:
  research_assistant_graph:
    description: "A graph with a single research agent that can search and summarize information"
    nodes:
      - name: research_agent
    edges:
      - source: research_agent
```

In this example, the graph has only one node (`research_agent`) that processes the request and then ends the graph.

### Example: Creating a Multi-Agent Graph

Here's an example of a more complex multi-agent graph for a travel planning assistant:

```yaml
graphs:
  travel_planner_graph:
    description: "A graph that helps users plan trips by coordinating multiple specialized agents"
    nodes:
      - name: destination_agent
      - name: flight_agent
      - name: hotel_agent
      - name: activity_agent
      - name: itinerary_agent
    edges:
      # First, the destination agent processes the request to understand the travel destination
      - source: destination_agent
        target: flight_agent
        condition: always
        
      # Then, the flight agent provides flight options
      - source: flight_agent
        target: hotel_agent
        condition: always
        
      # Next, the hotel agent provides accommodation options
      - source: hotel_agent
        target: activity_agent
        condition: always
        
      # The activity agent suggests things to do at the destination
      - source: activity_agent
        target: itinerary_agent
        condition: always
        
      # Finally, the itinerary agent compiles all information into a travel plan
      - source: itinerary_agent
        target: "__end__"
        condition: always
```

In this example, the graph has five nodes that work together to create a complete travel plan. Each agent specializes in a different aspect of travel planning, and the edges define a sequential flow from one agent to the next.

## Using the Graph

To use a graph, specify its name in the API request:

```json
{
  "message": "What's the weather like in Paris?",
  "graph_name": "weather_assistant_graph",
  "chat_history": []
}
```

The system will load the specified graph configuration, instantiate the required agents, and execute the graph with the provided input.

## Advanced Graph Features

### Conditional Routing

The system is build already to support:

- Routing based on conditions, if your condition function is True it moves to the next node in the flow.
- It also support dynamic routing, where you can specify a fallback node to move to if the condition is False.
  - If you don't add a `fallback` node it will point to the terminate node (`END`) if the condition evaluate as False.

You can see in the following diagram how this actually work, using an imaginary sceniro for showcasing:

```mermaid
flowchart TD
    UserInput([User Input])
    AskLocation[ask_location node]
    GeocodeAgent[geocode_agent node]
    WeatherAgent[weather_agent node]
    End([END])

    UserInput --> AskLocation

    AskLocation -- needs_location_info = True --> GeocodeAgent
    AskLocation -- needs_location_info = False --> WeatherAgent

    GeocodeAgent --> WeatherAgent
    WeatherAgent --> End
```

Here is an example:

```yaml
edges:
  - source: weather_agent
    target: clothing_recommendation_agent
    condition: has_weather_data
  - source: weather_agent
    target: error_handling_agent
    condition: missing_weather_data
```

To implement this, you would need to:

1. Define new condition functions in `app/llm/graph/conditions.py`
2. Update the graph configuration to use these conditions
3. Ensure the agents properly update the shared state with the information needed for the conditions

If you don't add a condition attribute to the edge, then the graph loader will assume the condition is always true.

### Asynchronous Processing

The system fully supports both synchronous and asynchronous execution of agents within the LangGraph framework. The execution mode is determined by the `is_async` flag in agent profiles and by the presence of async-only tools.

#### How Asynchronous Execution Works

1. When the GraphLoader builds the LangGraph StateGraph, it detects whether any nodes require asynchronous execution.
2. If any node in the graph has `is_async: True` in its profile or includes async-only tools, the entire graph will be executed in asynchronous mode.
3. The system automatically handles the switching between synchronous and asynchronous execution modes.

#### Benefits of Asynchronous Execution

- **Performance**: Async execution can significantly improve performance for I/O-bound operations (API calls, database queries).
- **Responsiveness**: The system can remain responsive even during long-running operations.
- **Scalability**: Async execution handles more concurrent requests with fewer resources.

#### Example: Enabling Async Execution in a Graph

To enable async execution for a specific agent in your graph, add the `is_async: True` flag to its profile:

```yaml
# app/agents/profiles/api_agent.yaml
system: |
  You are an API agent that...

human: "{input}"

is_async: True  # Explicitly enable async execution for this agent

tools:
- name: async_api_tool
  module: app.tools.api_tool
  class: AsyncAPITool
```

Alternatively, async execution will be automatically enabled if the agent uses any async-only tools.

## Frontend Usage

Keep in-mind, the StreamLit UI in this project is for testing purposes.

The current implmentation of the UI in this project will automitcally fetch all graph names from the `multi_agent_graph.yaml` file, and use each graph name as a seperate tab meaning seperate agent/flow from user perspective.

## Conclusion

Graph configurations provide a powerful way to orchestrate multiple specialized agents to work together on complex tasks. By defining the nodes and edges in a YAML file, you can create sophisticated multi-agent workflows without writing custom code for each use case.

Remember that each agent in the graph must have a corresponding agent profile, and all agents must be designed to work with the shared `ConversationState` object to pass information between nodes.
