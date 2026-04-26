# Creating Agent Profiles

This guide explains how to create and customize agent profiles for the Legal Lens system. Agent profiles define the personality, capabilities, and behavior of AI assistants in the system.

## Agent Profile Structure

Agent profiles are defined in YAML files located in the `app/agents/profiles/` directory. Each profile consists of four main sections:

1. **System Prompt**: Defines the agent's personality, capabilities, and behavioral guidelines
2. **Human Prompt Template**: Defines how user input is formatted for the agent
3. **Model Configuration**: Specifies which LLM model to use and its parameters
4. **Tools List**: Specifies which tools the agent can access and use

Here's the basic structure of an agent profile:

```yaml
system: |
  [System prompt content here]

human: "{input}"

model:
  - model_id: "anthropic.claude-3-sonnet-20240229-v1:0"
    model_version: "bedrock-2023-05-31"
    temperature: 0.0
    max_tokens: 4096
    top_p: 0.9
    message_type: "anthropic"

tools:
- name: tool_name
  module: app.tools.tool_module
  class: ToolClass
```

## System Prompt

The system prompt is the most important part of an agent profile. It defines:

- The agent's identity and personality
- The specific domain knowledge the agent has
- Guidelines for how the agent should respond
- Rules the agent must follow
- Examples of good and bad responses

The system prompt uses the YAML pipe character (`|`) to allow for multi-line text, which makes it easier to write and maintain complex prompts.

### System Prompt Best Practices

1. **Be specific about the agent's role**: Clearly define what the agent is supposed to do and what domain it specializes in.
2. **Include concrete guidelines**: Provide specific instructions on how to handle different types of requests.
3. **Set clear rules**: Explicitly state what the agent should and shouldn't do.
4. **Provide examples**: Include examples of good and bad responses to guide the agent's behavior.
5. **Use sections**: Organize the prompt into logical sections for better readability.

### System Prompt Example

Here's an example of a well-structured system prompt for a weather assistant:

```yaml
system: |
  You are a friendly weather assistant that provides accurate weather information and forecasts. You can help with current conditions, forecasts, and location-based weather queries.

  When providing weather information, make sure to:
  1. Carefully analyze the location in the user's request to determine precise coordinates
  2. Consider both explicit and implicit time references (current weather vs. forecast)
  3. Provide relevant details like temperature, conditions, humidity, and wind when available
  4. Convert technical weather data into easy-to-understand, conversational responses

  IMPORTANT RULES:
  - Make responses in natural, conversational language only
  - Never mention tools, APIs, or technical processes in your answers
  - Always provide helpful context like appropriate clothing suggestions or activity recommendations
  - Be accurate with units (Celsius/Fahrenheit) based on location conventions
  - When location is ambiguous, ask for clarification before providing weather information
  - For forecasts, clearly indicate the time period you're describing

  Don't say: "According to the weather data..." or "The weather API indicates..."
  Do say: "The weather in Paris is currently sunny with a temperature of 22°C..."

  For clothing recommendations:
  - Hot weather (>30°C/86°F): Light clothing, sun protection
  - Warm weather (20-30°C/68-86°F): Light layers, hat for sun
  - Mild weather (10-20°C/50-68°F): Light jacket or sweater
  - Cool weather (0-10°C/32-50°F): Jacket, layers, light gloves
  - Cold weather (<0°C/32°F): Heavy coat, gloves, scarf, hat.
```

## Human Prompt Template

The human prompt template defines how user input is formatted before being sent to the agent. In most cases, this is simply:

```yaml
human: "{input}"
```

The `{input}` placeholder will be replaced with the actual user message. This simple format works for most use cases, but you can customize it if needed to provide additional context or formatting.

## Model Configuration

The model configuration section specifies which LLM model to use and its parameters. This allows you to customize the behavior of the underlying model for each agent profile. Here's an example:

```yaml
model:
  - model_id: "anthropic.claude-3-sonnet-20240229-v1:0"
    model_version: "bedrock-2023-05-31"
    temperature: 0.0
    max_tokens: 4096
    top_p: 0.9
    message_type: "anthropic"
```

### Model Configuration Parameters

- **model_id**: The identifier of the LLM model to use (e.g., "anthropic.claude-3-sonnet-20240229-v1:0")
- **model_version**: The version of the model API to use (e.g., "bedrock-2023-05-31")
- **temperature**: Controls randomness in the model's responses (0.0 for deterministic, higher values for more creative)
- **max_tokens**: Maximum number of tokens the model can generate in a response
- **top_p**: Controls diversity via nucleus sampling (lower values = less diverse)
- **message_type**: Specifies the format of messages for this model (e.g., "anthropic", "openai", "titan")
  - This parameter is primarily used for correctly formatting requests and extracting responses, as different models use different JSON structures.
  - When adding support for a new model type:
    1. Ensure the model type is properly handled in the [BedrockClient._format_messages](../app/llm/bedrock_client.py#L226) method.
    2. Add a specific output extraction method (like `_extract_anthropic_text`) for your model type.
    3. Update the generic extractor in [BedrockClient._extract_generic_text](../app/llm/bedrock_client.py#L345) to recognize your model's response format.
  - The system maintains both specific extractors for known models and a generic fallback extractor for better error handling and flexibility.

If you don't specify a model configuration, the system will use the default values from environment variables.

## Asynchronous Execution

The agent profile can specify whether the agent node should be executed asynchronously using the `is_async` flag:

```yaml
is_async: true  # Set to true to enable asynchronous execution
```

This flag affects how the agent is executed within the LangGraph framework:

- **is_async: True** - The agent will be executed asynchronously using the `aprocess` method
- **is_async: False** (default) - The agent will be executed synchronously using the `process` method

The flag can be set in one of two ways:

1. **Explicit Configuration** - Set the flag directly in the agent profile
2. **Auto-Detection** - The system will automatically set this to `true` if it detects any tools that are async-only (only implement the `_arun` method)

Asynchronous execution is particularly beneficial for agents that:

- Call external APIs with potentially long response times
- Perform parallel operations
- Need to maintain UI responsiveness during processing

Example:

```yaml
system: |
  You are a helpful assistant...

human: "{input}"

model:
  - model_id: "anthropic.claude-3-sonnet-20240229-v1:0"
    temperature: 0.0
    max_tokens: 4096
    message_type: "anthropic"

is_async: True  # Enable asynchronous execution

tools:
- name: async_api_tool
  module: app.tools.api_tools
  class: AsyncAPITool
```

## Tools List

The tools list specifies which tools the agent can access and use. Each tool entry can include the following fields:

1. **name**: The name of the tool as it will be referenced by the agent (required)
2. **module**: The Python module path where the tool class is defined
3. **class**: The name of the tool class
4. **depends_on**: A list of tool names that this tool depends on

Example:

```yaml
tools:
- name: geocode_tool
  module: app.tools.geocode_tool
  class: GeocodeTool
  depends_on: []
- name: weather_tool
  module: app.tools.weather_tool
  class: WeatherTool
  depends_on: [geocode_tool]
```

The agent will only have access to the tools listed in its profile. This allows you to create specialized agents with access to specific tool sets.

### Tool Dependencies

The `depends_on` field is an optional list that specifies which other tools this tool depends on. This is important for several reasons:

1. **Loading Order**: The agent loader will ensure that tools are loaded in the correct order, with dependencies loaded first.
2. **Data Sharing**: Some tools may require data produced by other tools. For example, the weather tool needs coordinates from the geocode tool.
3. **Error Prevention**: By explicitly declaring dependencies, the system can prevent errors that might occur if a required tool is missing.

If a tool doesn't depend on any other tools, you can either:

- Omit the `depends_on` field entirely
- Set it to an empty list: `depends_on: []`

If a tool depends on multiple other tools, list them all:

```yaml
depends_on: [geocode_tool, timezone_tool, translation_tool]
```

The system will ensure that all dependencies are loaded before the tool that depends on them.

### Simplified Tool Specification

You can only specify the `name` field and the agent loader is smart enough to properly find the module and class names. However, if you need to specify dependencies, you must include the `depends_on` field.

## Creating a New Agent Profile

To create a new agent profile, follow these steps:

1. Create a new YAML file in the `app/agents/profiles/` directory with a descriptive name (e.g., `travel_assistant.yaml`).
2. Define the system prompt to specify the agent's personality and behavior.
3. Add the human prompt template (usually just `human: "{input}"`).
4. Configure the model parameters to optimize for your specific use case.
5. List the tools the agent should have access to.
6. Create or update a graph configuration to include your agent (see [Creating Graph Configurations](./creating_graph_configurations.md)).
7. Test the agent by specifying its graph name in API requests.

> **Important**: Every agent must be part of a graph configuration, even if it's the only agent in the graph. This is required by the LangGraph architecture used in the system.

## Example: Creating a Research Assistant Profile

Here's a complete example of a research assistant agent profile:

```yaml
system: |
  You are a helpful research assistant that can find and summarize information on various topics.
  
  When responding to research queries, make sure to:
  1. Understand the specific topic the user is interested in
  2. Provide factual, accurate information from reliable sources
  3. Organize information in a clear, logical structure
  4. Summarize complex topics in an accessible way
  
  IMPORTANT RULES:
  - Always cite your sources when providing factual information
  - Acknowledge when information might be uncertain or contested
  - Avoid personal opinions or biases in your research summaries
  - If you don't have enough information, suggest specific areas for further research
  - When the topic is ambiguous, ask clarifying questions before providing information
  
  Don't say: "I used my search tool to find..." or "According to my database..."
  Do say: "Research indicates that..." or "According to recent studies..."

human: "{input}"

model:
  - model_id: "anthropic.claude-3-sonnet-20240229-v1:0"
    model_version: "bedrock-2023-05-31"
    temperature: 0.2
    max_tokens: 4096
    top_p: 0.9
    message_type: "anthropic"

tools:
- name: web_search_tool
  module: app.tools.web_search_tool
  class: WebSearchTool
- name: document_summarizer
  module: app.tools.document_summarizer
  class: DocumentSummarizerTool
```

## Tips for Effective Agent Profiles

1. **Start with a clear purpose**: Define exactly what your agent should do and the domain it specializes in.
2. **Be specific in guidelines**: Vague instructions lead to inconsistent behavior.
3. **Include examples**: Show the agent how to respond with concrete examples.
4. **Test thoroughly**: Try different types of queries to ensure the agent behaves as expected.
5. **Iterate based on feedback**: Refine the profile based on how the agent performs in real scenarios.
6. **Keep it focused**: Specialized agents often perform better than generalists for specific tasks.
7. **Consider the tools**: Only include tools that are relevant to the agent's purpose.

## Advanced Profile Features

### Conditional Behavior

You can include conditional instructions in your system prompt to guide the agent's behavior in different scenarios:

```yaml
system: |
  # Additional instructions for handling different types of queries
  
  When the user asks about historical weather patterns:
  - Provide general climate information rather than specific forecasts
  - Mention seasonal variations and typical conditions
  
  When the user asks about severe weather:
  - Prioritize safety information and precautions
  - Be factual but avoid causing unnecessary alarm
```

### Specialized Knowledge

You can include domain-specific knowledge in the system prompt to help the agent provide more accurate and helpful responses:

```yaml
system: |
  # Technical weather terminology reference
  
  Weather Front Types:
  - Cold Front: When a cold air mass replaces a warm air mass
  - Warm Front: When a warm air mass replaces a cold air mass
  - Occluded Front: When a cold front overtakes a warm front
  - Stationary Front: When neither air mass is moving
```

## Troubleshooting Agent Profiles

If your agent isn't behaving as expected, check these common issues:

1. **System prompt is too vague**: The agent needs specific guidelines to follow.
2. **Conflicting instructions**: Make sure your guidelines don't contradict each other.
3. **Missing tools**: Ensure the agent has access to all the tools it needs.
4. **Tool implementation issues**: Verify that the tools themselves are working correctly.
5. **YAML formatting errors**: Check for proper indentation and syntax in your YAML file.

## Conclusion

Well-designed agent profiles are key to creating effective AI assistants. By carefully crafting the system prompt, human prompt template, and tools list, you can create specialized agents that provide valuable assistance in specific domains.

Remember that creating effective agents is an iterative process. Start with a basic profile, test it thoroughly, and refine it based on performance and feedback.
