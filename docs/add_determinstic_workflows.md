# Deterministic Workflows in Legal Lens

## Overview

The Legal Lens platform has been extended with support for deterministic tool-based workflows. This approach allows for predictable, structured processing paths that follow a predefined sequence of operations without relying on complex agent decision-making for every step.

## Design Philosophy

The deterministic workflow architecture follows a clear separation of concerns, splitting the traditional monolithic agent approach into specialized components:

1. **Interpreter Node**: Extracts structured data from natural language inputs
2. **Tool Nodes**: Execute specific operations with well-defined inputs and outputs
3. **Synthesizer Node**: Generates natural language responses from tool outputs

This design offers several key advantages:

- **Predictable Execution**: Workflows follow a predetermined path
- **Reduced Hallucinations**: Each component has a narrowly defined responsibility
- **Improved Reliability**: Direct data passing between nodes eliminates complex context navigation
- **Better Maintainability**: Components can be tested and updated independently

## How It Works

### Core Components

#### 1. Interpreter Node

- Receives user input and extracts structured variables using an LLM
- Stores these variables in the shared ConversationState context
- YAML profile defines the prompt template and model configuration
- Translates natural language to structured data for downstream tools

#### 2. Tool Node

- Wraps a single tool from the `app/tools` directory
- Automatically resolves its input requirements from the context
- Can declare dependencies on other nodes to ensure proper execution order
- Adds outputs back to the shared context for downstream nodes
- Makes structured tool output available to other tools

#### 3. Synthesizer Node

- Takes all accumulated tool outputs from the context
- Generates a coherent, natural language response
- YAML profile defines the response generation prompt
- Ensures responses maintain a consistent tone and style

### Workflow Execution

1. A user query is passed to the entry node (Interpreter)
2. The Interpreter extracts and structures relevant variables
3. Tool Nodes execute in sequence, with each tool receiving inputs from the context
4. The Synthesizer generates the final response based on all tool outputs
5. The LangGraph handles the flow between nodes based on edge conditions

## Benefits and Possibilities

### Key Benefits

- **Improved Reliability**: By removing agent decision-making from the execution path, workflows become more predictable and reliable
- **Specialized Components**: Each node has a focused responsibility, making the system easier to debug and extend
- **Resource Efficiency**: Lighter-weight LLM calls for structured tasks, saving on token usage
- **Flexible Data Flow**: Variables can be passed directly between tools without complex context navigation
- **Compatibility**: Works alongside existing agent-based approach

### Possibilities

- **Complex Multi-Tool Sequences**: Create workflows that combine multiple tools in specific sequences
- **Conditional Branching**: Add condition functions to create dynamic workflow paths
- **Hybrid Workflows**: Mix deterministic tool sequences with agent-based decision nodes
- **Tool Composition**: Build complex capabilities from simple, reliable tool components
- **Specialized User Experiences**: Create purpose-built workflows for specific use cases

## Adding New Workflows

### Step 1: Create Profile YAML Files

Every workflow requires interpreter and synthesizer profiles. Create these in `app/agents/profiles/`:

**Interpreter Profile (e.g., `product_search_interpreter_agent.yaml`)**:

```yaml
prompt:
  system: |
    Your role is to extract structured product search parameters from user queries.
    Parse the user's message and extract the following information in JSON format:
    - product_type: The type of product being searched for
    - price_range: The price range, if specified
    - features: Key features the user is looking for
    
    Return ONLY a JSON object with these fields, nothing else.
  human: |
    User query: {user_input}

is_sync: False

model:
  model_id: anthropic.claude-3-sonnet-20240229-v1:0
  temperature: 0.0
  max_tokens: 300
```

**Synthesizer Profile (e.g., `product_search_synthesizer_agent.yaml`)**:

```yaml
prompt:
  system: |
    You are a helpful product search assistant. Given the results of a product search
    and the parameters used, create a natural, conversational response for the user.
    Focus on being informative but concise, highlighting the most relevant products
    based on their search criteria.
  human: |
    Here is the complete set of tool outputs from the workflow:
    
    {tools_output}
    
    Based on these results, provide a helpful, natural language response to the user.

is_sync: False

model:
  model_id: anthropic.claude-3-sonnet-20240229-v1:0
  temperature: 0.7
  max_tokens: 1000
```

### Step 2: Create Required Tools

Create any required tools in the `app/tools` directory. Each tool should:

- Subclass `BaseTool`
- Implement `_run` and/or `_arun` methods
- Have well-defined input parameters that can be resolved from context

```python
# Example tool: app/tools/product_search_tool.py
from app.tools.base_tool import BaseTool
from typing import Optional, List, Dict, Any

class ProductSearchTool(BaseTool):
    name = "product_search_tool"
    description = "Searches for products based on type, price range, and features"
    
    def _run(
        self,
        product_type: str,
        price_range: Optional[str] = None,
        features: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """Run the product search with the given parameters"""
        # Implementation here...
        return {
            "products": [...],
            "total_results": 10
        }
    
    async def _arun(
        self,
        product_type: str,
        price_range: Optional[str] = None,
        features: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """Run the product search asynchronously"""
        # Async implementation here...
        return await self._run(product_type, price_range, features)
```

### Step 3: Define the Workflow in multi_agent_graph.yaml

Add your workflow to `app/agents/multi_agent_graph.yaml`:

```yaml
graphs:
  # ... existing workflows ...
  
  product_search_workflow:
    description: "Searches for products based on user queries"
    nodes:
      - name: product_search_interpreter_agent
        type: interpreter
        
      - name: product_search_tool_node
        type: tool
        init_args:
          tool_name: product_search_tool
          depends_on: [product_search_interpreter_agent]
          
      - name: product_search_synthesizer_agent
        type: synthesizer
        
    edges:
      - source: product_search_interpreter_agent
        target: product_search_tool_node
        condition: always
        
      - source: product_search_tool_node
        target: product_search_synthesizer_agent
        condition: always
        
      - source: product_search_synthesizer_agent
        condition: always
```

## Dependency Management

The tool chain architecture provides built-in dependency management through:

**Explicit Dependencies**: Tool nodes can declare dependencies using the `depends_on` parameter, ensuring tools execute in the correct order.

### Variable Resolution Rules

When a tool node executes, it automatically:

1. Inspects the tool's required input parameters
2. Searches the context for matching variables from upstream/dependent nodes
3. Resolves each required parameter in this priority order:
   - Direct match in `context.tools.<dependency>.output`
   - Match in the nested output of a dependency
   - Fallback to default parameter value if provided

### Best Practices for Variables

- **Input/Output Contract**: Each tool should have a well-defined contract for inputs and outputs
- **Tool Scope**: Tools should have a focused purpose with clear input/output expectations
- **Dependency Chain**: Variables should flow naturally through the tool chain
- **Default Values**: Provide sensible defaults for optional parameters
- **Error Handling**: Tools should handle missing inputs gracefully and provide clear error messages

## Summary

The deterministic workflow architecture enables reliable, predictable processing paths while maintaining the flexibility to handle complex user queries. By breaking down agent functionality into specialized components and enforcing clear data flow between them, the system achieves better reliability, maintainability, and performance.
