# Add New Node Types

This guide explains how to create and integrate new node types into the LangGraph workflow system. The system is designed with a modular architecture that allows you to create specialized nodes beyond the default `AgentNode` implementation.

## Understanding BaseNode

All nodes in the LangGraph workflow system must extend the abstract `BaseNode` class, which provides a standardized interface for nodes that can be added to a LangGraph StateGraph. The `BaseNode` class is defined in `app/llm/base_node.py`.

### Dual Interface Pattern

The `BaseNode` class follows a dual interface pattern that supports both synchronous and asynchronous execution:

```python
class BaseNode(ABC):
    registry: Dict[str, Type["BaseNode"]] = {}
    is_async: bool = False
    
    @abstractmethod
    def process(self, state: ConversationState) -> Dict[str, Any]:
        """Process the conversation state synchronously."""
        pass
        
    @abstractmethod
    async def aprocess(self, state: ConversationState) -> Dict[str, Any]:
        """Process the conversation state asynchronously."""
        pass
        
    def get_langgraph_node(self) -> Callable:
        """Return a callable node function compatible with LangGraph."""
        if self.is_async:
            return self._get_async_node_function()
        return self._get_sync_node_function()
```

This design ensures that:

1. **Flexibility**: Each node can be executed either synchronously or asynchronously based on the `is_async` flag
2. **Consistency**: The same state management pattern is maintained regardless of execution mode
3. **Compatibility**: Nodes can seamlessly integrate with LangGraph's StateGraph

## Types of Nodes

This makes the framework support various node types, each serving different purposes in the workflow:

1. **Agent Node** (implemented as `AgentNode`): Executes a full LLM-driven agent with tools.
2. **Human Approval Node**: Pauses execution awaiting manual human input/approval.
3. **Tool Node**: Executes a single tool or set of tools without full agent orchestration.
4. **Evaluation Node**: Runs evaluation logic or health checks during a workflow.
5. **Branching/Router Node**: Evaluates conditions and dynamically selects a path.

This opens the door to a wide range of possibilities, enabling developers to tailor workflows to specific use cases.

## Creating a New Node Type

To create a new node type, follow these steps:

### 1. Create a New Class that Extends BaseNode

Create a new Python file in the `app/llm` directory for your node type. For example, to create a `ToolNode` that runs a specific tool without agent orchestration:

```python
# app/llm/tool_node.py
from typing import Callable, Dict, Any, List
from app.llm.base_node import BaseNode
from app.llm.graph.state import ConversationState
from langchain.tools import BaseTool

class ToolNode(BaseNode):
    """
    A node that executes a specific tool without agent orchestration.
    
    This node type is useful when you need to run a specific tool
    directly in the workflow without the overhead of a full agent.
    
    Attributes:
        tool: The LangChain tool to execute
        is_async: Whether this node requires asynchronous execution
    """
    
    def __init__(self, tool: BaseTool):
        """
        Initialize the ToolNode with a specific tool.
        
        Automatically detects if the tool is async-only and sets is_async flag accordingly.
        
        Args:
            tool: The LangChain tool to execute
        """
        self.tool = tool
        
        # Auto-detect if the tool is async-only
        self.is_async = False
        if hasattr(tool, "is_async_only") and tool.is_async_only:
            self.is_async = True
    
    def process(self, state: ConversationState) -> Dict[str, Any]:
        """
        Process the state synchronously by running the tool with the user input.
        
        Args:
            state: The current conversation state
            
        Returns:
            A dictionary containing updates to the conversation state
        """
        try:
            # Extract input from state
            user_input = state.user_input
            
            # Run the tool synchronously
            result = self.tool.run(user_input)
            
            # Create updated state dictionary
            return self._create_updated_state(state, user_input, result)
            
        except Exception as e:
            # Handle errors
            error_message = {
                "content": f"Error running tool {self.tool.name}: {str(e)}",
                "sender": "error",
                "metadata": {"error": str(e)}
            }
            return {"messages": state.messages + [error_message]}
    
    async def aprocess(self, state: ConversationState) -> Dict[str, Any]:
        """
        Process the state asynchronously by running the tool with the user input.
        
        Args:
            state: The current conversation state
            
        Returns:
            A dictionary containing updates to the conversation state
        """
        try:
            # Extract input from state
            user_input = state.user_input
            
            # Run the tool asynchronously
            result = await self.tool.arun(user_input)
            
            # Create updated state dictionary
            return self._create_updated_state(state, user_input, result)
            
        except Exception as e:
            # Handle errors
            error_message = {
                "content": f"Error running tool {self.tool.name}: {str(e)}",
                "sender": "error",
                "metadata": {"error": str(e)}
            }
            return {"messages": state.messages + [error_message]}
    
    def _create_updated_state(self, state: ConversationState, user_input: str, result: str) -> Dict[str, Any]:
        """
        Helper method to create an updated state dictionary with tool results.
        
        Args:
            state: The current conversation state
            user_input: The user input that was processed
            result: The result from the tool
            
        Returns:
            A dictionary with updates to the conversation state
        """
        # Create new message with tool result
        tool_message = {
            "content": result,
            "sender": self.tool.name,
            "metadata": {"tool_output": result}
        }
        
        # Create context update with tool input/output
        tool_context = {
            "tools": {
                self.tool.name: {
                    "input": user_input,
                    "output": result
                }
            }
        }
        
        # Return partial state update as a dict
        return {
            "messages": state.messages + [tool_message],
            "context": state.context | tool_context  # Merge contexts
        }
```

**Please,** make sure to name your node like `NameNode` make sure to have the `Node` suffix, once you make sure it inherits our `BaseNode` class, our framework will automatically register your node in the `BaseNode.registry` dictionary with the `snack_case` name without the `Node` extension, this will makes it easy for graph loader to find your node type class easily.

**Make sure** after creating your node class, to go the `app/llm/nodes/__init__.py` file and import your node class and add it to the `__all__` list. This makes sure these nodes are loaded and imported before any use to the `BaseNode`, it is a safe guard, otherwise, the app will throw an exception complaining it can't find your node type because it didn't get registered in the `BaseNode.registry` dictionary.

### 2. Update the Graph Configuration Schema

Update your graph configuration YAML schema to support the new node type. For example:

```yaml
# Example multi_agent_graph.yaml with a tool node
graphs:
  weather_assistant_graph:
    nodes:
      - name: geocode_agent
        type: agent
      - name: weather_agent
        type: agent
    edges:
      ...
```

Make sure to use the same name as your class without the `Node` suffix, and if your class named like this `HumanApprovalNode` then the `type` value should be `human_approval` and the graph builder will take care of the rest for you.

If you leave the `type` out, the builder will assume it is from the agent type.

### 3. Register the New Node Type

You don't have to worry about this as our graph builder (loader) will take care of this for you. The GraphLoader will automatically recognize and load your new node type when it encounters it in the graph configuration.

## Best Practices

1. **Single Responsibility**: Each node type should have a clear, focused purpose.

2. **Error Handling**: Always include robust error handling in your node implementation.

3. **State Updates**: Use the ConversationState methods (add_message, update_context) to maintain consistent state management.

4. **Documentation**: Include comprehensive docstrings explaining the purpose and behavior of your node.

5. **Testing**: Create unit tests for your node type to ensure it behaves as expected.

6. **Configuration**: Make your node configurable through the graph configuration YAML rather than hardcoding values.

## Integration with GraphLoader

To fully integrate your new node type with the GraphLoader system:

1. Update the `_load_graph_config` method to parse your node type's specific configuration.

2. Modify the `_add_nodes` method to instantiate your node type correctly.

3. Ensure your node's `get_langgraph_node` method returns a function compatible with LangGraph's expectations.

## Conclusion

By extending the `BaseNode` class, you can create specialized nodes that perform specific functions within your LangGraph workflow. This modular approach allows for greater flexibility and cleaner separation of concerns in your multi-agent system.
