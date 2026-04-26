# Extending the System

This document provides guidelines and examples for extending the system with new tools, agent profiles, and endpoints.

## Adding a New Tool

To create a new tool, you need to create a new class that extends the `BaseTool` class and implements the required methods. Tools in the system support both synchronous and asynchronous execution interfaces.

### Step 1: Create a new tool file

Create a new Python file in the `app/tools/` directory. Name it according to its functionality (e.g., `currency_converter_tool.py`).

### Step 2: Implement the tool class

Follow this template for implementing a new tool:

```python
"""
Tool class that provides currency conversion functionality.

Responsibilities:
- Implements LangChain's `BaseTool` interface.
- Accepts source currency, target currency, and amount.
- Returns the converted amount using an external API.

OOP:
- Class-based: `CurrencyConverterTool(BaseTool)`, reusable across agents.

Tool Metadata:
- Parameters schema and description must match agent profile definition.

Edge Cases:
- Network failure, invalid currencies, rate limits.
"""

import requests
from pydantic import BaseModel, Field
from typing import Type

from langchain.tools import BaseTool
from app.core.logger import get_logger

logger = get_logger(__name__)

class CurrencyConverterInput(BaseModel):
    """
    Parameters for the Currency Converter Tool.

    Attributes:
        from_currency: The source currency code (e.g., USD).
        to_currency: The target currency code (e.g., EUR).
        amount: The amount to convert.
    """
    from_currency: str = Field(description="The source currency code (e.g., USD).")
    to_currency: str = Field(description="The target currency code (e.g., EUR).")
    amount: float = Field(description="The amount to convert.")

class CurrencyConverterTool(BaseTool):
    """
    Currency converter tool to convert between different currencies.

    Attributes:
        name: The name of the tool, "currency_converter_tool".
        description: The description of the tool.
        args_schema: The schema for the tool's arguments, CurrencyConverterInput.
    """
    name: str = "currency_converter_tool"
    description: str = "Convert an amount from one currency to another using current exchange rates."
    args_schema: Type[BaseModel] = CurrencyConverterInput
    
    def _run(self, from_currency: str, to_currency: str, amount: float) -> str:
        """
        Convert an amount from one currency to another.
        
        Args:
            from_currency: The source currency code.
            to_currency: The target currency code.
            amount: The amount to convert.
            
        Returns:
            A string containing the conversion result.
            
        Raises:
            Exception: If there is an error during conversion.
        """
        try:
            logger.info(f"Converting {amount} {from_currency} to {to_currency}")
            
            # Make API request to a currency conversion service
            url = "https://api.exchangerate-api.com/v4/latest/{from_currency}"
            response = requests.get(url, timeout=10)
            
            if response.status_code != 200:
                logger.error(f"API returned status code {response.status_code}")
                return f"Sorry, I couldn't convert {amount} {from_currency} to {to_currency}. The service returned an error."
            
            data = response.json()
            rates = data.get("rates", {})
            
            if to_currency not in rates:
                logger.error(f"Target currency {to_currency} not found in rates")
                return f"Sorry, I couldn't find the exchange rate for {to_currency}."
            
            rate = rates[to_currency]
            converted_amount = amount * rate
            
            return f"{amount} {from_currency} is equal to {converted_amount:.2f} {to_currency} (rate: {rate})."
            
        except requests.exceptions.Timeout:
            logger.error(f"Timeout while converting currencies")
            return f"Sorry, the currency conversion service timed out."
        except requests.exceptions.RequestException as e:
            logger.error(f"Request error: {str(e)}")
            return f"Sorry, there was a network error: {str(e)}"
        except Exception as e:
            logger.error(f"Error converting currencies: {str(e)}")
            return f"Sorry, I couldn't convert the currencies. Error: {str(e)}"
```

### Step 3: Register the tool in an agent profile

Add the tool to an agent profile YAML file (e.g., `app/agents/profiles/weather_assistant.yaml`):

```yaml
tools:
  - name: geocode_tool
    module: app.tools.geocode_tool
    class: GeocodeTool
  - name: weather_tool
    module: app.tools.weather_tool
    class: WeatherTool
  - name: currency_converter_tool
    module: app.tools.currency_converter_tool
    class: CurrencyConverterTool
```

### Implementing Asynchronous Tools

The system supports both synchronous and asynchronous tool interfaces. Tools can implement either one or both of these interfaces:

```python
class AsyncCapableTool(BaseTool):
    name = "async_capable_tool"
    description = "A tool that supports both sync and async execution."
    args_schema = MyToolInputSchema
    
    def _run(self, param1: str, param2: int) -> str:
        """Synchronous implementation of the tool."""
        # Synchronous code here
        return "Result"
    
    async def _arun(self, param1: str, param2: int) -> str:
        """Asynchronous implementation of the tool."""
        # Asynchronous code here
        return "Async Result"
```

#### Async-Only Tools

You can create tools that only support asynchronous execution:

```python
class AsyncOnlyTool(BaseTool):
    name = "async_only_tool"
    description = "A tool that only supports async execution."
    args_schema = MyToolInputSchema
    
    async def _arun(self, param1: str, param2: int) -> str:
        """Asynchronous implementation of the tool."""
        # Asynchronous code here that requires async
        # For example: await aiohttp.ClientSession().get(url)
        return "Async Result"
```

The system automatically detects async-only tools and sets the agent's `is_async` flag to `true` if any async-only tools are used.

#### Sync-Only Tools

Tools that only implement the `_run` method are considered sync-only:

```python
class SyncOnlyTool(BaseTool):
    name = "sync_only_tool"
    description = "A tool that only supports sync execution."
    args_schema = MyToolInputSchema
    
    def _run(self, param1: str, param2: int) -> str:
        """Synchronous implementation of the tool."""
        # Synchronous code here
        return "Result"
```

### Best Practices for Tool Development

1. **Input Validation**: Use Pydantic models to validate input parameters.
2. **Error Handling**: Handle all possible error cases (network errors, API errors, etc.).
3. **Logging**: Use the logger to log important events and errors.
4. **Documentation**: Document the tool's purpose, parameters, and return values.
5. **Testing**: Write tests for the tool to ensure it works as expected.
6. **Asynchronous Support**: Implement async interfaces (`_arun`) for any tools that interact with external services or perform I/O operations.
7. **Performance Consideration**: For CPU-bound operations, a synchronous implementation may be sufficient. For I/O-bound operations (API calls, database queries), consider implementing the async interface.

## Creating a New Agent

Adding a new agent to the system involves two main steps: creating an agent profile and adding the agent to a graph configuration.

### Step 1: Create a new profile file

Create a new YAML file in the `app/agents/profiles/` directory. Name it according to its purpose (e.g., `travel_assistant.yaml`).

### Step 2: Define the profile

Follow this template for creating a new agent profile:

```yaml
system: |
  You are a helpful travel assistant AI that can help users plan their trips, find information about destinations, check weather, and convert currencies.
  
  When using tools, make sure to:
  1. Carefully analyze the user's request to determine which tool is most appropriate
  2. Use the exact required parameters for each tool
  3. If a tool returns an error, try to understand why and fix your approach
  4. Provide clear, concise responses based on the tool outputs
  
  IMPORTANT RULES:
  - Make responses in human language only.
  - Never use something in your answer that refers that you used some tool or AI word.
  - Always be helpful, accurate, and ethical in your responses.
  - Focus on travel-related information and assistance.

human: "{input}"

model:
  - model_id: "anthropic.claude-3-sonnet-20240229-v1:0"
    model_version: "bedrock-2023-05-31"
    temperature: 0.2
    max_tokens: 4096
    top_p: 0.9
    message_type: "anthropic"

tools:
- name: geocode_tool
  module: app.tools.geocode_tool
  class: GeocodeTool
- name: weather_tool
  module: app.tools.weather_tool
  class: WeatherTool
  depends_on: [geocode_tool]
- name: currency_converter_tool
  module: app.tools.currency_converter_tool
  class: CurrencyConverterTool
  depends_on: []
```

You can customize the system prompt, model configuration, and tools list based on your specific needs, for more in-depth details check [this doc](./creating_agent_profiles.md).

### Step 3: Add the agent to a graph configuration

Every agent must be part of a graph configuration, even if it's the only agent in the graph. This is required by the LangGraph architecture used in the system.

Add your agent to the `multi_agent_graph.yaml` file in the `app/agents/` directory. You can either add it to an existing graph or create a new graph for it.

For a single-agent graph:

```yaml
graphs:
  travel_assistant_graph:
    description: "A graph with a single travel assistant agent"
    nodes:
      - travel_assistant
    edges:
      - source: travel_assistant
        target: "__end__"
        condition: always
```

For more information on creating graph configurations, see [Creating Graph Configurations](./creating_graph_configurations.md).

### Step 4: Use the new agent

To use the new agent, specify its graph name in the `ChatRequest` when calling the API:

```json
{
  "message": "What's the weather like in Paris?",
  "graph_name": "travel_assistant_graph",
  "chat_history": []
}
```

The graph name will be shared automatically from the StreamLit UI when you select a specific tab.

### Best Practices for Agent Profiles

1. **Specific Instructions**: Provide clear instructions in the system prompt about the agent's purpose and behavior.
2. **Model Configuration**: Customize the model parameters to optimize for your specific use case:
   - Use lower temperature (0.0-0.3) for factual, deterministic responses
   - Use higher temperature (0.4-0.8) for more creative or diverse responses
   - Adjust max_tokens based on expected response length
   - Specify the correct message_type for the model you're using
3. **Tool Selection**: Only include tools that are relevant to the agent's purpose.
4. **Prompt Engineering**: Carefully craft the system prompt to guide the agent's behavior.
5. **Testing**: Test the agent with various inputs to ensure it behaves as expected.

### Model Configuration Parameters

The model configuration section allows you to specify which LLM model to use and its parameters:

- **model_id**: The identifier of the LLM model (e.g., "anthropic.claude-3-sonnet-20240229-v1:0")
- **model_version**: The version of the model API (e.g., "bedrock-2023-05-31")
- **temperature**: Controls randomness in responses (0.0 for deterministic, higher for more creative)
- **max_tokens**: Maximum number of tokens the model can generate in a response
- **top_p**: Controls diversity via nucleus sampling (lower values = less diverse)
- **message_type**: Specifies the format of messages for this model (e.g., "anthropic", "openai")

If you don't specify a model configuration, the system will use the default values from environment variables.

## Adding a New API Endpoint

API endpoints in this system are implemented using FastAPI and are organized by version.

### Step 1: Create a new endpoint file

Create a new Python file in the `app/api/v1/endpoints/` directory. Name it according to its functionality (e.g., `translation.py`).

### Step 2: Implement the endpoint

Follow this template for implementing a new endpoint:

```python
"""
Defines the `/translation` endpoint for text translation.

Responsibilities:
- Accept POST requests with text to translate.
- Validate input using Pydantic TranslationRequest model.
- Call translation service.
- Return a TranslationResponse.
"""

from fastapi import APIRouter, HTTPException, Depends, status

from app.core.logger import get_logger
from app.py_models.translation import TranslationRequest, TranslationResponse
from app.services.translation_service import TranslationService

logger = get_logger(__name__)
router = APIRouter()

# Create a singleton instance of the TranslationService
translation_service = TranslationService()


def get_translation_service() -> TranslationService:
    """
    Dependency to get the TranslationService instance.
    
    Returns:
        The singleton TranslationService instance.
    """
    return translation_service


@router.post("/translate", response_model=TranslationResponse, status_code=status.HTTP_200_OK)
async def translate(request: TranslationRequest, service: TranslationService = Depends(get_translation_service)) -> TranslationResponse:
    """
    Translate text from one language to another.
    
    Args:
        request: The TranslationRequest containing the text to translate.
        service: The TranslationService instance (injected via dependency).
        
    Returns:
        A TranslationResponse containing the translated text.
        
    Raises:
        HTTPException: If there is an error processing the request.
    """
    try:
        logger.info(f"Received translation request: {request.text[:50]}...")
        
        # Process the request using the TranslationService
        response = service.translate(request)
        
        logger.info("Processed translation request successfully")
        return response
        
    except Exception as e:
        logger.error(f"Error processing translation request: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing translation request: {str(e)}"
        )
```

### Step 3: Register the endpoint in main.py

Add the router to the `main.py` file:

```python
# Import the new router
from app.api.v1.endpoints import chat, translation

# Include the new router
app.include_router(chat.router, prefix="/api/v1", tags=["chat"])
app.include_router(translation.router, prefix="/api/v1", tags=["translation"])
```

### Best Practices for API Endpoints

1. **Input Validation**: Use Pydantic models to validate input parameters.
2. **Error Handling**: Handle all possible error cases and return appropriate HTTP status codes.
3. **Logging**: Use the logger to log important events and errors.
4. **Documentation**: Document the endpoint's purpose, parameters, and return values.
5. **Testing**: Write tests for the endpoint to ensure it works as expected.

## Creating New Pydantic Models

Pydantic models are used for API request/response validation and documentation.

### Step 1: Create a new pydantic models file

Create a new Python file in the `app/py_models/` directory. Name it according to its purpose (e.g., `translation.py`).

### Step 2: Implement the models

Follow this template for implementing new models:

```python
"""
Pydantic models for the translation API.

Responsibilities:
- Define the structure of translation requests and responses.
- Provide validation for input parameters.
- Generate OpenAPI documentation.
"""

from pydantic import BaseModel, Field
from typing import Optional, Dict, Any

class TranslationRequest(BaseModel):
    """
    Request model for the translation API.
    
    Attributes:
        text: The text to translate.
        source_language: The source language code (e.g., 'en').
        target_language: The target language code (e.g., 'fr').
    """
    text: str = Field(..., description="The text to translate.")
    source_language: str = Field(..., description="The source language code (e.g., 'en').")
    target_language: str = Field(..., description="The target language code (e.g., 'fr').")
    
    class Config:
        schema_extra = {
            "example": {
                "text": "Hello, world!",
                "source_language": "en",
                "target_language": "fr"
            }
        }

class TranslationResponse(BaseModel):
    """
    Response model for the translation API.
    
    Attributes:
        translated_text: The translated text.
        source_language: The source language code.
        target_language: The target language code.
        metadata: Optional metadata about the translation.
    """
    translated_text: str = Field(..., description="The translated text.")
    source_language: str = Field(..., description="The source language code.")
    target_language: str = Field(..., description="The target language code.")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Optional metadata about the translation.")
    
    class Config:
        json_schema_extra = {
            "example": {
                "translated_text": "Bonjour, monde!",
                "source_language": "en",
                "target_language": "fr",
                "metadata": {
                    "processing_time": 0.123,
                    "provider": "example_translation_service"
                }
            }
        }
```

### Best Practices for Pydantic Models

1. **Field Validation**: Use Field to define validation rules and descriptions.
2. **Documentation**: Provide clear descriptions for all fields.
3. **Examples**: Include examples in the Config.schema_extra to improve API documentation.
4. **Inheritance**: Use inheritance to create related models with shared fields.
5. **Typing**: Use proper type annotations for all fields.
