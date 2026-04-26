"""
Pydantic models for the chat API request and response.

This module defines the data models used for the chat API endpoints, providing
validation and schema documentation for the API interface.

Models:
- ChatRequest: Accepts user message and optional parameters like agent profile and context
- ChatResponse: Contains the agent's reply and optional metadata

These models are used for both input validation and OpenAPI documentation generation,
making them compatible with FastAPI's auto-generated Swagger docs. They include proper
Field descriptions and example values for clear API documentation.

The models support both stateful operation (using internal chat history) and stateless
operation (with client-provided chat history) through the optional chat_history field.
"""

from typing import Dict, Any, Optional, List, Union
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """
    Request model for the chat API.

    Attributes:
        message: The user's message to process.
        agent_profile: Optional name of the agent profile to use. Defaults to "default".
        context: Optional additional context to provide to the agent.
        chat_history: Optional chat history to provide to the agent for context.
        metadata: Optional metadata for controlling processing behavior (e.g., graph_name).
    """

    message: str = Field(..., description="The user's message to process", alias="text")
    graph_name: Optional[str] = Field(
        "contract_analysis_graph", description="Name of the graph to use"
    )
    language: Optional[str] = Field(
        "english", description="Language of the text"
    )
    analysis_id: Optional[str] = Field(
        None, description="ID of the analysis"
    )
    context: Optional[Dict[str, Any]] = Field(
        None, description="Additional context for the agent"
    )
    chat_history: Optional[List[Dict[str, str]]] = Field(
        None, description="Optional chat history for context"
    )
    metadata: Optional[Dict[str, Any]] = Field(
        None, description="Additional metadata for controlling processing behavior"
    )


class ChatResponse(BaseModel):
    """
    Response model for the chat API.

    Attributes:
        reply: The agent's response to the user's message.
        metadata: Optional metadata about the processing of the message.
    """

    reply: Union[str, Dict[str, Any]] = Field(
        ..., description="The agent's response as raw text or structured object"
    )
    metadata: Optional[Dict[str, Any]] = Field(
        None, description="Optional metadata about the processing of the message"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "reply": "The current weather in London is 15°C with light rain. Humidity is at 80% and wind speed is 4.1 m/s.",
                "metadata": {
                    "processing_time": 0.543,
                    "chat_title": "Weather in London",
                    "tools_used": ["weather_tool"],
                    "agent_profile": "default",
                },
            }
        }
