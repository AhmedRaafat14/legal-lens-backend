"""
Pydantic models for the graph metadata API.

These models define the schema for the `/graphs` endpoint, providing documentation
and validation for exposing available multi-agent graph configurations.

Models:
- GraphInfo: Represents a single graph with name and description.
- GraphListResponse: A wrapper model for returning a list of available graphs.
"""

from pydantic import BaseModel, Field
from typing import List


class GraphInfo(BaseModel):
    """
    Represents metadata for a single multi-agent graph.

    Attributes:
        name: The internal identifier of the graph.
        description: A human-readable explanation of the graph's function.
    """

    name: str = Field(..., description="The name identifier of the graph")
    description: str = Field(..., description="Human-readable description of the graph")


class GraphListResponse(BaseModel):
    """
    Represents a list of available graphs in the system.

    Attributes:
        graphs: List of graphs including name and description.
    """

    graphs: List[GraphInfo] = Field(
        ..., description="List of available multi-agent graphs"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "graphs": [
                    {
                        "name": "weather_assistant_graph",
                        "description": "A graph that processes location queries and returns weather information",
                    },
                    {
                        "name": "cafe_assistant_graph",
                        "description": "A graph for handling café menu queries, orders, and tracking",
                    },
                ]
            }
        }
