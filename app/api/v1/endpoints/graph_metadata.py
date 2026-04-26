"""
Defines the `/graphs` endpoint for exposing available multi-agent graph configurations.

This module loads graph metadata from the multi_agent_graph.yaml configuration file
and exposes it through a FastAPI endpoint. This allows clients to discover which
graphs are available for use in the chat API (e.g., weather_assistant_graph).

Responsibilities:
- Load graph definitions from YAML
- Return list of graphs with name and description
- Support OpenAPI documentation via Pydantic models
- Handle errors gracefully if the YAML file is missing or invalid
"""

from fastapi import APIRouter, HTTPException, status
from app.py_models.graph_metadata import GraphListResponse, GraphInfo

from app.core.logger import get_logger
import yaml
from pathlib import Path

logger = get_logger(__name__)
router = APIRouter()

GRAPH_CONFIG_PATH = Path("app/agents/multi_agent_graph.yaml")


@router.get("/graphs", response_model=GraphListResponse, status_code=status.HTTP_200_OK)
def list_graphs() -> GraphListResponse:
    """
    List all available multi-agent graphs defined in the system.

    Returns:
        A list of graphs with their name and description.
    Raises:
        HTTPException: If the YAML file is missing or has invalid format.
    """
    try:
        if not GRAPH_CONFIG_PATH.exists():
            raise FileNotFoundError(
                f"Graph config file not found at {GRAPH_CONFIG_PATH}"
            )

        with GRAPH_CONFIG_PATH.open("r") as f:
            config = yaml.safe_load(f)

        graphs_section = config.get("graphs", {})
        if not isinstance(graphs_section, dict):
            raise ValueError(
                "Invalid graph config format: 'graphs' should be a dictionary."
            )

        graphs = [
            GraphInfo(name=name, description=details.get("description", ""))
            for name, details in graphs_section.items()
        ]

        return GraphListResponse(graphs=graphs)

    except Exception as e:
        logger.error(f"Error loading graph metadata: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load graph metadata: {str(e)}",
        )
