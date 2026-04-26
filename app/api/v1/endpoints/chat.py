"""
Defines the `/chat` endpoint for LLM interaction.

This module implements the FastAPI endpoint for chat interactions, providing
the interface between the API layer and the underlying LLM agent system.

Responsibilities:
- Accept POST requests with a user query via ChatRequest model
- Validate input using Pydantic validation
- Call LLM orchestration logic via the QueryProcessor service
- Return a natural language response via ChatResponse model
- Handle errors with appropriate HTTP status codes
- Log request and response information

The endpoint supports both stateful operation (using internal chat history)
and stateless operation (with client-provided chat history). It uses dependency
injection for the QueryProcessor service and maintains a singleton instance
for efficient caching.
"""

from fastapi import APIRouter, HTTPException, Depends, status

from app.core.logger import get_logger
from app.py_models.chat import ChatRequest, ChatResponse
from app.services.query_processor import QueryProcessor

logger = get_logger(__name__)
router = APIRouter()

# Create a singleton instance of the QueryProcessor
# This allows us to reuse the same instance across requests
# and maintain chat history and agent loader caching
query_processor = QueryProcessor()


def get_query_processor() -> QueryProcessor:
    """
    Dependency to get the QueryProcessor instance.

    This allows for easier testing by enabling dependency injection.

    Returns:
        The singleton QueryProcessor instance.
    """
    return query_processor


@router.post("/chat", response_model=ChatResponse, status_code=status.HTTP_200_OK)
async def chat(
    request: ChatRequest, processor: QueryProcessor = Depends(get_query_processor)
) -> ChatResponse:
    """
    Process a chat request and return a response.

    Args:
        request: The ChatRequest containing the user's message and optional parameters.
        processor: The QueryProcessor instance (injected via dependency).

    Returns:
        A ChatResponse containing the agent's reply and metadata.

    Raises:
        HTTPException: If there is an error processing the request.
    """
    try:
        logger.info(f"Received chat request: {request.message}")

        # Process the request using the QueryProcessor
        response = await processor.process(request)

        logger.info("Processed chat request successfully")
        return response

    except Exception as e:
        logger.error(f"Error processing chat request: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing chat request: {str(e)}",
        )
