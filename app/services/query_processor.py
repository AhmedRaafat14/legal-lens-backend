"""
Service layer responsible for end-to-end orchestration of chat logic.

This module provides the QueryProcessor service class that serves as the bridge
between the API layer and the underlying LLM agent system. It orchestrates the
end-to-end chat logic, handling the flow of messages between the user and the LLM.

Responsibilities:
- Accept user messages from the API layer and forward them to the LLM agent
- Collect metadata about processing time and used agents
- Provide error handling with fallback responses
- Return structured ChatResponse objects

The QueryProcessor uses lazy initialization of GraphLoader instances to avoid
recreating tools for every request, and limits chat history length to prevent
context windows from growing too large.
"""

import time
import os
import json
import uuid
from typing import Optional

from app.core.logger import get_logger
from app.llm.graph.graph_loader import GraphLoader
from app.py_models.chat import ChatRequest, ChatResponse

logger = get_logger(__name__)


class QueryProcessor:
    """
    Service class responsible for processing user queries and returning responses.

    This class orchestrates the end-to-end chat logic, including:
    - Initializing the GraphLoader with the specified graph configuration
    - Running the graph with the user's message
    - Handling errors and providing fallbacks
    - Returning a structured response

    Attributes:
        _graph_loader: The GraphLoader instance for multi-agent workflows.
    """

    def __init__(self, default_graph: str = "contract_analysis_graph"):
        """
        Initialize the QueryProcessor.

        Args:
            default_graph: The default graph to use for processing requests.

        Always uses the graph-based approach, where even single-agent setups
        are represented as graphs with one node.
        """
        self._graph_loader: Optional[GraphLoader] = None
        self._default_graph = default_graph

        # Initialize the graph loader
        self._init_graph_loader(default_graph)

    ########################
    # === Graph Management ===
    ########################

    def _init_graph_loader(self, graph_name: str = "weather_assistant_graph") -> None:
        """
        Initialize the GraphLoader for multi-agent workflow.

        Args:
            graph_name: The name of the specific graph to load from the configuration.

        This method initializes the GraphLoader with the specified graph configuration
        and builds the graph to ensure it's ready for execution.
        """
        logger.info(
            f"Initializing GraphLoader for multi-agent workflow using graph: {graph_name}"
        )
        self._graph_loader = GraphLoader(graph_name=graph_name)
        # Build the graph to ensure it's ready for execution
        self._graph_loader.build_graph()

    ########################
    # === Core Logic ===
    ########################

    async def process(self, request: ChatRequest) -> ChatResponse:
        """
        Process a chat request and generate a response.

        This method supports both synchronous and asynchronous execution paths
        depending on whether the graph contains any async nodes or tools.
        When async nodes are present, it uses the async execution path via arun().

        Args:
            request: The chat request to process.

        Returns:
            A ChatResponse object containing the generated response and metadata.

        Raises:
            Exception: If there is an error processing the request.
        """
        # Record the start time for performance tracking
        start_time = time.time()

        try:
            logger.info(f"Processing query: {request.message}")

            graph_name = (
                request.graph_name if request.graph_name else self._default_graph
            )

            logger.info(f"Using graph: {graph_name}")

            # If the graph loader is not initialized or a different graph is requested, initialize it
            if not self._graph_loader or self._graph_loader.graph_name != graph_name:
                self._init_graph_loader(graph_name)

            # Run the graph with the user's message and chat history (if available)
            # The graph will automatically use async execution if any nodes or tools are async
            if self._graph_loader.is_async:
                logger.info(f"Running graph {graph_name} in async mode")
                state = await self._graph_loader.arun(
                    user_input=request.message,
                    chat_history=request.chat_history,
                )
            else:
                logger.info(f"Running graph {graph_name} in sync mode")
                state = self._graph_loader.run(
                    user_input=request.message,
                    chat_history=request.chat_history,
                )
            
            # Try parsing the final output as JSON
            raw_reply = state.final_output or "No response generated."

            if isinstance(raw_reply, str) and raw_reply.strip().startswith("```json"):
                logger.debug("Stripping markdown code block from LLM reply")
                raw_reply = raw_reply.strip()
                raw_reply = raw_reply.removeprefix("```json").removesuffix("```").strip()
            
            try:
                reply = json.loads(raw_reply)
            except json.JSONDecodeError:
                reply = {"raw_reply": raw_reply}

            # Prepare metadata
            metadata = {}

            # Calculate processing time
            metadata["processing_time"] = round(time.time() - start_time, 3)

            # Use analysis_id from request
            metadata["id"] = request.analysis_id
            resp = ChatResponse(reply=reply, metadata=metadata)
            logger.debug(f"[QueryProcessor] Returning response: {resp}")
            return resp

        except Exception as e:
            logger.error(f"Error processing query: {str(e)}")

            # Provide a fallback response in case of errors
            return ChatResponse(
                reply="I'm sorry, I encountered an error while processing your request. Please try again later.",
                metadata={
                    "error": str(e),
                    "processing_time": round(time.time() - start_time, 3),
                },
            )
