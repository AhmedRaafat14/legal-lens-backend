"""
Application entry point for the FastAPI service.

This module serves as the main entry point for the Legal Lens FastAPI application.
It provides a factory function to create and configure the FastAPI app instance with
appropriate middleware, error handlers, and API routers.

Responsibilities:
- Create and configure FastAPI app instance
- Load routers from versioned API packages (e.g., /v1/chat)
- Set up CORS, custom middleware, and error handlers
- Provide Uvicorn server configuration

The application uses environment variables loaded from .env file via the config module
to determine settings like app name, host, port, and other configuration options.

The module uses a factory pattern (create_app()) for better testability and scalability,
allowing the app to be imported and used by other components or run directly via Uvicorn.
"""

# Ignore the lint error of imports not on top of the file
# ruff: noqa: E402

# Ensure .env is loaded first before anything else
from contextlib import asynccontextmanager
from dotenv import load_dotenv

load_dotenv()

import app.utils.mcp_monkeypatch
import uvicorn
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from app.core.config import config
from app.utils.mcp_registry import mcp_registry

from app.core.logger import get_logger
from app.api.v1.endpoints import chat, graph_metadata

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan handler for the FastAPI application.
    """
    logger.info("Starting up...")
    await mcp_registry.connect_all()

    yield  # Run the app

    logger.info("Shutting down...")
    await mcp_registry.shutdown_all()


def create_app() -> FastAPI:
    """
    Create and configure the FastAPI application.

    Returns:
        A configured FastAPI application instance.
    """
    # Create the FastAPI app
    app = FastAPI(
        title=config.APP_NAME,
        description="AI-powered contract analysis API using LangChain and AWS Bedrock",
        version="0.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # Configure CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Add exception handlers
    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ):
        """
        Handle RequestValidationError exceptions by returning a JSON response.

        Args:
            request: The incoming HTTP request object.
            exc: The RequestValidationError exception instance.

        Returns:
            A JSONResponse with status code 422 and details about the validation error.
        """
        logger.error(f"Validation error: {exc}")
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "detail": exc.errors(),
                "body": exc.body,
            },
        )

    # Include routers
    app.include_router(chat.router, prefix="/api/v1", tags=["chat"])
    app.include_router(graph_metadata.router, prefix="/api/v1", tags=["graphs"])

    @app.get("/", tags=["health"])
    async def health_check():
        """
        Simple health check endpoint.
        """
        return {"status": "ok", "app": config.APP_NAME, "version": "0.1.0"}

    return app


app = create_app()

if __name__ == "__main__":
    """
    Run the application using Uvicorn when executed directly.
    """
    logger.info(f"Starting {config.APP_NAME} on {config.APP_HOST}:{config.APP_PORT}")
    uvicorn.run(
        "app.main:app",
        host=config.APP_HOST,
        port=config.APP_PORT,
        reload=config.DEBUG,
        log_level="info",
    )
