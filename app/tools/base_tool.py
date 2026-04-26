"""
BaseTool: Custom extension of LangChain's BaseTool to standardize async patterns.

This module provides a base class for all tools in the project, enforcing
consistent async/sync interfaces following the patterns used by LangChain and LangGraph.
It adds convenience properties and error handling to simplify tool development.
"""

import asyncio
from typing import Any, Optional
from langchain.tools import BaseTool as LangChainBaseTool
from langchain.callbacks.manager import (
    AsyncCallbackManagerForToolRun,
    CallbackManagerForToolRun,
)
from app.core.logger import get_logger
import inspect

logger = get_logger(__name__)


class BaseTool(LangChainBaseTool):
    """
    Base class for all tools in the project, enforcing consistent async patterns.

    This class extends LangChain's BaseTool to add standardized async/sync interfaces
    and error handling, following the dual interface pattern used by LangChain and LangGraph.

    All tools should implement either:
    - _run for synchronous operation
    - _arun for asynchronous operation
    - or both for maximum flexibility

    The class automatically handles fallbacks (sync->async or async->sync) when needed.
    """

    def _run(
        self,
        *args: Any,
        run_manager: Optional[CallbackManagerForToolRun] = None,
        **kwargs: Any,
    ) -> str:
        """
        Default implementation for synchronous execution.

        By default, this raises NotImplementedError which will cause the tool
        to automatically fall back to the async implementation run in a sync context.

        Override this method to provide a true synchronous implementation.
        """
        raise NotImplementedError(
            f"Tool {self.name} does not support synchronous execution"
        )

    async def _arun(
        self,
        *args: Any,
        run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
        **kwargs: Any,
    ) -> str:
        """
        Default implementation for asynchronous execution.

        By default, this raises NotImplementedError which will cause the tool
        to automatically fall back to the sync implementation run in an async context.

        Override this method to provide a true asynchronous implementation.
        """
        raise NotImplementedError(
            f"Tool {self.name} does not support asynchronous execution"
        )

    async def _arun_with_handling(
        self,
        *args: Any,
        run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
        **kwargs: Any,
    ) -> str:
        """
        Run the tool asynchronously with error handling and fallback to sync.

        This method attempts to run the tool's _arun method and falls back to
        running the _run method in a thread if _arun is not implemented.
        """
        try:
            # First try to use the async implementation
            return await self._arun(*args, run_manager=run_manager, **kwargs)
        except NotImplementedError:
            # Fall back to synchronous if _arun not implemented
            logger.debug(
                f"Tool {self.name} falling back to sync execution in async context"
            )
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(
                None, lambda: self._run(*args, run_manager=run_manager, **kwargs)
            )
        except Exception as e:
            # Add custom error handling
            logger.error(f"Error executing {self.name} asynchronously: {str(e)}")
            return f"Error executing {self.name}: {str(e)}"

    def _run_with_handling(
        self,
        *args: Any,
        run_manager: Optional[CallbackManagerForToolRun] = None,
        **kwargs: Any,
    ) -> str:
        """
        Run the tool synchronously with error handling.

        This method attempts to run the tool's _run method and raises an informative
        error if the tool only supports async execution.
        """
        try:
            # First try to use the sync implementation
            return self._run(*args, run_manager=run_manager, **kwargs)
        except NotImplementedError:
            # Cannot easily fall back to async in sync context without using asyncio.run
            # which can cause issues if already in an event loop
            if self.is_async_only:
                logger.warning(
                    f"Tool {self.name} only supports async execution but called synchronously"
                )
                # We could use asyncio.run here but it's problematic if already in an event loop
                # Instead, we'll raise a clear error
                raise ValueError(
                    f"Tool {self.name} only supports async execution. "
                    f"Use 'await tool.arun()' instead of 'tool.run()'"
                )
            # If we get here, both _run and _arun are not implemented, which shouldn't happen
            raise NotImplementedError(
                f"Tool {self.name} has no implementation for execution"
            )
        except Exception as e:
            # Add custom error handling
            logger.error(f"Error executing {self.name} synchronously: {str(e)}")
            return f"Error executing {self.name}: {str(e)}"

    @property
    def is_async_only(self) -> bool:
        """
        Determine if this tool only supports async execution.

        Returns:
            True if the tool only implements _arun but not _run.
        """
        # Check if _arun is overridden but _run is not
        has_arun = hasattr(self, "_arun") and inspect.unwrap(
            self._arun
        ) != inspect.unwrap(BaseTool._arun)
        has_run = hasattr(self, "_run") and inspect.unwrap(self._run) != inspect.unwrap(
            BaseTool._run
        )
        return has_arun and not has_run

    @property
    def is_sync_only(self) -> bool:
        """
        Determine if this tool only supports synchronous execution.

        Returns:
            True if the tool only implements _run but not _arun.
        """
        # Check if _run is overridden but _arun is not
        has_arun = hasattr(self, "_arun") and inspect.unwrap(
            self._arun
        ) != inspect.unwrap(BaseTool._arun)
        has_run = hasattr(self, "_run") and inspect.unwrap(self._run) != inspect.unwrap(
            BaseTool._run
        )
        return has_run and not has_arun

    @property
    def supports_async(self) -> bool:
        """
        Determine if this tool supports async execution natively.

        Returns:
            True if the tool implements _arun.
        """
        return hasattr(self, "_arun") and inspect.unwrap(self._arun) != inspect.unwrap(
            BaseTool._arun
        )

    @property
    def supports_sync(self) -> bool:
        """
        Determine if this tool supports synchronous execution natively.

        Returns:
            True if the tool implements _run.
        """
        return hasattr(self, "_run") and inspect.unwrap(self._run) != inspect.unwrap(
            BaseTool._run
        )
