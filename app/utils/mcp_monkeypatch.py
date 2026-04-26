"""
This module monkeypatches the MCP (Model Context Protocol) library in order to
temporarily address https://github.com/modelcontextprotocol/python-sdk/issues/144
which causes issues with the stderr notification method.

I got inspired for the error fix from here: https://github.com/txbm/python-sdk/commit/19185626d57fdd670219784d10859c7d0a302c2e

I didn't want to invest in forking the SDK and apply apatch there and keep updating it with the upstream.

FIXME: Remove this patch when the above issue is fixed in the MCP library.
"""

import logging
import functools

logger = logging.getLogger("mcp_patch")

# Set up a more detailed logger for troubleshooting
handler = logging.StreamHandler()
handler.setFormatter(
    logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
)
logger.addHandler(handler)
logger.setLevel(logging.INFO)

logger.info("Starting MCP notification validation patch")

STDERR_NOTIFICATION_METHOD = "notifications/stderr"

# First approach: Patch the notification validation directly
try:
    from mcp.types import ServerNotification

    # Store the original validation method
    if hasattr(ServerNotification, "validate"):
        original_validate = ServerNotification.validate

        @functools.wraps(original_validate)
        def patched_validate(cls, v, *args, **kwargs):
            # Skip validation for stderr notifications
            if isinstance(v, dict) and v.get("method") == STDERR_NOTIFICATION_METHOD:
                logger.debug("Bypassing validation for stderr notification data")
                return v

            # Otherwise use original validation
            return original_validate(cls, v, *args, **kwargs)

        # Apply the patch
        ServerNotification.validate = classmethod(patched_validate)
        logger.info("✅ Successfully patched ServerNotification.validate")

    # Intercept validation errors at logger level
    # This is a more direct approach to suppress the warning messages completely
    root_logger = logging.getLogger()
    original_warning = root_logger.warning

    @functools.wraps(original_warning)
    def patched_warning(msg, *args, **kwargs):
        # Suppress specific validation warnings we're targeting
        message_str = str(msg) + str(args) + str(kwargs)
        if "Failed to validate notification" in message_str and (
            STDERR_NOTIFICATION_METHOD in message_str
            or "BaseModel.model_validate() takes 2 positional arguments" in message_str
        ):
            # Downgrade to debug level
            logger.debug("Suppressed validation warning: %s", msg)
            return

        # Call original for other warnings
        original_warning(msg, *args, **kwargs)

    # Apply the logger patch
    root_logger.warning = patched_warning
    logger.info(
        "✅ Successfully patched root_logger.warning to suppress notification validation warnings"
    )

    # Also patch model_validate for Pydantic v2
    if hasattr(ServerNotification, "model_validate"):
        original_model_validate = ServerNotification.model_validate

        # Fix the signature issue by exactly matching the original
        @functools.wraps(original_model_validate)
        def patched_model_validate(cls, obj, **kwargs):
            # Skip validation for stderr notifications
            if (
                isinstance(obj, dict)
                and obj.get("method") == STDERR_NOTIFICATION_METHOD
            ):
                logger.debug("Bypassing validation for stderr notification data")
                # Don't return a custom class, just return the dict which is safer
                return obj

            # Otherwise use original validation
            return original_model_validate(cls, obj, **kwargs)

        # Apply the patch
        ServerNotification.model_validate = classmethod(patched_model_validate)
        logger.info("✅ Successfully patched ServerNotification.model_validate")

except Exception as e:
    logger.warning("Failed to patch ServerNotification validation: %s", e)
