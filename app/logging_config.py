"""
Logging configuration for local RAG system.
Sets up Python logging with specified format and avoids duplicate handlers.
"""

import logging
import sys


def configure_logging() -> None:
    """
    Configures the root logger to log at INFO level with a specific format.
    Ensures duplicate handlers are not added to the root logger.
    """
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)

    target_format = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"

    # Check if a handler with the target format already exists to prevent duplicate handlers.
    handler_exists = False
    for handler in root_logger.handlers:
        if isinstance(handler, logging.StreamHandler):
            if handler.formatter and handler.formatter._fmt == target_format:
                handler_exists = True
                break

    if not handler_exists:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        formatter = logging.Formatter(target_format)
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)
