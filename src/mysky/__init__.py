"""MySky: Clean-room real-time screen monitoring and vision-action desktop control."""

__version__ = "0.1.0"

from .updater import (
    BuildInfo,
    format_version_string,
    resolve_build_info,
)

__all__ = [
    "BuildInfo",
    "__version__",
    "format_version_string",
    "resolve_build_info",
]
