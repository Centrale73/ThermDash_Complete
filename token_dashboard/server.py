"""Compatibility wrapper delegating local server startup to `token_dashboard.web_ui`."""

from __future__ import annotations

from .web_ui import ThermDashRequestHandler as ThermDashHandler, create_server, run_server

__all__ = ["ThermDashHandler", "create_server", "run_server"]
