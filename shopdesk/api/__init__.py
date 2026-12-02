"""Module 10: the web server around the graph agent. Start it with:  python -m shopdesk.api"""
from shopdesk.api.app import create_app
from shopdesk.api.config import Settings

__all__ = ["create_app", "Settings"]
