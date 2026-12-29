"""Core building blocks (events, plugin registry) shared by all packages.

Leaf packages depend on ``core``; cross-package communication goes through
events or the registry, mirroring a Go monorepo's internal/ layout.
"""
from .events import Event, EventBus
from .plugins import PluginRegistry, RegistryError

__all__ = ["Event", "EventBus", "PluginRegistry", "RegistryError"]
