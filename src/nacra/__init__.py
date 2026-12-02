"""Nacra: an open, agent-native control plane for agent evaluation and data generation."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("nacra")
except PackageNotFoundError:  # running from a source tree without an install
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
