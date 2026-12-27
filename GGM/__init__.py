"""Gaussian graphical models."""

from .ebic import select_ebic
from .glasso import glasso_path

__all__ = ["glasso_path", "select_ebic"]
