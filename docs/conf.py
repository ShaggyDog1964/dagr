"""Sphinx configuration for EconGuard documentation."""
from __future__ import annotations

project = "EconGuard"
copyright = "2024, EconGuard Contributors"
author = "EconGuard Contributors"
release = "0.1.0"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]

html_theme = "alabaster"
