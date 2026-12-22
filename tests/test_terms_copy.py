"""TERMS.md is here so people can read the engine's terms before installing
it. The engine shows its own copy, and the two have to say the same.
"""
import os

import warrant_core

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def test_the_terms_here_are_the_ones_the_engine_shows():
    shown = os.path.join(os.path.dirname(warrant_core.__file__), "TERMS.md")
    assert _read(os.path.join(REPO, "TERMS.md")) == _read(shown)
