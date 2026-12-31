"""Forwards to src/lca_core.py, where the code lives now.

Kept only for note_books/LCA-Yoav, which finds the repo root by looking for this file and imports `lca_core` from it.
New code: `from src.lca_core import ...`. Delete this file once LCA-Yoav is split or archived.
"""
import sys

from src import lca_core as _lca_core

sys.modules[__name__] = _lca_core
