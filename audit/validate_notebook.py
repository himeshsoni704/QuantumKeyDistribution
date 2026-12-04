#!/usr/bin/env python3
"""Compatibility entrypoint: validate the canonical paper-review QKD notebook.

The historical original Codex cell audit remains in audit/NOTEBOOK_CELL_AUDIT.md.
This script does not train or execute the notebook.
"""
from validate_paper_notebook import validate

if __name__ == "__main__":
    raise SystemExit(validate())
