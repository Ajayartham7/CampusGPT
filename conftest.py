"""
Root conftest.py — ensures the project root is on sys.path so that
`import backend.*` works regardless of which directory pytest is launched from.
"""
import sys
from pathlib import Path

# Insert project root (the directory containing this file) at the front of sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
