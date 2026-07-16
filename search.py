"""Direct entry point for `python3 search.py`."""
from cli.search import main
from core.pipeline import run_search

__all__ = ["main", "run_search"]


if __name__ == "__main__":
    main()
