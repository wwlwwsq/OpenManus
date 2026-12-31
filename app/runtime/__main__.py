"""``python -m app.runtime`` shortcut for ``python -m app.runtime.cli``."""
import sys

from app.runtime.cli import main


if __name__ == "__main__":
    sys.exit(main())
