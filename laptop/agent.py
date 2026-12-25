"""Starts harness.term from its own folder, without environment variables that the commands it runs would inherit."""
import sys
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[1])
from harness.term.cli import main  # noqa: E402

sys.exit(main())
