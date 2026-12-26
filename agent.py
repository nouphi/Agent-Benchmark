"""Compatibility entry point for the CLI benchmark. No actions at import time."""

from run_all_bench import main

if __name__ == "__main__":
    raise SystemExit(main())
