"""Compatibility entry point for the project-local reset."""

from reset_env import batch_lock, reset

if __name__ == "__main__":
    with batch_lock():
        reset()
