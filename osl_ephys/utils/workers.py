"""Starting worker processes from a script or notebook."""

import sys
from contextlib import contextmanager


@contextmanager
def without_main():
    """Start worker processes that do not run the user's script again.

    A spawned process (the default on macOS and Windows) first runs the script
    that started it, so a script that starts workers outside an
    ``if __name__ == "__main__":`` block fails. Processes started in this
    context skip that: what they need from the script has to be sent to them
    by value, e.g. with cloudpickle. It has to stay open for as long as a pool
    may start processes.
    """
    main = sys.modules["__main__"]
    hidden = {k: vars(main)[k] for k in ("__file__", "__spec__") if k in vars(main)}
    # Where multiprocessing looks for the script to run
    vars(main).pop("__file__", None)
    main.__spec__ = None
    try:
        yield
    finally:
        vars(main).update(hidden)
