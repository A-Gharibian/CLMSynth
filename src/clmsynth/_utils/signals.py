# SPDX-License-Identifier: MIT
# signals.py
"""SIGTERM as an exception, so a run cleans up when a scheduler cancels the job."""

import signal
import threading
from collections.abc import Generator
from contextlib import contextmanager

__all__ = ["Terminated", "sigterm_raises"]


class Terminated(BaseException):
    """SIGTERM, which a scheduler sends to cancel a job or at its time limit. A
    BaseException, like KeyboardInterrupt, so no `except Exception` catches it."""


def _raise_terminated(signum: int, frame: object) -> None:
    raise Terminated


@contextmanager
def sigterm_raises() -> Generator[None, None, None]:
    """Turn SIGTERM into Terminated while a run is on the main thread."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = signal.signal(signal.SIGTERM, _raise_terminated)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)
