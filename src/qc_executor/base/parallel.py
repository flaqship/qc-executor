"""Shared handling of the ``n_jobs`` option for process-parallel executors.

Backends that can spread independent evaluations over worker processes accept
``n_jobs`` with one meaning everywhere: ``1`` (the default) runs serially, a
larger integer caps the number of worker processes, and ``-1`` uses every CPU
core.
"""

from __future__ import annotations

import os
from typing import Any

__all__ = ["validate_n_jobs", "resolve_n_jobs"]


def validate_n_jobs(n_jobs: Any) -> int:
    """Validate an ``n_jobs`` value.

    Args:
        n_jobs: The requested number of worker processes.

    Returns:
        ``n_jobs`` unchanged.

    Raises:
        ValueError: Unless ``n_jobs`` is a positive integer or ``-1``.
            Booleans are rejected even though they are integers.
    """
    if not isinstance(n_jobs, int) or isinstance(n_jobs, bool) or n_jobs == 0 or n_jobs < -1:
        raise ValueError(f"n_jobs must be a positive integer or -1, got {n_jobs!r}")
    return n_jobs


def resolve_n_jobs(n_jobs: int) -> int:
    """Return the effective number of worker processes for ``n_jobs``.

    Args:
        n_jobs: A value accepted by :func:`validate_n_jobs`.

    Returns:
        The CPU core count for ``-1`` (at least 1), otherwise ``n_jobs``.
    """
    if n_jobs == -1:
        return os.cpu_count() or 1
    return n_jobs
