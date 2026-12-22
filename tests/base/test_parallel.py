"""Tests for the shared ``n_jobs`` validation and resolution."""

from __future__ import annotations

import pytest

from qc_executor.base.parallel import resolve_n_jobs, validate_n_jobs


@pytest.mark.parametrize("n_jobs", [1, 2, 16, -1])
def test_valid_values_pass_through(n_jobs):
    assert validate_n_jobs(n_jobs) == n_jobs


@pytest.mark.parametrize("n_jobs", [0, -2, 1.5, "2", None, True, False])
def test_invalid_values_raise(n_jobs):
    with pytest.raises(ValueError, match="n_jobs must be a positive integer or -1"):
        validate_n_jobs(n_jobs)


def test_minus_one_resolves_to_the_cpu_count(monkeypatch):
    monkeypatch.setattr("qc_executor.base.parallel.os.cpu_count", lambda: 8)
    assert resolve_n_jobs(-1) == 8


def test_minus_one_resolves_to_one_when_the_cpu_count_is_unknown(monkeypatch):
    monkeypatch.setattr("qc_executor.base.parallel.os.cpu_count", lambda: None)
    assert resolve_n_jobs(-1) == 1


def test_positive_values_resolve_to_themselves():
    assert resolve_n_jobs(3) == 3
