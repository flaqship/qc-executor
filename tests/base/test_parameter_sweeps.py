"""Tests for the shared batched parameter-sweep helpers."""

from __future__ import annotations

import pickle

import numpy as np
import pytest
import sympy as sp

from qc_executor.base import ExecutorBase
from qc_executor.base.parameters_base import (
    ParameterSweep,
    build_parameter_sweep,
    check_pair_shapes,
    parse_symbols,
    squeeze_list_axes,
)
from qc_executor.parameters import Parameter


class TestParseSymbols:
    def test_indexed_and_plain_names(self):
        assert parse_symbols(["x[1]", "p"]) == (("x[1]", "x", 1), ("p", "p", 0))

    def test_keeps_the_symbol_objects(self):
        theta = Parameter("theta", 2)
        symbol = sp.Symbol("w[0]")
        parsed = parse_symbols([theta, symbol])
        assert parsed[0][0] is theta and parsed[0][1:] == ("theta", 2)
        assert parsed[1][0] is symbol and parsed[1][1:] == ("w", 0)

    def test_duplicates_are_dropped_in_first_occurrence_order(self):
        assert [s for s, _, _ in parse_symbols(["x[1]", "x[0]", "x[1]"])] == ["x[1]", "x[0]"]


class TestBuildParameterSweep:
    def test_names_are_sorted_and_dimension_is_max_index_plus_one(self):
        sweep = build_parameter_sweep(["x[2]", "a", "x[0]"], {"x": [1.0, 2.0, 3.0], "a": 0.5})
        assert sweep.names == ("a", "x")
        assert sweep.dimensions == {"a": 1, "x": 3}
        assert sweep.signature == (("a", 1), ("x", 3))
        assert sweep.used_indices == ((0,), (0, 2))

    def test_unbatched_values_give_one_row_and_no_axes(self):
        sweep = build_parameter_sweep(["x[0]", "x[1]"], {"x": [0.1, 0.2]})
        assert sweep.shape == ()
        assert sweep.size == 1

    def test_batched_vectors_each_add_an_axis(self):
        sweep = build_parameter_sweep(
            ["x[0]", "p[0]", "q[0]"],
            {"x": [[0.1], [0.2], [0.3]], "p": 1.0, "q": [[1.0], [2.0]]},
        )
        # Sorted names p, q, x; p is not batched and adds no axis.
        assert sweep.shape == (2, 3)
        assert sweep.size == 6

    def test_no_symbols(self):
        sweep = build_parameter_sweep([], {"x": [1.0]})
        assert sweep.names == ()
        assert sweep.shape == ()
        assert sweep.size == 1
        assert sweep.bindings() == [{}]
        assert sweep.arguments() == [()]
        assert sweep.stacked_arguments() == ()

    def test_missing_value_raises(self):
        with pytest.raises(ValueError, match="Parameter 'x' not found"):
            build_parameter_sweep(["x[0]"], {"p": 1.0})

    def test_wrong_dimension_raises(self):
        with pytest.raises(ValueError, match="Wrong format"):
            build_parameter_sweep(["x[0]", "x[1]"], {"x": [[0.1, 0.2, 0.3]]})

    def test_is_picklable(self):
        sweep = build_parameter_sweep(["x[0]"], {"x": [[0.1], [0.2]]})
        restored = pickle.loads(pickle.dumps(sweep))
        assert isinstance(restored, ParameterSweep)
        assert restored.bindings() == sweep.bindings()


class TestSweepViews:
    @pytest.fixture
    def sweep(self):
        # x uses indices 0 and 2 only; p is batched.
        return build_parameter_sweep(
            ["x[0]", "x[2]", "p"],
            {"x": [1.0, 2.0, 3.0], "p": [[10.0], [20.0]]},
        )

    def test_rows_are_the_cartesian_product_in_name_order(self, sweep):
        rows = sweep.rows()
        assert len(rows) == 2
        np.testing.assert_array_equal(rows[1][0], [20.0])  # p
        np.testing.assert_array_equal(rows[1][1], [1.0, 2.0, 3.0])  # x, full vector

    def test_bindings_are_keyed_by_symbol(self, sweep):
        assert sweep.bindings() == [
            {"x[0]": 1.0, "x[2]": 3.0, "p": 10.0},
            {"x[0]": 1.0, "x[2]": 3.0, "p": 20.0},
        ]

    def test_arguments_hold_only_used_elements(self, sweep):
        arguments = sweep.arguments()
        np.testing.assert_array_equal(arguments[0][0], [10.0])
        np.testing.assert_array_equal(arguments[0][1], [1.0, 3.0])

    def test_stacked_arguments(self, sweep):
        p, x = sweep.stacked_arguments()
        np.testing.assert_array_equal(p, [[10.0], [20.0]])
        np.testing.assert_array_equal(x, [[1.0, 3.0], [1.0, 3.0]])

    def test_product_order_is_first_name_outermost(self):
        sweep = build_parameter_sweep(
            ["a", "b"], {"a": [[1.0], [2.0]], "b": [[10.0], [20.0], [30.0]]}
        )
        values = np.array([binding["a"] + binding["b"] for binding in sweep.bindings()])
        np.testing.assert_array_equal(
            values.reshape(sweep.shape), [[11.0, 21.0, 31.0], [12.0, 22.0, 32.0]]
        )

    def test_empty_batch(self):
        sweep = build_parameter_sweep(["x[0]", "x[1]"], {"x": np.empty((0, 2))})
        assert sweep.size == 0
        assert sweep.bindings() == []
        (x,) = sweep.stacked_arguments()
        assert x.shape == (0, 2)


class TestPairShapesAndSqueeze:
    @staticmethod
    def _sweep(batch):
        return build_parameter_sweep(["x"], {"x": [[0.0]] * batch})

    def test_matching_pairs_pass(self):
        check_pair_shapes([self._sweep(3), self._sweep(3)], [self._sweep(2), self._sweep(2)])

    def test_mismatching_pairs_raise(self):
        with pytest.raises(ValueError, match="matching parameter sweep shapes"):
            check_pair_shapes([self._sweep(3), self._sweep(2)], [self._sweep(1)])

    @pytest.mark.parametrize(
        "multiple_circuits, multiple_observables, expected_shape",
        [
            (False, False, (4,)),
            (True, False, (2, 4)),
            (False, True, (3, 4)),
            (True, True, (2, 3, 4)),
        ],
    )
    def test_squeeze_list_axes(self, multiple_circuits, multiple_observables, expected_shape):
        values = np.zeros((2, 3, 4))
        result = squeeze_list_axes(values, multiple_circuits, multiple_observables)
        assert result.shape == expected_shape

    def test_squeeze_to_scalar(self):
        assert np.ndim(squeeze_list_axes([[1.5]], False, False)) == 0

    def test_executor_base_exposes_the_helpers(self):
        sweep = ExecutorBase._parameter_sweep(["x[0]"], {"x": [[1.0], [2.0]]})
        assert sweep.shape == (2,)
        ExecutorBase._check_pair_shapes([sweep], [sweep])
        assert ExecutorBase._squeeze_list_axes([[1.0]], False, False) == 1.0
