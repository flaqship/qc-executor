"""Cross-backend conformance of batched expectation values.

Every backend builds its parameter sweeps through the shared helper in
``qc_executor.base.parameters_base``, so all of them must return the same
values in the same shape.  Each case is checked against a closed-form
reference (single-qubit rotations, e.g. ``<Z>`` after ``ry(a)`` is
``cos(a)``), so the tests do not depend on any one backend being right.

The output contract under test:

* list inputs add leading axes, circuits before observables;
* then one axis per batched circuit parameter vector, in sorted name order;
* then one axis per batched observable parameter vector, in sorted name order;
* unbatched vectors (one row) add no axis.
"""

from __future__ import annotations

import numpy as np
import pytest

from qc_executor import Executor, Parameters, QuantumCircuit, QuantumOperator

BACKENDS = ["pauli_propagation", "qiskit", "pennylane", "qulacs"]
_DEPENDENCIES = {"qiskit": "qiskit", "pennylane": "pennylane", "qulacs": "qulacs"}


@pytest.fixture(scope="module", params=BACKENDS)
def executor(request):
    """An exact executor for every backend whose dependency is installed."""
    if request.param in _DEPENDENCIES:
        pytest.importorskip(_DEPENDENCIES[request.param])
    if request.param == "qiskit":
        return Executor.create("qiskit", backend="statevector")
    return Executor.create(request.param)


def _column(values):
    """Explicit ``(batch, 1)`` batch for a one-element parameter."""
    return [[value] for value in values]


def _ry(*angles):
    """One-qubit circuit applying ``ry`` once per angle expression."""
    circuit = QuantumCircuit(1)
    for angle in angles:
        circuit.ry(0, angle)
    return circuit


Z = QuantumOperator(["Z"], [1.0])
X = QuantumOperator(["X"], [1.0])


def test_single_set_gives_a_scalar(executor):
    x = Parameters("x", 1)
    result = executor.expectation_value(_ry(x[0]), Z, x=[0.4])
    assert np.shape(result) == ()
    assert result == pytest.approx(np.cos(0.4), abs=1e-10)


def test_one_batched_vector_adds_one_axis(executor):
    x = Parameters("x", 1)
    x_values = [0.1, 0.5, 1.2]
    result = executor.expectation_value(_ry(x[0]), Z, x=_column(x_values))
    np.testing.assert_allclose(result, np.cos(x_values), atol=1e-10)


def test_unbatched_vector_adds_no_axis(executor):
    x = Parameters("x", 1)
    p = Parameters("p", 1)
    x_values = [0.1, 0.5, 1.2]
    result = executor.expectation_value(_ry(x[0] * p[0]), Z, x=_column(x_values), p=[2.0])
    np.testing.assert_allclose(result, np.cos(2.0 * np.asarray(x_values)), atol=1e-10)


def test_batched_vectors_form_a_cartesian_product_in_sorted_name_order(executor):
    # Declared z first, but "b" sorts first, so b is the leading axis.
    z = Parameters("z", 1)
    b = Parameters("b", 1)
    b_values = [0.1, 0.2]
    z_values = [0.3, 0.6, 0.9]
    result = executor.expectation_value(
        _ry(z[0], b[0]), Z, z=_column(z_values), b=_column(b_values)
    )
    expected = np.cos(np.add.outer(b_values, z_values))
    assert np.shape(result) == (2, 3)
    np.testing.assert_allclose(result, expected, atol=1e-10)


def test_multi_element_vector_batches_by_row(executor):
    x = Parameters("x", 2)
    x_values = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.7]]
    result = executor.expectation_value(_ry(x[0], x[1]), Z, x=x_values)
    np.testing.assert_allclose(result, np.cos(np.sum(x_values, axis=1)), atol=1e-10)


def test_circuit_axes_come_before_observable_axes(executor):
    x = Parameters("x", 1)
    c = Parameters("c", 1)
    x_values = [0.1, 0.5, 1.2]
    c_values = [1.0, -2.0]
    observable = QuantumOperator(["Z"], [c[0]])
    result = executor.expectation_value(
        _ry(x[0]), observable, x=_column(x_values), c=_column(c_values)
    )
    expected = np.multiply.outer(np.cos(x_values), c_values)
    assert np.shape(result) == (3, 2)
    np.testing.assert_allclose(result, expected, atol=1e-10)


def test_shared_name_in_circuit_and_observable_gives_two_axes(executor):
    x = Parameters("x", 1)
    x_values = [0.2, 0.7]
    observable = QuantumOperator(["Z"], [x[0]])
    result = executor.expectation_value(_ry(x[0]), observable, x=_column(x_values))
    expected = np.multiply.outer(np.cos(x_values), x_values)
    assert np.shape(result) == (2, 2)
    np.testing.assert_allclose(result, expected, atol=1e-10)


def _ry_and_rx(x):
    ry = QuantumCircuit(1)
    ry.ry(0, x[0])
    rx = QuantumCircuit(1)
    rx.rx(0, x[0])
    return [ry, rx]


def test_circuit_and_observable_lists_lead_the_shape(executor):
    x = Parameters("x", 1)
    x_values = np.array([0.1, 0.5, 1.2])
    result = executor.expectation_value(_ry_and_rx(x), [Z, X], x=_column(x_values))
    # ry(a)|0>: <Z> = cos a, <X> = sin a.  rx(a)|0>: <Z> = cos a, <X> = 0.
    expected = [
        [np.cos(x_values), np.sin(x_values)],
        [np.cos(x_values), np.zeros_like(x_values)],
    ]
    assert np.shape(result) == (2, 2, 3)
    np.testing.assert_allclose(result, expected, atol=1e-10)


def test_single_input_list_axes_are_dropped(executor):
    x = Parameters("x", 1)
    x_values = np.array([0.1, 0.5, 1.2])
    circuits = _ry_and_rx(x)

    circuit_list = executor.expectation_value(circuits, Z, x=_column(x_values))
    np.testing.assert_allclose(circuit_list, [np.cos(x_values)] * 2, atol=1e-10)

    observable_list = executor.expectation_value(circuits[0], [Z, X], x=_column(x_values))
    np.testing.assert_allclose(observable_list, [np.cos(x_values), np.sin(x_values)], atol=1e-10)


def test_circuits_with_different_parameter_layouts(executor):
    # Different vector names per circuit: on Qiskit this takes the per-pair
    # fallback path instead of the single combined OpTree evaluation.
    x = Parameters("x", 1)
    y = Parameters("y", 1)
    x_values = [0.1, 0.5, 1.2]
    y_values = [0.3, 0.4, 0.8]
    result = executor.expectation_value(
        [_ry(x[0]), _ry(y[0])], [Z, X], x=_column(x_values), y=_column(y_values)
    )
    expected = [
        [np.cos(x_values), np.sin(x_values)],
        [np.cos(y_values), np.sin(y_values)],
    ]
    assert np.shape(result) == (2, 2, 3)
    np.testing.assert_allclose(result, expected, atol=1e-10)


def test_mismatched_sweep_shapes_raise(executor):
    x = Parameters("x", 1)
    unparametrized = QuantumCircuit(1)
    unparametrized.h(0)
    with pytest.raises(ValueError, match="matching parameter sweep shapes"):
        executor.expectation_value([_ry(x[0]), unparametrized], Z, x=_column([0.1, 0.5]))


class TestSkippedVectorIndex:
    """A circuit using only x[0] and x[2] takes all three values of x.

    The vector's length is its highest used index plus one, on every backend;
    the unused x[1] is ignored.
    """

    @staticmethod
    def _circuit():
        x = Parameters("x", 3)
        return _ry(x[0], x[2])

    def test_single_set(self, executor):
        result = executor.expectation_value(self._circuit(), Z, x=[0.1, 99.0, 0.2])
        assert result == pytest.approx(np.cos(0.3), abs=1e-10)

    def test_batch(self, executor):
        x_values = [[0.1, 99.0, 0.2], [0.3, -99.0, 0.4]]
        result = executor.expectation_value(self._circuit(), Z, x=x_values)
        np.testing.assert_allclose(result, np.cos([0.3, 0.7]), atol=1e-10)

    def test_only_the_used_elements_is_rejected(self, executor):
        with pytest.raises(ValueError, match="Parameter 'x' has 2 values"):
            executor.expectation_value(self._circuit(), Z, x=[0.1, 0.2])
