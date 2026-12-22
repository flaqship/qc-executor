"""Tests carried over from ``integration-support`` for behaviour sQUlearn relies on.

Merged in with ``integration-support``; the tests both branches share live in
``test_qiskit_executor.py``, which is kept exactly as on ``integration-support-ir``.
"""

from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit as QiskitQC
from qiskit.primitives import (
    BaseEstimatorV2,
    BaseSamplerV2,
    StatevectorEstimator,
    StatevectorSampler,
)
from qiskit.quantum_info import SparsePauliOp

from qc_executor import ParameterBatchWarning, QuantumCircuit
from qc_executor.parameters import Parameters
from qc_executor.qiskit.qiskit_executor import BackendEstimator as BackendEstimatorV2
from qc_executor.qiskit.qiskit_executor import QiskitExecutor
from qc_executor.quantum_operator import QuantumOperator

try:
    # qiskit-aer may be installed but incompatible with an older/newer pinned
    # Qiskit (e.g. CI matrices that force a specific Qiskit version); treat
    # that the same as "not installed" and let the per-test importorskip
    # calls below skip the tests that need it.
    from qiskit_aer import Aer
except ImportError:
    Aer = None


def _build_circuit(num_qubits, operations):
    qc = QuantumCircuit(num_qubits)
    for gate_name, gate_args in operations:
        getattr(qc, gate_name)(*gate_args)
    return qc


class TestQiskitExecutor:

    def test_shot_based_aer_statevector_string_backend_uses_aer(self):
        """ "aer_statevector" is the real-Aer-sampling counterpart to
        "statevector"'s analytic noise model - same exact state, different
        (both unbiased) estimator."""
        pytest.importorskip("qiskit_aer", exc_type=ImportError)

        executor = QiskitExecutor(backend="aer_statevector", shots=32, seed=0)

        assert executor._backend is not None
        assert executor._backend.name == "aer_simulator_statevector"
        assert isinstance(executor._estimator, BaseEstimatorV2)
        assert not isinstance(executor._estimator, StatevectorEstimator)
        assert isinstance(executor._sampler, BaseSamplerV2)
        assert not isinstance(executor._sampler, StatevectorSampler)

    def test_shot_based_statevector_string_backend_stays_exact_reference(self):
        """ "statevector" never needs Aer, even with shots set - it stays on
        Qiskit's reference primitives, applying shots as an analytic noise
        model (default_precision/default_shots) instead."""
        executor = QiskitExecutor(backend="statevector", shots=32, seed=0)

        assert executor._backend is None
        assert isinstance(executor._estimator, StatevectorEstimator)
        assert isinstance(executor._sampler, StatevectorSampler)
        assert executor._estimator.default_precision == pytest.approx(1 / 32**0.5)
        assert executor._sampler.default_shots == 32


class TestQiskitExecutorParameterBatching:
    """Passing several parameter sets at once via an extra leading axis - the
    same convention the PennyLane and Qulacs backends use - now works and
    returns one result per set. Previously the same input silently returned
    the wrong value (only the first set), or raised for statevector()."""

    def test_expectation_value_batch_of_parameter_sets(self):
        x = Parameters("x", 1)
        qc = _build_circuit(1, [("ry", [0, x[0]])])
        operator = QuantumOperator(["Z"], [1.0])
        executor = QiskitExecutor(backend="statevector")

        x_values = [0.1, 0.5, 1.0]
        batched = executor.expectation_value(qc, operator, x=[[v] for v in x_values])
        individually = [executor.expectation_value(qc, operator, x=[v]) for v in x_values]

        assert np.shape(batched) == (3,)
        assert np.allclose(batched, individually, atol=1e-10)

    def test_expectation_value_batch_uses_vectorized_estimator_pub(self):
        x = Parameters("x", 1)
        qc = _build_circuit(1, [("ry", [0, x[0]])])
        operator = QuantumOperator(["Z"], [1.0])
        executor = QiskitExecutor(backend="statevector")

        with patch.object(executor._estimator, "run", wraps=executor._estimator.run) as run:
            result = executor.expectation_value(qc, operator, x=[[0.1], [0.5], [1.0]])

        pubs = run.call_args.args[0]
        assert run.call_count == 1
        assert len(pubs) == 1
        assert np.shape(pubs[0][2]) == (3, 1)
        np.testing.assert_allclose(result, np.cos([0.1, 0.5, 1.0]), atol=1e-10)

    def test_expectation_value_cartesian_parameter_sweeps(self):
        x = Parameters("x", 1)
        p = Parameters("p", 1)
        qc = _build_circuit(1, [("ry", [0, p[0] * x[0]])])
        operator = QuantumOperator(["Z"], [1.0])
        executor = QiskitExecutor(backend="statevector")

        with patch.object(executor._estimator, "run", wraps=executor._estimator.run) as run:
            result = executor.expectation_value(
                qc, operator, x=[[0.1], [0.3], [0.5]], p=[[0.2], [0.4]]
            )

        assert result.shape == (2, 3)
        np.testing.assert_allclose(result, np.cos(np.outer([0.2, 0.4], [0.1, 0.3, 0.5])))
        assert len(run.call_args.args[0]) == 1
        assert np.shape(run.call_args.args[0][0][2]) == (6, 2)

    @pytest.mark.parametrize("p_values", [[[0.2], [0.4]], [[0.2], [0.4], [0.6]]])
    def test_expectation_value_cartesian_matches_pennylane(self, p_values):
        pytest.importorskip("pennylane")
        from qc_executor.pennylane import PennyLaneExecutor

        x = Parameters("x", 1)
        p = Parameters("p", 1)
        qc = _build_circuit(1, [("ry", [0, p[0] * x[0]])])
        operator = QuantumOperator(["Z"], [1.0])
        values = {"x": [[0.1], [0.3], [0.5]], "p": p_values}

        qiskit_result = QiskitExecutor(backend="statevector").expectation_value(
            qc, operator, **values
        )
        pennylane_result = PennyLaneExecutor().expectation_value(qc, operator, **values)

        assert qiskit_result.shape == (len(p_values), 3)
        np.testing.assert_allclose(qiskit_result, pennylane_result, atol=1e-10)

    def test_expectation_value_cartesian_observable_and_shared_parameters(self):
        x = Parameters("x", 1)
        coefficient = Parameters("coefficient", 1)
        qc = _build_circuit(1, [("ry", [0, x[0]])])
        executor = QiskitExecutor(backend="statevector")

        result = executor.expectation_value(
            qc,
            QuantumOperator(["Z"], [coefficient[0]]),
            x=[[0.1], [0.5], [1.0]],
            coefficient=[[1.0], [2.0]],
        )
        assert result.shape == (3, 2)
        np.testing.assert_allclose(result, np.cos([0.1, 0.5, 1.0])[:, None] * [1.0, 2.0])

        shared = executor.expectation_value(qc, QuantumOperator(["Z"], [x[0]]), x=[[0.2], [0.7]])
        assert shared.shape == (2, 2)
        np.testing.assert_allclose(shared, np.cos([0.2, 0.7])[:, None] * [0.2, 0.7])

    def test_expectation_value_cartesian_vector_rows_and_three_sweeps(self):
        pytest.importorskip("pennylane")
        from qc_executor.pennylane import PennyLaneExecutor

        x = Parameters("x", 2)
        p = Parameters("p", 1)
        coefficient = Parameters("coefficient", 1)
        qc = _build_circuit(1, [("ry", [0, x[0] * p[0]]), ("rz", [0, x[1]])])
        operator = QuantumOperator(["X"], [coefficient[0]])
        values = {
            "p": [[0.2], [0.4]],
            "x": [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
            "coefficient": [[1.0], [2.0], [3.0], [4.0]],
        }

        result = QiskitExecutor(backend="statevector").expectation_value(qc, operator, **values)
        reference = PennyLaneExecutor().expectation_value(qc, operator, **values)

        assert result.shape == (2, 3, 4)
        np.testing.assert_allclose(result, reference, atol=1e-10)

    def test_expectation_value_cartesian_heterogeneous_circuit_list(self):
        x = Parameters("x", 1)
        y = Parameters("y", 1)
        circuits = [
            _build_circuit(1, [("ry", [0, x[0]])]),
            _build_circuit(1, [("rx", [0, y[0]])]),
        ]
        operator = QuantumOperator(["Z"], [1.0])
        executor = QiskitExecutor(backend="statevector")

        result = executor.expectation_value(circuits, operator, x=[[0.1], [0.5]], y=[[0.2], [0.7]])
        assert result.shape == (2, 2)
        np.testing.assert_allclose(result, [np.cos([0.1, 0.5]), np.cos([0.2, 0.7])])

        with pytest.raises(ValueError, match="matching parameter sweep shapes"):
            executor.expectation_value(circuits, operator, x=[[0.1]], y=[[0.2], [0.7]])

    def test_expectation_value_heterogeneous_observable_list(self):
        first = Parameters("first", 1)
        second = Parameters("second", 1)
        qc = _build_circuit(1, [("h", [0])])
        operators = [QuantumOperator(["X"], [first[0]]), QuantumOperator(["X"], [second[0]])]

        result = QiskitExecutor(backend="statevector").expectation_value(
            qc, operators, first=[[1.0], [2.0]], second=[[3.0], [4.0]]
        )

        assert result.shape == (2, 2)
        np.testing.assert_allclose(result, [[1.0, 2.0], [3.0, 4.0]])

    def test_expectation_value_missing_parameter(self):
        x = Parameters("x", 1)
        qc = _build_circuit(1, [("ry", [0, x[0]])])

        with pytest.raises(ValueError, match="Parameter 'x' not found"):
            QiskitExecutor(backend="statevector").expectation_value(
                qc, QuantumOperator(["Z"], [1.0])
            )

    def test_expectation_value_cartesian_singleton_lists_and_empty_batch(self):
        x = Parameters("x", 1)
        qc = _build_circuit(1, [("ry", [0, x[0]])])
        operator = QuantumOperator(["Z"], [1.0])
        executor = QiskitExecutor(backend="statevector")

        result = executor.expectation_value([qc], [operator], x=[[0.1], [0.5]])
        assert result.shape == (1, 1, 2)
        np.testing.assert_allclose(result[0, 0], np.cos([0.1, 0.5]))
        assert executor.expectation_value(qc, operator, x=np.empty((0, 1))).shape == (0,)

    def test_expectation_value_batch_groups_distinct_observables_and_circuits(self):
        x = Parameters("x", 1)
        coefficient = Parameters("coefficient", 1)
        circuits = [
            _build_circuit(1, [("ry", [0, x[0]])]),
            _build_circuit(1, [("rx", [0, x[0]])]),
        ]
        operators = [
            QuantumOperator(["Z"], [coefficient[0]]),
            QuantumOperator(["X"], [coefficient[0]]),
        ]
        executor = QiskitExecutor(backend="statevector")
        parameter_values = {"x": [[0.1], [0.5], [1.0]], "coefficient": [[2.0], [3.0], [2.0]]}

        with patch.object(executor._estimator, "run", wraps=executor._estimator.run) as run:
            result = executor.expectation_value(circuits, operators, **parameter_values)

        pubs = run.call_args.args[0]
        assert run.call_count == 1
        assert len(pubs) == 8
        assert (
            sum(np.asarray(pub[2]).shape[0] if np.ndim(pub[2]) == 2 else 1 for pub in pubs) == 36
        )
        expected = np.array(
            [
                [
                    [
                        [
                            executor.expectation_value(
                                circuit, operator, x=[angle], coefficient=[scale]
                            )
                            for scale in [2.0, 3.0, 2.0]
                        ]
                        for angle in [0.1, 0.5, 1.0]
                    ]
                    for operator in operators
                ]
                for circuit in circuits
            ]
        )
        assert result.shape == (2, 2, 3, 3)
        np.testing.assert_allclose(result, expected, atol=1e-10)

    def test_expectation_value_batch_seed_reproducibility(self):
        x = Parameters("x", 1)
        qc = _build_circuit(1, [("ry", [0, x[0]])])
        operator = QuantumOperator(["Z"], [1.0])
        values = [[0.1], [0.5], [1.0]]

        first = QiskitExecutor(backend=StatevectorEstimator(seed=7), shots=1000)
        second = QiskitExecutor(backend=StatevectorEstimator(seed=7), shots=1000)

        np.testing.assert_array_equal(
            first.expectation_value(qc, operator, x=values),
            second.expectation_value(qc, operator, x=values),
        )

    def test_expectation_value_batch_with_aer_estimator(self):
        aer = pytest.importorskip("qiskit_aer", exc_type=ImportError)
        x = Parameters("x", 1)
        qc = _build_circuit(1, [("ry", [0, x[0]])])
        operator = QuantumOperator(["Z"], [1.0])
        backend = aer.AerSimulator(max_parallel_threads=2, max_parallel_experiments=2)
        executor = QiskitExecutor(backend=backend, shots=4096)

        with patch.object(executor._estimator, "run", wraps=executor._estimator.run) as run:
            result = executor.expectation_value(qc, operator, x=[[0.0], [np.pi]])

        assert len(run.call_args.args[0]) == 1
        np.testing.assert_allclose(result, [1.0, -1.0], atol=0.05)

    def test_expectation_value_batch_with_shots_matches_analytic_values(self):
        x = Parameters("x", 1)
        circuit = _build_circuit(1, [("ry", [0, x[0]])])
        operator = QuantumOperator(["Z"], [1.0])
        angles = np.array([0.3, 0.9, 1.8])
        executor = QiskitExecutor(backend="aer", shots=20000, seed=3)

        result = executor.expectation_value(circuit, operator, x=angles[:, None])
        np.testing.assert_allclose(result, np.cos(angles), atol=0.04)

    @pytest.mark.parametrize("results", [[], [SimpleNamespace(data=SimpleNamespace(evs=[1.0]))]])
    def test_expectation_value_batch_rejects_malformed_primitive_results(self, results):
        x = Parameters("x", 1)
        qc = _build_circuit(1, [("ry", [0, x[0]])])
        operator = QuantumOperator(["Z"], [1.0])
        executor = QiskitExecutor(backend="statevector")
        job = SimpleNamespace(result=lambda: results)

        with patch.object(executor._estimator, "run", return_value=job):
            with pytest.raises(ValueError, match="Estimator returned an unexpected number"):
                executor.expectation_value(qc, operator, x=[[0.1], [0.5], [1.0]])

    def test_expectation_value_flat_list_previously_silently_wrong(self):
        """A flat list for a 1-dimensional parameter used to be misread as
        one value (arr[p.index] with p.index==0 just picked element 0),
        silently discarding the rest without any error. It is now a batch,
        exactly as it already is for the PennyLane and Qulacs backends, and
        a ParameterBatchWarning asks for the explicit (batch, 1) form."""
        x = Parameters("x", 1)
        qc = _build_circuit(1, [("ry", [0, x[0]])])
        operator = QuantumOperator(["Z"], [1.0])
        executor = QiskitExecutor(backend="statevector")

        x_values = [0.1, 0.5, 1.0]
        with pytest.warns(ParameterBatchWarning, match="batch of 3"):
            batched = executor.expectation_value(qc, operator, x=x_values)
        individually = [executor.expectation_value(qc, operator, x=[v]) for v in x_values]

        assert np.shape(batched) == (3,)
        assert np.allclose(batched, individually, atol=1e-10)

    def test_expectation_value_single_set_unaffected_by_batching_support(self):
        x = Parameters("x", 1)
        qc = _build_circuit(1, [("ry", [0, x[0]])])
        operator = QuantumOperator(["Z"], [1.0])
        executor = QiskitExecutor(backend="statevector")

        result = executor.expectation_value(qc, operator, x=[0.3])

        assert np.shape(result) == ()

    def test_expectation_value_batch_with_list_of_circuits(self):
        """The parameter-set batch axis and the circuit-list axis are
        independent: circuits lead, batch trails."""
        x = Parameters("x", 1)
        qc1 = _build_circuit(1, [("ry", [0, x[0]])])
        qc2 = _build_circuit(1, [("rx", [0, x[0]])])
        operator = QuantumOperator(["Z"], [1.0])
        executor = QiskitExecutor(backend="statevector")

        x_values = [0.1, 0.5]
        batched = executor.expectation_value([qc1, qc2], operator, x=[[v] for v in x_values])

        assert np.shape(batched) == (2, 2)
        for row, qc in zip(batched, (qc1, qc2)):
            expected = [executor.expectation_value(qc, operator, x=[v]) for v in x_values]
            assert np.allclose(row, expected, atol=1e-10)

    def test_derivatives_batch_disagreeing_batch_sizes_raise(self):
        x = Parameters("x", 1)
        p_obs = Parameters("p_obs", 1)
        qc = _build_circuit(1, [("ry", [0, x[0]])])
        operator = QuantumOperator(["Z"], [p_obs[0]])
        executor = QiskitExecutor(backend="statevector")

        with pytest.raises(ValueError, match="must share the same batch size"):
            executor.expectation_value_derivatives(
                qc, operator, "x", x=[[0.1], [0.2], [0.3]], p_obs=[[1.0], [2.0]]
            )

    def test_statevector_batch_of_parameter_sets(self):
        """Previously raised TypeError: Cannot assign object ([...]) object
        to parameter - a hard crash rather than a silent wrong value, since
        statevector() binds parameters directly instead of going through
        OpTree."""
        x = Parameters("x", 1)
        qc = _build_circuit(1, [("rx", [0, x[0]])])
        executor = QiskitExecutor(backend="statevector")

        x_values = [0.1, 0.5, 1.0]
        batched = executor.statevector(qc, x=[[v] for v in x_values])
        individually = np.array([executor.statevector(qc, x=[v]) for v in x_values])

        assert batched.shape == (3, 2)
        assert np.allclose(batched, individually, atol=1e-10)

    def test_statevector_parallel_matches_serial(self):
        x = Parameters("x", 1)
        p = Parameters("p", 1)
        qc = _build_circuit(2, [("rx", [0, x[0]]), ("ry", [1, p[0]])])
        values = {"x": [[0.1], [0.5], [1.0]], "p": [0.4]}
        expected = QiskitExecutor().statevector(qc, **values)
        with patch(
            "qc_executor.qiskit.qiskit_executor.ProcessPoolExecutor",
            wraps=ProcessPoolExecutor,
        ) as pool:
            result = QiskitExecutor(n_jobs=2, parallel_min_batch_size=2).statevector(qc, **values)
        assert pool.call_count == 1
        np.testing.assert_allclose(result, expected, atol=1e-10)

    def test_statevector_parallel_threshold(self):
        x = Parameters("x", 1)
        qc = _build_circuit(1, [("ry", [0, x[0]])])
        executor = QiskitExecutor(n_jobs=2, parallel_min_batch_size=3)
        with patch("qc_executor.qiskit.qiskit_executor.ProcessPoolExecutor") as pool:
            result = executor.statevector(qc, x=[[0.1], [0.5]])
        pool.assert_not_called()
        np.testing.assert_allclose(result, QiskitExecutor().statevector(qc, x=[[0.1], [0.5]]))

    @pytest.mark.parametrize("threshold", [1, 1.5, True])
    def test_invalid_statevector_parallel_threshold(self, threshold):
        with pytest.raises(ValueError, match="parallel_min_batch_size"):
            QiskitExecutor(parallel_min_batch_size=threshold)

    def test_statevector_cartesian_product_of_batches(self):
        """Batched statevector evaluations form a Cartesian product, matching other backends."""
        x = Parameters("x", 1)
        p = Parameters("p", 1)
        qc = _build_circuit(1, [("ry", [0, x[0]]), ("rx", [0, p[0]])])
        executor = QiskitExecutor(backend="statevector")

        x_values = [[0.1], [0.2]]  # batch of 2
        p_values = [[0.3], [0.4]]  # batch of 2
        # Cartesian product should give 2 * 2 = 4 statevectors
        # Sorted by parameter name: "p" comes before "x", so p is outer loop
        result = executor.statevector(qc, x=x_values, p=p_values)
        assert result.shape == (4, 2)

        # Verify each combination is computed correctly.
        # Order: sorted names, so p iterates outer (slower), x iterates inner (faster)
        expected = np.array(
            [
                executor.statevector(qc, x=[0.1], p=[0.3]),
                executor.statevector(qc, x=[0.2], p=[0.3]),
                executor.statevector(qc, x=[0.1], p=[0.4]),
                executor.statevector(qc, x=[0.2], p=[0.4]),
            ]
        )
        np.testing.assert_allclose(result, expected, atol=1e-10)

    def test_statevector_cartesian_product_parallel_matches_serial(self):
        """Parallel execution of Cartesian product batches matches serial."""
        x = Parameters("x", 1)
        p = Parameters("p", 1)
        qc = _build_circuit(2, [("ry", [0, x[0]]), ("rx", [1, p[0]])])

        x_values = [[0.1], [0.2]]  # batch of 2
        p_values = [[0.3], [0.4]]  # batch of 2
        # Cartesian product: 2 * 2 = 4 statevectors

        serial = QiskitExecutor(backend="statevector").statevector(qc, x=x_values, p=p_values)
        parallel = QiskitExecutor(
            backend="statevector", n_jobs=2, parallel_min_batch_size=2
        ).statevector(qc, x=x_values, p=p_values)

        assert serial.shape == (4, 4)
        assert parallel.shape == (4, 4)
        np.testing.assert_allclose(serial, parallel, atol=1e-10)

    def test_sample_batch_of_parameter_sets(self):
        x = Parameters("x", 1)
        qc = _build_circuit(1, [("rx", [0, x[0]])])
        executor = QiskitExecutor(backend="aer", shots=2000, seed=0)

        result = executor.sample(qc, x=[[0.0], [np.pi]])

        assert isinstance(result, list)
        assert len(result) == 2
        assert result[0] == {"0": 2000}
        assert result[1]["1"] >= 1900

    def test_probabilities_exact_batch_of_parameter_sets(self):
        x = Parameters("x", 1)
        qc = _build_circuit(1, [("ry", [0, x[0]])])
        executor = QiskitExecutor(backend="statevector")

        x_values = [0.1, 0.5, 1.0]
        batched = executor.probabilities(qc, x=[[v] for v in x_values])
        individually = [executor.probabilities(qc, x=[v]) for v in x_values]

        assert batched == individually


class TestQiskitExecutorChainedDerivatives:
    """expectation_value_derivatives() accepts a tuple of parameters for
    higher-order (chained) derivatives, in addition to the existing single
    string/ParameterVectorElement form. One axis per tuple position, sized by
    how many concrete parameters that position expands to (1 for a single
    element, the vector length for a full ParameterVector name) - the same
    convention batching (WP-11) already established for the leading axis."""

    def test_second_order_pure_circuit_matches_finite_differences(self):
        x = Parameters("x", 2)
        qc = _build_circuit(2, [("h", [0]), ("ry", [0, x[0]]), ("cx", [0, 1]), ("ry", [1, x[1]])])
        operator = QuantumOperator(["IZ", "ZI"], [1.0, 1.0])
        executor = QiskitExecutor(backend="statevector")
        x_vals = [0.3, 0.7]

        analytic = executor.expectation_value_derivatives(qc, operator, ("x", "x"), x=x_vals)

        h = 1e-4

        def f(xv):
            return executor.expectation_value(qc, operator, x=xv)

        fd = np.zeros((2, 2))
        for i in range(2):
            for j in range(2):
                xpp, xpm, xmp, xmm = (list(x_vals) for _ in range(4))
                xpp[i] += h
                xpp[j] += h
                xpm[i] += h
                xpm[j] -= h
                xmp[i] -= h
                xmp[j] += h
                xmm[i] -= h
                xmm[j] -= h
                fd[i, j] = (f(xpp) - f(xpm) - f(xmp) + f(xmm)) / (4 * h * h)

        assert analytic.shape == (2, 2)
        np.testing.assert_allclose(analytic, fd, atol=1e-4)

    def test_mixed_second_order_circuit_and_observable_matches_finite_differences(self):
        x = Parameters("x", 1)
        p_obs = Parameters("p_obs", 1)
        qc = _build_circuit(1, [("ry", [0, x[0]])])
        operator = QuantumOperator(["Z"], [p_obs[0]])
        executor = QiskitExecutor(backend="statevector")
        x_val, p_obs_val = 0.3, 0.9

        analytic = executor.expectation_value_derivatives(
            qc, operator, ("p_obs", "x"), x=[x_val], p_obs=[p_obs_val]
        )

        h = 1e-4

        def f(xv, pv):
            return executor.expectation_value(qc, operator, x=[xv], p_obs=[pv])

        finite_difference = (
            f(x_val + h, p_obs_val + h)
            - f(x_val + h, p_obs_val - h)
            - f(x_val - h, p_obs_val + h)
            + f(x_val - h, p_obs_val - h)
        ) / (4 * h * h)

        assert analytic.shape == (1, 1)
        np.testing.assert_allclose(analytic[0, 0], finite_difference, atol=1e-4)

    def test_third_order_mixed_matches_finite_differences(self):
        x = Parameters("x", 1)
        p_obs = Parameters("p_obs", 1)
        qc = _build_circuit(1, [("ry", [0, x[0]])])
        operator = QuantumOperator(["Z"], [p_obs[0]])
        executor = QiskitExecutor(backend="statevector")
        x_val, p_obs_val = 0.3, 0.9

        analytic = executor.expectation_value_derivatives(
            qc, operator, ("p_obs", "x", "x"), x=[x_val], p_obs=[p_obs_val]
        )

        h = 2e-3

        def f(xv, pv):
            return executor.expectation_value(qc, operator, x=[xv], p_obs=[pv])

        def d2f_dxdx(pv):
            return (f(x_val + h, pv) - 2 * f(x_val, pv) + f(x_val - h, pv)) / (h * h)

        finite_difference = (d2f_dxdx(p_obs_val + h) - d2f_dxdx(p_obs_val - h)) / (2 * h)

        assert analytic.shape == (1, 1, 1)
        np.testing.assert_allclose(analytic[0, 0, 0], finite_difference, atol=1e-2)

    def test_batch_of_parameter_sets_with_tuple_derivative(self):
        x = Parameters("x", 1)
        qc = _build_circuit(1, [("ry", [0, x[0]])])
        operator = QuantumOperator(["Z"], [1.0])
        executor = QiskitExecutor(backend="statevector")

        x_values = [0.1, 0.5, 1.0]
        batched = executor.expectation_value_derivatives(
            qc, operator, ("x", "x"), x=[[v] for v in x_values]
        )
        individually = [
            executor.expectation_value_derivatives(qc, operator, ("x", "x"), x=[v])
            for v in x_values
        ]

        assert batched.shape == (3, 1, 1)
        np.testing.assert_allclose(batched, individually, atol=1e-10)

    def test_single_element_tuple_matches_plain_element_form(self):
        x = Parameters("x", 1)
        qc = _build_circuit(1, [("ry", [0, x[0]])])
        operator = QuantumOperator(["Z"], [1.0])
        executor = QiskitExecutor(backend="statevector")

        tuple_form = executor.expectation_value_derivatives(qc, operator, (x[0],), x=[0.3])
        plain_form = executor.expectation_value_derivatives(qc, operator, x[0], x=[0.3])

        np.testing.assert_allclose(tuple_form, plain_form)

    def test_three_orderings_of_a_mixed_derivative_agree(self):
        """Regression guard at the executor level for the _differentiate_inplace
        aliasing bug: a coupled gate angle (x*p) makes an intermediate node's
        own factor parameter-dependent, which used to make chained
        differentiation order-dependent (mathematically it must not be)."""
        x = Parameters("x", 1)
        p = Parameters("p", 1)
        qc = _build_circuit(1, [("ry", [0, x[0] * p[0]])])
        operator = QuantumOperator(["Z"], [1.0])
        executor = QiskitExecutor(backend="statevector")
        kwargs = {"x": [0.3], "p": [0.5]}

        same_twice_then_different = executor.expectation_value_derivatives(
            qc, operator, (x[0], x[0], p[0]), **kwargs
        )
        different_first = executor.expectation_value_derivatives(
            qc, operator, (p[0], x[0], x[0]), **kwargs
        )
        interleaved = executor.expectation_value_derivatives(
            qc, operator, (x[0], p[0], x[0]), **kwargs
        )

        np.testing.assert_allclose(same_twice_then_different, different_first, atol=1e-10)
        np.testing.assert_allclose(same_twice_then_different, interleaved, atol=1e-10)

    def test_tuple_with_unknown_parameter_position_falls_back_to_zero(self):
        x = Parameters("x", 1)
        qc = _build_circuit(1, [("ry", [0, x[0]])])
        operator = QuantumOperator(["Z"], [1.0])
        executor = QiskitExecutor(backend="statevector")

        result = executor.expectation_value_derivatives(qc, operator, ("x", "p_obs"), x=[0.3])

        assert result == 0.0


class _TaggedEstimator(BaseEstimatorV2):
    """Minimal V2 Estimator wrapper for TestPrimitiveWrapperHook.

    Must genuinely subclass BaseEstimatorV2 (not just duck-type run()):
    qc_executor's own OpTree evaluation dispatches on isinstance() of
    BaseEstimatorV1/V2 - a wrapper's return value has to satisfy that too,
    exactly as sQUlearn's ExecutorEstimatorV1/V2 already do.
    """

    def __init__(self, primitive):
        self.primitive = primitive
        self.run_count = 0

    def run(self, pubs, *, precision=None):
        self.run_count += 1
        return self.primitive.run(pubs, precision=precision)

    @property
    def options(self):
        return self.primitive.options


class _TaggedSampler(BaseSamplerV2):
    """Minimal V2 Sampler wrapper - see :class:`_TaggedEstimator`."""

    def __init__(self, primitive):
        self.primitive = primitive
        self.run_count = 0

    def run(self, pubs, *, shots=None):
        self.run_count += 1
        return self.primitive.run(pubs, shots=shots)

    @property
    def options(self):
        return self.primitive.options


def _tag_primitive(primitive, kind):
    return _TaggedEstimator(primitive) if kind == "estimator" else _TaggedSampler(primitive)


class TestFunctioningShotsSetter:
    """``executor.shots = n`` after construction must reconfigure the
    *existing* primitives in place - not just update bookkeeping - so the
    change takes effect on the very next ``run()`` without a rebuild."""

    def test_shots_setter_updates_aer_estimator_precision_in_place(self):
        pytest.importorskip("qiskit_aer", exc_type=ImportError)
        executor = QiskitExecutor(backend="aer", shots=100)
        estimator_before = executor.raw_estimator

        executor.shots = 4096

        assert executor.raw_estimator is estimator_before  # mutated, not rebuilt
        assert executor.estimator.options.default_precision == pytest.approx(1 / 4096**0.5)

    def test_shots_setter_updates_aer_sampler_shots_in_place(self):
        pytest.importorskip("qiskit_aer", exc_type=ImportError)
        executor = QiskitExecutor(backend="aer", shots=100)
        sampler_before = executor.raw_sampler

        executor.shots = 4096

        assert executor.raw_sampler is sampler_before
        assert executor.sampler.options.default_shots == 4096

    def test_shots_setter_updates_statevector_reference_primitives_in_place(self):
        executor = QiskitExecutor(backend="statevector", shots=100)

        executor.shots = 1024

        assert executor.estimator.default_precision == pytest.approx(1 / 1024**0.5)
        assert executor.sampler.default_shots == 1024

    def test_shots_setter_takes_effect_on_a_held_wrapped_primitive(self):
        """The scenario the setter exists for: a host holds the decorated
        primitive across many calls (e.g. sQUlearn's ExecutorEstimatorV2)
        and changes shots between calls without rebuilding anything."""
        executor = QiskitExecutor(
            backend="statevector", shots=100, primitive_wrapper=_tag_primitive
        )
        held_wrapper = executor.estimator  # a host would hold exactly this

        executor.shots = 1024

        assert executor.estimator is held_wrapper  # same wrapper instance
        assert held_wrapper.primitive.default_precision == pytest.approx(1 / 1024**0.5)

    def test_shots_setter_is_a_noop_when_no_primitives_exist_yet(self):
        """A deferred-session IBM Quantum executor has no raw primitives to
        mutate yet; the setter must not raise."""
        executor = object.__new__(QiskitExecutor)
        executor._ibm_quantum_backend = False
        executor._raw_estimator = None
        executor._raw_sampler = None

        executor.shots = 2048  # must not raise

        assert executor._shots == 2048

    def test_shots_setter_resets_statevector_estimator_to_exact_on_none(self):
        """Setting shots back to None after a concrete value must actually
        restore exactness on a StatevectorEstimator - not silently keep the
        last precision it was configured with. Matters most for an injected
        (caller-owned, possibly reused) estimator: without this, repeatedly
        constructing executors around the same shared StatevectorEstimator
        and toggling shots would leak precision across them."""
        executor = QiskitExecutor(backend="statevector", shots=1234)
        assert executor.estimator.default_precision == pytest.approx(1 / 1234**0.5)

        executor.shots = None

        assert executor.estimator.default_precision == 0.0


class TestBackendProperty:
    def test_backend_property_returns_resolved_backend(self):
        pytest.importorskip("qiskit_aer", exc_type=ImportError)
        executor = QiskitExecutor(backend="aer")
        assert executor.backend is executor._backend
        assert executor.backend is not None

    def test_backend_property_is_none_for_exact_statevector(self):
        executor = QiskitExecutor(backend="statevector")
        assert executor.backend is None


class TestInjectedPrimitiveShotsReadback:
    """When a caller injects an already-configured primitive without an
    explicit shots=, self.shots must reflect what's actually baked into the
    primitive - not silently stay None while the primitive itself samples
    with a concrete shot count. The injected primitive itself is never
    mutated for this - only read from."""

    def test_reads_shots_from_backend_estimator_v2_precision(self):
        pytest.importorskip("qiskit_aer", exc_type=ImportError)

        backend = Aer.get_backend("aer_simulator")
        estimator = BackendEstimatorV2(backend=backend)
        estimator.options.default_precision = 1 / 64**0.5

        executor = QiskitExecutor(backend=estimator)

        assert executor.shots == 64
        # Read-only: the injected primitive's own configuration is untouched.
        assert estimator.options.default_precision == pytest.approx(1 / 64**0.5)

    def test_reads_shots_from_statevector_estimator_precision(self):
        estimator = StatevectorEstimator()
        estimator._default_precision = 1 / 256**0.5

        executor = QiskitExecutor(backend=estimator)

        assert executor.shots == 256
        assert estimator.default_precision == pytest.approx(1 / 256**0.5)

    def test_reads_shots_from_statevector_sampler_default_shots(self):
        sampler = StatevectorSampler()
        sampler._default_shots = 777

        executor = QiskitExecutor(backend=sampler)

        assert executor.shots == 777
        assert sampler.default_shots == 777

    def test_exact_statevector_estimator_reads_back_as_none_not_1024(self):
        """default_precision == 0.0 on a StatevectorEstimator IS the shot
        information (genuinely exact) - unlike a sampler, which can never be
        exact, so a missing shot count there really does mean 'unconfigured,
        assume 1024'. Reporting a fake 1024 for an exact estimator would
        misrepresent it."""
        estimator = StatevectorEstimator()  # default_precision == 0.0 (exact)

        executor = QiskitExecutor(backend=estimator)

        assert executor.shots is None
        assert estimator.default_precision == 0.0  # still untouched

    def test_explicit_shots_argument_takes_precedence_over_readback(self):
        estimator = StatevectorEstimator()
        estimator._default_precision = 1 / 256**0.5

        executor = QiskitExecutor(backend=estimator, shots=333)

        assert executor.shots == 333
        # The injected primitive is untouched either way.
        assert estimator.default_precision == pytest.approx(1 / 256**0.5)

    def test_readback_not_applied_to_session_or_string_backends(self):
        """The readback only concerns branch 1 (primitive injection) - a
        fresh backend/string has nothing pre-existing to read from, and must
        keep its own (None) default."""
        executor = QiskitExecutor(backend="statevector")
        assert executor.shots is None


class TestStatevectorPrimitiveFamily:
    """ "statevector" and "aer_statevector" target the same exact state
    through two different (both unbiased) shot-based estimators - Qiskit's
    analytic reference-primitive noise model vs. real Aer sampling."""

    def test_statevector_exact_matches_analytic_expectation_value(self):
        qc = _build_circuit(1, [("h", [0])])
        operator = QuantumOperator(["Z"], [1.0])

        executor = QiskitExecutor(backend="statevector")
        result = executor.expectation_value(qc, operator)

        assert np.isclose(result, 0.0, atol=1e-10)  # <+|Z|+> = 0

    def test_statevector_with_shots_applies_analytic_precision(self):
        """Shots on "statevector" only ever configure default_precision - the
        analytic noise model - never switch to Aer; see the construction-level
        assertions in TestQiskitExecutor for the precision value itself."""
        qc = _build_circuit(1, [("h", [0])])
        operator = QuantumOperator(["Z"], [1.0])

        executor = QiskitExecutor(backend="statevector", shots=256, seed=0)
        result = executor.expectation_value(qc, operator)

        assert np.isclose(result, 0.0, atol=0.3)  # noisy but centered at 0
        assert executor._backend is None

    def test_aer_statevector_matches_exact_expectation_value_within_shot_noise(self):
        pytest.importorskip("qiskit_aer", exc_type=ImportError)
        qc = _build_circuit(1, [("h", [0])])
        operator = QuantumOperator(["Z"], [1.0])

        executor = QiskitExecutor(backend="aer_statevector", shots=8192, seed=0)
        result = executor.expectation_value(qc, operator)

        assert np.isclose(result, 0.0, atol=0.05)

    def test_aer_statevector_and_statevector_agree_in_the_exact_limit(self):
        """With no shots configured, both aliases target the exact same
        state - only their construction path (Aer vs. reference primitive)
        differs."""
        qc = _build_circuit(2, [("h", [0]), ("cx", [0, 1])])
        operator = QuantumOperator(["ZZ"], [1.0])

        exact = QiskitExecutor(backend="statevector").expectation_value(qc, operator)
        aer_exact = QiskitExecutor(backend="aer_statevector").expectation_value(qc, operator)

        assert np.isclose(exact, 1.0, atol=1e-10)
        assert np.isclose(aer_exact, 1.0, atol=1e-10)


class TestPrimitiveWrapperHook:
    """``primitive_wrapper`` lets a host application decorate every primitive
    this executor builds (retry, caching, seeding, ...) without ever holding
    a primitive itself - the seam host applications are meant to extend
    qc_executor through, instead of re-implementing execution around it."""

    def test_no_wrapper_leaves_primitives_unchanged(self):
        executor = QiskitExecutor()
        assert executor.estimator is executor.raw_estimator
        assert executor.sampler is executor.raw_sampler

    def test_wrapper_applied_on_initial_construction(self):
        executor = QiskitExecutor(primitive_wrapper=_tag_primitive)

        assert isinstance(executor.estimator, _TaggedEstimator)
        assert isinstance(executor.sampler, _TaggedSampler)
        assert executor.estimator.primitive is executor.raw_estimator
        assert executor.sampler.primitive is executor.raw_sampler

    def test_wrapper_is_used_for_actual_execution(self):
        """The decorated primitive, not the raw one, must be what
        expectation_value()/sample() actually call - otherwise a host's
        retry/caching wrapper would silently never run for the native path."""

        executor = QiskitExecutor(backend="statevector", primitive_wrapper=_tag_primitive)
        qc = QiskitQC(1)
        qc.h(0)
        obs = SparsePauliOp("Z")

        result = executor.expectation_value(qc, obs)

        assert executor.estimator.run_count == 1
        assert np.isclose(result, 0.0, atol=1e-10)  # <+|Z|+> = 0

    def test_wrapper_reapplied_after_session_refresh(self):
        """A session renewal rebuilds the raw primitive; the wrapper must be
        re-applied to the fresh one, not left wrapping the stale primitive."""
        executor = object.__new__(QiskitExecutor)
        executor._primitive_wrapper = _tag_primitive
        executor._runtime_primitives_version = "v2"
        executor._options = None
        executor._backend = None
        executor._session = None
        executor._ibm_quantum_backend = False

        executor._ensure_session_active = lambda: None
        first_raw, second_raw = StatevectorEstimator(), StatevectorEstimator()
        raws = iter([first_raw, second_raw])
        executor._create_runtime_estimator = lambda: next(raws)
        executor._create_runtime_sampler = StatevectorSampler

        executor._refresh_primitives()
        first_wrapped = executor.estimator
        assert first_wrapped.primitive is first_raw

        executor._refresh_primitives()
        second_wrapped = executor.estimator
        assert second_wrapped.primitive is second_raw
        assert second_wrapped is not first_wrapped

    def test_raw_estimator_and_sampler_are_never_wrapped(self):
        executor = QiskitExecutor(backend="statevector", primitive_wrapper=_tag_primitive)
        assert not isinstance(executor.raw_estimator, (_TaggedEstimator, _TaggedSampler))
        assert not isinstance(executor.raw_sampler, (_TaggedEstimator, _TaggedSampler))

    def test_none_primitive_is_not_passed_to_wrapper(self):
        """A branch that legitimately leaves a primitive unset (e.g. only a
        Sampler injected, no context to build a counterpart Estimator) must
        not hand None to the wrapper."""
        calls = []

        def wrapper(primitive, kind):
            calls.append((primitive, kind))
            return _tag_primitive(primitive, kind)

        executor = QiskitExecutor(backend=StatevectorSampler(), primitive_wrapper=wrapper)

        assert executor.raw_estimator is not None  # auto-created counterpart
        assert all(primitive is not None for primitive, _kind in calls)
