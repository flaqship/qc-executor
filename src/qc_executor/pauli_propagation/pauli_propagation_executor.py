"""Pauli Propagation Executor.

Implements quantum circuit execution using Heisenberg picture (Pauli propagation).
"""

from __future__ import annotations

import re
import warnings
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from typing import TYPE_CHECKING, Any, Dict, List, overload

import numpy as np
import sympy as sp

from ..base import ExecutorBase, QuantumCircuitBase, QuantumOperatorBase
from ..base.parallel import resolve_n_jobs, validate_n_jobs
from .pauli_propagation_circuit import PauliPropagationCircuit
from .pauli_propagation_operator import PauliPropagationOperator
from .symmetry import NoSymmetry
from .utils.gates import CliffordGate, LayerBarrier, PauliRotation
from .utils.parallel import expectation_task, expectation_task_star
from .utils.parameter_binding import bind_parameters
from .utils.pauli_algebra import term_to_string
from .utils.pauli_types import PauliSum
from .utils.propagation import batch_propagate
from .utils.state_overlap import overlap_with_zero
from .utils.truncation import TruncationStats, truncate_combined

_STATEVECTOR_WORKER = {}


def _initialize_statevector_worker(circuit):
    _STATEVECTOR_WORKER["circuit"] = circuit
    _STATEVECTOR_WORKER["executor"] = PauliPropagationExecutor()


def _statevector_worker_chunk(bindings):
    executor = _STATEVECTOR_WORKER["executor"]
    circuit = _STATEVECTOR_WORKER["circuit"]
    return [executor._simulate_statevector(circuit, row) for row in bindings]


if TYPE_CHECKING:
    from .symmetry import SymmetryStrategy


def _as_list(obj):
    if isinstance(obj, list):
        return obj
    return [obj]


def _normalize_parameters(parameters: Dict) -> Dict[str, float]:
    """Normalize parameters from list format to indexed format.

    Converts parameters from:
        {"x": [0.1], "p": [0.3], "p_obs": [0.5, 0.6]}
    To:
        {"x[0]": 0.1, "p[0]": 0.3, "p_obs[0]": 0.5, "p_obs[1]": 0.6}

    Also accepts already-normalized parameters with indexed keys.

    Args:
        parameters: Parameter dictionary, values can be floats or lists

    Returns:
        Normalized parameter dictionary with indexed string keys

    Raises:
        TypeError: If parameter value is neither float nor list
        ValueError: If parameter name is invalid
    """
    if not parameters:
        return {}

    normalized = {}

    for name, value in parameters.items():
        if isinstance(value, (list, tuple, np.ndarray)):
            # Convert list format: x=[0.1, 0.2] -> {"x[0]": 0.1, "x[1]": 0.2}
            for idx, v in enumerate(value):
                if not isinstance(v, (int, float, np.number)):
                    raise TypeError(
                        f"Parameter '{name}[{idx}]' has invalid type {type(v)}. "
                        f"Expected float or numeric value."
                    )
                normalized[f"{name}[{idx}]"] = float(v)
        elif isinstance(value, (int, float, np.number)):
            # Already a scalar, accept as-is
            normalized[name] = float(value)
        elif isinstance(value, str) and "[" in value:
            # Already indexed format like "x[0]", keep as-is
            normalized[name] = value
        else:
            raise TypeError(
                f"Parameter '{name}' has invalid value type {type(value)}. "
                f"Expected float or list of floats."
            )

    return normalized


def _evaluate_symbolic_expression(expression, parameters: Dict[str, float]) -> float:
    """Evaluate a symbolic expression with normalized parameter values."""
    subs_dict = {}
    for symbol in expression.free_symbols:
        param_name = symbol.name
        if param_name not in parameters:
            raise ValueError(f"Missing parameter value for '{param_name}'")
        subs_dict[symbol] = parameters[param_name]

    result = expression.subs(subs_dict)
    if not result.is_number:
        raise ValueError(f"Expression {expression} could not be fully evaluated")
    return float(result)


def _derivative_param_to_name(param):
    """Convert a Parameter/ParameterVector/string to parameter name string(s)."""
    if isinstance(param, str):
        return param
    if hasattr(param, "name"):
        return param.name
    return str(param)


def _create_projector_observable(bitstring: str, nqubits: int) -> PauliSum:
    """Create projector |b><b| as a PauliSum.

    The projector onto computational basis state |b> is:
    |b><b| = tensor_i [(I + (-1)^{b_i} Z_i)/2]

    This expands to a sum of 2^n Pauli terms.

    Args:
        bitstring: Binary string (e.g., "0101")
        nqubits: Number of qubits

    Returns:
        PauliSum representing |b><b|
    """
    if len(bitstring) != nqubits:
        raise ValueError(f"Bitstring length {len(bitstring)} doesn't match nqubits {nqubits}")

    # Start with scalar 1
    result = PauliSum(nqubits)
    result.add_term("I" * nqubits, 1.0)

    # Iteratively build up the tensor product
    for qubit_idx in range(nqubits):
        # qubit 0 is leftmost in the bitstring: bitstring[0] is qubit 0's bit
        bit = int(bitstring[qubit_idx])
        sign = -1 if bit == 1 else 1

        # Multiply result by (I + sign*Z)/2 on this qubit
        # This is equivalent to: result = result * (I + sign*Z_i) / 2
        new_result = PauliSum(nqubits)

        for term, coeff in result:
            # Add the I component (term unchanged)
            new_result.add_term(term, coeff / 2.0)

            # Add the Z component (apply Z to this qubit)
            term_str = term_to_string(term, nqubits)
            term_list = list(term_str)

            # Apply Z at qubit_idx; qubit 0 is leftmost so string_index == qubit_idx
            string_index = qubit_idx

            if term_list[string_index] == "I":
                term_list[string_index] = "Z"
                phase = 1
            elif term_list[string_index] == "X":
                term_list[string_index] = "Y"
                phase = 1j
            elif term_list[string_index] == "Y":
                term_list[string_index] = "X"
                phase = -1j
            elif term_list[string_index] == "Z":
                # Z * Z = I
                term_list[string_index] = "I"
                phase = 1
            else:
                raise ValueError(f"Unknown Pauli: {term_list[string_index]}")

            new_term_str = "".join(term_list)
            new_result.add_term(new_term_str, sign * coeff * phase / 2.0)

        result = new_result

    return result


class PauliPropagationExecutor(ExecutorBase):
    """Executor for quantum circuits using Pauli propagation (Heisenberg picture).

    This executor propagates observables backward through quantum circuits,
    enabling efficient computation of expectation values for sparse observables.

    Args:
        shots: Number of measurement shots (not used for exact simulation)
        seed: Random seed for reproducibility (not used for exact simulation)
        log_file: Path to log file (not implemented)
        caching: Whether to use caching (not implemented yet)
        cache_dir: Directory for caching (not implemented yet)
        max_cache_size: Maximum number of entries kept in each in-memory cache
            (None = unbounded)
        truncate_threshold: Coefficient threshold for automatic truncation (None = no truncation)
        max_weight: Maximum Pauli weight for truncation (None = no weight limit)
        symmetry_strategy: Strategy for Pauli symmetry merging (None = no merging)
        n_jobs: Number of worker processes for independent statevector and expectation-value
            evaluations (including parameter batches, multiple circuits and
            observables, and parameter-shift gradients). 1 (default) runs
            serially; -1 uses all CPU cores.
            Process startup on Windows (spawn) costs roughly 100 ms per
            worker plus import time, so parallelism pays off only for
            workloads with many or expensive independent evaluations.
    """

    _native_circuit_class = PauliPropagationCircuit
    _native_operator_class = PauliPropagationOperator

    def __init__(
        self,
        shots: int | None = None,
        seed: int | None = None,
        log_file: str | None = None,
        log_level: str = "WARNING",
        caching: bool | None = None,
        cache_dir: str = "cache",
        max_cache_size: int | None = 4096,
        truncate_threshold: float | None = None,
        max_weight: int | None = None,
        symmetry_strategy: SymmetryStrategy | None = None,
        n_jobs: int = 1,
        parallel_min_batch_size: int = 16,
    ):
        super().__init__(
            shots=shots,
            seed=seed,
            log_file=log_file,
            log_level=log_level,
            caching=caching,
            cache_dir=cache_dir,
            max_cache_size=max_cache_size,
        )
        self.truncate_threshold = truncate_threshold
        self.max_weight = max_weight
        self.symmetry_strategy = (
            symmetry_strategy if symmetry_strategy is not None else NoSymmetry()
        )
        self.n_jobs = validate_n_jobs(n_jobs)
        if (
            not isinstance(parallel_min_batch_size, int)
            or isinstance(parallel_min_batch_size, bool)
            or parallel_min_batch_size < 2
        ):
            raise ValueError("parallel_min_batch_size must be an integer of at least 2.")
        self._parallel_min_batch_size = parallel_min_batch_size

        # Statistics tracking
        self.last_truncation_stats: TruncationStats | None = None
        self._random = np.random.default_rng(seed)

    @property
    def shots(self) -> int | None:
        return self._shots

    @shots.setter
    def shots(self, value: int | None) -> None:
        self._shots = value

    @property
    def remote(self) -> bool:
        """Return False (Pauli propagation is local execution)."""
        return False

    def _expectation_value(
        self,
        circuit,
        observable,
        **parameters,
    ) -> float | np.ndarray:
        """Evaluate every Cartesian parameter combination for each circuit and observable."""
        is_single_circuit = not isinstance(circuit, list)
        is_single_observable = not isinstance(observable, list)

        circuits = _as_list(circuit)
        observables = _as_list(observable)

        for circ in circuits:
            if not isinstance(circ, PauliPropagationCircuit):
                raise TypeError(
                    "PauliPropagationExecutor expects PauliPropagationCircuit inputs only."
                )
        for obs in observables:
            if not isinstance(obs, PauliPropagationOperator):
                raise TypeError(
                    "PauliPropagationExecutor expects PauliPropagationOperator inputs only."
                )

        # Symbols are keyed by name ("theta[0]"), which is what gate binding
        # and ``assign_parameters`` expect, so the bindings use those keys.
        circuit_sweeps = [
            self._parameter_sweep(circ.parameter_symbols, parameters) for circ in circuits
        ]
        observable_sweeps = [
            self._parameter_sweep(obs.parameter_symbols, parameters) for obs in observables
        ]
        self._check_pair_shapes(circuit_sweeps, observable_sweeps)

        circuit_data = [
            (circ, sweep.bindings(), sweep.shape) for circ, sweep in zip(circuits, circuit_sweeps)
        ]
        observable_data = [
            (
                [
                    obs.assign_parameters(binding) if obs.is_parametrized else obs
                    for binding in sweep.bindings()
                ],
                sweep.shape,
            )
            for obs, sweep in zip(observables, observable_sweeps)
        ]

        bound_observables = [obs for group, _ in observable_data for obs in group]
        tasks = [
            (circ, bound_observables, binding)
            for circ, bindings, _ in circuit_data
            for binding in bindings
        ]
        ntasks = len(tasks) * len(bound_observables)
        if self._resolved_n_jobs() > 1 and ntasks > 1:
            task_args = [
                (
                    circ,
                    obs,
                    binding,
                    self.truncate_threshold,
                    self.max_weight,
                    self.symmetry_strategy,
                )
                for circ, group, binding in tasks
                for obs in group
            ]
            outcomes = self._parallel_expectation_tasks(task_args)
        else:
            outcomes = [
                outcome
                for circ, group, binding in tasks
                for outcome in self._batch_expectations_for_circuit(circ, group, binding)
            ]

        do_truncate = self.truncate_threshold is not None or self.max_weight is not None
        if do_truncate and outcomes:
            # Same semantics as computing pair-by-pair: keep the last stats
            self.last_truncation_stats = outcomes[-1][1]

        cursor = 0
        values = []
        for _, bindings, circuit_shape in circuit_data:
            circuit_values = [[] for _ in observables]
            for _ in bindings:
                for index, (group, _) in enumerate(observable_data):
                    circuit_values[index].extend(
                        value.real for value, _ in outcomes[cursor : cursor + len(group)]
                    )
                    cursor += len(group)
            values.append(
                [
                    np.asarray(result).reshape((*circuit_shape, *shape))
                    for result, (_, shape) in zip(circuit_values, observable_data)
                ]
            )

        results = self._squeeze_list_axes(values, not is_single_circuit, not is_single_observable)
        return float(results) if np.ndim(results) == 0 else results

    def _resolved_n_jobs(self) -> int:
        """Return the effective worker count (-1 means all CPU cores)."""
        return resolve_n_jobs(self.n_jobs)

    def _parallel_expectation_tasks(self, task_args):
        """Evaluate independent expectation tasks in input order."""
        max_workers = min(self._resolved_n_jobs(), len(task_args))
        chunksize = max(1, len(task_args) // (4 * max_workers))
        # Per-call pool: simpler lifecycle than a cached pool and safe with
        # Windows spawn (workers re-import the package per call)
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            return list(pool.map(expectation_task_star, task_args, chunksize=chunksize))

    def _batch_expectations_for_circuit(self, circuit, observables, normalized_params):
        """Evaluate all observables for one circuit, sharing per-circuit work.

        Binds parameters once and uses batch_propagate so layer splitting and
        parameter resolution are not repeated per observable.

        Returns:
            List of (complex expectation value, TruncationStats or None),
            one per observable, in input order
        """
        gates = circuit.gates
        bound_params = bind_parameters(gates, normalized_params)

        psums = []
        for observable in observables:
            effective_observable = observable
            if observable.is_parametrized:
                effective_observable = observable.assign_parameters(normalized_params)

            # pauli_sum returns a copy, so mutating its symmetry is side-effect free
            psum = effective_observable.pauli_sum

            # Use observable-level symmetry when explicitly configured.
            # Fall back to executor-level symmetry otherwise.
            if not psum.has_active_symmetry:
                psum.symmetry = self.symmetry_strategy
            psums.append(psum)

        propagated_list = batch_propagate(
            gates,
            psums,
            bound_params,
            max_weight=self.max_weight,
            truncate_threshold=self.truncate_threshold,
        )

        do_truncate = self.truncate_threshold is not None or self.max_weight is not None
        outcomes = []
        for propagated in propagated_list:
            stats = None
            if do_truncate:
                # Final truncation pass (cheap cleanup; keeps the stats)
                propagated, stats = truncate_combined(
                    propagated,
                    min_coeff=self.truncate_threshold if self.truncate_threshold else 1e-15,
                    max_weight=self.max_weight,
                    inplace=True,
                )
            outcomes.append((overlap_with_zero(propagated), stats))
        return outcomes

    def _compute_single_expectation(
        self,
        circuit: PauliPropagationCircuit,
        observable: PauliPropagationOperator,
        parameters: Dict,
    ) -> complex:
        """Compute expectation value for a single circuit and observable.

        Thin wrapper around utils.parallel.expectation_task (the shared
        serial/parallel code path).

        Args:
            circuit: Quantum circuit
            observable: Quantum observable
            parameters: Parameter binding dictionary (can be in list or indexed format)

        Returns:
            Complex expectation value
        """
        normalized_params = _normalize_parameters(parameters)
        value, stats = expectation_task(
            circuit,
            observable,
            normalized_params,
            self.truncate_threshold,
            self.max_weight,
            self.symmetry_strategy,
        )
        if stats is not None:
            self.last_truncation_stats = stats
        return value

    def _expectation_value_derivatives(
        self,
        circuit,
        observable,
        *derivative_params,
        **parameter_values,
    ) -> float | np.ndarray | dict:
        """Calculate derivatives of expectation value.

        Handles circuit parameters (via parameter-shift rule) and observable
        coefficient parameters (via analytical derivatives). When a parameter
        appears in both, contributions are computed separately and summed.

        Accepts both the library's QuantumCircuit/QuantumOperator wrappers
        and raw Qiskit types. Derivative parameters can be strings,
        Parameter objects, or ParameterVector objects.

        Args:
            circuit: Quantum circuit(s)
            observable: Quantum observable(s)
            *derivative_params: Parameter(s) to differentiate with respect to
            **parameter_values: Parameter values (can be in list or indexed format)

        Returns:
            If single param requested: numpy array or float of gradients
            If multiple params requested: dict mapping param names to gradient arrays
        """
        # pylint: disable=too-many-locals,too-many-branches,too-many-nested-blocks
        if isinstance(circuit, list):
            raise NotImplementedError(
                "Derivatives for multiple circuits are not supported. "
                "Please call expectation_value_derivatives with a single circuit."
            )
        if isinstance(observable, list):
            # Nothing here batches over observables -- the two-pass walk below
            # is per operator -- so the gradients are stacked instead.  This
            # used to leak a TypeError out of the operator converter.
            return _stack_derivatives(
                [
                    self._expectation_value_derivatives(
                        circuit, single, *derivative_params, **parameter_values
                    )
                    for single in observable
                ]
            )

        # Convert derivative params to string names (base parameter names without indices)
        param_names = []
        for p in derivative_params:
            if isinstance(p, (list, tuple)):
                param_names.extend([_derivative_param_to_name(x) for x in p])
            elif hasattr(p, "__iter__") and not isinstance(p, str):
                param_names.extend([_derivative_param_to_name(x) for x in p])
            else:
                param_names.append(_derivative_param_to_name(p))

        # Remove duplicates while preserving order
        seen = set()
        unique_param_names = []
        for name in param_names:
            if name not in seen:
                unique_param_names.append(name)
                seen.add(name)
        param_names = unique_param_names

        is_single_derivative = len(param_names) == 1

        normalized_parameter_values = _normalize_parameters(parameter_values)

        # Build a mapping from base parameter names to their values
        param_mapping = {}
        for key, value in parameter_values.items():
            if isinstance(value, (list, tuple, np.ndarray)):
                param_mapping[key] = value
            else:
                param_mapping[key] = [value]

        # Get observable and circuit parameters
        if isinstance(observable, PauliPropagationOperator):
            native_observable = observable
        else:
            native_observable = self._transpile_operator(observable)
        # Parameters are compared and looked up by name here, so take the name
        # keys rather than the Parameter objects.
        observable_params = set(native_observable.parameter_symbols)

        if isinstance(circuit, PauliPropagationCircuit):
            native_circuit = circuit
        else:
            native_circuit = PauliPropagationCircuit.from_quantum_circuit(circuit)
        circuit_params = set(native_circuit.parameter_symbols)
        uses_indexed_names = observable_params | circuit_params
        bound_circuit = native_circuit.assign_parameters(normalized_parameter_values)

        # Hoisted copies of the parameter mappings (the properties return copies)
        observable_symbols = native_observable.parameter_symbols
        observable_parametric_coeffs = native_observable.parametric_coeffs
        circuit_symbols = native_circuit.parameter_symbols

        # Two-pass gradient computation: the first pass walks parameters and
        # gates collecting every needed expectation evaluation; the second
        # evaluates them in two batched expectation_value calls (which also
        # benefit from batch propagation and, if enabled, n_jobs parallelism)
        # and accumulates the contributions.
        gradient_lists: Dict[str, List[float]] = {}
        # (param_name, value_index, dcoeff/dparam, single-term observable)
        obs_jobs = []
        # (param_name, value_index, dangle/dparam); the plus/minus shifted
        # circuits are appended pairwise to shifted_circuits
        circ_jobs = []
        shifted_circuits = []

        for param_name in param_names:
            # Normalize the param name (handle indexed format)
            if "[" in param_name:
                base_name = param_name.split("[")[0].strip()
                # Extract the index from indexed format like "p_obs[0]"
                index_str = param_name.split("[")[1].rstrip("]")
                specific_index = int(index_str) if index_str.isdigit() else None
            else:
                base_name = param_name
                specific_index = None

            # Find the parameter value - could be under base_name or param_name
            if param_name in param_mapping:
                all_values = param_mapping[param_name]
                if specific_index is not None and isinstance(all_values, (list, tuple)):
                    # Indexed parameter - use only the specific index
                    param_values_list = [all_values[specific_index]]
                else:
                    param_values_list = all_values
            elif base_name in param_mapping:
                all_values = param_mapping[base_name]
                if specific_index is not None and isinstance(all_values, (list, tuple)):
                    # Indexed parameter - use only the specific index
                    param_values_list = [all_values[specific_index]]
                else:
                    param_values_list = all_values
            else:
                raise ValueError(f"Parameter '{param_name}' not found in provided values")

            gradient_lists[param_name] = [0.0] * len(param_values_list)

            # Classify parameter location
            # For base_name, check if any parameter starts with it (handles indexed params)
            in_observable = param_name in observable_params
            if not in_observable and "[" not in param_name:
                # Base name - check if any observable param starts with this base name
                in_observable = any(
                    obs_param.startswith(base_name + "[") for obs_param in observable_params
                )

            in_circuit = param_name in circuit_params
            if not in_circuit and "[" not in param_name:
                # Base name - check if any circuit param starts with this base name
                in_circuit = any(
                    circ_param.startswith(base_name + "[") for circ_param in circuit_params
                )

            for idx, _param_value in enumerate(param_values_list):
                # For indexed parameters, use the full indexed name
                # For base parameters with multiple values, construct the indexed name
                effective_param_name = param_name
                if "[" not in param_name and "[" in base_name:
                    # param_name was already indexed
                    pass
                elif "[" not in param_name and (
                    len(param_values_list) > 1
                    or any(name.startswith(base_name + "[") for name in uses_indexed_names)
                ):
                    # Base name with multiple values - use indexed notation
                    effective_param_name = f"{base_name}[{idx}]"

                # === OBSERVABLE CONTRIBUTION ===
                if in_observable:
                    # Compute analytical derivative for observable coefficients
                    # Use the actual symbol from the observable's parameter dict
                    param_symbol = None
                    if effective_param_name in observable_symbols:
                        param_symbol = observable_symbols[effective_param_name]
                    elif param_name in observable_symbols:
                        param_symbol = observable_symbols[param_name]
                    elif base_name in observable_symbols:
                        param_symbol = observable_symbols[base_name]
                    else:
                        # Try to find a matching symbol by name
                        for sym_name, sym in observable_symbols.items():
                            if sym_name in (effective_param_name, param_name):
                                param_symbol = sym
                                break

                    if param_symbol is not None and observable_parametric_coeffs:
                        # Observable has parametric coefficients - iterate through them
                        for term, coeff_expr in observable_parametric_coeffs.items():
                            # Check if parameter appears in this coefficient
                            if param_symbol in coeff_expr.free_symbols:
                                # Compute derivative: dcoeff/dparam
                                coeff_derivative = sp.diff(coeff_expr, param_symbol)
                                coeff_deriv_value = _evaluate_symbolic_expression(
                                    coeff_derivative, normalized_parameter_values
                                )

                                # Create single-term observable for this Pauli
                                pauli_str = term_to_string(term, native_observable.num_qubits)
                                single_term_obs = PauliPropagationOperator(
                                    paulis=[pauli_str],
                                    coeffs=[1.0],
                                    num_qubits=native_observable.num_qubits,
                                )

                                # Defer <Pauli> to the batched evaluation;
                                # contribution is (dcoeff/dparam) * <Pauli>
                                obs_jobs.append(
                                    (param_name, idx, coeff_deriv_value, single_term_obs)
                                )

                # === CIRCUIT CONTRIBUTION ===
                if in_circuit:
                    effective_symbol = circuit_symbols.get(effective_param_name)
                    if effective_symbol is None and effective_param_name == base_name:
                        effective_symbol = circuit_symbols.get(base_name)

                    if effective_symbol is not None:
                        for gate_index, (source_gate, bound_gate) in enumerate(
                            zip(native_circuit.gates, bound_circuit.gates)
                        ):
                            if not isinstance(source_gate, PauliRotation):
                                continue
                            if source_gate.param_expr is None:
                                continue
                            if effective_symbol not in source_gate.param_expr.free_symbols:
                                continue

                            angle_derivative = sp.diff(source_gate.param_expr, effective_symbol)
                            angle_derivative_value = _evaluate_symbolic_expression(
                                angle_derivative, normalized_parameter_values
                            )
                            if np.isclose(angle_derivative_value, 0.0):
                                continue

                            current_angle = self._resolve_angle(
                                bound_gate, normalized_parameter_values
                            )

                            shifted_plus_circuit = bound_circuit.replace_gate(
                                gate_index,
                                PauliRotation(
                                    list(bound_gate.symbols),
                                    (
                                        bound_gate.qubits
                                        if len(bound_gate.qubits) > 1
                                        else bound_gate.qubits[0]
                                    ),
                                    bound_circuit.num_qubits,
                                    param_expr=None,
                                    param_value=current_angle + np.pi / 2,
                                ),
                            )
                            shifted_minus_circuit = bound_circuit.replace_gate(
                                gate_index,
                                PauliRotation(
                                    list(bound_gate.symbols),
                                    (
                                        bound_gate.qubits
                                        if len(bound_gate.qubits) > 1
                                        else bound_gate.qubits[0]
                                    ),
                                    bound_circuit.num_qubits,
                                    param_expr=None,
                                    param_value=current_angle - np.pi / 2,
                                ),
                            )

                            # Defer the shifted evaluations to the batched call
                            shifted_circuits.append(shifted_plus_circuit)
                            shifted_circuits.append(shifted_minus_circuit)
                            circ_jobs.append((param_name, idx, angle_derivative_value))

        # Second pass: evaluate all collected jobs in two batched calls
        if obs_jobs:
            obs_values = self.expectation_value(
                native_circuit, [job[3] for job in obs_jobs], **parameter_values
            )
            obs_values = np.atleast_1d(np.asarray(obs_values, dtype=float))
            for (param_name, idx, coeff_deriv_value, _), term_exp in zip(obs_jobs, obs_values):
                # Contribution: (dcoeff/dparam) * <Pauli>
                gradient_lists[param_name][idx] += coeff_deriv_value * float(term_exp)

        if circ_jobs:
            circ_values = self.expectation_value(
                shifted_circuits, native_observable, **parameter_values
            )
            circ_values = np.atleast_1d(np.asarray(circ_values, dtype=float))
            for job_index, (param_name, idx, angle_derivative_value) in enumerate(circ_jobs):
                exp_plus = float(circ_values[2 * job_index])
                exp_minus = float(circ_values[2 * job_index + 1])
                gate_gradient = (exp_plus - exp_minus) / 2.0
                gradient_lists[param_name][idx] += angle_derivative_value * gate_gradient

        # Store gradient(s) for each parameter (same shapes as before)
        result_dict = {}
        for param_name, gradients_for_param in gradient_lists.items():
            if len(gradients_for_param) == 1:
                result_dict[param_name] = np.array([gradients_for_param[0]])
            else:
                result_dict[param_name] = np.array(gradients_for_param)

        # Return format based on number of parameters requested
        if is_single_derivative:
            # Return just the value for single parameter
            single_key = list(result_dict.keys())[0]
            single_value = result_dict[single_key]
            # For indexed format or array format
            if isinstance(single_value, np.ndarray):
                if single_value.shape == (1,):
                    return float(single_value[0])
                return single_value
            return float(single_value)

        # For multiple parameters, group by base name if they're indexed
        final_dict = {}
        for key, value in result_dict.items():
            if "[" in key:
                # Extract base name from indexed name
                match = re.match(r"(\w+)", key)
                if match:
                    base_name = match.group(1)
                    if base_name not in final_dict:
                        final_dict[base_name] = {}
                    # Extract index
                    idx_match = re.search(r"\[(\d+)\]", key)
                    idx = int(idx_match.group(1)) if idx_match else 0
                    final_dict[base_name][idx] = value
            else:
                # Base name format
                final_dict[key] = value

        # Convert indexed dicts to arrays
        for key, grouped_value in final_dict.items():
            if isinstance(grouped_value, dict):
                indices = sorted(grouped_value.keys())
                final_dict[key] = np.array([grouped_value[i] for i in indices])

        # Return dictionary for multiple parameters
        return final_dict

    @staticmethod
    def _apply_single_qubit_gate(
        state: np.ndarray, matrix: np.ndarray, qubit: int, nqubits: int
    ) -> np.ndarray:
        tensor = state.reshape([2] * nqubits)
        perm = [qubit] + [idx for idx in range(nqubits) if idx != qubit]
        inv_perm = np.argsort(perm)
        transformed = np.transpose(tensor, perm).reshape(2, -1)
        transformed = matrix @ transformed
        transformed = transformed.reshape([2] + [2] * (nqubits - 1))
        transformed = np.transpose(transformed, inv_perm)
        return transformed.reshape(-1)

    @staticmethod
    def _apply_two_qubit_gate(
        state: np.ndarray, matrix: np.ndarray, qubit_a: int, qubit_b: int, nqubits: int
    ) -> np.ndarray:
        if qubit_a == qubit_b:
            raise ValueError("Two-qubit gate requires distinct qubits.")
        tensor = state.reshape([2] * nqubits)
        perm = [qubit_a, qubit_b] + [
            idx for idx in range(nqubits) if idx not in (qubit_a, qubit_b)
        ]
        inv_perm = np.argsort(perm)
        transformed = np.transpose(tensor, perm).reshape(4, -1)
        transformed = matrix @ transformed
        transformed = transformed.reshape([2, 2] + [2] * (nqubits - 2))
        transformed = np.transpose(transformed, inv_perm)
        return transformed.reshape(-1)

    @staticmethod
    def _resolve_angle(gate, parameters: Dict[str, float]) -> float:
        """Resolve the angle value for a rotation gate.

        Args:
            gate: PauliRotation gate
            parameters: Dict mapping parameter names to values

        Returns:
            The resolved angle as a float
        """
        if gate.param_expr is not None:
            return _evaluate_symbolic_expression(gate.param_expr, parameters)

        if gate.param_value is None:
            raise ValueError("Parametric gate has neither param_expr nor param_value.")
        return float(gate.param_value)

    def _simulate_statevector(
        self, circuit: PauliPropagationCircuit, parameters: Dict[str, float]
    ) -> np.ndarray:
        # Normalize parameters from list format to indexed format
        normalized_params = _normalize_parameters(parameters)

        nqubits = circuit.num_qubits
        state = np.zeros(2**nqubits, dtype=complex)
        state[0] = 1.0

        x = np.array([[0, 1], [1, 0]], dtype=complex)
        y = np.array([[0, -1j], [1j, 0]], dtype=complex)
        z = np.array([[1, 0], [0, -1]], dtype=complex)
        h = (1 / np.sqrt(2)) * np.array([[1, 1], [1, -1]], dtype=complex)
        s = np.array([[1, 0], [0, 1j]], dtype=complex)
        t = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)

        cnot = np.array(
            [
                [1, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 0, 1],
                [0, 0, 1, 0],
            ],
            dtype=complex,
        )
        cz = np.diag([1, 1, 1, -1]).astype(complex)
        swap = np.array(
            [
                [1, 0, 0, 0],
                [0, 0, 1, 0],
                [0, 1, 0, 0],
                [0, 0, 0, 1],
            ],
            dtype=complex,
        )

        single_qubit_map = {"X": x, "Y": y, "Z": z, "H": h, "S": s, "T": t}

        for gate in circuit.gates:
            if isinstance(gate, LayerBarrier):
                continue

            if isinstance(gate, CliffordGate):
                if gate.gate_type in single_qubit_map:
                    state = self._apply_single_qubit_gate(
                        state, single_qubit_map[gate.gate_type], gate.qubits[0], nqubits
                    )
                elif gate.gate_type in ["CNOT", "CX"]:
                    state = self._apply_two_qubit_gate(
                        state, cnot, gate.qubits[0], gate.qubits[1], nqubits
                    )
                elif gate.gate_type == "CZ":
                    state = self._apply_two_qubit_gate(
                        state, cz, gate.qubits[0], gate.qubits[1], nqubits
                    )
                elif gate.gate_type == "SWAP":
                    state = self._apply_two_qubit_gate(
                        state, swap, gate.qubits[0], gate.qubits[1], nqubits
                    )
                else:
                    raise ValueError(f"Unsupported Clifford gate type: {gate.gate_type}")
                continue

            if isinstance(gate, PauliRotation):
                theta = self._resolve_angle(gate, normalized_params)
                if len(gate.symbols) == 1:
                    pauli = single_qubit_map[gate.symbols[0]]
                    rotation = np.cos(theta / 2) * np.eye(2) - 1j * np.sin(theta / 2) * pauli
                    state = self._apply_single_qubit_gate(state, rotation, gate.qubits[0], nqubits)
                elif len(gate.symbols) == 2:
                    pauli_a = single_qubit_map[gate.symbols[0]]
                    pauli_b = single_qubit_map[gate.symbols[1]]
                    generator = np.kron(pauli_a, pauli_b)
                    rotation = np.cos(theta / 2) * np.eye(4) - 1j * np.sin(theta / 2) * generator
                    state = self._apply_two_qubit_gate(
                        state, rotation, gate.qubits[0], gate.qubits[1], nqubits
                    )
                else:
                    raise ValueError("Only 1- and 2-qubit Pauli rotations are supported.")
                continue

            raise TypeError(f"Unsupported gate object in circuit: {type(gate)!r}")

        return state

    def _sample(self, circuit, **parameters) -> dict | List[dict]:
        """Sample measurement outcomes from quantum circuit execution.

        Accepts both the library's QuantumCircuit wrapper and raw Qiskit types.

        Args:
            circuit: Quantum circuit(s) to sample from
            **parameters: Parameter values

        Returns:
            Dictionary mapping bitstrings to counts (or list for batch execution)
        """
        is_single = not isinstance(circuit, list)
        circuits = _as_list(circuit)

        results = []

        for circ in circuits:
            if not isinstance(circ, PauliPropagationCircuit):
                raise TypeError(
                    "PauliPropagationExecutor expects PauliPropagationCircuit inputs only."
                )

            sv = self._simulate_statevector(circ, parameters)

            # Compute probabilities
            probs = np.abs(sv) ** 2
            probs = probs / np.sum(probs)  # Normalize to handle numerical errors

            # Determine number of shots
            shots = self._shots if self._shots is not None else 1024

            # Sample from probability distribution
            nqubits = circ.num_qubits
            indices = self._random.choice(len(sv), size=shots, p=probs)

            # Convert indices to bitstrings and count
            counts = {}
            for idx in indices:
                bitstring = format(idx, f"0{nqubits}b")
                counts[bitstring] = counts.get(bitstring, 0) + 1

            results.append(counts)

        return results[0] if is_single else results

    def _statevector(self, circuit, **parameters) -> np.ndarray | List[np.ndarray]:
        """Compute statevector from circuit execution.

        Accepts both the library's QuantumCircuit wrapper and raw Qiskit types.

        This uses the backend's NumPy statevector simulator rather than
        reconstructing amplitudes from Pauli propagation.

        WARNING: Exponentially expensive for large qubit counts.

        Args:
            circuit: Quantum circuit(s)
            **parameters: Parameter values

        Returns:
            Statevector as complex numpy array (or list of arrays for batch)
        """
        is_single = not isinstance(circuit, list)
        circuits = _as_list(circuit)

        statevectors = []

        for circ in circuits:
            if not isinstance(circ, PauliPropagationCircuit):
                raise TypeError(
                    "PauliPropagationExecutor expects PauliPropagationCircuit inputs only."
                )

            nqubits = circ.num_qubits

            # Warn for large systems
            if nqubits > 15:
                warnings.warn(
                    f"Computing statevector for {nqubits} qubits requires a "
                    f"{2**nqubits}-dimensional vector. This may be slow and memory-intensive.",
                    RuntimeWarning,
                )

            bindings = self._parameter_sweep(circ.parameter_symbols, parameters).bindings()
            n_jobs = self._resolved_n_jobs()
            if n_jobs > 1 and len(bindings) >= self._parallel_min_batch_size:
                worker_count = min(n_jobs, len(bindings))
                chunk_size = max(1, (len(bindings) + worker_count * 4 - 1) // (worker_count * 4))
                chunks = [
                    bindings[start : start + chunk_size]
                    for start in range(0, len(bindings), chunk_size)
                ]
                with ProcessPoolExecutor(
                    max_workers=worker_count,
                    mp_context=get_context("spawn"),
                    initializer=_initialize_statevector_worker,
                    initargs=(circ,),
                ) as pool:
                    values = [
                        state
                        for chunk in pool.map(_statevector_worker_chunk, chunks)
                        for state in chunk
                    ]
            else:
                values = [self._simulate_statevector(circ, binding) for binding in bindings]
            statevectors.append(values[0] if len(values) == 1 else np.asarray(values))

        return statevectors[0] if is_single else statevectors

    def _transpile_circuit(self, circuit: QuantumCircuitBase) -> PauliPropagationCircuit:
        """Transpile a circuit to PauliPropagationCircuit format.

        Accepts both native PauliPropagationCircuit and generic QuantumCircuit types.
        If a generic QuantumCircuit is provided, it is converted from its internal
        Qiskit representation.

        Args:
            circuit (QuantumCircuitBase): Circuit to transpile (native or generic)

        Returns:
            PauliPropagationCircuit: Transpiled circuit in native format

        Raises:
            TypeError: If circuit type is not supported
        """
        return PauliPropagationCircuit.from_quantum_circuit(circuit)

    def _transpile_operator(
        self,
        operator: QuantumOperatorBase,
        symmetry_strategy: SymmetryStrategy | None = None,
        **_options: Any,
    ) -> PauliPropagationOperator:
        """Transpile an operator into the native Pauli-propagation format.

        Accepts native and generic operators alike.  ``symmetry_strategy``
        reaches this method through the base class's ``**options`` forwarding,
        so ``transpile_operator(op, symmetry_strategy=...)`` works without this
        backend having to widen the public signature.

        Args:
            operator (QuantumOperatorBase): Operator to transpile.
            symmetry_strategy (SymmetryStrategy | None): Strategy to assign.
                Takes precedence over the executor-level default when given.
            ``**_options``: Ignored; accepted so unrelated options do not fail.

        Returns:
            PauliPropagationOperator: The transpiled operator.
        """
        effective_symmetry = (
            symmetry_strategy if symmetry_strategy is not None else self.symmetry_strategy
        )
        result = PauliPropagationOperator.from_quantum_operator(operator, effective_symmetry)
        if not result.has_active_symmetry:
            result.symmetry = effective_symmetry
        return result

    def get_truncation_stats(self) -> TruncationStats | None:
        """Get statistics from last truncation operation.

        Returns:
            TruncationStats from most recent execution, or None if no truncation
        """
        return self.last_truncation_stats

    @classmethod
    def get_accepted_backend_types(cls) -> List[type]:
        """Return all object types accepted as backend in factory auto-detection.

        PauliPropagationExecutor does not accept backend objects during initialization.
        """
        return []

    @classmethod
    def get_accepted_backend_aliases(cls) -> List[str]:
        """Return string aliases accepted by this executor in ``Executor.create``."""
        return []


def _stack_derivatives(results: list):
    """Stack one derivative result per observable into a single result.

    Args:
        results: One result per observable, all of the same shape.

    Returns:
        An array with observables along the leading axis, or -- when several
        derivatives were requested -- a dict of such arrays.
    """
    if results and isinstance(results[0], dict):
        return {key: np.stack([r[key] for r in results]) for key in results[0]}
    return np.stack([np.asarray(r) for r in results])
