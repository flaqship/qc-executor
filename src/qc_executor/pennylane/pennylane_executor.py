"""Executor module providing a PennyLane-backed quantum circuit executor."""

from __future__ import annotations

import copy
import re
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context
from typing import List, cast, overload

import numpy as np
import pennylane as qml
import pennylane.numpy as pnp
from packaging.version import Version
from pennylane.devices import Device

from qc_executor.parameters import Parameter, Parameters

from ..base import ExecutorBase, QuantumCircuitBase, QuantumOperatorBase
from ..base.parallel import resolve_n_jobs, validate_n_jobs
from ..base.parameters_base import ParameterSweep
from ..quantum_circuit import QuantumCircuit
from ..utils.data_preprocessing import adjust_features, resolve_parameter_batch_size, to_tuple
from .pennylane_circuit import PennyLaneCircuit
from .pennylane_operator import PennyLaneObservableBatch, PennyLaneOperator

# PennyLane 0.44 deprecated the ``argnum`` keyword of ``qml.jacobian`` in
# favor of ``argnums``; 0.45 removed it.
_JACOBIAN_ARG_KEYWORD = "argnums" if Version(qml.__version__) >= Version("0.44.0") else "argnum"

_STATEVECTOR_WORKER = {}


def _initialize_statevector_worker(device, circuit, num_qubits):
    _STATEVECTOR_WORKER.update(device=device, circuit=circuit, num_qubits=num_qubits)


def _pennylane_statevector_rows(device, circuit, num_qubits, rows):
    @qml.qnode(device)
    def circuit_func(*args):
        circuit.build_pennylane_circuit()(*args)
        for wire in range(num_qubits):
            qml.Identity(wire)
        return qml.state()

    return [np.asarray(circuit_func(*row)) for row in rows]


def _pennylane_statevector_chunk(rows):
    return _pennylane_statevector_rows(
        _STATEVECTOR_WORKER["device"],
        _STATEVECTOR_WORKER["circuit"],
        _STATEVECTOR_WORKER["num_qubits"],
        rows,
    )


def _remove_brackets(s: str) -> str:
    """Remove bracket-enclosed content from a parameter name string."""
    return re.sub(r"\[.*?]", "", s)


class PennyLaneExecutor(ExecutorBase):
    """Quantum circuit executor backed by PennyLane.

    The *backend* parameter accepts either a **string** (device name) or a
    ready-made :class:`~pennylane.devices.Device` instance.

    Args:
        backend (str or qml.devices.Device): PennyLane device name **or**
            an already-instantiated device.  Defaults to ``"default.qubit"``.
        *args: Positional arguments forwarded to :func:`pennylane.device`
            (only when *backend* is a ``str``).  The most common positional
            argument is *wires*.
        shots (int, optional): Number of shots for sampling. Defaults to None.
        seed (int, optional): Random seed for reproducibility. Defaults to None.
        log_file (str, optional): Path to the log file. Defaults to None.
        log_level (str): Logging level (``"DEBUG"`` / ``"INFO"`` /
            ``"WARNING"`` / ``"ERROR"``). Defaults to ``"WARNING"``.
        caching (bool, optional): Whether to use caching. Defaults to None.
        cache_dir (str): Directory for caching. Defaults to ``"cache"``.
        max_cache_size (int | None, optional): Maximum number of entries kept
            in each in-memory cache; ``None`` makes them unbounded.
        n_jobs (int): Worker processes for statevector batches; ``1`` runs
            sequentially and ``-1`` uses all detected CPUs. Devices and circuits
            must be serializable when multiprocessing is enabled.
        parallel_min_batch_size (int): Minimum statevector batch size for workers.
        **kwargs: Keyword arguments forwarded to :func:`pennylane.device`
            (only when *backend* is a ``str``).  Typical keys are ``config``
            and ``custom_decomps``.

    .. note::

        If *shots* is set **and** a PennyLane ``config`` object containing a
        ``shots`` value is passed via ``**kwargs``, the ``config`` value takes
        precedence and a :class:`UserWarning` is emitted.

        Devices are created once during initialization and are never recreated
        dynamically. The configured device must therefore provide enough wires
        for every executed circuit.
    """

    _native_circuit_class = PennyLaneCircuit
    _native_operator_class = PennyLaneOperator

    @overload
    def __init__(  # pylint: disable=keyword-arg-before-vararg
        self,
        backend: str = ...,
        *args,
        shots: int | None = ...,
        seed: int | None = ...,
        log_file: str | None = ...,
        log_level: str = ...,
        caching: bool | None = ...,
        cache_dir: str = ...,
        max_cache_size: int | None = ...,
        n_jobs: int = ...,
        parallel_min_batch_size: int = ...,
        **kwargs,
    ) -> None: ...

    @overload
    def __init__(
        self,
        backend: Device,
        *,
        shots: int | None = ...,
        seed: int | None = ...,
        log_file: str | None = ...,
        log_level: str = ...,
        caching: bool | None = ...,
        cache_dir: str = ...,
        max_cache_size: int | None = ...,
        n_jobs: int = ...,
        parallel_min_batch_size: int = ...,
    ) -> None: ...

    def __init__(  # pylint: disable=keyword-arg-before-vararg
        self,
        backend: str | Device = "default.qubit",
        *args,
        shots: int | None = None,
        seed: int | None = None,
        log_file: str | None = None,
        log_level: str = "WARNING",
        caching: bool | None = None,
        cache_dir: str = "cache",
        max_cache_size: int | None = 4096,
        n_jobs: int = 1,
        parallel_min_batch_size: int = 16,
        **kwargs,
    ):

        self.n_jobs = validate_n_jobs(n_jobs)
        if (
            not isinstance(parallel_min_batch_size, int)
            or isinstance(parallel_min_batch_size, bool)
            or parallel_min_batch_size < 2
        ):
            raise ValueError("parallel_min_batch_size must be an integer of at least 2.")
        self._parallel_min_batch_size = parallel_min_batch_size
        if "device" in kwargs:
            raise TypeError(
                "'device' is not a supported argument. Use 'backend' for backend specification."
            )

        super().__init__(
            shots=shots,
            seed=seed,
            log_file=log_file,
            log_level=log_level,
            caching=caching,
            cache_dir=cache_dir,
            max_cache_size=max_cache_size,
        )

        self._circuit_cache = self._make_cache()
        self._operator_cache = self._make_cache()

        if isinstance(backend, str):
            self._device_name = backend
            self._device_args = args
            self._device_kwargs = kwargs
            self._custom_device = False

            # --- config / shots conflict detection -------------------------
            config = kwargs.get("config")
            if config is not None and shots is not None:
                config_shots = None
                if isinstance(config, dict):
                    config_shots = config.get("shots")
                elif hasattr(config, "shots"):
                    config_shots = getattr(config, "shots")

                if config_shots is not None:
                    warnings.warn(
                        f"The 'shots' parameter ({shots}) is overridden by the "
                        f"shots value ({config_shots}) from the provided config.",
                        UserWarning,
                        stacklevel=2,
                    )
                    self._shots = config_shots

            self._device = self._create_device()
        else:
            if args or kwargs:
                raise TypeError(
                    "Extra positional or keyword arguments are not accepted "
                    "when 'backend' is a Device instance. Configure the device "
                    "before passing it to PennyLaneExecutor."
                )
            if shots is not None or seed is not None:
                raise ValueError(
                    "When 'backend' is a Device instance, 'shots' and 'seed' must be "
                    "configured on the device itself before passing it to PennyLaneExecutor."
                )
            self._device_name = getattr(backend, "name", type(backend).__name__)
            self._device_args = ()
            self._device_kwargs = {}
            self._custom_device = True
            self._device: Device = backend
            # Read the device's own shots back instead of leaving self._shots at None
            self._shots = self._read_shots_from_device(backend)

        self._logger.debug(
            "PennyLaneExecutor initialised (shots=%s, seed=%s, device=%s)",
            self._shots,
            self._seed,
            self._device_name,
        )

    @property
    def shots(self) -> int | None:
        """Return the number of shots."""
        return self._shots

    @shots.setter
    def shots(self, value: int | None) -> None:
        """Set the number of shots for future executions.

        The device itself is built once during initialization and never
        rebuilt, so this does not touch it. Instead,
        every QNode built by ``_expectation_value``, ``_expectation_value_
        derivatives`` and ``_sample`` is wrapped in :func:`pennylane.set_shots`
        with the current value of ``self._shots`` at call time - so a change
        here takes effect on the next execution without rebuilding the device
        or any already-returned result.
        """
        self._shots = value

    @staticmethod
    def _read_shots_from_device(device: Device) -> int | None:
        """Read the shots configured on an already-built device.

        Args:
            device: The PennyLane device to inspect.

        Returns:
            int | None: The device's shot count, or ``None`` for analytic mode
                or if the device exposes no usable shots information.
        """
        device_shots = getattr(device, "shots", None)
        if isinstance(device_shots, qml.measurements.Shots):
            return device_shots.total_shots
        if isinstance(device_shots, int):
            return device_shots
        return None

    @property
    def remote(self) -> bool:
        """Return True if the execution access a remote backend."""
        return False

    @property
    def device_name(self) -> str:
        """Return the name of the PennyLane device."""
        return self._device_name

    def _create_device(self) -> Device:
        """Create a PennyLane device from the stored initialization config.

        Returns:
            qml.devices.Device: A PennyLane device configured from init args.
        """
        kwargs = dict(self._device_kwargs)

        if self._shots is not None and "shots" not in kwargs:
            kwargs["shots"] = self._shots
        if self._seed is not None and "seed" not in kwargs:
            kwargs["seed"] = self._seed

        if self._device_args and "wires" in kwargs:
            raise ValueError(
                "Invalid PennyLane device configuration: 'wires' was provided both "
                "positionally via device_args and as a keyword argument."
            )

        return qml.device(self._device_name, *self._device_args, **kwargs)

    def _validate_device_wires(self, required_wires: int) -> None:
        """Validate that the configured device provides enough wires."""
        wires = getattr(self._device, "wires", None)
        # Some PennyLane devices expose dynamic wires as None.
        if wires is None:
            return

        available_wires = len(wires)
        if required_wires > available_wires:
            raise ValueError(
                f"The configured device has only {available_wires} wires, "
                f"but the circuit requires {required_wires} qubits."
            )

    def _preprocess_circuits(self, circuit: QuantumCircuitBase | List[QuantumCircuitBase]):

        multiple_circuits = isinstance(circuit, list)
        circuits: List[QuantumCircuitBase] = circuit if isinstance(circuit, list) else [circuit]

        pennylane_circuits = []

        # Check the cache for already converted circuits. Circuits hash by
        # content, so an in-place mutated circuit never hits a stale entry.
        for circ in circuits:
            if isinstance(circ, self._native_circuit_class):
                pennylane_circuits.append(circ)
                continue
            if circ in self._circuit_cache:
                self._logger.debug("Circuit cache hit for %s", circ)
                pennylane_circuits.append(self._circuit_cache[circ])
            else:
                self._logger.debug("Circuit cache miss – converting circuit %s", circ)
                pennylane_circuit = PennyLaneCircuit.from_quantum_circuit(
                    cast(QuantumCircuit, circ)
                )
                self._circuit_cache[circ] = pennylane_circuit
                pennylane_circuits.append(pennylane_circuit)

        return pennylane_circuits, multiple_circuits

    def _preprocess_operators(self, operator: QuantumOperatorBase | List[QuantumOperatorBase]):

        multiple_operators = isinstance(operator, list)
        operators: List[QuantumOperatorBase] = (
            operator if isinstance(operator, list) else [operator]
        )
        pennylane_operators = []

        for op in operators:
            if isinstance(op, self._native_operator_class):
                pennylane_operators.append(op)
                continue
            if op in self._operator_cache:
                self._logger.debug("Operator cache hit for %s", op)
                pennylane_operators.append(self._operator_cache[op])
            else:
                self._logger.debug("Operator cache miss – converting operator %s", op)
                pennylane_operator = PennyLaneOperator.from_quantum_operator(op)
                self._operator_cache[op] = pennylane_operator
                pennylane_operators.append(pennylane_operator)

        return pennylane_operators, multiple_operators

    def _run_circuit_obs_pairs(
        self,
        pennylane_circuit: PennyLaneCircuit,
        circuit_sweep: ParameterSweep,
        pennylane_observables: List[PennyLaneOperator],
        observable_sweeps: List[ParameterSweep],
    ) -> List[np.ndarray]:
        """Run one circuit against every observable over all parameter combinations.

        The circuit's parameter combinations are broadcast natively, one
        QNode call per observable parameter combination.

        Returns:
            One array per observable, shaped ``(circuit_sweep.size,
            observable_sweep.size)``.
        """
        batched_circuit_parameters = circuit_sweep.stacked_arguments()
        circuit_values = []
        for pennylane_obs, observable_sweep in zip(pennylane_observables, observable_sweeps):
            observable_parameter_tuples = observable_sweep.arguments()

            @qml.qnode(self._device)
            def circuit_func(  # pylint: disable=function-redefined
                *args, _circ=pennylane_circuit, _obs=pennylane_obs
            ):
                _circ.build_pennylane_circuit()(*args)
                return _obs.build_pennylane_observable()(*args[len(_circ.parameter_names) :])

            # Bind the current shots at call time (see the shots setter) rather
            # than relying on whatever the device was constructed with.
            circuit_func = qml.set_shots(circuit_func, shots=self._shots)

            if not circuit_sweep.size or not observable_parameter_tuples:
                circuit_values.append(np.empty((circuit_sweep.size, observable_sweep.size)))
                continue

            observable_values = []
            for op in observable_parameter_tuples:
                batch_values = np.asarray(circuit_func(*batched_circuit_parameters, *op))
                observable_values.append(batch_values.reshape(-1))
            circuit_values.append(
                np.stack(observable_values, axis=-1).reshape(
                    circuit_sweep.size, observable_sweep.size
                )
            )
        return circuit_values

    def _expectation_value(
        self,
        circuit: QuantumCircuitBase | List[QuantumCircuitBase],
        observable: QuantumOperatorBase | List[QuantumOperatorBase],
        **parameter_values,
    ) -> float | np.ndarray:
        """
        Calculate the expectation value of the observable with respect to the circuit.

        Args:
            circuit (QuantumCircuitBase): The quantum circuit.
            observable (QuantumOperatorBase): The quantum observable.

        Returns:
            float | np.ndarray: A scalar or an array with leading circuit and
                observable list axes followed by one axis for each parameter
                sweep, in circuit then observable parameter-name order.
        """

        pennylane_circuits, multiple_circuits = self._preprocess_circuits(circuit)
        pennylane_observables, multiple_observables = self._preprocess_operators(observable)
        num_qubits = pennylane_circuits[0].num_qubits
        self._validate_device_wires(num_qubits)

        circuit_sweeps = [
            self._parameter_sweep(pennylane_circuit.parameters, parameter_values)
            for pennylane_circuit in pennylane_circuits
        ]
        observable_sweeps = [
            self._parameter_sweep(pennylane_obs.parameters, parameter_values)
            for pennylane_obs in pennylane_observables
        ]
        self._check_pair_shapes(circuit_sweeps, observable_sweeps)

        values = []
        for pennylane_circuit, circuit_sweep in zip(pennylane_circuits, circuit_sweeps):
            circuit_values = self._run_circuit_obs_pairs(
                pennylane_circuit, circuit_sweep, pennylane_observables, observable_sweeps
            )
            values.append(
                [
                    observable_values.reshape((*circuit_sweep.shape, *observable_sweep.shape))
                    for observable_values, observable_sweep in zip(
                        circuit_values, observable_sweeps
                    )
                ]
            )

        return self._squeeze_list_axes(values, multiple_circuits, multiple_observables)

    @staticmethod
    def _build_argnum_dict(pennylane_circuit, pennylane_observable):
        """Build a mapping from parameter names to argument indices."""
        argnum_dict = {}
        argnum = 0
        for param in pennylane_circuit.parameter_names:
            argnum_dict[param] = argnum
            argnum += 1
        for param in pennylane_observable.parameter_names:
            argnum_dict[param] = argnum
            argnum += 1
        return argnum_dict

    @staticmethod
    def _collect_named_params(pennylane_obj, parameter_values):
        """Return (param_arrays, multiple_list, dim_list) for a circuit or observable.

        Each entry of ``param_arrays`` is the full array from
        :func:`adjust_features` (shape ``(batch, dim)``), not just its first
        row - callers resolve the batch size across every named parameter
        (see :func:`resolve_parameter_batch_size`) and pick the row for a
        given batch index themselves.
        """
        params = []
        multiples = []
        dims = []
        for param in pennylane_obj.parameter_names:
            if param not in parameter_values:
                raise ValueError(f"Parameter '{param}' not found in provided parameter values.")
            pv, multiple = adjust_features(
                parameter_values[param], pennylane_obj.parameter_dimensions[param]
            )
            params.append(pv)
            multiples.append(multiple)
            dims.append(pennylane_obj.parameter_dimensions[param])
        return params, multiples, dims

    def _compute_derivative(
        self,
        todo,
        pennylane_function,
        circuit_parameters,
        observable_parameters,
        argnum_dict,
    ):
        """Compute a single-order derivative term and return the result array."""
        circuit_parameters_adjusted = copy.copy(circuit_parameters)
        observable_parameters_adjusted = copy.copy(observable_parameters)
        slicing = []
        pennylane_derivative = pennylane_function
        for todo_parameter in todo:
            if isinstance(todo_parameter, (Parameters, Parameter)):
                todo_parameter = str(todo_parameter)
            todo_parameter_name = _remove_brackets(todo_parameter)
            if todo_parameter_name == todo_parameter:
                slicing.append(None)
            else:
                slicing.append(int(todo_parameter[todo_parameter.index("[") + 1 : -1]))

            if todo_parameter_name not in argnum_dict:
                raise ValueError(
                    f"Parameter '{todo_parameter_name}' not found in the circuit or observable."
                )

            arg_index = argnum_dict[todo_parameter_name]
            if arg_index < len(circuit_parameters):
                circuit_parameters_adjusted[arg_index] = pnp.array(
                    circuit_parameters_adjusted[arg_index], requires_grad=True
                )
            else:
                obs_idx = arg_index - len(circuit_parameters)
                observable_parameters_adjusted[obs_idx] = pnp.array(
                    observable_parameters_adjusted[obs_idx], requires_grad=True
                )
            pennylane_derivative = qml.jacobian(
                pennylane_derivative, **{_JACOBIAN_ARG_KEYWORD: arg_index}
            )

        result = np.real_if_close(
            np.array(
                pennylane_derivative(*circuit_parameters_adjusted, *observable_parameters_adjusted)
            )
        )
        indexer = tuple(slice(None) if i is None else i for i in slicing)
        return result[indexer]

    def _expectation_value_derivatives(
        self,
        circuit: QuantumCircuitBase | List[QuantumCircuitBase],
        observable: QuantumOperatorBase | List[QuantumOperatorBase],
        *values: str | Parameters | Parameter | tuple,
        **parameter_values,
    ) -> float | np.ndarray | dict:
        """
        Calculate the derivatives of the expectation value with respect to the parameters

        Args:
            circuit (QuantumCircuitBase): The quantum circuit.
            observable (QuantumOperatorBase): The quantum observable.
            values: Values for which the derivatives are calculated. Can be strings (e.g.
                "expectation_value" or the name of parameters), or
                ParameterVectors, ParameterVectorElements. Tuples are used for higher
                order derivatives.
            parameter_values: Parameters to evaluate the circuit and observable given as
                keyword arguments.

        Returns:
            np.array | dict: The derivatives of the expectation value. If a single value
                is provided, a numpy array is returned. If multiple values are provided, a
                dictionary with the values as keys and the derivatives as values is returned.
        """

        pennylane_circuits, _ = self._preprocess_circuits(circuit)
        pennylane_observables, _ = self._preprocess_operators(observable)

        # Several observables are measured together in one QNode and
        # differentiated once.  Several circuits are not: each would need its
        # own QNode, so refuse rather than silently returning the first one's
        # gradient.
        if len(pennylane_circuits) > 1:
            raise NotImplementedError(
                "Derivatives for multiple circuits are not supported. "
                "Please call expectation_value_derivatives with a single circuit."
            )
        pennylane_circuit = pennylane_circuits[0]
        pennylane_observable = PennyLaneObservableBatch(pennylane_observables)

        circuit_param_arrays, _, _ = self._collect_named_params(
            pennylane_circuit, parameter_values
        )
        observable_param_arrays, _, _ = self._collect_named_params(
            pennylane_observable, parameter_values
        )
        # A parameter with more than one row is a genuine batch of parameter
        # sets; one with exactly one row broadcasts across the batch. All
        # batched parameters (circuit- and observable-side) must agree on the
        # batch size - resolved once, up front.
        batch_size = resolve_parameter_batch_size(
            arr.shape[0] for arr in (*circuit_param_arrays, *observable_param_arrays)
        )

        if values is None or len(values) == 0:
            values = ("expectation_value",)

        # Convert and sort the values
        sorted_values = sorted(list(values), key=str)
        todo_list = [
            to_tuple(str(v) if not isinstance(v, (str, tuple)) else v) for v in sorted_values
        ]

        self._validate_device_wires(pennylane_circuit.num_qubits)

        def circuit_func(*args):
            pennylane_circuit.build_pennylane_circuit()(*args)
            return pennylane_observable.build_pennylane_observable()(
                *args[len(pennylane_circuit.parameter_names) :]
            )

        argnum_dict = self._build_argnum_dict(pennylane_circuit, pennylane_observable)

        def evaluate_one(batch_index: int):
            """Evaluate every requested derivative for a single row of the batch."""
            circuit_parameters = [
                arr[batch_index] if arr.shape[0] > 1 else arr[0] for arr in circuit_param_arrays
            ]
            observable_parameters = [
                arr[batch_index] if arr.shape[0] > 1 else arr[0] for arr in observable_param_arrays
            ]

            result_dict = {}
            for todo in todo_list:
                pennylane_function = qml.QNode(
                    circuit_func, self._device, diff_method="best", max_diff=len(todo)
                )
                # See the shots setter: bind the current shots at call time.
                pennylane_function = qml.set_shots(pennylane_function, shots=self._shots)

                if todo[0] in ("expectation_value", ""):
                    result = np.real_if_close(
                        np.array(pennylane_function(*circuit_parameters, *observable_parameters))
                    )
                else:
                    result = self._compute_derivative(
                        todo,
                        pennylane_function,
                        circuit_parameters,
                        observable_parameters,
                        argnum_dict,
                    )

                if len(todo_list) == 1:
                    return result

                if len(todo) == 1:
                    key = "expectation_value" if todo[0] == "" else todo[0]
                    result_dict[key] = result
                else:
                    result_dict[todo] = result

            return result_dict

        if batch_size == 1:
            return evaluate_one(0)

        # Every requested derivative, evaluated once per row of the batch and
        # stacked with a leading batch axis - the same list-batching
        # convention used for circuits/observables.
        per_row_results = [evaluate_one(i) for i in range(batch_size)]
        if isinstance(per_row_results[0], dict):
            return {
                key: np.stack([row[key] for row in per_row_results]) for key in per_row_results[0]
            }
        return np.stack(per_row_results)

    def _sample(
        self,
        circuit: QuantumCircuitBase | List[QuantumCircuitBase],
        **parameter_values,
    ) -> dict | List[dict]:
        """
        Sample the circuit.

        Args:
            circuit (QuantumCircuitBase): The quantum circuit.

        Returns:
            dict: The samples from the circuit.
        """

        pennylane_circuits, multiple_circuits = self._preprocess_circuits(circuit)
        num_qubits = pennylane_circuits[0].num_qubits
        self._validate_device_wires(num_qubits)

        sample_vectors = []
        for pennylane_circuit in pennylane_circuits:

            circuit_parameters = []
            circuit_values = []
            for param in pennylane_circuit.parameter_names:
                if param not in parameter_values:
                    raise ValueError(
                        f"Parameter '{param}' not found in provided parameter values."
                    )
                param_values, _ = adjust_features(
                    parameter_values[param], pennylane_circuit.parameter_dimensions[param]
                )
                circuit_parameters.append(param_values)

            circuit_parameter_tuples = product(*circuit_parameters)

            @qml.qnode(self._device)
            def circuit_func(  # pylint: disable=function-redefined
                *args, _circ=pennylane_circuit, _num_qubits=num_qubits
            ):
                _circ.build_pennylane_circuit()(*args)
                # has to be replaced by measurements
                return qml.sample(wires=list(range(_num_qubits)))

            # See the shots setter: bind the current shots at call time.
            circuit_func = qml.set_shots(circuit_func, shots=self._shots)

            for cp in circuit_parameter_tuples:
                samples = circuit_func(*cp)
                # Convert samples to bitstrings
                bitstrings = ["".join(str(bit) for bit in sample) for sample in samples]
                # Count occurrences of each bitstring
                circuit_values.append(dict(Counter(bitstrings)))

            sample_vectors.append(circuit_values)

        if not multiple_circuits:
            sample_vectors = sample_vectors[0]

        return sample_vectors

    def _statevector(
        self,
        circuit: QuantumCircuitBase | List[QuantumCircuitBase],
        **parameter_values,
    ) -> np.ndarray:
        """
        Get the statevector of the circuit.

        Args:
            circuit (QuantumCircuitBase): The quantum circuit.

        Returns:
            np.ndarray: The statevector of the circuit.
        """
        pennylane_circuits, multiple_circuits = self._preprocess_circuits(circuit)
        num_qubits = pennylane_circuits[0].num_qubits
        self._validate_device_wires(num_qubits)

        state_vectors = []
        for pennylane_circuit in pennylane_circuits:

            circuit_parameters = []
            circuit_values = []
            for param in pennylane_circuit.parameter_names:
                if param not in parameter_values:
                    raise ValueError(
                        f"Parameter '{param}' not found in provided parameter values."
                    )
                param_values, _ = adjust_features(
                    parameter_values[param], pennylane_circuit.parameter_dimensions[param]
                )
                circuit_parameters.append(param_values)

            rows = list(product(*circuit_parameters))
            n_jobs = resolve_n_jobs(self.n_jobs)
            if n_jobs > 1 and len(rows) >= self._parallel_min_batch_size:
                worker_count = min(n_jobs, len(rows))
                chunk_size = max(1, (len(rows) + worker_count * 4 - 1) // (worker_count * 4))
                chunks = [
                    rows[start : start + chunk_size] for start in range(0, len(rows), chunk_size)
                ]
                with ProcessPoolExecutor(
                    max_workers=worker_count,
                    mp_context=get_context("spawn"),
                    initializer=_initialize_statevector_worker,
                    initargs=(self._device, pennylane_circuit, num_qubits),
                ) as pool:
                    circuit_values = [
                        state
                        for chunk in pool.map(_pennylane_statevector_chunk, chunks)
                        for state in chunk
                    ]
            else:
                circuit_values = _pennylane_statevector_rows(
                    self._device, pennylane_circuit, num_qubits, rows
                )
            state_vectors.append(circuit_values)

        state_vectors = np.array(state_vectors)
        if state_vectors.shape[1] == 1:
            state_vectors = state_vectors[:, 0, ...]

        if not multiple_circuits:
            state_vectors = state_vectors[0]

        return state_vectors

    def _transpile_circuit(self, circuit: QuantumCircuitBase) -> QuantumCircuitBase:
        """Transpile a generic QuantumCircuit to a PennyLaneCircuit.

        Args:
            circuit (QuantumCircuitBase): The generic QuantumCircuit to transpile.

        Returns:
            PennyLaneCircuit: The corresponding PennyLaneCircuit.
        """
        if isinstance(circuit, self._native_circuit_class):
            return circuit
        return cast(
            QuantumCircuitBase,
            self._native_circuit_class.from_quantum_circuit(cast(QuantumCircuit, circuit)),
        )

    def _transpile_operator(
        self, operator: QuantumOperatorBase, **_options
    ) -> QuantumOperatorBase:
        """Transpile a generic QuantumOperator to a PennyLane QuantumOperator."""
        if isinstance(operator, self._native_operator_class):
            return operator
        return cast(
            QuantumOperatorBase, self._native_operator_class.from_quantum_operator(operator)
        )

    @classmethod
    def get_accepted_backend_types(cls) -> List[type]:
        """Return all types accepted as the ``backend`` argument.

        Covers:
        * PennyLane device instances (:class:`pennylane.devices.Device`)

        Returns:
            List[type]: List of accepted backend types.
        """
        return [Device]

    @classmethod
    def get_accepted_backend_aliases(cls) -> List[str]:
        """Return all currently available PennyLane device strings.

        The list is discovered from PennyLane's plugin registry so external
        PennyLane device plugins become available automatically.
        """
        aliases = {"default.qubit"}
        plugin_devices = getattr(qml, "plugin_devices", None)
        if isinstance(plugin_devices, dict):
            aliases.update(str(name) for name in plugin_devices.keys())
        return sorted(aliases)
