PennyLane backend
=================

The PennyLane backend
(:class:`~qc_executor.pennylane.PennyLaneExecutor`) runs
circuits on any PennyLane device and supports automatic differentiation.

.. code-block:: bash

   pip install "qc-executor[pennylane]"

Basic usage
-----------

.. code-block:: python

   from qc_executor import Executor, QuantumCircuit, QuantumOperator, Parameters

   # 1. Build a parametrized circuit
   x = Parameters("x", 1)
   p = Parameters("p", 2)

   qc = QuantumCircuit(2)
   qc.h(0)
   qc.ryy(0, 1, p[0] * x[0])

   # 2. Build a parametrized observable
   p_obs = Parameters("p_obs", 2)
   observable = QuantumOperator(["ZI", "IZ"], [p_obs[0], p_obs[1]])

   # 3. Create the executor
   executor = Executor.create("pennylane", seed=0, shots=10000)
   pennylane_circuit = executor.transpile_circuit(qc)

   # 4. Expectation value (the generic observable can be passed directly)
   result = executor.expectation_value(
       pennylane_circuit,
       observable,
       x=[0.1],
       p=[0.3],
       p_obs=[0.5, 0.6],
   )
   print("Expectation value:", result)

   # 5. Gradients
   grads = executor.expectation_value_derivatives(
       pennylane_circuit,
       observable,
       "x",
       "p",
       "p_obs",
       x=[0.1],
       p=[0.3],
       p_obs=[0.5, 0.6],
   )
   print(grads)

   # 6. Statevector (analytic) and samples
   Executor.create("pennylane").statevector(pennylane_circuit, x=[0.8], p=[0.5])
   executor.sample(pennylane_circuit, x=[0.8], p=[0.5])

Parallel statevectors
---------------------

``PennyLaneExecutor(n_jobs=2)`` evaluates statevector batches with spawned
processes when at least 16 parameter combinations are supplied. Override the
threshold with ``parallel_min_batch_size`` (minimum 2). The device and circuit
must be serializable. Small batches can be slower due to startup costs. Use a
main guard in scripts and limit native BLAS/OpenMP threads if necessary.
This setting does not parallelize shot-based execution.

Batched expectation values
--------------------------

Pass a two-dimensional array to evaluate a batch of circuit parameter sets.
PennyLane broadcasts the circuit parameters through the configured device,
while the executor preserves the same results as evaluating each row
individually:

.. code-block:: python

   import numpy as np
   from qc_executor import QuantumCircuit, QuantumOperator, Parameters
   from qc_executor.pennylane import PennyLaneExecutor

   x = Parameters("x", 1)
   circuit = QuantumCircuit(1)
   circuit.ry(0, x[0])
   observable = QuantumOperator(["Z"], [1.0])

   executor = PennyLaneExecutor()
   result = executor.expectation_value(
       circuit, observable, x=np.array([[0.1], [0.5], [1.0]])
   )

When multiple parameters are swept, ``expectation_value`` returns a separate
axis for each sweep:

.. code-block:: python

   p = Parameters("p", 1)
   x = Parameters("x", 1)
   circuit = QuantumCircuit(1)
   circuit.ry(0, p[0] * x[0])
   p_values = [[0.3], [0.7]]
   x_values = [[0.1], [0.3], [0.5]]

   result = executor.expectation_value(circuit, observable, p=p_values, x=x_values)
   # result.shape is (2, 3): rows correspond to p, columns to x.
   for p_index, p_value in enumerate(p_values):
       for x_index, x_value in enumerate(x_values):
           print(p_value, x_value, result[p_index, x_index])

Sweep axes follow the circuit's ``parameter_names`` order, followed by the
observable's ``parameter_names`` order; use the transpiled PennyLane circuit
and operator to inspect these names. Within each parameter, rows keep their
input order. A parameter supplied with one row adds no axis, and vector-valued
rows are kept together. Circuit and observable sweeps form a Cartesian product,
including when they use the same parameter name. Empty batches have an empty
axis, and no sweeps produce a scalar. Circuit and observable lists add leading
axes in that order; all pairs must have matching sweep shapes.

Previously, multiple circuit parameter sweeps were flattened into one axis.
Use ``result.ravel()`` to recover that order for a single circuit and observable.
With finite shots, separate calls draw different samples even when seeded.
Use an analytic executor (``shots=None``) to compare exact results.

Selecting a device
------------------

The ``backend`` argument is the PennyLane device name (default
``"default.qubit"``) or an already-instantiated
``qml.devices.Device``. Additional positional/keyword arguments are forwarded to
``qml.device``:

.. code-block:: python

   # By device name
   executor = Executor.create("pennylane", backend="default.mixed", shots=1000, seed=42)

   # From a pre-built device instance
   import pennylane as qml

   dev = qml.device("lightning.qubit", wires=2)
   executor = Executor.create("pennylane", backend=dev)

.. note::

   The device is created once at construction time and is never recreated, so it
   must provide enough wires for every circuit you execute. When passing a device
   instance, executor-level ``shots``/``seed`` overrides are rejected — configure
   them on the device instead.
