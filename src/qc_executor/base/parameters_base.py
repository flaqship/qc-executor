"""Framework-independent helpers for normalising and binding parameter values.

Executors accept parameter values as keyword arguments in either vector form
(``x=[0.1, 0.2]``) or indexed form (``x[0]=0.1, x[1]=0.2``).  Every backend then
has to turn those into concrete numbers for the symbols appearing in a circuit
or observable.  The functions here are the single implementation of that path,
shared by all backends.

For batched evaluation, :func:`build_parameter_sweep` turns the values into a
:class:`ParameterSweep`: every parameter combination to evaluate for one
circuit or observable, plus the output shape those evaluations reshape to.
"""

from __future__ import annotations

import os
import re
import sys
import warnings
from dataclasses import dataclass
from itertools import product
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import sympy as sp

from ..parameters import Parameter, canonicalize, parse_symbol_name
from ..utils.data_preprocessing import adjust_features

__all__ = [
    "normalize_values",
    "flatten_indexed",
    "build_binding",
    "substitute",
    "evaluate",
    "SymbolInfo",
    "parse_symbols",
    "ParameterSweep",
    "ParameterBatchWarning",
    "as_parameter_batch",
    "build_parameter_sweep",
    "check_pair_shapes",
    "squeeze_list_axes",
]

#: Matches an indexed parameter keyword such as ``"x[0]"``.
_INDEXED_KEY = re.compile(r"^([a-zA-Z_]\w*)\[(\d+)\]$")


def normalize_values(**parameters: Any) -> dict:
    """Normalise parameter keyword arguments to vector form.

    Indexed keys are collected into lists, so ``x[0]=0.1, x[1]=0.2`` becomes
    ``{"x": [0.1, 0.2]}``.  Vector-form keys pass through unchanged.

    Args:
        ``**parameters``: Parameter values as passed to a public executor method.

    Returns:
        Dictionary keyed by vector name.

    Raises:
        ValueError: If a name is given in both forms, or if an indexed
            parameter has gaps in its indices.
    """
    normalized: dict = {}
    indexed: dict[str, dict[int, Any]] = {}
    vector_names = set()

    for key, value in parameters.items():
        match = _INDEXED_KEY.match(key)
        if match:
            indexed.setdefault(match.group(1), {})[int(match.group(2))] = value
        else:
            vector_names.add(key)
            normalized[key] = value

    conflicting = sorted(vector_names.intersection(indexed))
    if conflicting:
        raise ValueError(
            f"Cannot mix vector and indexed parameter forms for: {', '.join(conflicting)}"
        )

    for name, index_map in indexed.items():
        vector_form = [index_map.get(i) for i in range(max(index_map) + 1)]
        if any(value is None for value in vector_form):
            raise ValueError(
                f"Incomplete indexed parameters for '{name}': "
                "missing indices would produce None values in the vector form."
            )
        normalized[name] = vector_form

    return normalized


def flatten_indexed(parameters: Mapping[str, Any]) -> dict[str, float]:
    """Expand vector-form values into per-element ``"name[i]"`` keys.

    ``{"x": [0.1, 0.2]}`` becomes ``{"x[0]": 0.1, "x[1]": 0.2}``.  Scalars are
    kept under their plain name as well as ``"name[0]"``, so either spelling
    resolves.

    Args:
        parameters: Values keyed by vector name.

    Returns:
        Dictionary keyed by individual parameter name.
    """
    flat: dict[str, float] = {}
    for name, value in parameters.items():
        if isinstance(value, (list, tuple, np.ndarray)):
            for i, element in enumerate(np.asarray(value).reshape(-1)):
                flat[f"{name}[{i}]"] = float(element)
        else:
            flat[name] = float(value)
            flat[f"{name}[0]"] = float(value)
    return flat


def build_binding(
    free_params: Iterable[Parameter], parameters: Mapping[str, Any]
) -> dict[Parameter, float]:
    """Map executor parameter values onto the symbols they bind.

    Args:
        free_params: The parameters appearing in a circuit or observable.
        parameters: Values in vector form, as returned by :func:`normalize_values`.

    Returns:
        Dictionary mapping each resolved parameter to its numeric value.

    Raises:
        ValueError: If a parameter in ``free_params`` has no supplied value.
    """
    flat = flatten_indexed(parameters)
    binding: dict[Parameter, float] = {}
    missing: list[str] = []

    for param in free_params:
        if param.name in flat:
            binding[param] = flat[param.name]
        else:
            missing.append(param.name)

    if missing:
        raise ValueError(f"Missing parameter values for: {', '.join(sorted(missing))}")

    return binding


def substitute(expr: Any, binding: Mapping[Parameter, float]) -> Any:
    """Substitute values into an expression, keeping unbound symbols symbolic.

    Args:
        expr: A number or SymPy expression.
        binding: Values to substitute, as returned by :func:`build_binding`.

    Returns:
        A ``float`` if the result is fully determined, otherwise the partially
        substituted SymPy expression.
    """
    if not isinstance(expr, sp.Basic):
        return float(expr)
    result = canonicalize(expr).xreplace(dict(binding))
    # xreplace on a bare Symbol returns the replacement object itself, which is
    # a plain Python float rather than a SymPy number.
    if isinstance(result, sp.Basic) and result.free_symbols:
        return result
    return float(result)


def evaluate(expr: Any, binding: Mapping[Parameter, float]) -> float:
    """Substitute values into an expression and require a numeric result.

    Args:
        expr: A number or SymPy expression.
        binding: Values to substitute, as returned by :func:`build_binding`.

    Returns:
        The numeric value of ``expr``.

    Raises:
        ValueError: If symbols remain unbound after substitution.
    """
    result = substitute(expr, binding)
    if not isinstance(result, float):
        remaining = sorted(str(s) for s in result.free_symbols)
        raise ValueError(f"Expression is not fully bound; missing: {', '.join(remaining)}")
    return result


def values_to_sequence(value: Any) -> Sequence[float]:
    """Coerce a scalar or array-like parameter value into a flat sequence.

    Args:
        value: A scalar, list, tuple or array.

    Returns:
        A flat sequence of floats.
    """
    if isinstance(value, (list, tuple, np.ndarray)):
        return [float(v) for v in np.asarray(value).reshape(-1)]
    return [float(value)]


# ============================================================================
# Batched parameter sweeps
# ============================================================================

#: One parsed symbol: ``(backend symbol, vector name, index)``.  An un-indexed
#: symbol such as ``"p"`` gets index 0, so it behaves like ``p[0]``.
SymbolInfo = Tuple[Any, str, int]


def parse_symbols(symbols: Iterable[Any]) -> Tuple[SymbolInfo, ...]:
    """Parse backend symbols into ``(symbol, vector name, index)`` triples.

    Each symbol's name is parsed once.  Any object whose ``str()`` is
    ``"name[i]"`` or ``"name"`` is accepted: a
    :class:`~qc_executor.parameters.Parameter`, a SymPy symbol, a Qiskit
    parameter or a plain string.  The symbol object itself is kept, so
    bindings can be keyed by whatever the backend uses.

    Args:
        symbols: The symbols of one circuit or observable (or of several).

    Returns:
        One triple per distinct symbol, in first-occurrence order.
    """
    parsed: Dict[Any, SymbolInfo] = {}
    for symbol in symbols:
        if symbol not in parsed:
            name, index = parse_symbol_name(str(symbol))
            parsed[symbol] = (symbol, name, 0 if index is None else index)
    return tuple(parsed.values())


@dataclass(frozen=True)
class ParameterSweep:
    """Every parameter combination to evaluate for one circuit or observable.

    Each parameter vector the object uses contributes a batch of values (one
    row per value set).  The sweep is the Cartesian product of those batches
    in :attr:`names` order, so the evaluated values reshape to :attr:`shape`:
    one axis per vector that was given more than one row.

    The same rows are offered in three forms, one per way backends consume
    parameters:

    * :meth:`bindings` - a ``{symbol: value}`` dict per row, for backends
      that bind by symbol (Qiskit, Pauli propagation).
    * :meth:`arguments` - positional values per row, for backends that call
      a compiled function with one argument per vector (Qulacs).
    * :meth:`stacked_arguments` - every row at once, for backends that
      broadcast over a leading batch axis natively (PennyLane).

    Instances are immutable and picklable, so they can be sent to worker
    processes as they are.

    Attributes:
        symbols: The parsed symbols, see :func:`parse_symbols`.
        names: The vector names, sorted.
        arrays: One validated ``(batch, dimension)`` array per name, where
            ``dimension`` is the highest used index plus one.
        used_indices: Per name, the indices the object actually uses, sorted.
    """

    symbols: Tuple[SymbolInfo, ...]
    names: Tuple[str, ...]
    arrays: Tuple[np.ndarray, ...]
    used_indices: Tuple[Tuple[int, ...], ...]

    @property
    def dimensions(self) -> Dict[str, int]:
        """Dimension (highest used index plus one) of each vector."""
        return {name: array.shape[1] for name, array in zip(self.names, self.arrays)}

    @property
    def signature(self) -> Tuple[Tuple[str, int], ...]:
        """``(name, dimension)`` pairs; equal signatures share a parameter layout."""
        return tuple(self.dimensions.items())

    @property
    def shape(self) -> Tuple[int, ...]:
        """Output axes of the sweep: the batch size of each batched vector."""
        return tuple(len(array) for array in self.arrays if len(array) != 1)

    @property
    def size(self) -> int:
        """Number of parameter combinations (1 for an unparametrized object)."""
        return int(np.prod([len(array) for array in self.arrays], dtype=int))

    def rows(self) -> List[Tuple[np.ndarray, ...]]:
        """Every combination as one full-length value vector per name."""
        return list(product(*self.arrays))

    def bindings(self) -> List[Dict[Any, float]]:
        """Every combination as a ``{symbol: value}`` dict keyed by the given symbols."""
        position = {name: i for i, name in enumerate(self.names)}
        return [
            {symbol: float(row[position[name]][index]) for symbol, name, index in self.symbols}
            for row in self.rows()
        ]

    def arguments(self) -> List[Tuple[np.ndarray, ...]]:
        """Every combination as positional arguments, one array per name.

        Each array holds only the elements the object uses, in index order,
        which is the layout compiled circuit and observable functions expect.
        """
        return [
            tuple(
                values if len(indices) == len(values) else values[list(indices)]
                for values, indices in zip(row, self.used_indices)
            )
            for row in self.rows()
        ]

    def stacked_arguments(self) -> Tuple[np.ndarray, ...]:
        """:meth:`arguments` stacked into one ``(size, used elements)`` array per name."""
        arguments = self.arguments()
        if not arguments:
            return tuple(np.empty((0, len(indices))) for indices in self.used_indices)
        return tuple(
            np.stack([row[position] for row in arguments]) for position in range(len(self.names))
        )


class ParameterBatchWarning(UserWarning):
    """A parameter value was read as a batch only implicitly.

    Raised for a one-element parameter given a 1-D value such as
    ``x=[0.1, 0.3]``, which is evaluated as two parameter sets.  Pass a 2-D
    ``(batch, 1)`` value such as ``x=[[0.1], [0.3]]`` to state the batch
    explicitly, or silence the warning with :func:`warnings.filterwarnings`.
    """


#: Directory of the ``qc_executor`` package, used to point warnings at the
#: first caller outside the package.
_PACKAGE_DIR = os.path.normcase(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _stacklevel_outside_package() -> int:
    """Return the ``stacklevel`` of the first frame outside ``qc_executor``.

    Counted from the caller of this function, so a warning issued there names
    the user's line (e.g. the ``expectation_value`` call) whichever backend
    and call depth led to it.
    """
    frame = sys._getframe(1)  # pylint: disable=protected-access
    level = 1
    while frame is not None and os.path.normcase(frame.f_code.co_filename).startswith(
        _PACKAGE_DIR
    ):
        frame = frame.f_back
        level += 1
    return level


def as_parameter_batch(name: str, value: Any, dimension: int) -> np.ndarray:
    """Validate one parameter vector's value and return it as a batch array.

    Accepted formats, for a vector with ``dimension`` elements:

    * a scalar (only if ``dimension == 1``) - one parameter set;
    * a 1-D array of length ``dimension`` - one parameter set;
    * a 2-D array of shape ``(batch, dimension)`` - ``batch`` parameter sets;
    * a 1-D array of length > 1 when ``dimension == 1`` - one parameter set
      per element, with a :class:`ParameterBatchWarning` because the batch is
      only implicit.

    Args:
        name: The vector name, used in messages.
        value: The value passed for it.
        dimension: The vector's dimension (highest used index plus one).

    Returns:
        A float array of shape ``(batch, dimension)``.

    Raises:
        ValueError: If the value is ragged, has the wrong shape, is empty,
            is not real-valued numeric, or contains NaN or infinity.

    Warns:
        ParameterBatchWarning: For the implicit batch format, the last item
            above.
    """
    expected = (
        f"expected a scalar, a 1-D array of length 1, or a 2-D array of shape (batch, 1)"
        if dimension == 1
        else f"expected a 1-D array of length {dimension} or a 2-D array of shape "
        f"(batch, {dimension})"
    )
    try:
        shape = np.shape(value)
    except ValueError as exc:  # ragged nested sequences
        raise ValueError(f"Parameter '{name}' has rows of different lengths; {expected}.") from exc

    if len(shape) > 2 or (len(shape) == 0 and dimension != 1):
        raise ValueError(f"Parameter '{name}' has shape {shape}; {expected}.")
    if len(shape) == 1 and shape[0] == 0:
        raise ValueError(f"Parameter '{name}' has no values; {expected}.")
    if len(shape) == 1 and dimension != 1 and shape[0] != dimension:
        raise ValueError(f"Parameter '{name}' has {shape[0]} values; {expected}.")
    if len(shape) == 2 and shape[1] != dimension:
        raise ValueError(f"Parameter '{name}' has shape {shape}; {expected}.")

    # ------------------------------------------------------------------
    # CRITICAL - ambiguous batch format.  For a one-element vector a 1-D
    # value cannot say whether it is one set or a batch, and adjust_features
    # reads it as a batch: x=[0.1, 0.3] behaves like x=[[0.1], [0.3]].  This
    # is kept for compatibility, but the user is told to be explicit, since
    # the same spelling means a single set for a vector with two elements.
    # ------------------------------------------------------------------
    if len(shape) == 1 and dimension == 1 and shape[0] > 1:
        warnings.warn(
            f"Parameter '{name}' has one element, so its 1-D value of length {shape[0]} is "
            f"read as a batch of {shape[0]} parameter sets. Pass a 2-D array of shape "
            f"({shape[0]}, 1), e.g. [[v] for v in values], to make the batch explicit.",
            ParameterBatchWarning,
            stacklevel=_stacklevel_outside_package(),
        )

    try:
        array = adjust_features(value, dimension)[0]
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Parameter '{name}' must contain real numbers; could not convert its value "
            f"({exc})."
        ) from exc
    if not np.all(np.isfinite(array)):
        raise ValueError(f"Parameter '{name}' contains NaN or infinite values.")
    return array


def build_parameter_sweep(
    symbols: Iterable[Any], parameter_values: Mapping[str, Any]
) -> ParameterSweep:
    """Build the parameter sweep for the symbols of a circuit or observable.

    Args:
        symbols: The object's symbols, see :func:`parse_symbols`.  Passing the
            symbols of several objects builds one combined sweep.
        parameter_values: Values in vector form, as returned by
            :func:`normalize_values`.

    Returns:
        The validated sweep.

    Raises:
        ValueError: If a used vector has no value, or a value is malformed;
            see :func:`as_parameter_batch`.

    Warns:
        ParameterBatchWarning: If a value is read as a batch only implicitly;
            see :func:`as_parameter_batch`.
    """
    parsed = parse_symbols(symbols)
    used: Dict[str, set] = {}
    for _, name, index in parsed:
        used.setdefault(name, set()).add(index)

    names = tuple(sorted(used))
    arrays = []
    for name in names:
        if name not in parameter_values:
            raise ValueError(f"Parameter '{name}' not found in provided parameter values.")
        arrays.append(as_parameter_batch(name, parameter_values[name], max(used[name]) + 1))

    return ParameterSweep(
        symbols=parsed,
        names=names,
        arrays=tuple(arrays),
        used_indices=tuple(tuple(sorted(used[name])) for name in names),
    )


def check_pair_shapes(
    circuit_sweeps: Iterable[ParameterSweep], observable_sweeps: Iterable[ParameterSweep]
) -> None:
    """Require every circuit-observable pair to produce the same sweep shape.

    A pair's values have the circuit's sweep axes followed by the
    observable's, and all pairs are stacked into one array.

    Raises:
        ValueError: If two pairs would produce differently shaped values.
    """
    observable_sweeps = list(observable_sweeps)
    pair_shapes = {
        (*circuit_sweep.shape, *observable_sweep.shape)
        for circuit_sweep in circuit_sweeps
        for observable_sweep in observable_sweeps
    }
    if len(pair_shapes) > 1:
        raise ValueError("All circuit-observable pairs must have matching parameter sweep shapes.")


def squeeze_list_axes(values: Any, multiple_circuits: bool, multiple_observables: bool) -> Any:
    """Drop the circuit and observable list axes the caller did not ask for.

    Args:
        values: Values shaped ``(circuits, observables, *sweep_shape)``.
        multiple_circuits: Whether the circuits were passed as a list.
        multiple_observables: Whether the observables were passed as a list.

    Returns:
        The values with a leading axis only for each list input.  A single
        circuit, observable and parameter set yields a NumPy scalar.
    """
    values = np.asarray(values)
    if not multiple_circuits:
        values = values[0]
        return values if multiple_observables else values[0]
    return values if multiple_observables else values[:, 0, ...]
