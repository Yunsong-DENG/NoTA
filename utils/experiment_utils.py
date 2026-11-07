from __future__ import annotations

import copy
import csv
import io
import json
import math
import numbers
import os
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional


REQUIRED_OUTPUT_FIELDS = (
    "method",
    "dataset",
    "tasks",
    "rank",
    "seed",
    "Acc",
    "AAA",
    "forgetting",
    "trainable_parameters",
    "stored_parameters",
    "accuracy_matrix",
    "raw_magnitude_trajectory",
    "normalized_magnitude_trajectory",
    "alpha_values",
    "B_statistics",
)

OPTIONAL_OUTPUT_FIELDS = (
    "flat_AAA",
)


class ExperimentValidationError(ValueError):
    """Raised when an experiment metric or output violates the shared schema."""


def _materialize_sequence(value: Any, name: str) -> List[Any]:
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes)):
        value = value.tolist()
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Sequence):
        raise ExperimentValidationError(f"{name} must be a sequence, got {type(value).__name__}")
    return list(value)


def _finite_float(value: Any, name: str, *, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ExperimentValidationError(f"{name} must be a real number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ExperimentValidationError(f"{name} must be finite, got {value!r}")
    if nonnegative and result < 0.0:
        raise ExperimentValidationError(f"{name} must be nonnegative, got {result}")
    return result


def _strict_int(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ExperimentValidationError(f"{name} must be an integer, got {value!r}")
    result = int(value)
    if result < minimum:
        raise ExperimentValidationError(f"{name} must be >= {minimum}, got {result}")
    return result


def normalize_accuracy_matrix(
    matrix: Any,
    *,
    min_accuracy: float = 0.0,
    max_accuracy: float = 100.0,
) -> List[List[float]]:
    """Validate and return canonical lower-triangular ``A[t][i]``.

    Accepted input shapes are either ragged rows of lengths ``1, 2, ..., T``
    or a ``T x T`` matrix whose undefined upper triangle contains only
    ``None``.  Numeric upper-triangle padding is deliberately rejected: it can
    silently hide a transposed matrix or turn missing values into accuracies.
    """

    lower_bound = _finite_float(min_accuracy, "min_accuracy")
    upper_bound = _finite_float(max_accuracy, "max_accuracy")
    if lower_bound > upper_bound:
        raise ExperimentValidationError("min_accuracy must not exceed max_accuracy")

    rows = _materialize_sequence(matrix, "accuracy_matrix")
    task_count = len(rows)
    if task_count == 0:
        raise ExperimentValidationError("accuracy_matrix must contain at least one task")

    materialized_rows: List[List[Any]] = []
    for task_id, row in enumerate(rows):
        materialized_rows.append(_materialize_sequence(row, f"accuracy_matrix[{task_id}]"))

    is_ragged = all(len(row) == task_id + 1 for task_id, row in enumerate(materialized_rows))
    is_square = all(len(row) == task_count for row in materialized_rows)
    if not is_ragged and not is_square:
        lengths = [len(row) for row in materialized_rows]
        raise ExperimentValidationError(
            "accuracy_matrix must be ragged lower-triangular (row lengths 1..T) "
            f"or square with a None upper triangle; got row lengths {lengths}"
        )

    if is_square:
        for task_id, row in enumerate(materialized_rows):
            for eval_task in range(task_id + 1, task_count):
                if row[eval_task] is not None:
                    raise ExperimentValidationError(
                        "undefined upper-triangle entries must be None; "
                        f"accuracy_matrix[{task_id}][{eval_task}]={row[eval_task]!r}"
                    )

    canonical: List[List[float]] = []
    for task_id, row in enumerate(materialized_rows):
        normalized_row: List[float] = []
        for eval_task in range(task_id + 1):
            value = _finite_float(row[eval_task], f"accuracy_matrix[{task_id}][{eval_task}]")
            if value < lower_bound or value > upper_bound:
                raise ExperimentValidationError(
                    f"accuracy_matrix[{task_id}][{eval_task}]={value} is outside "
                    f"[{lower_bound}, {upper_bound}]"
                )
            normalized_row.append(value)
        canonical.append(normalized_row)
    return canonical


def accuracy_matrix_to_square(matrix: Any) -> List[List[Optional[float]]]:
    """Return a ``T x T`` JSON-friendly matrix with ``None`` future cells."""

    canonical = normalize_accuracy_matrix(matrix)
    task_count = len(canonical)
    return [row + [None] * (task_count - len(row)) for row in canonical]


def compute_acc(matrix: Any) -> float:
    """Return final average accuracy, ``mean_i A[T-1][i]``."""

    canonical = normalize_accuracy_matrix(matrix)
    return math.fsum(canonical[-1]) / len(canonical[-1])


def compute_aaa(matrix: Any) -> float:
    """Return the mean of per-stage mean accuracies."""

    canonical = normalize_accuracy_matrix(matrix)
    row_means = [math.fsum(row) / len(row) for row in canonical]
    return math.fsum(row_means) / len(row_means)


def compute_flat_aaa(matrix: Any) -> float:
    """Return the element-balanced mean over the full lower triangle.

    Unlike task-balanced ``AAA``, this gives every observed ``A[t, i]`` cell
    equal weight, so later rows contribute more cells.
    """

    canonical = normalize_accuracy_matrix(matrix)
    return math.fsum(math.fsum(row) for row in canonical) / math.fsum(
        len(row) for row in canonical
    )


def compute_average_forgetting(matrix: Any) -> float:
    """Return average forgetting over all non-final tasks.

    For a one-task experiment the empty average is defined as ``0.0``.
    """

    canonical = normalize_accuracy_matrix(matrix)
    task_count = len(canonical)
    if task_count == 1:
        return 0.0
    final_row = canonical[-1]
    forgetting = []
    for eval_task in range(task_count - 1):
        best = max(canonical[after_task][eval_task] for after_task in range(eval_task, task_count))
        forgetting.append(best - final_row[eval_task])
    return math.fsum(forgetting) / len(forgetting)


def compute_metrics(matrix: Any) -> Dict[str, float]:
    """Compute all continual-learning metrics from one validated matrix."""

    canonical = normalize_accuracy_matrix(matrix)
    final_row = canonical[-1]
    acc = math.fsum(final_row) / len(final_row)
    row_means = [math.fsum(row) / len(row) for row in canonical]
    aaa = math.fsum(row_means) / len(row_means)
    flat_aaa = math.fsum(math.fsum(row) for row in canonical) / math.fsum(
        len(row) for row in canonical
    )
    if len(canonical) == 1:
        forgetting = 0.0
    else:
        losses = []
        for eval_task in range(len(canonical) - 1):
            best = max(canonical[t][eval_task] for t in range(eval_task, len(canonical)))
            losses.append(best - final_row[eval_task])
        forgetting = math.fsum(losses) / len(losses)
    return {
        "Acc": acc,
        "AAA": aaa,
        "flat_AAA": flat_aaa,
        "forgetting": forgetting,
    }


def _normalize_magnitude_snapshot(snapshot: Any, task_id: int, name: str) -> Dict[str, Any]:
    if isinstance(snapshot, numbers.Real) and not isinstance(snapshot, bool):
        return {
            "task": task_id,
            "total": _finite_float(snapshot, f"{name}[{task_id}]", nonnegative=True),
            "modules": {},
        }
    if not isinstance(snapshot, Mapping):
        raise ExperimentValidationError(
            f"{name}[{task_id}] must be a nonnegative total or a magnitude mapping"
        )

    canonical_keys = {"task", "total", "modules"}
    uses_canonical_shape = bool(canonical_keys.intersection(snapshot.keys()))
    if uses_canonical_shape:
        unknown = set(snapshot.keys()) - canonical_keys
        if unknown:
            raise ExperimentValidationError(
                f"{name}[{task_id}] has unknown canonical keys: {sorted(map(str, unknown))}"
            )
        recorded_task = snapshot.get("task", task_id)
        if _strict_int(recorded_task, f"{name}[{task_id}].task") != task_id:
            raise ExperimentValidationError(
                f"{name}[{task_id}].task must equal its trajectory index {task_id}"
            )
        modules_obj = snapshot.get("modules", {})
        if not isinstance(modules_obj, Mapping):
            raise ExperimentValidationError(f"{name}[{task_id}].modules must be a mapping")
        total_obj = snapshot.get("total")
    else:
        # Shorthand: a mapping of module name -> Frobenius norm.
        modules_obj = snapshot
        total_obj = None

    modules: Dict[str, float] = {}
    for module_name, value in modules_obj.items():
        if not isinstance(module_name, str) or not module_name:
            raise ExperimentValidationError(
                f"{name}[{task_id}] module names must be non-empty strings"
            )
        if module_name == "__total__":
            raise ExperimentValidationError("'__total__' is reserved for the magnitude CSV")
        modules[module_name] = _finite_float(
            value, f"{name}[{task_id}].modules[{module_name!r}]", nonnegative=True
        )

    derived_total = math.sqrt(math.fsum(value * value for value in modules.values()))
    if total_obj is None:
        total = derived_total
    else:
        total = _finite_float(total_obj, f"{name}[{task_id}].total", nonnegative=True)
        if modules and not math.isclose(total, derived_total, rel_tol=1e-6, abs_tol=1e-9):
            raise ExperimentValidationError(
                f"{name}[{task_id}].total={total} does not match sqrt(sum(module_norm^2))="
                f"{derived_total}"
            )
    return {"task": task_id, "total": total, "modules": dict(sorted(modules.items()))}


def normalize_magnitude_trajectory(
    trajectory: Any,
    *,
    expected_tasks: Optional[int] = None,
    name: str = "magnitude_trajectory",
) -> List[Dict[str, Any]]:
    """Normalize total/per-module Frobenius-norm snapshots.

    Each entry may be a numeric total, a ``module -> norm`` mapping, or the
    canonical ``{"task": t, "total": phi, "modules": {...}}`` mapping.
    """

    entries = _materialize_sequence(trajectory, name)
    if expected_tasks is not None and len(entries) != expected_tasks:
        raise ExperimentValidationError(
            f"{name} must have {expected_tasks} entries, got {len(entries)}"
        )
    return [_normalize_magnitude_snapshot(entry, task_id, name) for task_id, entry in enumerate(entries)]


def validate_output_schema(
    output: Mapping[str, Any],
    *,
    allow_extra: bool = True,
    check_metrics: bool = True,
    metric_tolerance: float = 1e-6,
) -> Dict[str, Any]:
    """Validate a unified run result and return a JSON-safe canonical copy."""

    if not isinstance(output, Mapping):
        raise ExperimentValidationError("output must be a mapping")
    missing = [field for field in REQUIRED_OUTPUT_FIELDS if field not in output]
    if missing:
        raise ExperimentValidationError(f"output is missing required fields: {', '.join(missing)}")
    if not allow_extra:
        allowed = set(REQUIRED_OUTPUT_FIELDS) | set(OPTIONAL_OUTPUT_FIELDS)
        extra = sorted(set(output.keys()) - allowed)
        if extra:
            raise ExperimentValidationError(f"output has unexpected fields: {', '.join(map(str, extra))}")

    canonical = copy.deepcopy(dict(output))
    for field in ("method", "dataset"):
        value = canonical[field]
        if not isinstance(value, str) or not value.strip():
            raise ExperimentValidationError(f"{field} must be a non-empty string")
    canonical["tasks"] = _strict_int(canonical["tasks"], "tasks", minimum=1)
    canonical["rank"] = _strict_int(canonical["rank"], "rank", minimum=1)
    canonical["seed"] = _strict_int(canonical["seed"], "seed", minimum=0)
    canonical["trainable_parameters"] = _strict_int(
        canonical["trainable_parameters"], "trainable_parameters", minimum=0
    )
    canonical["stored_parameters"] = _strict_int(
        canonical["stored_parameters"], "stored_parameters", minimum=0
    )

    completed_tasks = canonical.get("completed_tasks", canonical["tasks"])
    completed_tasks = _strict_int(completed_tasks, "completed_tasks", minimum=1)
    if completed_tasks > canonical["tasks"]:
        raise ExperimentValidationError("completed_tasks must not exceed tasks")
    if "completed_tasks" in canonical:
        canonical["completed_tasks"] = completed_tasks

    canonical["accuracy_matrix"] = normalize_accuracy_matrix(canonical["accuracy_matrix"])
    if len(canonical["accuracy_matrix"]) != completed_tasks:
        raise ExperimentValidationError(
            "accuracy_matrix row count must equal completed_tasks "
            f"({completed_tasks}), got {len(canonical['accuracy_matrix'])}"
        )

    expected_metrics = compute_metrics(canonical["accuracy_matrix"])
    tolerance = _finite_float(metric_tolerance, "metric_tolerance", nonnegative=True)
    for field in ("Acc", "AAA", "forgetting"):
        canonical[field] = _finite_float(canonical[field], field)
        if check_metrics and not math.isclose(
            canonical[field], expected_metrics[field], rel_tol=tolerance, abs_tol=tolerance
        ):
            raise ExperimentValidationError(
                f"{field}={canonical[field]} is inconsistent with accuracy_matrix "
                f"({expected_metrics[field]})"
            )
    if "flat_AAA" in canonical:
        canonical["flat_AAA"] = _finite_float(canonical["flat_AAA"], "flat_AAA")
        if check_metrics and not math.isclose(
            canonical["flat_AAA"],
            expected_metrics["flat_AAA"],
            rel_tol=tolerance,
            abs_tol=tolerance,
        ):
            raise ExperimentValidationError(
                f"flat_AAA={canonical['flat_AAA']} is inconsistent with "
                f"accuracy_matrix ({expected_metrics['flat_AAA']})"
            )
    else:
        # Backward-compatible enrichment for results produced before flat_AAA
        # became a persisted metric.
        canonical["flat_AAA"] = expected_metrics["flat_AAA"]

    canonical["raw_magnitude_trajectory"] = normalize_magnitude_trajectory(
        canonical["raw_magnitude_trajectory"],
        expected_tasks=completed_tasks,
        name="raw_magnitude_trajectory",
    )
    canonical["normalized_magnitude_trajectory"] = normalize_magnitude_trajectory(
        canonical["normalized_magnitude_trajectory"],
        expected_tasks=completed_tasks,
        name="normalized_magnitude_trajectory",
    )

    # This also rejects tensors, NaN/Inf leaves, and other values that cannot be
    # represented in the promised JSON output format.
    try:
        json.dumps(canonical, allow_nan=False, sort_keys=True)
    except (TypeError, ValueError) as exc:
        raise ExperimentValidationError(f"output is not finite JSON data: {exc}") from exc
    return canonical


def _atomic_write_text(path: os.PathLike[str] | str, text: str) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{destination.name}.", dir=str(destination.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, destination)
        try:
            directory_fd = os.open(str(destination.parent), os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except OSError:
            pass
    except Exception:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise
    return destination


def atomic_write_json(
    path: os.PathLike[str] | str,
    payload: Any,
    *,
    indent: Optional[int] = 2,
    sort_keys: bool = True,
) -> Path:
    """Atomically replace ``path`` with finite UTF-8 JSON."""

    try:
        text = json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=False,
            indent=indent,
            sort_keys=sort_keys,
        )
    except (TypeError, ValueError) as exc:
        raise ExperimentValidationError(f"payload is not finite JSON data: {exc}") from exc
    return _atomic_write_text(path, text + "\n")


def _csv_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (Mapping, list, tuple)):
        return json.dumps(value, allow_nan=False, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return value


def write_summary_csv(
    path: os.PathLike[str] | str,
    outputs: Mapping[str, Any] | Iterable[Mapping[str, Any]],
) -> Path:
    """Atomically write one or more validated run summaries to CSV."""

    if isinstance(outputs, Mapping):
        raw_records = [outputs]
    else:
        raw_records = list(outputs)
    if not raw_records:
        raise ExperimentValidationError("summary CSV requires at least one output")
    records = [validate_output_schema(record) for record in raw_records]
    extra_fields = sorted(
        set().union(*(set(record.keys()) for record in records)) - set(REQUIRED_OUTPUT_FIELDS)
    )
    fieldnames = list(REQUIRED_OUTPUT_FIELDS) + extra_fields
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, extrasaction="raise")
    writer.writeheader()
    for record in records:
        writer.writerow({field: _csv_cell(record.get(field)) for field in fieldnames})
    return _atomic_write_text(path, buffer.getvalue())


def write_accuracy_matrix_csv(path: os.PathLike[str] | str, matrix: Any) -> Path:
    """Write canonical ``A[t,i]`` rows; undefined future-task cells are blank."""

    canonical = normalize_accuracy_matrix(matrix)
    task_count = len(canonical)
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(["after_task"] + [f"task_{task_id}" for task_id in range(task_count)])
    for after_task, row in enumerate(canonical):
        writer.writerow([after_task] + row + [""] * (task_count - len(row)))
    return _atomic_write_text(path, buffer.getvalue())


def write_magnitude_csv(
    path: os.PathLike[str] | str,
    raw_trajectory: Any,
    normalized_trajectory: Any,
) -> Path:
    """Write total and per-module raw/normalized Frobenius norms."""

    raw = normalize_magnitude_trajectory(raw_trajectory, name="raw_magnitude_trajectory")
    normalized = normalize_magnitude_trajectory(
        normalized_trajectory,
        expected_tasks=len(raw),
        name="normalized_magnitude_trajectory",
    )
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(["task", "module", "raw_frobenius_norm", "normalized_frobenius_norm"])
    for task_id, (raw_snapshot, normalized_snapshot) in enumerate(zip(raw, normalized)):
        writer.writerow([task_id, "__total__", raw_snapshot["total"], normalized_snapshot["total"]])
        raw_modules = raw_snapshot["modules"]
        normalized_modules = normalized_snapshot["modules"]
        if set(raw_modules) != set(normalized_modules):
            raise ExperimentValidationError(
                f"raw and normalized module sets differ at task {task_id}: "
                f"{sorted(raw_modules)} != {sorted(normalized_modules)}"
            )
        for module_name in sorted(raw_modules):
            writer.writerow(
                [task_id, module_name, raw_modules[module_name], normalized_modules[module_name]]
            )
    return _atomic_write_text(path, buffer.getvalue())


def count_parameters_safely(model: Any, *, trainable_only: bool = False) -> int:
    """Count parameters without importing torch or touching parameter storage."""

    parameters = getattr(model, "parameters", None)
    if not callable(parameters):
        raise ExperimentValidationError("model must expose a callable parameters()")
    total = 0
    seen = set()
    for parameter in parameters():
        identity = id(parameter)
        if identity in seen:
            continue
        seen.add(identity)
        if trainable_only and not bool(getattr(parameter, "requires_grad", False)):
            continue
        numel = getattr(parameter, "numel", None)
        if not callable(numel):
            raise ExperimentValidationError("each parameter must expose numel()")
        count = _strict_int(numel(), "parameter.numel()", minimum=0)
        total += count
    return total


__all__ = [
    "OPTIONAL_OUTPUT_FIELDS",
    "REQUIRED_OUTPUT_FIELDS",
    "ExperimentValidationError",
    "accuracy_matrix_to_square",
    "atomic_write_json",
    "compute_acc",
    "compute_aaa",
    "compute_average_forgetting",
    "compute_flat_aaa",
    "compute_metrics",
    "count_parameters_safely",
    "normalize_accuracy_matrix",
    "normalize_magnitude_trajectory",
    "validate_output_schema",
    "write_accuracy_matrix_csv",
    "write_magnitude_csv",
    "write_summary_csv",
]
