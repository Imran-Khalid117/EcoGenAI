"""Reusable statistical reconstruction for an in-memory temporal series.

Estimators operate only on timestamps and working values. Hidden originals are copied
into provenance records after estimation and are exposed only to the evaluator.
"""

from dataclasses import dataclass
from datetime import datetime
import math

from .missing_data import MissingDataAnalysis


LINEAR = 'linear'
SEASONAL = 'seasonal'


@dataclass(frozen=True)
class WorkingObservation:
    timestamp: datetime
    value: float | None


@dataclass(frozen=True)
class ReconstructionObservation:
    timestamp: datetime
    original_value: float | None
    working_value: float | None
    reconstructed_value: float | None
    is_simulated_missing: bool
    reconstruction_method: str | None
    reconstruction_status: str

    @property
    def completed_value(self):
        if self.working_value is not None:
            return self.working_value
        return self.reconstructed_value


@dataclass(frozen=True)
class ReconstructionResult:
    observations: tuple[ReconstructionObservation, ...]
    requested_method: str
    reconstructed_count: int
    unresolved_count: int
    diagnostic: str | None = None
    hidden_states: int | None = None


@dataclass(frozen=True)
class AccuracyMetrics:
    mae: float | None
    rmse: float | None
    evaluated_count: int


def _linear_estimate(points, missing_index):
    previous = next(
        (points[index] for index in range(missing_index - 1, -1, -1) if points[index].value is not None),
        None,
    )
    following = next(
        (points[index] for index in range(missing_index + 1, len(points)) if points[index].value is not None),
        None,
    )
    if previous is None or following is None:
        return None

    full_span = (following.timestamp - previous.timestamp).total_seconds()
    if full_span <= 0:
        return None
    elapsed = (points[missing_index].timestamp - previous.timestamp).total_seconds()
    weight = elapsed / full_span
    return previous.value + (following.value - previous.value) * weight


def _seasonal_estimate(points, missing_index):
    month = points[missing_index].timestamp.month
    evidence = [
        point.value
        for point in points
        if point.value is not None and point.timestamp.month == month
    ]
    # Two other years are the minimum used here to avoid a one-value "seasonal" estimate.
    if len(evidence) < 2:
        return None
    return sum(evidence) / len(evidence)


def reconstruct_missing_data(
    analysis: MissingDataAnalysis,
    *,
    method: str,
) -> ReconstructionResult:
    """Reconstruct missing working values without reading hidden original values."""
    if method not in {LINEAR, SEASONAL}:
        raise ValueError('Unknown reconstruction method.')

    points = tuple(
        WorkingObservation(timestamp=item.timestamp, value=item.value)
        for item in analysis.observations
    )
    estimates = {}

    for index, point in enumerate(points):
        if point.value is not None:
            continue

        estimate = None
        used_method = None
        if method == SEASONAL:
            estimate = _seasonal_estimate(points, index)
            if estimate is not None:
                used_method = SEASONAL
            else:
                estimate = _linear_estimate(points, index)
                if estimate is not None:
                    used_method = 'linear_fallback'
        else:
            estimate = _linear_estimate(points, index)
            if estimate is not None:
                used_method = LINEAR

        estimates[index] = (estimate, used_method)

    records = []
    reconstructed_count = 0
    unresolved_count = 0
    for index, source in enumerate(analysis.observations):
        if source.value is not None:
            records.append(
                ReconstructionObservation(
                    timestamp=source.timestamp,
                    original_value=source.original_value,
                    working_value=source.value,
                    reconstructed_value=None,
                    is_simulated_missing=source.is_simulated_missing,
                    reconstruction_method=None,
                    reconstruction_status='available',
                )
            )
            continue

        estimate, used_method = estimates[index]
        if estimate is None:
            unresolved_count += 1
            status = 'unresolved_boundary' if method == LINEAR else 'unresolved'
        else:
            reconstructed_count += 1
            status = 'reconstructed'
        records.append(
            ReconstructionObservation(
                timestamp=source.timestamp,
                original_value=source.original_value,
                working_value=None,
                reconstructed_value=estimate,
                is_simulated_missing=source.is_simulated_missing,
                reconstruction_method=used_method,
                reconstruction_status=status,
            )
        )

    return ReconstructionResult(
        observations=tuple(records),
        requested_method=method,
        reconstructed_count=reconstructed_count,
        unresolved_count=unresolved_count,
    )


def evaluate_reconstruction(result: ReconstructionResult) -> AccuracyMetrics:
    """Evaluate only deliberately masked positions that received an estimate."""
    errors = [
        item.reconstructed_value - item.original_value
        for item in result.observations
        if item.is_simulated_missing
        and item.reconstructed_value is not None
        and item.original_value is not None
    ]
    if not errors:
        return AccuracyMetrics(mae=None, rmse=None, evaluated_count=0)
    return AccuracyMetrics(
        mae=sum(abs(error) for error in errors) / len(errors),
        rmse=math.sqrt(sum(error ** 2 for error in errors) / len(errors)),
        evaluated_count=len(errors),
    )
