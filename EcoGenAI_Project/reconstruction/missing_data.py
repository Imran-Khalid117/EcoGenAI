"""Detection and reproducible, in-memory simulation of missing observations."""

from dataclasses import dataclass, replace
from datetime import datetime
import math
import random

from .netcdf_loader import TimeSeries


@dataclass(frozen=True)
class AnalyzedObservation:
    timestamp: datetime
    value: float | None
    original_value: float | None
    is_simulated_missing: bool = False
    is_missing_timestamp: bool = False

    @property
    def is_missing(self):
        return self.value is None


@dataclass(frozen=True)
class MissingPeriod:
    start: datetime
    end: datetime
    length: int


@dataclass(frozen=True)
class MissingDataAnalysis:
    observations: tuple[AnalyzedObservation, ...]
    total_expected: int
    available_count: int
    missing_count: int
    missing_percentage: float
    missing_timestamp_count: int
    missing_periods: tuple[MissingPeriod, ...]

    @property
    def longest_missing_period(self):
        return max((period.length for period in self.missing_periods), default=0)


@dataclass(frozen=True)
class SimulationResult:
    analysis: MissingDataAnalysis
    mode: str
    requested_percentage: int | None = None
    requested_gap_length: int | None = None
    seed: int = 20261107


def _next_month(timestamp: datetime) -> datetime:
    if timestamp.month == 12:
        return timestamp.replace(year=timestamp.year + 1, month=1)
    return timestamp.replace(month=timestamp.month + 1)


def _expected_timestamps(start: datetime, end: datetime):
    current = start
    while current <= end:
        yield current
        current = _next_month(current)


def _missing_periods(observations):
    periods = []
    start = None
    end = None
    length = 0

    for observation in observations:
        if observation.is_missing:
            start = start or observation.timestamp
            end = observation.timestamp
            length += 1
        elif start is not None:
            periods.append(MissingPeriod(start=start, end=end, length=length))
            start = None
            end = None
            length = 0

    if start is not None:
        periods.append(MissingPeriod(start=start, end=end, length=length))
    return tuple(periods)


def _summarize(observations) -> MissingDataAnalysis:
    observations = tuple(observations)
    missing_count = sum(item.is_missing for item in observations)
    total_expected = len(observations)
    return MissingDataAnalysis(
        observations=observations,
        total_expected=total_expected,
        available_count=total_expected - missing_count,
        missing_count=missing_count,
        missing_percentage=(missing_count / total_expected * 100) if total_expected else 0.0,
        missing_timestamp_count=sum(item.is_missing_timestamp for item in observations),
        missing_periods=_missing_periods(observations),
    )


def analyze_missing_data(series: TimeSeries) -> MissingDataAnalysis:
    """Detect null values and absent monthly timestamps in a selected series."""
    if not series.observations:
        return _summarize(())

    by_timestamp = {item.timestamp: item for item in series.observations}
    observations = []
    for timestamp in _expected_timestamps(series.start_time, series.end_time):
        source = by_timestamp.get(timestamp)
        if source is None:
            observations.append(
                AnalyzedObservation(
                    timestamp=timestamp,
                    value=None,
                    original_value=None,
                    is_missing_timestamp=True,
                )
            )
        else:
            value = source.value
            if value is not None and isinstance(value, float) and math.isnan(value):
                value = None
            observations.append(
                AnalyzedObservation(
                    timestamp=timestamp,
                    value=value,
                    original_value=value,
                )
            )
    return _summarize(observations)


def simulate_missing_data(
    analysis: MissingDataAnalysis,
    *,
    mode: str,
    missing_percentage: int,
    gap_length: int,
    seed: int = 20261107,
) -> SimulationResult:
    """Return a simulated copy; the supplied analysis and source series stay unchanged."""
    observations = list(analysis.observations)
    available_indices = [
        index for index, item in enumerate(observations) if not item.is_missing
    ]
    randomizer = random.Random(
        f'{seed}:{mode}:{missing_percentage}:{gap_length}:{analysis.total_expected}'
    )

    if mode == 'random':
        target_count = round(analysis.total_expected * missing_percentage / 100)
        target_count = min(target_count, len(available_indices))
        selected_indices = randomizer.sample(available_indices, target_count)
        requested_percentage = missing_percentage
        requested_gap_length = None
    elif mode == 'consecutive':
        if gap_length > analysis.total_expected:
            raise ValueError('The consecutive gap is longer than the time series.')
        starts = [
            start
            for start in range(analysis.total_expected - gap_length + 1)
            if all(not observations[index].is_missing for index in range(start, start + gap_length))
        ]
        if not starts:
            raise ValueError('No fully observed period can contain the selected consecutive gap.')
        start = randomizer.choice(starts)
        selected_indices = range(start, start + gap_length)
        requested_percentage = None
        requested_gap_length = gap_length
    else:
        raise ValueError('Unknown missing-data simulation mode.')

    for index in selected_indices:
        observations[index] = replace(
            observations[index],
            value=None,
            is_simulated_missing=True,
        )

    return SimulationResult(
        analysis=_summarize(observations),
        mode=mode,
        requested_percentage=requested_percentage,
        requested_gap_length=requested_gap_length,
        seed=seed,
    )
