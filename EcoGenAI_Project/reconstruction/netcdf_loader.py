"""Memory-efficient, read-only loading of a point time series from NetCDF files."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import xarray as xr


class DatasetLoadError(Exception):
    """Raised when source NetCDF data cannot be loaded safely."""


@dataclass(frozen=True)
class Observation:
    timestamp: datetime
    value: float | None


@dataclass(frozen=True)
class TimeSeries:
    dataset_name: str
    variable: str
    realization: int
    latitude: float
    longitude: float
    observations: tuple[Observation, ...]
    missing_count: int
    minimum: float | None
    maximum: float | None
    mean: float | None
    standard_deviation: float | None

    @property
    def start_time(self):
        return self.observations[0].timestamp

    @property
    def end_time(self):
        return self.observations[-1].timestamp

    @property
    def total_observations(self):
        return len(self.observations)


def _as_datetime(value) -> datetime:
    """Convert an xarray/numpy timestamp to a plain Python datetime."""
    try:
        return np.datetime64(value, 'us').astype(datetime)
    except (TypeError, ValueError, OverflowError) as exc:
        raise DatasetLoadError(f'Unsupported NetCDF timestamp: {value!r}.') from exc


def load_time_series(
    dataset_directory,
    *,
    variable: str,
    realization: int,
    latitude: float,
    longitude: float,
) -> TimeSeries:
    """Read matching files one at a time and return one exact-grid-point series."""
    directory = Path(dataset_directory)
    if not directory.is_dir():
        raise DatasetLoadError(f'Dataset directory is unavailable: {directory}')

    files = sorted(directory.glob(f'{variable}_*.nc'))
    if not files:
        raise DatasetLoadError(f'No NetCDF files were found for variable {variable}.')

    observations = []
    actual_latitude = None
    actual_longitude = None

    for file_path in files:
        try:
            with xr.open_dataset(file_path, engine='netcdf4') as dataset:
                if variable not in dataset.data_vars:
                    raise DatasetLoadError(
                        f'Expected variable {variable} is unavailable in {file_path.name}.'
                    )

                required_coordinates = {'time', 'lat', 'lon'}
                missing_coordinates = required_coordinates.difference(dataset.coords)
                if missing_coordinates:
                    names = ', '.join(sorted(missing_coordinates))
                    raise DatasetLoadError(
                        f'Required coordinates ({names}) are unavailable in {file_path.name}.'
                    )

                selection = {'lat': latitude, 'lon': longitude}
                if 'realization' in dataset[variable].dims:
                    selection['realization'] = realization
                elif realization != 1:
                    raise DatasetLoadError(
                        f'Realization {realization} is structurally unavailable in {file_path.name}.'
                    )

                try:
                    point = dataset[variable].sel(**selection)
                except (KeyError, ValueError) as exc:
                    raise DatasetLoadError(
                        f'The selected realization or coordinates are unavailable in {file_path.name}.'
                    ) from exc

                actual_latitude = float(point['lat'].item())
                actual_longitude = float(point['lon'].item())
                times = np.atleast_1d(point['time'].values)
                values = np.atleast_1d(point.values)

                if times.size != values.size:
                    raise DatasetLoadError(f'Unexpected time/value shape in {file_path.name}.')

                for timestamp, raw_value in zip(times, values, strict=True):
                    value = float(raw_value)
                    observations.append(
                        Observation(
                            timestamp=_as_datetime(timestamp),
                            value=None if np.isnan(value) else value,
                        )
                    )
        except DatasetLoadError:
            raise
        except (OSError, ValueError, RuntimeError) as exc:
            raise DatasetLoadError(f'Could not read {file_path.name}: {exc}') from exc

    observations.sort(key=lambda item: item.timestamp)
    timestamps = [item.timestamp for item in observations]
    if len(timestamps) != len(set(timestamps)):
        raise DatasetLoadError('Duplicate timestamps were found in the selected NetCDF series.')

    valid_values = np.asarray(
        [item.value for item in observations if item.value is not None],
        dtype=float,
    )
    missing_count = len(observations) - valid_values.size

    return TimeSeries(
        dataset_name='Copernicus ERA5 Drought Indices (regional subset)',
        variable=variable,
        realization=realization,
        latitude=actual_latitude,
        longitude=actual_longitude,
        observations=tuple(observations),
        missing_count=int(missing_count),
        minimum=float(valid_values.min()) if valid_values.size else None,
        maximum=float(valid_values.max()) if valid_values.size else None,
        mean=float(valid_values.mean()) if valid_values.size else None,
        standard_deviation=float(valid_values.std()) if valid_values.size else None,
    )
