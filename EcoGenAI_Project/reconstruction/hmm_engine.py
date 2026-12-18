"""Missing-aware Gaussian HMM reconstruction for short monthly series.

The model is fitted only on contiguous fully observed segments, supplied to
``hmmlearn`` with explicit sequence lengths. Missing months are therefore not
compressed into false one-step transitions. Inference uses a custom scaled
forward-backward pass over the complete timeline; missing positions receive a
neutral emission likelihood and are estimated from posterior state weights.
"""

from dataclasses import dataclass
import warnings

from hmmlearn.hmm import GaussianHMM
import numpy as np

from .missing_data import MissingDataAnalysis
from .reconstruction_engine import ReconstructionObservation, ReconstructionResult, WorkingObservation


HMM_METHOD = 'hmm'


class HMMFitError(Exception):
    """Raised when a reliable HMM cannot be fitted or evaluated."""


@dataclass(frozen=True)
class FittedHMM:
    start_probability: np.ndarray
    transition_matrix: np.ndarray
    means: np.ndarray
    variances: np.ndarray


def _observed_segments(points):
    segments = []
    current = []
    for point in points:
        if point.value is None or not np.isfinite(point.value):
            if current:
                segments.append(current)
                current = []
        else:
            current.append(float(point.value))
    if current:
        segments.append(current)
    return segments


def _fit_hmm(points, *, n_states, random_seed):
    if n_states not in {2, 3}:
        raise HMMFitError('Gaussian HMM supports only 2 or 3 hidden states.')

    segments = _observed_segments(points)
    values = [value for segment in segments for value in segment]
    minimum_observations = max(12, n_states * 5)
    if len(values) < minimum_observations:
        raise HMMFitError(
            f'Gaussian HMM needs at least {minimum_observations} finite observations; '
            f'only {len(values)} are available.'
        )
    if sum(max(0, len(segment) - 1) for segment in segments) < n_states * 2:
        raise HMMFitError('Too few within-segment transitions are available for HMM fitting.')

    variance = float(np.var(values))
    if not np.isfinite(variance) or variance < 1e-8:
        raise HMMFitError('Observed values have insufficient variance for Gaussian HMM fitting.')

    training = np.asarray(values, dtype=float).reshape(-1, 1)
    lengths = [len(segment) for segment in segments]
    model = GaussianHMM(
        n_components=n_states,
        covariance_type='diag',
        min_covar=max(1e-4, variance * 1e-4),
        n_iter=150,
        tol=1e-4,
        random_state=random_seed,
        implementation='scaling',
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            model.fit(training, lengths=lengths)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        raise HMMFitError(f'Gaussian HMM fitting failed: {exc}') from exc

    if not model.monitor_.converged:
        raise HMMFitError('Gaussian HMM did not converge within the iteration limit.')

    start = np.asarray(model.startprob_, dtype=float)
    transition = np.asarray(model.transmat_, dtype=float)
    means = np.asarray(model.means_, dtype=float).reshape(n_states)
    variances = np.asarray(model.covars_, dtype=float).reshape(n_states, -1)[:, 0]
    if not all(np.all(np.isfinite(item)) for item in (start, transition, means, variances)):
        raise HMMFitError('Gaussian HMM produced non-finite parameters.')
    if np.any(variances <= 0):
        raise HMMFitError('Gaussian HMM produced a degenerate emission variance.')

    floor = max(1e-4, variance * 1e-4)
    variances = np.maximum(variances, floor)
    start = np.maximum(start, 1e-12)
    start /= start.sum()
    transition = np.maximum(transition, 1e-12)
    transition /= transition.sum(axis=1, keepdims=True)
    return FittedHMM(start, transition, means, variances)


def _emission_likelihoods(points, model):
    likelihoods = np.ones((len(points), len(model.means)), dtype=float)
    normalizers = np.sqrt(2 * np.pi * model.variances)
    for index, point in enumerate(points):
        if point.value is None:
            continue
        exponent = -0.5 * ((point.value - model.means) ** 2) / model.variances
        likelihoods[index] = np.maximum(np.exp(exponent) / normalizers, 1e-300)
    return likelihoods


def _forward_backward(points, model):
    emissions = _emission_likelihoods(points, model)
    count = len(points)
    states = len(model.means)
    alpha = np.zeros((count, states), dtype=float)
    beta = np.ones((count, states), dtype=float)

    alpha[0] = model.start_probability * emissions[0]
    scale = alpha[0].sum()
    if not np.isfinite(scale) or scale <= 0:
        raise HMMFitError('HMM forward inference became numerically unstable.')
    alpha[0] /= scale
    for index in range(1, count):
        alpha[index] = (alpha[index - 1] @ model.transition_matrix) * emissions[index]
        scale = alpha[index].sum()
        if not np.isfinite(scale) or scale <= 0:
            raise HMMFitError('HMM forward inference became numerically unstable.')
        alpha[index] /= scale

    for index in range(count - 2, -1, -1):
        beta[index] = model.transition_matrix @ (emissions[index + 1] * beta[index + 1])
        scale = beta[index].sum()
        if not np.isfinite(scale) or scale <= 0:
            raise HMMFitError('HMM backward inference became numerically unstable.')
        beta[index] /= scale

    posterior = alpha * beta
    totals = posterior.sum(axis=1, keepdims=True)
    if np.any(~np.isfinite(totals)) or np.any(totals <= 0):
        raise HMMFitError('HMM state posterior is invalid.')
    return posterior / totals


def _failure_result(analysis, message, n_states):
    records = tuple(
        ReconstructionObservation(
            timestamp=item.timestamp,
            original_value=item.original_value,
            working_value=item.value,
            reconstructed_value=None,
            is_simulated_missing=item.is_simulated_missing,
            reconstruction_method=None,
            reconstruction_status='available' if item.value is not None else 'hmm_unresolved',
        )
        for item in analysis.observations
    )
    return ReconstructionResult(
        observations=records,
        requested_method=HMM_METHOD,
        reconstructed_count=0,
        unresolved_count=analysis.missing_count,
        diagnostic=message,
        hidden_states=n_states,
    )


def reconstruct_with_hmm(
    analysis: MissingDataAnalysis,
    *,
    n_states: int = 2,
    random_seed: int = 20261107,
) -> ReconstructionResult:
    """Fit on permitted observations and infer gaps over the full timeline."""
    if not analysis.observations:
        return _failure_result(analysis, 'The time series is empty.', n_states)
    points = tuple(
        WorkingObservation(timestamp=item.timestamp, value=item.value)
        for item in analysis.observations
    )
    try:
        model = _fit_hmm(points, n_states=n_states, random_seed=random_seed)
        posterior = _forward_backward(points, model)
    except HMMFitError as exc:
        return _failure_result(analysis, str(exc), n_states)

    records = []
    reconstructed = 0
    for index, item in enumerate(analysis.observations):
        estimate = None
        status = 'available'
        method = None
        if item.value is None:
            estimate = float(posterior[index] @ model.means)
            if not np.isfinite(estimate):
                estimate = None
                status = 'hmm_unresolved'
            else:
                reconstructed += 1
                status = 'reconstructed'
                method = HMM_METHOD
        records.append(
            ReconstructionObservation(
                timestamp=item.timestamp,
                original_value=item.original_value,
                working_value=item.value,
                reconstructed_value=estimate,
                is_simulated_missing=item.is_simulated_missing,
                reconstruction_method=method,
                reconstruction_status=status,
            )
        )

    unresolved = analysis.missing_count - reconstructed
    diagnostic = (
        f'Gaussian HMM fitted with {n_states} states using only contiguous observed '
        f'segments; {len(_observed_segments(points))} segment(s) supplied to training.'
    )
    return ReconstructionResult(
        observations=tuple(records),
        requested_method=HMM_METHOD,
        reconstructed_count=reconstructed,
        unresolved_count=unresolved,
        diagnostic=diagnostic,
        hidden_states=n_states,
    )
