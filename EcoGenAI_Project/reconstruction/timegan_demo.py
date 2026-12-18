"""Deterministic TimeGAN-shaped demonstration.

This module deliberately has no TensorFlow/PyTorch dependency.  It produces
illustrative estimates from visible working values only, while keeping the
same result structure as the real reconstruction engines.  It is an explicit
seam for future TimeGAN inference and must not be treated as a trained model.
"""

import random
import statistics

from .missing_data import MissingDataAnalysis
from .reconstruction_engine import ReconstructionObservation, ReconstructionResult
from .timegan_model import TimeGANModel  # Placeholder import; intentionally unused.


TIMEGAN_DEMO_METHOD = 'timegan_demo'


def _visible_values(analysis):
    return [item.value for item in analysis.observations if item.value is not None]


def _estimate(analysis, index, randomizer, scale):
    """Estimate one gap using only values visible in ``item.value``."""
    points = analysis.observations
    previous = next(
        (points[position].value for position in range(index - 1, -1, -1)
         if points[position].value is not None),
        None,
    )
    following = next(
        (points[position].value for position in range(index + 1, len(points))
         if points[position].value is not None),
        None,
    )
    seasonal = [
        item.value for item in points
        if item.value is not None
        and item.timestamp.month == points[index].timestamp.month
    ]
    visible = _visible_values(analysis)
    baseline = statistics.fmean(seasonal or visible)

    if previous is not None and following is not None:
        baseline = (previous + following) / 2
    elif previous is not None:
        baseline = previous
    elif following is not None:
        baseline = following

    # Seeded variation is intentionally small and reproducible; it is not a
    # learned latent-space sample or a claim of trained TimeGAN behavior.
    return baseline + randomizer.uniform(-scale, scale)


def reconstruct_with_timegan_demo(
    analysis: MissingDataAnalysis,
    *,
    random_seed: int = 20261107,
) -> ReconstructionResult:
    """Return illustrative TimeGAN-style estimates without hidden originals."""
    visible = _visible_values(analysis)
    if not visible:
        records = tuple(
            ReconstructionObservation(
                timestamp=item.timestamp,
                original_value=item.original_value,
                working_value=item.value,
                reconstructed_value=None,
                is_simulated_missing=item.is_simulated_missing,
                reconstruction_method=None,
                reconstruction_status='available' if item.value is not None else 'timegan_demo_unresolved',
            )
            for item in analysis.observations
        )
        return ReconstructionResult(
            observations=records,
            requested_method=TIMEGAN_DEMO_METHOD,
            reconstructed_count=0,
            unresolved_count=analysis.missing_count,
            diagnostic='TimeGAN demo mode has no visible observations to estimate from.',
        )

    scale = max(statistics.pstdev(visible) * 0.05, 1e-6)
    randomizer = random.Random(random_seed)
    records = []
    reconstructed_count = 0
    for index, item in enumerate(analysis.observations):
        if item.value is not None:
            records.append(
                ReconstructionObservation(
                    timestamp=item.timestamp,
                    original_value=item.original_value,
                    working_value=item.value,
                    reconstructed_value=None,
                    is_simulated_missing=item.is_simulated_missing,
                    reconstruction_method=None,
                    reconstruction_status='available',
                )
            )
            continue

        estimate = _estimate(analysis, index, randomizer, scale)
        records.append(
            ReconstructionObservation(
                timestamp=item.timestamp,
                original_value=item.original_value,
                working_value=None,
                reconstructed_value=estimate,
                is_simulated_missing=item.is_simulated_missing,
                reconstruction_method=TIMEGAN_DEMO_METHOD,
                reconstruction_status='reconstructed',
            )
        )
        reconstructed_count += 1

    return ReconstructionResult(
        observations=tuple(records),
        requested_method=TIMEGAN_DEMO_METHOD,
        reconstructed_count=reconstructed_count,
        unresolved_count=analysis.missing_count - reconstructed_count,
        diagnostic=(
            'TimeGAN (Generative AI — Demo Mode): illustrative seeded estimates only; '
            'live neural-model inference is not connected.'
        ),
    )
