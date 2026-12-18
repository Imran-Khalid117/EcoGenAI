"""Repeated-mask benchmark for EcoGenAI reconstruction methods."""

from collections import defaultdict
from dataclasses import asdict, dataclass
import csv
from pathlib import Path
import statistics

from .hmm_engine import reconstruct_with_hmm
from .missing_data import MissingDataAnalysis, simulate_missing_data
from .reconstruction_engine import evaluate_reconstruction, reconstruct_missing_data


@dataclass(frozen=True)
class BenchmarkScenario:
    key: str
    label: str
    mode: str
    missing_percentage: int
    gap_length: int


SCENARIOS = (
    BenchmarkScenario('random_10', 'Random 10%', 'random', 10, 3),
    BenchmarkScenario('random_20', 'Random 20%', 'random', 20, 3),
    BenchmarkScenario('consecutive_6', 'Consecutive 6 months', 'consecutive', 10, 6),
    BenchmarkScenario('consecutive_12', 'Consecutive 12 months', 'consecutive', 10, 12),
)

METHODS = ('linear', 'seasonal', 'hmm')
METHOD_LABELS = {'linear': 'Linear', 'seasonal': 'Seasonal', 'hmm': 'Gaussian HMM'}


@dataclass(frozen=True)
class BenchmarkRecord:
    scenario: str
    scenario_label: str
    seed: int
    method: str
    method_label: str
    missing_count: int
    mask_indices: str
    gap_start_index: int | None
    mae: float | None
    rmse: float | None
    evaluated_count: int
    reconstructed_count: int
    unresolved_count: int
    coverage_percentage: float
    model_failed: bool
    diagnostic: str


def _mask_indices(simulation):
    return tuple(
        index
        for index, item in enumerate(simulation.analysis.observations)
        if item.is_simulated_missing
    )


def _consecutive_seeds(analysis, scenario, count):
    """Choose deterministic seeds for evenly spread gaps, including both boundaries."""
    maximum_start = analysis.total_expected - scenario.gap_length
    target_starts = tuple(
        dict.fromkeys(round(index * maximum_start / (count - 1)) for index in range(count))
    )
    if len(target_starts) != count:
        raise RuntimeError(f'Could not define {count} distinct gap positions for {scenario.label}.')
    seeds_by_start = {}
    candidate = 1
    while not all(start in seeds_by_start for start in target_starts) and candidate <= 100_000:
        simulation = simulate_missing_data(
            analysis,
            mode=scenario.mode,
            missing_percentage=scenario.missing_percentage,
            gap_length=scenario.gap_length,
            seed=candidate,
        )
        indices = _mask_indices(simulation)
        if indices:
            seeds_by_start.setdefault(indices[0], candidate)
        candidate += 1

    if not all(start in seeds_by_start for start in target_starts):
        raise RuntimeError(f'Could not generate {count} distinct masks for {scenario.label}.')
    return tuple(seeds_by_start[start] for start in target_starts)


def scenario_seeds(analysis, scenario, count=20):
    if scenario.mode == 'consecutive':
        return _consecutive_seeds(analysis, scenario, count)
    return tuple(range(1001, 1001 + count))


def _run_method(analysis, method, *, seed, hmm_states):
    if method == 'hmm':
        return reconstruct_with_hmm(
            analysis,
            n_states=hmm_states,
            random_seed=seed,
        )
    return reconstruct_missing_data(analysis, method=method)


def run_benchmark(analysis: MissingDataAnalysis, *, seeds_per_scenario=20, hmm_states=2):
    """Run every method on the same deterministic mask for each scenario/seed."""
    records = []
    for scenario in SCENARIOS:
        for seed in scenario_seeds(analysis, scenario, seeds_per_scenario):
            simulation = simulate_missing_data(
                analysis,
                mode=scenario.mode,
                missing_percentage=scenario.missing_percentage,
                gap_length=scenario.gap_length,
                seed=seed,
            )
            indices = _mask_indices(simulation)
            expected_working = tuple(item.value for item in simulation.analysis.observations)

            for method in METHODS:
                result = _run_method(
                    simulation.analysis,
                    method,
                    seed=seed,
                    hmm_states=hmm_states,
                )
                actual_working = tuple(item.working_value for item in result.observations)
                if actual_working != expected_working:
                    raise RuntimeError('A reconstruction method changed the shared working mask.')

                metrics = evaluate_reconstruction(result)
                coverage = (
                    result.reconstructed_count / simulation.analysis.missing_count * 100
                    if simulation.analysis.missing_count else 0.0
                )
                model_failed = result.reconstructed_count == 0 and result.unresolved_count > 0
                records.append(
                    BenchmarkRecord(
                        scenario=scenario.key,
                        scenario_label=scenario.label,
                        seed=seed,
                        method=method,
                        method_label=METHOD_LABELS[method],
                        missing_count=simulation.analysis.missing_count,
                        mask_indices=';'.join(str(index) for index in indices),
                        gap_start_index=indices[0] if scenario.mode == 'consecutive' else None,
                        mae=metrics.mae,
                        rmse=metrics.rmse,
                        evaluated_count=metrics.evaluated_count,
                        reconstructed_count=result.reconstructed_count,
                        unresolved_count=result.unresolved_count,
                        coverage_percentage=coverage,
                        model_failed=model_failed,
                        diagnostic=result.diagnostic or '',
                    )
                )
    return tuple(records)


def _mean(values):
    return statistics.fmean(values) if values else None


def _median(values):
    return statistics.median(values) if values else None


def _std(values):
    return statistics.pstdev(values) if len(values) > 1 else (0.0 if values else None)


def aggregate_results(records):
    grouped = defaultdict(list)
    for record in records:
        grouped[(record.scenario, record.scenario_label, record.method, record.method_label)].append(record)

    summaries = []
    for (scenario, scenario_label, method, method_label), group in grouped.items():
        maes = [item.mae for item in group if item.mae is not None]
        rmses = [item.rmse for item in group if item.rmse is not None]
        summaries.append(
            {
                'scenario': scenario,
                'scenario_label': scenario_label,
                'method': method,
                'method_label': method_label,
                'total_runs': len(group),
                'metric_runs': len(maes),
                'mean_mae': _mean(maes),
                'std_mae': _std(maes),
                'median_mae': _median(maes),
                'mean_rmse': _mean(rmses),
                'std_rmse': _std(rmses),
                'median_rmse': _median(rmses),
                'mean_coverage': _mean([item.coverage_percentage for item in group]),
                'successful_runs': sum(not item.model_failed for item in group),
                'failed_runs': sum(item.model_failed for item in group),
                'runs_with_unresolved': sum(item.unresolved_count > 0 for item in group),
                'total_unresolved': sum(item.unresolved_count for item in group),
            }
        )
    return tuple(sorted(summaries, key=lambda item: (item['scenario'], METHODS.index(item['method']))))


def paired_comparisons(records):
    by_run = defaultdict(dict)
    for record in records:
        by_run[(record.scenario, record.scenario_label, record.seed)][record.method] = record

    grouped = defaultdict(list)
    for (scenario, label, _seed), methods in by_run.items():
        for baseline in ('linear', 'seasonal'):
            if 'hmm' in methods and baseline in methods:
                grouped[(scenario, label, baseline)].append((methods['hmm'], methods[baseline]))

    summaries = []
    for (scenario, label, baseline), pairs in grouped.items():
        metric_pairs = [
            (hmm, base)
            for hmm, base in pairs
            if hmm.mae is not None and base.mae is not None
        ]
        mae_differences = [hmm.mae - base.mae for hmm, base in metric_pairs]
        rmse_differences = [hmm.rmse - base.rmse for hmm, base in metric_pairs]
        summaries.append(
            {
                'scenario': scenario,
                'scenario_label': label,
                'baseline': baseline,
                'baseline_label': METHOD_LABELS[baseline],
                'total_paired_runs': len(pairs),
                'metric_paired_runs': len(metric_pairs),
                'mean_mae_difference_hmm_minus_baseline': _mean(mae_differences),
                'median_mae_difference_hmm_minus_baseline': _median(mae_differences),
                'mean_rmse_difference_hmm_minus_baseline': _mean(rmse_differences),
                'median_rmse_difference_hmm_minus_baseline': _median(rmse_differences),
                'mean_coverage_difference_hmm_minus_baseline': _mean(
                    [hmm.coverage_percentage - base.coverage_percentage for hmm, base in pairs]
                ),
                'hmm_lower_mae_runs': sum(value < 0 for value in mae_differences),
                'hmm_lower_rmse_runs': sum(value < 0 for value in rmse_differences),
                'hmm_failed_runs': sum(hmm.model_failed for hmm, _base in pairs),
                'baseline_failed_runs': sum(base.model_failed for _hmm, base in pairs),
            }
        )
    return tuple(sorted(summaries, key=lambda item: (item['scenario'], item['baseline'])))


def _write_csv(path, rows):
    rows = tuple(rows)
    if not rows:
        return
    first = asdict(rows[0]) if hasattr(rows[0], '__dataclass_fields__') else rows[0]
    fieldnames = list(first)
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row) if hasattr(row, '__dataclass_fields__') else row)


def save_results(output_directory, records, aggregates, paired):
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    paths = {
        'detailed': output / 'detailed_results.csv',
        'aggregate': output / 'aggregate_summary.csv',
        'paired': output / 'paired_comparisons.csv',
    }
    _write_csv(paths['detailed'], records)
    _write_csv(paths['aggregate'], aggregates)
    _write_csv(paths['paired'], paired)
    return paths
