from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from reconstruction.benchmark import (
    aggregate_results,
    paired_comparisons,
    run_benchmark,
    save_results,
)
from reconstruction.missing_data import analyze_missing_data
from reconstruction.netcdf_loader import DatasetLoadError, load_time_series


def _number(value):
    return '—' if value is None else f'{value:.4f}'


class Command(BaseCommand):
    help = 'Run deterministic repeated-mask reconstruction benchmarks.'

    def handle(self, *args, **options):
        try:
            series = load_time_series(
                settings.NETCDF_DATASET_DIR,
                variable='SPEI1',
                realization=1,
                latitude=31.50,
                longitude=72.00,
            )
        except DatasetLoadError as exc:
            raise CommandError(str(exc)) from exc

        analysis = analyze_missing_data(series)
        self.stdout.write('Running 80 deterministic masks × 3 methods (240 evaluations)...')
        records = run_benchmark(analysis, seeds_per_scenario=20, hmm_states=2)
        aggregates = aggregate_results(records)
        paired = paired_comparisons(records)
        paths = save_results(settings.BASE_DIR / 'benchmark_outputs', records, aggregates, paired)

        self.stdout.write('\nAggregate results')
        self.stdout.write(
            f"{'Scenario':<23} {'Method':<13} {'MAE mean±SD':<20} {'RMSE mean±SD':<20} "
            f"{'Coverage':>9} {'Success':>9} {'Failed':>7} {'Unres runs':>11}"
        )
        for item in aggregates:
            mae = f"{_number(item['mean_mae'])}±{_number(item['std_mae'])}"
            rmse = f"{_number(item['mean_rmse'])}±{_number(item['std_rmse'])}"
            self.stdout.write(
                f"{item['scenario_label']:<23} {item['method_label']:<13} {mae:<20} {rmse:<20} "
                f"{item['mean_coverage']:>8.1f}% {item['successful_runs']:>9} "
                f"{item['failed_runs']:>7} {item['runs_with_unresolved']:>11}"
            )

        self.stdout.write('\nPaired differences (HMM − baseline; negative error favors HMM)')
        self.stdout.write(
            f"{'Scenario':<23} {'Baseline':<10} {'ΔMAE mean':>11} {'ΔRMSE mean':>12} "
            f"{'ΔCoverage':>11} {'HMM lower MAE':>14}"
        )
        for item in paired:
            self.stdout.write(
                f"{item['scenario_label']:<23} {item['baseline_label']:<10} "
                f"{_number(item['mean_mae_difference_hmm_minus_baseline']):>11} "
                f"{_number(item['mean_rmse_difference_hmm_minus_baseline']):>12} "
                f"{_number(item['mean_coverage_difference_hmm_minus_baseline']):>10}% "
                f"{item['hmm_lower_mae_runs']:>5}/{item['metric_paired_runs']:<8}"
            )

        self.stdout.write('\nCSV outputs:')
        for label, path in paths.items():
            self.stdout.write(f'  {label}: {path}')
