from django.conf import settings
from django.shortcuts import render

from .forms import MissingDataSimulationForm, ReconstructionForm
from .hmm_engine import reconstruct_with_hmm
from .missing_data import analyze_missing_data, simulate_missing_data
from .netcdf_loader import DatasetLoadError, load_time_series
from .reconstruction_engine import evaluate_reconstruction, reconstruct_missing_data
from .timegan_demo import reconstruct_with_timegan_demo


METHOD_LABELS = {
    'linear': 'Linear',
    'seasonal': 'Seasonal',
    'hmm': 'Gaussian HMM',
    'timegan_demo': 'TimeGAN (Generative AI — Demo Mode)',
}


def _reconstruct(analysis, method, *, hmm_states, seed):
    if method == 'hmm':
        return reconstruct_with_hmm(
            analysis,
            n_states=hmm_states,
            random_seed=seed,
        )
    if method == 'timegan_demo':
        return reconstruct_with_timegan_demo(analysis, random_seed=seed)
    return reconstruct_missing_data(analysis, method=method)


def dataset_explorer(request):
    try:
        series = load_time_series(
            settings.NETCDF_DATASET_DIR,
            variable='SPEI1',
            realization=1,
            latitude=31.50,
            longitude=72.00,
        )
    except DatasetLoadError as exc:
        return render(
            request,
            'reconstruction/dataset_explorer.html',
            {'error_message': str(exc)},
            status=500,
        )

    original_analysis = analyze_missing_data(series)
    simulation = None
    simulation_error = None
    reconstruction = None
    metrics = None
    reconstruction_form = None
    comparison = None
    comparison_chart_data = None

    action = request.POST.get('action') if request.method == 'POST' else None
    if action == 'simulate':
        form = MissingDataSimulationForm(request.POST)
        if form.is_valid():
            try:
                simulation = simulate_missing_data(
                    original_analysis,
                    mode=form.cleaned_data['mode'],
                    missing_percentage=form.cleaned_data['missing_percentage'],
                    gap_length=form.cleaned_data['gap_length'],
                )
            except ValueError as exc:
                simulation_error = str(exc)
    elif action in {'reconstruct', 'compare'}:
        reconstruction_form = ReconstructionForm(request.POST)
        if reconstruction_form.is_valid():
            cleaned = reconstruction_form.cleaned_data
            try:
                simulation = simulate_missing_data(
                    original_analysis,
                    mode=cleaned['mode'],
                    missing_percentage=cleaned['missing_percentage'],
                    gap_length=cleaned['gap_length'],
                    seed=cleaned['seed'],
                )
                if simulation.analysis.missing_count:
                    results = {}
                    methods = (
                        ('linear', 'seasonal', 'hmm', 'timegan_demo')
                        if action == 'compare'
                        else (cleaned['reconstruction_method'],)
                    )
                    for method in methods:
                        results[method] = _reconstruct(
                            simulation.analysis,
                            method,
                            hmm_states=cleaned['hmm_states'],
                            seed=cleaned['seed'],
                        )
                    reconstruction = results[cleaned['reconstruction_method']]
                    metrics = evaluate_reconstruction(reconstruction)

                    if action == 'compare':
                        comparison = []
                        for method in ('linear', 'seasonal', 'hmm', 'timegan_demo'):
                            result = results[method]
                            method_metrics = evaluate_reconstruction(result)
                            coverage = (
                                result.reconstructed_count
                                / simulation.analysis.missing_count
                                * 100
                            )
                            comparison.append(
                                {
                                    'key': method,
                                    'label': METHOD_LABELS[method],
                                    'result': result,
                                    'metrics': method_metrics,
                                    'coverage': coverage,
                                    'failed': result.reconstructed_count == 0 and result.unresolved_count > 0,
                                }
                            )
                        comparison_chart_data = {
                            'labels': [
                                item.timestamp.strftime('%Y-%m-%dT%H:%M:%S')
                                for item in simulation.analysis.observations
                            ],
                            'original': [item.original_value for item in simulation.analysis.observations],
                            'masked': [item.value for item in simulation.analysis.observations],
                            **{
                                method: [item.completed_value for item in results[method].observations]
                                for method in ('linear', 'seasonal', 'hmm', 'timegan_demo')
                            },
                        }
            except ValueError as exc:
                simulation_error = str(exc)
        form = MissingDataSimulationForm(
            initial={
                'mode': request.POST.get('mode'),
                'missing_percentage': request.POST.get('missing_percentage'),
                'gap_length': request.POST.get('gap_length'),
            }
        )
    else:
        form = MissingDataSimulationForm()

    displayed_analysis = simulation.analysis if simulation else original_analysis
    if simulation and reconstruction_form is None:
        reconstruction_form = ReconstructionForm(
            initial={
                'mode': simulation.mode,
                'missing_percentage': simulation.requested_percentage or form['missing_percentage'].value(),
                'gap_length': simulation.requested_gap_length or form['gap_length'].value(),
                'seed': simulation.seed,
                'hmm_states': 2,
            }
        )

    return render(
        request,
        'reconstruction/dataset_explorer.html',
        {
            'series': series,
            'analysis': displayed_analysis,
            'original_analysis': original_analysis,
            'simulation': simulation,
            'simulation_form': form,
            'simulation_error': simulation_error,
            'reconstruction': reconstruction,
            'reconstruction_form': reconstruction_form,
            'metrics': metrics,
            'comparison': comparison,
            'comparison_chart_data': comparison_chart_data,
            'chart_data': {
                'labels': [
                    item.timestamp.strftime('%Y-%m-%dT%H:%M:%S')
                    for item in displayed_analysis.observations
                ],
                'values': [item.value for item in displayed_analysis.observations],
            },
            'reconstruction_chart_data': {
                'labels': [
                    item.timestamp.strftime('%Y-%m-%dT%H:%M:%S')
                    for item in reconstruction.observations
                ],
                'original': [item.original_value for item in reconstruction.observations],
                'completed': [item.completed_value for item in reconstruction.observations],
                'generated': [
                    item.reconstructed_value if item.is_simulated_missing else None
                    for item in reconstruction.observations
                ],
            } if reconstruction else None,
        },
    )
