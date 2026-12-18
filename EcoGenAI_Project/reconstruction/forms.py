from django import forms


class MissingDataSimulationForm(forms.Form):
    MODE_CHOICES = (
        ('random', 'Random missing values'),
        ('consecutive', 'Consecutive missing values'),
    )
    PERCENTAGE_CHOICES = tuple((value, f'{value}%') for value in (5, 10, 20, 30))
    GAP_LENGTH_CHOICES = tuple((value, f'{value} months') for value in (3, 6, 12))

    mode = forms.ChoiceField(choices=MODE_CHOICES, initial='random')
    missing_percentage = forms.TypedChoiceField(
        choices=PERCENTAGE_CHOICES,
        coerce=int,
        initial=10,
    )
    gap_length = forms.TypedChoiceField(
        choices=GAP_LENGTH_CHOICES,
        coerce=int,
        initial=3,
    )


class ReconstructionForm(forms.Form):
    METHOD_CHOICES = (
        ('linear', 'Linear Interpolation'),
        ('seasonal', 'Seasonal Reconstruction'),
        ('hmm', 'Gaussian HMM'),
        ('timegan_demo', 'TimeGAN (Generative AI — Demo Mode)'),
    )

    reconstruction_method = forms.ChoiceField(choices=METHOD_CHOICES, initial='linear')
    hmm_states = forms.TypedChoiceField(
        choices=((2, '2 states'), (3, '3 states')),
        coerce=int,
        initial=2,
    )
    mode = forms.ChoiceField(choices=MissingDataSimulationForm.MODE_CHOICES, widget=forms.HiddenInput)
    missing_percentage = forms.TypedChoiceField(
        choices=MissingDataSimulationForm.PERCENTAGE_CHOICES,
        coerce=int,
        widget=forms.HiddenInput,
    )
    gap_length = forms.TypedChoiceField(
        choices=MissingDataSimulationForm.GAP_LENGTH_CHOICES,
        coerce=int,
        widget=forms.HiddenInput,
    )
    seed = forms.IntegerField(widget=forms.HiddenInput)
