from django import forms

from .descriptions import SELECT_HELP, SPLIT_SPECS, format_number, range_text
from .model import DEFAULT_MODEL, MODEL_CLASSES, MODELS
from .model.data import DATASET_BY_KEY, DATASET_CHOICES, DEFAULT_DATASET

REQUIRED = 'To pole jest wymagane.'
INT_MESSAGES = {
    'required': REQUIRED,
    'invalid': 'Wpisz liczbę całkowitą.',
    'min_value': 'Wartość nie może być mniejsza niż %(limit_value)s.',
    'max_value': 'Wartość nie może być większa niż %(limit_value)s.',
}
FLOAT_MESSAGES = {
    'required': REQUIRED,
    'invalid': 'Wpisz liczbę (kropka jako separator dziesiętny).',
    'min_value': 'Wartość nie może być mniejsza niż %(limit_value)s.',
    'max_value': 'Wartość nie może być większa niż %(limit_value)s.',
}
CHOICE_MESSAGES = {
    'required': REQUIRED,
    'invalid_choice': 'Wybierz jedną z dostępnych opcji.',
}
DATASET_MESSAGES = {
    'required': 'Wybierz zbiór danych.',
    'invalid_choice': 'Wybrano nieznany zbiór danych.',
}

TEST_SIZE_SPEC = SPLIT_SPECS[0]
RANDOM_STATE_SPEC = SPLIT_SPECS[1]
DEFAULT_TEST_SIZE = TEST_SIZE_SPEC['default']
DEFAULT_RANDOM_STATE = RANDOM_STATE_SPEC['default']

MODEL_CHOICES = []
for model_class in MODEL_CLASSES:
    MODEL_CHOICES.append((model_class.key, model_class.name))


def field_name(model_key, param_name):
    return f'{model_key}__{param_name}'


def pattern_for(text):
    pieces = []
    for char in text:
        if char.isalnum():
            pieces.append(char)
        elif ord(char) < 256:
            pieces.append('\\x%02x' % ord(char))
        else:
            pieces.append(char)
    return '^' + ''.join(pieces) + '$'


class TrackedInput(forms.TextInput):
    def get_context(self, name, value, attrs):
        context = super().get_context(name, value, attrs)
        text = self.format_value(value)
        if text is None:
            text = ''
        context['widget']['attrs']['pattern'] = pattern_for(text)
        return context


def tracked_widget(spec):
    kind = spec['kind']
    mode = 'numeric'
    if kind == 'float':
        mode = 'decimal'
    if spec.get('stepper') is False:
        return TrackedInput(attrs={'inputmode': mode, 'autocomplete': 'off', 'required': True})
    slider = '1'
    if spec.get('slider') is False:
        slider = '0'
    if spec.get('arrows') is False:
        arrows = '1'
    return TrackedInput(attrs={
        'inputmode': mode,
        'autocomplete': 'off',
        'required': True,
        'data-min': format_number(spec['min']),
        'data-max': format_number(spec['max']),
        'data-step': format_number(spec.get('step', 1)),
        'data-kind': kind,
        'data-slider': slider,
    })


def with_defaults(data):
    if data is None:
        return None
    values = data.copy()
    if not values.get('model'):
        values['model'] = DEFAULT_MODEL
    selected = values.get('model')
    if not values.get('dataset'):
        values['dataset'] = DEFAULT_DATASET
    if 'test_size' not in values:
        values['test_size'] = str(DEFAULT_TEST_SIZE)
    if 'random_state' not in values:
        values['random_state'] = str(DEFAULT_RANDOM_STATE)
    for model_class in MODEL_CLASSES:
        for spec in model_class.parameters:
            name = field_name(model_class.key, spec['name'])
            missing = name not in values
            empty = values.get(name, '') == ''
            if missing or (empty and model_class.key != selected):
                values[name] = str(spec['default'])
    return values


def build_field(spec):
    if spec['kind'] == 'choice':
        return forms.ChoiceField(
            label=spec['label'],
            choices=spec['choices'],
            initial=spec['default'],
            required=False,
            error_messages=CHOICE_MESSAGES,
        )
    if spec['kind'] == 'float':
        return forms.FloatField(
            label=spec['label'],
            min_value=spec['min'],
            max_value=spec['max'],
            initial=spec['default'],
            required=False,
            error_messages=FLOAT_MESSAGES,
            widget=tracked_widget(spec),
        )
    return forms.IntegerField(
        label=spec['label'],
        min_value=spec['min'],
        max_value=spec['max'],
        initial=spec['default'],
        required=False,
        error_messages=INT_MESSAGES,
        widget=tracked_widget(spec),
    )


class TreeForm(forms.Form):
    model = forms.ChoiceField(
        label='Model',
        choices=MODEL_CHOICES,
        initial=DEFAULT_MODEL,
        error_messages=CHOICE_MESSAGES,
    )
    dataset = forms.ChoiceField(
        label='Zbiór danych',
        choices=DATASET_CHOICES,
        initial=DEFAULT_DATASET,
        widget=forms.Select(attrs={'aria-label': 'Zbiór danych'}),
        error_messages=DATASET_MESSAGES,
    )
    test_size = forms.IntegerField(
        label=TEST_SIZE_SPEC['label'],
        min_value=TEST_SIZE_SPEC['min'],
        max_value=TEST_SIZE_SPEC['max'],
        initial=DEFAULT_TEST_SIZE,
        error_messages=INT_MESSAGES,
        widget=tracked_widget(TEST_SIZE_SPEC),
    )
    random_state = forms.IntegerField(
        label=RANDOM_STATE_SPEC['label'],
        min_value=RANDOM_STATE_SPEC['min'],
        max_value=RANDOM_STATE_SPEC['max'],
        initial=DEFAULT_RANDOM_STATE,
        error_messages=INT_MESSAGES,
        widget=tracked_widget(RANDOM_STATE_SPEC),
    )

    def __init__(self, data=None, *args, **kwargs):
        kwargs['label_suffix'] = ''
        super().__init__(with_defaults(data), *args, **kwargs)
        for model_class in MODEL_CLASSES:
            for spec in model_class.parameters:
                field = build_field(spec)
                field.range_text = range_text(spec)
                field.purpose = spec['help']
                self.fields[field_name(model_class.key, spec['name'])] = field
        self.describe_fixed_fields()
        for name, field in self.fields.items():
            auto_id = self[name].auto_id
            field.widget.attrs['aria-describedby'] = f'{auto_id}_range {auto_id}_purpose'

    def describe_fixed_fields(self):
        default_model = MODELS[DEFAULT_MODEL].name
        default_dataset = DATASET_BY_KEY[DEFAULT_DATASET]['name']
        self.fields['model'].range_text = f'Liczba modeli do wyboru: {len(MODEL_CLASSES)}. Domyślnie: {default_model}.'
        self.fields['model'].purpose = SELECT_HELP['model']
        self.fields['dataset'].range_text = f'Liczba zbiorów do wyboru: {len(DATASET_CHOICES)}. Domyślnie: {default_dataset}.'
        self.fields['dataset'].purpose = SELECT_HELP['dataset']
        for spec in SPLIT_SPECS:
            self.fields[spec['name']].range_text = range_text(spec)
            self.fields[spec['name']].purpose = spec['help']

    def clean(self):
        cleaned = super().clean()
        selected = cleaned.get('model')
        for model_class in MODEL_CLASSES:
            for spec in model_class.parameters:
                name = field_name(model_class.key, spec['name'])
                if model_class.key == selected:
                    if cleaned.get(name) in (None, '') and name not in self.errors:
                        self.add_error(name, REQUIRED)
                else:
                    self.errors.pop(name, None)
        return cleaned

    def model_sections(self):
        sections = []
        for model_class in MODEL_CLASSES:
            fields = []
            for spec in model_class.parameters:
                fields.append(self[field_name(model_class.key, spec['name'])])
            sections.append({
                'key': model_class.key,
                'name': model_class.name,
                'description': model_class.description,
                'fields': fields,
            })
        return sections

    def data_fields(self):
        return [self['test_size'], self['random_state']]

    def has_errors(self):
        return self.is_bound and not self.is_valid()

    def chosen_values(self):
        if self.is_bound and self.is_valid():
            model_key = self.cleaned_data['model']
            model_class = MODELS[model_key]
            params = {}
            for spec in model_class.parameters:
                params[spec['name']] = self.cleaned_data[field_name(model_key, spec['name'])]
            return {
                'model': model_key,
                'params': params,
                'dataset': self.cleaned_data['dataset'],
                'test_size': self.cleaned_data['test_size'],
                'random_state': self.cleaned_data['random_state'],
            }
        return {
            'model': DEFAULT_MODEL,
            'params': MODELS[DEFAULT_MODEL].default_params(),
            'dataset': DEFAULT_DATASET,
            'test_size': DEFAULT_TEST_SIZE,
            'random_state': DEFAULT_RANDOM_STATE,
        }
