from django import forms

from .model import DEFAULT_MODEL, MODEL_CLASSES, MODELS
from .model.data import DATASET_CHOICES, DEFAULT_DATASET

INT_MESSAGES = {
    'required': 'To pole jest wymagane.',
    'invalid': 'Wpisz liczbę całkowitą.',
    'min_value': 'Wartość nie może być mniejsza niż %(limit_value)s.',
    'max_value': 'Wartość nie może być większa niż %(limit_value)s.',
}
FLOAT_MESSAGES = {
    'required': 'To pole jest wymagane.',
    'invalid': 'Wpisz liczbę (kropka jako separator dziesiętny).',
    'min_value': 'Wartość nie może być mniejsza niż %(limit_value)s.',
    'max_value': 'Wartość nie może być większa niż %(limit_value)s.',
}
CHOICE_MESSAGES = {
    'required': 'To pole jest wymagane.',
    'invalid_choice': 'Wybierz jedną z dostępnych opcji.',
}
DATASET_MESSAGES = {
    'required': 'Zaznacz co najmniej jeden zbiór danych.',
    'invalid_choice': 'Wybrano nieznany zbiór danych.',
    'invalid_list': 'Wybierz zbiory danych z listy.',
}

DEFAULT_TEST_SIZE = 20
DEFAULT_RANDOM_STATE = 42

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


def tracked_widget(kind):
    mode = 'numeric'
    if kind == 'float':
        mode = 'decimal'
    return TrackedInput(attrs={'inputmode': mode, 'autocomplete': 'off', 'required': True})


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
    reset = selected in MODELS and bool(values.get('reset_params'))
    for model_class in MODEL_CLASSES:
        for spec in model_class.parameters:
            name = field_name(model_class.key, spec['name'])
            missing = name not in values
            empty = values.get(name, '') == ''
            use_default = missing or (empty and model_class.key != selected)
            if reset and model_class.key == selected:
                use_default = True
            if use_default:
                values[name] = str(spec['default'])
    values.pop('reset_params', None)
    return values


def build_field(spec):
    if spec['kind'] == 'choice':
        return forms.ChoiceField(
            label=spec['label'],
            choices=spec['choices'],
            initial=spec['default'],
            required=False,
            help_text=spec['help'],
            error_messages=CHOICE_MESSAGES,
        )
    if spec['kind'] == 'float':
        return forms.FloatField(
            label=spec['label'],
            min_value=spec['min'],
            max_value=spec['max'],
            initial=spec['default'],
            required=False,
            help_text=spec['help'],
            error_messages=FLOAT_MESSAGES,
            widget=tracked_widget('float'),
        )
    return forms.IntegerField(
        label=spec['label'],
        min_value=spec['min'],
        max_value=spec['max'],
        initial=spec['default'],
        required=False,
        help_text=spec['help'],
        error_messages=INT_MESSAGES,
        widget=tracked_widget('int'),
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
        help_text='Zbiór, na którym zostanie wytrenowany model.',
        error_messages=DATASET_MESSAGES,
    )
    test_size = forms.IntegerField(
        label='Udział danych testowych (%)',
        min_value=10,
        max_value=50,
        initial=DEFAULT_TEST_SIZE,
        help_text='Część danych odłożona do sprawdzenia modelu (10 do 50).',
        error_messages=INT_MESSAGES,
        widget=tracked_widget('int'),
    )
    random_state = forms.IntegerField(
        label='Ziarno losowości',
        min_value=0,
        max_value=99999,
        initial=DEFAULT_RANDOM_STATE,
        help_text='Ta sama wartość daje ten sam podział danych (0 do 99999).',
        error_messages=INT_MESSAGES,
        widget=tracked_widget('int'),
    )

    def __init__(self, data=None, *args, **kwargs):
        kwargs['label_suffix'] = ''
        super().__init__(with_defaults(data), *args, **kwargs)
        for model_class in MODEL_CLASSES:
            for spec in model_class.parameters:
                self.fields[field_name(model_class.key, spec['name'])] = build_field(spec)

    def clean(self):
        cleaned = super().clean()
        selected = cleaned.get('model')
        for model_class in MODEL_CLASSES:
            for spec in model_class.parameters:
                name = field_name(model_class.key, spec['name'])
                if model_class.key == selected:
                    if cleaned.get(name) in (None, '') and name not in self.errors:
                        self.add_error(name, 'To pole jest wymagane.')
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
