from operator import itemgetter

from .descriptions import DATA_ROW_HELP, RESULT_HELP, build_help
from .forms import TreeForm
from .model import MODEL_CLASSES, MODELS
from .model.data import DATASETS, all_previews, load_split
from .visualization import build_outline, build_tree_html

MAX_IMPORTANCES = 10
MAX_LISTED_NAMES = 6


def make_rows(pairs):
    rows = []
    for label, value in pairs:
        rows.append({'label': label, 'value': str(value)})
    return rows


def param_display(spec, value):
    if spec['kind'] == 'choice':
        for choice_value, choice_label in spec['choices']:
            if choice_value == value:
                return choice_label
    return value


def short_list(names):
    if len(names) > MAX_LISTED_NAMES:
        return ', '.join(names[:MAX_LISTED_NAMES]) + ', ...'
    return ', '.join(names)


def importance_rows(names, values):
    pairs = []
    for index in range(len(names)):
        pairs.append((names[index], values[index]))
    note = ''
    if len(pairs) > MAX_IMPORTANCES:
        pairs.sort(key=itemgetter(1), reverse=True)
        pairs = pairs[:MAX_IMPORTANCES]
        note = f'Pokazano {MAX_IMPORTANCES} najważniejszych cech z {len(names)}.'
    rows = []
    for name, value in pairs:
        percent = f'{value * 100:.1f}'
        rows.append({'name': name, 'percent': percent, 'width': percent})
    return rows, note


def train_on_dataset(model_class, values, dataset_key, position):
    data = load_split(dataset_key, values['test_size'], values['random_state'])
    model = model_class(values['params'], values['random_state'])
    model.fit(data['X_train'], data['y_train'], data['feature_names'], data['class_names'])
    info = model.structure_info()
    train_accuracy = model.score(data['X_train'], data['y_train']) * 100
    test_accuracy = model.score(data['X_test'], data['y_test']) * 100
    train_count = len(data['y_train'])
    test_count = len(data['y_test'])
    train_percent = round(train_count / data['n_samples'] * 100)
    test_percent = round(test_count / data['n_samples'] * 100)

    data_rows = make_rows([
        ('Zbiór danych', data['dataset_name']),
        ('Liczba próbek', data['n_samples']),
        ('Liczba cech', len(data['feature_names'])),
        ('Cechy', short_list(data['feature_names'])),
        ('Klasy', ', '.join(data['class_names'])),
        ('Zbiór treningowy', f'{train_count} próbek ({train_percent}%)'),
        ('Zbiór testowy', f'{test_count} próbek ({test_percent}%)'),
    ])
    result_pairs = [
        ('Dokładność treningowa', f'{train_accuracy:.2f}%'),
        ('Dokładność testowa', f'{test_accuracy:.2f}%'),
    ]
    for label, value in info['rows']:
        result_pairs.append((label, value))
    importances, importances_note = importance_rows(data['feature_names'], model.feature_importances())
    exported = model.export_tree()
    tree = {
        'caption': exported['caption'],
        'outline': build_outline(exported['nodes']),
        'html': build_tree_html(exported['nodes'], f'drzewo-{position}', position == 0),
    }
    anchor = 'wyniki'
    if position > 0:
        anchor = f'wyniki-{dataset_key}'
    return {
        'anchor': anchor,
        'title': data['dataset_name'],
        'data_rows': data_rows,
        'result_rows': make_rows(result_pairs),
        'importances': importances,
        'importances_note': importances_note,
        'tree': tree,
    }


def build_context(query):
    if query:
        form = TreeForm(query)
    else:
        form = TreeForm()

    tab = 'model'
    if query.get('tab') == 'opis':
        tab = 'opis'

    values = form.chosen_values()
    model_class = MODELS[values['model']]

    results = []
    param_rows = []
    data_labels = list(DATA_ROW_HELP)
    result_labels = list(RESULT_HELP)

    if tab == 'model':
        results = [train_on_dataset(model_class, values, values['dataset'], 0)]

        param_pairs = [('Model', model_class.name)]

        for spec in model_class.parameters:
            param_pairs.append((spec['label'], param_display(spec, values['params'][spec['name']])))

        for name, value in model_class.fixed_params:
            param_pairs.append((name, value))

        param_pairs.append(('Ziarno losowości', values['random_state']))
        param_pairs.append(('Udział danych testowych', f"{values['test_size']}%"))
        param_rows = make_rows(param_pairs)

        data_labels = [row['label'] for row in results[0]['data_rows']]
        result_labels = [row['label'] for row in results[0]['result_rows']]

    help_content = build_help(model_class, MODEL_CLASSES, DATASETS, data_labels, result_labels)
    current_model = 'page' if tab == 'model' else 'false'
    current_opis = 'page' if tab == 'opis' else 'false'

    return {
        'subtitle': f'Model {model_class.estimator_name} z biblioteki {model_class.library}. Drzewo narysowane w bibliotece Plotly.',
        'form': form,
        'has_errors': form.has_errors(),
        'model_sections': form.model_sections(),
        'data_fields': form.data_fields(),
        'results': results,
        'previews': all_previews(),
        'param_rows': param_rows,
        'tab': tab,
        'current_model': current_model,
        'current_opis': current_opis,
        'algorithm_title': model_class.algorithm_title,
        'algorithm_note': model_class.algorithm_note,
        'help': help_content,
        'selected_model_name': model_class.name,
        'selected_description': model_class.description,
    }