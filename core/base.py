from operator import itemgetter

from .forms import TreeForm
from .model import MODELS
from .model.data import all_previews, load_split
from .visualization import build_tree_html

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
        ('Liczba węzłów drzewa', info['nodes']),
        ('Liczba liści drzewa', info['leaves']),
        ('Głębokość drzewa', info['depth']),
    ]
    for label, value in info['extras']:
        result_pairs.append((label, value))
    importances, importances_note = importance_rows(data['feature_names'], model.feature_importances())
    exported = model.export_trees()
    trees = []
    for index in range(len(exported)):
        trees.append({
            'caption': exported[index]['caption'],
            'html': build_tree_html(exported[index]['nodes'], f'drzewo-{position}-{index}', position == 0 and index == 0),
        })
    tree_heading = 'Drzewo decyzyjne'
    window_class = ''
    if len(trees) > 1:
        tree_heading = f'Drzewa decyzyjne ({len(trees)})'
        window_class = 'many'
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
        'tree_heading': tree_heading,
        'window_class': window_class,
        'trees': trees,
    }


def build_context(query):
    if query:
        form = TreeForm(query)
    else:
        form = TreeForm()

    values = form.chosen_values()
    model_class = MODELS[values['model']]

    results = [train_on_dataset(model_class, values, values['dataset'], 0)]

    param_pairs = [('Model', model_class.name)]

    for spec in model_class.parameters:
        param_pairs.append((spec['name'], param_display(spec, values['params'][spec['name']])))

    for name, value in model_class.fixed_params:
        param_pairs.append((name, value))

    param_pairs.append(('random_state', values['random_state']))
    param_pairs.append(('Udział danych testowych', f"{values['test_size']}%"))

    return {
        'subtitle': f'Model {model_class.estimator_name} z biblioteki {model_class.library}. Drzewo narysowane w bibliotece Plotly.',
        'form': form,
        'has_errors': form.has_errors(),
        'model_sections': form.model_sections(),
        'data_fields': form.data_fields(),
        'results': results,
        'previews': all_previews(),
        'param_rows': make_rows(param_pairs),
        'algorithm_title': model_class.algorithm_title,
        'algorithm_note': model_class.algorithm_note,
    }