from sklearn.datasets import load_breast_cancer, load_iris, load_wine, make_blobs, make_circles, make_moons
from sklearn.model_selection import train_test_split

GENERATOR_SEED = 0


def load_iris_data():
    data = load_iris()
    return data.data, data.target, list(data.feature_names), list(data.target_names)


def load_wine_data():
    data = load_wine()
    return data.data, data.target, list(data.feature_names), list(data.target_names)


def load_breast_cancer_data():
    data = load_breast_cancer()
    return data.data, data.target, list(data.feature_names), list(data.target_names)


def make_moons_data():
    X, y = make_moons(n_samples=300, noise=0.25, random_state=GENERATOR_SEED)
    return X, y, ['x1', 'x2'], ['klasa 0', 'klasa 1']


def make_circles_data():
    X, y = make_circles(n_samples=300, noise=0.1, factor=0.5, random_state=GENERATOR_SEED)
    return X, y, ['x1', 'x2'], ['klasa 0', 'klasa 1']


def make_blobs_data():
    X, y = make_blobs(n_samples=300, centers=3, cluster_std=1.2, random_state=GENERATOR_SEED)
    return X, y, ['x1', 'x2'], ['klasa 0', 'klasa 1', 'klasa 2']


DATASETS = (
    {
        'key': 'iris', 'name': 'Iris (irysy)', 'info': '150 próbek, 4 cechy, 3 klasy',
        'description': 'Klasyczny zbiór pomiarów 150 kwiatów irysa trzech gatunków. Każdy kwiat opisują cztery cechy (długość i szerokość działki kielicha oraz płatka). Gatunek setosa łatwo oddzielić od pozostałych, a dwa pozostałe częściowo się nakładają.',
        'loader': load_iris_data},
    {
        'key': 'wine', 'name': 'Wine (wina)', 'info': '178 próbek, 13 cech, 3 klasy',
        'description': 'Wyniki analizy chemicznej 178 win z trzech odmian winorośli. 13 cech opisuje między innymi zawartość alkoholu, kwasów, flawonoidów i proliny.',
        'loader': load_wine_data},
    {
        'key': 'breast_cancer', 'name': 'Breast cancer (rak piersi)', 'info': '569 próbek, 30 cech, 2 klasy',
        'description': 'Pomiary jąder komórkowych z obrazów biopsji 569 guzów piersi. 30 cech opisuje kształt i rozmiar jąder, a klasa mówi, czy guz jest złośliwy (malignant), czy łagodny (benign).',
        'loader': load_breast_cancer_data},
    {
        'key': 'moons', 'name': 'Moons (dwa półksiężyce)', 'info': 'sztuczny, 300 próbek, 2 cechy, 2 klasy',
        'description': 'Sztuczny zbiór 300 punktów w dwóch zazębiających się półksiężycach z dodanym szumem. Granica między klasami jest krzywa, więc drzewo przybliża ją schodkowo.',
        'loader': make_moons_data},
    {
        'key': 'circles', 'name': 'Circles (dwa okręgi)', 'info': 'sztuczny, 300 próbek, 2 cechy, 2 klasy',
        'description': 'Sztuczny zbiór 300 punktów leżących na dwóch współśrodkowych okręgach. Klas nie da się rozdzielić jedną prostą, więc drzewo potrzebuje kilku podziałów.',
        'loader': make_circles_data},
    {
        'key': 'blobs', 'name': 'Blobs (trzy skupiska)', 'info': 'sztuczny, 300 próbek, 2 cechy, 3 klasy',
        'description': 'Sztuczny zbiór 300 punktów w trzech skupiskach, po jednym na klasę, z częściowo nakładającymi się brzegami.',
        'loader': make_blobs_data
    },
)

DATASET_BY_KEY = {}
DATASET_CHOICES = []
_keys = []

for dataset in DATASETS:
    DATASET_BY_KEY[dataset['key']] = dataset
    DATASET_CHOICES.append((dataset['key'], dataset['name'] + ': ' + dataset['info']))
    _keys.append(dataset['key'])
DATASET_KEYS = tuple(_keys)
DEFAULT_DATASET = DATASETS[0]['key']

PREVIEW_COUNT = 6
_PREVIEWS = {}


def dataset_preview(dataset_key):
    if dataset_key not in _PREVIEWS:
        dataset = DATASET_BY_KEY[dataset_key]
        X, y, feature_names, class_names = dataset['loader']()
        rows = []
        for index in range(PREVIEW_COUNT):
            cells = []
            for value in X[index]:
                cells.append(f'{float(value):.4g}')
            cells.append(class_names[int(y[index])])
            rows.append(cells)
        _PREVIEWS[dataset_key] = {
            'key': dataset_key,
            'name': dataset['name'],
            'columns': list(feature_names) + ['klasa'],
            'rows': rows,
        }
    return _PREVIEWS[dataset_key]


def all_previews():
    previews = []
    for key in DATASET_KEYS:
        previews.append(dataset_preview(key))
    return previews


def load_split(dataset_key, test_size_percent, random_state):
    dataset = DATASET_BY_KEY[dataset_key]
    X, y, feature_names, class_names = dataset['loader']()
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size_percent / 100.0,
        random_state=random_state,
        stratify=y,
    )
    return {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'feature_names': feature_names,
        'class_names': class_names,
        'n_samples': len(y),
        'dataset_name': dataset['name'],
    }
