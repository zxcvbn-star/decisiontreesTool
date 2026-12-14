from sklearn.ensemble import RandomForestClassifier

from ..model import BaseTreeModel
from ..sklearn_nodes import build_nodes_from_estimator, ensemble_rows


class SklearnRandomForest(BaseTreeModel):
    key = 'random_forest'
    name = 'Las losowy (Random Forest)'
    description = (
        'Zespół wielu drzew uczonych na losowych próbkach danych. '
        'Wynik to głosowanie wszystkich drzew. Na wykresie widać kilka kolejnych drzew lasu.'
    )
    estimator_name = 'RandomForestClassifier'
    library = 'scikit-learn'
    algorithm_title = 'Opis algorytmu Random Forest'
    algorithm_note = (
        "Las losowy uczy wiele drzew CART. Każde drzewo widzi inną, losową próbkę danych (bootstrap), a przy każdym "
        "podziale rozważa tylko losowy podzbiór cech. Ostateczną klasę wybierają wszystkie drzewa przez głosowanie, "
        "co zmniejsza ryzyko przeuczenia pojedynczego drzewa. Na wykresie widać kilka kolejnych drzew lasu, więc można "
        "porównać, jak bardzo różnią się od siebie."
    )
    parameters = (
        {
            'name': 'n_estimators',
            'label': 'Liczba drzew w lesie',
            'kind': 'int',
            'min': 1,
            'max': 200,
            'default': 30,
            'help': 'Liczba drzew w lesie. Więcej drzew zwykle stabilizuje wynik, ale wydłuża uczenie. Klasę wybierają wszystkie drzewa przez głosowanie.',
        },
        {
            'name': 'criterion',
            'label': 'Kryterium podziału',
            'kind': 'choice',
            'default': 'gini',
            'choices': (('gini', 'Gini'), ('entropy', 'Entropia'), ('log_loss', 'Log loss')),
            'help': 'Miara, według której każde drzewo lasu wybiera najlepszy podział. Gini i entropia oceniają porządkowanie klas, a log loss używa straty logarytmicznej.',
        },
        {
            'name': 'max_depth',
            'label': 'Maksymalna głębokość',
            'kind': 'int',
            'min': 1,
            'max': 10,
            'default': 3,
            'help': 'Największa dozwolona liczba kolejnych podziałów w każdym drzewie lasu. Płytsze drzewa są prostsze, głębsze dopasowują się dokładniej do swojej próbki danych.',
        },
        {
            'name': 'min_samples_split',
            'label': 'Minimum próbek do podziału',
            'kind': 'int',
            'min': 2,
            'max': 40,
            'default': 2,
            'help': 'Najmniejsza liczba próbek, jaką musi mieć węzeł, żeby można go było jeszcze podzielić. Większa wartość upraszcza drzewa.',
        },
        {
            'name': 'min_samples_leaf',
            'label': 'Minimum próbek w liściu',
            'kind': 'int',
            'min': 1,
            'max': 20,
            'default': 1,
            'help': 'Najmniejsza liczba próbek w każdym liściu każdego drzewa. Większa wartość wygładza drzewa i ogranicza przeuczenie.',
        },
        {
            'name': 'trees_shown',
            'label': 'Liczba wyświetlanych drzew',
            'kind': 'int',
            'min': 1,
            'max': 6,
            'default': 3,
            'help': 'Ile kolejnych drzew lasu narysować na stronie. To ustawienie dotyczy tylko wyświetlania i nie zmienia samego modelu.',
        },
        {
            'name': 'tree_index',
            'label': 'Pierwsze wyświetlane drzewo (numer)',
            'kind': 'int',
            'min': 1,
            'max': 200,
            'default': 1,
            'help': 'Numer pierwszego z wyświetlanych drzew, liczony od 1. Numer większy niż liczba drzew w lesie jest zastępowany ostatnim drzewem.',
        },
    )

    def build_estimator(self):
        return RandomForestClassifier(
            n_estimators=self.params['n_estimators'],
            criterion=self.params['criterion'],
            max_depth=self.params['max_depth'],
            min_samples_split=self.params['min_samples_split'],
            min_samples_leaf=self.params['min_samples_leaf'],
            random_state=self.random_state,
        )

    def structure_info(self):
        members = self.estimator.estimators_
        total = len(members)
        first, last = self.displayed_range(total)
        rows = [
            ('Liczba drzew w lesie', total),
            ('Wyświetlane drzewa', f'od {first} do {last} z {total}'),
        ]
        rows.extend(ensemble_rows(members))
        return {'rows': rows}

    def build_trees(self):
        members = self.estimator.estimators_
        total = len(members)
        first, last = self.displayed_range(total)
        trees = []
        for index in range(first, last + 1):
            nodes = build_nodes_from_estimator(
                members[index - 1],
                self.feature_names,
                self.class_names,
                self.params['criterion'],
                [f'Drzewo lasu: {index} z {total}'],
            )
            trees.append({'caption': f'Drzewo {index} z {total} w lesie.', 'nodes': nodes})
        return trees
