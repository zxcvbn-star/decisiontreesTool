from sklearn.ensemble import GradientBoostingClassifier

from ..model import BaseTreeModel
from ..sklearn_nodes import build_nodes_from_estimator, ensemble_rows


class SklearnGradientBoosting(BaseTreeModel):
    key = 'gradient_boosting'
    name = 'Wzmacnianie gradientowe (Gradient Boosted Trees)'
    description = (
        'Zespół drzew budowanych kolejno, z których każde poprawia błędy poprzednich. '
        'Na wykresie widać kilka kolejnych drzew regresyjnych zespołu.'
    )
    estimator_name = 'GradientBoostingClassifier'
    library = 'scikit-learn'
    algorithm_title = 'Opis algorytmu Gradient Boosted Trees'
    algorithm_note = (
        "Wzmacnianie gradientowe buduje drzewa kolejno: każde następne uczy się poprawiać błędy dotychczasowego zespołu. "
        "Dla każdej klasy w każdym etapie powstaje osobne, płytkie drzewo regresyjne, a ich wyniki są sumowane i przeliczane "
        "na prawdopodobieństwa. Liście pokazanych drzew nie zawierają klas, tylko wartości, o które zmienia się wynik danej klasy. "
        "Współczynnik uczenia określa, jak mocno każde drzewo wpływa na wynik."
    )
    parameters = (
        {
            'name': 'n_estimators',
            'label': 'Liczba etapów boostingu',
            'kind': 'int',
            'min': 1,
            'max': 100,
            'default': 30,
            'help': 'Liczba etapów boostingu. W każdym etapie powstaje po jednym drzewie regresyjnym na klasę, a każde poprawia błędy dotychczasowego zespołu. Więcej etapów dopasowuje model dokładniej, ale wydłuża uczenie.',
        },
        {
            'name': 'learning_rate',
            'label': 'Współczynnik uczenia',
            'kind': 'float',
            'min': 0.01,
            'max': 1.0,
            'step': 0.01,
            'default': 0.1,
            'help': 'Jak mocno każde nowe drzewo zmienia wynik zespołu. Mała wartość uczy ostrożniej i zwykle wymaga więcej etapów, duża uczy szybko, ale łatwiej się przeucza.',
        },
        {
            'name': 'max_depth',
            'label': 'Maksymalna głębokość',
            'kind': 'int',
            'min': 1,
            'max': 6,
            'default': 3,
            'help': 'Największa dozwolona liczba kolejnych podziałów w każdym drzewie zespołu. W boostingu zwykle używa się płytkich drzew.',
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
            'help': 'Ile kolejnych drzew zespołu narysować na stronie. To ustawienie dotyczy tylko wyświetlania i nie zmienia samego modelu.',
        },
        {
            'name': 'tree_index',
            'label': 'Pierwsze wyświetlane drzewo (numer)',
            'kind': 'int',
            'min': 1,
            'max': 300,
            'default': 1,
            'help': 'Numer pierwszego z wyświetlanych drzew, liczony od 1. Drzewa są ułożone etap po etapie, a w każdym etapie klasa po klasie. Numer większy niż liczba drzew jest zastępowany ostatnim drzewem.',
        },
    )

    def build_estimator(self):
        return GradientBoostingClassifier(
            n_estimators=self.params['n_estimators'],
            learning_rate=self.params['learning_rate'],
            max_depth=self.params['max_depth'],
            min_samples_leaf=self.params['min_samples_leaf'],
            random_state=self.random_state,
        )

    def all_members(self):
        stages = self.estimator.estimators_
        members = []
        for stage in range(stages.shape[0]):
            for class_index in range(stages.shape[1]):
                members.append(stages[stage, class_index])
        return members

    def class_label(self, class_index, per_stage):
        if per_stage == 1:
            return self.class_names[1]
        return self.class_names[class_index]

    def structure_info(self):
        members = self.all_members()
        total = len(members)
        first, last = self.displayed_range(total)
        rows = [
            ('Liczba etapów boostingu', self.params['n_estimators']),
            ('Liczba drzew w zespole', total),
            ('Wyświetlane drzewa', f'od {first} do {last} z {total}'),
        ]
        rows.extend(ensemble_rows(members))
        return {'rows': rows}

    def build_trees(self):
        members = self.all_members()
        total = len(members)
        per_stage = self.estimator.estimators_.shape[1]
        first, last = self.displayed_range(total)
        trees = []
        for index in range(first, last + 1):
            stage = (index - 1) // per_stage + 1
            label = self.class_label((index - 1) % per_stage, per_stage)
            member = members[index - 1]
            nodes = build_nodes_from_estimator(
                member,
                self.feature_names,
                self.class_names,
                member.criterion,
                [f'Drzewo zespołu: {index} z {total} (etap {stage}, klasa {label})'],
            )
            trees.append({'caption': f'Drzewo {index} z {total}: etap {stage}, klasa {label}.', 'nodes': nodes})
        return trees
