from sklearn.tree import DecisionTreeClassifier

from ..model import BaseTreeModel
from ..sklearn_nodes import build_nodes_from_estimator, single_tree_rows


class SklearnDecisionTree(BaseTreeModel):
    key = 'decision_tree'
    name = 'Drzewo decyzyjne (CART)'
    description = (
        'Pojedyncze drzewo budowane algorytmem CART. Każdy węzeł zadaje pytanie o jedną cechę '
        'i dzieli dane na dwie grupy, a liście podają przewidywaną klasę.'
    )
    estimator_name = 'DecisionTreeClassifier'
    library = 'scikit-learn'
    algorithm_title = 'Opis algorytmu CART'
    algorithm_note = (
        "Algorytm CART w każdym węźle wybiera cechę i próg, które najlepiej rozdzielają klasy, czyli dają "
        "najmniejszą nieczystość (na przykład Gini). Powtarza to, aż osiągnie maksymalną głębokość albo węzły "
        "zawierające próbki jednej klasy. Dokładność treningowa wyraźnie wyższa od testowej oznaczałaby przeuczenie."
    )
    parameters = (
        {
            'name': 'criterion',
            'label': 'Kryterium podziału',
            'kind': 'choice',
            'default': 'gini',
            'choices': (('gini', 'Gini'), ('entropy', 'Entropia'), ('log_loss', 'Log loss')),
            'help': 'Miara, według której drzewo wybiera najlepszy podział w węźle. Gini i entropia oceniają, jak bardzo podział porządkuje klasy (im czystsze gałęzie, tym lepiej), a log loss daje podobny efekt liczony przez stratę logarytmiczną.',
        },
        {
            'name': 'max_depth',
            'label': 'Maksymalna głębokość',
            'kind': 'int',
            'min': 1,
            'max': 10,
            'default': 3,
            'help': 'Największa dozwolona liczba kolejnych podziałów od korzenia do liścia. Płytkie drzewo jest prostsze i czytelniejsze, ale może niedopasować się do danych. Głębokie dopasowuje się dokładniej, lecz łatwiej się przeucza.',
        },
        {
            'name': 'min_samples_split',
            'label': 'Minimum próbek do podziału',
            'kind': 'int',
            'min': 2,
            'max': 40,
            'default': 2,
            'help': 'Najmniejsza liczba próbek, jaką musi mieć węzeł, żeby można było go jeszcze podzielić. Większa wartość zatrzymuje podziały wcześniej i upraszcza drzewo.',
        },
        {
            'name': 'min_samples_leaf',
            'label': 'Minimum próbek w liściu',
            'kind': 'int',
            'min': 1,
            'max': 20,
            'default': 1,
            'help': 'Najmniejsza liczba próbek, która musi zostać w każdym liściu po podziale. Większa wartość wygładza drzewo i ogranicza liście z pojedynczymi próbkami, które sprzyjają przeuczeniu.',
        },
    )

    def build_estimator(self):
        return DecisionTreeClassifier(
            criterion=self.params['criterion'],
            max_depth=self.params['max_depth'],
            min_samples_split=self.params['min_samples_split'],
            min_samples_leaf=self.params['min_samples_leaf'],
            random_state=self.random_state,
        )

    def structure_info(self):
        return {'rows': single_tree_rows(self.estimator)}

    def build_nodes(self):
        return build_nodes_from_estimator(
            self.estimator, self.feature_names, self.class_names, self.params['criterion']
        )
