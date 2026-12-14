from socketserver import BaseServer
from ..model import BaseTreeModel


class ChefboostC45(BaseTreeModel):
    key = 'chefboost_c45'
    name = 'Drzewo C4.5 (Chefboost)'
    description = (
        'Algorytm C4.5 z biblioteki Chefboost, następca ID3. W każdym węźle wybiera podział o największym współczynniku '
        'zysku (gain ratio), czyli zysku informacji podzielonym przez entropię samego podziału.'
    )
    estimator_name = 'Chefboost C4.5'
    library = 'Chefboost'
    algorithm = 'C4.5'
    show_gain_ratio = True
    single_caption = 'Pojedyncze drzewo C4.5 zbudowane przez bibliotekę Chefboost.'
    algorithm_title = 'Opis algorytmu C4.5'
    algorithm_note = (
        "C4.5 (Quinlan, 1993) rozwija ID3. Zamiast samego zysku informacji używa współczynnika zysku (gain ratio), który dzieli "
        "zysk przez entropię podziału. Dzięki temu nie faworyzuje cech o wielu wartościach. Cechy liczbowe dzieli progiem (<= i >). "
        "W Chefboost dla cech z więcej niż 20 różnymi wartościami sprawdzanych jest tylko kilka progów (minimum, maksimum, średnia "
        "oraz średnia przesunięta o wielokrotności odchylenia standardowego), więc drzewo może różnić się od drzew z scikit-learn. "
        "Chefboost nie przycina drzewa ani nie ma ziarna losowości."
    )
    parameters = (
        {
            'name': 'max_depth',
            'label': 'Maksymalna głębokość',
            'kind': 'int',
            'min': 1,
            'max': 10,
            'default': 3,
            'help': (
                'Największa dozwolona liczba kolejnych podziałów od korzenia do liścia. Płytkie drzewo jest prostsze i czytelniejsze, '
                'ale może niedopasować się do danych. Głębokie dopasowuje się dokładniej, lecz łatwiej się przeucza i wolniej się uczy '
                '(Chefboost działa w czystym Pythonie).'
            ),
        },
    )
