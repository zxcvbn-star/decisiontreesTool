from ..chefboost_support import ChefboostTreeModel


class ChefboostID3(ChefboostTreeModel):
    key = 'chefboost_id3'
    name = 'Drzewo ID3 (Chefboost)'
    description = (
        'Klasyczny algorytm ID3 z biblioteki Chefboost. W każdym węźle wybiera cechę (i próg) o największym '
        'zysku informacji, czyli takim podziale, który najbardziej obniża entropię klas.'
    )
    estimator_name = 'Chefboost ID3'
    library = 'Chefboost'
    algorithm = 'ID3'
    show_gain_ratio = False
    single_caption = 'Pojedyncze drzewo ID3 zbudowane przez bibliotekę Chefboost.'
    algorithm_title = 'Opis algorytmu ID3'
    algorithm_note = (
        "ID3 (Quinlan, 1986) buduje drzewo zachłannie: w każdym węźle sprawdza wszystkie cechy i wybiera tę, której "
        "podział daje największy zysk informacji, czyli największy spadek entropii klas. Oryginalny ID3 działa na cechach "
        "kategorycznych, a Chefboost obsługuje cechy liczbowe przez podział progowy (<= i >). Dla cech z więcej niż 20 różnymi "
        "wartościami sprawdza tylko kilka progów (minimum, maksimum, średnią oraz średnią przesuniętą o wielokrotności odchylenia "
        "standardowego), dlatego drzewo może być płytsze niż w scikit-learn. Chefboost nie przycina drzewa ani nie ma ziarna losowości."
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
