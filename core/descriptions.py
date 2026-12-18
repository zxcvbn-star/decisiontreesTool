SPLIT_SPECS = (
    {
        'name': 'test_size',
        'label': 'Udział danych testowych (%)',
        'kind': 'int',
        'min': 10,
        'max': 50,
        'default': 20,
        'help': (
            'Jaki procent próbek zostaje odłożony do sprawdzenia modelu. Model uczy się na pozostałej części (zbiór treningowy), '
            'a jego dokładność na odłożonych próbkach (zbiór testowy) pokazuje, jak poradzi sobie z nowymi danymi. '
            'Podział zachowuje proporcje klas.'
        ),
    },
    {
        'name': 'random_state',
        'label': 'Ziarno losowości',
        'kind': 'int',
        'min': 0,
        'max': 99999,
        'default': 42,
        'slider': False,
        'stepper': False,
        'help': (
            'Liczba, która steruje generatorem losowym: wyznacza podział na zbiór treningowy i testowy oraz losowe elementy modeli '
            '(las losowy, wzmacnianie gradientowe). Ta sama wartość daje zawsze ten sam wynik, a inna pozwala sprawdzić, '
            'czy wynik nie zależy od przypadku. Modele Chefboost nie są losowe.'
        ),
    },
)

SELECT_HELP = {
    'model': (
        'Algorytm, który zostanie wytrenowany. Po zmianie modelu formularz pokazuje jego własne parametry. '
        'Każdy model ma w zakładce Opis krótki opis działania.'
    ),
    'dataset': (
        'Zbiór danych, na którym model się uczy i jest oceniany. Przycisk Podgląd danych pokazuje pierwsze wiersze wybranego zbioru.'
    ),
}

DATA_ROW_HELP = {
    'Zbiór danych': 'Nazwa zbioru, na którym uczono i sprawdzano model.',
    'Liczba próbek': 'Ile przykładów (wierszy) liczy cały zbiór.',
    'Liczba cech': 'Ile cech (kolumn z pomiarami) opisuje każdą próbkę.',
    'Cechy': 'Nazwy cech, o które drzewo może zadawać pytania. Przy wielu cechach lista jest skrócona.',
    'Klasy': 'Możliwe odpowiedzi, które model ma przewidywać.',
    'Zbiór treningowy': 'Część próbek użyta do uczenia modelu.',
    'Zbiór testowy': 'Część próbek odłożona do oceny modelu. Model nie widział ich podczas uczenia.',
}

RESULT_HELP = {
    'Dokładność treningowa': (
        'Odsetek próbek ze zbioru treningowego, które model klasyfikuje poprawnie. Bardzo wysoka wartość przy wyraźnie niższej '
        'dokładności testowej oznacza przeuczenie, czyli zapamiętanie danych zamiast uogólnienia.'
    ),
    'Dokładność testowa': (
        'Odsetek poprawnie sklasyfikowanych próbek ze zbioru testowego, których model nie widział podczas uczenia. '
        'To najważniejsza miara jakości modelu.'
    ),
    'Liczba węzłów drzewa': 'Wszystkie węzły wyświetlanego drzewa: węzły decyzyjne (pytania) razem z liśćmi (odpowiedziami).',
    'Liczba liści drzewa': 'Liczba liści, czyli końców ścieżek, w których drzewo podaje wynik.',
    'Głębokość drzewa': 'Liczba kolejnych podziałów na najdłuższej ścieżce od korzenia do liścia.',
    'Liczba drzew w lesie': 'Ile drzew liczy cały las losowy. Na stronie narysowane jest tylko jedno z nich, wybrane numerem.',
    'Wyświetlane drzewo': 'Numer drzewa zespołu narysowanego na stronie oraz łączna liczba drzew.',
    'Średnia liczba węzłów w drzewie': 'Średnia liczba węzłów po wszystkich drzewach zespołu, a nie tylko w wyświetlanym drzewie.',
    'Średnia liczba liści w drzewie': 'Średnia liczba liści po wszystkich drzewach zespołu.',
    'Największa głębokość drzewa': 'Największa głębokość spośród wszystkich drzew zespołu.',
    'Liczba etapów boostingu': 'Ile razy zespół dodał kolejne drzewa, z których każde poprawia błędy poprzednich.',
    'Liczba drzew w zespole': 'Wszystkie drzewa zespołu: liczba etapów razy liczba klas (w każdym etapie powstaje jedno drzewo na klasę).',
}

PARAM_TABLE_HELP = (
    'Karta Parametry modelu zestawia ustawione wartości pod nazwami technicznymi, takimi jak w dokumentacji bibliotek '
    '(scikit-learn, Chefboost), oraz udział danych testowych i ziarno losowości.'
)

IMPORTANCE_HELP = (
    'Pokazuje, jak mocno każda cecha przyczyniła się do podziałów w drzewie (w zespołach: średnio po wszystkich drzewach). '
    'Wartości sumują się do 100%. Cecha, której drzewo nigdy nie użyło, ma 0%. Przy wielu cechach pokazanych jest 10 najważniejszych. '
    'W modelach Chefboost jest to suma zysków informacji podziałów danej cechy, ważona liczbą próbek w węzłach.'
)

TREE_GUIDE = (
    ('Węzeł decyzyjny (prostokąt)', 'Zadaje pytanie o jedną cechę, na przykład czy długość płatka jest mniejsza lub równa wskazanemu progowi.'),
    ('Etykiety "tak" i "nie"', 'Odpowiedź "tak" prowadzi w lewo, a "nie" w prawo. W zbiorach kategorycznych etykietą jest wartość cechy.'),
    ('Liść (elipsa)', 'Kończy ścieżkę i podaje wynik: przewidywaną klasę, a w drzewach wzmacniania gradientowego wartość, o którą zmienia się wynik klasy.'),
    ('Liczba n', 'Liczba próbek treningowych, które dotarły do danego węzła lub liścia.'),
    ('Podpowiedź po najechaniu', 'Pokazuje szczegóły: pytanie, rozkład klas, miarę nieczystości, ścieżkę od korzenia i numer drzewa w zespole.'),
    ('Przybliżanie i przesuwanie', 'Kółko myszy przybliża, przeciągnięcie przesuwa widok, a dwuklik przywraca całe drzewo. Przyciski nad wykresem robią to samo.'),
    ('Legenda', 'Wyjaśnia kształty: prostokąt to węzeł decyzyjny, elipsa to liść, a linia to krawędź (odpowiedź na pytanie).'),
    ('Opis tekstowy drzewa', 'Rozwijana lista pod każdym wykresem opisuje to samo drzewo słowami, co jest potrzebne czytnikom ekranu.'),
)

CONTROLS_HELP = (
    ('Trenuj model', 'Uczy wybrany model z ustawionymi parametrami i pokazuje wynik w zakładce Model. Przycisk zmienia kolor, gdy ustawienia różnią się od tych, na których model był ostatnio uczony.'),
    ('Przywróć poprzedni stan', 'Cofa wszystkie pola formularza do wartości z ostatniego uczenia, bez ponownego uczenia.'),
    ('Przywróć ustawienia domyślne', 'Wraca do ustawień początkowych: drzewo CART na zbiorze Iris z domyślnymi parametrami.'),
    ('Podgląd danych', 'Otwiera okienko z pierwszymi sześcioma wierszami wybranego zbioru.'),
    ('Suwaki i strzałki', 'Przy polach liczbowych przyciski ze strzałkami zmieniają wartość o jeden krok, suwak ustawia ją płynnie, a klawisze strzałka w górę i w dół w polu robią to samo. Wartość można też wpisać.'),
    ('Zakładki Model i Opis', 'Zakładki nad formularzem przełączają widok strony. Model uczy wybrany model i pokazuje wyniki, a Opis objaśnia wszystkie parametry, dane i wyniki bez uczenia modelu. Oba widoki korzystają z aktualnie wpisanych wartości pól, a gdy aktywny jest Opis, pod polami formularza zamiast zakresów widać opisy ich działania.'),
)


def format_number(value):
    return f'{value:g}'


def choice_label(spec, value):
    for choice_value, label in spec['choices']:
        if choice_value == value:
            return label
    return str(value)


def range_text(spec):
    kind = spec['kind']
    if kind == 'choice':
        labels = [label for value, label in spec['choices']]
        return f"Do wyboru: {', '.join(labels)}. Domyślnie: {choice_label(spec, spec['default'])}."
    low = format_number(spec['min'])
    high = format_number(spec['max'])
    default = format_number(spec['default'])
    if kind == 'float':
        return f'Zakres: od {low} do {high}, liczba dziesiętna (kropka jako separator). Domyślnie: {default}.'
    return f'Zakres: od {low} do {high}, liczba całkowita. Domyślnie: {default}.'


def param_entry(label, name, range_line, purpose):
    return {'label': label, 'name': name, 'range': range_line, 'purpose': purpose}


def build_help(selected_class, model_classes, datasets, data_labels, result_labels):
    models = []
    for model_class in model_classes:
        params = []
        for spec in model_class.parameters:
            params.append(param_entry(spec['label'], spec['name'], range_text(spec), spec['help']))
        for name, value in model_class.fixed_params:
            params.append(param_entry(name, name, f'Wartość stała: {value}.', 'Ustawione na stałe w tym modelu i niedostępne do zmiany.'))
        models.append({
            'key': model_class.key,
            'name': model_class.name,
            'description': model_class.description,
            'title': model_class.algorithm_title,
            'note': model_class.algorithm_note,
            'params': params,
            'selected': model_class.key == selected_class.key,
            'open_attr': 'open' if model_class.key == selected_class.key else '',
        })
    split = []
    for spec in SPLIT_SPECS:
        split.append(param_entry(spec['label'], spec['name'], range_text(spec), spec['help']))
    data = []
    for label in data_labels:
        if label in DATA_ROW_HELP:
            data.append({'label': label, 'text': DATA_ROW_HELP[label]})
    results = []
    for label in result_labels:
        if label in RESULT_HELP:
            results.append({'label': label, 'text': RESULT_HELP[label]})
    dataset_list = []
    for dataset in datasets:
        dataset_list.append({'name': dataset['name'], 'info': dataset['info'], 'description': dataset['description']})
    return {
        'models': models,
        'selects': [
            {'label': 'Model', 'text': SELECT_HELP['model']},
            {'label': 'Zbiór danych', 'text': SELECT_HELP['dataset']},
        ],
        'split': split,
        'datasets': dataset_list,
        'data': data,
        'results': results,
        'param_table': PARAM_TABLE_HELP,
        'importance': IMPORTANCE_HELP,
        'tree': [{'label': label, 'text': text} for label, text in TREE_GUIDE],
        'controls': [{'label': label, 'text': text} for label, text in CONTROLS_HELP],
    }
